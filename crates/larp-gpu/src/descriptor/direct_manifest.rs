//! Sharded `ShaderHash -> Arc<DirectBindingManifest>` cache & host binding
//! bridge (`FN2-GFX.3` Step B <-> `FN2-SHD.4`).
//!
//! Converts `larp_shader::emit::DirectBindingManifest` records emitted by
//! `larp_shader::emit::emit` (when `LARP_DIRECT_SM66_BINDLESS=1` or
//! `LARP_USER_DATA_DENSE=1`) into precomputed [`DirectManifestPlan`] records
//! stored in a 64-shard `RwLock` map with an atomic empty-cache fast path so
//! default runs pay one relaxed load.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::descriptor::stage::KeyHasher;

/// Fast non-SipHash `u64` map (`KeyHasher`) eliminating `RandomState`/SipHash overhead
/// on hot `DirectManifestCache` / `ProgramHashCache` lookups (`devpc-lead` ETW `-1.04%` CPU).
type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

use larp_bindless::{
    DirectBindingCounts, DirectFallbackReason, DirectManifestPlan, DirectResolvedBinding,
    DirectStage, GrcFlushCounters, SHIFT_FLAG_RT_STRUCTURE, TableEntrySource, direct_root_param,
    resolve_direct_manifest_bindings, resolve_direct_sm66_enabled_for_sm66,
    resolve_user_data_dense_for_sm66,
};
use larp_shader::emit::DirectBindingManifest;
use larp_shader::native::HwStage;

/// Minimum D3D12 shader model (`D3D_SHADER_MODEL_6_6 = 0x66`) required for
/// Step B direct SM 6.6 `ResourceDescriptorHeap` / `SamplerDescriptorHeap` bindless.
pub const SM66_MIN_SHADER_MODEL: i32 = 0x66;

/// Pure SM 6.6 + Resource Binding Tier 3 eligibility predicate (`NS3-3.3` Step B).
#[inline(always)]
pub const fn sm66_capable_from_caps(shader_model: i32, binding_tier3: bool) -> bool {
    shader_model >= SM66_MIN_SHADER_MODEL && binding_tier3
}

/// Queries live hardware SM 6.6 + Binding Tier 3 capability once `hostcaps::of(device)`
/// has initialized (`None` before `D3D12CreateDevice`, `Some(bool)` thereafter).
/// Latches into a single relaxed `AtomicU8` once known so hot paths never re-query D3D12.
#[inline(always)]
pub fn sm66_capability_known() -> Option<bool> {
    // 0 = unknown (device not yet created), 1 = unsupported (!sm66), 2 = supported (sm66 + tier 3)
    static SM66_STATE: AtomicU8 = AtomicU8::new(0);
    match SM66_STATE.load(Ordering::Relaxed) {
        2 => return Some(true),
        1 => return Some(false),
        _ => {}
    }
    #[cold]
    fn probe() -> Option<bool> {
        let sm = crate::hostcaps::shader_model();
        if sm == 0 {
            return None;
        }
        let tier3 = crate::hostcaps::binding_tier3_if_known()?;
        let ok = sm66_capable_from_caps(sm, tier3);
        if !ok {
            tracing::info!(
                target: "larp_gpu::grc_flush",
                shader_model = format_args!("{sm:#x}"),
                binding_tier3 = tier3,
                "direct_manifest: GPU below SM 6.6 + Binding Tier 3; Step B direct bindless auto-OFF (fail-closed)"
            );
        }
        Some(ok)
    }
    let known = probe()?;
    SM66_STATE.store(if known { 2 } else { 1 }, Ordering::Relaxed);
    Some(known)
}

/// Returns `true` iff the live D3D12 adapter has been confirmed SM 6.6 + Binding
/// Tier 3 capable (strictly fail-closed `false` before device init or on `!sm66` GPUs).
#[inline(always)]
pub fn sm66_capable() -> bool {
    sm66_capability_known().unwrap_or(false)
}

/// Number of cache shards (`hash & (DIRECT_MANIFEST_SHARDS - 1)`).
pub const DIRECT_MANIFEST_SHARDS: usize = 64;

/// Cached entry holding both the source `larp-shader` manifest, its
/// pre-converted pure-Rust [`DirectManifestPlan`], and precomputed O(1)
/// Stage-0 accounting counts (avoiding per-draw O(views) scans on non-RT draws).
#[derive(Debug, Clone)]
pub struct DirectManifestRecord {
    pub shader_hash: u64,
    pub manifest: Arc<DirectBindingManifest>,
    pub plan: DirectManifestPlan,
    pub direct_cbv_count: u64,
    pub direct_srv_count: u64,
    pub direct_uav_count: u64,
    pub direct_sampler_count: u64,
    pub has_rt_views: bool,
}

/// Compact stack-allocated set of up to 4 stage shader hashes bound to a
/// RAGE `grcProgram` / `ID3D12PipelineState` (ordered primary-stage first:
/// PS before VS/MS for graphics, CS for compute).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProgramShaderHashes {
    pub hashes: [u64; 4],
    pub len: u8,
}

impl ProgramShaderHashes {
    #[inline(always)]
    pub const fn new() -> Self {
        Self {
            hashes: [0; 4],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, hash: u64) {
        if hash == 0 || usize::from(self.len) >= self.hashes.len() {
            return;
        }
        let cur = &self.hashes[..usize::from(self.len)];
        if cur.contains(&hash) {
            return;
        }
        self.hashes[usize::from(self.len)] = hash;
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u64] {
        &self.hashes[..usize::from(self.len)]
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Sharded `program_ptr -> ProgramShaderHashes` & `(pso_ptr, epoch) -> ProgramShaderHashes`
/// resolver cache eliminating per-draw `grcProgram` pointer vs `shader_hash` mismatches.
pub struct ProgramHashCache {
    by_program: Box<[RwLock<FastU64Map<ProgramShaderHashes>>]>,
    by_pso: Box<[RwLock<FastU64Map<(u64, ProgramShaderHashes)>>]>,
    program_entries: AtomicU64,
    pso_entries: AtomicU64,
}

impl Default for ProgramHashCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgramHashCache {
    pub fn new() -> Self {
        Self {
            by_program: (0..DIRECT_MANIFEST_SHARDS)
                .map(|_| RwLock::new(FastU64Map::default()))
                .collect(),
            by_pso: (0..DIRECT_MANIFEST_SHARDS)
                .map(|_| RwLock::new(FastU64Map::default()))
                .collect(),
            program_entries: AtomicU64::new(0),
            pso_entries: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn register_program(&self, program_ptr: u64, hashes: ProgramShaderHashes) {
        if program_ptr == 0 || hashes.is_empty() {
            return;
        }
        let idx = shard_index(program_ptr);
        let mut shard = self.by_program[idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if shard.insert(program_ptr, hashes).is_none() {
            self.program_entries.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn register_pso_and_program(
        &self,
        program_ptr: u64,
        pso_ptr: u64,
        epoch: u64,
        hashes: ProgramShaderHashes,
    ) {
        if hashes.is_empty() {
            return;
        }
        if pso_ptr != 0 {
            let idx = shard_index(pso_ptr);
            let mut shard = self.by_pso[idx].write().unwrap_or_else(|e| e.into_inner());
            if shard.insert(pso_ptr, (epoch, hashes)).is_none() {
                self.pso_entries.fetch_add(1, Ordering::Relaxed);
            }
        }
        if program_ptr != 0 {
            self.register_program(program_ptr, hashes);
        }
    }

    #[inline]
    pub fn lookup_pso(&self, pso_ptr: u64, epoch: u64) -> Option<ProgramShaderHashes> {
        if pso_ptr == 0 || self.pso_entries.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let idx = shard_index(pso_ptr);
        let entry = self.by_pso[idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&pso_ptr)
            .copied()?;
        (entry.0 == epoch).then_some(entry.1)
    }

    #[inline]
    pub fn lookup_program(&self, program_ptr: u64) -> Option<ProgramShaderHashes> {
        if program_ptr == 0 || self.program_entries.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let idx = shard_index(program_ptr);
        self.by_program[idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&program_ptr)
            .copied()
    }
}

#[inline(always)]
fn stage_to_direct(stage: HwStage) -> DirectStage {
    match stage {
        HwStage::Ls => DirectStage::Ls,
        HwStage::Hs => DirectStage::Hs,
        HwStage::Es => DirectStage::Es,
        HwStage::Gs => DirectStage::Gs,
        HwStage::Vs => DirectStage::Vs,
        HwStage::Ps => DirectStage::Ps,
        HwStage::Ms => DirectStage::Ms,
        HwStage::Cs => DirectStage::Cs,
    }
}

/// Converts a `larp-shader` [`DirectBindingManifest`] into a pure-Rust [`DirectManifestPlan`].
pub fn manifest_to_plan(manifest: &DirectBindingManifest) -> DirectManifestPlan {
    DirectManifestPlan {
        stage: stage_to_direct(manifest.stage),
        cbvs: manifest.cbvs.clone(),
        root_srvs: manifest.root_srvs.clone(),
        views: manifest.views.clone(),
        shared_from: manifest.shared_from,
        bundle_raw: manifest.bundle_raw,
        unordered: manifest.unordered.clone(),
        unordered_shift_base: manifest.unordered_shift_base,
        sampler_runs: manifest.sampler_runs.clone(),
        raw_shifts: manifest.raw_shifts.clone(),
        dwords: manifest.dwords,
    }
}

/// Parses a 16-hex-character `Shader.hash` string into a `u64`.
#[inline]
pub fn parse_shader_hash_hex(hash_hex: &str) -> Option<u64> {
    let trimmed = hash_hex.trim();
    if trimmed.is_empty() || trimmed.len() > 16 {
        return None;
    }
    u64::from_str_radix(trimmed, 16).ok()
}

/// Pure env switch for `LARP_DIRECT_SM66_BINDLESS` (Step B default-ON;
/// `0`/`off`/`false`/`no` acts as the 1-release burn-in kill-switch).
/// Safe to query during early boot before `D3D12CreateDevice` runs.
#[inline(always)]
pub fn direct_sm66_bindless_env_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = STATE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return cached == 1;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = resolve_direct_sm66_enabled_for_sm66(
                std::env::var("LARP_DIRECT_SM66_BINDLESS").ok().as_deref(),
                true,
            );
            if !on {
                tracing::info!(
                    target: "larp_gpu::grc_flush",
                    "direct_manifest: LARP_DIRECT_SM66_BINDLESS=0 burn-in kill-switch active"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(u8::from(on), Ordering::Relaxed);
    on
}

/// Returns whether direct SM 6.6 bindless is genuinely active on the live host
/// GPU (delegating to [`super::direct_sm66_native_enabled`] so capped heaps,
/// active `IndirectionTable`, `LARP_VERIFY_FLUSH=1`, missing dense layout, and
/// `!sm66` adapters all fail closed identically).
#[inline(always)]
pub fn direct_sm66_bindless_enabled() -> bool {
    super::direct_sm66_native_enabled()
}

#[inline(always)]
fn shard_index(shader_hash: u64) -> usize {
    let mut x = shader_hash.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x as usize) & (DIRECT_MANIFEST_SHARDS - 1)
}

/// Sharded `ShaderHash -> Arc<DirectManifestRecord>` cache.
pub struct DirectManifestCache {
    shards: Box<[RwLock<FastU64Map<Arc<DirectManifestRecord>>>]>,
    registered_count: AtomicU64,
}

impl Default for DirectManifestCache {
    fn default() -> Self {
        Self::new()
    }
}

impl DirectManifestCache {
    pub fn new() -> Self {
        Self {
            shards: (0..DIRECT_MANIFEST_SHARDS)
                .map(|_| RwLock::new(FastU64Map::default()))
                .collect(),
            registered_count: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> u64 {
        self.registered_count.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Registers or replaces the [`DirectBindingManifest`] for `shader_hash`
    /// and updates `counters.direct_manifest_registered`.
    pub fn register(
        &self,
        shader_hash: u64,
        manifest: DirectBindingManifest,
        counters: &GrcFlushCounters,
    ) -> Arc<DirectBindingManifest> {
        let plan = manifest_to_plan(&manifest);
        let direct_cbv_count = plan
            .cbvs
            .iter()
            .filter(|&&((_, _), slot)| direct_root_param(plan.stage, slot).is_some())
            .count() as u64;
        let root_srv_count = plan
            .root_srvs
            .iter()
            .filter(|&&((_, _), slot, _)| direct_root_param(plan.stage, slot).is_some())
            .count() as u64;
        let direct_srv_count = root_srv_count + plan.views.len() as u64;
        let direct_uav_count = plan.unordered.len() as u64;
        let direct_sampler_count: u64 = plan
            .sampler_runs
            .iter()
            .map(|&(_base_reg, _first, count)| u64::from(count))
            .sum();
        let has_rt_views = plan
            .views
            .iter()
            .any(|&(_, _, shape, _)| (shape & SHIFT_FLAG_RT_STRUCTURE) != 0);
        let manifest_arc = Arc::new(manifest);
        let record = Arc::new(DirectManifestRecord {
            shader_hash,
            manifest: Arc::clone(&manifest_arc),
            plan,
            direct_cbv_count,
            direct_srv_count,
            direct_uav_count,
            direct_sampler_count,
            has_rt_views,
        });
        let idx = shard_index(shader_hash);
        let mut shard = self.shards[idx].write().unwrap_or_else(|e| e.into_inner());
        let is_new = shard.insert(shader_hash, record).is_none();
        drop(shard);
        if is_new {
            self.registered_count.fetch_add(1, Ordering::Relaxed);
        }
        counters
            .direct_manifest_registered
            .fetch_add(1, Ordering::Relaxed);
        manifest_arc
    }

    /// Looks up the full cached [`DirectManifestRecord`] for `shader_hash` and
    /// increments `direct_manifest_hits` or `direct_manifest_misses`.
    #[inline]
    pub fn lookup_record(
        &self,
        shader_hash: u64,
        counters: &GrcFlushCounters,
    ) -> Option<Arc<DirectManifestRecord>> {
        if self.registered_count.load(Ordering::Relaxed) == 0 {
            counters
                .direct_manifest_misses
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let idx = shard_index(shader_hash);
        let found = self.shards[idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&shader_hash)
            .cloned();
        if found.is_some() {
            counters.direct_manifest_hits.fetch_add(1, Ordering::Relaxed);
        } else {
            counters
                .direct_manifest_misses
                .fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    #[inline]
    pub fn lookup(
        &self,
        shader_hash: u64,
        counters: &GrcFlushCounters,
    ) -> Option<Arc<DirectBindingManifest>> {
        self.lookup_record(shader_hash, counters)
            .map(|r| Arc::clone(&r.manifest))
    }

    /// Searches an ordered slice of stage shader hashes (e.g. `[PS, VS]` or `[CS]`),
    /// recording a single hit when any stage has a registered manifest and a single
    /// miss only when none of the pipeline's stages is registered. Empty slices
    /// fail closed without polluting `direct_manifest_misses`.
    #[inline]
    pub fn lookup_first_record(
        &self,
        hashes: &[u64],
        counters: &GrcFlushCounters,
    ) -> Option<Arc<DirectManifestRecord>> {
        if hashes.is_empty() {
            return None;
        }
        if self.registered_count.load(Ordering::Relaxed) == 0 {
            counters
                .direct_manifest_misses
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        for &shader_hash in hashes {
            if shader_hash == 0 {
                continue;
            }
            let idx = shard_index(shader_hash);
            if let Some(found) = self.shards[idx]
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&shader_hash)
                .cloned()
            {
                counters.direct_manifest_hits.fetch_add(1, Ordering::Relaxed);
                return Some(found);
            }
        }
        counters
            .direct_manifest_misses
            .fetch_add(1, Ordering::Relaxed);
        None
    }
}

#[inline]
fn global_cache() -> &'static DirectManifestCache {
    static CACHE: OnceLock<DirectManifestCache> = OnceLock::new();
    CACHE.get_or_init(DirectManifestCache::new)
}

#[inline]
fn global_program_cache() -> &'static ProgramHashCache {
    static CACHE: OnceLock<ProgramHashCache> = OnceLock::new();
    CACHE.get_or_init(ProgramHashCache::new)
}

/// Registers a guest `grcProgram` / `grcComputeProgram` pointer -> stage shader
/// hashes mapping in the global sharded cache.
#[inline]
pub fn register_program_shader_hashes(program_ptr: u64, hashes: ProgramShaderHashes) {
    global_program_cache().register_program(program_ptr, hashes);
}

/// Registers both `(pso_ptr, epoch)` and `program_ptr` -> stage shader hashes.
#[inline]
pub fn register_pso_program_shader_hashes(
    program_ptr: u64,
    pso_ptr: u64,
    epoch: u64,
    hashes: ProgramShaderHashes,
) {
    global_program_cache().register_pso_and_program(program_ptr, pso_ptr, epoch, hashes);
}

/// Looks up cached stage shader hashes for a live `ID3D12PipelineState*` at `epoch`.
#[inline]
pub fn lookup_pso_shader_hashes(pso_ptr: u64, epoch: u64) -> Option<ProgramShaderHashes> {
    global_program_cache().lookup_pso(pso_ptr, epoch)
}

/// Looks up cached stage shader hashes for a guest `grcProgram` / `grcComputeProgram`.
#[inline]
pub fn lookup_program_shader_hashes(program_ptr: u64) -> Option<ProgramShaderHashes> {
    global_program_cache().lookup_program(program_ptr)
}

/// Looks up the first registered [`DirectManifestRecord`] across `hashes` (ordered
/// primary-stage first) without emitting false misses for unregistered sibling stages.
#[inline]
pub fn lookup_direct_manifest_for_hashes(hashes: &[u64]) -> Option<Arc<DirectManifestRecord>> {
    global_cache().lookup_first_record(hashes, super::counters())
}

/// Registers a [`DirectBindingManifest`] in the global sharded cache keyed by `shader_hash`.
pub fn register_direct_manifest(
    shader_hash: u64,
    manifest: DirectBindingManifest,
) -> Arc<DirectBindingManifest> {
    global_cache().register(shader_hash, manifest, super::counters())
}

/// Looks up a cached [`DirectBindingManifest`] by `shader_hash`.
#[inline]
pub fn lookup_direct_manifest(shader_hash: u64) -> Option<Arc<DirectBindingManifest>> {
    global_cache().lookup(shader_hash, super::counters())
}

/// Looks up a cached [`DirectManifestRecord`] (manifest + precomputed plan).
#[inline]
pub fn lookup_direct_manifest_record(shader_hash: u64) -> Option<Arc<DirectManifestRecord>> {
    global_cache().lookup_record(shader_hash, super::counters())
}

/// Number of unique shader hashes currently registered in the global cache.
#[inline(always)]
pub fn registered_manifest_count() -> u64 {
    global_cache().len()
}

/// Bridges `larp_shader::emit::last_direct_binding_manifest()` into the global
/// host manifest cache under `shader_hash` (called right after shader translation).
pub fn capture_last_direct_manifest(shader_hash: u64) -> bool {
    let Some(manifest) = larp_shader::emit::last_direct_binding_manifest() else {
        return false;
    };
    let _ = register_direct_manifest(shader_hash, manifest);
    true
}

/// Hex-hash convenience wrapper around [`capture_last_direct_manifest`] for
/// `pipeline.rs`'s `Shader::hash` string field (`16` hex digits).
pub fn capture_last_direct_manifest_hex(hash_hex: &str) -> bool {
    let Some(hash) = parse_shader_hash_hex(hash_hex) else {
        return false;
    };
    capture_last_direct_manifest(hash)
}

/// Pure env switch for `LARP_USER_DATA_DENSE` (Step B paired default-ON;
/// `0`/`off`/`false`/`no` acts as the 1-release burn-in kill-switch).
/// Safe to query during early boot before `D3D12CreateDevice` runs.
#[inline(always)]
pub fn user_data_dense_env_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = STATE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return cached == 1;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = resolve_user_data_dense_for_sm66(
                std::env::var("LARP_USER_DATA_DENSE").ok().as_deref(),
                true,
            );
            if !on {
                tracing::info!(
                    target: "larp_gpu::grc_flush",
                    "direct_manifest: LARP_USER_DATA_DENSE=0 burn-in kill-switch active"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(u8::from(on), Ordering::Relaxed);
    on
}

/// Returns whether `LARP_USER_DATA_DENSE` is active for Step B paired promotion
/// (default-ON on SM 6.6 + Binding Tier 3 GPUs; fail-closed OFF if `!sm66` or
/// `LARP_USER_DATA_DENSE=0`). Per-pipeline manifest lookups still fail closed
/// cleanly whenever a shader lacks a cached `DirectBindingManifest`.
#[inline(always)]
pub fn user_data_dense_enabled() -> bool {
    user_data_dense_env_enabled() && sm66_capable()
}

/// Resolves a warm-cached `FORMAT_VERSION 6` (or cold-captured)
/// [`DirectBindingManifest`] directly into live `ShardedPersistentBindlessTable`
/// slots and promoted root CBV/SRV GPU VAs with **zero** fallback to legacy
/// `IndirectionTable`.
pub fn resolve_manifest_to_bindless_slots(
    shader_hash: u64,
    entries: &[TableEntrySource],
) -> Result<(DirectResolvedBinding, DirectBindingCounts), DirectFallbackReason> {
    let record = lookup_direct_manifest_record(shader_hash)
        .ok_or(DirectFallbackReason::ManifestMissing)?;
    resolve_direct_manifest_bindings(
        &record.plan,
        entries,
        crate::descriptor::indirection::persistent_bindless_table(),
        Some(crate::descriptor::indirection::persistent_borrow_tracker()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_bindless::{BindlessHeapKind, ShardedPersistentBindlessTable};

    fn test_manifest() -> DirectBindingManifest {
        DirectBindingManifest {
            stage: HwStage::Ps,
            cbvs: vec![((0, 0), 128)],
            root_srvs: vec![((0, 1), 129, 128)],
            views: vec![((1, 0), 4, 2, 0)],
            shared_from: Some(0),
            bundle_raw: true,
            unordered: Vec::new(),
            unordered_shift_base: 0,
            sampler_runs: vec![(0, 3, 2)],
            raw_shifts: vec![((0, 1), 0)],
            dwords: 12,
        }
    }

    #[test]
    fn sharded_cache_registers_hits_misses_and_bridges_to_plan() {
        let cache = DirectManifestCache::new();
        let counters = GrcFlushCounters::new();

        assert!(cache.is_empty());
        assert!(cache.lookup(0x1111, &counters).is_none());
        assert_eq!(counters.direct_manifest_misses.load(Ordering::Relaxed), 1);

        let hash = parse_shader_hash_hex("2372f66e8b65736f").unwrap();
        assert_eq!(hash, 0x2372_f66e_8b65_736f);
        assert_eq!(parse_shader_hash_hex(""), None);
        assert_eq!(parse_shader_hash_hex("not-hex"), None);

        let _ = cache.register(hash, test_manifest(), &counters);
        assert_eq!(cache.len(), 1);
        assert_eq!(counters.direct_manifest_registered.load(Ordering::Relaxed), 1);

        let rec = cache.lookup_record(hash, &counters).expect("cached record");
        assert_eq!(counters.direct_manifest_hits.load(Ordering::Relaxed), 1);
        assert_eq!(rec.plan.stage, DirectStage::Ps);
        assert_eq!(rec.plan.raw_shift_index(0, 1), Some(0));

        // Re-registering same hash replaces in place without double-counting unique len().
        let _ = cache.register(hash, test_manifest(), &counters);
        assert_eq!(cache.len(), 1);
        assert_eq!(counters.direct_manifest_registered.load(Ordering::Relaxed), 2);

        let tbl = ShardedPersistentBindlessTable::new();
        let _ = tbl
            .get_or_assign(0xBEEF, BindlessHeapKind::Resource, 77, 1, 1)
            .unwrap();
        let entries = [
            TableEntrySource {
                table_param: 0,
                entry: 0,
                gpu_va: 0x9000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 1,
                gpu_va: 0x9000_0100,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 1,
                entry: 0,
                view_key: 0xBEEF,
                ..Default::default()
            },
        ];
        let (resolved, delta) =
            resolve_direct_manifest_bindings(&rec.plan, &entries, &tbl, None).unwrap();
        assert_eq!(resolved.root_cbvs, vec![(8, 0x9000_0000)]);
        assert_eq!(resolved.root_srvs, vec![(9, 0x9000_0100)]);
        assert_eq!(resolved.srv_heap_slots, vec![(4, 77, false)]);
        assert_eq!(delta.cbvs_bound, 1);
        assert_eq!(delta.srvs_bound, 2);
        assert_eq!(delta.samplers_bound, 2);
    }

    #[test]
    fn global_cache_and_capture_hook_are_callable() {
        let key = 0xDEAD_C0DE_0000_7777_u64;
        let _ = register_direct_manifest(key, test_manifest());
        assert!(registered_manifest_count() >= 1);
        let found = lookup_direct_manifest(key).expect("global manifest");
        assert_eq!(found.cbvs, vec![((0, 0), 128)]);
        // Without a prior `emit::emit` on this thread with direct flags ON, capture fails closed.
        let _ = capture_last_direct_manifest(key.wrapping_add(1));
        assert!(!capture_last_direct_manifest_hex("bad!"));

        // Resolve directly through global `ShardedPersistentBindlessTable` (no `IndirectionTable`).
        let tbl = crate::descriptor::indirection::persistent_bindless_table();
        let view_key = 0xDEAD_C0DE_1000_0001_u64;
        let obj_addr = 0x0000_7000_1234_0000_u64;
        let slot = tbl
            .get_or_assign_for_object(view_key, BindlessHeapKind::Resource, 900_001, obj_addr, 1, 1)
            .expect("persistent slot assigned");
        let entries = [
            TableEntrySource {
                table_param: 0,
                entry: 0,
                gpu_va: 0xA000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 1,
                gpu_va: 0xA000_0100,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 1,
                entry: 0,
                view_key,
                object_addr: obj_addr,
                expected_gen: slot.generation,
                ..Default::default()
            },
        ];
        let (resolved, counts) =
            resolve_manifest_to_bindless_slots(key, &entries).expect("direct slot resolution");
        assert_eq!(resolved.srv_heap_slots, vec![(4, 900_001, false)]);
        assert_eq!(counts.cbvs_bound, 1);
        let _ = tbl.release(view_key);
    }

    #[test]
    fn program_hash_cache_resolves_multi_stage_manifests_with_zero_misses() {
        let manifests = DirectManifestCache::new();
        let prog_cache = ProgramHashCache::new();
        let counters = GrcFlushCounters::new();

        let ps_hash = parse_shader_hash_hex("2372f66e8b65736f").unwrap();
        let vs_hash = parse_shader_hash_hex("1122334455667788").unwrap();
        let _ = manifests.register(ps_hash, test_manifest(), &counters);

        let mut hashes = ProgramShaderHashes::new();
        hashes.push(ps_hash);
        hashes.push(vs_hash);
        hashes.push(ps_hash); // deduped
        assert_eq!(hashes.as_slice(), &[ps_hash, vs_hash]);

        let prog_ptr = 0x0000_023A_4F18_C040_u64;
        let pso_ptr = 0x0000_023A_5000_1000_u64;
        prog_cache.register_pso_and_program(prog_ptr, pso_ptr, 7, hashes);

        // Epoch match succeeds; stale epoch invalidates `pso_ptr` cleanly while `prog_ptr` remains valid.
        assert_eq!(prog_cache.lookup_pso(pso_ptr, 7), Some(hashes));
        assert_eq!(prog_cache.lookup_pso(pso_ptr, 8), None);
        assert_eq!(prog_cache.lookup_program(prog_ptr), Some(hashes));

        // Multi-stage lookup finds registered PS manifest with 0 misses (even though VS isn't registered).
        let rec = manifests
            .lookup_first_record(hashes.as_slice(), &counters)
            .expect("PS manifest hit");
        assert_eq!(rec.shader_hash, ps_hash);
        assert_eq!(counters.direct_manifest_hits.load(Ordering::Relaxed), 1);
        assert_eq!(counters.direct_manifest_misses.load(Ordering::Relaxed), 0);

        // Empty slice fails closed without recording a spurious miss.
        assert!(manifests.lookup_first_record(&[], &counters).is_none());
        assert_eq!(counters.direct_manifest_misses.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn sm66_capability_gate_requires_sm66_and_binding_tier3() {
        assert!(sm66_capable_from_caps(0x66, true));
        assert!(sm66_capable_from_caps(0x68, true));
        assert!(sm66_capable_from_caps(0x69, true));
        assert!(!sm66_capable_from_caps(0x65, true));
        assert!(!sm66_capable_from_caps(0, true));
        assert!(!sm66_capable_from_caps(0x66, false));
        assert!(!sm66_capable_from_caps(0x68, false));
        // When no D3D12 device has been initialized yet in this test process,
        // capability queries fail closed; if a parallel GPU test already initialized
        // the host device, `sm66_capable()` must match `sm66_capability_known()`.
        assert!(!direct_sm66_bindless_enabled());
        assert_eq!(
            direct_sm66_bindless_enabled(),
            crate::grc_flush::direct_sm66_native_enabled()
        );
        match sm66_capability_known() {
            None => {
                assert!(!sm66_capable());
                assert!(!user_data_dense_enabled());
            }
            Some(cap) => {
                assert_eq!(sm66_capable(), cap);
            }
        }
    }
}
