//! Sharded `ShaderHash -> Arc<DirectBindingManifest>` cache & host binding
//! bridge (`FN2-GFX.3` Step B <-> `FN2-SHD.4`).
//!
//! Converts `larp_shader::emit::DirectBindingManifest` records emitted by
//! `larp_shader::emit::emit` (when `LARP_DIRECT_SM66_BINDLESS=1` or
//! `LARP_USER_DATA_DENSE=1`) into precomputed [`DirectManifestPlan`] records
//! stored in a 64-shard `RwLock` map with an atomic empty-cache fast path so
//! default runs pay one relaxed load.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use larp_bindless::{
    DirectBindingCounts, DirectFallbackReason, DirectManifestPlan, DirectResolvedBinding,
    DirectStage, GrcFlushCounters, TableEntrySource, resolve_direct_manifest_bindings,
    resolve_direct_sm66_enabled,
};
use larp_shader::emit::DirectBindingManifest;
use larp_shader::native::HwStage;

/// Number of cache shards (`hash & (DIRECT_MANIFEST_SHARDS - 1)`).
pub const DIRECT_MANIFEST_SHARDS: usize = 64;

/// Cached entry holding both the source `larp-shader` manifest and its
/// pre-converted pure-Rust [`DirectManifestPlan`] for zero-copy draw resolution.
#[derive(Debug, Clone)]
pub struct DirectManifestRecord {
    pub shader_hash: u64,
    pub manifest: Arc<DirectBindingManifest>,
    pub plan: DirectManifestPlan,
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

/// Returns whether `LARP_DIRECT_SM66_BINDLESS` is enabled (default OFF).
#[inline(always)]
pub fn direct_sm66_bindless_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = STATE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return cached == 1;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = resolve_direct_sm66_enabled(
                std::env::var("LARP_DIRECT_SM66_BINDLESS").ok().as_deref(),
            );
            if on {
                tracing::info!(
                    target: "larp_gpu::grc_flush",
                    "direct_manifest: LARP_DIRECT_SM66_BINDLESS=1 active"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(u8::from(on), Ordering::Relaxed);
    on
}

#[inline(always)]
fn shard_index(shader_hash: u64) -> usize {
    let mut x = shader_hash.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (x as usize) & (DIRECT_MANIFEST_SHARDS - 1)
}

/// Sharded `ShaderHash -> Arc<DirectManifestRecord>` cache.
pub struct DirectManifestCache {
    shards: Box<[RwLock<HashMap<u64, Arc<DirectManifestRecord>>>]>,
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
                .map(|_| RwLock::new(HashMap::new()))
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
        let manifest_arc = Arc::new(manifest);
        let record = Arc::new(DirectManifestRecord {
            shader_hash,
            manifest: Arc::clone(&manifest_arc),
            plan,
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
}

#[inline]
fn global_cache() -> &'static DirectManifestCache {
    static CACHE: OnceLock<DirectManifestCache> = OnceLock::new();
    CACHE.get_or_init(DirectManifestCache::new)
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

/// Returns whether `LARP_USER_DATA_DENSE` is active (delegates to
/// `larp_shader::emit::user_data_layout()` so host & translator never diverge).
#[inline(always)]
pub fn user_data_dense_enabled() -> bool {
    larp_shader::emit::user_data_layout().0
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
}
