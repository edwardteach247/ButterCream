//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// Full BLAKE3 digest of the console shader container bytes.
    full_hash: [u8; 32],
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: crate::memman::Spillable,
    /// Verified immutable on-disk backing metadata for `container` (`113-build-z3r0 0f0560b`).
    container_reload: Option<Reload>,
    /// BLAKE3 disk-slice proof state for `container` (`0` = untried, `1` = verified, `2` = failed/none).
    container_proved: std::sync::atomic::AtomicU8,
    /// True once `container` RAM bytes were eligible and evicted to disk.
    container_evicted: std::sync::atomic::AtomicBool,
    /// Last `memman::now_s()` timestamp when `container` was used.
    last_used_s: std::sync::atomic::AtomicU32,
    translated: OnceLock<Option<Translated>>,
    /// Pure console translation without `shader_replace`, lazily populated only
    /// if D3D12 refuses a pipeline built with a replaced shader (`01-vodka` `490597c`).
    unreplaced: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// Unpromoted (`with_lists`) translation used when a promoted multi-stage root
    /// signature exceeds 64 DWORDs (`Whiskey` lean fallback).
    lists: OnceLock<Option<Translated>>,
    /// Unpromoted (`lean`) quad-mask pixel variant (`Whiskey` `host_shader_quad_unpromoted`).
    quad_lean: OnceLock<Option<Translated>>,
    /// Unpacked (`hpairs::Level::Off`) translation for replaced-partner / non-triangle stages (`26-mandy`).
    unpacked: OnceLock<Option<Translated>>,
    /// Unpacked quad-mask pixel variant (`26-mandy`).
    quad_unpacked: OnceLock<Option<Translated>>,
    /// Unpacked lean (`with_lists`) translation (`26-mandy`).
    lists_unpacked: OnceLock<Option<Translated>>,
    /// Unpacked lean quad-mask pixel variant (`26-mandy`).
    quad_lean_unpacked: OnceLock<Option<Translated>>,
    /// Single-pass `MeshCorner` `vs_6_6` translation + `vertices_per_group` (`V7-L1`,
    /// populated strictly on legacy GPUs lacking mesh shaders; `None` if Tier-B needed).
    pub(crate) legacy_corner: OnceLock<Option<(Translated, u32)>>,
    /// Cached `hpairs::program_packs_outputs` result for vertex/mesh stages.
    packs_outputs: OnceLock<bool>,
    /// Part of the title's culling chain, by its program's name (`crate::cullfirst`).
    pub(crate) cull: bool,
    /// One of the title's final scene-composite pixel shaders (`crate::postfx`).
    pub(crate) composite: bool,
    /// The title's native temporal resolve pass (`CS_TAA2_Resolve`, `crate::gametaa`).
    pub(crate) taa2: bool,
    /// RT-off gloss stand-in layout (`crate::ambient::gloss`, never cached on disk).
    pub(crate) gloss: Option<crate::ambient::gloss::Layout>,
    /// RT-off indirect-light stand-in role (`crate::ambient`, never cached on disk).
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Cached per-shader rules + active replacement identity for `warm-manifest-v2.bin`.
    rules_hash: OnceLock<[u8; 32]>,
    counted: bool,
}

impl Drop for Shader {
    fn drop(&mut self) {
        if !self.counted {
            return;
        }
        use std::sync::atomic::Ordering::Relaxed;
        KEPT[0].fetch_sub(1, Relaxed);
        KEPT[1].fetch_sub(self.container.resident_len() as u64, Relaxed);
        if let Some(Some(translated)) = self.translated.get() {
            KEPT[2].fetch_sub(1, Relaxed);
            KEPT[3].fetch_sub(translated.dxil_resident_len() as u64, Relaxed);
        }
    }
}

impl Shader {
    /// Full BLAKE3 digest of this shader's console container bytes.
    #[inline]
    pub(crate) fn full_hash(&self) -> [u8; 32] {
        self.full_hash
    }

    /// Resident console container size in bytes (zero-I/O approximation for hold ordering).
    #[inline]
    pub(crate) fn container_resident_len(&self) -> usize {
        self.container.resident_len()
    }

    /// Loads this shader's console container bytes (`rr_raw` sibling translation),
    /// touching idle-eviction recency and verifying BLAKE3 if previously evicted.
    #[inline]
    pub(crate) fn container(&self) -> crate::memman::Code<'_> {
        self.last_used_s.store(crate::memman::now_s(), Ordering::Relaxed);
        let code = self.container.get(crate::memman::Kind::Container);
        if self.container_evicted.load(Ordering::Acquire)
            && !code.is_empty()
            && blake3::hash(&code).as_bytes() != &self.full_hash
        {
            tracing::error!(
                stage = self.stage,
                hash = %self.hash,
                "shader: evicted container failed BLAKE3 verification on reload; returning empty"
            );
            return crate::memman::Code::Borrowed(&[]);
        }
        code
    }

    /// Opt-in `LARP_MEM`: exposes spillable container and DXIL slots to the RAM manager.
    pub(crate) fn mem_parts(&self) -> [Option<(crate::memman::Kind, &crate::memman::Slot)>; 3] {
        use crate::memman::Kind;
        let container = self.container.slot().map(|s| (Kind::Container, s));
        let dxil = self.translated.get().and_then(Option::as_ref).and_then(|t| t.dxil.slot()).map(|s| (Kind::Dxil, s));
        let quad = self.quad.get().and_then(Option::as_ref).and_then(|t| t.dxil.slot()).map(|s| (Kind::Dxil, s));
        [container, dxil, quad]
    }

    /// Combines a precomputed `larp_shader::emit::rules_for` digest with the
    /// live `shader_replace::entry_identity` for this shader.
    #[inline]
    fn combine_rules_hash(&self, emit_rules: [u8; 32]) -> [u8; 32] {
        let _ = crate::hdr::hdr_enabled();
        let mut h = blake3::Hasher::new();
        h.update(&emit_rules);
        h.update(&crate::shader_replace::entry_identity(&self.hash, self.stage));
        *h.finalize().as_bytes()
    }

    /// Seeds `rules_hash` using a validated `created-rules.idx` `emit_rules`
    /// digest (still recomputing `shader_replace::entry_identity` live so
    /// replacement edits never go stale).
    #[inline]
    pub(crate) fn seed_emit_rules_hash(&self, emit_rules: [u8; 32]) -> [u8; 32] {
        *self.rules_hash.get_or_init(|| self.combine_rules_hash(emit_rules))
    }

    /// Computes `larp_shader::emit::rules_for(&container)` once, seeds
    /// `rules_hash`, and returns the raw `emit_rules` digest for persistence.
    pub(crate) fn compute_and_seed_emit_rules_hash(&self) -> [u8; 32] {
        let _ = crate::hdr::hdr_enabled();
        let container = self.container();
        let emit_rules = larp_shader::emit::rules_for(&container);
        let _ = self.rules_hash.get_or_init(|| self.combine_rules_hash(emit_rules));
        emit_rules
    }

    /// Per-shader translation rules + active replacement identity for `warm-manifest-v2.bin`.
    pub(crate) fn rules_hash(&self) -> [u8; 32] {
        *self.rules_hash.get_or_init(|| {
            let _ = crate::hdr::hdr_enabled();
            let container = self.container();
            self.combine_rules_hash(larp_shader::emit::rules_for(&container))
        })
    }

    /// Whether this vertex/mesh shader exports packed 16-bit pairs under the active `LARP_HALF_PAIRS` level.
    pub(crate) fn packs_outputs(&self) -> bool {
        if !matches!(self.stage, "vertex" | "mesh")
            || larp_shader::emit::hpairs::level() == larp_shader::emit::hpairs::Level::Off
        {
            return false;
        }
        *self.packs_outputs.get_or_init(|| {
            let container = self.container();
            !container.is_empty() && larp_shader::emit::hpairs::program_packs_outputs(&container)
        })
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash, sharded 32-way by first hash
/// byte to eliminate lock contention across parallel shader-compile workers.
const SHADER_SHARDS: usize = 32;
static SHADERS: [Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>>; SHADER_SHARDS] =
    [const { Mutex::new(None) }; SHADER_SHARDS];

#[inline]
fn shader_shard(key: &[u8; 32]) -> &'static Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> {
    &SHADERS[(key[0] as usize) & (SHADER_SHARDS - 1)]
}

/// Opt-in `LARP_MEM`: snapshot of all cached shaders without blocking active compiles.
pub(crate) fn mem_shaders() -> Option<Vec<Arc<Shader>>> {
    let mut out = Vec::new();
    for shard in &SHADERS {
        let g = shard.try_lock().ok()?;
        if let Some(m) = g.as_ref() {
            out.extend(m.values().cloned());
        }
    }
    Some(out)
}

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// Idle duration (seconds) before disk-backed shader containers and translated
/// DXIL bytecodes are BLAKE3-verified and evicted from RAM (`113-build-z3r0 0f0560b`).
pub(crate) const SHADER_IDLE_EVICT_S: u32 = 30;

#[inline]
pub(crate) fn shader_idle_eligible(now_s: u32, last_used_s: u32, idle_s: u32) -> bool {
    now_s.saturating_sub(last_used_s) >= idle_s
}

fn prove_once(proved: &std::sync::atomic::AtomicU8, reload: Option<&Reload>) -> bool {
    match proved.load(Ordering::Acquire) {
        1 => true,
        2 => false,
        _ => {
            let ok = reload.is_some_and(Reload::verify_disk);
            proved.store(if ok { 1 } else { 2 }, Ordering::Release);
            ok
        }
    }
}

fn evict_translated_dxil(t: &Translated, now_s: u32, idle_s: u32) -> u64 {
    if !shader_idle_eligible(now_s, t.last_used_s.load(Ordering::Relaxed), idle_s)
        || t.dxil.resident_len() == 0
        || !prove_once(&t.dxil_proved, t.reload.as_ref())
        || !shader_idle_eligible(now_s, t.last_used_s.load(Ordering::Relaxed), idle_s)
    {
        return 0;
    }
    t.dxil_evicted.store(true, Ordering::Release);
    t.dxil.evict_disk_backed()
}

/// Immediately drops RAM copies of all BLAKE3-verified disk-backed shader
/// containers and translated DXIL bytecodes (used under commit pressure or
/// initial post-warmup drain).
pub(crate) fn evict_disk_backed() {
    evict_idle_disk_backed(0);
}

/// Drops RAM copies of disk-backed shader containers (`created-shaders.bin`)
/// and translated DXIL bytecodes (`shader_cache`) that have been idle for at
/// least `idle_s` seconds and passed one-time BLAKE3 disk verification
/// (`113-build-z3r0 0f0560b`). Re-loads on demand with BLAKE3 verification.
pub(crate) fn evict_idle_disk_backed(idle_s: u32) {
    if matches!(std::env::var("LARP_KEEP_SHADER_RAM").ok().as_deref(), Some("1" | "true" | "on")) {
        return;
    }
    let Some(shaders) = mem_shaders() else { return };
    evict_shader_slice(&shaders, crate::memman::now_s(), idle_s);
}

fn evict_shader_slice(shaders: &[Arc<Shader>], now_s: u32, idle_s: u32) -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (mut freed_containers, mut freed_dxil, mut n_containers, mut n_dxil) = (0u64, 0u64, 0u64, 0u64);
    for shader in shaders {
        // Evict container only once translated (or failed to translate), idle
        // >= `idle_s`, and verified intact on disk via BLAKE3.
        if shader.translated.get().is_some()
            && shader_idle_eligible(now_s, shader.last_used_s.load(Relaxed), idle_s)
            && shader.container.resident_len() > 0
            && prove_once(&shader.container_proved, shader.container_reload.as_ref())
            && shader_idle_eligible(now_s, shader.last_used_s.load(Relaxed), idle_s)
        {
            shader.container_evicted.store(true, Ordering::Release);
            let n = shader.container.evict_disk_backed();
            if n > 0 {
                freed_containers += n;
                n_containers += 1;
                if shader.counted {
                    let _ = KEPT[1].try_update(Relaxed, Relaxed, |cur| Some(cur.saturating_sub(n)));
                }
            }
        }
        if let Some(Some(t)) = shader.translated.get() {
            let n = evict_translated_dxil(t, now_s, idle_s);
            if n > 0 {
                freed_dxil += n;
                n_dxil += 1;
                if shader.counted {
                    refund_evicted_dxil(n);
                }
            }
        }
        if let Some(Some(q)) = shader.quad.get() {
            let n = evict_translated_dxil(q, now_s, idle_s);
            if n > 0 {
                freed_dxil += n;
                n_dxil += 1;
            }
        }
        for extra in [&shader.unpacked, &shader.quad_unpacked, &shader.lists_unpacked, &shader.quad_lean_unpacked] {
            if let Some(Some(t)) = extra.get() {
                let n = evict_translated_dxil(t, now_s, idle_s);
                if n > 0 {
                    freed_dxil += n;
                    n_dxil += 1;
                }
            }
        }
        if let Some(Some((t, _))) = shader.legacy_corner.get() {
            let n = evict_translated_dxil(t, now_s, idle_s);
            if n > 0 {
                freed_dxil += n;
                n_dxil += 1;
            }
        }
    }
    let total = freed_containers + freed_dxil;
    if (idle_s == 0 && total > 0) || total >= (1 << 20) {
        tracing::info!(
            idle_s,
            containers_mb = freed_containers >> 20,
            containers = n_containers,
            dxil_mb = freed_dxil >> 20,
            dxil = n_dxil,
            total_mb = total >> 20,
            "shaders: evicted BLAKE3-verified idle payloads from RAM (LARP_KEEP_SHADER_RAM=1 to retain)"
        );
    }
    if idle_s == 0 {
        crate::shader_cache::log_legacy_cache_stats();
        // Release warmup-linked mesh+pixel DXIL bytecodes held in `MESH_LINK_CACHE`.
        host::clear_mesh_link_cache();
        // V3-4.5: Unmap sealed `ID3D12PipelineLibrary1` shards post-warmup (`-532 MB` RAM/WS;
        // transparently re-opens on rare post-warmup miss).
        blobs::evict_sealed_shards(0);
    }
    (freed_containers, freed_dxil)
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed_backed(stage, bytes, blake3::hash(bytes), None)
}

/// Like [`shader_hashed_backed`], with no on-disk container backing.
#[allow(dead_code)]
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    shader_hashed_backed(stage, bytes, full, None)
}

/// Like [`shader_hashed`], optionally attaching an immutable on-disk backing
/// (`created-shaders.bin` path + byte offset) so post-warmup RAM eviction can
/// drop the container bytes with zero disk writes.
fn shader_hashed_backed(
    stage: &'static str,
    bytes: &[u8],
    full: blake3::Hash,
    backing: Option<(Arc<std::path::Path>, u64)>,
) -> Arc<Shader> {
    shader_hashed_backed_with_cull(stage, bytes, full, backing, None)
}

/// Like [`shader_hashed_backed`], allowing indexed catalog loaders to supply a
/// precomputed `cullfirst` classification (e.g. `SHADER_FLAG_CULL_PIXEL` from
/// `created-shaders.idx`) so pixel containers are not re-scanned on boot.
fn shader_hashed_backed_with_cull(
    stage: &'static str,
    bytes: &[u8],
    full: blake3::Hash,
    backing: Option<(Arc<std::path::Path>, u64)>,
    known_cull: Option<bool>,
) -> Arc<Shader> {
    let key = *full.as_bytes();
    let mut shaders = shader_shard(&key).lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(key)
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = full.to_hex()[..16].to_owned();
            crate::cardzones::note_name(&hash, bytes);
            let composite = crate::postfx::is_composite(stage, &hash);
            let gloss = crate::ambient::gloss::layout(&hash, bytes);
            let cull = known_cull.unwrap_or_else(|| crate::cullfirst::of_container(stage, bytes));
            let container_reload = backing
                .as_ref()
                .map(|(path, offset)| Reload::of_container(Arc::clone(path), *offset, bytes.len(), key));
            Arc::new(Shader {
                stage,
                full_hash: key,
                hash,
                container: crate::memman::Spillable::disk_backed(bytes.to_vec(), Some(*full.as_bytes()), backing),
                container_reload,
                container_proved: std::sync::atomic::AtomicU8::new(0),
                container_evicted: std::sync::atomic::AtomicBool::new(false),
                last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
                translated: OnceLock::new(),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
                lists: OnceLock::new(),
                quad_lean: OnceLock::new(),
                unpacked: OnceLock::new(),
                quad_unpacked: OnceLock::new(),
                lists_unpacked: OnceLock::new(),
                quad_lean_unpacked: OnceLock::new(),
                legacy_corner: OnceLock::new(),
                packs_outputs: OnceLock::new(),
                cull,
                composite,
                taa2: stage == "compute" && crate::gametaa::is_resolve(bytes),
                gloss,
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                rules_hash: OnceLock::new(),
                counted: true,
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    /// Host DXIL bytecode (plain `Vec<u8>` when `LARP_MEM` is off; spillable when on).
    dxil: crate::memman::Spillable,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Only standalone mesh translations exceeding the 32 KiB D3D12 mesh output budget
    /// (`37-legend fc9bb4c`, `W8D-5`).
    pub(crate) link_mesh: bool,
    /// Direct BLAKE3-verified disk-cache DXIL reload metadata (`12-funk-larp e0e770e3`, `W9C-7`).
    reload: Option<Reload>,
    /// BLAKE3 disk-slice proof state for `dxil` (`0` = untried, `1` = verified, `2` = failed/none).
    dxil_proved: std::sync::atomic::AtomicU8,
    /// True once `dxil` RAM bytes were eligible and evicted to disk.
    dxil_evicted: std::sync::atomic::AtomicBool,
    /// Last `memman::now_s()` timestamp when `dxil` was used.
    last_used_s: std::sync::atomic::AtomicU32,
    /// Optional DXIL store provenance when `LARP_STORE_PROVENANCE=1` (`57-larp-more-better`).
    #[allow(dead_code)]
    pub(crate) store_provenance: Option<larp_shader::StoreProvenance>,
    /// Whether the console input contains any descriptor-backed `BvhNodes::Resource`
    /// `image_bvh*` site (checked only under `sites::host_no_rt()` for listed programs
    /// lacking both `SLOT_MEMORY` and `SLOT_RTAS`, so `walks_listed` stays fail-safe).
    pub(crate) has_bvh_resource: bool,
    /// Cached binding plan, computed once on demand when a host pipeline is actually kept.
    plan: OnceLock<Arc<host::Plan>>,
}

/// Verified shed-DXIL / container reload entry (`12-funk-larp e0e770e3`, `W9C-7`,
/// `113-build-z3r0 0f0560b`): reads only the backing slice on disk and accepts
/// it only when length and BLAKE3 digest match.
#[derive(Clone)]
struct Reload {
    path: Arc<std::path::Path>,
    offset: u64,
    len: usize,
    digest: [u8; 32],
}

impl Reload {
    fn of(path: Arc<std::path::Path>, dxil: &[u8]) -> Self {
        Self {
            path,
            offset: crate::shader_cache::DXIL_OFFSET,
            len: dxil.len(),
            digest: *blake3::hash(dxil).as_bytes(),
        }
    }

    fn of_container(path: Arc<std::path::Path>, offset: u64, len: usize, digest: [u8; 32]) -> Self {
        Self { path, offset, len, digest }
    }

    fn matches(&self, dxil: &[u8]) -> bool {
        dxil.len() == self.len && blake3::hash(dxil).as_bytes() == &self.digest
    }

    #[cfg(windows)]
    fn verify_disk(&self) -> bool {
        use std::os::windows::fs::FileExt;
        let Ok(file) = std::fs::File::open(&self.path) else {
            return false;
        };
        let mut buf = vec![0u8; self.len];
        let mut done = 0usize;
        while done < self.len {
            match file.seek_read(&mut buf[done..], self.offset + done as u64) {
                Ok(0) | Err(_) => return false,
                Ok(n) => done += n,
            }
        }
        blake3::hash(&buf).as_bytes() == &self.digest
    }

    #[cfg(not(windows))]
    fn verify_disk(&self) -> bool {
        false
    }
}

/// Single-flight map coalescing concurrent shed-DXIL reloads of the same translation.
type ReloadSlot = Arc<OnceLock<Option<Arc<[u8]>>>>;
static RELOADS: Mutex<Option<HashMap<usize, ReloadSlot>>> = Mutex::new(None);

fn coalesced_reload(key: usize, load: impl FnOnce() -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
    let slot = {
        let mut reloads = RELOADS.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(reloads.get_or_insert_with(HashMap::new).entry(key).or_default())
    };
    let bytes = slot.get_or_init(load).clone();
    let mut reloads = RELOADS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = reloads.as_mut()
        && map.get(&key).is_some_and(|cur| Arc::ptr_eq(cur, &slot))
    {
        map.remove(&key);
    }
    bytes
}

impl Translated {
    #[inline]
    pub(crate) fn dxil(&self) -> crate::memman::Code<'_> {
        self.last_used_s.store(crate::memman::now_s(), Ordering::Relaxed);
        let code = self.dxil.get(crate::memman::Kind::Dxil);
        if self.dxil_evicted.load(Ordering::Acquire)
            && !code.is_empty()
            && let Some(reload) = &self.reload
            && !reload.matches(&code)
        {
            tracing::error!(
                path = %reload.path.display(),
                expected_len = reload.len,
                actual_len = code.len(),
                "shader: evicted DXIL failed BLAKE3 verification on reload; returning empty"
            );
            return crate::memman::Code::Borrowed(&[]);
        }
        code
    }

    /// Single-flight BLAKE3-verified direct DXIL reload from the shader cache entry
    /// when resident bytes were evicted (`12-funk-larp e0e770e3`, `W9C-7`).
    /// Charges reloaded code bytes into `KEPT[3]` BEFORE any later eviction refund
    /// (`W22C-8`, `02-larpcity #1343`).
    #[allow(dead_code)]
    pub(crate) fn reload_verified_dxil(&self) -> Option<Arc<[u8]>> {
        self.last_used_s.store(crate::memman::now_s(), Ordering::Relaxed);
        if let Some(reload) = &self.reload {
            let key = std::ptr::from_ref(self) as usize;
            let loaded = coalesced_reload(key, || {
                let bytes = crate::shader_cache::reload_dxil_at(&reload.path)?;
                if reload.matches(&bytes) {
                    // Charge reloaded code before any subsequent eviction refund (`#1343`).
                    charge_reloaded_dxil(bytes.len() as u64);
                    Some(Arc::<[u8]>::from(bytes))
                } else {
                    None
                }
            });
            if loaded.is_some() {
                return loaded;
            }
        }
        let code = self.dxil();
        (!code.is_empty()).then(|| Arc::<[u8]>::from(&*code))
    }

    #[inline]
    pub(crate) fn dxil_len(&self) -> usize {
        self.dxil.len()
    }

    #[inline]
    pub(crate) fn dxil_resident_len(&self) -> usize {
        self.dxil.resident_len()
    }

    pub(crate) fn plan(&self) -> Arc<host::Plan> {
        self.plan.get_or_init(|| Arc::new(host::Plan::of(self))).clone()
    }

    fn seal_dxil(&mut self, cache_path: Option<std::path::PathBuf>) {
        let path_arc: Option<Arc<std::path::Path>> = cache_path.map(|p| Arc::from(p.into_boxed_path()));
        self.reload = path_arc.as_ref().map(|p| Reload::of(Arc::clone(p), &self.host.dxil));
        let backing = path_arc.map(|p| (p, crate::shader_cache::DXIL_OFFSET));
        self.dxil = crate::memman::Spillable::disk_backed(std::mem::take(&mut self.host.dxil), None, backing);
    }
}

impl Shader {
    /// A/B shader variant (`42-yotikz 3785751`, `W8E-2`): substitutes `shader-ab/<hash>.<stage>.dxil`
    /// while preserving the translation's host binding interface, named `<hash>~b`.
    fn ab_of(&self) -> Option<Arc<Shader>> {
        let code = crate::host::shader_ab::code(&self.hash, self.stage)?;
        let t = self.translated()?;
        if t.replaced {
            return None;
        }
        let mut host = t.host.clone();
        host.dxil = Vec::new();
        let translated = OnceLock::new();
        let _ = translated.set(Some(Translated {
            host,
            dxil: crate::memman::Spillable::new(code.to_vec()),
            used: t.used.clone(),
            stores: t.stores,
            stores_by_address: t.stores_by_address,
            stores_images: t.stores_images,
            threads: t.threads,
            replaced: false,
            link_mesh: false,
            reload: None,
            dxil_proved: std::sync::atomic::AtomicU8::new(0),
            dxil_evicted: std::sync::atomic::AtomicBool::new(false),
            last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
            store_provenance: None,
            has_bvh_resource: t.has_bvh_resource,
            plan: OnceLock::new(),
        }));
        Some(Arc::new(Shader {
            stage: self.stage,
            full_hash: self.full_hash,
            hash: format!("{}{}", self.hash, crate::host::shader_ab::B_SUFFIX),
            container: crate::memman::Spillable::empty(),
            container_reload: None,
            container_proved: std::sync::atomic::AtomicU8::new(0),
            container_evicted: std::sync::atomic::AtomicBool::new(false),
            last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
            translated,
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            quad_lean: OnceLock::new(),
            unpacked: OnceLock::new(),
            quad_unpacked: OnceLock::new(),
            lists_unpacked: OnceLock::new(),
            quad_lean_unpacked: OnceLock::new(),
            legacy_corner: OnceLock::new(),
            packs_outputs: OnceLock::new(),
            cull: self.cull,
            composite: self.composite,
            taa2: self.taa2,
            gloss: None,
            ambient: self.ambient,
            rules_hash: OnceLock::new(),
            counted: false,
        }))
    }
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        timed(
            &self.translated,
            || {
                let container = self.container();
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let mut dxil_cache_path = None;
                let force_space0 = crate::shader_replace::binds_space0_sampler(&self.hash, self.stage);
                let has_replacement = crate::shader_replace::has_file(&self.hash, self.stage);
                let with_lists = larp_shader::emit::direct_views() && has_replacement;
                let console_layout = larp_shader::emit::moves_user_data() && has_replacement;
                let parsed = parse_native_programs(&container);
                let done_listed = u64::from_str_radix(&self.hash, 16)
                    .is_ok_and(larp_shader::emit::sites::listed);
                let mut done = match &parsed {
                    Ok(programs) => translate_with_programs(
                        &container,
                        programs,
                        false,
                        force_space0,
                        with_lists,
                        console_layout,
                        false,
                        Some(done_listed),
                    )
                    .map(|(t, path)| {
                        dxil_cache_path = path;
                        t
                    }),
                    Err(e) => Err(e.clone()),
                };
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`), reusing the
                // single container parse above (`12-funk-larp e0e770e3`).
                let mut without = false;
                if let Err(e) = &done
                    && let Ok(programs) = parsed
                    && let Some(t) = untranslated_from_programs(programs, &self.hash, self.stage)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    dxil_cache_path = None;
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with. Optional
                // `LARP_SHADER_SAVE_HASH=h1,h2,...` restricts saving to matching shader hashes.
                if let Some(dir) = std::env::var_os("LARP_SHADER_SAVE") {
                    static SAVE_FILTER: OnceLock<Option<Vec<String>>> = OnceLock::new();
                    let filter = SAVE_FILTER.get_or_init(|| {
                        std::env::var("LARP_SHADER_SAVE_HASH").ok().map(|s| {
                            s.split(',')
                                .map(|h| h.trim().to_ascii_lowercase())
                                .filter(|h| !h.is_empty())
                                .collect::<Vec<_>>()
                        })
                    });
                    let allow = match filter {
                        Some(list) if !list.is_empty() => list.iter().any(|h| h.eq_ignore_ascii_case(&self.hash)),
                        _ => true,
                    };
                    if allow {
                        let dir = std::path::PathBuf::from(dir);
                        let _ = std::fs::create_dir_all(&dir);
                        let stem = format!("{}.{}", self.hash, self.stage);
                        let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &*container);
                        if let Ok(t) = &done {
                            let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                        }
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if t.replaced && let Some(stores) = blobs::replaced::classify(&t.host.dxil) {
                            match stores {
                                blobs::replaced::Stores::Buffer => {
                                    t.stores = true;
                                    t.stores_by_address = false;
                                    t.stores_images = false;
                                }
                                blobs::replaced::Stores::Image => {
                                    t.stores = false;
                                    t.stores_by_address = false;
                                    t.stores_images = true;
                                }
                                blobs::replaced::Stores::Mixed => {
                                    t.stores = true;
                                    t.stores_by_address = false;
                                    t.stores_images = true;
                                }
                            }
                        }
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    let backing = if t.replaced || without { None } else { dxil_cache_path.take() };
                    t.seal_dxil(backing);
                    let _ = crate::grc_flush::capture_last_direct_manifest_hex(&self.hash);
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.dxil_len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    // Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`), or for a replaced pixel
    /// program, its `.quad.dxil` variant (`shader_replace::quad_variant`, `W9B-6`).
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" {
                    return None;
                }
                let base = self.translated()?;
                if base.replaced {
                    match crate::shader_replace::quad_variant(&self.hash, self.stage, &base.host) {
                        Ok(host) => {
                            let mut t = Translated {
                                host,
                                dxil: crate::memman::Spillable::empty(),
                                used: base.used.clone(),
                                stores: base.stores,
                                stores_by_address: base.stores_by_address,
                                stores_images: base.stores_images,
                                threads: base.threads,
                                replaced: true,
                                link_mesh: false,
                                reload: None,
                                dxil_proved: std::sync::atomic::AtomicU8::new(0),
                                dxil_evicted: std::sync::atomic::AtomicBool::new(false),
                                last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
                                store_provenance: None,
                                has_bvh_resource: base.has_bvh_resource,
                                plan: OnceLock::new(),
                            };
                            t.seal_dxil(None);
                            tracing::debug!(
                                hash = %self.hash,
                                "quad mask variant: using replaced pixel program's .quad.dxil variant"
                            );
                            return Some(t);
                        }
                        Err(e) => {
                            tracing::warn!(
                                hash = %self.hash,
                                reason = %e,
                                "quad mask variant: no .quad.dxil for replaced pixel program; falling back to translation"
                            );
                        }
                    }
                }
                let container = self.container();
                if container.is_empty() {
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&container, true, false, false, false);
                drop(zone);
                match done {
                    Ok((mut t, path)) => {
                        t.seal_dxil(path);
                        let first = depth_first(&container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
    /// Pure translation of the console container without `shader_replace`,
    /// used only as a fallback if D3D12 refuses a pipeline built with a
    /// replaced shader (e.g. an incompatible third-party shader pack).
    pub(crate) fn unreplaced_translated(&self) -> Option<&Translated> {
        timed(&self.unreplaced, || {
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (unreplaced fallback)", "{} {}", self.stage, self.hash);
            let done = translate(&container, false, false, false, false);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unreplaced fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Single-pass `MeshCorner` `vs_6_6` translation for legacy GPUs lacking mesh
    /// shaders (`V7-L1`, `NM-2a`). Cached once per console mesh shader so root signatures,
    /// `Stage` binding plans, and graphics PSOs use the lowered VS's exact `user_data` and
    /// root descriptors with zero binding-parity mismatches. Returns `None` when the shader
    /// requires Tier-B `MeshExpand` compute fallback.
    pub(crate) fn legacy_corner(&self) -> Option<(&Translated, u32)> {
        if self.stage != "mesh" {
            return None;
        }
        self.legacy_corner
            .get_or_init(|| {
                let container = self.container();
                if container.is_empty()
                    || !larp_shader::emit::legacy::is_corner_eligible_container(&container)
                {
                    return None;
                }
                let res = crate::shader_cache::legacy_corner_cached(
                    &container,
                    crate::legacy::compat().bary_mode,
                    |bytes| {
                        let zone = larp_tracy::zone!("shader translation (legacy corner)", "{}", self.hash);
                        let corner = larp_shader::emit::legacy::translate_corner_mesh(bytes)
                            .map_err(|e| e.to_string())?;
                        drop(zone);
                        Ok((corner.vertex, corner.vertices_per_group))
                    },
                );
                match res {
                    Ok((vertex, vertices_per_group, cache_path)) => {
                        let used = parse_native_programs(&container)
                            .ok()
                            .and_then(|progs| {
                                progs
                                    .into_iter()
                                    .find(|p| p.stage == larp_shader::HwStage::Ms)
                                    .map(|p| p.used)
                            })
                            .unwrap_or_default();
                        let mut t = Translated {
                            host: vertex,
                            dxil: crate::memman::Spillable::empty(),
                            used,
                            stores: false,
                            stores_by_address: false,
                            stores_images: false,
                            threads: None,
                            replaced: false,
                            link_mesh: false,
                            reload: None,
                            dxil_proved: std::sync::atomic::AtomicU8::new(0),
                            dxil_evicted: std::sync::atomic::AtomicBool::new(false),
                            last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
                            store_provenance: None,
                            has_bvh_resource: false,
                            plan: OnceLock::new(),
                        };
                        t.seal_dxil(cache_path);
                        Some((t, vertices_per_group))
                    }
                    Err(why) => {
                        tracing::debug!(
                            hash = %self.hash,
                            reason = %why,
                            "MeshCorner rejected shader; falling back to Tier-B MeshExpand"
                        );
                        None
                    }
                }
            })
            .as_ref()
            .map(|(t, v)| (t, *v))
    }

    /// Unpromoted (`with_lists`) translation when a promoted multi-stage root
    /// signature exceeds 64 DWORDs (`Whiskey` lean fallback).
    pub(crate) fn lists_translated(&self) -> Option<&Translated> {
        timed(&self.lists, || {
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (lists lean)", "{} {}", self.stage, self.hash);
            let done = translate(&container, false, false, true, false);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: lean unpromoted form does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Unpromoted (`lean`) quad-mask pixel variant (`Whiskey` `host_shader_quad_unpromoted`).
    pub(crate) fn quad_unpromoted_translated(&self) -> Option<&Translated> {
        timed(&self.quad_lean, || {
            if self.stage != "pixel" {
                return None;
            }
            let base = self.translated()?;
            if base.replaced {
                if let Ok(host) = crate::shader_replace::quad_variant(&self.hash, self.stage, &base.host) {
                    let mut t = Translated {
                        host,
                        dxil: crate::memman::Spillable::empty(),
                        used: base.used.clone(),
                        stores: base.stores,
                        stores_by_address: base.stores_by_address,
                        stores_images: base.stores_images,
                        threads: base.threads,
                        replaced: true,
                        link_mesh: false,
                        reload: None,
                        dxil_proved: std::sync::atomic::AtomicU8::new(0),
                        dxil_evicted: std::sync::atomic::AtomicBool::new(false),
                        last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
                        store_provenance: None,
                        has_bvh_resource: base.has_bvh_resource,
                        plan: OnceLock::new(),
                    };
                    t.seal_dxil(None);
                    return Some(t);
                }
                tracing::debug!(
                    hash = %self.hash,
                    "quad mask variant (lean): no .quad.dxil for replaced pixel program; falling back to translation"
                );
            }
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (quad mask lean)", "{}", self.hash);
            let done = translate(&container, true, false, true, false);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        hash = %self.hash,
                        error = %e,
                        "quad mask variant (lean): does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Unpacked (`hpairs::Level::Off`) translation for stages paired with a replaced partner
    /// or non-triangle topology (`26-mandy 3b20bede0`).
    pub(crate) fn unpacked_translated(&self) -> Option<&Translated> {
        timed(&self.unpacked, || {
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (unpacked)", "{} {}", self.stage, self.hash);
            let force_space0 = crate::shader_replace::binds_space0_sampler(&self.hash, self.stage);
            let done = translate(&container, false, force_space0, false, true);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unpacked form does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Unpacked (`hpairs::Level::Off`) quad-mask pixel variant (`26-mandy 3b20bede0`).
    pub(crate) fn quad_unpacked_translated(&self) -> Option<&Translated> {
        timed(&self.quad_unpacked, || {
            if self.stage != "pixel" {
                return None;
            }
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (quad mask unpacked)", "{}", self.hash);
            let done = translate(&container, true, false, false, true);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        hash = %self.hash,
                        error = %e,
                        "quad mask variant (unpacked): does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Unpacked (`hpairs::Level::Off`) lean (`with_lists`) translation.
    pub(crate) fn lists_unpacked_translated(&self) -> Option<&Translated> {
        timed(&self.lists_unpacked, || {
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (lists unpacked)", "{} {}", self.stage, self.hash);
            let done = translate(&container, false, false, true, true);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: lean unpacked form does not translate"
                    );
                    None
                }
            }
        })
    }

    /// Unpacked (`hpairs::Level::Off`) lean quad-mask pixel variant.
    pub(crate) fn quad_unpromoted_unpacked_translated(&self) -> Option<&Translated> {
        timed(&self.quad_lean_unpacked, || {
            if self.stage != "pixel" {
                return None;
            }
            let container = self.container();
            if container.is_empty() {
                return None;
            }
            let zone = larp_tracy::zone!("shader translation (quad mask lean unpacked)", "{}", self.hash);
            let done = translate(&container, true, false, true, true);
            drop(zone);
            match done {
                Ok((mut t, path)) => {
                    t.seal_dxil(path);
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        hash = %self.hash,
                        error = %e,
                        "quad mask variant (lean unpacked): does not translate"
                    );
                    None
                }
            }
        })
    }
}

/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    if let Some(t) = cell.get() {
        return t.as_ref();
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t.as_ref()
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let first_dxil = first.translated()?.dxil();
    let mut host = match larp_shader::emit::quad_mask_ps(&first_dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let dxil = crate::memman::Spillable::new(std::mem::take(&mut host.dxil));
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        dxil,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        link_mesh: false,
        reload: None,
        dxil_proved: std::sync::atomic::AtomicU8::new(0),
        dxil_evicted: std::sync::atomic::AtomicBool::new(false),
        last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
        store_provenance: None,
        has_bvh_resource: false,
        plan: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        full_hash: first.full_hash,
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        container: crate::memman::Spillable::empty(),
        container_reload: None,
        container_proved: std::sync::atomic::AtomicU8::new(0),
        container_evicted: std::sync::atomic::AtomicBool::new(false),
        last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
        translated,
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
        lists: OnceLock::new(),
        quad_lean: OnceLock::new(),
        unpacked: OnceLock::new(),
        quad_unpacked: OnceLock::new(),
        lists_unpacked: OnceLock::new(),
        quad_lean_unpacked: OnceLock::new(),
        legacy_corner: OnceLock::new(),
        packs_outputs: OnceLock::new(),
        cull: first.cull,
        composite: first.composite,
        taa2: false,
        gloss: None,
        ambient: None,
        rules_hash: OnceLock::new(),
        counted: false,
    }))
}

/// Parses the console container once into its native programs (`12-funk-larp e0e770e3`).
fn parse_native_programs(container: &[u8]) -> Result<Vec<larp_shader::NativeProgram>, String> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string()),
        None => Ok(Vec::new()),
    }
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// reusing already-parsed native programs.
fn untranslated_from_programs(
    programs: Vec<larp_shader::NativeProgram>,
    hash: &str,
    stage: &str,
) -> Option<Translated> {
    use larp_shader::HwStage;
    let native = programs
        .iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    let listed = u64::from_str_radix(hash, 16).is_ok_and(larp_shader::emit::sites::listed);
    Some(native_half(host, programs, None, Some(listed)))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(
    container: &[u8],
    quad_masked: bool,
    force_space0: bool,
    with_lists: bool,
    unpacked: bool,
) -> Result<(Translated, Option<std::path::PathBuf>), String> {
    let programs = parse_native_programs(container)?;
    translate_with_programs(container, &programs, quad_masked, force_space0, with_lists, false, unpacked, None)
}

fn translate_with_programs(
    container: &[u8],
    programs: &[larp_shader::NativeProgram],
    quad_masked: bool,
    force_space0: bool,
    with_lists: bool,
    console_layout: bool,
    unpacked: bool,
    listed_hint: Option<bool>,
) -> Result<(Translated, Option<std::path::PathBuf>), String> {
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let (host, path, store_provenance) = if unpacked {
        let (h, p) = match (quad_masked, with_lists) {
            (true, true) => crate::shader_cache::host_shader_quad_unpromoted_unpacked_cached(container)?,
            (true, false) => crate::shader_cache::host_shader_quad_masked_unpacked_cached(container)?,
            (false, true) => crate::shader_cache::host_shader_with_lists_unpacked_cached(container, force_space0)?,
            (false, false) => crate::shader_cache::host_shader_unpacked_cached(container, force_space0)?,
        };
        (h, p, None)
    } else if !quad_masked && !with_lists && !console_layout && crate::shader_cache::store_provenance_enabled() {
        let (h, prov, p) = crate::shader_cache::host_shader_with_stores_cached(container, force_space0)?;
        (h, p, Some(prov))
    } else {
        let (h, p) = match (quad_masked, with_lists) {
            (true, true) => crate::shader_cache::host_shader_quad_unpromoted_cached(container)?,
            (true, false) => crate::shader_cache::host_shader_quad_masked_cached(container)?,
            (false, true) => crate::shader_cache::host_shader_with_lists_cached(container, force_space0, console_layout)?,
            (false, false) => crate::shader_cache::host_shader_cached_opts(container, force_space0, console_layout)?,
        };
        (h, p, None)
    };
    Ok((native_half(host, programs.to_vec(), store_provenance.flatten(), listed_hint), path))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(
    host: larp_shader::emit::HostShader,
    programs: Vec<larp_shader::NativeProgram>,
    store_provenance: Option<larp_shader::StoreProvenance>,
    listed_hint: Option<bool>,
) -> Translated {
    use larp_shader::HwStage;
    let has_bvh_resource = match listed_hint {
        Some(false) => false,
        _ if !larp_shader::emit::sites::host_no_rt()
            || host.root_srvs.contains(&larp_shader::emit::SLOT_MEMORY)
            || host
                .root_srvs
                .iter()
                .any(|&s| larp_shader::emit::sites::is_rtas_slot(s)) =>
        {
            false
        }
        None => true,
        Some(true) => programs.iter().any(|native| {
            matches!(
                native.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            ) && larp_shader::spill::build(native)
                .ok()
                .and_then(|spilled| {
                    larp_shader::resource::track(&spilled, &native.layout, native.stage, None).ok()
                })
                .map_or(true, |res| {
                    res.bvh
                        .iter()
                        .any(|&(_, kind)| matches!(kind, larp_shader::resource::BvhNodes::Resource))
                })
        }),
    };
    let (stores, stores_by_address, stores_images) = classify_stores(&programs);
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let link_mesh = host.stage == HwStage::Ms
        && match larp_shader::emit::mesh_link::needs_link(&host.dxil) {
            Ok(over) => over,
            Err(error) => {
                tracing::warn!(%error, "cannot inspect mesh declaration");
                false
            }
        };
    Translated {
        host,
        dxil: crate::memman::Spillable::empty(),
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        link_mesh,
        reload: None,
        dxil_proved: std::sync::atomic::AtomicU8::new(0),
        dxil_evicted: std::sync::atomic::AtomicBool::new(false),
        last_used_s: std::sync::atomic::AtomicU32::new(crate::memman::now_s()),
        store_provenance,
        has_bvh_resource,
        plan: OnceLock::new(),
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let container = shader.container();
    let Ok(c) = Container::parse(&container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| larp_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

const STORE_FLAGS_MAGIC: &[u8; 8] = b"LCSF\x01\x00\x00\x00";
const STORE_FLAGS_RECORD: usize = 33;

struct StoreFlagsCache {
    map: std::sync::RwLock<crate::host::FastMap<[u8; 32], u8>>,
    dirty: std::sync::atomic::AtomicBool,
    flushing: std::sync::Mutex<()>,
}

#[inline(always)]
const fn store_flags_disk_enabled() -> bool {
    true
}

fn store_flags_path() -> Option<std::path::PathBuf> {
    store_flags_disk_enabled().then(|| blobs::dir().map(|d| d.join("store_flags_v1.bin"))).flatten()
}

fn decode_store_flags(bytes: &[u8]) -> crate::host::FastMap<[u8; 32], u8> {
    let mut map = crate::host::FastMap::default();
    if bytes.len() < STORE_FLAGS_MAGIC.len() || &bytes[..STORE_FLAGS_MAGIC.len()] != STORE_FLAGS_MAGIC {
        return map;
    }
    let body = &bytes[STORE_FLAGS_MAGIC.len()..];
    map.reserve(body.len() / STORE_FLAGS_RECORD);
    for rec in body.chunks_exact(STORE_FLAGS_RECORD) {
        if let Ok(key) = <[u8; 32]>::try_from(&rec[..32]) {
            map.insert(key, rec[32]);
        }
    }
    map
}

fn encode_store_flags(entries: &[([u8; 32], u8)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(STORE_FLAGS_MAGIC.len() + entries.len() * STORE_FLAGS_RECORD);
    out.extend_from_slice(STORE_FLAGS_MAGIC);
    for &(key, bits) in entries {
        out.extend_from_slice(&key);
        out.push(bits);
    }
    out
}

static STORE_FLAGS_CACHE: OnceLock<StoreFlagsCache> = OnceLock::new();

fn store_flags_cache() -> &'static StoreFlagsCache {
    STORE_FLAGS_CACHE.get_or_init(|| {
        let map = store_flags_path()
            .and_then(|p| std::fs::read(&p).ok())
            .map(|b| decode_store_flags(&b))
            .unwrap_or_default();
        if !map.is_empty() {
            tracing::info!(entries = map.len(), "pipeline store flags: loaded from cache (LARP_STORE_FLAGS_CACHE=1)");
        }
        StoreFlagsCache {
            map: std::sync::RwLock::new(map),
            dirty: std::sync::atomic::AtomicBool::new(false),
            flushing: std::sync::Mutex::new(()),
        }
    })
}

/// Persists newly classified GFX10 store-flag entries (`[u8; 32] -> u8`) beside
/// the pipeline blob cache so subsequent boots skip `gfx10::decode` + `quicksort`.
pub(crate) fn flush_store_flags_cache() {
    let Some(cache) = STORE_FLAGS_CACHE.get() else { return };
    if !cache.dirty.swap(false, Ordering::AcqRel) {
        return;
    }
    let Some(path) = store_flags_path() else { return };
    let _guard = cache.flushing.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 32], u8)> = {
        let r = cache.map.read().unwrap_or_else(|e| e.into_inner());
        r.iter().map(|(&k, &v)| (k, v)).collect()
    };
    let bytes = encode_store_flags(&entries);
    let tmp = path.with_extension("bin.tmp");
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::write(&tmp, &bytes).is_ok() {
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&path);
            if std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
                cache.dirty.store(true, Ordering::Release);
            }
        }
    } else {
        cache.dirty.store(true, Ordering::Release);
    }
}

/// Single-pass GFX10 instruction decode computing `(stores, stores_by_address,
/// stores_images)` across `programs` instead of decoding every program three
/// times (`VIctory-xmem` `c7878cd`, adapted to ButterCream's exact 3 flags).
/// Memoized per program bytecode hash in memory AND persisted in `store_flags_v1.bin`
/// beside the pipeline cache; uses `gfx10::writes` single-pass reachable walk (`40-delusion 214f32a`, `W8D-6`)
/// so cold cache misses skip building a full `Vec<Instruction>`.
fn classify_stores(programs: &[larp_shader::NativeProgram]) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Writes, writes};
    if programs.is_empty() {
        return (true, true, true);
    }
    let cache = store_flags_cache();
    let mut flags = (false, false, false);
    for program in programs {
        // SAFETY: `program.code` is a contiguous slice of plain integer words.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                program.code.as_ptr().cast::<u8>(),
                std::mem::size_of_val(program.code.as_slice()),
            )
        };
        let key = *blake3::hash(bytes).as_bytes();
        let bits = if let Some(&cached) = cache.map.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            cached
        } else {
            let w = writes(&program.code).unwrap_or(Writes::UNKNOWN);
            let b = u8::from(w.buffer) | (u8::from(w.address) << 1) | (u8::from(w.image) << 2);
            cache.map.write().unwrap_or_else(|e| e.into_inner()).insert(key, b);
            cache.dirty.store(true, Ordering::Release);
            b
        };
        flags.0 |= (bits & 1) != 0;
        flags.1 |= (bits & 2) != 0;
        flags.2 |= (bits & 4) != 0;
        if flags == (true, true, true) {
            return flags;
        }
    }
    flags
}

#[cfg(test)]
fn stores(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[cfg(test)]
fn stores_images(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Mimg) && i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"))
    })
}

#[cfg(test)]
fn stores_by_address(program: &larp_shader::NativeProgram) -> bool {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
            }
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// Its A/B variant's (`crate::host::shader_ab`, `W8E-2`), where a stage has `shader-ab/` code.
    ab: OnceLock<Option<Arc<make::Pending>>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
    /// Runtime Depth-of-Field action when `LARP_DOF=0` (`57-larp-more-better af6892c`, W11E+-2).
    dof_action: crate::tonemap::dof::Action,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// Whether this title pipeline was intentionally left out by policy
/// (e.g. `LARP_AMD_SKIP_LENS_PREPASS`, `AMD_RDNA2_FAULTING_SHADERS`,
/// `LARP_LEAVE_OUT`, or RT-off skips) rather than missing or failing to build.
#[inline]
pub(crate) fn is_left_out(this: This) -> bool {
    !this.is_null() && pipeline(this).host.is_left_out().is_some()
}

/// Monotonic invalidation epoch bumped whenever a title pipeline is released
/// or a host pipeline is evicted (`make::take_back_for_pressure`, `make::trim_unused`).
/// Allows `draw::State` to validate its cached `HostPipeline` pointer in one load.
static INVALIDATION_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[inline(always)]
pub(crate) fn invalidation_epoch() -> u64 {
    let base = INVALIDATION_EPOCH.load(std::sync::atomic::Ordering::Acquire) << 2;
    let dof_bits = if crate::tonemap::dof::enabled() {
        1
    } else if dof_skip_composite_ready() {
        2
    } else {
        0
    };
    base | dof_bits
}

#[inline]
pub(crate) fn bump_invalidation_epoch() {
    INVALIDATION_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

static DOF_SKIP_COMPOSITE: OnceLock<Arc<make::Pending>> = OnceLock::new();

#[inline]
fn dof_skip_composite_ready() -> bool {
    DOF_SKIP_COMPOSITE.get().is_some_and(|p| make::peek(p).is_some())
}

#[inline]
fn dof_is_skipped(p: &Pipeline) -> bool {
    use crate::tonemap::dof::{Action, enabled, should_skip};
    p.dof_action != Action::Keep && should_skip(p.dof_action, enabled(), dof_skip_composite_ready())
}

#[inline]
fn dof_substitute_pending(p: &Pipeline) -> Option<&'static Arc<make::Pending>> {
    use crate::tonemap::dof::{Action, enabled};
    if p.dof_action == Action::SubstituteSkipComposite && !enabled() {
        DOF_SKIP_COMPOSITE.get()
    } else {
        None
    }
}

/// True when `this` is non-null and its first shader's hash matches `hash`.
#[inline]
pub(crate) fn first_program_is(this: This, hash: &str) -> bool {
    !this.is_null() && pipeline(this).host.shaders().first().is_some_and(|s| s.hash == hash)
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
#[allow(dead_code)]
#[inline]
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    bound_first(this, p);
}

/// Single-dereference bind + non-blocking host-pipeline peek for `State::set_pipeline`:
/// logs first bind via `bound_first`, rejects builder / skipped pipelines, and returns
/// the ready `HostPipeline` if already asked and made.
#[inline]
pub(crate) fn bind_and_peek(this: This) -> Option<&'static host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if !p.bound.load(std::sync::atomic::Ordering::Relaxed) {
        bound_first(this, p);
    }
    if p.builder {
        return None;
    }
    if has_skip_pipelines() && skipped_shader(p.host.shaders()).is_some() {
        return None;
    }
    if dof_is_skipped(p) {
        return None;
    }
    if let Some(sub) = dof_substitute_pending(p)
        && let Some(made) = make::peek_for_bind(sub)
    {
        return Some(made);
    }
    if crate::host::shader_ab::on()
        && crate::host::shader_ab::second()
        && let Some(ab) = p.ab.get_or_init(|| ab_variant(p))
        && let Some(made) = make::ab_ready(ab)
    {
        return Some(made);
    }
    make::peek_for_bind(&p.host)
}

#[cold]
#[inline(never)]
fn bound_first(this: This, p: &Pipeline) {
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in p.host.shaders() {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[inline]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if dof_is_skipped(p) {
        return None;
    }
    if let Some(sub) = dof_substitute_pending(p)
        && let Some(made) = make::ready(sub)
    {
        return Some(made);
    }
    if crate::host::shader_ab::on()
        && crate::host::shader_ab::second()
        && !p.builder
        && let Some(ab) = p.ab.get_or_init(|| ab_variant(p))
        && let Some(made) = make::ab_ready(ab)
    {
        return Some(made);
    }
    make::ready(&p.host)
}

/// Builds the A/B variant `Pending` for `p` if any of its stages has an entry in `shader-ab/`.
fn ab_variant(p: &Pipeline) -> Option<Arc<make::Pending>> {
    let base_shaders = p.host.shaders();
    let shaders: Vec<Arc<Shader>> = base_shaders
        .iter()
        .map(|s| s.ab_of().unwrap_or_else(|| s.clone()))
        .collect();
    if shaders.iter().zip(base_shaders).all(|(a, s)| Arc::ptr_eq(a, s)) {
        return None;
    }
    Some(make::shared(make::Pending::ab_of(&p.host, shaders)))
}

/// Non-blocking peek of a title pipeline's host pipeline: returns `Some` only
/// if already made, without queuing, waiting, or advancing drop tracking (`#1642`).
#[inline]
pub(crate) fn peek_host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if dof_is_skipped(p) {
        return None;
    }
    if let Some(sub) = dof_substitute_pending(p)
        && let Some(made) = make::peek(sub)
    {
        return Some(made);
    }
    make::peek(&p.host)
}

/// Combined single-dereference fast path for draws/dispatches/indirects:
/// checks non-null, `!builder`, `!is_skipped`, and `make::ready(&p.host)` in
/// one pointer load instead of three separate lookups.
#[inline]
pub(crate) fn resolve_ready<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if p.builder {
        return None;
    }
    if has_skip_pipelines() && skipped_shader(p.host.shaders()).is_some() {
        #[cfg(feature = "diagnostics")]
        note_drop(this);
        return None;
    }
    if dof_is_skipped(p) {
        #[cfg(feature = "diagnostics")]
        note_drop(this);
        return None;
    }
    if let Some(sub) = dof_substitute_pending(p)
        && let Some(made) = make::ready(sub)
    {
        return Some(made);
    }
    if crate::host::shader_ab::on()
        && crate::host::shader_ab::second()
        && let Some(ab) = p.ab.get_or_init(|| ab_variant(p))
        && let Some(made) = make::ab_ready(ab)
    {
        return Some(made);
    }
    let ready = make::ready(&p.host);
    #[cfg(feature = "diagnostics")]
    if ready.is_none() {
        note_drop(this);
    }
    ready
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Host pipelines queued and not made yet, plus those being made right now
/// (prevents `Drop PSO w/ 0 being made` misattribution when compiles are active).
pub(crate) fn making() -> u64 {
    make::waiting() + make::making_now()
}

/// True when `this`'s quad mask variant is currently queued or compiling.
pub(crate) fn quad_variant_on_its_way(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let p = pipeline(this);
    p.quad.get().is_some_and(make::is_on_its_way)
}

/// Polls active pipeline compiles for runaway wall-time / commit growth (`Q-2.2`).
pub(crate) fn check_runaway_compiles() {
    make::check_runaway_compiles();
}

/// Called on each presented frame to attribute frame stutters caused while
/// compiling on-demand in-use pipelines.
#[inline]
pub(crate) fn on_frame_presented(dt_us: u32) {
    make::on_frame_presented(dt_us);
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Total background PSO compiles still unstarted, handing off, queued, or
/// in-flight (`BG_GFX` + `BG_COMPUTE` + `WAITING`).
pub(crate) fn bg_gfx_pending_count() -> usize {
    make::bg_gfx_pending_count()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

/// The title's fog and haze composite: with hardware ray tracing off its fog
/// is lit by unblocked sky light indoors (`LARP_RT_OFF_FOG`: default `indoors`
/// keeps it outdoors for volumetric clouds/haze and skips dispatch indoors;
/// `1`/`keep` always keeps; `0`/`skip` drops unconditionally).
const RT_OFF_FOG: &str = "577248728544d74b";

/// The two sky-gather ray-distance programs (`Primary_GatherVBuffer_WithFar`
/// and follow-up) and where each writes ray distances (`LARP_RT_OFF_SKY_GATHER`).
const RT_OFF_SKY_GATHER: [(&str, (u8, u32)); 2] = [("3592426e3e9142d8", (1, 120)), ("cfd83392ec9ae408", (1, 96))];

pub(crate) fn sky_gather_slot(hash: &str) -> Option<(u8, u32)> {
    RT_OFF_SKY_GATHER.iter().find(|(h, _)| *h == hash).map(|&(_, at)| at)
}

pub(crate) fn sky_gather_share_now() -> Option<f32> {
    (!crate::rt::active() && gather() != Gather::Kept)
        .then(|| sky_gather_share(false, gather(), crate::ambient::indoor_weight))
}

fn sky_gather_share(rt_active: bool, gather: Gather, indoors: impl FnOnce(f32, f32) -> f32) -> f32 {
    if rt_active {
        return 0.0;
    }
    match gather {
        Gather::Kept => 0.0,
        Gather::LeftOut => 1.0,
        Gather::Indoors { full, none, most } => indoors(full, none) * most,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Gather {
    Kept,
    LeftOut,
    Indoors { full: f32, none: f32, most: f32 },
}

fn parse_gather(set: Option<&str>) -> Gather {
    let usual = Gather::Indoors { full: 0.9, none: 0.6, most: 0.85 };
    let Some(set) = set.map(str::trim).filter(|v| !v.is_empty()) else {
        return usual;
    };
    if set == "1" || set.eq_ignore_ascii_case("keep") {
        return Gather::Kept;
    }
    if set.eq_ignore_ascii_case("skip") || set == "0" {
        return Gather::LeftOut;
    }
    let Some(rest) = set.strip_prefix("indoors") else {
        return usual;
    };
    let parts: Vec<Option<f32>> = rest.trim_start_matches(':').split(',').map(|v| v.trim().parse::<f32>().ok()).collect();
    let unit = |v: f32| (0.0..=1.0).contains(&v);
    let (full, none, most) = match parts.as_slice() {
        [Some(full)] => (*full, full * 0.3, 0.85),
        [Some(full), Some(none)] => (*full, *none, 0.85),
        [Some(full), Some(none), Some(most)] => (*full, *none, *most),
        _ => return usual,
    };
    if unit(full) && unit(most) && (0.0..=full).contains(&none) {
        Gather::Indoors { full, none, most }
    } else {
        usual
    }
}

fn gather() -> Gather {
    static SET: OnceLock<Gather> = OnceLock::new();
    *SET.get_or_init(|| parse_gather(std::env::var("LARP_RT_OFF_SKY_GATHER").ok().as_deref()))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FogMode {
    /// Default (`unset`, `indoors`, `auto`): build normally, keep outdoors, skip dispatch indoors.
    Indoors,
    /// `LARP_RT_OFF_FOG=1` or `keep`: always keep (even indoors).
    Keep,
    /// `LARP_RT_OFF_FOG=0` or `skip`: legacy kill-switch, unconditionally drop.
    Skip,
}

impl FogMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Indoors => "indoors",
            Self::Keep => "keep",
            Self::Skip => "skip",
        }
    }
}

fn parse_rt_off_fog(set: Option<&str>) -> FogMode {
    let Some(set) = set.map(str::trim).filter(|v| !v.is_empty()) else {
        return FogMode::Indoors;
    };
    if set == "1" || set.eq_ignore_ascii_case("keep") {
        FogMode::Keep
    } else if set == "0" || set.eq_ignore_ascii_case("skip") {
        FogMode::Skip
    } else if set.eq_ignore_ascii_case("indoors") || set.eq_ignore_ascii_case("auto") {
        FogMode::Indoors
    } else {
        FogMode::Indoors
    }
}

fn rt_off_fog_mode() -> FogMode {
    static MODE: OnceLock<FogMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_rt_off_fog(std::env::var("LARP_RT_OFF_FOG").ok().as_deref());
        tracing::info!(
            mode = mode.as_str(),
            "RT off: fog composite 577248728544d74b mode (LARP_RT_OFF_FOG=indoors|auto|1|keep|0|skip)"
        );
        mode
    })
}

fn rt_off_left_out(hash: &str, rt_expected_on: bool, mode: FogMode) -> bool {
    !rt_expected_on && mode == FogMode::Skip && hash == RT_OFF_FOG
}

fn rt_off_fog_skip_dispatch_for(
    hash: &str,
    rt_active: bool,
    mode: FogMode,
    indoors: impl FnOnce(f32, f32) -> f32,
) -> bool {
    !rt_active && mode == FogMode::Indoors && hash == RT_OFF_FOG && indoors(0.9, 0.6) > 0.5
}

/// Whether a compute dispatch of `hash` should be skipped right now because hardware
/// ray tracing is off, `LARP_RT_OFF_FOG` is in `indoors` mode, and the view is indoors.
#[inline]
pub(crate) fn rt_off_fog_skip_dispatch(hash: &str) -> bool {
    if hash != RT_OFF_FOG || crate::rt::active() || rt_off_fog_mode() != FogMode::Indoors {
        return false;
    }
    let skip = rt_off_fog_skip_dispatch_for(hash, false, FogMode::Indoors, crate::ambient::indoor_weight);
    if skip {
        static SAID_SKIP: std::sync::Once = std::sync::Once::new();
        SAID_SKIP.call_once(|| {
            tracing::info!(
                "RT off: fog composite 577248728544d74b skipped indoors (LARP_RT_OFF_FOG=1 keeps always)"
            );
        });
    } else {
        static SAID_KEEP: std::sync::Once = std::sync::Once::new();
        SAID_KEEP.call_once(|| {
            tracing::info!(
                "RT off: fog composite 577248728544d74b kept outdoors (clouds and aerial haze active)"
            );
        });
    }
    skip
}

fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    if let Some(shader) = shaders.iter().find(|s| s.hash == RT_OFF_FOG)
        && rt_off_left_out(&shader.hash, crate::rt::expected_on(), rt_off_fog_mode())
    {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                "RT off: fog composite 577248728544d74b unconditionally dropped (LARP_RT_OFF_FOG=0|skip)"
            );
        });
        return Some(shader.hash.as_str());
    }
    if crate::cullfirst::on() && shaders.iter().any(|shader| shader.cull) {
        return None;
    }
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[inline(always)]
fn has_skip_pipelines() -> bool {
    // 0 = uninitialized, 1 = none (common fast path), 2 = configured.
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    if !crate::rt::expected_on() && rt_off_fog_mode() == FogMode::Skip {
        return true;
    }
    match STATE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => has_skip_pipelines_init(&STATE),
    }
}

#[cold]
#[inline(never)]
fn has_skip_pipelines_init(state: &std::sync::atomic::AtomicU8) -> bool {
    let any = !parse_skip_hashes(&std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default()).is_empty();
    state.store(if any { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
    any
}

#[inline]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && {
        let p = pipeline(this);
        (has_skip_pipelines() && skipped_shader(p.host.shaders()).is_some()) || dof_is_skipped(p)
    }
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p.host.shaders())
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| dof_is_skipped(p).then(|| "depth of field disabled (LARP_DOF=0)".to_owned()))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in p.host.shaders() {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    rt0_blend: bool,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let builder = of_builder(&shaders);
    let host = make::Pending::new(shaders, graphics);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || host.shaders().is_empty() {
        Arc::new(host)
    } else {
        for s in host.shaders() {
            record.shader(s);
        }
        created::note(host.key(), &record, host.shaders());
        make::created(host)
    };
    let dof_action = crate::tonemap::dof::action_for_hashes(
        host.shaders().iter().map(|s| s.hash.as_str()),
        rt0_blend,
    );
    if !builder
        && host.shaders().len() == 1
        && host.shaders()[0].hash == crate::tonemap::dof::SKIP_COMPOSITE_HASH
    {
        let _ = DOF_SKIP_COMPOSITE.set(Arc::clone(&host));
    }
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        ab: OnceLock::new(),
        builder,
        dof_action,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, false, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        false,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut rt0_blend = false;
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the 24-byte shader
            // subobject fits in `desc.stream`, with its `Bytecode` at +8.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        if kind == 8 {
            // SAFETY: `subobject_end` verified `4 + size_of::<D3D12_BLEND_DESC>()` fits in `desc.stream`.
            let blend = unsafe {
                desc.stream
                    .add(at + 4)
                    .cast::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>()
                    .read_unaligned()
            };
            rt0_blend = blend.RenderTarget[0].BlendEnable.as_bool();
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(graphics.intern()), rt0_blend, record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    let remaining = object::release_boxed::<Pipeline>(this);
    if remaining == 0 {
        bump_invalidation_epoch();
    }
    remaining
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

pub(crate) mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
pub use blobs::{
    WarmDriverBlobsMode, parse_warm_driver_blobs_mode, warm_driver_blobs_mark,
    warm_driver_blobs_mode,
};
mod catalog;
mod created;
mod drivercomp;
pub use drivercomp::set_intel_hybrid_ecore_mask;
pub(crate) mod host;
pub mod timeleft;

/// Charges reloaded DXIL bytes into `KEPT[3]` before eviction refund (`W22C-8`, `#1343`).
#[inline]
pub(crate) fn charge_reloaded_dxil(bytes: u64) {
    if bytes > 0 {
        KEPT[3].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Refunds evicted DXIL bytes from `KEPT[3]` saturating at zero (`W22C-8`, `#1343`).
#[inline]
pub(crate) fn refund_evicted_dxil(bytes: u64) {
    if bytes > 0 {
        let _ = KEPT[3].try_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |cur| Some(cur.saturating_sub(bytes)),
        );
    }
}
pub(crate) mod make;
mod manifest;
pub(crate) mod opening;
pub mod precompile;
pub(crate) mod recent;
pub(crate) mod roots;
pub use make::{
    making_on_this_thread, on_preload_exit, preload_done, prewarm_for_hashes,
    set_distant_rt_shadows, set_nv_shader_heap_mb,
};
pub(crate) use make::set_driver_version;
pub(crate) mod samplers;

/// Compiles recorded shaders and pipelines into the cache offline
/// (`larp precompile [--used-only]`).
pub fn precompile(used_only: bool) -> Result<u64, &'static str> {
    make::precompile(used_only)
}

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// Periodic 1-second hook for `LARP_PIPELINES_RELEASE` memory-pressure PSO release.
pub(crate) fn pressure_pass() {
    make::pressure_pass();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines or long host GPU waits it is fed
/// ([`make`] + [`crate::host::register_watchdog_heartbeat_addr`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
    // SAFETY: `at` is the title's watchdog heartbeat counter pointer registered by `larp-loader`.
    unsafe { crate::host::register_watchdog_heartbeat_addr(at) };
}

/// Feeds the title's watchdog heartbeat once during long host GPU waits (`host::card_wait_feeds`).
#[allow(dead_code)]
pub(crate) fn card_wait_feeds() {
    make::card_wait_feeds();
}

/// Set once `frame_render_phases_create` detour is installed (`01-vodka b419376` /
/// `02-larpcity #6236`): unlocks main-menu input during startup warmup while the
/// render-phase barrier still holds world entry until all queued pipelines finish.
static PHASE_WAIT_INSTALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn force_menu_input_hold() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("LARP_MENU_INPUT_HOLD")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
    })
}

fn gate_menu_input(startup_active: bool, phase_wait_installed: bool, force_hold: bool) -> bool {
    startup_active && (force_hold || !phase_wait_installed)
}

/// Whether the title is kept at its menu while its pipelines are made.
/// When `frame_render_phases_create` is hooked, main-menu input is unlocked
/// immediately while `wait_until_all_made()` still guards world entry.
pub fn holding_input() -> bool {
    gate_menu_input(
        make::holding_input(),
        PHASE_WAIT_INSTALLED.load(std::sync::atomic::Ordering::Acquire),
        force_menu_input_hold(),
    )
}

/// Whether startup or pre-world pipeline compilation is currently active,
/// even after `frame_render_phases_create` unlocks main-menu input or
/// `PHASES_DONE` flips while pre-world queues are still draining (`BNT-133`).
pub fn compiling_or_holding_input() -> bool {
    make::compiling_or_holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// Notes that `frame_render_phases_create` is hooked (`09-darner 8741ec24` +
/// `01-vodka b419376` / `02-larpcity #6236` responsive startup menu input).
pub fn render_phases_hooked() {
    PHASE_WAIT_INSTALLED.store(true, std::sync::atomic::Ordering::Release);
    make::render_phases_hooked();
}

/// Whether the title's render phases are built (`make::render_phases_ready`).
pub(crate) fn render_phases_ready() -> bool {
    make::render_phases_ready()
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    host::arm_half_pairs_pairing();
    blobs::prepare_host();
}

/// Set on process shutdown ([`save_pipeline_cache`]) so background maintenance
/// threads (`cacheprune`) stop immediately.
static EXITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn exiting() -> bool {
    EXITING.load(Ordering::Relaxed)
}

/// Registers a one-shot callback invoked when startup pipeline warmup hold ends
/// (used by `pgo-generate` builds to reset LLVM profile counters before gameplay).
pub use make::on_warm_hold_ended;

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    EXITING.store(true, Ordering::Release);
    blobs::end();
    crate::shader_cache::flush();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}

#[cfg(test)]
mod stream_tests {
    use super::{PIPELINE_IIDS, StreamDesc, create_stream, release, subobject_data_size, subobject_end};

    #[test]
    fn create_stream_reads_unaligned_shader_bytecode_without_ub() {
        #[repr(align(8))]
        struct Backing([u8; 32]);
        for offset in [1usize, 4usize] {
            let mut backing = Backing([0u8; 32]);
            let subobject = &mut backing.0[offset..offset + 24];
            subobject[0..4].copy_from_slice(&1u32.to_le_bytes());
            let desc = StreamDesc { size: 24, stream: subobject.as_ptr() };
            let mut out = std::ptr::null();
            let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out);
            assert_eq!(hr, 0, "offset {offset}: expected S_OK");
            assert!(!out.is_null());
            assert_eq!(release(out), 0);
        }
    }

    #[test]
    fn stream_subobject_bounds_allow_only_missing_final_padding() {
        assert_eq!(subobject_data_size(8, 336), 332);
        assert_eq!(subobject_data_size(17, 16), 12);
        assert_eq!(subobject_end(0, 336, 332, 336), Some(336));
        assert_eq!(subobject_end(0, 336, 332, 332), Some(332));
        assert_eq!(subobject_end(0, 16, 12, 12), Some(12));
        assert_eq!(subobject_end(0, 336, 332, 333), None);
        assert_eq!(subobject_end(0, 16, 12, 15), None);
        assert_eq!(subobject_end(usize::MAX, 8, 4, usize::MAX), None);
    }

    #[test]
    fn classify_stores_matches_reference_passes() {
        use larp_shader::{HwStage, NativeProgram, native::StageIo};
        let prog = |words: &[u32]| NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let check = |programs: &[NativeProgram]| {
            let expected = (
                programs.is_empty() || programs.iter().any(super::stores),
                programs.is_empty() || programs.iter().any(super::stores_by_address),
                programs.is_empty() || programs.iter().any(super::stores_images),
            );
            assert_eq!(super::classify_stores(programs), expected);
        };
        check(&[]);
        // s_endpgm
        check(&[prog(&[0xBF81_0000])]);
        // MUBUF buffer_store_dword + s_endpgm
        check(&[prog(&[0xE070_0000, 0, 0xBF81_0000])]);
        // GLOBAL store + s_endpgm
        check(&[prog(&[0xDC70_8000, 0, 0xBF81_0000])]);
        // MIMG image_store + s_endpgm
        check(&[prog(&[0xF020_0000, 0, 0xBF81_0000])]);
        // SOP1 s_setpc_b64 + s_endpgm
        check(&[prog(&[0xBE80_1D00, 0xBF81_0000])]);
        // Combined multi-program
        check(&[prog(&[0xE070_0000, 0, 0xBF81_0000]), prog(&[0xF020_0000, 0, 0xBF81_0000])]);
        // Truncated/undecodable code
        let bad = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 0,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: vec![0xFF, 0xFF],
        };
        check(&[bad]);
    }

    #[test]
    fn store_flags_disk_roundtrip() {
        let k1 = [0x11u8; 32];
        let k2 = [0x22u8; 32];
        let bytes = super::encode_store_flags(&[(k1, 0b101), (k2, 0b011)]);
        let decoded = super::decode_store_flags(&bytes);
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded.get(&k1), Some(&0b101));
        assert_eq!(decoded.get(&k2), Some(&0b011));
        // Wrong magic or truncated payload is cleanly ignored.
        assert!(super::decode_store_flags(b"BAD!").is_empty());
        let mut truncated = bytes.clone();
        truncated.pop();
        let dec2 = super::decode_store_flags(&truncated);
        assert_eq!(dec2.len(), 1);
        assert_eq!(dec2.get(&k1), Some(&0b101));
    }

    #[test]
    fn rt_off_fog_parses_and_gates_by_indoor_weight() {
        use super::{
            FogMode, RT_OFF_FOG, parse_rt_off_fog, rt_off_fog_skip_dispatch_for, rt_off_left_out,
        };
        assert_eq!(parse_rt_off_fog(None), FogMode::Indoors);
        assert_eq!(parse_rt_off_fog(Some("")), FogMode::Indoors);
        assert_eq!(parse_rt_off_fog(Some("  indoors ")), FogMode::Indoors);
        assert_eq!(parse_rt_off_fog(Some("AUTO")), FogMode::Indoors);
        assert_eq!(parse_rt_off_fog(Some("unknown")), FogMode::Indoors);
        assert_eq!(parse_rt_off_fog(Some("1")), FogMode::Keep);
        assert_eq!(parse_rt_off_fog(Some("KEEP")), FogMode::Keep);
        assert_eq!(parse_rt_off_fog(Some("0")), FogMode::Skip);
        assert_eq!(parse_rt_off_fog(Some("skip")), FogMode::Skip);

        // Only `FogMode::Skip` drops the pipeline at build/bind time.
        assert!(!rt_off_left_out(RT_OFF_FOG, false, FogMode::Indoors));
        assert!(!rt_off_left_out(RT_OFF_FOG, false, FogMode::Keep));
        assert!(rt_off_left_out(RT_OFF_FOG, false, FogMode::Skip));
        assert!(!rt_off_left_out(RT_OFF_FOG, true, FogMode::Skip));
        assert!(!rt_off_left_out("0000000000000000", false, FogMode::Skip));

        // Outdoor dispatch (`iw=0.0`) runs; transition (`iw=0.5`) runs; indoor (`iw=1.0`) skips.
        assert!(!rt_off_fog_skip_dispatch_for(RT_OFF_FOG, false, FogMode::Indoors, |_, _| 0.0));
        assert!(!rt_off_fog_skip_dispatch_for(RT_OFF_FOG, false, FogMode::Indoors, |_, _| 0.5));
        assert!(rt_off_fog_skip_dispatch_for(RT_OFF_FOG, false, FogMode::Indoors, |_, _| 1.0));
        assert!(!rt_off_fog_skip_dispatch_for(RT_OFF_FOG, false, FogMode::Keep, |_, _| 1.0));
        assert!(!rt_off_fog_skip_dispatch_for(RT_OFF_FOG, false, FogMode::Skip, |_, _| 1.0));
        assert!(!rt_off_fog_skip_dispatch_for(RT_OFF_FOG, true, FogMode::Indoors, |_, _| 1.0));
        assert!(!rt_off_fog_skip_dispatch_for("0000000000000000", false, FogMode::Indoors, |_, _| 1.0));
    }

    #[test]
    fn coalesced_reload_shares_single_flight_and_clears_slot() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        const CALLERS: usize = 6;
        let loads = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(CALLERS);
        let key = 0x5eed_cafe_1234usize;
        let got: Vec<Arc<[u8]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..CALLERS)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        super::coalesced_reload(key, || {
                            loads.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(60));
                            Some(Arc::from(&[9u8, 8, 7][..]))
                        })
                        .unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert!(got.iter().all(|b| Arc::ptr_eq(b, &got[0])));
        assert!(!super::RELOADS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&key)));
        let r = super::Reload::of(Arc::from(std::path::Path::new("dummy.vsh")), b"DXBC-payload");
        assert!(r.matches(b"DXBC-payload"));
        assert!(!r.matches(b"DXBC-payloaX"));
        assert!(!r.matches(b"DXBC"));
    }

    #[test]
    fn charge_and_refund_reloaded_dxil_saturates_cleanly() {
        let before = super::KEPT[3].load(std::sync::atomic::Ordering::Relaxed);
        super::charge_reloaded_dxil(4096);
        assert_eq!(super::KEPT[3].load(std::sync::atomic::Ordering::Relaxed), before + 4096);
        super::refund_evicted_dxil(4096);
        assert_eq!(super::KEPT[3].load(std::sync::atomic::Ordering::Relaxed), before);
    }

    #[test]
    fn idle_eviction_verifies_blake3_and_rehydrates_cleanly() {
        use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
        use std::sync::{Arc, OnceLock};

        assert_eq!(super::SHADER_IDLE_EVICT_S, 30);
        assert!(!super::shader_idle_eligible(50, 21, 30));
        assert!(super::shader_idle_eligible(50, 20, 30));
        assert!(super::shader_idle_eligible(50, 5, 30));
        assert!(!super::shader_idle_eligible(10, 20, 30));

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-idle-evict-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let c_path = dir.join("containers.bin");
        let d_path = dir.join("entry.vsh");

        let container_bytes = b"CONSOLE_CONTAINER_PAYLOAD_0123456789".to_vec();
        let dxil_bytes = b"DXIL_TRANSLATED_PAYLOAD_9876543210".to_vec();
        let c_hash = *blake3::hash(&container_bytes).as_bytes();
        std::fs::write(&c_path, [&b"HDR!"[..], &container_bytes[..]].concat()).unwrap();
        std::fs::write(&d_path, [&[0u8; crate::shader_cache::DXIL_OFFSET as usize], &dxil_bytes[..]].concat()).unwrap();

        let c_arc: Arc<std::path::Path> = Arc::from(c_path.as_path());
        let d_arc: Arc<std::path::Path> = Arc::from(d_path.as_path());
        let host = larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            global_samplers_mask: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0, 0],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            user_data_reg: 0,
            packed_t252: false,
            direct_constants: Vec::new(),
            direct_manifest: None,
        };
        let translated = super::Translated {
            host,
            dxil: crate::memman::Spillable::disk_backed(
                dxil_bytes.clone(),
                None,
                Some((Arc::clone(&d_arc), crate::shader_cache::DXIL_OFFSET)),
            ),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            threads: None,
            replaced: false,
            link_mesh: false,
            reload: Some(super::Reload::of(Arc::clone(&d_arc), &dxil_bytes)),
            dxil_proved: AtomicU8::new(0),
            dxil_evicted: AtomicBool::new(false),
            last_used_s: AtomicU32::new(100),
            store_provenance: None,
            has_bvh_resource: false,
            plan: OnceLock::new(),
        };
        let shader = Arc::new(super::Shader {
            stage: "compute",
            full_hash: c_hash,
            hash: "0123456789abcdef".into(),
            container: crate::memman::Spillable::disk_backed(container_bytes.clone(), Some(c_hash), Some((Arc::clone(&c_arc), 4))),
            container_reload: Some(super::Reload::of_container(Arc::clone(&c_arc), 4, container_bytes.len(), c_hash)),
            container_proved: AtomicU8::new(0),
            container_evicted: AtomicBool::new(false),
            last_used_s: AtomicU32::new(100),
            translated: OnceLock::from(Some(translated)),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            quad_lean: OnceLock::new(),
            unpacked: OnceLock::new(),
            quad_unpacked: OnceLock::new(),
            lists_unpacked: OnceLock::new(),
            quad_lean_unpacked: OnceLock::new(),
            legacy_corner: OnceLock::new(),
            packs_outputs: OnceLock::new(),
            cull: false,
            composite: false,
            taa2: false,
            gloss: None,
            ambient: None,
            rules_hash: OnceLock::new(),
            counted: false,
        });

        // Not idle yet: nothing evicted.
        assert_eq!(super::evict_shader_slice(std::slice::from_ref(&shader), 129, 30), (0, 0));
        assert_eq!(shader.container_resident_len(), container_bytes.len());
        assert_eq!(shader.translated.get().unwrap().as_ref().unwrap().dxil_resident_len(), dxil_bytes.len());

        // Idle >= 30 s with intact BLAKE3 backing: both evicted and re-hydrate identically.
        assert_eq!(
            super::evict_shader_slice(std::slice::from_ref(&shader), 130, 30),
            (container_bytes.len() as u64, dxil_bytes.len() as u64)
        );
        assert_eq!(shader.container_resident_len(), 0);
        assert_eq!(shader.translated.get().unwrap().as_ref().unwrap().dxil_resident_len(), 0);
        assert_eq!(&*shader.container(), container_bytes.as_slice());
        assert_eq!(&*shader.translated.get().unwrap().as_ref().unwrap().dxil(), dxil_bytes.as_slice());

        // Tampered disk slice post-eviction fails BLAKE3 verification on reload (returns empty).
        let mut bad_c = std::fs::read(&c_path).unwrap();
        bad_c[4] ^= 0xFF;
        std::fs::write(&c_path, &bad_c).unwrap();
        let mut bad_d = std::fs::read(&d_path).unwrap();
        bad_d[crate::shader_cache::DXIL_OFFSET as usize] ^= 0xFF;
        std::fs::write(&d_path, &bad_d).unwrap();
        assert!(shader.container().is_empty());
        assert!(shader.translated.get().unwrap().as_ref().unwrap().dxil().is_empty());

        // A shader whose disk slice fails initial BLAKE3 proof is NEVER evicted.
        let unproved = Arc::new(super::Shader {
            stage: "compute",
            full_hash: c_hash,
            hash: "fedcba9876543210".into(),
            container: crate::memman::Spillable::disk_backed(container_bytes.clone(), Some(c_hash), Some((Arc::clone(&c_arc), 4))),
            container_reload: Some(super::Reload::of_container(Arc::clone(&c_arc), 4, container_bytes.len(), c_hash)),
            container_proved: AtomicU8::new(0),
            container_evicted: AtomicBool::new(false),
            last_used_s: AtomicU32::new(1),
            translated: OnceLock::from(None),
            unreplaced: OnceLock::new(),
            quad: OnceLock::new(),
            lists: OnceLock::new(),
            quad_lean: OnceLock::new(),
            unpacked: OnceLock::new(),
            quad_unpacked: OnceLock::new(),
            lists_unpacked: OnceLock::new(),
            quad_lean_unpacked: OnceLock::new(),
            legacy_corner: OnceLock::new(),
            packs_outputs: OnceLock::new(),
            cull: false,
            composite: false,
            taa2: false,
            gloss: None,
            ambient: None,
            rules_hash: OnceLock::new(),
            counted: false,
        });
        assert_eq!(super::evict_shader_slice(std::slice::from_ref(&unproved), 100, 30), (0, 0));
        assert_eq!(unproved.container_proved.load(Ordering::Acquire), 2);
        assert_eq!(unproved.container_resident_len(), container_bytes.len());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
