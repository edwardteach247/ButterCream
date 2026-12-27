//! Loom: Atlas package's split-`SyncAfter`, compute-chain, and barrier-coalescing
//! engine (GPL-3.0-or-later, `CREDITS.md`), hardened with:
//! 1. **LarpCeption `a521335` mandatory write-scope guard:** `narrow_sync_after_for_dispatch`
//!    ONLY narrows globals, buffers, and textures whose `SyncBefore`/`AccessBefore` are
//!    pure compute-UAV (`SYNC_COMPUTE_SHADING` + `ACCESS_UNORDERED_ACCESS`/`ACCESS_COMMON`,
//!    and `LAYOUT_UNORDERED_ACCESS` for textures) — never dropping `RENDER_TARGET`,
//!    `DEPTH_STENCIL`, or `COPY` write visibility for later graphics work.
//! 2. **Compute-list guard:** never arms `has_deferred_gfx` or emits `SYNC_ALL_SHADING`
//!    on `D3D12_COMMAND_LIST_TYPE_COMPUTE` command lists.
//! 3. **Mangrove `LOOM-PORT-1` soundness rules:**
//!    - Compute chains track `chain_access` + `chain_any` (`Chain::covers_access`), so
//!      entries are narrowed only when the chain start actually made `AccessBefore` visible.
//!    - `Pending` buffers `Global`, `Buffer` (preserving ButterCream's scoped buffer
//!      barriers!), and `Texture` entries, splitting on both texture and buffer conflicts.
//!    - `Owed` tracks exact `before` sync and accesses, strips `ACCESS_NO_ACCESS` before
//!      bit-OR (avoiding D3D12 debug layer ID 1332), checks `Global::global_takes()`, and
//!      checks full `deep::subsumes` before eliding an owed graphics wait.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::{
    ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS,
    ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Buffer, Global, LAYOUT_COMMON,
    LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE,
    LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING,
    SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_DRAW,
    SYNC_INDEX_INPUT, SYNC_NONE, SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING,
    SYNC_RAYTRACING, SYNC_RENDER_TARGET, SYNC_SPLIT, SYNC_VERTEX_SHADING, Texture,
};
use crate::host::{FastMutex, HostList};

fn env_on_by_default(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// `LARP_COMPUTE_CHAIN` (Wave 3 promoted default-ON with `=0`/`off`/`false`/`no`
/// burn-in kill-switch; Stage 1 CardTimes `-2.40 ms` gfx / `-0.37 ms` cmp /
/// `-41` barrier stretches/f + visual-guard `ab` `-Hudless` 0 FAIL).
fn compute_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_COMPUTE_CHAIN"))
}

/// `LARP_COMPUTE_CHAIN_TEX` (Loom C32/C33 + Mangrove `Chain::covers_access`, default ON).
fn compute_chain_tex() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_COMPUTE_CHAIN_TEX"))
}

/// `LARP_BARRIER_COALESCE` (Loom C34, Wave D.4 default ON; `0`/`off`/`false` disables).
fn barrier_coalesce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_BARRIER_COALESCE"))
}

/// `LARP_SYNC_AFTER_COMPUTE` (Loom C41/C42 + LarpCeption `a521335` safety guard, default ON).
fn sync_after_compute() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_SYNC_AFTER_COMPUTE"))
}

/// `LARP_SYNC_AFTER_COPY` (Loom C67B: shading+copy `SyncAfter` narrowed on pure compute-UAV
/// globals before a dispatch, preserving `SYNC_COPY`, default ON).
fn sync_after_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_SYNC_AFTER_COPY"))
}

/// `V3-4.4` (`LARP_SYNC_SPLIT`, default ON; `=0` disables): splits graphics-only-consumer
/// `Buffer` & `Texture` barriers encountered right before a compute dispatch into true
/// D3D12 Enhanced Barriers split pairs (`SyncAfter=SYNC_NONE, AccessAfter=NO_ACCESS` now +
/// `SyncBefore=SYNC_SPLIT, AccessBefore=NO_ACCESS` before the consumer draw/close) so
/// producer flushes & layout transitions overlap asynchronously across compute waves.
fn sync_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_SYNC_SPLIT"))
}

/// Pure non-compute graphics consumer stages eligible for `SYNC_SPLIT` on
/// `D3D12_TEXTURE_BARRIER`s across intervening compute dispatches (`SYNC_EXECUTE_INDIRECT`
/// is excluded because indirect compute `DISPATCH`es execute under `loom::dispatch`).
const SPLIT_GFX_ONLY_AFTER: u32 = SYNC_DRAW
    | SYNC_INDEX_INPUT
    | SYNC_VERTEX_SHADING
    | SYNC_PIXEL_SHADING
    | SYNC_DEPTH_STENCIL
    | SYNC_RENDER_TARGET;

/// Whether any Loom barrier feature or `rtpar` is enabled (`AtomicU8` fast-cache:
/// `0` = uninit, `1` = off, `2` = on — avoids `OnceLock` on every draw/dispatch).
#[inline(always)]
pub(crate) fn on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let loom = compute_chain()
                || compute_chain_tex()
                || barrier_coalesce()
                || sync_after_compute()
                || sync_split();
            let on = loom || super::rtpar::on();
            if loom {
                tracing::info!(
                    compute_chain = compute_chain(),
                    compute_chain_tex = compute_chain_tex(),
                    barrier_coalesce = barrier_coalesce(),
                    sync_after_compute = sync_after_compute(),
                    sync_after_copy = sync_after_copy(),
                    sync_split = sync_split(),
                    "barriers: Atlas Loom active (with LarpCeption a521335, Mangrove guards, per-resource chain & SYNC_SPLIT)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Shading stages: vertex, pixel, compute, all shading, non-pixel.
const SYNC_SHADING: u32 =
    SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
/// SyncBefore stages that wait for compute.
const SYNC_HAS_COMPUTE: u32 =
    SYNC_ALL | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
/// Accesses a compute shader can use.
const ACCESS_COMPUTE: u32 =
    ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE;
/// Broad umbrella sync masks.
const BROAD: u32 = SYNC_ALL | SYNC_ALL_SHADING;

/// Per-`HostList` Loom barrier & parallel-RT state.
#[derive(Default)]
pub(crate) struct ListState {
    /// Compute chain level: 0 none, 1 since an all-shading barrier, 2 since an all-work barrier.
    chain: AtomicU8,
    /// `AccessBefore` bits made visible by the chain's start (`Chain::covers_access`).
    chain_access: AtomicU32,
    chain_any: AtomicBool,
    /// Wave D.4: lightweight 1-byte spinlock replacing Windows `SRWLOCK` `Mutex<Pending>`
    /// on single-threaded `HostList` recording/reset.
    pending: FastMutex<Pending>,
    has_pending: AtomicBool,
    /// A graphics-side visibility wait is owed before the next non-dispatch command.
    has_deferred_gfx: AtomicBool,
    /// True while `pending.split_texs` holds at least one compute-visible `SYNC_SPLIT`
    /// End half (e.g. `RT/DSV -> SYNC_ALL_SHADING` hoisted across buffer-only `clamp_before`
    /// or non-reading barrier merges) that MUST close before the next real compute `Dispatch`.
    has_compute_splits: AtomicBool,
    /// Mirrors `!pending.res_chains.is_empty()`; written strictly under `pending`
    /// with `Release` and read lock-free with `Acquire` so `work`/`layer` skip
    /// `FastMutex` `CMPXCHG`+`XCHG` when no per-resource chains exist (`V4-A4`).
    has_res_chains: AtomicBool,
    /// `V4-D4`: set when a DXR 1.2 SER `DispatchRays` executes on this list so
    /// subsequent Loom chain narrowings preserve `SYNC_RAYTRACING` alongside
    /// `SYNC_COMPUTE_SHADING` until drained or reset.
    has_raytracing: AtomicBool,
    /// Set to `true` ONLY after a full GH `#10D` [`super::raytracing_uav_barrier`]
    /// (or subsuming `FULL`) has drained all prior `COPY` / `BUILD_RTAS` / `COPY_RTAS` /
    /// `CLEAR_UAV` producers on this list; cleared back to `false` (fail-closed) on list
    /// open and on any non-dispatch work, copy, RTAS build/copy, clear, or side-effect
    /// barrier. While `true`, subsequent `DispatchRays` / `post_temporal_sync_cold` barriers
    /// safely narrow to [`super::raytracing_compute_uav_barrier`].
    rt_producers_clean: AtomicBool,
    /// Stamped in [`opened`] from `list.alloc_kind() == allocators::COMPUTE` (defaults to
    /// `false` so [`Self::discard_trailing_rt_barrier`] fails closed on non-compute or
    /// freshly constructed lists).
    is_compute: AtomicBool,
    /// `W12C-10b` (`02-larpcity 8b7cb1b5c` `#211`, GPL-3.0-or-later): `true` only while
    /// the immediately preceding command on this recording was a full global barrier
    /// (`FULL`) with no intervening GPU work, `twin_in`, aliased zeros, or handoff.
    after_full_barrier: AtomicBool,
    /// `LARP_RT_PARALLEL_BUILDS`: held post-build RT barrier on this list.
    pub(super) rt: super::rtpar::RtState,
}

#[inline]
fn can_discard_trailing_rt(is_compute: bool, has_pending: bool, has_deferred_gfx: bool, has_rt_held: bool) -> bool {
    is_compute && !has_pending && !has_deferred_gfx && has_rt_held
}

impl ListState {
    #[inline(always)]
    pub(super) fn has_raytracing(&self) -> bool {
        self.has_raytracing.load(Acquire)
    }

    #[inline(always)]
    pub(super) fn rt_producers_clean(&self) -> bool {
        self.rt_producers_clean.load(Acquire)
    }

    #[inline(always)]
    pub(super) fn mark_rt_producers_clean(&self) {
        self.rt_producers_clean.store(true, Release);
    }

    #[inline(always)]
    pub(crate) fn mark_rt_producers_dirty(&self) {
        if self.rt_producers_clean.load(Relaxed) {
            self.rt_producers_clean.store(false, Release);
        }
    }

    #[inline(always)]
    pub(super) fn is_after_full(&self) -> bool {
        self.after_full_barrier.load(Relaxed)
    }

    #[inline(always)]
    pub(super) fn set_after_full(&self, v: bool) {
        if self.after_full_barrier.load(Relaxed) != v {
            self.after_full_barrier.store(v, Relaxed);
        }
    }

    #[inline(always)]
    pub(super) fn has_pending_or_owed_or_rt(&self) -> bool {
        self.has_pending.load(Acquire) || self.has_deferred_gfx.load(Acquire) || self.rt.has_held()
    }

    /// Discards a held trailing `rtpar` post-build global barrier without emitting it when
    /// `self` belongs to a `buildq::COMPUTE` command list and no pending or deferred-gfx
    /// barriers remain. Returns `true` iff a held barrier was discarded.
    ///
    /// # Caller contract
    /// Call ONLY on a dedicated `buildq::COMPUTE` list right before `list.close()` followed
    /// immediately by a standalone `ExecuteCommandLists` + `ID3D12CommandQueue::Signal`
    /// (where the queue fence supplies the execution/visibility boundary). Never call on a
    /// `sendjoin`-batched title list or a `DIRECT` list.
    #[allow(dead_code)]
    pub(crate) fn discard_trailing_rt_barrier(&mut self) -> bool {
        if !can_discard_trailing_rt(
            *self.is_compute.get_mut(),
            *self.has_pending.get_mut(),
            *self.has_deferred_gfx.get_mut(),
            self.rt.has_held(),
        ) {
            return false;
        }
        // Reset `RtState` without touching `rtpar.rs` (owned outside this worker):
        // clears `held` and `ranges` without emitting a barrier or bumping `C_SETTLED`.
        self.rt = super::rtpar::RtState::default();
        true
    }

    /// Like [`Self::discard_trailing_rt_barrier`], deriving `is_compute` directly from
    /// `list.alloc_kind() == crate::allocators::COMPUTE` so freshly created
    /// `buildq::COMPUTE` lists (before their first recycled `HostList::open`) are also
    /// covered without modifying `Host::make_list`.
    ///
    /// # Caller contract
    /// Same as [`Self::discard_trailing_rt_barrier`]: call ONLY on a dedicated
    /// `buildq::COMPUTE` list (`!q.shared_host_compute`) immediately before `list.close()`
    /// followed by a standalone `ExecuteCommandLists` + `ID3D12CommandQueue::Signal`.
    #[allow(dead_code)]
    pub(crate) fn discard_trailing_rt_barrier_on(list: &mut HostList) -> bool {
        if !can_discard_trailing_rt(
            list.alloc_kind() == crate::allocators::COMPUTE,
            *list.loom.has_pending.get_mut(),
            *list.loom.has_deferred_gfx.get_mut(),
            list.loom.rt.has_held(),
        ) {
            return false;
        }
        list.loom.rt = super::rtpar::RtState::default();
        true
    }

    #[inline]
    fn sync_res_chains_flag(&self, p: &Pending) {
        let non_empty = !p.res_chains.is_empty();
        if self.has_res_chains.load(Relaxed) != non_empty {
            self.has_res_chains.store(non_empty, Release);
        }
    }

    #[inline]
    fn clear_res_chains_locked(&self, p: &mut Pending) {
        if !p.res_chains.is_empty() {
            p.clear_res_chains();
        }
        if self.has_res_chains.load(Relaxed) {
            self.has_res_chains.store(false, Release);
        }
    }

    #[inline]
    #[cfg(test)]
    fn clear_res_chains(&self) {
        if self.has_res_chains.load(Acquire) {
            self.clear_res_chains_slow();
        }
    }

    #[cold]
    #[inline(never)]
    fn clear_res_chains_slow(&self) {
        let mut p = self.pending.lock();
        self.clear_res_chains_locked(&mut p);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Chain {
    level: u8,
    access: u32,
    any: bool,
}

impl Chain {
    #[inline]
    fn covers_access(self, a: u32) -> bool {
        self.any || (a != ACCESS_COMMON && a & !self.access == 0)
    }
}

/// Graphics shader stages owed after a compute-dispatch `SyncAfter` narrowing
/// (`V5-A2`): covers VS/HS/DS/GS/AS/MS (`VERTEX_SHADING`) and PS (`PIXEL_SHADING`)
/// without re-stalling `SYNC_COMPUTE_SHADING` (already ordered by Barrier #1).
const OWED_GFX_AFTER: u32 = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING;

/// Cap on per-resource scoped `owed_buffers` / `owed_textures` before overflow
/// folds safely into the global `Owed` accumulator.
const MAX_OWED_SCOPED: usize = 16;

/// Owed graphics-side wait accumulated from narrowed `SyncAfter` entries.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Owed {
    before: u32,
    access_before: u32,
    access_after: u32,
    any_before: bool,
    any_after: bool,
}

impl Owed {
    fn add(&mut self, sync_before: u32, access_before: u32, access_after: u32) {
        self.before |= sync_before;
        if access_before == ACCESS_COMMON {
            self.any_before = true;
        } else if access_before != ACCESS_NO_ACCESS {
            self.access_before |= access_before;
        }
        if access_after == ACCESS_COMMON {
            self.any_after = true;
        } else if access_after != ACCESS_NO_ACCESS {
            self.access_after |= access_after;
        }
    }

    #[cfg(test)]
    fn join(&mut self, other: Owed) {
        self.before |= other.before;
        self.access_before |= other.access_before;
        self.access_after |= other.access_after;
        self.any_before |= other.any_before;
        self.any_after |= other.any_after;
    }

    fn global_with_rt(self, include_rt: bool) -> Global {
        let after = if include_rt {
            OWED_GFX_AFTER | SYNC_RAYTRACING
        } else {
            OWED_GFX_AFTER
        };
        let sync = [self.before | SYNC_COMPUTE_SHADING, after];
        let g = Global {
            sync,
            access: [
                self.access_before | ACCESS_UNORDERED_ACCESS,
                self.access_after,
            ],
        };
        if self.any_before || self.any_after || self.access_after == 0 || !g.global_takes() {
            Global {
                sync,
                access: [ACCESS_COMMON, ACCESS_COMMON],
            }
        } else {
            g
        }
    }

    #[cfg(test)]
    fn global(self) -> Global {
        self.global_with_rt(false)
    }
}

/// Fast 64-bit 2-bit bloom bitmask for an `ID3D12Resource` pointer (`O(1)` conflict rejection).
#[inline(always)]
fn ptr_bloom_bits(ptr: *mut std::ffi::c_void) -> u64 {
    let h = (ptr as usize).wrapping_mul(0x9E37_79B9_7F4A_7C15usize);
    (1u64 << ((h >> 58) & 63)) | (1u64 << ((h >> 52) & 63))
}

thread_local! {
    /// Transient leaf scratch for `Pending::try_merge_incoming` (kept out of `Pending`
    /// so every `HostList` drops 48 B of unused inline scratch with zero fast-path allocs).
    static MERGE_PLAN_SCRATCH: std::cell::RefCell<super::graph::MergePlan> =
        std::cell::RefCell::new(super::graph::MergePlan::default());
    /// Transient leaf scratch for `Pending::record_conflicting_splits` (saves 48 B/list).
    static SPLIT_SCRATCH: std::cell::RefCell<super::graph::SplitScratch> =
        std::cell::RefCell::new(super::graph::SplitScratch::default());
}

/// Deferred graphics-side waits accumulated when compute dispatches narrow
/// `SyncAfter` (`V5-A2`), boxed lazily out of `Pending` so `Pending` stays
/// compact (`<= 200 B`) while steady-state lists reuse buffers with 0 allocs.
#[derive(Default)]
struct OwedState {
    global: Option<Owed>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    tex_bloom: u64,
}

impl OwedState {
    #[inline]
    fn is_non_empty(&self) -> bool {
        self.global.is_some() || !self.buffers.is_empty() || !self.textures.is_empty()
    }

    fn clear(&mut self) {
        self.global = None;
        self.buffers.clear();
        self.textures.clear();
        self.tex_bloom = 0;
    }
}

/// Resource-level backing-span metadata for RenderGraph alias-safe `SYNC_SPLIT`
/// hoisting (`V5-D3`), boxed lazily out of `Pending` so `Pending` stays `<= 200 B`.
#[derive(Default)]
struct SplitSpanMeta {
    /// Known backing spans `(res_raw, Span)` for textures buffered in `Pending::textures`.
    res_spans: Vec<(usize, super::discard_zero::Span)>,
    /// Parallel backing spans matching `Pending::split_texs` 1:1.
    split_tex_spans: Vec<super::discard_zero::Span>,
}

/// Buffered barriers on a `HostList` awaiting the next command.
#[derive(Default)]
struct Pending {
    globals: Vec<Global>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    buf_bloom: u64,
    tex_bloom: u64,
    calls: u32,
    owed_state: Option<Box<OwedState>>,
    /// Open `D3D12_BARRIER_SYNC_SPLIT` End halves owed before the next graphics
    /// work, conflicting barrier on the same resource, or list close (`V3-4.4`).
    /// (Buffers are intentionally never split; see `split_gfx_only_textures`.)
    split_texs: Vec<Texture>,
    split_tex_bloom: u64,
    /// Lazily allocated backing-span metadata for RenderGraph `SYNC_SPLIT` hoisting (`V5-D3`).
    split_meta: Option<Box<SplitSpanMeta>>,
    /// Per-resource compute chain state (`V3-4.4` Loom `chain_narrowed` revival):
    /// tracks `(resource_ptr, Chain)` for scoped buffer/texture barriers since the
    /// last graphics work (`loom::work` / `opened`), reviving compute-chain narrowing
    /// even when `BF_SCOPED_BUFFER` empties `kept`.
    res_chains: Vec<(usize, Chain)>,
    res_chain_bloom: u64,
    /// True when the buffer holds only a held `Wait::BufferCopyAfter`/`TextureCopyAfter`.
    copy_after: bool,
}

#[inline]
fn partition_conflicting_tex_splits(
    split_texs: &mut Vec<Texture>,
    split_tex_bloom: &mut u64,
    out_texs: &mut Vec<Texture>,
    textures: &[Texture],
) -> usize {
    out_texs.clear();
    if *split_tex_bloom != 0 && !textures.is_empty() {
        let mut keep = 0usize;
        let mut new_bloom = 0u64;
        for i in 0..split_texs.len() {
            let st = split_texs[i];
            if textures
                .iter()
                .any(|t| t.resource == st.resource && super::sub_ranges_overlap(t.sub, st.sub))
            {
                out_texs.push(st);
            } else {
                new_bloom |= ptr_bloom_bits(st.resource);
                split_texs[keep] = st;
                keep += 1;
            }
        }
        split_texs.truncate(keep);
        *split_tex_bloom = new_bloom;
    }
    out_texs.len()
}

/// Alias-aware partition of open `SYNC_SPLIT` End halves using exact
/// `(resource, subresource, poolheap_span)` dependency checking (`V5-D3`).
#[inline]
fn partition_conflicting_tex_splits_with_spans(
    split_texs: &mut Vec<Texture>,
    split_tex_spans: &mut Vec<super::discard_zero::Span>,
    split_tex_bloom: &mut u64,
    out_texs: &mut Vec<Texture>,
    textures: &[Texture],
    incoming_res_spans: &[(usize, super::discard_zero::Span)],
) -> usize {
    out_texs.clear();
    if split_texs.is_empty() || textures.is_empty() {
        return 0;
    }
    let mut keep = 0usize;
    let mut new_bloom = 0u64;
    for i in 0..split_texs.len() {
        let st = split_texs[i];
        let st_span = split_tex_spans.get(i).copied().unwrap_or(None);
        let st_dep = super::graph::ResourceDep::texture(st.resource as usize, st.sub, st_span);
        let conflicts = textures.iter().any(|t| {
            let t_span = super::graph::lookup_tex_span(t.resource, incoming_res_spans);
            let t_dep = super::graph::ResourceDep::texture(t.resource as usize, t.sub, t_span);
            st_dep.conflicts_with(t_dep)
        });
        if conflicts {
            out_texs.push(st);
        } else {
            new_bloom |= ptr_bloom_bits(st.resource);
            split_texs[keep] = st;
            if keep < split_tex_spans.len() {
                split_tex_spans[keep] = st_span;
            }
            keep += 1;
        }
    }
    split_texs.truncate(keep);
    if split_tex_spans.len() > keep {
        split_tex_spans.truncate(keep);
    }
    *split_tex_bloom = new_bloom;
    out_texs.len()
}

/// Partitions open `SYNC_SPLIT` End halves in place, moving only those matching
/// `buffers` or overlapping `textures` (by `(resource, sub)`) into `scratch` and
/// rebuilding the remaining bloom masks. Zero steady-state heap allocations.
#[cfg(test)]
fn partition_conflicting_splits(
    split_bufs: &mut Vec<Buffer>,
    split_texs: &mut Vec<Texture>,
    split_buf_bloom: &mut u64,
    split_tex_bloom: &mut u64,
    scratch: &mut super::graph::SplitScratch,
    buffers: &[Buffer],
    textures: &[Texture],
) -> (usize, usize) {
    scratch.bufs.clear();
    scratch.texs.clear();
    if *split_buf_bloom != 0 && !buffers.is_empty() {
        let mut keep = 0usize;
        let mut new_bloom = 0u64;
        for i in 0..split_bufs.len() {
            let sb = split_bufs[i];
            if buffers.iter().any(|b| b.resource == sb.resource) {
                scratch.bufs.push(sb);
            } else {
                new_bloom |= ptr_bloom_bits(sb.resource);
                split_bufs[keep] = sb;
                keep += 1;
            }
        }
        split_bufs.truncate(keep);
        *split_buf_bloom = new_bloom;
    }
    if *split_tex_bloom != 0 && !textures.is_empty() {
        let mut keep = 0usize;
        let mut new_bloom = 0u64;
        for i in 0..split_texs.len() {
            let st = split_texs[i];
            if textures
                .iter()
                .any(|t| t.resource == st.resource && super::sub_ranges_overlap(t.sub, st.sub))
            {
                scratch.texs.push(st);
            } else {
                new_bloom |= ptr_bloom_bits(st.resource);
                split_texs[keep] = st;
                keep += 1;
            }
        }
        split_texs.truncate(keep);
        *split_tex_bloom = new_bloom;
    }
    (scratch.bufs.len(), scratch.texs.len())
}

// SAFETY: `Texture.resource` and `Buffer.resource` are retained by `HostList::stated` /
// `HostList::hold_copies` until list reset, and `Pending` is cleared on open/close.
unsafe impl Send for Pending {}

impl Pending {
    fn clear_pending(&mut self) {
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
        self.buf_bloom = 0;
        self.tex_bloom = 0;
        self.calls = 0;
        self.copy_after = false;
        if let Some(meta) = self.split_meta.as_deref_mut() {
            meta.res_spans.clear();
        }
    }

    fn clear_splits(&mut self) {
        self.split_texs.clear();
        self.split_tex_bloom = 0;
        if let Some(meta) = self.split_meta.as_deref_mut() {
            meta.split_tex_spans.clear();
        }
    }

    fn note_res_spans(&mut self, spans: &[(usize, super::discard_zero::Span)]) {
        const MAX_TRACKED_SPANS: usize = 128;
        if spans.is_empty() {
            return;
        }
        let meta = self.split_meta.get_or_insert_with(|| Box::new(SplitSpanMeta::default()));
        for &(res_raw, span) in spans {
            if res_raw == 0 {
                continue;
            }
            if let Some(slot) = meta.res_spans.iter_mut().find(|(k, _)| *k == res_raw) {
                slot.1 = span;
            } else if meta.res_spans.len() < MAX_TRACKED_SPANS {
                meta.res_spans.push((res_raw, span));
            }
        }
    }

    #[cfg(test)]
    fn hoist_splits_for_dispatch(
        &mut self,
        intervening_buffers: &[Buffer],
        intervening_textures: &[Texture],
        intervening_res_spans: &[(usize, super::discard_zero::Span)],
        intervening_has_discard: bool,
    ) -> u32 {
        self.hoist_splits_for_dispatch_with(
            intervening_buffers,
            intervening_textures,
            intervening_res_spans,
            intervening_has_discard,
            false,
        )
    }

    fn hoist_splits_for_dispatch_with(
        &mut self,
        intervening_buffers: &[Buffer],
        intervening_textures: &[Texture],
        intervening_res_spans: &[(usize, super::discard_zero::Span)],
        intervening_has_discard: bool,
        allow_rt_dsv_all_shading: bool,
    ) -> u32 {
        if self.textures.is_empty() {
            return 0;
        }
        let meta = self.split_meta.get_or_insert_with(|| Box::new(SplitSpanMeta::default()));
        // Keep `split_tex_spans` aligned if legacy splits existed before meta allocation.
        if meta.split_tex_spans.len() < self.split_texs.len() {
            meta.split_tex_spans.resize(self.split_texs.len(), None);
        }
        super::graph::hoist_split_textures_for_dispatch_with(
            &self.buffers,
            &mut self.textures,
            &meta.res_spans,
            intervening_buffers,
            intervening_textures,
            intervening_res_spans,
            intervening_has_discard,
            allow_rt_dsv_all_shading,
            &mut self.split_texs,
            &mut meta.split_tex_spans,
            &mut self.split_tex_bloom,
            ptr_bloom_bits,
        )
    }

    #[inline]
    fn has_compute_visible_splits(&self) -> bool {
        self.split_texs
            .iter()
            .any(|t| (t.sync[1] & !SPLIT_GFX_ONLY_AFTER) != 0)
    }

    /// Closes ONLY open `SYNC_SPLIT` End halves whose `SyncAfter` includes a compute-visible
    /// shading stage (`SYNC_ALL_SHADING` / `SYNC_NON_PIXEL_SHADING`), keeping pure
    /// `SPLIT_GFX_ONLY_AFTER` End halves hoisted across the upcoming title compute `Dispatch`.
    fn record_compute_visible_splits(&mut self, list: &HostList) {
        if !self.has_compute_visible_splits() {
            return;
        }
        SPLIT_SCRATCH.with_borrow_mut(|scratch| {
            scratch.bufs.clear();
            scratch.texs.clear();
            let mut spans_opt = self
                .split_meta
                .as_deref_mut()
                .map(|m| &mut m.split_tex_spans);
            let moved = partition_compute_visible_tex_splits(
                &mut self.split_texs,
                spans_opt.as_deref_mut(),
                &mut self.split_tex_bloom,
                &mut scratch.texs,
            );
            if moved == 0 {
                return;
            }
            let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
            let mut empty_g = Vec::new();
            super::record_in_place(
                list,
                is_compute,
                &mut empty_g,
                &mut scratch.bufs,
                &mut scratch.texs,
            );
            scratch.texs.clear();
            if scratch.texs.capacity() > 256 {
                scratch.texs = Vec::new();
            }
            if !self.split_texs.is_empty() {
                super::graph::count(super::graph::C_SPLITS_KEPT, self.split_texs.len() as u64);
            }
        });
    }

    fn clear_owed(&mut self) {
        if let Some(os) = self.owed_state.as_deref_mut() {
            os.clear();
        }
    }

    #[inline]
    fn has_owed(&self) -> bool {
        self.owed_state.as_deref().is_some_and(OwedState::is_non_empty)
    }

    #[inline]
    fn has_owed_textures(&self) -> bool {
        self.owed_state.as_deref().is_some_and(|os| !os.textures.is_empty())
    }

    #[inline]
    fn has_deferred_gfx(&self) -> bool {
        self.has_owed() || self.has_splits()
    }

    #[inline]
    #[cfg(test)]
    fn owed_mut(&mut self) -> &mut OwedState {
        self.owed_state.get_or_insert_with(|| Box::new(OwedState::default()))
    }

    fn clear_res_chains(&mut self) {
        self.res_chains.clear();
        self.res_chain_bloom = 0;
    }

    fn has_splits(&self) -> bool {
        !self.split_texs.is_empty()
    }

    #[inline]
    fn split_conflicts(&self, textures: &[Texture]) -> bool {
        if self.split_tex_bloom != 0 && !textures.is_empty() {
            for t in textures {
                let bits = ptr_bloom_bits(t.resource);
                if (self.split_tex_bloom & bits) == bits && self.split_texs.iter().any(|p| p.resource == t.resource) {
                    return true;
                }
            }
        }
        false
    }

    /// Records any open `SYNC_SPLIT` End halves in their own `Barrier` call
    /// **before** any buffered `Pending` barriers (`self.textures`/`self.buffers`)
    /// so an End half can never be ordered after a later barrier on the same
    /// resource or conflated inside the same group.
    fn record_splits(&mut self, list: &HostList) {
        if !self.has_splits() {
            return;
        }
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let mut empty_g = Vec::new();
        let mut empty_b = Vec::new();
        super::record_in_place(
            list,
            is_compute,
            &mut empty_g,
            &mut empty_b,
            &mut self.split_texs,
        );
        self.clear_splits();
    }

    /// Closes only the open `SYNC_SPLIT` End halves that conflict with `textures`
    /// (by exact `(resource, subresource, poolheap_span)` when RenderGraph splitting
    /// is active; falling back to flushing all open splits on any discard/`LAYOUT_UNDEFINED`
    /// barrier for alias-pool safety), keeping unrelated split pairs hoisted across compute dispatches.
    fn record_conflicting_splits(
        &mut self,
        list: &HostList,
        _buffers: &[Buffer],
        textures: &[Texture],
        incoming_res_spans: &[(usize, super::discard_zero::Span)],
    ) {
        if textures.is_empty() || !self.has_splits() {
            return;
        }
        if !super::graph::on() {
            if self.split_conflicts(textures) {
                self.record_splits(list);
            }
            return;
        }
        if textures.iter().any(|t| t.discards_contents() || t.flags != 0) {
            self.record_splits(list);
            return;
        }
        SPLIT_SCRATCH.with_borrow_mut(|scratch| {
            scratch.bufs.clear();
            let moved_t = if super::graph::render_graph_split_on() {
                let meta = self.split_meta.get_or_insert_with(|| Box::new(SplitSpanMeta::default()));
                if meta.split_tex_spans.len() < self.split_texs.len() {
                    meta.split_tex_spans.resize(self.split_texs.len(), None);
                }
                partition_conflicting_tex_splits_with_spans(
                    &mut self.split_texs,
                    &mut meta.split_tex_spans,
                    &mut self.split_tex_bloom,
                    &mut scratch.texs,
                    textures,
                    incoming_res_spans,
                )
            } else {
                partition_conflicting_tex_splits(
                    &mut self.split_texs,
                    &mut self.split_tex_bloom,
                    &mut scratch.texs,
                    textures,
                )
            };
            if moved_t == 0 {
                return;
            }
            let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
            let mut empty_g = Vec::new();
            super::record_in_place(
                list,
                is_compute,
                &mut empty_g,
                &mut scratch.bufs,
                &mut scratch.texs,
            );
            scratch.texs.clear();
            if scratch.texs.capacity() > 256 {
                scratch.texs = Vec::new();
            }
            if !self.split_texs.is_empty() {
                super::graph::count(super::graph::C_SPLITS_KEPT, self.split_texs.len() as u64);
            }
        });
    }

    /// Moves open `SYNC_SPLIT` End halves directly into `Pending` when they are disjoint
    /// from currently buffered resources (respecting exact `poolheap_span` dependencies
    /// when `LARP_RENDER_GRAPH_SPLIT` is active and never absorbing across a discard),
    /// so `flush_slow` emits ONE `Barrier()` call instead of two. When only a subset is
    /// disjoint, absorbs the disjoint subset into `Pending` (shrinking any pre-flush split
    /// call) and returns `false` so the conflicting remainder still records strictly first.
    fn try_absorb_splits_into_pending(&mut self) -> bool {
        if !self.has_splits() || self.textures.iter().any(|t| t.discards_contents() || t.flags != 0) {
            return false;
        }
        let check_spans = super::graph::on()
            && super::graph::render_graph_split_on()
            && self.split_meta.as_deref().is_some_and(|m| !m.split_tex_spans.is_empty());
        let mut keep = 0usize;
        let mut absorbed = 0usize;
        let mut new_bloom = 0u64;
        let total = self.split_texs.len();
        for idx in 0..total {
            let st = self.split_texs[idx];
            let st_span = if check_spans {
                self.split_meta
                    .as_deref()
                    .and_then(|m| m.split_tex_spans.get(idx).copied())
                    .flatten()
            } else {
                None
            };
            let conflicts = if check_spans {
                let meta = self.split_meta.as_deref().unwrap();
                let st_dep = super::graph::ResourceDep::texture(st.resource as usize, st.sub, st_span);
                self.textures.iter().any(|t| {
                    let t_span = super::graph::lookup_tex_span(t.resource, &meta.res_spans);
                    let t_dep = super::graph::ResourceDep::texture(t.resource as usize, t.sub, t_span);
                    st_dep.conflicts_with(t_dep)
                })
            } else {
                let bits = ptr_bloom_bits(st.resource);
                (self.tex_bloom & bits) == bits
                    && self
                        .textures
                        .iter()
                        .any(|t| t.resource == st.resource && super::sub_ranges_overlap(t.sub, st.sub))
            };
            if conflicts {
                new_bloom |= ptr_bloom_bits(st.resource);
                self.split_texs[keep] = st;
                if let Some(meta) = self.split_meta.as_deref_mut()
                    && idx < meta.split_tex_spans.len()
                {
                    meta.split_tex_spans[keep] = st_span;
                }
                keep += 1;
            } else {
                self.tex_bloom |= ptr_bloom_bits(st.resource);
                self.textures.push(st);
                absorbed += 1;
            }
        }
        self.split_texs.truncate(keep);
        if let Some(meta) = self.split_meta.as_deref_mut()
            && meta.split_tex_spans.len() > keep
        {
            meta.split_tex_spans.truncate(keep);
        }
        self.split_tex_bloom = new_bloom;
        if absorbed > 0 {
            super::graph::count(super::graph::C_SPLITS_MERGED_FLUSH, 1);
        }
        keep == 0
    }

    /// Records any remaining scoped `owed_textures` in their own `Barrier()` call
    /// before incoming or pending texture barriers that touch overlapping subresources.
    fn record_owed_textures(&mut self, list: &HostList, include_rt: bool) {
        let Some(os) = self.owed_state.as_deref_mut() else {
            return;
        };
        if os.textures.is_empty() {
            return;
        }
        if include_rt {
            for t in &mut os.textures {
                t.sync[1] |= SYNC_RAYTRACING;
            }
        }
        let n = os.textures.len() as u64;
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let mut empty_g = Vec::new();
        let mut empty_b = Vec::new();
        super::record_in_place(
            list,
            is_compute,
            &mut empty_g,
            &mut empty_b,
            &mut os.textures,
        );
        os.textures.clear();
        os.tex_bloom = 0;
        count(C_DEFERRED, n);
    }

    /// Flushes only the scoped `owed_textures` that overlap incoming `textures`
    /// (falling back to flushing all `owed_textures` on any discard/`LAYOUT_UNDEFINED`
    /// barrier for alias-pool safety) so same-layout owed texture barriers ALWAYS
    /// execute before any subsequent layout transition on those subresources.
    fn record_conflicting_owed_textures(
        &mut self,
        list: &HostList,
        textures: &[Texture],
        include_rt: bool,
    ) {
        if textures.is_empty() || !self.has_owed_textures() {
            return;
        }
        if textures.iter().any(|t| t.discards_contents() || t.flags != 0) {
            self.record_owed_textures(list, include_rt);
            return;
        }
        let Some(os) = self.owed_state.as_deref_mut() else {
            return;
        };
        SPLIT_SCRATCH.with_borrow_mut(|scratch| {
            scratch.bufs.clear();
            let moved = partition_conflicting_tex_splits(
                &mut os.textures,
                &mut os.tex_bloom,
                &mut scratch.texs,
                textures,
            );
            if moved == 0 {
                return;
            }
            if include_rt {
                for t in &mut scratch.texs {
                    t.sync[1] |= SYNC_RAYTRACING;
                }
            }
            let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
            let mut empty_g = Vec::new();
            super::record_in_place(
                list,
                is_compute,
                &mut empty_g,
                &mut scratch.bufs,
                &mut scratch.texs,
            );
            scratch.texs.clear();
            if scratch.texs.capacity() > 256 {
                scratch.texs = Vec::new();
            }
            count(C_DEFERRED, moved as u64);
        });
    }

    /// Moves `owed`, `owed_buffers`, and (when disjoint from `self.textures`)
    /// `owed_textures` into `self` for single-call emission. Returns `true` when
    /// `owed_textures` conflicted with `self.textures` (or a discard) and
    /// remains pending for `record_owed_textures(list, false)` before `self.record`.
    fn drain_owed_into_pending(&mut self, graph_on: bool, include_rt: bool) -> bool {
        let Some(os) = self.owed_state.as_deref_mut() else {
            return false;
        };
        if let Some(owed) = os.global.take() {
            push_owed_global(&mut self.globals, owed.global_with_rt(include_rt), graph_on);
        }
        if !os.buffers.is_empty() {
            let mut added = 0u64;
            for mut b in os.buffers.drain(..) {
                if include_rt {
                    b.sync[1] |= SYNC_RAYTRACING;
                }
                let covered = self.globals.iter().any(|&g| global_covers_buffer(g, b))
                    || self.buffers.iter().any(|&e| super::buffer_subsumed_by(b, e));
                if !covered {
                    self.buf_bloom |= ptr_bloom_bits(b.resource);
                    self.buffers.push(b);
                    added += 1;
                }
            }
            if added != 0 {
                count(C_DEFERRED, added);
            }
        }
        if os.textures.is_empty() {
            return false;
        }
        if include_rt {
            for t in &mut os.textures {
                t.sync[1] |= SYNC_RAYTRACING;
            }
        }
        let conflict = self.textures.iter().any(|t| t.discards_contents() || t.flags != 0)
            || os.textures.iter().any(|ot| {
                let bits = ptr_bloom_bits(ot.resource);
                (self.tex_bloom & bits) == bits
                    && self
                        .textures
                        .iter()
                        .any(|t| t.resource == ot.resource && super::sub_ranges_overlap(t.sub, ot.sub))
            });
        if conflict {
            return true;
        }
        let n = os.textures.len() as u64;
        for t in os.textures.drain(..) {
            self.tex_bloom |= ptr_bloom_bits(t.resource);
            self.textures.push(t);
        }
        os.tex_bloom = 0;
        count(C_DEFERRED, n);
        false
    }

    #[inline]
    fn get_res_chain(&self, ptr: *mut std::ffi::c_void) -> Option<Chain> {
        let bits = ptr_bloom_bits(ptr);
        if (self.res_chain_bloom & bits) != bits {
            return None;
        }
        let key = ptr as usize;
        self.res_chains.iter().find(|&&(k, _)| k == key).map(|&(_, c)| c)
    }

    fn upsert_res_chain(&mut self, ptr: *mut std::ffi::c_void, new: Chain) {
        const MAX_RES_CHAINS: usize = 64;
        let key = ptr as usize;
        let bits = ptr_bloom_bits(ptr);
        if (self.res_chain_bloom & bits) == bits {
            if let Some(entry) = self.res_chains.iter_mut().find(|(k, _)| *k == key) {
                if entry.1.level <= new.level {
                    if entry.1.level == new.level {
                        entry.1.access |= new.access;
                        entry.1.any |= new.any;
                    } else {
                        entry.1 = new;
                    }
                }
                return;
            }
        }
        if self.res_chains.len() < MAX_RES_CHAINS {
            self.res_chains.push((key, new));
            self.res_chain_bloom |= bits;
        }
    }

    fn remove_res_chain(&mut self, ptr: *mut std::ffi::c_void) {
        let bits = ptr_bloom_bits(ptr);
        if (self.res_chain_bloom & bits) != bits {
            return;
        }
        let key = ptr as usize;
        if let Some(pos) = self.res_chains.iter().position(|&(k, _)| k == key) {
            self.res_chains.swap_remove(pos);
            if self.res_chains.is_empty() {
                self.res_chain_bloom = 0;
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.buffers.is_empty() && self.textures.is_empty()
    }

    #[inline]
    fn conflicts(&self, buffers: &[Buffer], textures: &[Texture]) -> bool {
        if self.tex_bloom != 0 && !textures.is_empty() {
            for t in textures {
                let bits = ptr_bloom_bits(t.resource);
                if (self.tex_bloom & bits) == bits && self.textures.iter().any(|p| p.resource == t.resource) {
                    return true;
                }
            }
        }
        if self.buf_bloom != 0 && !buffers.is_empty() {
            for b in buffers {
                let bits = ptr_bloom_bits(b.resource);
                if (self.buf_bloom & bits) == bits && self.buffers.iter().any(|p| p.resource == b.resource) {
                    return true;
                }
            }
        }
        false
    }

    fn push(&mut self, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
        let graph = super::graph::on();
        let deep = !graph && super::deep::on();
        let mut g_merged = 0u64;
        for &g in globals {
            if graph {
                if g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE {
                    g_merged += 1;
                    continue;
                }
                let mut merged = false;
                for dst in &mut self.globals {
                    if let Some(m) = super::graph::try_merge_global_pair(*dst, g) {
                        *dst = m;
                        g_merged += 1;
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    self.globals.push(g);
                }
            } else if deep {
                super::deep::push(&mut self.globals, g);
            } else if !self.globals.iter().any(|p| p.sync == g.sync && p.access == g.access) {
                self.globals.push(g);
            }
        }
        if g_merged != 0 {
            super::graph::count(super::graph::C_GLOBALS_MERGED, g_merged);
        }
        for b in buffers {
            self.buf_bloom |= ptr_bloom_bits(b.resource);
        }
        for t in textures {
            self.tex_bloom |= ptr_bloom_bits(t.resource);
        }
        self.buffers.extend_from_slice(buffers);
        self.textures.extend_from_slice(textures);
        self.calls += 1;
    }

    /// Appends or merges `(globals, buffers, textures)` into `self` when `graph::on()`,
    /// returning `true` when merged into an existing non-empty batch (clearing `copy_after`).
    /// Leaves `self` unmodified and returns `false` on conflict so caller can flush first.
    fn try_merge_incoming(
        &mut self,
        globals: &[Global],
        buffers: &[Buffer],
        textures: &[Texture],
    ) -> bool {
        if self.is_empty() {
            return false;
        }
        let merged = MERGE_PLAN_SCRATCH.with_borrow_mut(|merge_plan| {
            super::graph::try_merge_slices(
                &mut self.globals,
                &mut self.buffers,
                &mut self.textures,
                merge_plan,
                globals,
                buffers,
                textures,
            )
        });
        if merged {
            for b in buffers {
                self.buf_bloom |= ptr_bloom_bits(b.resource);
            }
            for t in textures {
                self.tex_bloom |= ptr_bloom_bits(t.resource);
            }
            self.copy_after = false;
            self.calls += 1;
            super::graph::count(super::graph::C_PENDING_MERGES, 1);
            true
        } else {
            false
        }
    }

    #[inline]
    fn record(&mut self, list: &HostList) {
        self.record_opt(list, true);
    }

    fn record_opt(&mut self, list: &HostList, run_graph_opt: bool) {
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        if super::graph::on() {
            if run_graph_opt {
                // Single-call pending batches were already narrowed in `barriers::title_groups`;
                // only re-run `narrow_texture_side` after cross-call merges (`calls > 1`).
                super::graph::optimize_batch_for_opts(
                    &mut self.globals,
                    &mut self.buffers,
                    &mut self.textures,
                    false,
                    self.calls > 1,
                    is_compute,
                );
            }
        } else if super::deep::on() {
            super::deep::subsume(&mut self.globals);
        }
        if !self.is_empty() {
            if super::graph::on() && super::graph::rg_cross_list_on() {
                super::graph::handoff_inline_textures(
                    is_compute,
                    &self.globals,
                    &mut self.textures,
                );
            }
            super::record_in_place(
                list,
                is_compute,
                &mut self.globals,
                &mut self.buffers,
                &mut self.textures,
            );
            if self.calls > 1 {
                count(C_COALESCED, u64::from(self.calls - 1));
            }
        }
        self.clear_pending();
    }
}

const C_CHAIN_CALLS: usize = 0;
const C_CHAIN_ENTRIES: usize = 1;
const C_COALESCED: usize = 2;
const C_SYNC_AFTER: usize = 3;
const C_DEFERRED: usize = 4;
const C_TITLE_CALLS: usize = 5;
const C_SYNC_SPLIT: usize = 6;
static C: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

#[inline]
fn count(i: usize, n: u64) {
    C[i].fetch_add(n, Relaxed);
}

/// True iff `list` is immediately after a full global barrier (`FULL`) with no
/// intervening GPU commands (`HostList::last_global_barrier()` cleared automatically
/// on every draw/dispatch/copy/open/reset), `twin_in`, aliased zeros, held RT barriers,
/// or non-FULL Loom work (`W12C-10b`).
#[inline(always)]
pub(super) fn is_after_full_barrier(list: &HostList) -> bool {
    list.loom.is_after_full()
        && !list.loom.rt.has_held()
        && !list.loom.has_deferred_gfx.load(Acquire)
        && list.last_global_barrier() == Some(super::FULL)
}

/// `LARP_COPY_BATCH_BARRIERS`: holds a copy-after wait in the buffer if empty.
pub(super) fn hold_copy_after(list: &HostList, g: Global) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() || !(barrier_coalesce() || sync_after_compute()) {
        return false;
    }
    let s = &list.loom;
    let mut p = s.pending.lock();
    if p.calls != 0 || p.has_owed() {
        return false;
    }
    p.push(&[g], &[], &[]);
    p.copy_after = true;
    s.has_pending.store(true, Release);
    true
}

/// `LARP_COPY_BATCH_BARRIERS`: consumes a held copy-after wait when immediately followed by copy-before.
pub(super) fn copy_before(list: &HostList) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() || !list.loom.has_pending.load(Acquire) {
        return false;
    }
    let s = &list.loom;
    let mut p = s.pending.lock();
    if !(p.copy_after && p.calls == 1 && p.buffers.is_empty() && p.textures.is_empty() && !p.has_owed()) {
        return false;
    }
    p.clear_pending();
    s.has_pending.store(false, Release);
    true
}

/// Resets Loom and `rtpar` state when `list` is opened/reset.
pub(crate) fn opened(list: &HostList) {
    list.loom.set_after_full(false);
    if !on() {
        return;
    }
    super::rtpar::opened(list);
    let s = &list.loom;
    s.chain.store(0, Relaxed);
    s.chain_access.store(0, Relaxed);
    s.chain_any.store(false, Relaxed);
    s.has_raytracing.store(false, Relaxed);
    s.rt_producers_clean.store(false, Relaxed);
    s.is_compute.store(list.alloc_kind() == crate::allocators::COMPUTE, Relaxed);
    let mut p = s.pending.lock();
    let had = s.has_pending.load(Relaxed)
        || s.has_deferred_gfx.load(Relaxed)
        || s.has_compute_splits.load(Relaxed)
        || s.has_res_chains.load(Relaxed);
    if had {
        s.has_pending.store(false, Release);
        s.has_deferred_gfx.store(false, Release);
        s.has_compute_splits.store(false, Release);
        s.has_res_chains.store(false, Release);
    }
    if had || p.has_deferred_gfx() || !p.res_chains.is_empty() || !p.is_empty() {
        p.clear_pending();
        p.clear_splits();
        p.clear_res_chains();
        p.clear_owed();
    }
}

/// Non-dispatch work or list close: ends compute chain, settles held RT barrier,
/// clears per-resource compute chains, and flushes buffered barriers + any owed
/// graphics wait. Lock-free when idle (`V4-A4`).
#[inline]
pub(crate) fn work(list: &HostList) {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() {
        return;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    let held_rt = if super::graph::on() {
        super::rtpar::take_held(list, s.has_raytracing())
    } else {
        super::rtpar::settle(list);
        None
    };
    if held_rt.is_some() || s.has_pending.load(Acquire) || s.has_deferred_gfx.load(Acquire) {
        flush_slow_with(list, true, held_rt, &[], &[], &[], false);
    } else if s.has_res_chains.load(Acquire) {
        s.clear_res_chains_slow();
    }
}

/// Layer RT work entering via `list::with_recording`: ends compute chain, clears
/// per-resource compute chains, and flushes buffered title barriers / owed graphics
/// waits, while leaving a held `rtpar` post-build barrier intact if nothing was
/// buffered (so back-to-back `rt::record_jobs` calls can overlap).
#[inline]
pub(crate) fn layer(list: &HostList) {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() {
        return;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if s.has_pending.load(Acquire) || s.has_deferred_gfx.load(Acquire) {
        let held_rt = if super::graph::on() {
            super::rtpar::take_held(list, s.has_raytracing())
        } else {
            super::rtpar::settle(list);
            None
        };
        flush_slow_with(list, true, held_rt, &[], &[], &[], false);
    } else if s.has_res_chains.load(Acquire) {
        s.clear_res_chains_slow();
    }
}

/// Flushes held RT barrier, buffered barriers, and any owed graphics wait.
#[inline]
#[allow(dead_code)]
pub(crate) fn flush(list: &HostList) {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() {
        return;
    }
    let s = &list.loom;
    let held_rt = if super::graph::on() {
        super::rtpar::take_held(list, s.has_raytracing())
    } else {
        super::rtpar::settle(list);
        None
    };
    if held_rt.is_none() && !s.has_pending.load(Acquire) && !s.has_deferred_gfx.load(Acquire) {
        return;
    }
    flush_slow_with(list, false, held_rt, &[], &[], &[], false);
}

/// Compute dispatch about to be recorded: settles any held RT barrier and flushes
/// buffered barriers, narrowing pure compute-UAV shading `SyncAfter` to compute.
#[inline]
pub(crate) fn dispatch(list: &HostList) {
    list.loom.set_after_full(false);
    if !on() {
        return;
    }
    let s = &list.loom;
    let held_rt = if super::graph::on() {
        super::rtpar::take_held(list, s.has_raytracing())
    } else {
        super::rtpar::settle(list);
        None
    };
    if held_rt.is_none()
        && !s.has_pending.load(Acquire)
        && !s.has_compute_splits.load(Acquire)
    {
        return;
    }
    let _ = flush_dispatch_slow_for(list, false, false, held_rt, &[]);
}

#[inline(always)]
fn needs_raytracing_flush(has_held_rt: bool, has_pending: bool, has_deferred_gfx: bool) -> bool {
    has_held_rt || has_pending || has_deferred_gfx
}

/// `V4-D4`: DXR 1.2 SER `DispatchRays` about to be recorded: settles any held RT
/// build barrier and flushes buffered barriers (plus any deferred `owed` /
/// `split_texs` barriers narrowed by earlier regular `Dispatch` calls on a Direct
/// list) while preserving and widening `SYNC_RAYTRACING` on `SyncAfter` (leaving
/// regular compute [`dispatch`] untouched).
/// Returns `true` if a flushed pending global barrier already subsumes
/// [`super::raytracing_uav_barrier`].
#[cold]
#[inline(never)]
pub(crate) fn dispatch_raytracing(list: &HostList) -> bool {
    list.loom.set_after_full(false);
    if !on() {
        return false;
    }
    let held_rt = if super::graph::on() {
        super::rtpar::take_held(list, true)
    } else {
        super::rtpar::settle(list);
        None
    };
    let s = &list.loom;
    if !needs_raytracing_flush(
        held_rt.is_some(),
        s.has_pending.load(Acquire),
        s.has_deferred_gfx.load(Acquire),
    ) {
        return false;
    }
    flush_dispatch_slow_for(list, true, false, held_rt, &[])
}

/// Buffers a top-level title global barrier (e.g. `sync_wait_flags`) into `Pending`
/// when `LARP_BARRIER_GRAPH` is active so adjacent zero-work barriers coalesce.
pub(super) fn push_global(list: &HostList, g: Global) -> bool {
    if !on() || !super::graph::on() || !(barrier_coalesce() || sync_after_compute() || sync_split()) {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    let mut p = s.pending.lock();
    s.clear_res_chains_locked(&mut p);
    if let Some(rt_g) = held_rt {
        p.copy_after = false;
        p.push(&[rt_g], &[], &[]);
    }
    let gs = [g];
    if !p.try_merge_incoming(&gs, &[], &[]) {
        p.copy_after = false;
        p.push(&gs, &[], &[]);
    }
    s.set_after_full(
        g == super::FULL && p.buffers.is_empty() && p.textures.is_empty() && !p.has_deferred_gfx(),
    );
    s.has_pending.store(true, Release);
    true
}

/// Immediately flushes any pending/owed/RT barriers together with `g` in one `Barrier()` call
/// when `LARP_BARRIER_GRAPH` is active and pending state exists; returns `false` if caller
/// should record `g` directly (with compute chain cleared).
#[inline]
pub(super) fn flush_with_global(list: &HostList, g: Global) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if !on() || !super::graph::on() {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if !s.has_pending_or_owed_or_rt() {
        if s.has_res_chains.load(Acquire) {
            s.clear_res_chains_slow();
        }
        return false;
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    flush_slow_with(list, true, held_rt, &[g], &[], &[], false);
    true
}

fn push_buffers_inner(list: &HostList, buffers: &[Buffer], mark_rt_dirty: bool) -> bool {
    list.loom.set_after_full(false);
    if mark_rt_dirty {
        list.loom.mark_rt_producers_dirty();
    }
    if buffers.is_empty()
        || !on()
        || !super::graph::on()
        || !(barrier_coalesce() || sync_after_compute() || sync_split())
    {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    let mut p = s.pending.lock();
    s.clear_res_chains_locked(&mut p);
    p.record_conflicting_splits(list, buffers, &[], &[]);
    if s.has_compute_splits.load(Relaxed) && !p.has_compute_visible_splits() {
        s.has_compute_splits.store(false, Release);
    }
    if s.has_deferred_gfx.load(Relaxed) && !p.has_deferred_gfx() {
        s.has_deferred_gfx.store(false, Release);
    }
    if let Some(rt_g) = held_rt {
        p.copy_after = false;
        p.push(&[rt_g], &[], &[]);
    }
    if !p.try_merge_incoming(&[], buffers, &[]) {
        if !p.is_empty() {
            p.record(list);
        }
        p.copy_after = false;
        p.push(&[], buffers, &[]);
    }
    s.has_pending.store(true, Release);
    true
}

/// Buffers post-copy scoped buffer barriers (`buffer_copy_after`) into `Pending` when
/// `LARP_BARRIER_GRAPH` is active. Caller must ensure all buffer resources are kept alive
/// on `list` until reset.
pub(super) fn push_buffers(list: &HostList, buffers: &[Buffer]) -> bool {
    push_buffers_inner(list, buffers, true)
}

/// Buffers post-compute scoped buffer barriers (e.g. `window_visibility_buffers`) into
/// `Pending` when `LARP_BARRIER_GRAPH` is active without marking non-compute RT producers
/// dirty. Caller must ensure all buffer resources are kept alive on `list` until reset.
pub(super) fn push_compute_buffers(list: &HostList, buffers: &[Buffer]) -> bool {
    push_buffers_inner(list, buffers, false)
}

/// Buffers post-copy scoped texture barriers (e.g. `texture::alias` / copy-bracket
/// restore barriers) into `Pending` when `LARP_BARRIER_GRAPH` is active so they coalesce
/// with subsequent title or copy barriers. Caller must keep all referenced texture
/// resources alive on `list` until reset.
pub(crate) fn push_textures(list: &HostList, textures: &[Texture]) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if textures.is_empty()
        || !on()
        || !super::graph::on()
        || !(barrier_coalesce() || sync_after_compute() || sync_split())
    {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    let mut p = s.pending.lock();
    s.clear_res_chains_locked(&mut p);
    p.record_conflicting_splits(list, &[], textures, &[]);
    if s.has_compute_splits.load(Relaxed) && !p.has_compute_visible_splits() {
        s.has_compute_splits.store(false, Release);
    }
    p.record_conflicting_owed_textures(
        list,
        textures,
        s.has_raytracing.load(Acquire) || crate::rt::active(),
    );
    if s.has_deferred_gfx.load(Relaxed) && !p.has_deferred_gfx() {
        s.has_deferred_gfx.store(false, Release);
    }
    if !p.try_merge_incoming(&[], &[], textures) {
        if !p.is_empty() {
            p.record(list);
        }
        p.copy_after = false;
        p.push(&[], &[], textures);
    }
    s.has_pending.store(true, Release);
    true
}

/// Immediately flushes any pending/owed/RT barriers merged with `buffers` (e.g. `buffer_copy_before`).
/// Returns `false` when idle or graph is off so caller can emit directly.
#[inline]
pub(super) fn flush_with_buffers(list: &HostList, buffers: &[Buffer]) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if buffers.is_empty() || !on() || !super::graph::on() {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if !s.has_pending_or_owed_or_rt() {
        if s.has_res_chains.load(Acquire) {
            s.clear_res_chains_slow();
        }
        return false;
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    flush_slow_with(list, true, held_rt, &[], buffers, &[], true);
    true
}

/// Immediately flushes any pending/owed/RT barriers merged with `textures` (e.g. `texture::alias`
/// copy-bracket barriers) into a single `Barrier()` call. Returns `false` when idle or graph is
/// off so caller can fall back to `loom::work` + `record_textures7`.
#[inline]
pub(crate) fn flush_with_textures(list: &HostList, textures: &[Texture]) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if textures.is_empty() || !on() || !super::graph::on() {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if !s.has_pending_or_owed_or_rt() {
        if s.has_res_chains.load(Acquire) {
            s.clear_res_chains_slow();
        }
        return false;
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    flush_slow_with(list, true, held_rt, &[], &[], textures, false);
    true
}

/// Immediately flushes any pending/owed/RT barriers merged with both `buffers` and
/// `textures` (e.g. owned-buffer `read_back` pre-copy barriers) into a single
/// `Barrier()` call. Returns `false` when idle or graph is off.
#[inline]
pub(super) fn flush_with_buffers_and_textures(
    list: &HostList,
    buffers: &[Buffer],
    textures: &[Texture],
) -> bool {
    list.loom.set_after_full(false);
    list.loom.mark_rt_producers_dirty();
    if (buffers.is_empty() && textures.is_empty()) || !on() || !super::graph::on() {
        return false;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if !s.has_pending_or_owed_or_rt() {
        if s.has_res_chains.load(Acquire) {
            s.clear_res_chains_slow();
        }
        return false;
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    flush_slow_with(list, true, held_rt, &[], buffers, textures, false);
    true
}

/// Dispatch-flushes any pending/RT barriers merged with trailing `buffers` (e.g. `clamp_before`).
/// Returns `false` when idle or graph is off so caller can emit directly.
#[inline]
pub(super) fn flush_dispatch_with_buffers(list: &HostList, buffers: &[Buffer]) -> bool {
    list.loom.set_after_full(false);
    if buffers.is_empty() || !on() || !super::graph::on() {
        return false;
    }
    let s = &list.loom;
    if !s.has_pending.load(Acquire) && !s.rt.has_held() {
        return false;
    }
    let held_rt = super::rtpar::take_held(list, s.has_raytracing());
    let _ = flush_dispatch_slow_for(list, false, true, held_rt, buffers);
    true
}

/// `V4-D4`: Marks that `DispatchRays` executed on `list`: ends any pure-compute
/// chain / per-resource chains and sets `has_raytracing` so subsequent Loom
/// narrowings retain `SYNC_RAYTRACING` alongside `SYNC_COMPUTE_SHADING`.
#[cold]
#[inline(never)]
pub(super) fn note_raytracing(list: &HostList) {
    list.loom.set_after_full(false);
    if !on() {
        return;
    }
    let s = &list.loom;
    if s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    if s.has_res_chains.load(Acquire) {
        s.clear_res_chains_slow();
    }
    s.has_raytracing.store(true, Release);
}

#[cold]
fn flush_slow_with(
    list: &HostList,
    clear_res_chains: bool,
    extra_global: Option<Global>,
    tail_globals: &[Global],
    tail_buffers: &[Buffer],
    tail_textures: &[Texture],
    hoist_non_reading_splits: bool,
) {
    let s = &list.loom;
    let mut p = s.pending.lock();
    if clear_res_chains {
        s.clear_res_chains_locked(&mut p);
    }
    s.has_pending.store(false, Release);
    let include_rt = s.has_raytracing.load(Acquire) || crate::rt::active();
    let has_tail = !tail_globals.is_empty() || !tail_buffers.is_empty() || !tail_textures.is_empty();
    let graph_on = super::graph::on();
    // Pure buffer copies (`buffer_copy_before`) touch zero textures (apart from any
    // pooled-heap alias checked below via `pooled_span_from_raw`), so keep non-conflicting
    // open splits alive AND hoist pending `RT/DSV -> SRV/COPY` barriers across the copy.
    let keep_splits = hoist_non_reading_splits
        && graph_on
        && super::graph::render_graph_split_on()
        && sync_split()
        && list.alloc_kind() != crate::allocators::COMPUTE
        && extra_global.is_none()
        && tail_globals.is_empty()
        && tail_textures.is_empty()
        && p.globals.is_empty()
        && !p.has_owed();
    if (!tail_buffers.is_empty() || !tail_textures.is_empty()) && p.has_splits() {
        p.record_conflicting_splits(list, tail_buffers, tail_textures, &[]);
    }
    if !tail_textures.is_empty() && p.has_owed_textures() {
        p.record_conflicting_owed_textures(list, tail_textures, include_rt);
    }
    if !keep_splits && p.has_splits() {
        if !(graph_on
            && (!p.is_empty() || p.has_owed() || extra_global.is_some() || has_tail)
            && p.try_absorb_splits_into_pending())
        {
            p.record_splits(list);
        }
    }
    if let Some(g) = extra_global {
        p.copy_after = false;
        p.push(&[g], &[], &[]);
    }
    if has_tail {
        if graph_on {
            if !p.try_merge_incoming(tail_globals, tail_buffers, tail_textures) {
                if !p.is_empty() || p.has_owed() {
                    if p.drain_owed_into_pending(true, include_rt) {
                        p.record_owed_textures(list, false);
                    }
                    if keep_splits && !p.textures.is_empty() && p.globals.is_empty() {
                        let split_n =
                            p.hoist_splits_for_dispatch_with(tail_buffers, &[], &[], false, true);
                        if split_n > 0 {
                            count(C_SYNC_SPLIT, u64::from(split_n));
                        }
                    }
                    p.record(list);
                }
                p.copy_after = false;
                p.push(tail_globals, tail_buffers, tail_textures);
            }
        } else {
            p.copy_after = false;
            p.push(tail_globals, tail_buffers, tail_textures);
        }
    }
    if keep_splits && !p.textures.is_empty() && p.globals.is_empty() {
        let split_n = p.hoist_splits_for_dispatch_with(tail_buffers, &[], &[], false, true);
        if split_n > 0 {
            count(C_SYNC_SPLIT, u64::from(split_n));
        }
    }
    if p.has_owed() && p.drain_owed_into_pending(graph_on, include_rt) {
        p.record_owed_textures(list, false);
    }
    p.record(list);
    let splits_open = p.has_splits();
    s.has_deferred_gfx.store(splits_open || p.has_owed(), Release);
    s.has_compute_splits
        .store(splits_open && p.has_compute_visible_splits(), Release);
}

#[inline]
fn global_covers_buffer(g: Global, b: Buffer) -> bool {
    super::sync_covers(g.sync[0], b.sync[0])
        && super::sync_covers(g.sync[1], b.sync[1])
        && super::access_covers(g.access[0], b.access[0])
        && super::access_covers(g.access[1], b.access[1])
}

#[inline]
fn push_owed_global(globals: &mut Vec<Global>, wait: Global, graph_on: bool) {
    if graph_on {
        if globals.iter().any(|e| super::graph::global_dominates(*e, wait)) {
            super::graph::count(super::graph::C_GLOBALS_MERGED, 1);
            return;
        }
    } else if globals.iter().any(|e| super::deep::subsumes(e, &wait)) {
        return;
    }
    globals.push(wait);
    count(C_DEFERRED, 1);
}

#[inline]
fn widen_split_tex_after_rt(t: &mut Texture) {
    const SHADING_AFTER: u32 = SYNC_DRAW
        | SYNC_VERTEX_SHADING
        | SYNC_PIXEL_SHADING
        | SYNC_ALL_SHADING
        | SYNC_NON_PIXEL_SHADING
        | SYNC_COMPUTE_SHADING;
    if (t.sync[1] & SHADING_AFTER) != 0
        && (t.sync[1] & (SYNC_ALL | SYNC_SPLIT)) == 0
        && t.access[1] != ACCESS_NO_ACCESS
        && (t.access[1] == ACCESS_COMMON || (t.access[1] & !ACCESS_COMPUTE) == 0)
        && compute_layout(t.layout[1])
    {
        t.sync[1] |= SYNC_RAYTRACING;
    }
}

/// Drains deferred graphics-side barriers (`owed`, `owed_buffers`, `owed_textures`,
/// and open `split_texs`) before a Direct-list `DispatchRays` (`#10C`), adding
/// `SYNC_RAYTRACING` onto every deferred `SyncAfter`. Returns `true` when
/// `p.split_texs` or `p.owed_textures` could not be absorbed disjointly into
/// `p.textures` and must be emitted before `p.record_opt`.
fn prepare_raytracing_deferred(p: &mut Pending, graph_on: bool, has_tail: bool) -> bool {
    let mut record_deferred_first = false;
    if p.has_splits() {
        for st in &mut p.split_texs {
            widen_split_tex_after_rt(st);
        }
        if !(graph_on
            && (!p.is_empty() || p.has_owed() || has_tail)
            && p.try_absorb_splits_into_pending())
        {
            record_deferred_first = true;
        }
    }
    if p.has_owed() && p.drain_owed_into_pending(graph_on, true) {
        record_deferred_first = true;
    }
    record_deferred_first
}

fn widen_and_check_raytracing_for(pb: &mut Pending, has_raytracing: bool, req: Global) -> bool {
    widen_sync_for_raytracing_side(&mut pb.globals, &mut pb.buffers, &mut pb.textures, 1);
    if has_raytracing {
        widen_sync_for_raytracing_side(&mut pb.globals, &mut pb.buffers, &mut pb.textures, 0);
    }
    pb.globals.iter().any(|g| super::global_subsumed_by(req, *g))
}

#[cfg(test)]
fn widen_and_check_raytracing(pb: &mut Pending, has_raytracing: bool) -> bool {
    widen_and_check_raytracing_for(pb, has_raytracing, super::raytracing_uav_barrier())
}

/// Fuses `clamp_before` trailing buffer barriers directly into `Pending::buffers` when
/// `try_merge_incoming` declined solely because a pending barrier on the same buffer
/// differed on both sync sides (e.g. title `CS -> EXECUTE_INDIRECT` followed by clamp
/// `CS|COPY -> CS`). Validates all entries atomically before mutating `p.buffers`.
fn try_fuse_clamp_tail_buffers(p: &mut Pending, tail_buffers: &[Buffer]) -> bool {
    if p.is_empty() || tail_buffers.is_empty() || tail_buffers.len() > 2 {
        return false;
    }
    let mut plan: [(Option<usize>, Buffer); 2] = [(None, tail_buffers[0]), (None, tail_buffers[0])];
    for (k, b) in tail_buffers.iter().enumerate() {
        let mut hit: Option<usize> = None;
        for (idx, existing) in p.buffers.iter().enumerate() {
            if existing.resource == b.resource {
                if hit.is_some() {
                    return false;
                }
                hit = Some(idx);
            }
        }
        if let Some(idx) = hit {
            if k == 1 && plan[0].0 == Some(idx) {
                return false;
            }
            let Some(fused) = super::graph::try_fuse_buffer_with_clamp(p.buffers[idx], *b) else {
                return false;
            };
            plan[k] = (Some(idx), fused);
        } else {
            plan[k] = (None, *b);
        }
    }
    let mut fused_count = 0u64;
    for &(slot, buf) in &plan[..tail_buffers.len()] {
        if let Some(idx) = slot {
            p.buffers[idx] = buf;
            fused_count += 1;
        } else {
            p.buf_bloom |= ptr_bloom_bits(buf.resource);
            p.buffers.push(buf);
        }
    }
    p.copy_after = false;
    p.calls += 1;
    super::graph::count(super::graph::C_BUFFERS_MERGED, fused_count);
    super::graph::count(super::graph::C_PENDING_MERGES, 1);
    true
}

#[cold]
fn flush_dispatch_slow_for(
    list: &HostList,
    for_raytracing: bool,
    non_reading_tex_work: bool,
    extra_global: Option<Global>,
    tail_buffers: &[Buffer],
) -> bool {
    let s = &list.loom;
    let mut p = s.pending.lock();
    s.has_pending.store(false, Release);
    if let Some(g) = extra_global {
        p.copy_after = false;
        p.push(&[g], &[], &[]);
    }
    let is_compute_list = list.alloc_kind() == crate::allocators::COMPUTE;
    let target_sync = if for_raytracing {
        SYNC_COMPUTE_SHADING | SYNC_RAYTRACING
    } else {
        SYNC_COMPUTE_SHADING
    };
    let rt_producers_clean = for_raytracing && s.rt_producers_clean.load(Acquire);
    let rt_req = super::raytracing_barrier_for(rt_producers_clean);
    let mut rt_global_covered = false;
    let mut did_opt = false;
    let graph_on = super::graph::on();
    // `#10C`: `DispatchRays` executes in `SYNC_RAYTRACING`, not `SYNC_COMPUTE_SHADING`.
    // Prior regular `Dispatch` calls on a Direct list narrow `SYNC_ALL_SHADING` /
    // `SYNC_NON_PIXEL_SHADING` into `p.owed` and/or leave open `SYNC_SPLIT` texture
    // end halves in `p.split_texs`. Drain both unconditionally (even when `p` is
    // empty or `rt_global_covered` later becomes `true`) and skip re-narrowing or
    // re-splitting on Direct-list `DispatchRays`.
    let drain_rt_deferred = for_raytracing && !is_compute_list;
    if drain_rt_deferred && (p.has_deferred_gfx() || s.has_deferred_gfx.load(Relaxed)) {
        if prepare_raytracing_deferred(&mut p, graph_on, !tail_buffers.is_empty()) {
            p.record_splits(list);
            p.record_owed_textures(list, false);
        }
        s.has_deferred_gfx.store(false, Release);
        s.has_compute_splits.store(false, Release);
    } else if !for_raytracing && !non_reading_tex_work && s.has_compute_splits.load(Acquire) {
        // Real title compute `Dispatch` may read SRVs: close any open compute-visible
        // `RT/DSV -> SYNC_ALL_SHADING` split End halves strictly before the dispatch,
        // while keeping pure `SPLIT_GFX_ONLY_AFTER` End halves hoisted.
        p.record_compute_visible_splits(list);
        s.has_compute_splits.store(false, Release);
        if !p.has_deferred_gfx() {
            s.has_deferred_gfx.store(false, Release);
        }
    }
    if !p.is_empty() {
        let pb = &mut *p;
        if graph_on
            && (pb.calls > 1 || pb.globals.len() > 1 || pb.buffers.len() > 1 || pb.textures.len() > 1)
        {
            super::graph::optimize_batch_for_opts(
                &mut pb.globals,
                &mut pb.buffers,
                &mut pb.textures,
                false,
                pb.calls > 1,
                is_compute_list,
            );
            did_opt = true;
        }
        let mut narrowed = 0u32;
        if sync_after_compute() && !drain_rt_deferred {
            let n = narrow_sync_after_for_dispatch_scoped(
                &mut pb.globals,
                &mut pb.buffers,
                &mut pb.textures,
                sync_after_copy(),
                target_sync,
                !is_compute_list,
                &mut pb.owed_state,
            );
            narrowed = n;
            if n > 0 {
                count(C_SYNC_AFTER, u64::from(n));
                if !is_compute_list {
                    s.has_deferred_gfx.store(true, Release);
                }
            }
        }
        if for_raytracing {
            rt_global_covered = widen_and_check_raytracing_for(pb, s.has_raytracing.load(Acquire), rt_req);
            if !rt_global_covered {
                // Fuse `rt_req` into this non-empty flush so `DispatchRays` emits ONE `Barrier()`
                // call instead of two back-to-back calls (preserves GH #10D & #10F: `draw.rs`
                // records `note_program` after `loom_dispatch_raytracing` before `DispatchRays`).
                pb.push(&[rt_req], &[], &[]);
                list.set_stage_state(super::advance_stage_state_on_global(list.stage_state(), rt_req));
                rt_global_covered = true;
            }
        }
        // `V3-4.4` / `V5-D3` / `NS3-3.2`: split graphics-only-consumer texture barriers
        // into true D3D12 `SYNC_SPLIT` pairs across intervening compute dispatches.
        // Gate BOTH RenderGraph alias-safe hoisting AND the `!graph_on` legacy fallback
        // behind `render_graph_split_on()` so Maxwell/Pascal/`one_queue` auto-OFF and
        // explicit `LARP_RENDER_GRAPH_SPLIT=0` NEVER leak into `split_gfx_only_textures`.
        let split_n = match dispatch_split_mode(
            sync_split(),
            super::graph::render_graph_split_on(),
            graph_on,
            is_compute_list,
            for_raytracing,
        ) {
            DispatchSplitMode::None => 0,
            DispatchSplitMode::RenderGraph => {
                pb.hoist_splits_for_dispatch_with(&[], &[], &[], false, non_reading_tex_work)
            }
            DispatchSplitMode::LegacyResourceOnly => {
                let n = split_gfx_only_textures_with(
                    &mut pb.textures,
                    &mut pb.split_texs,
                    &mut pb.split_tex_bloom,
                    non_reading_tex_work,
                );
                if n > 0 {
                    super::graph::count(super::graph::C_RG_SYNC_SPLITS_EMITTED, u64::from(n));
                }
                n
            }
        };
        if split_n > 0 {
            count(C_SYNC_SPLIT, u64::from(split_n));
            s.has_deferred_gfx.store(true, Release);
            if pb.has_compute_visible_splits() {
                s.has_compute_splits.store(true, Release);
            }
        }
        did_opt = did_opt && narrowed == 0 && !for_raytracing;
    }
    if !tail_buffers.is_empty() {
        p.record_conflicting_splits(list, tail_buffers, &[], &[]);
        if s.has_compute_splits.load(Relaxed) && !p.has_compute_visible_splits() {
            s.has_compute_splits.store(false, Release);
        }
        if s.has_deferred_gfx.load(Relaxed) && !p.has_deferred_gfx() {
            s.has_deferred_gfx.store(false, Release);
        }
        if graph_on
            && (p.try_merge_incoming(&[], tail_buffers, &[]) || try_fuse_clamp_tail_buffers(&mut p, tail_buffers))
        {
            did_opt = false;
        } else {
            if !p.is_empty() {
                p.record_opt(list, !did_opt);
            }
            p.copy_after = false;
            p.push(&[], tail_buffers, &[]);
            did_opt = false;
        }
    }
    p.record_opt(list, !did_opt);
    if for_raytracing && rt_global_covered && !rt_producers_clean {
        s.rt_producers_clean.store(true, Release);
    }
    rt_global_covered
}

/// Mode selected for `SYNC_SPLIT` hoisting right before a compute dispatch (`NS3-3.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DispatchSplitMode {
    None,
    RenderGraph,
    LegacyResourceOnly,
}

#[inline]
const fn dispatch_split_mode(
    sync_split_on: bool,
    rg_split_on: bool,
    graph_on: bool,
    is_compute_list: bool,
    for_raytracing: bool,
) -> DispatchSplitMode {
    if !sync_split_on || !rg_split_on || is_compute_list || for_raytracing {
        DispatchSplitMode::None
    } else if graph_on {
        DispatchSplitMode::RenderGraph
    } else {
        DispatchSplitMode::LegacyResourceOnly
    }
}

/// True when an incoming barrier batch contains only non-discard compute/copy
/// barriers (no graphics consumer stages and no `SYNC_RAYTRACING`), making it safe
/// to hoist non-conflicting graphics-consumer texture barriers in `Pending` into
/// `SYNC_SPLIT` pairs before flushing `Pending` on a merge conflict (`V5-D3`).
#[inline]
fn incoming_is_non_gfx_non_discard(
    kept: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) -> bool {
    const NON_GFX_AFTER: u32 = SYNC_COMPUTE_SHADING | SYNC_COPY | super::SYNC_CLEAR_UAV;
    !textures.iter().any(|t| t.discards_contents() || t.flags != 0 || (t.sync[1] & !NON_GFX_AFTER) != 0)
        && !buffers.iter().any(|b| (b.sync[1] & !NON_GFX_AFTER) != 0)
        && !kept.iter().any(|g| (g.sync[1] & !NON_GFX_AFTER) != 0)
}

/// True when `title_with_spans` may hoist `Pending` graphics-only texture barriers
/// across an incoming non-RT, non-gfx, non-discard barrier batch (`NS3-3.2`).
/// Prior `DispatchRays` calls on `list` already retired open split starts via
/// `prepare_raytracing_deferred`, and any future `DispatchRays` will retire newly
/// opened splits before RT, so `has_rt` does NOT permanently disable hoisting; any
/// incoming `SYNC_RAYTRACING` barrier is already rejected by `incoming_is_non_gfx_non_discard`.
#[inline]
fn can_hoist_title_splits(
    rg_split_on: bool,
    sync_split_on: bool,
    is_compute_list: bool,
    kept: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) -> bool {
    rg_split_on
        && sync_split_on
        && !is_compute_list
        && incoming_is_non_gfx_non_discard(kept, buffers, textures)
}

/// Processes a title `BarrierX` call's `(kept, buffers, textures)`.
/// `side_effects`: true when depth twins, aliased RT clears, or zero-copies bracket this call.
/// Returns `true` when buffered (recorded later), `false` when the caller should record now.
pub(crate) fn title(
    list: &HostList,
    kept: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    side_effects: bool,
) -> bool {
    title_with_spans(list, kept, buffers, textures, &[], side_effects)
}

/// [`title`] carrying resource-level backing spans (`discard_zero::Span`) for
/// RenderGraph alias-safe `SYNC_SPLIT` hoisting (`V5-D3`).
pub(super) fn title_with_spans(
    list: &HostList,
    kept: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    tex_res_spans: &[(usize, super::discard_zero::Span)],
    side_effects: bool,
) -> bool {
    if !on() {
        return false;
    }
    let s = &list.loom;
    let has_rt = s.has_raytracing.load(Acquire);
    // Pure texture-only barriers cannot observe/modify RTAS, `_pool`, or `post_bufs`:
    // leave any held `rtpar` barrier open so back-to-back TLAS/BLAS builds can overlap
    // until a draw, dispatch, copy, close, global barrier, or buffer barrier arrives.
    let held_rt = if !side_effects && kept.is_empty() && buffers.is_empty() {
        None
    } else if super::graph::on() {
        super::rtpar::take_held(list, has_rt)
    } else {
        super::rtpar::settle(list);
        None
    };
    count(C_TITLE_CALLS, 1);
    if side_effects {
        s.mark_rt_producers_dirty();
        if s.chain.load(Relaxed) != 0 {
            s.chain.store(0, Relaxed);
        }
        if held_rt.is_some() || s.has_pending.load(Acquire) || s.has_deferred_gfx.load(Acquire) {
            flush_slow_with(list, true, held_rt, &[], &[], &[], false);
        } else if s.has_res_chains.load(Acquire) {
            s.clear_res_chains_slow();
        }
        return false;
    }
    if held_rt.is_some() && s.chain.load(Relaxed) != 0 {
        s.chain.store(0, Relaxed);
    }
    let target_before = if has_rt {
        SYNC_COMPUTE_SHADING | SYNC_RAYTRACING
    } else {
        SYNC_COMPUTE_SHADING
    };
    if (!kept.is_empty() || s.chain.load(Relaxed) != 0) && (compute_chain() || compute_chain_tex()) {
        let chain_tex = compute_chain_tex();
        let start = kept.iter().map(|g| entry_level(g.sync)).max().unwrap_or(0);
        let all_compute_tex = textures.iter().all(|t| compute_layout(t.layout[0]));
        let chain = Chain {
            level: s.chain.load(Relaxed),
            access: s.chain_access.load(Relaxed),
            any: s.chain_any.load(Relaxed),
        };
        let tex_ok = textures.is_empty() || (chain_tex && all_compute_tex);
        if chain.level > 0 && tex_ok {
            let mut n = narrow_to_compute_target(kept, chain, target_before);
            n += narrow_buffers_to_compute_target(buffers, chain, target_before);
            if chain_tex {
                n += narrow_textures_to_compute_target(textures, chain, target_before);
            }
            count(C_CHAIN_CALLS, u64::from(n > 0));
            count(C_CHAIN_ENTRIES, u64::from(n));
        }
        if !tex_ok {
            s.chain.store(0, Relaxed);
        }
        let post_start = kept.iter().map(|g| entry_level(g.sync)).max().unwrap_or(0).min(start);
        let can_start = if chain_tex {
            post_start > 0
        } else {
            post_start > 0 && textures.is_empty()
        };
        if can_start {
            let (mut access, mut any) = (0u32, false);
            for g in kept.iter().filter(|g| entry_level(g.sync) > 0) {
                if g.access[0] == ACCESS_COMMON {
                    any = true;
                } else if g.access[0] != ACCESS_NO_ACCESS {
                    access |= g.access[0];
                }
            }
            let old_level = s.chain.load(Relaxed);
            if old_level == 0 || old_level <= post_start {
                if old_level == post_start {
                    access |= s.chain_access.load(Relaxed);
                    any |= s.chain_any.load(Relaxed);
                }
                s.chain_access.store(access, Relaxed);
                s.chain_any.store(any, Relaxed);
                s.chain.store(post_start, Relaxed);
            }
        }
    }
    if has_rt && kept.iter().any(|g| super::global_drains_raytracing_to_all(*g)) {
        s.has_raytracing.store(false, Release);
    }
    if !(barrier_coalesce() || sync_after_compute() || sync_split()) {
        if let Some(g) = held_rt {
            super::record_plain(&list.list7, &[g], &[], &[]);
        }
        return false;
    }
    let mut p = s.pending.lock();
    // Close any open `SYNC_SPLIT` end-half or scoped `owed_textures` touching an
    // incoming resource (or overlapping `poolheap_span`) BEFORE pushing or recording.
    p.record_conflicting_splits(list, buffers, textures, tex_res_spans);
    if s.has_compute_splits.load(Relaxed) && !p.has_compute_visible_splits() {
        s.has_compute_splits.store(false, Release);
    }
    p.record_conflicting_owed_textures(
        list,
        textures,
        has_rt || crate::rt::active(),
    );
    if s.has_deferred_gfx.load(Relaxed) && !p.has_deferred_gfx() {
        s.has_deferred_gfx.store(false, Release);
    }
    // `V3-4.4`: per-resource scoped compute chain revival (`read.buffers` & `read.textures`).
    // Tracks per-resource `Chain` across compute-only intervals (cleared by `loom::work`)
    // so scoped barriers narrow `SyncBefore -> SYNC_COMPUTE_SHADING` even when `kept` is empty.
    if (compute_chain() || compute_chain_tex()) && (!buffers.is_empty() || !textures.is_empty()) {
        let chain_tex = compute_chain_tex();
        let mut rn = 0u32;
        for b in buffers.iter_mut() {
            let orig_sync = b.sync;
            let orig_a0 = b.access[0];
            if let Some(rc) = p.get_res_chain(b.resource) {
                if narrows_before_target(b.sync[0], b.sync[1], b.access[0], rc, false, target_before) {
                    b.sync[0] = target_before;
                    rn += 1;
                }
            }
            let lvl = entry_level(orig_sync);
            if lvl > 0 {
                p.upsert_res_chain(
                    b.resource,
                    Chain {
                        level: lvl,
                        access: if orig_a0 == ACCESS_COMMON || orig_a0 == ACCESS_NO_ACCESS { 0 } else { orig_a0 },
                        any: orig_a0 == ACCESS_COMMON,
                    },
                );
            }
        }
        if chain_tex {
            for t in textures.iter_mut() {
                let orig_sync = t.sync;
                let orig_a0 = t.access[0];
                if compute_layout(t.layout[0]) {
                    if let Some(rc) = p.get_res_chain(t.resource) {
                        if narrows_before_target(
                            t.sync[0],
                            t.sync[1],
                            t.access[0],
                            rc,
                            t.layout[1] == LAYOUT_GENERIC_READ,
                            target_before,
                        ) {
                            t.sync[0] = target_before;
                            rn += 1;
                        }
                    }
                    let lvl = entry_level(orig_sync);
                    if lvl > 0 && compute_layout(t.layout[1]) {
                        p.upsert_res_chain(
                            t.resource,
                            Chain {
                                level: lvl,
                                access: if orig_a0 == ACCESS_COMMON || orig_a0 == ACCESS_NO_ACCESS { 0 } else { orig_a0 },
                                any: orig_a0 == ACCESS_COMMON,
                            },
                        );
                    } else if !compute_layout(t.layout[1]) {
                        p.remove_res_chain(t.resource);
                    }
                } else {
                    p.remove_res_chain(t.resource);
                }
            }
        }
        if rn > 0 {
            count(C_CHAIN_CALLS, 1);
            count(C_CHAIN_ENTRIES, u64::from(rn));
        }
        s.sync_res_chains_flag(&p);
    }
    let has_incoming = !kept.is_empty() || !buffers.is_empty() || !textures.is_empty();
    if let Some(g) = held_rt {
        p.copy_after = false;
        p.push(&[g], &[], &[]);
    }
    if has_incoming {
        let graph_on = super::graph::on();
        let rg_split = graph_on && super::graph::render_graph_split_on();
        if graph_on && !p.is_empty() {
            if !p.try_merge_incoming(kept, buffers, textures) {
                if can_hoist_title_splits(
                    rg_split,
                    sync_split(),
                    list.alloc_kind() == crate::allocators::COMPUTE,
                    kept,
                    buffers,
                    textures,
                ) {
                    let split_n = p.hoist_splits_for_dispatch_with(
                        buffers,
                        textures,
                        tex_res_spans,
                        false,
                        true,
                    );
                    if split_n > 0 {
                        count(C_SYNC_SPLIT, u64::from(split_n));
                        s.has_deferred_gfx.store(true, Release);
                        if p.has_compute_visible_splits() {
                            s.has_compute_splits.store(true, Release);
                        }
                    }
                }
                p.record(list);
                p.push(kept, buffers, textures);
            }
        } else {
            if p.copy_after || p.conflicts(buffers, textures) {
                p.record(list);
            }
            p.push(kept, buffers, textures);
        }
        if rg_split && !tex_res_spans.is_empty() {
            p.note_res_spans(tex_res_spans);
        }
    }
    s.has_pending.store(true, Release);
    true
}

fn entry_level(sync: [u32; 2]) -> u8 {
    if sync[0] & SYNC_ALL != 0 && sync[1] & SYNC_ALL != 0 {
        2
    } else if sync[0] & BROAD != 0 && sync[1] & BROAD != 0 {
        1
    } else {
        0
    }
}

#[inline]
fn narrows_before_target(
    before: u32,
    after: u32,
    access: u32,
    chain: Chain,
    copy_after: bool,
    target_before: u32,
) -> bool {
    let wider = before & !target_before != 0 && before & SYNC_HAS_COMPUTE != 0;
    let compute_access = access & !ACCESS_COMPUTE == 0 && chain.covers_access(access);
    let after_ok =
        after & !SYNC_SHADING == 0 || (copy_after && after & !(SYNC_SHADING | SYNC_COPY) == 0);
    let covered = chain.level >= 2 || (chain.level == 1 && before & !SYNC_SHADING == 0 && after_ok);
    wider && compute_access && covered
}

#[cfg(test)]
fn narrow_to_compute(kept: &mut [Global], chain: Chain) -> u32 {
    narrow_to_compute_target(kept, chain, SYNC_COMPUTE_SHADING)
}

fn narrow_to_compute_target(kept: &mut [Global], chain: Chain, target_before: u32) -> u32 {
    let mut n = 0;
    for g in kept.iter_mut() {
        if narrows_before_target(g.sync[0], g.sync[1], g.access[0], chain, false, target_before) {
            g.sync[0] = target_before;
            n += 1;
        }
    }
    n
}

fn narrow_buffers_to_compute_target(buffers: &mut [Buffer], chain: Chain, target_before: u32) -> u32 {
    let mut n = 0;
    for b in buffers.iter_mut() {
        if narrows_before_target(b.sync[0], b.sync[1], b.access[0], chain, false, target_before) {
            b.sync[0] = target_before;
            n += 1;
        }
    }
    n
}

fn compute_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON
            | LAYOUT_GENERIC_READ
            | LAYOUT_UNORDERED_ACCESS
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_GENERIC_READ
    )
}

fn narrow_textures_to_compute_target(textures: &mut [Texture], chain: Chain, target_before: u32) -> u32 {
    let mut n = 0;
    for t in textures.iter_mut() {
        if compute_layout(t.layout[0])
            && narrows_before_target(
                t.sync[0],
                t.sync[1],
                t.access[0],
                chain,
                t.layout[1] == LAYOUT_GENERIC_READ,
                target_before,
            )
        {
            t.sync[0] = target_before;
            n += 1;
        }
    }
    n
}

#[inline]
fn widen_sync_side_rt(sync: u32) -> u32 {
    if (sync & (SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) != 0
        && (sync & (SYNC_ALL | SYNC_SPLIT)) == 0
    {
        sync | SYNC_RAYTRACING
    } else {
        sync
    }
}

/// Adds `SYNC_RAYTRACING` onto `sync[side]` for every buffered barrier touching
/// compute-capable shading stages (excluding `SYNC_ALL` and `SYNC_SPLIT`).
fn widen_sync_for_raytracing_side(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    side: usize,
) {
    for g in globals.iter_mut() {
        g.sync[side] = widen_sync_side_rt(g.sync[side]);
    }
    for b in buffers.iter_mut() {
        b.sync[side] = widen_sync_side_rt(b.sync[side]);
    }
    for t in textures.iter_mut() {
        t.sync[side] = widen_sync_side_rt(t.sync[side]);
    }
}

fn push_owed_buffer(
    owed_buffers: &mut Vec<Buffer>,
    owed_global: &mut Option<Owed>,
    b: Buffer,
) {
    if let Some(existing) = owed_buffers.iter_mut().find(|e| e.resource == b.resource) {
        existing.sync[0] |= b.sync[0];
        existing.access[0] = super::merge_access(existing.access[0], b.access[0]);
        existing.access[1] = super::merge_access(existing.access[1], b.access[1]);
        return;
    }
    if owed_buffers.len() < MAX_OWED_SCOPED {
        owed_buffers.push(b);
    } else {
        owed_global
            .get_or_insert_with(Owed::default)
            .add(b.sync[0], b.access[0], b.access[1]);
    }
}

fn push_owed_texture(
    owed_textures: &mut Vec<Texture>,
    owed_tex_bloom: &mut u64,
    owed_global: &mut Option<Owed>,
    t: Texture,
) {
    if let Some(existing) = owed_textures
        .iter_mut()
        .find(|e| e.resource == t.resource && e.sub == t.sub && e.layout == t.layout)
    {
        existing.sync[0] |= t.sync[0];
        existing.access[0] = super::merge_access(existing.access[0], t.access[0]);
        existing.access[1] = super::merge_access(existing.access[1], t.access[1]);
        return;
    }
    let conflicts_layout = owed_textures
        .iter()
        .any(|e| e.resource == t.resource && super::sub_ranges_overlap(e.sub, t.sub));
    if !conflicts_layout && owed_textures.len() < MAX_OWED_SCOPED {
        *owed_tex_bloom |= ptr_bloom_bits(t.resource);
        owed_textures.push(t);
    } else {
        if conflicts_layout {
            // Evict any conflicting old-layout entries for `(t.resource, t.sub)`
            // into `owed_global` so a stale layout transition can never be emitted
            // after a newer layout change on the same subresource (`id=1334`).
            let g = owed_global.get_or_insert_with(Owed::default);
            let mut keep = 0usize;
            let mut new_bloom = 0u64;
            for i in 0..owed_textures.len() {
                let e = owed_textures[i];
                if e.resource == t.resource && super::sub_ranges_overlap(e.sub, t.sub) {
                    g.add(e.sync[0], ACCESS_UNORDERED_ACCESS, e.access[1]);
                } else {
                    new_bloom |= ptr_bloom_bits(e.resource);
                    owed_textures[keep] = e;
                    keep += 1;
                }
            }
            owed_textures.truncate(keep);
            *owed_tex_bloom = new_bloom;
        }
        owed_global
            .get_or_insert_with(Owed::default)
            .add(t.sync[0], ACCESS_UNORDERED_ACCESS, t.access[1]);
    }
}

/// Right before a compute dispatch: narrows `SyncAfter` on pure compute-UAV global,
/// buffer, and texture barriers from broader shading masks to `target_sync`
/// (keeping `SYNC_COPY` where allowed), recording resource-scoped `owed_buffers`
/// and same-layout `owed_textures` (`V5-A2`, avoiding global `Owed` WFI promotion)
/// and global `Owed` only for narrowed global barriers or overflow (>16).
#[allow(clippy::too_many_arguments)]
fn narrow_sync_after_for_dispatch_scoped(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    allow_copy_after: bool,
    target_sync: u32,
    collect_owed: bool,
    owed_state: &mut Option<Box<OwedState>>,
) -> u32 {
    let narrows = |after: u32, access: u32| {
        after & !target_sync != 0
            && after & SYNC_HAS_COMPUTE != 0
            && after & !SYNC_SHADING == 0
            && (access == ACCESS_COMMON || access & !ACCESS_COMPUTE == 0)
    };
    let narrows_copy = |after: u32, access: u32| {
        allow_copy_after
            && after & SYNC_HAS_COMPUTE != 0
            && after & !(SYNC_SHADING | SYNC_COPY) == 0
            && after & SYNC_SHADING & !target_sync != 0
            && access != ACCESS_COMMON
            && access & !(ACCESS_COMPUTE | ACCESS_COPY_SOURCE) == 0
    };
    let mut n = 0u32;
    for g in globals.iter_mut() {
        let before_compute_uav = g.sync[0] == SYNC_COMPUTE_SHADING
            && (g.access[0] == ACCESS_UNORDERED_ACCESS || g.access[0] == ACCESS_COMMON);
        if !before_compute_uav {
            continue;
        }
        if narrows(g.sync[1], g.access[1]) {
            g.sync[1] = target_sync;
            if collect_owed {
                let os = owed_state.get_or_insert_with(|| Box::new(OwedState::default()));
                os.global
                    .get_or_insert_with(Owed::default)
                    .add(g.sync[0], g.access[0], g.access[1]);
            }
            n += 1;
        } else if narrows_copy(g.sync[1], g.access[1]) {
            g.sync[1] = target_sync | (g.sync[1] & SYNC_COPY);
            if collect_owed {
                let os = owed_state.get_or_insert_with(|| Box::new(OwedState::default()));
                os.global.get_or_insert_with(Owed::default).add(
                    g.sync[0],
                    g.access[0],
                    g.access[1] & !ACCESS_COPY_SOURCE,
                );
            }
            n += 1;
        }
    }
    for b in buffers.iter_mut() {
        let before_compute_uav = b.sync[0] == SYNC_COMPUTE_SHADING
            && (b.access[0] == ACCESS_UNORDERED_ACCESS || b.access[0] == ACCESS_COMMON);
        if !before_compute_uav {
            continue;
        }
        let owed_after = if narrows(b.sync[1], b.access[1]) {
            b.sync[1] = target_sync;
            Some(b.access[1])
        } else if narrows_copy(b.sync[1], b.access[1]) {
            b.sync[1] = target_sync | (b.sync[1] & SYNC_COPY);
            let a = b.access[1] & !ACCESS_COPY_SOURCE;
            Some(if a == 0 { ACCESS_COMMON } else { a })
        } else {
            None
        };
        if let Some(after_acc) = owed_after {
            if collect_owed {
                let os = owed_state.get_or_insert_with(|| Box::new(OwedState::default()));
                push_owed_buffer(
                    &mut os.buffers,
                    &mut os.global,
                    Buffer {
                        sync: [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER],
                        access: [b.access[0], after_acc],
                        resource: b.resource,
                        offset: 0,
                        size: u64::MAX,
                    },
                );
            }
            n += 1;
        }
    }
    let deep = super::deep::on();
    for i in 0..textures.len() {
        let before_compute_uav = textures[i].sync[0] == SYNC_COMPUTE_SHADING
            && textures[i].access[0] == ACCESS_UNORDERED_ACCESS
            && textures[i].layout[0] == LAYOUT_UNORDERED_ACCESS;
        if !before_compute_uav {
            continue;
        }
        let owed_access = {
            let t = &mut textures[i];
            if narrows(t.sync[1], t.access[1]) && compute_layout(t.layout[1]) {
                t.sync[1] = target_sync;
                Some(t.access[1])
            } else if deep
                && let Some(owed_access) = super::deep::narrow_generic_read(
                    t,
                    SYNC_SHADING,
                    SYNC_HAS_COMPUTE,
                    ACCESS_COMPUTE,
                )
            {
                t.sync[1] |= target_sync;
                Some(owed_access)
            } else {
                None
            }
        };
        if let Some(raw_after) = owed_access {
            if collect_owed {
                let t_res = textures[i].resource;
                let t_sub = textures[i].sub;
                let l1 = textures[i].layout[1];
                let (before_acc, after_acc) = match l1 {
                    LAYOUT_UNORDERED_ACCESS => (
                        ACCESS_UNORDERED_ACCESS,
                        if raw_after == ACCESS_COMMON || raw_after == ACCESS_NO_ACCESS {
                            ACCESS_UNORDERED_ACCESS
                        } else {
                            raw_after
                        },
                    ),
                    // D3D12 Enhanced Barriers spec (Debug Layer id=1331): `AccessBefore =
                    // ACCESS_NO_ACCESS` is ONLY valid when `LayoutBefore == LAYOUT_UNDEFINED`
                    // or `SyncBefore == SYNC_NONE`. For same-layout SRV / GENERIC_READ owed
                    // textures (`SyncBefore = SYNC_COMPUTE_SHADING`), use read-only
                    // `ACCESS_SHADER_RESOURCE` (valid in all three layouts, zero cache flush).
                    LAYOUT_SHADER_RESOURCE => (ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE),
                    LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => (
                        ACCESS_SHADER_RESOURCE,
                        if raw_after == ACCESS_COMMON || raw_after == ACCESS_NO_ACCESS {
                            ACCESS_SHADER_RESOURCE
                        } else {
                            raw_after
                        },
                    ),
                    _ => (
                        ACCESS_UNORDERED_ACCESS,
                        if raw_after == ACCESS_NO_ACCESS {
                            ACCESS_COMMON
                        } else {
                            raw_after
                        },
                    ),
                };
                // If another entry in this same batch transitions an overlapping
                // subresource of `t_res` to a different layout, promote the owed
                // sync to `os.global` (evicting any conflicting `os.textures`) so
                // a deferred `[l1 -> l1]` barrier can never fire in the wrong layout.
                let batch_layout_conflict = textures.iter().enumerate().any(|(j, other)| {
                    j != i
                        && other.resource == t_res
                        && super::sub_ranges_overlap(other.sub, t_sub)
                        && (other.layout[0] != l1 || other.layout[1] != l1)
                });
                let os = owed_state.get_or_insert_with(|| Box::new(OwedState::default()));
                if batch_layout_conflict {
                    let g = os.global.get_or_insert_with(Owed::default);
                    let mut keep = 0usize;
                    let mut new_bloom = 0u64;
                    for k in 0..os.textures.len() {
                        let e = os.textures[k];
                        if e.resource == t_res && super::sub_ranges_overlap(e.sub, t_sub) {
                            g.add(e.sync[0], ACCESS_UNORDERED_ACCESS, e.access[1]);
                        } else {
                            new_bloom |= ptr_bloom_bits(e.resource);
                            os.textures[keep] = e;
                            keep += 1;
                        }
                    }
                    os.textures.truncate(keep);
                    os.tex_bloom = new_bloom;
                    g.add(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, after_acc);
                } else {
                    push_owed_texture(
                        &mut os.textures,
                        &mut os.tex_bloom,
                        &mut os.global,
                        Texture {
                            sync: [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER],
                            access: [before_acc, after_acc],
                            layout: [l1, l1],
                            resource: t_res,
                            sub: t_sub,
                            flags: 0,
                        },
                    );
                }
            }
            n += 1;
        }
    }
    n
}

#[cfg(test)]
fn narrow_sync_after_for_dispatch(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    allow_copy_after: bool,
) -> (u32, Owed) {
    narrow_sync_after_for_dispatch_target(globals, buffers, textures, allow_copy_after, SYNC_COMPUTE_SHADING)
}

#[cfg(test)]
fn narrow_sync_after_for_dispatch_target(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    allow_copy_after: bool,
    target_sync: u32,
) -> (u32, Owed) {
    let mut owed_state = None;
    let n = narrow_sync_after_for_dispatch_scoped(
        globals,
        buffers,
        textures,
        allow_copy_after,
        target_sync,
        true,
        &mut owed_state,
    );
    let mut combined = Owed::default();
    if let Some(os) = owed_state {
        if let Some(g) = os.global {
            combined.join(g);
        }
        for b in os.buffers {
            combined.add(b.sync[0], b.access[0], b.access[1]);
        }
        for t in os.textures {
            combined.add(t.sync[0], ACCESS_UNORDERED_ACCESS, t.access[1]);
        }
    }
    (n, combined)
}

/// Splits graphics-only-consumer `Texture` barriers right before a compute
/// dispatch into true D3D12 Enhanced Barriers `SYNC_SPLIT` pairs (matching the
/// D3D12 spec: both Begin and End share identical `AccessBefore`, `AccessAfter`,
/// `LayoutBefore`, and `LayoutAfter`; Begin sets `SyncAfter = SYNC_SPLIT`, End
/// sets `SyncBefore = SYNC_SPLIT`). Buffer barriers are intentionally NOT split
/// because shared multi-subrange buffers (`heapfeed`, `Shadow` arenas) can be
/// read at unrelated offsets by intervening compute dispatches.
#[cfg(test)]
fn split_gfx_only_for_dispatch(
    _buffers: &mut [Buffer],
    textures: &mut [Texture],
    _split_bufs: &mut Vec<Buffer>,
    split_texs: &mut Vec<Texture>,
    _split_buf_bloom: &mut u64,
    split_tex_bloom: &mut u64,
) -> u32 {
    split_gfx_only_textures(textures, split_texs, split_tex_bloom)
}

/// Partitions compute-visible open `SYNC_SPLIT` End halves (`(sync[1] & !SPLIT_GFX_ONLY_AFTER) != 0`)
/// into `out`, preserving pure `SPLIT_GFX_ONLY_AFTER` End halves in `split_texs` and
/// keeping `split_tex_spans` / `split_tex_bloom` synchronized.
fn partition_compute_visible_tex_splits(
    split_texs: &mut Vec<Texture>,
    mut split_tex_spans: Option<&mut Vec<super::discard_zero::Span>>,
    split_tex_bloom: &mut u64,
    out: &mut Vec<Texture>,
) -> usize {
    let mut keep = 0usize;
    let mut moved = 0usize;
    let mut new_bloom = 0u64;
    for i in 0..split_texs.len() {
        let st = split_texs[i];
        if (st.sync[1] & !SPLIT_GFX_ONLY_AFTER) != 0 {
            out.push(st);
            moved += 1;
        } else {
            new_bloom |= ptr_bloom_bits(st.resource);
            split_texs[keep] = st;
            if let Some(spans) = split_tex_spans.as_deref_mut()
                && i < spans.len()
            {
                spans[keep] = spans[i];
            }
            keep += 1;
        }
    }
    split_texs.truncate(keep);
    if let Some(spans) = split_tex_spans {
        spans.truncate(keep);
    }
    *split_tex_bloom = new_bloom;
    moved
}

#[cfg(test)]
fn split_gfx_only_textures(
    textures: &mut [Texture],
    split_texs: &mut Vec<Texture>,
    split_tex_bloom: &mut u64,
) -> u32 {
    split_gfx_only_textures_with(textures, split_texs, split_tex_bloom, false)
}

fn split_gfx_only_textures_with(
    textures: &mut [Texture],
    split_texs: &mut Vec<Texture>,
    split_tex_bloom: &mut u64,
    allow_rt_dsv_all_shading: bool,
) -> u32 {
    let mut n = 0u32;
    let len = textures.len();
    for i in 0..len {
        let t = &textures[i];
        let s0 = t.sync[0];
        let s1 = t.sync[1];
        if s0 == SYNC_NONE
            || s0 == SYNC_SPLIT
            || s1 == SYNC_NONE
            || s1 == SYNC_SPLIT
            || t.access[0] == ACCESS_NO_ACCESS
            || t.access[1] == ACCESS_NO_ACCESS
            || !super::graph::split_after_allowed(t, allow_rt_dsv_all_shading)
            || t.layout[0] == LAYOUT_UNDEFINED
            || t.layout[1] == LAYOUT_UNDEFINED
            || t.layout[0] == t.layout[1]
            || super::graph::is_compute_queue_layout(t.layout[0])
            || super::graph::is_compute_queue_layout(t.layout[1])
            || t.flags != 0
        {
            continue;
        }
        let res = t.resource;
        let sub = t.sub;
        let sub_exact = super::graph::on();
        // Never split if another entry in the same pending batch references an
        // overlapping subresource of this texture (same-batch `[Begin(R), Normal(R)]`
        // violates D3D12 id=533). Disjoint subresources may both be split.
        if textures.iter().enumerate().any(|(j, other)| {
            j != i && other.resource == res && (!sub_exact || super::sub_ranges_overlap(other.sub, sub))
        }) {
            continue;
        }
        let bits = ptr_bloom_bits(res);
        if (*split_tex_bloom & bits) == bits
            && split_texs
                .iter()
                .any(|p| p.resource == res && (!sub_exact || super::sub_ranges_overlap(p.sub, sub)))
        {
            continue;
        }
        let (begin, end_half) = super::graph::hoist_split_pair(*t);
        if !super::graph::split_pair_legal(begin, end_half) {
            continue;
        }
        textures[i] = begin;
        *split_tex_bloom |= bits;
        split_texs.push(end_half);
        n += 1;
    }
    n
}

/// Periodic 30 s Loom telemetry summary (called from `Meter`).
pub(crate) fn second(frames: f64) {
    super::discard_zero::poll(frames);
    {
        static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let ms = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
        crate::grc_flush::maybe_log_stats_5s(ms);
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static FRAMES: Mutex<f64> = Mutex::new(0.0);
    if !on() {
        return;
    }
    let total = {
        let mut f = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
        *f += frames;
        *f
    };
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let t = last.get_or_insert_with(std::time::Instant::now);
        if t.elapsed() < std::time::Duration::from_secs(30) {
            return;
        }
        *t = std::time::Instant::now();
    }
    *FRAMES.lock().unwrap_or_else(|e| e.into_inner()) = 0.0;
    super::rtpar::report(total);
    super::copybatch::report(total);
    super::graph::report(total);
    let per = |i: usize| C[i].swap(0, Relaxed) as f64 / total.max(1.0);
    let [calls, chain_calls, chain_entries, coalesced, sync_after, deferred, split_pairs] = [
        C_TITLE_CALLS,
        C_CHAIN_CALLS,
        C_CHAIN_ENTRIES,
        C_COALESCED,
        C_SYNC_AFTER,
        C_DEFERRED,
        C_SYNC_SPLIT,
    ]
    .map(per);
    if calls == 0.0 {
        return;
    }
    tracing::info!(
        title_calls = format_args!("{calls:.0}"),
        chain_narrowed_calls = format_args!("{chain_calls:.1}"),
        chain_narrowed_entries = format_args!("{chain_entries:.1}"),
        coalesced_calls = format_args!("{coalesced:.1}"),
        sync_after_narrowed = format_args!("{sync_after:.1}"),
        sync_split_pairs = format_args!("{split_pairs:.1}"),
        graphics_waits_owed = format_args!("{deferred:.1}"),
        "barriers: Loom per frame over the last 30 s"
    );
}

#[cfg(test)]
mod tests {
    use super::super::{
        ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET,
        SYNC_EXECUTE_INDIRECT, SYNC_RENDER_TARGET,
    };
    use super::*;

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], resource: usize) -> Texture {
        Texture { sync, access, layout, resource: resource as *mut _, sub: [0; 6], flags: 0 }
    }

    fn buf(sync: [u32; 2], access: [u32; 2], resource: usize) -> Buffer {
        Buffer { sync, access, resource: resource as *mut _, offset: 0, size: u64::MAX }
    }

    #[test]
    fn chain_respects_level_and_access_coverage() {
        let g = |b, a, ab| Global { sync: [b, a], access: [ab, ACCESS_COMMON] };
        let c1_uav = Chain { level: 1, access: ACCESS_UNORDERED_ACCESS, any: false };
        let c1_any = Chain { level: 1, access: 0, any: true };
        let c2_any = Chain { level: 2, access: 0, any: true };

        let mut k = [g(SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS)];
        assert_eq!(narrow_to_compute(&mut k, c1_uav), 1);
        assert_eq!(k[0].sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]);

        // Mangrove soundness: ACCESS_COMMON before must NOT narrow unless chain started with any.
        let mut k = [g(SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, ACCESS_COMMON)];
        assert_eq!(narrow_to_compute(&mut k, c1_uav), 0);
        assert_eq!(narrow_to_compute(&mut k, c1_any), 1);

        // SYNC_ALL before requires level-2 chain.
        let mut k = [g(SYNC_ALL, SYNC_ALL_SHADING, ACCESS_COMMON)];
        assert_eq!(narrow_to_compute(&mut k, c1_any), 0);
        assert_eq!(narrow_to_compute(&mut k, c2_any), 1);

        // Copy access before and ExecuteIndirect after must not narrow.
        let mut k = [
            g(SYNC_ALL, SYNC_ALL, ACCESS_COPY_DEST),
            g(SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT, ACCESS_UNORDERED_ACCESS),
        ];
        assert_eq!(narrow_to_compute(&mut k, c1_any), 0);
    }

    #[test]
    fn sync_after_only_narrows_pure_compute_uav_and_never_drops_rt_writes() {
        let mut globals = [
            // Pure compute UAV -> narrows!
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            // SYNC_ALL_SHADING before (could include PS UAV!) -> must NOT narrow!
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            // SYNC_ALL after -> must NOT narrow.
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            // ExecuteIndirect after -> must NOT narrow.
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            // Pure compute UAV -> shading | copy -> narrows keeping SYNC_COPY!
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            },
        ];
        let mut buffers = [buf(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0x100,
        )];
        let mut textures = [
            // RENDER_TARGET -> GENERIC_READ must NOT narrow (LarpCeption a521335)!
            tex(
                [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
                0x200,
            ),
            // Compute UAV -> SHADER_RESOURCE narrows!
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0x300,
            ),
            // Compute UAV -> GENERIC_READ narrows via deep::narrow_generic_read!
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
                0x400,
            ),
        ];
        let (n, owed) = narrow_sync_after_for_dispatch(&mut globals, &mut buffers, &mut textures, true);
        assert_eq!(n, 5);
        assert_eq!(globals[0].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(globals[1].sync[1], SYNC_ALL_SHADING);
        assert_eq!(globals[2].sync[1], SYNC_ALL);
        assert_eq!(globals[3].sync[1], SYNC_EXECUTE_INDIRECT);
        assert_eq!(globals[4].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        assert_eq!(buffers[0].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(textures[0].sync[1], SYNC_ALL_SHADING | SYNC_COPY);
        assert_eq!(textures[1].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(textures[2].sync[1], SYNC_COMPUTE_SHADING | SYNC_COPY);
        let g_owed = owed.global();
        assert_eq!(g_owed.sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER]);
        assert_eq!(g_owed.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
    }

    #[test]
    fn pending_splits_on_both_texture_and_buffer_conflicts() {
        let g = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS; 2],
        };
        let b1 = buf([SYNC_COMPUTE_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], 0x10);
        let b2 = buf([SYNC_COMPUTE_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], 0x20);
        let t1 = tex([SYNC_ALL_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2], 0x100);
        let t2 = tex([SYNC_ALL_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2], 0x200);
        let mut p = Pending::default();
        p.push(&[g], &[b1], &[t1]);
        assert!(!p.conflicts(&[b2], &[t2]));
        assert!(p.conflicts(&[b1], &[]));
        assert!(p.conflicts(&[], &[t1]));
    }

    #[test]
    fn owed_strips_no_access_bits() {
        let mut o = Owed::default();
        o.add(SYNC_COMPUTE_SHADING, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE);
        let g = o.global();
        assert_eq!(g.access[0] & ACCESS_NO_ACCESS, 0);
        assert_eq!(g.access[1], ACCESS_SHADER_RESOURCE);
    }

    #[test]
    fn split_gfx_only_emits_valid_begin_and_end_pairs() {
        let mut bufs = [
            // Shared multi-subrange buffers must NOT be split (compute may read other offsets).
            buf([SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT], 0x10),
            buf([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], 0x20),
        ];
        let mut texs = [
            // RT -> Pixel SRV (gfx-only consumer): splits with identical access & layout on both halves!
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x100,
            ),
            // UNDEFINED -> Pixel SRV: skipped (stay atomic)!
            tex(
                [SYNC_ALL, SYNC_PIXEL_SHADING],
                [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
                0x200,
            ),
        ];
        let (mut sb, mut st) = (Vec::new(), Vec::new());
        let (mut bb, mut tb) = (0u64, 0u64);
        let n = split_gfx_only_for_dispatch(&mut bufs, &mut texs, &mut sb, &mut st, &mut bb, &mut tb);
        assert_eq!(n, 1);
        assert_eq!(bufs[0].sync, [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT]);
        assert!(sb.is_empty());
        assert_eq!(texs[0].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(texs[0].access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        assert_eq!(texs[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(texs[1].sync, [SYNC_ALL, SYNC_PIXEL_SHADING]);
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(st[0].access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        assert_eq!(st[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    #[test]
    fn res_chains_tracks_per_resource_compute_narrowing() {
        let mut p = Pending::default();
        let r1 = 0x1000 as *mut std::ffi::c_void;
        let r2 = 0x2000 as *mut std::ffi::c_void;
        assert!(p.get_res_chain(r1).is_none());
        p.upsert_res_chain(r1, Chain { level: 1, access: ACCESS_UNORDERED_ACCESS, any: false });
        assert_eq!(
            p.get_res_chain(r1),
            Some(Chain { level: 1, access: ACCESS_UNORDERED_ACCESS, any: false })
        );
        assert!(p.get_res_chain(r2).is_none());
        p.remove_res_chain(r1);
        assert!(p.get_res_chain(r1).is_none());
    }

    #[test]
    fn has_res_chains_tracks_upsert_remove_and_clear() {
        let s = ListState::default();
        let r1 = 0x1000 as *mut std::ffi::c_void;
        let r2 = 0x2000 as *mut std::ffi::c_void;
        let c = Chain { level: 1, access: ACCESS_UNORDERED_ACCESS, any: false };
        assert!(!s.has_res_chains.load(Acquire));
        s.clear_res_chains();
        assert!(!s.has_res_chains.load(Acquire));

        {
            let mut p = s.pending.lock();
            p.upsert_res_chain(r1, c);
            p.upsert_res_chain(r2, c);
            s.sync_res_chains_flag(&p);
        }
        assert!(s.has_res_chains.load(Acquire));

        {
            let mut p = s.pending.lock();
            p.remove_res_chain(r1);
            s.sync_res_chains_flag(&p);
        }
        assert!(s.has_res_chains.load(Acquire));

        {
            let mut p = s.pending.lock();
            p.remove_res_chain(r2);
            s.sync_res_chains_flag(&p);
        }
        assert!(!s.has_res_chains.load(Acquire));

        // `clear_res_chains` (and `clear_res_chains_locked` used by `layer`/`work`/`flush_slow`)
        // drops entries and resets `has_res_chains` together under `pending`.
        {
            let mut p = s.pending.lock();
            p.upsert_res_chain(r1, c);
            s.sync_res_chains_flag(&p);
        }
        s.clear_res_chains();
        assert!(!s.has_res_chains.load(Acquire));
        assert!(s.pending.lock().res_chains.is_empty());

        {
            let mut p = s.pending.lock();
            p.upsert_res_chain(r2, c);
            s.sync_res_chains_flag(&p);
            s.clear_res_chains_locked(&mut p);
            assert!(p.res_chains.is_empty());
        }
        assert!(!s.has_res_chains.load(Acquire));
    }

    #[test]
    fn concurrent_res_chain_writers_and_clearers_preserve_flag_invariant() {
        let state = &ListState::default();
        let c = Chain { level: 2, access: ACCESS_UNORDERED_ACCESS, any: false };
        const ITERS: usize = 2_000;
        std::thread::scope(|scope| {
            for t in 0..2usize {
                scope.spawn(move || {
                    for i in 0..ITERS {
                        let r = (0x10000 + t * 0x1000 + (i & 15) * 0x10) as *mut std::ffi::c_void;
                        let mut p = state.pending.lock();
                        if i % 3 == 2 {
                            p.remove_res_chain(r);
                        } else {
                            p.upsert_res_chain(r, c);
                        }
                        state.sync_res_chains_flag(&p);
                    }
                });
            }
            scope.spawn(|| {
                for _ in 0..ITERS {
                    state.clear_res_chains();
                    let p = state.pending.lock();
                    assert_eq!(state.has_res_chains.load(Acquire), !p.res_chains.is_empty());
                }
            });
        });
        state.clear_res_chains();
        assert!(!state.has_res_chains.load(Acquire));
        assert!(state.pending.lock().res_chains.is_empty());
    }

    #[test]
    fn raytracing_dispatch_preserves_and_widens_sync_raytracing() {
        const CS_RT: u32 = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
        let mut globals = [
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            },
            Global {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
            },
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
        ];
        let mut buffers = [buf(
            [SYNC_COMPUTE_SHADING, SYNC_NON_PIXEL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0x100,
        )];
        let mut textures = [tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
            0x200,
        )];

        let (n, owed) =
            narrow_sync_after_for_dispatch_target(&mut globals, &mut buffers, &mut textures, true, CS_RT);
        assert_eq!(n, 3);
        assert_eq!(globals[0].sync[1], CS_RT);
        assert_eq!(buffers[0].sync[1], CS_RT);
        assert_eq!(textures[0].sync[1], CS_RT | SYNC_COPY);
        assert_eq!(owed.global().sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER]);
        assert_eq!(owed.global_with_rt(true).sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER | SYNC_RAYTRACING]);

        widen_sync_for_raytracing_side(&mut globals, &mut buffers, &mut textures, 1);
        assert_eq!(globals[1].sync[1], CS_RT);
        assert_eq!(globals[2].sync[1], SYNC_ALL, "SYNC_ALL must never be OR'd");
        assert_eq!(globals[3].sync[1], SYNC_SPLIT, "SYNC_SPLIT must never be OR'd");

        // Chain narrowing after DispatchRays preserves SYNC_RAYTRACING alongside SYNC_COMPUTE_SHADING.
        let c1 = Chain { level: 1, access: ACCESS_UNORDERED_ACCESS, any: false };
        let mut chain_g = [Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        }];
        assert_eq!(narrow_to_compute_target(&mut chain_g, c1, CS_RT), 1);
        assert_eq!(chain_g[0].sync[0], CS_RT);
        assert_eq!(narrow_to_compute_target(&mut chain_g, c1, CS_RT), 0);
    }

    #[test]
    fn raytracing_dispatch_flushes_owed_and_split_barriers_from_prior_dispatch() {
        assert!(!needs_raytracing_flush(false, false, false));
        assert!(needs_raytracing_flush(true, false, false));
        assert!(needs_raytracing_flush(false, true, false));
        assert!(needs_raytracing_flush(false, false, true));

        // 1. Prior regular `Dispatch` narrows `SYNC_ALL_SHADING` (and `SYNC_NON_PIXEL_SHADING`)
        // to `SYNC_COMPUTE_SHADING`, leaving `owed` with `has_pending == false`.
        for orig_after in [SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING] {
            let mut globals = [Global {
                sync: [SYNC_COMPUTE_SHADING, orig_after],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            }];
            let (n, owed) = narrow_sync_after_for_dispatch(&mut globals, &mut [], &mut [], true);
            assert_eq!(n, 1);
            assert_eq!(globals[0].sync[1], SYNC_COMPUTE_SHADING);

            let mut p = Pending::default();
            p.owed_mut().global = Some(owed);
            assert!(p.is_empty());

            // Subsequent `dispatch_raytracing` on a Direct list drains `p.owed_state` and emits
            // a global barrier whose `SyncAfter` includes `SYNC_RAYTRACING`.
            assert!(!prepare_raytracing_deferred(&mut p, true, false));
            assert!(!p.has_owed());
            let _ = widen_and_check_raytracing(&mut p, false);
            assert_eq!(p.globals.len(), 1);
            assert_ne!(p.globals[0].sync[1] & SYNC_RAYTRACING, 0);
            assert_eq!(p.globals[0].sync[1], OWED_GFX_AFTER | SYNC_RAYTRACING);
            assert_eq!(p.globals[0].sync[1] & SYNC_COMPUTE_SHADING, 0);
            assert_eq!(p.globals[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);

            // Graph optimization preserves `SYNC_RAYTRACING` coverage on `SyncAfter`.
            super::super::graph::optimize_batch_for_opts(
                &mut p.globals,
                &mut p.buffers,
                &mut p.textures,
                false,
                false,
                false,
            );
            assert_eq!(p.globals.len(), 1);
            assert_ne!(super::super::expand_sync(p.globals[0].sync[1]) & SYNC_RAYTRACING, 0);
        }

        // 2. Open `SYNC_SPLIT` texture end halves and `p.owed` are BOTH drained even when a
        // pending `SYNC_ALL` barrier causes `rt_global_covered == true`.
        let srv_split = tex(
            [SYNC_SPLIT, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x500,
        );
        let rt_split = tex(
            [SYNC_SPLIT, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0x600,
        );
        let mut p = Pending::default();
        p.push(
            &[Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] }],
            &[],
            &[],
        );
        p.owed_mut().global = Some(Owed {
            before: SYNC_COMPUTE_SHADING,
            access_before: ACCESS_UNORDERED_ACCESS,
            access_after: ACCESS_SHADER_RESOURCE,
            any_before: false,
            any_after: false,
        });
        p.split_texs.push(srv_split);
        p.split_texs.push(rt_split);
        p.split_tex_bloom = ptr_bloom_bits(srv_split.resource) | ptr_bloom_bits(rt_split.resource);
        assert!(!prepare_raytracing_deferred(&mut p, true, false));
        assert!(!p.has_owed());
        assert!(!p.has_splits());
        let covered = widen_and_check_raytracing(&mut p, true);
        assert!(covered);
        assert_eq!(p.textures.len(), 2);
        assert_eq!(p.textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING | SYNC_RAYTRACING]);
        // Non-shading render-target split end half is NOT widened with `SYNC_RAYTRACING`.
        assert_eq!(p.textures[1].sync, [SYNC_SPLIT, SYNC_RENDER_TARGET]);

        // 3. Conflicting split end half forces separate `record_splits` first.
        let mut p = Pending::default();
        p.push(&[], &[], &[tex(
            [SYNC_ALL_SHADING, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            [LAYOUT_SHADER_RESOURCE, super::super::LAYOUT_COPY_SOURCE],
            0x500,
        )]);
        p.split_texs.push(srv_split);
        p.split_tex_bloom = ptr_bloom_bits(srv_split.resource);
        assert!(prepare_raytracing_deferred(&mut p, true, false));
        assert_eq!(p.split_texs[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING | SYNC_RAYTRACING]);

        // 4. `rt_producers_clean` fails closed by default (`false`), requiring full GH #10D
        // until drained; once clean, widened compute+RT globals subsume the narrow RT barrier.
        let state = ListState::default();
        assert!(!state.rt_producers_clean());
        state.mark_rt_producers_clean();
        assert!(state.rt_producers_clean());
        state.mark_rt_producers_dirty();
        assert!(!state.rt_producers_clean());

        let cs_global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [
                ACCESS_UNORDERED_ACCESS,
                ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER,
            ],
        };
        let mut p_dirty = Pending::default();
        p_dirty.push(&[cs_global], &[], &[]);
        assert!(
            !widen_and_check_raytracing_for(&mut p_dirty, true, super::super::raytracing_barrier_for(false)),
            "dirty producers must NOT be subsumed by a compute-only global barrier (GH #10D)"
        );
        let mut p_clean = Pending::default();
        p_clean.push(&[cs_global], &[], &[]);
        assert!(
            widen_and_check_raytracing_for(&mut p_clean, true, super::super::raytracing_barrier_for(true)),
            "clean producers are subsumed once widened to CS|RT UAV -> UAV|SRV|CBV"
        );
    }

    #[test]
    fn clamp_tail_buffer_fuses_with_pending_execute_indirect_barrier() {
        let src = 0x1000 as *mut std::ffi::c_void;
        let count = 0x2000 as *mut std::ffi::c_void;
        let title_indirect = Buffer {
            sync: [SYNC_COMPUTE_SHADING, super::super::SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, super::super::ACCESS_INDIRECT_ARGUMENT],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        let clamp_src = Buffer {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS | super::super::ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        let clamp_count = Buffer { resource: count, ..clamp_src };

        let mut p = Pending::default();
        p.push(&[], &[title_indirect], &[]);
        assert!(!p.try_merge_incoming(&[], &[clamp_src, clamp_count], &[]));
        assert!(try_fuse_clamp_tail_buffers(&mut p, &[clamp_src, clamp_count]));
        assert_eq!(p.buffers.len(), 2);
        assert_eq!(p.buffers[0].resource, src);
        assert_eq!(
            p.buffers[0].sync,
            [SYNC_COMPUTE_SHADING | SYNC_COPY, super::super::SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING]
        );
        assert_eq!(
            p.buffers[0].access,
            [
                ACCESS_UNORDERED_ACCESS | super::super::ACCESS_COPY_DEST,
                super::super::ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE
            ]
        );
        assert_eq!(p.buffers[1].resource, count);

        // Guard: unsafe `ACCESS_COMMON` + `SYNC_COPY` or `ACCESS_NO_ACCESS` / `SYNC_SPLIT` must NOT fuse.
        let mut p_common = Pending::default();
        p_common.push(
            &[],
            &[Buffer {
                sync: [SYNC_COMPUTE_SHADING, super::super::SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_COMMON, super::super::ACCESS_INDIRECT_ARGUMENT],
                resource: src,
                offset: 0,
                size: u64::MAX,
            }],
            &[],
        );
        assert!(!try_fuse_clamp_tail_buffers(&mut p_common, &[clamp_src]));
        assert_eq!(p_common.buffers.len(), 1);
    }

    #[test]
    fn alias_texture_tail_fuses_with_pending_loom_barriers() {
        let mut p = Pending::default();
        // Title transitioned source texture `0x700` from RT -> SRV (buffered in Loom).
        p.push(
            &[],
            &[],
            &[tex(
                [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
                [super::super::ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [super::super::LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x700,
            )],
        );
        // `texture::alias` arrives with `there` (source SRV -> COPY_SOURCE) + GH #7 `to_before`
        // (dest COMMON -> COMMON SRV -> COPY_DEST on `0x800`).
        let tail = [
            tex(
                [SYNC_ALL_SHADING, SYNC_COPY],
                [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
                [LAYOUT_SHADER_RESOURCE, super::super::LAYOUT_COPY_SOURCE],
                0x700,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_COPY],
                [ACCESS_SHADER_RESOURCE, super::super::ACCESS_COPY_DEST],
                [LAYOUT_COMMON, LAYOUT_COMMON],
                0x800,
            ),
        ];
        assert!(p.try_merge_incoming(&[], &[], &tail));
        assert_eq!(p.textures.len(), 2);
        // Source fused directly RT -> COPY_SOURCE; GH #7 dest barrier preserved intact.
        assert_eq!(p.textures[0].layout, [super::super::LAYOUT_RENDER_TARGET, super::super::LAYOUT_COPY_SOURCE]);
        assert_eq!(p.textures[0].sync, [SYNC_RENDER_TARGET, SYNC_COPY]);
        assert_eq!(p.textures[1].resource, 0x800 as *mut _);
        assert_eq!(p.textures[1].access, [ACCESS_SHADER_RESOURCE, super::super::ACCESS_COPY_DEST]);
    }

    #[test]
    fn selective_split_partition_and_disjoint_pending_absorb_keep_unrelated_splits() {
        let mut split_bufs = Vec::new();
        let mut split_texs = vec![
            Texture {
                sync: [SYNC_SPLIT, SYNC_PIXEL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                resource: 0x100 as *mut _,
                sub: [0, 1, 0, 1, 0, 1],
                flags: 0,
            },
            Texture {
                sync: [SYNC_SPLIT, SYNC_PIXEL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                resource: 0x100 as *mut _,
                sub: [1, 1, 0, 1, 0, 1],
                flags: 0,
            },
        ];
        let mut bb = 0u64;
        let mut tb = ptr_bloom_bits(0x100 as *mut _);
        let mut scratch = super::super::graph::SplitScratch::default();
        let incoming = [Texture {
            sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, super::super::LAYOUT_COPY_SOURCE],
            resource: 0x100 as *mut _,
            sub: [0, 1, 0, 1, 0, 1],
            flags: 0,
        }];
        let (mb, mt) = partition_conflicting_splits(
            &mut split_bufs,
            &mut split_texs,
            &mut bb,
            &mut tb,
            &mut scratch,
            &[],
            &incoming,
        );
        assert_eq!((mb, mt), (0, 1));
        assert_eq!(scratch.texs.len(), 1);
        assert_eq!(scratch.texs[0].sub[0], 0);
        // Mip 1 stayed split-open!
        assert_eq!(split_texs.len(), 1);
        assert_eq!(split_texs[0].sub[0], 1);

        // Absorbing disjoint split into pending succeeds; overlapping fails.
        let mut p = Pending::default();
        p.push(&[], &[], &[tex([SYNC_COMPUTE_SHADING; 2], [ACCESS_UNORDERED_ACCESS; 2], [LAYOUT_UNORDERED_ACCESS; 2], 0x200)]);
        p.split_texs.push(split_texs[0]);
        p.split_tex_bloom = ptr_bloom_bits(0x100 as *mut _);
        assert!(p.try_absorb_splits_into_pending());
        assert!(!p.has_splits());
        assert_eq!(p.textures.len(), 2);

        p.split_texs.push(split_texs[0]);
        p.split_tex_bloom = ptr_bloom_bits(0x100 as *mut _);
        assert!(!p.try_absorb_splits_into_pending());
        assert!(p.has_splits());

        // Mixed `[conflicting, disjoint]` End halves: disjoint absorbs into `Pending`,
        // conflicting stays in `split_texs` (returns `false` so conflicting emits first!).
        let disjoint_end = Texture {
            sync: [SYNC_SPLIT, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            resource: 0x300 as *mut _,
            sub: [0, 1, 0, 1, 0, 1],
            flags: 0,
        };
        let mut p_mix = Pending::default();
        p_mix.push(
            &[],
            &[],
            &[tex(
                [SYNC_COMPUTE_SHADING; 2],
                [ACCESS_UNORDERED_ACCESS; 2],
                [LAYOUT_UNORDERED_ACCESS; 2],
                0x100,
            )],
        );
        p_mix.split_texs.push(split_texs[0]);
        p_mix.split_texs.push(disjoint_end);
        p_mix.split_tex_bloom = ptr_bloom_bits(0x100 as *mut _) | ptr_bloom_bits(0x300 as *mut _);
        assert!(!p_mix.try_absorb_splits_into_pending());
        assert_eq!(p_mix.split_texs.len(), 1);
        assert_eq!(p_mix.split_texs[0].resource, 0x100 as *mut _);
        assert_eq!(p_mix.textures.len(), 2);
        assert_eq!(p_mix.textures[1].resource, 0x300 as *mut _);

        // `RT/DSV -> COPY_SOURCE` splits across non-reading buffer copy (`allow_rt_dsv_all_shading = true`)
        // and sets `has_compute_visible_splits()` so any subsequent compute dispatch closes it!
        let mut p_copy = Pending::default();
        p_copy.push(
            &[],
            &[],
            &[tex(
                [SYNC_RENDER_TARGET, SYNC_COPY],
                [ACCESS_RENDER_TARGET, super::super::ACCESS_COPY_SOURCE],
                [LAYOUT_RENDER_TARGET, super::super::LAYOUT_COPY_SOURCE],
                0x400,
            )],
        );
        p_copy.note_res_spans(&[(
            0x400,
            super::super::discard_zero::committed_span(0x400, 1, 1, super::super::WHOLE),
        )]);
        assert_eq!(p_copy.hoist_splits_for_dispatch_with(&[], &[], &[], false, false), 0);
        assert_eq!(p_copy.hoist_splits_for_dispatch_with(&[], &[], &[], false, true), 1);
        assert!(p_copy.has_compute_visible_splits());
        assert!(super::super::graph::split_pair_legal(p_copy.textures[0], p_copy.split_texs[0]));
        // Subsequent `buffer_and_texture_copy_before(..., &[])` (`hoist_non_reading_splits = false`,
        // e.g. `read_back` / `owned_footprint_source` `CopyTextureRegion`) MUST close the open
        // `RT -> COPY_SOURCE` split into `Pending` (leaving zero open splits before the copy!).
        p_copy.textures.clear();
        p_copy.tex_bloom = 0;
        p_copy.buffers.push(Buffer {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [ACCESS_COMMON, super::super::ACCESS_COPY_DEST],
            resource: 0x500 as *mut _,
            offset: 0,
            size: u64::MAX,
        });
        assert!(p_copy.try_absorb_splits_into_pending());
        assert!(!p_copy.has_splits());
        assert_eq!(p_copy.textures.len(), 1);
        assert_eq!(p_copy.textures[0].sync, [SYNC_SPLIT, SYNC_COPY]);

        // Disjoint mips of the same texture both split; overlapping subresources stay atomic.
        if super::super::graph::on() {
            let mut disjoint = [
                Texture {
                    sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                    access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                    layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    resource: 0x300 as *mut _,
                    sub: [0, 1, 0, 1, 0, 1],
                    flags: 0,
                },
                Texture {
                    sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                    access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                    layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    resource: 0x300 as *mut _,
                    sub: [1, 1, 0, 1, 0, 1],
                    flags: 0,
                },
            ];
            let (mut sb, mut st) = (Vec::new(), Vec::new());
            let (mut bbl, mut tbl) = (0u64, 0u64);
            assert_eq!(split_gfx_only_for_dispatch(&mut [], &mut disjoint, &mut sb, &mut st, &mut bbl, &mut tbl), 2);
            assert_eq!(st.len(), 2);

            let mut p = Pending::default();
            let copy_g = Global {
                sync: [SYNC_COPY, SYNC_ALL_SHADING],
                access: [super::super::ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            };
            p.push(&[copy_g], &[], &[]);
            p.copy_after = true;
            // Incoming title barrier merges into a held `copy_after` and clears `copy_after`.
            let title_g = Global {
                sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
                access: [super::super::ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            };
            assert!(p.try_merge_incoming(&[title_g], &[], &[]));
            assert!(!p.copy_after);
            assert_eq!(p.calls, 2);
            assert_eq!(p.globals.len(), 1);
            // Disjoint post-copy buffer barriers merge cleanly; conflicting same-buffer barrier rejects.
            let b1 = Buffer {
                sync: [SYNC_COPY, SYNC_ALL_SHADING],
                access: [super::super::ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
                resource: 0x900 as *mut _,
                offset: 0,
                size: u64::MAX,
            };
            let b2 = Buffer { resource: 0xA00 as *mut _, ..b1 };
            let b1_conflict = Buffer {
                sync: [SYNC_ALL_SHADING, SYNC_COPY],
                access: [ACCESS_SHADER_RESOURCE, super::super::ACCESS_COPY_SOURCE],
                resource: 0x900 as *mut _,
                offset: 0,
                size: u64::MAX,
            };
            assert!(p.try_merge_incoming(&[], &[b1], &[]));
            assert!(p.try_merge_incoming(&[], &[b2], &[]));
            assert!(!p.try_merge_incoming(&[], &[b1_conflict], &[]));
            assert_eq!(p.buffers.len(), 2);

            // `push_owed_global` absorbs covered globals via `graph::global_dominates` (honoring
            // the NVIDIA `SYNC_COPY + ACCESS_COMMON` guard) instead of dropping silently.
            let mut gs = vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            }];
            let covered_wait = Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            };
            push_owed_global(&mut gs, covered_wait, true);
            assert_eq!(gs.len(), 1);
            let mut gs_common = vec![Global {
                sync: [SYNC_ALL, SYNC_ALL_SHADING | SYNC_COPY],
                access: [ACCESS_COMMON, ACCESS_COMMON],
            }];
            let copy_wait = Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
                access: [ACCESS_UNORDERED_ACCESS, super::super::ACCESS_COPY_SOURCE],
            };
            push_owed_global(&mut gs_common, copy_wait, true);
            assert_eq!(gs_common.len(), 2);

            // `Pending` sheds 128 B (merge_plan + split_scratch moved to TLS; unused split_bufs/bloom dropped).
            assert!(
                std::mem::size_of::<Pending>() <= 200,
                "Pending unexpectedly grew: {} B",
                std::mem::size_of::<Pending>()
            );

            // `discard_trailing_rt_barrier` fails closed unless compute + idle + RT held.
            let mut state = ListState::default();
            assert!(!state.discard_trailing_rt_barrier());
            state.is_compute.store(true, Relaxed);
            assert!(!state.discard_trailing_rt_barrier());
            for is_compute in [false, true] {
                for has_pending in [false, true] {
                    for has_deferred_gfx in [false, true] {
                        for has_rt_held in [false, true] {
                            let expected = is_compute && !has_pending && !has_deferred_gfx && has_rt_held;
                            assert_eq!(
                                can_discard_trailing_rt(is_compute, has_pending, has_deferred_gfx, has_rt_held),
                                expected
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn scoped_owed_keeps_buffers_and_textures_off_global_and_handles_conflicts() {
        let mut p = Pending::default();
        let mut buffers = [buf(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0x1100,
        )];
        let mut textures = [
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0x2200,
            ),
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                0x3300,
            ),
        ];
        let n = narrow_sync_after_for_dispatch_scoped(
            &mut [],
            &mut buffers,
            &mut textures,
            true,
            SYNC_COMPUTE_SHADING,
            true,
            &mut p.owed_state,
        );
        assert_eq!(n, 3);
        let os = p.owed_state.as_deref().expect("owed_state allocated");
        assert!(os.global.is_none(), "scoped buffer/texture narrowing must not emit global Owed");
        assert_eq!(os.buffers.len(), 1);
        assert_eq!(os.buffers[0].sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER]);
        assert_eq!(os.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert_eq!(os.textures.len(), 2);
        assert_eq!(os.textures[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(os.textures[0].access, [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE]);
        assert_eq!(os.textures[1].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS]);
        assert_eq!(os.textures[1].access, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]);

        // Draining into an empty Pending absorbs all scoped owed entries with 0 globals.
        assert!(!p.drain_owed_into_pending(true, false));
        assert!(p.globals.is_empty());
        assert_eq!(p.buffers.len(), 1);
        assert_eq!(p.textures.len(), 2);
        assert!(!p.has_owed());

        // RT drain adds `SYNC_RAYTRACING` onto scoped owed buffers and textures while
        // keeping `SYNC_COMPUTE_SHADING` off `SyncAfter`, and flags overlapping textures.
        let mut p2 = Pending::default();
        p2.push(
            &[],
            &[],
            &[tex(
                [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
                [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
                0x2200,
            )],
        );
        let mut b2 = [buf(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0x4400,
        )];
        let mut t2 = [tex(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x2200,
        )];
        let n2 = narrow_sync_after_for_dispatch_scoped(
            &mut [],
            &mut b2,
            &mut t2,
            true,
            SYNC_COMPUTE_SHADING,
            true,
            &mut p2.owed_state,
        );
        assert_eq!(n2, 2);
        assert!(prepare_raytracing_deferred(&mut p2, true, false));
        assert_eq!(p2.buffers.len(), 1);
        assert_eq!(p2.buffers[0].sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER | SYNC_RAYTRACING]);
        let rem = &p2.owed_state.as_deref().unwrap().textures;
        assert_eq!(rem.len(), 1);
        assert_eq!(rem[0].sync, [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER | SYNC_RAYTRACING]);

        // Overflow (>16 distinct buffers) folds cleanly into global `Owed`.
        let mut os_over = Some(Box::new(OwedState::default()));
        let mut many: Vec<Buffer> = (1..=18usize)
            .map(|i| {
                buf(
                    [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                    [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                    i * 0x100,
                )
            })
            .collect();
        let nm = narrow_sync_after_for_dispatch_scoped(
            &mut [],
            &mut many,
            &mut [],
            true,
            SYNC_COMPUTE_SHADING,
            true,
            &mut os_over,
        );
        assert_eq!(nm, 18);
        let os_over = os_over.unwrap();
        assert_eq!(os_over.buffers.len(), MAX_OWED_SCOPED);
        assert!(os_over.global.is_some());
    }

    #[test]
    fn loom_render_graph_split_hoist_and_alias_span_partition_work_together() {
        use super::super::discard_zero::pooled_exact_span;

        let span_a = pooled_exact_span(0xB000, 0, 4096);
        let span_a_alias = pooled_exact_span(0xB000, 2048, 6144);
        let span_b = pooled_exact_span(0xB000, 8192, 12288);

        let mut p = Pending::default();
        p.push(
            &[],
            &[],
            &[
                tex(
                    [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                    [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                    [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    0x1000,
                ),
                tex(
                    [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                    [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                    [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                    0x2000,
                ),
            ],
        );
        p.note_res_spans(&[(0x1000, span_a), (0x2000, span_b)]);
        assert_eq!(p.hoist_splits_for_dispatch(&[], &[], &[], false), 2);
        assert_eq!(p.split_texs.len(), 2);
        assert_eq!(p.textures[0].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(p.textures[1].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);

        // An incoming barrier on a DIFFERENT resource 0x3000 whose poolheap span overlaps
        // 0x1000 MUST close 0x1000's open split while keeping disjoint 0x2000 hoisted!
        let incoming = [tex(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x3000,
        )];
        let incoming_spans = [(0x3000usize, span_a_alias)];
        let mut closed = Vec::new();
        let meta = p.split_meta.as_deref_mut().unwrap();
        let moved = partition_conflicting_tex_splits_with_spans(
            &mut p.split_texs,
            &mut meta.split_tex_spans,
            &mut p.split_tex_bloom,
            &mut closed,
            &incoming,
            &incoming_spans,
        );
        assert_eq!(moved, 1);
        assert_eq!(closed[0].resource as usize, 0x1000);
        assert_eq!(p.split_texs.len(), 1);
        assert_eq!(p.split_texs[0].resource as usize, 0x2000);
        assert_eq!(meta.split_tex_spans, vec![span_b]);
        assert!(std::mem::size_of::<Pending>() <= 200);
    }

    #[test]
    fn ns3_32_sync_split_no_pascal_leak_no_same_layout_and_resumes_after_rt() {
        use super::super::discard_zero::pooled_exact_span;

        // 1. Turning `LARP_RENDER_GRAPH_SPLIT` off (auto-OFF on Maxwell/Pascal/`one_queue`
        //    or explicit `=0`) MUST NEVER leak into `LegacyResourceOnly` (`split_gfx_only_textures`).
        assert_eq!(dispatch_split_mode(true, false, true, false, false), DispatchSplitMode::None);
        assert_eq!(dispatch_split_mode(true, false, false, false, false), DispatchSplitMode::None);
        assert_eq!(dispatch_split_mode(false, true, true, false, false), DispatchSplitMode::None);
        assert_eq!(dispatch_split_mode(true, true, true, true, false), DispatchSplitMode::None);
        assert_eq!(dispatch_split_mode(true, true, true, false, true), DispatchSplitMode::None);
        assert_eq!(dispatch_split_mode(true, true, true, false, false), DispatchSplitMode::RenderGraph);
        assert_eq!(
            dispatch_split_mode(true, true, false, false, false),
            DispatchSplitMode::LegacyResourceOnly
        );

        // 2. `split_gfx_only_textures` skips same-layout barriers (`layout[0] == layout[1]`)
        //    and `COMPUTE_QUEUE_*` layouts while still splitting valid cross-layout barriers.
        let mut texs = [
            tex(
                [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET],
                [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET],
                [LAYOUT_RENDER_TARGET, LAYOUT_RENDER_TARGET],
                0xA100,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_COMMON, LAYOUT_COMMON],
                0xA200,
            ),
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [super::super::LAYOUT_COMPUTE_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0xA300,
            ),
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0xA400,
            ),
        ];
        let (mut sb, mut st) = (Vec::new(), Vec::new());
        let (mut bb, mut tb) = (0u64, 0u64);
        let n = split_gfx_only_for_dispatch(&mut [], &mut texs, &mut sb, &mut st, &mut bb, &mut tb);
        assert_eq!(n, 1, "only the valid cross-layout non-compute-queue barrier may split");
        assert_eq!(texs[0].sync, [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET]);
        assert_eq!(texs[1].sync, [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING]);
        assert_eq!(texs[2].sync, [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING]);
        assert_eq!(texs[3].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(st.len(), 1);
        assert_eq!(st[0].resource as usize, 0xA400);

        // 3. `DispatchRays` retires open split starts as a clean boundary, without permanently
        //    disabling `SYNC_SPLIT` hoisting for subsequent independent dispatches after RT!
        //    Also verifies `C_RG_SYNC_SPLITS_EMITTED` increments honestly on real hoist.
        let span1 = pooled_exact_span(0xC000, 0, 4096);
        let span2 = pooled_exact_span(0xC000, 8192, 12288);
        let mut p = Pending::default();
        p.push(
            &[],
            &[],
            &[tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0xB100,
            )],
        );
        p.note_res_spans(&[(0xB100, span1)]);
        let before_c = super::super::graph::schedule_stage0_counters();
        assert_eq!(p.hoist_splits_for_dispatch(&[], &[], &[], false), 1);
        let mid_c = super::super::graph::schedule_stage0_counters();
        assert!(
            mid_c.rg_sync_splits_emitted >= before_c.rg_sync_splits_emitted + 1,
            "hoist_splits_for_dispatch must honestly increment rg_sync_splits_emitted"
        );
        // Simulate `DispatchRays`: retires open split start before RT!
        p.clear_pending();
        assert!(prepare_raytracing_deferred(&mut p, true, false));
        assert_eq!(p.split_texs[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING | SYNC_RAYTRACING]);
        p.clear_splits();

        // After `DispatchRays`, incoming non-RT compute barrier allows hoisting again,
        // while an incoming `SYNC_RAYTRACING` barrier rejects hoisting.
        let incoming_cs = [buf(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0xD100,
        )];
        let incoming_rt = [Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_RAYTRACING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        }];
        assert!(can_hoist_title_splits(true, true, false, &[], &incoming_cs, &[]));
        assert!(!can_hoist_title_splits(true, true, false, &incoming_rt, &[], &[]));

        p.push(
            &[],
            &[],
            &[tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0xB200,
            )],
        );
        p.note_res_spans(&[(0xB200, span2)]);
        assert_eq!(p.hoist_splits_for_dispatch(&incoming_cs, &[], &[], false), 1);
        let after_c = super::super::graph::schedule_stage0_counters();
        assert!(after_c.rg_sync_splits_emitted >= mid_c.rg_sync_splits_emitted + 1);
        assert_eq!(p.textures[0].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(p.split_texs.len(), 1);
        assert_eq!(p.split_texs[0].resource as usize, 0xB200);
    }

    #[test]
    fn push_owed_texture_evicts_conflicting_layout_to_global() {
        let mut owed_textures = Vec::new();
        let mut bloom = 0u64;
        let mut owed_global = None;
        let res = 0x52B6_8730usize;
        push_owed_texture(
            &mut owed_textures,
            &mut bloom,
            &mut owed_global,
            tex(
                [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER],
                [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                res,
            ),
        );
        assert_eq!(owed_textures.len(), 1);
        assert!(owed_global.is_none());

        // Overlapping subresource with a different layout must evict the stale
        // UA->UA entry out of `owed_textures` into `owed_global` (`id=1334`).
        let mut srv = tex(
            [SYNC_COMPUTE_SHADING, OWED_GFX_AFTER],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
            res,
        );
        srv.sub = [0, 0, 0, 0, 0, 0];
        push_owed_texture(&mut owed_textures, &mut bloom, &mut owed_global, srv);
        assert!(owed_textures.is_empty());
        assert_eq!(bloom, 0);
        assert!(owed_global.is_some());
    }

    #[test]
    fn rt_dsv_all_shading_splits_across_non_reading_work_and_closes_before_compute() {
        use super::super::discard_zero::committed_span;
        use super::super::{
            ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE,
            SYNC_DEPTH_STENCIL, WHOLE,
        };

        let span_rt = committed_span(0xE100, 1, 1, WHOLE);
        let span_dsv = committed_span(0xE200, 1, 1, WHOLE);
        let span_gfx = committed_span(0xE300, 1, 1, WHOLE);

        let rt_all_shading = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xE100,
        );
        let dsv_all_shading = tex(
            [SYNC_DEPTH_STENCIL, SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL],
            [
                ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ,
            ],
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_GENERIC_READ],
            0xE200,
        );
        let gfx_only = tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xE300,
        );

        // Before a real title compute `Dispatch` (`allow_rt_dsv_all_shading = false`),
        // ONLY pure `SPLIT_GFX_ONLY_AFTER` splits; `RT/DSV -> ALL_SHADING` stays atomic!
        let mut p_real = Pending::default();
        p_real.push(&[], &[], &[rt_all_shading, dsv_all_shading, gfx_only]);
        p_real.note_res_spans(&[(0xE100, span_rt), (0xE200, span_dsv), (0xE300, span_gfx)]);
        assert_eq!(p_real.hoist_splits_for_dispatch_with(&[], &[], &[], false, false), 1);
        assert!(!p_real.has_compute_visible_splits());
        assert_eq!(p_real.split_texs.len(), 1);
        assert_eq!(p_real.split_texs[0].resource as usize, 0xE300);

        // Across provably non-texture-reading work (`clamp_before` / non-reading barrier merge,
        // `allow_rt_dsv_all_shading = true`), ALL THREE split with legal Begin/End halves!
        let mut p_nonread = Pending::default();
        p_nonread.push(&[], &[], &[rt_all_shading, dsv_all_shading, gfx_only]);
        p_nonread.note_res_spans(&[(0xE100, span_rt), (0xE200, span_dsv), (0xE300, span_gfx)]);
        assert_eq!(p_nonread.hoist_splits_for_dispatch_with(&[], &[], &[], false, true), 3);
        assert!(p_nonread.has_compute_visible_splits());
        for (begin, end) in p_nonread.textures.iter().zip(p_nonread.split_texs.iter()) {
            assert!(super::super::graph::split_pair_legal(*begin, *end));
        }

        // Before the next real title `Dispatch`, `partition_compute_visible_tex_splits`
        // closes ONLY the two `SYNC_ALL_SHADING` End halves and keeps `gfx_only` hoisted!
        let mut closed = Vec::new();
        let mut spans = p_nonread
            .split_meta
            .as_deref_mut()
            .map(|m| &mut m.split_tex_spans);
        let moved = partition_compute_visible_tex_splits(
            &mut p_nonread.split_texs,
            spans.as_deref_mut(),
            &mut p_nonread.split_tex_bloom,
            &mut closed,
        );
        assert_eq!(moved, 2);
        assert_eq!(closed.len(), 2);
        assert!(!p_nonread.has_compute_visible_splits());
        assert_eq!(p_nonread.split_texs.len(), 1);
        assert_eq!(p_nonread.split_texs[0].resource as usize, 0xE300);
    }
}
