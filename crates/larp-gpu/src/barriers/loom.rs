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
//!    - `Pending` buffers `Global`, `Buffer` (preserving ButterCreme's scoped buffer
//!      barriers!), and `Texture` entries, splitting on both texture and buffer conflicts.
//!    - `Owed` tracks exact `before` sync and accesses, strips `ACCESS_NO_ACCESS` before
//!      bit-OR (avoiding D3D12 debug layer ID 1332), checks `Global::global_takes()`, and
//!      checks full `deep::subsumes` before eliding an owed graphics wait.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{
    ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS,
    ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Buffer, Global, LAYOUT_COMMON,
    LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE,
    LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY,
    SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING, SYNC_VERTEX_SHADING, Texture,
};
use crate::host::{FastMutex, HostList};

fn env_on_by_default(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn env_opt_in(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// `LARP_COMPUTE_CHAIN=1` (opt-in; `LARP_COMPUTE_CHAIN_TEX` includes the chain).
fn compute_chain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_opt_in("LARP_COMPUTE_CHAIN"))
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
                || sync_after_compute();
            let on = loom || super::rtpar::on();
            if loom {
                tracing::info!(
                    compute_chain = compute_chain(),
                    compute_chain_tex = compute_chain_tex(),
                    barrier_coalesce = barrier_coalesce(),
                    sync_after_compute = sync_after_compute(),
                    sync_after_copy = sync_after_copy(),
                    "barriers: Atlas Loom active (with LarpCeption a521335 & Mangrove soundness guards)"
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
    /// `LARP_RT_PARALLEL_BUILDS`: held post-build RT barrier on this list.
    pub(super) rt: super::rtpar::RtState,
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

    fn join(&mut self, other: Owed) {
        self.before |= other.before;
        self.access_before |= other.access_before;
        self.access_after |= other.access_after;
        self.any_before |= other.any_before;
        self.any_after |= other.any_after;
    }

    fn global(self) -> Global {
        let sync = [self.before | SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING];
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
}

/// Fast 64-bit 2-bit bloom bitmask for an `ID3D12Resource` pointer (`O(1)` conflict rejection).
#[inline(always)]
fn ptr_bloom_bits(ptr: *mut std::ffi::c_void) -> u64 {
    let h = (ptr as usize).wrapping_mul(0x9E37_79B9_7F4A_7C15usize);
    (1u64 << ((h >> 58) & 63)) | (1u64 << ((h >> 52) & 63))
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
    owed: Option<Owed>,
    /// True when the buffer holds only a held `Wait::BufferCopyAfter`/`TextureCopyAfter`.
    copy_after: bool,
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
        let deep = super::deep::on();
        for &g in globals {
            if deep {
                super::deep::push(&mut self.globals, g);
            } else if !self.globals.iter().any(|p| p.sync == g.sync && p.access == g.access) {
                self.globals.push(g);
            }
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

    fn record(&mut self, list: &HostList) {
        if super::deep::on() {
            super::deep::subsume(&mut self.globals);
        }
        if !self.is_empty() {
            let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
            super::record_in_place(
                &list.list7,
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
static C: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[inline]
fn count(i: usize, n: u64) {
    C[i].fetch_add(n, Relaxed);
}

/// `LARP_COPY_BATCH_BARRIERS`: holds a copy-after wait in the buffer if empty.
pub(super) fn hold_copy_after(list: &HostList, g: Global) -> bool {
    if !on() || !(barrier_coalesce() || sync_after_compute()) {
        return false;
    }
    let s = &list.loom;
    let mut p = s.pending.lock();
    if p.calls != 0 || p.owed.is_some() {
        return false;
    }
    p.push(&[g], &[], &[]);
    p.copy_after = true;
    s.has_pending.store(true, Relaxed);
    true
}

/// `LARP_COPY_BATCH_BARRIERS`: consumes a held copy-after wait when immediately followed by copy-before.
pub(super) fn copy_before(list: &HostList) -> bool {
    if !on() || !list.loom.has_pending.load(Relaxed) {
        return false;
    }
    let s = &list.loom;
    let mut p = s.pending.lock();
    if !(p.copy_after && p.calls == 1 && p.buffers.is_empty() && p.textures.is_empty() && p.owed.is_none()) {
        return false;
    }
    p.clear_pending();
    s.has_pending.store(false, Relaxed);
    true
}

/// Resets Loom and `rtpar` state when `list` is opened/reset.
pub(crate) fn opened(list: &HostList) {
    if !on() {
        return;
    }
    super::rtpar::opened(list);
    let s = &list.loom;
    s.chain.store(0, Relaxed);
    s.chain_access.store(0, Relaxed);
    s.chain_any.store(false, Relaxed);
    let had = s.has_pending.swap(false, Relaxed) | s.has_deferred_gfx.swap(false, Relaxed);
    if had {
        let mut p = s.pending.lock();
        p.clear_pending();
        p.owed = None;
    }
}

/// Non-dispatch work or list close: ends compute chain, settles held RT barrier,
/// and flushes buffered barriers + any owed graphics wait.
#[inline]
pub(crate) fn work(list: &HostList) {
    if !on() {
        return;
    }
    list.loom.chain.store(0, Relaxed);
    flush(list);
}

/// Layer RT work entering via `list::with_recording`: ends compute chain and
/// flushes buffered title barriers / owed graphics waits, but leaves a held
/// `rtpar` post-build barrier intact if nothing was buffered (so back-to-back
/// `rt::record_jobs` calls can overlap).
#[inline]
pub(crate) fn layer(list: &HostList) {
    if !on() {
        return;
    }
    let s = &list.loom;
    s.chain.store(0, Relaxed);
    if s.has_pending.load(Relaxed) || s.has_deferred_gfx.load(Relaxed) {
        super::rtpar::settle(list);
        flush_slow(list);
    }
}

/// Flushes held RT barrier, buffered barriers, and any owed graphics wait.
#[inline]
pub(crate) fn flush(list: &HostList) {
    if !on() {
        return;
    }
    super::rtpar::settle(list);
    let s = &list.loom;
    if !s.has_pending.load(Relaxed) && !s.has_deferred_gfx.load(Relaxed) {
        return;
    }
    flush_slow(list);
}

/// Compute dispatch about to be recorded: settles any held RT barrier and flushes
/// buffered barriers, narrowing pure compute-UAV shading `SyncAfter` to compute.
#[inline]
pub(crate) fn dispatch(list: &HostList) {
    if !on() {
        return;
    }
    super::rtpar::settle(list);
    if !list.loom.has_pending.load(Relaxed) {
        return;
    }
    flush_dispatch_slow(list);
}

#[cold]
fn flush_slow(list: &HostList) {
    let s = &list.loom;
    let mut p = s.pending.lock();
    s.has_pending.store(false, Relaxed);
    s.has_deferred_gfx.store(false, Relaxed);
    if let Some(owed) = p.owed.take() {
        let wait = owed.global();
        let covered = p.globals.iter().any(|e| super::deep::subsumes(e, &wait));
        if !covered {
            p.globals.push(wait);
            count(C_DEFERRED, 1);
        }
    }
    p.record(list);
}

#[cold]
fn flush_dispatch_slow(list: &HostList) {
    let s = &list.loom;
    let mut p = s.pending.lock();
    s.has_pending.store(false, Relaxed);
    if sync_after_compute() && !p.is_empty() {
        let pb = &mut *p;
        let (n, owed) = narrow_sync_after_for_dispatch(
            &mut pb.globals,
            &mut pb.buffers,
            &mut pb.textures,
            sync_after_copy(),
        );
        if n > 0 {
            count(C_SYNC_AFTER, u64::from(n));
            let is_compute_list = list.alloc_kind() == crate::allocators::COMPUTE;
            if !is_compute_list {
                match &mut pb.owed {
                    Some(existing) => existing.join(owed),
                    none => *none = Some(owed),
                }
                s.has_deferred_gfx.store(true, Relaxed);
            }
        }
    }
    p.record(list);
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
    if !on() {
        return false;
    }
    super::rtpar::settle(list);
    count(C_TITLE_CALLS, 1);
    if side_effects {
        work(list);
        return false;
    }
    let s = &list.loom;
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
            let mut n = narrow_to_compute(kept, chain);
            n += narrow_buffers_to_compute(buffers, chain);
            if chain_tex {
                n += narrow_textures_to_compute(textures, chain);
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
    if !(barrier_coalesce() || sync_after_compute()) {
        return false;
    }
    let mut p = s.pending.lock();
    if p.copy_after || p.conflicts(buffers, textures) {
        p.record(list);
    }
    p.push(kept, buffers, textures);
    s.has_pending.store(true, Relaxed);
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
fn narrows_before(before: u32, after: u32, access: u32, chain: Chain, copy_after: bool) -> bool {
    let wider = before & !SYNC_COMPUTE_SHADING != 0 && before & SYNC_HAS_COMPUTE != 0;
    let compute_access = access & !ACCESS_COMPUTE == 0 && chain.covers_access(access);
    let after_ok =
        after & !SYNC_SHADING == 0 || (copy_after && after & !(SYNC_SHADING | SYNC_COPY) == 0);
    let covered = chain.level >= 2 || (chain.level == 1 && before & !SYNC_SHADING == 0 && after_ok);
    wider && compute_access && covered
}

fn narrow_to_compute(kept: &mut [Global], chain: Chain) -> u32 {
    let mut n = 0;
    for g in kept.iter_mut() {
        if narrows_before(g.sync[0], g.sync[1], g.access[0], chain, false) {
            g.sync[0] = SYNC_COMPUTE_SHADING;
            n += 1;
        }
    }
    n
}

fn narrow_buffers_to_compute(buffers: &mut [Buffer], chain: Chain) -> u32 {
    let mut n = 0;
    for b in buffers.iter_mut() {
        if narrows_before(b.sync[0], b.sync[1], b.access[0], chain, false) {
            b.sync[0] = SYNC_COMPUTE_SHADING;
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

fn narrow_textures_to_compute(textures: &mut [Texture], chain: Chain) -> u32 {
    let mut n = 0;
    for t in textures.iter_mut() {
        if compute_layout(t.layout[0])
            && narrows_before(
                t.sync[0],
                t.sync[1],
                t.access[0],
                chain,
                t.layout[1] == LAYOUT_GENERIC_READ,
            )
        {
            t.sync[0] = SYNC_COMPUTE_SHADING;
            n += 1;
        }
    }
    n
}

/// Right before a compute dispatch: narrows `SyncAfter` on pure compute-UAV global,
/// buffer, and texture barriers from broader shading masks to `SYNC_COMPUTE_SHADING`
/// (keeping `SYNC_COPY` where allowed), accumulating the owed graphics wait.
///
/// Strictly requires pure compute-UAV `before` (`LarpCeption a521335`) so
/// `RENDER_TARGET`, `DEPTH_STENCIL`, and `COPY` write scopes are never dropped.
/// (Loop 9 triage: `SRV -> UAV` WAR narrowing was tested and rejected — turning scoped
/// `SRV -> UAV` barriers into +15..23 extra `Owed` global barriers/frame stalled
/// interleaved graphics draws in Beach Night / Panorama by -0.5..-0.8 FPS.)
fn narrow_sync_after_for_dispatch(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    allow_copy_after: bool,
) -> (u32, Owed) {
    let narrows = |after: u32, access: u32| {
        after & !SYNC_COMPUTE_SHADING != 0
            && after & SYNC_HAS_COMPUTE != 0
            && after & !SYNC_SHADING == 0
            && (access == ACCESS_COMMON || access & !ACCESS_COMPUTE == 0)
    };
    let narrows_copy = |after: u32, access: u32| {
        allow_copy_after
            && after & SYNC_HAS_COMPUTE != 0
            && after & !(SYNC_SHADING | SYNC_COPY) == 0
            && after & SYNC_SHADING & !SYNC_COMPUTE_SHADING != 0
            && access != ACCESS_COMMON
            && access & !(ACCESS_COMPUTE | ACCESS_COPY_SOURCE) == 0
    };
    let (mut n, mut owed) = (0u32, Owed::default());
    for g in globals.iter_mut() {
        let before_compute_uav = g.sync[0] == SYNC_COMPUTE_SHADING
            && (g.access[0] == ACCESS_UNORDERED_ACCESS || g.access[0] == ACCESS_COMMON);
        if !before_compute_uav {
            continue;
        }
        if narrows(g.sync[1], g.access[1]) {
            g.sync[1] = SYNC_COMPUTE_SHADING;
            owed.add(g.sync[0], g.access[0], g.access[1]);
            n += 1;
        } else if narrows_copy(g.sync[1], g.access[1]) {
            g.sync[1] = SYNC_COMPUTE_SHADING | (g.sync[1] & SYNC_COPY);
            owed.add(g.sync[0], g.access[0], g.access[1] & !ACCESS_COPY_SOURCE);
            n += 1;
        }
    }
    for b in buffers.iter_mut() {
        let before_compute_uav = b.sync[0] == SYNC_COMPUTE_SHADING
            && (b.access[0] == ACCESS_UNORDERED_ACCESS || b.access[0] == ACCESS_COMMON);
        if !before_compute_uav {
            continue;
        }
        if narrows(b.sync[1], b.access[1]) {
            b.sync[1] = SYNC_COMPUTE_SHADING;
            owed.add(b.sync[0], b.access[0], b.access[1]);
            n += 1;
        } else if narrows_copy(b.sync[1], b.access[1]) {
            b.sync[1] = SYNC_COMPUTE_SHADING | (b.sync[1] & SYNC_COPY);
            owed.add(b.sync[0], b.access[0], b.access[1] & !ACCESS_COPY_SOURCE);
            n += 1;
        }
    }
    let deep = super::deep::on();
    for t in textures.iter_mut() {
        let before_compute_uav = t.sync[0] == SYNC_COMPUTE_SHADING
            && t.access[0] == ACCESS_UNORDERED_ACCESS
            && t.layout[0] == LAYOUT_UNORDERED_ACCESS;
        if !before_compute_uav {
            continue;
        }
        if narrows(t.sync[1], t.access[1]) && compute_layout(t.layout[1]) {
            t.sync[1] = SYNC_COMPUTE_SHADING;
            owed.add(t.sync[0], t.access[0], t.access[1]);
            n += 1;
        } else if deep
            && let Some(owed_access) = super::deep::narrow_generic_read(
                t,
                SYNC_SHADING,
                SYNC_HAS_COMPUTE,
                ACCESS_COMPUTE,
            )
        {
            owed.add(t.sync[0], t.access[0], owed_access);
            n += 1;
        }
    }
    (n, owed)
}

/// Periodic 30 s Loom telemetry summary (called from `Meter`).
pub(crate) fn second(frames: f64) {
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
    let per = |i: usize| C[i].swap(0, Relaxed) as f64 / total.max(1.0);
    let [calls, chain_calls, chain_entries, coalesced, sync_after, deferred] = [
        C_TITLE_CALLS,
        C_CHAIN_CALLS,
        C_CHAIN_ENTRIES,
        C_COALESCED,
        C_SYNC_AFTER,
        C_DEFERRED,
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
        assert_eq!(g_owed.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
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
}
