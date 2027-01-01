//! Command allocators and command lists.
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later
//! - Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.
//! - Incorporates Scarlett sync-flag dispatch, metadata-only transition skip, and
//!   legacy read-to-read buffer barrier elision adapted from `VIBox/VIBox`
//!   (`c5f0031a`, `8f73d29e`, `7748fa50`, GPL-3.0-or-later) and `Delusion Native Trial`.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

pub(crate) mod indirect_drops;

/// Recording call sequence stamped when deferred translation executes (`rrraw::guides::surfaces::Place`).
#[allow(dead_code)]
pub(crate) type Called = std::sync::Arc<std::sync::atomic::AtomicU64>;

thread_local! {
    static TRANSLATING: std::cell::RefCell<Option<Called>> = const { std::cell::RefCell::new(None) };
}

/// Active deferred-recording call token on this thread, if any (`rrraw::guides::surfaces::Place::of`).
pub(crate) fn translating() -> Option<Called> {
    TRANSLATING.with_borrow(Clone::clone)
}

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// Zero-overhead single-threaded cell for [`List::state`].
///
/// D3D12 command lists are strictly single-threaded during recording (and only
/// touched by `detach`/`tables_done` after `Close()`). Replacing `Mutex` with
/// `UnsafeCell` eliminates ~100k+ uncontended `SRWLOCK` acquire/release pairs
/// per frame across root setters, pipelines, and draws. Debug builds keep an
/// atomic borrow flag to catch any accidental aliasing.
struct StateCell {
    inner: std::cell::UnsafeCell<Box<crate::draw::State>>,
    dirty: std::cell::Cell<bool>,
    #[cfg(debug_assertions)]
    borrowed: std::sync::atomic::AtomicBool,
}

impl Default for StateCell {
    fn default() -> Self {
        Self {
            inner: std::cell::UnsafeCell::new(Box::default()),
            dirty: std::cell::Cell::new(false),
            #[cfg(debug_assertions)]
            borrowed: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

struct StateGuard<'a>(&'a StateCell);

impl std::ops::Deref for StateGuard<'_> {
    type Target = crate::draw::State;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: exclusive per-list recording ownership guaranteed by D3D12 contract.
        unsafe { &**self.0.inner.get() }
    }
}

impl std::ops::DerefMut for StateGuard<'_> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: exclusive per-list recording ownership guaranteed by D3D12 contract.
        unsafe { &mut **self.0.inner.get() }
    }
}

#[cfg(debug_assertions)]
impl Drop for StateGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.borrowed.store(false, std::sync::atomic::Ordering::Release);
    }
}

struct StateRef<'a>(&'a StateCell);

impl std::ops::Deref for StateRef<'_> {
    type Target = crate::draw::State;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        // SAFETY: exclusive per-list recording ownership guaranteed by D3D12 contract.
        unsafe { &**self.0.inner.get() }
    }
}

#[cfg(debug_assertions)]
impl Drop for StateRef<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.borrowed.store(false, std::sync::atomic::Ordering::Release);
    }
}

impl StateCell {
    #[inline(always)]
    fn new(state: Box<crate::draw::State>, dirty: bool) -> Self {
        Self {
            inner: std::cell::UnsafeCell::new(state),
            dirty: std::cell::Cell::new(dirty),
            #[cfg(debug_assertions)]
            borrowed: std::sync::atomic::AtomicBool::new(false),
        }
    }

    #[inline(always)]
    fn is_sane(&self) -> bool {
        // SAFETY: read the `Box<State>` pointer word as raw integer bits via
        // `read_volatile` so a freed/corrupted list does not trip Rust's
        // non-null/aligned Box invariant (`62-linkoarts 7863eb6a0`).
        let ptr_bits = unsafe { std::ptr::read_volatile(self.inner.get().cast::<usize>()) };
        state_sane(ptr_bits)
    }

    #[inline(always)]
    fn is_dirty(&self) -> bool {
        self.dirty.get()
    }

    #[inline(always)]
    fn borrow_mut(&self) -> StateGuard<'_> {
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.borrowed.swap(true, std::sync::atomic::Ordering::Acquire),
            "List::state borrowed concurrently"
        );
        self.dirty.set(true);
        StateGuard(self)
    }

    #[inline(always)]
    fn borrow_ref(&self) -> StateRef<'_> {
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.borrowed.swap(true, std::sync::atomic::Ordering::Acquire),
            "List::state borrowed concurrently"
        );
        StateRef(self)
    }

    #[inline(always)]
    fn has_pending_mdei(&self) -> bool {
        self.dirty.get() && self.borrow_ref().has_pending_mdei()
    }

    /// Resets the boxed state to `pipeline` while preserving exact `dirty`
    /// semantics: because `draw::State::dirty` is only set inside `State::reset`
    /// (not by setters called on a fresh `spare_state()`), a dirty `StateCell`
    /// calls `clear()` unconditionally before applying any non-null `pipeline`.
    #[inline]
    fn reset_with(&self, pipeline: This) {
        if self.dirty.get() {
            self.borrow_mut().clear();
            self.dirty.set(false);
        }
        if !pipeline.is_null() {
            self.borrow_mut().reset(pipeline);
        }
    }

    /// O(1) 8-byte pointer swap of the boxed `State` (zero multi-KiB `memcpy`).
    #[inline(always)]
    fn replace(&self, next: Box<crate::draw::State>) -> Box<crate::draw::State> {
        #[cfg(debug_assertions)]
        debug_assert!(
            !self.borrowed.load(std::sync::atomic::Ordering::Acquire),
            "List::state replaced while borrowed"
        );
        self.dirty.set(false);
        // SAFETY: caller holds exclusive `&mut List` on submit/reset.
        unsafe { std::mem::replace(&mut *self.inner.get(), next) }
    }
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout (`0x960`). Placing the 32-byte
    /// submit/flag block (`earlier` + `syncs`/`taken`/`worked`/`has_uploads`/
    /// `has_pending_chunks`) at `0x960..0x980` aligns the hot 40-byte recording
    /// block directly below onto `0x980` (a single 64-byte cache line
    /// `0x980..0x9C0`) without changing `align_of::<List>()`.
    earlier: Vec<Part>,
    /// The title's waits for earlier work (pipeline sync 0x420) recorded
    /// since its last reset ([`sync_wait`]).
    syncs: std::sync::atomic::AtomicU32,
    /// A submission took the host side since the title last reset the
    /// list; then whether what it took did work besides the title's
    /// pipeline syncs (`crate::host::HostList::untouched`).
    taken: std::sync::atomic::AtomicBool,
    worked: std::sync::atomic::AtomicBool,
    has_uploads: std::sync::atomic::AtomicBool,
    /// True when at least one entry in `earlier` is `PartHost::Pending(_)`.
    has_pending_chunks: bool,
    /// True while this `DIRECT` list is recording into `encoder` chunks instead
    /// of directly onto `host`.
    split_active: bool,
    /// True after a deferred [`end_at_write`] cut left `host = None` with no
    /// open queries: if another GPU command records into this list before
    /// `Close()`, `materialize_host_mut` replays `state` onto the newly opened
    /// host list.
    needs_replay: bool,
    /// Phase 19B (`LARP_PARALLEL_ENCODE=1`): draw/dispatch/indirect count on
    /// this recording before promoting to split-list parallel encoding.
    draw_ops: u32,
    /// The draw state the title set.
    state: StateCell,
    /// The host list the calls record into (decision 0007).
    host: Option<Box<crate::host::HostList>>,
    /// Lazily allocated producer state retained across `Reset()` for heavy lists.
    encoder: Option<Box<crate::encode::ListEncoder>>,
    /// Memory handed out by [`allocate_upload`], kept until the list is reset.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    gate: Vec<ValueWait>,
    /// Lazily allocated snapshot arena for barrier-only `DIRECT` lists (reused
    /// across `Reset()` to skip native D3D12 `Reset()` + `Close()`).
    pending_barriers: Option<Box<crate::barriers::PendingBarriers>>,
    /// Deferred unwaited CPU-side bottom-of-pipe writes recorded before any
    /// `HostList` was opened (`write32`/`write64`/`ResolveQueryData`). Coalesced
    /// onto an adjacent `Ready` host in `detach`/`detach_parts` (or drained in
    /// `materialize_host_mut` if GPU work runs), avoiding D3D12 `Reset()`/`Close()`
    /// on write-only and barrier+write lists.
    pending_writes: Vec<(u64, Written, u8)>,
}

impl Drop for List {
    fn drop(&mut self) {
        self.split_active = false;
        resolve_pending_parts(self);
        crate::dlssfg::discard_recording(std::ptr::from_ref(self).cast());
    }
}

/// Host backing of a [`Part`]: either a closed [`HostList`] (with optional
/// per-chunk `State` when produced by a parallel encode worker) or a pending
/// async worker handle resolved on submit/reset/drop.
enum PartHost {
    Ready(Box<crate::host::HostList>, Option<Box<crate::draw::State>>),
    Pending(crate::encode::ChunkHandle),
}

/// One part of a title list cut at its waits or split for parallel encoding:
/// the waits the queue stands at, then the host list that runs once they are met.
struct Part {
    waits: Vec<ValueWait>,
    host: PartHost,
}

impl Part {
    #[inline]
    fn ready_host(&self) -> Option<&crate::host::HostList> {
        match &self.host {
            PartHost::Ready(h, _) => Some(h.as_ref()),
            PartHost::Pending(_) => None,
        }
    }
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// One descriptor-table bind entry passed by `larp-recomp`'s direct tablefill
/// bridge (`layout == 0` denotes an unfilled/persistent table; non-zero denotes
/// a freshly filled transient table with that title layout address).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DirectTableEntry {
    pub slot: u32,
    pub _pad: u32,
    pub handle: u64,
    pub layout: u64,
}

/// Direct Rust function-pointer table for `larp-recomp` to bypass D3D12.X
/// inline ring checks (`put == 0`) and COM vtable double-dereferences on hot
/// render-thread calls (`LARP_RECOMP_DIRECT_LIST=1`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DirectListHooks {
    pub vtable_std: usize,
    pub vtable_newer: usize,
    pub set_pipeline: usize,
    pub set_cmp_table: usize,
    pub set_gfx_table: usize,
    pub set_cmp_tables_batch: usize,
    pub set_gfx_tables_batch: usize,
    pub set_cmp_constants: usize,
    pub set_gfx_constants: usize,
    pub set_cmp_srv: usize,
    pub set_gfx_srv: usize,
    pub set_cmp_uav: usize,
    pub set_gfx_uav: usize,
    pub execute_indirect: usize,
    pub execute_indirect_gfx_va: usize,
    pub execute_indirect_gfx_buf: usize,
}

/// Returns the verified vtable pointers and direct `extern "system"` /
/// `extern "C"` entry points of `larp-gpu::list` for `larp-recomp::render`.
pub fn direct_list_hooks() -> DirectListHooks {
    DirectListHooks {
        vtable_std: LIST_FUNCTIONS.0.as_ptr() as usize,
        vtable_newer: NEWER_LIST_FUNCTIONS.0.as_ptr() as usize,
        set_pipeline: set_pipeline as *const () as usize,
        set_cmp_table: state::compute_table as *const () as usize,
        set_gfx_table: state::graphics_table as *const () as usize,
        set_cmp_tables_batch: state::compute_tables_batch as *const () as usize,
        set_gfx_tables_batch: state::graphics_tables_batch as *const () as usize,
        set_cmp_constants: state::compute_constants as *const () as usize,
        set_gfx_constants: state::graphics_constants as *const () as usize,
        set_cmp_srv: state::compute_srv as *const () as usize,
        set_gfx_srv: state::graphics_srv as *const () as usize,
        set_cmp_uav: state::compute_uav as *const () as usize,
        set_gfx_uav: state::graphics_uav as *const () as usize,
        execute_indirect: execute_indirect as *const () as usize,
        execute_indirect_gfx_va: execute_indirect_gfx_va as *const () as usize,
        execute_indirect_gfx_buf: execute_indirect_gfx_buf as *const () as usize,
    }
}

/// Rejects impossible `Box<crate::draw::State>` addresses (null, low guard
/// page, or misaligned) read through a list the title freed or corrupted
/// (`62-linkoarts 7863eb6a0`, GPL-3.0-or-later).
#[inline(always)]
fn state_sane(bits: usize) -> bool {
    bits >= 0x1_0000 && bits.is_multiple_of(std::mem::align_of::<crate::draw::State>())
}

#[cold]
#[inline(never)]
fn warn_insane_state(this: This) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            list = this as usize,
            "command list: draw state pointer is null, low, or misaligned; skipping list call (said once)"
        );
    });
}

/// Per-recording pure-compute eligibility check for deferred-open `kind == 0`
/// lists (`BNT-039` / `NS3-3.2`). Decided strictly per recording on the first
/// draw vs dispatch with zero cross-slot state or permanent blacklists.
#[inline]
const fn can_open_compute_with(
    kind: u32,
    defer_open: bool,
    async_allowed: bool,
    split_active: bool,
    needs_replay: bool,
    gate_empty: bool,
    has_uploads: bool,
    syncs: u32,
    barriers_compute_safe: bool,
) -> bool {
    kind == 0
        && defer_open
        && async_allowed
        && !split_active
        && !needs_replay
        && gate_empty
        && !has_uploads
        && syncs == 0
        && barriers_compute_safe
}

/// Parses `LARP_DEFER_COMPUTE` (default OFF while RenderGraph async window
/// routing remains `async_windows=0.0`; `1`/`on`/`true`/`yes` re-enables
/// speculative `kind == 0` `DIRECT -> TYPE_COMPUTE` promotion for `NS3-3.2`).
#[inline]
fn parse_deferred_compute_switch(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// Speculative `kind == 0` `DIRECT -> TYPE_COMPUTE` promotion (`BNT-039` / `NS3-3.2`).
/// Default **OFF** (`LARP_DEFER_COMPUTE=1` opts in): on 8 GB Blackwell (`pc-5060ti`
/// & `Laptop-5060`), leaving this ON while `async_windows=0.0` triggers 154k–206k
/// `breaks[nd]`, 2.7×–3.2× `planner_closes`, 7.6×–8.9× `desc_rebinds`, +28%
/// DisplayLatency, and -13..-22% Gameplay FPS for zero routed async work.
/// Explicit title `kind == 2` compute lists and `rt/buildq` keep the hardware
/// `COMPUTE` queue (`queues::compute_queue()`) untouched.
#[inline]
fn deferred_compute_allowed() -> bool {
    static OPT_IN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let opt_in = *OPT_IN.get_or_init(|| {
        let on = parse_deferred_compute_switch(std::env::var("LARP_DEFER_COMPUTE").ok().as_deref());
        tracing::info!(
            on,
            "command list: speculative kind==0 DIRECT->COMPUTE promotion (LARP_DEFER_COMPUTE, NS3-3.2)"
        );
        on
    });
    opt_in && crate::queues::compute_queue() && crate::barriers::graph::rg_async_overlap_on()
}

#[inline]
fn can_open_compute_for_dispatch(list: &List) -> bool {
    can_open_compute_with(
        list.kind,
        defer_list_open(),
        deferred_compute_allowed(),
        list.split_active,
        list.needs_replay,
        list.gate.is_empty(),
        list.has_uploads.load(std::sync::atomic::Ordering::Relaxed),
        list.syncs.load(std::sync::atomic::Ordering::Relaxed),
        list.pending_barriers
            .as_ref()
            .is_none_or(|pb| pb.is_compute_safe()),
    )
}

#[inline]
fn can_continue_compute_legacy_barriers(slice: &[Barrier]) -> bool {
    slice.iter().all(|b| {
        if b.kind != 0 {
            return false;
        }
        if b.first.is_null() {
            return true;
        }
        // Reject BEGIN_ONLY / END_ONLY split flags on compute queues and any
        // graphics-only legacy state bit (fail closed to DIRECT).
        (b.flags & 3) == 0
            && crate::barriers::compute_safe_legacy_states((b.second >> 32) as u32, b.last as u32)
    })
}

/// Fail-closed mid-recording split when a `kind == 0` list that lazily opened
/// as `TYPE_COMPUTE` on an earlier dispatch later encounters a non-compute or
/// graphics-only command (`BNT-039` / `NS3-3.2`).
///
/// Unlike slot-level promotion, this NEVER permanently blacklists the Xbox list
/// slot: the next `Reset()` returns cleanly to `list.host = None` and decides
/// afresh from that recording's own first GPU command.
#[cold]
#[inline(never)]
fn rescue_compute_to_direct(list: &mut List) {
    if list.kind != 0
        || !list
            .host
            .as_ref()
            .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
    {
        return;
    }
    flush_pending_mdei(list);
    let untouched = list
        .host
        .as_ref()
        .is_some_and(|h| h.untouched() && !h.queries().open());
    if untouched {
        if let Some(mut old) = list.host.take() {
            if !old.released() {
                crate::barriers::discard_open_guest_splits(&old);
                let mut reap = crate::host::DeferredReap::default();
                old.release_owned(&mut reap);
                reap.flush();
            }
            let kind = old.alloc_kind();
            let (max_count, max_bytes) = idle_most(kind);
            let bytes = old.idle_bytes();
            if let Err(rejected) = push_idle_one_into(
                &IDLE[kind],
                &IDLE_COUNT[kind],
                &IDLE_BYTES[kind],
                thread_shard(),
                Idle(old, bytes),
                max_count,
                max_bytes,
            ) {
                crate::host::reap_now(0, rejected);
            }
        }
        list.needs_replay = false;
        return;
    }
    if let Some(current) = list.host.take() {
        crate::barriers::flush_open_guest_splits(&current);
        let open = crate::query::hand_over(&current);
        current.close_title();
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: PartHost::Ready(current, None) });
        if let Some(fresh) = fresh_list(crate::allocators::DIRECT) {
            if list.state.is_sane() {
                list.state.borrow_mut().replay(&fresh);
            }
            crate::query::take_over(&fresh, open);
            list.host = Some(fresh);
            list.needs_replay = false;
        } else {
            list.needs_replay = true;
        }
    }
    tracing::trace!(
        list = std::ptr::from_ref(list) as usize,
        "BNT-039: split deferred TYPE_COMPUTE recording back to DIRECT on non-compute op"
    );
}

/// Variant of [`with_state`] for compute dispatches (`Dispatch`, `DispatchX`,
/// `ExecuteIndirect(DISPATCH)`): when a `kind == 0` list has not opened yet
/// (`list.host.is_none()`), lazily opens `TYPE_COMPUTE` if all deferred state
/// and barriers are compute-safe and the bound pipeline does not trace RT
/// structures; keeps an already-open `TYPE_COMPUTE` list; otherwise falls
/// through to [`with_state`] (`DIRECT`).
pub(crate) fn with_state_compute(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    if this.is_null() {
        return;
    }
    let use_compute = {
        // SAFETY: the title passes one of our lists, recorded by one thread at a time.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if !list.state.is_sane() {
            warn_insane_state(this);
            return;
        }
        let traces_rt = list.state.borrow_mut().traces_structures();
        if traces_rt {
            false
        } else if let Some(h) = list.host.as_deref() {
            list.kind == 0 && h.alloc_kind() == crate::allocators::COMPUTE
        } else if can_open_compute_for_dispatch(list) {
            materialize_host_with_kind(list, crate::allocators::COMPUTE);
            list.host
                .as_deref()
                .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
        } else {
            false
        }
    };
    if !use_compute {
        with_state(this, f);
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: `use_compute` confirmed `this` is non-null, sane, and holds a `TYPE_COMPUTE` host list.
    let list_ref = unsafe { &*this.cast::<List>() };
    let Some(host) = list_ref.host.as_deref() else {
        return;
    };
    let mut guard = list_ref.state.borrow_mut();
    f(host, &mut guard);
    drop(guard);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU, cutting the list first if an RT compute build is pending
/// and the bound pipeline traces acceleration structures.
/// Use this for GPU execution calls (draw, dispatch, execute_indirect);
/// pure state setters use [`with_state_only`] / [`with_state_no_cut`].
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(mut list) = ensure_host_for_state(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    if !state.is_sane() {
        warn_insane_state(this);
        return;
    }
    let mut guard = state.borrow_mut();
    if crate::rt::buildq::mode() == crate::rt::buildq::COMPUTE
        && !list.rt_waits_before()
        && guard.traces_structures()
    {
        if crate::rt::buildq::has_any_work_for(list.is_compute_list()) {
            drop(guard);
            if !rt_trace_cut(this) {
                crate::rt::buildq::guard(crate::rt::buildq::TRACE_UNCUT);
            }
            let Some(after) = ensure_host_for_state(this) else { return };
            list = after;
            guard = state.borrow_mut();
        } else {
            // Parallel recording safety: another recording thread may record an
            // async RT build ahead of this list in submission order; wait at
            // submit time only if unwaited RT build work actually exists then.
            list.rt_wait_before(Vec::new());
        }
    }
    f(list, &mut guard);
    drop(guard);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Fast path for fixed-function state setters that need `&HostList` and
/// `&mut State` but never execute a draw/dispatch (no RT trace cut check).
#[inline]
#[allow(dead_code)]
pub(crate) fn with_state_no_cut(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = ensure_host_for_state(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    if !state.is_sane() {
        warn_insane_state(this);
        return;
    }
    let mut guard = state.borrow_mut();
    f(list, &mut guard);
    drop(guard);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// Fast path for pure draw-state setters (`SetRootDescriptorTable`,
/// `SetRoot32BitConstants`, `SetPipelineState`, `IASetIndexBuffer`, etc.)
/// that only mutate `State` without touching `HostList` or checking RT cuts.
#[inline]
fn with_state_only(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    if this.is_null() || !crate::host::host_is_ready() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    if !list.state.is_sane() {
        warn_insane_state(this);
        return;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let mut guard = list.state.borrow_mut();
    f(&mut guard);
    drop(guard);
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// `LARP_RT_BUILD_QUEUE=compute`: cuts title list `this` at the current point so
/// moved BLAS builds launch after everything recorded before this point.
pub(crate) fn rt_boundary<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &crate::host::HostList) -> R,
) -> Option<R> {
    if !ours(this) {
        return None;
    }
    // SAFETY: one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    exit_split_mode(list);
    if !split_here(list, crate::rt::P78_SPLIT_BOUNDARY) {
        return None;
    }
    let after = list.host.as_deref()?;
    let before = list.earlier.last().and_then(Part::ready_host).unwrap_or(after);
    Some(f(before, after))
}

/// `LARP_RT_BUILD_QUEUE=compute`: cuts title list `this` before an RT reader/trace
/// and attaches a GPU fence wait for the RT build compute queue before the new part.
pub(crate) fn rt_trace_cut(this: This) -> bool {
    if !ours(this) {
        return false;
    }
    // SAFETY: one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    exit_split_mode(list);
    if !split_here(list, crate::rt::P78_SPLIT_TRACE) {
        return false;
    }
    let own: Vec<std::sync::Arc<crate::rt::buildq::Pending>> = list
        .earlier
        .iter()
        .filter_map(Part::ready_host)
        .chain(list.host.as_deref())
        .flat_map(crate::host::HostList::rt_launches)
        .collect();
    let Some(after) = list.host.as_deref() else { return false };
    after.rt_wait_before(own);
    true
}

/// Phase 19B: joins all `PartHost::Pending` async encode chunks in `list.earlier`
/// in place, expanding each into `PartHost::Ready(host, state)`. O(1) no-op when
/// `list.has_pending_chunks == false`.
fn resolve_pending_parts(list: &mut List) {
    if !list.has_pending_chunks {
        return;
    }
    let old = std::mem::take(&mut list.earlier);
    // Steal and encode any still-queued chunks belonging to this list inline
    // while workers finish earlier in-flight chunks, coalescing contiguous
    // wait-free runs into ONE `HostList` + `State` when `LARP_COALESCE_LISTS=1`.
    let allow_coalesce = crate::encode::coalesce_lists();
    loop {
        let mut stole = false;
        let mut i = 0usize;
        while i < old.len() {
            if let PartHost::Pending(ref handle) = old[i].host
                && !handle.is_ready()
            {
                let n = if allow_coalesce {
                    let mut run: Vec<&crate::encode::ChunkHandle> = vec![handle];
                    let mut j = i + 1;
                    while j < old.len() {
                        if old[j].waits.is_empty()
                            && let PartHost::Pending(ref next_h) = old[j].host
                            && !next_h.is_ready()
                        {
                            run.push(next_h);
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    crate::encode::ChunkHandle::try_steal_run(&run)
                } else {
                    usize::from(handle.try_steal_self())
                };
                if n > 0 {
                    stole = true;
                    i += n;
                    continue;
                }
            }
            i += 1;
        }
        if !stole {
            break;
        }
    }
    let mut resolved = Vec::with_capacity(old.len());
    for part in old {
        match part.host {
            PartHost::Ready(h, st) => {
                resolved.push(Part { waits: part.waits, host: PartHost::Ready(h, st) });
            }
            PartHost::Pending(handle) => {
                let mut waits = part.waits;
                if let Some(encoded) = handle.wait() {
                    let count = encoded.hosts.len();
                    if count == 0 {
                        let mut st = encoded.state;
                        st.clear();
                        keep_spare_state(st);
                    } else {
                        let mut st = Some(encoded.state);
                        for (idx, h) in encoded.hosts.into_iter().enumerate() {
                            let part_waits = if idx == 0 { std::mem::take(&mut waits) } else { Vec::new() };
                            let part_state = if idx + 1 == count { st.take() } else { None };
                            resolved.push(Part {
                                waits: part_waits,
                                host: PartHost::Ready(h, part_state),
                            });
                        }
                    }
                }
            }
        }
    }
    list.earlier = resolved;
    list.has_pending_chunks = false;
}

/// Phase 19B + Wave 3 (`V3-3.2`): promotes an eligible heavy `DIRECT` or `COMPUTE`
/// list into split-list parallel encoding once it reaches `LARP_PARALLEL_ENCODE_THRESHOLD` ops.
#[cold]
#[inline(never)]
fn enter_split_mode(list: &mut List, this: This) {
    let alloc_kind = crate::queues::title_allocator_kind(list.kind);
    if list.split_active
        || !crate::encode::enabled()
        || !matches!(alloc_kind, crate::allocators::DIRECT | crate::allocators::COMPUTE)
        || list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
    {
        return;
    }
    let eligible = list
        .host
        .as_ref()
        .is_some_and(|h| !h.untouched() && !h.queries().open());
    if !eligible {
        return;
    }
    flush_pending_mdei(list);
    let own_rt_launches: Vec<std::sync::Arc<crate::rt::buildq::Pending>> = list
        .earlier
        .iter()
        .filter_map(Part::ready_host)
        .chain(list.host.as_deref())
        .flat_map(crate::host::HostList::rt_launches)
        .collect();
    let Some(done) = list.host.take() else {
        return;
    };
    done.close();
    let waits = std::mem::take(&mut list.gate);
    list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
    let state = list.state.borrow_ref();
    let enc = list.encoder.get_or_insert_with(crate::encode::ListEncoder::new);
    enc.start(this as usize, alloc_kind, &state, own_rt_launches);
    drop(state);
    list.split_active = true;
}

/// Phase 19B: exits split-list parallel encoding before any rare sync/query/upload/RT
/// op by sealing any pending chunk non-blocking and restoring `logical` onto `list.state`.
#[inline]
fn exit_split_mode(list: &mut List) {
    if !list.split_active {
        return;
    }
    exit_split_mode_cold(list);
}

#[cold]
#[inline(never)]
fn exit_split_mode_cold(list: &mut List) {
    if let Some(enc) = list.encoder.as_deref_mut() {
        if let Some(handle) = enc.seal_remaining() {
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
            list.has_pending_chunks = true;
        }
        enc.logical.apply_to(&mut list.state.borrow_mut());
    }
    list.split_active = false;
    list.draw_ops = 0;
    list.needs_replay = true;
}

#[inline(always)]
fn exit_split_mode_this(this: This) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.split_active {
            exit_split_mode_cold(list);
        }
    }
}

#[inline(always)]
fn try_split_state(this: This, f: impl FnOnce(&mut crate::encode::ListEncoder)) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.split_active {
        return false;
    }
    if let Some(enc) = list.encoder.as_deref_mut() {
        let prev = enc.cur.ops.len();
        f(enc);
        enc.account_pushed_ops(prev);
    }
    true
}

/// Like [`try_split_state`], for pure draw-state ops whose `encode_op_weight`
/// is always `0` (skips scanning appended ops in `account_pushed_ops`).
#[inline(always)]
fn try_split_state_zero_weight(this: This, f: impl FnOnce(&mut crate::encode::ListEncoder)) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.split_active {
        return false;
    }
    if let Some(enc) = list.encoder.as_deref_mut() {
        f(enc);
    }
    true
}

/// Like [`try_split_state`], but prefers to seal the current chunk RIGHT BEFORE
/// a pass/pipeline/barrier boundary once the weighted op budget is reached so
/// MDEI batches stay intact inside one chunk.
#[inline(always)]
fn try_split_state_boundary(this: This, f: impl FnOnce(&mut crate::encode::ListEncoder)) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.split_active {
        return false;
    }
    if let Some(enc) = list.encoder.as_deref_mut() {
        if let Some(handle) = enc.maybe_seal_before_boundary() {
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
            list.has_pending_chunks = true;
        }
        let prev = enc.cur.ops.len();
        f(enc);
        enc.account_pushed_ops(prev);
    }
    true
}

#[inline(always)]
fn try_split_draw(this: This, f: impl FnOnce(&mut crate::encode::ListEncoder)) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.split_active {
        return false;
    }
    if let Some(enc) = list.encoder.as_deref_mut() {
        let prev = enc.cur.ops.len();
        f(enc);
        enc.account_pushed_ops(prev);
        enc.draws_in_chunk += 1;
        if let Some(handle) = enc.maybe_seal() {
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
            list.has_pending_chunks = true;
        }
    }
    true
}

/// W4A (`crate::allocators::default_list_cut_for`): maximum draws/dispatches per
/// host `DIRECT` command list before cutting onto a fresh list (`0` = disabled on
/// NVIDIA/AMD/Intel Alchemist; `256` default on Intel Battlemage; `LARP_LIST_CUT=N`).
/// Cached in `AtomicU32` (`u32::MAX` = uninitialized).
static LIST_CUT_LIMIT_CACHE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

#[cold]
#[inline(never)]
fn init_list_cut_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let val = *LIMIT.get_or_init(|| {
        let cut = crate::allocators::default_list_cut_for(
            std::env::var("LARP_LIST_CUT").ok().as_deref(),
            crate::vendor::is_intel_native(),
            crate::vendor::intel_gen(),
        );
        if cut > 0 {
            tracing::info!(
                cut,
                "command lists: periodic DIRECT list cut enabled (LARP_LIST_CUT / Battlemage default)"
            );
        }
        cut.min((u32::MAX - 1) as usize) as u32
    });
    LIST_CUT_LIMIT_CACHE.store(val, std::sync::atomic::Ordering::Release);
    val
}

#[inline(always)]
fn list_cut_limit() -> u32 {
    let v = LIST_CUT_LIMIT_CACHE.load(std::sync::atomic::Ordering::Relaxed);
    if v != u32::MAX { v } else { init_list_cut_limit() }
}

#[inline(always)]
fn after_direct_draw(this: This) {
    let encode_on = crate::encode::enabled();
    let cut_limit = list_cut_limit();
    if this.is_null() || (!encode_on && cut_limit == 0) {
        return;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let next = list.draw_ops.wrapping_add(1);
    list.draw_ops = next;
    if encode_on && next == crate::encode::threshold() {
        enter_split_mode(list, this);
        return;
    }
    if cut_limit > 0
        && !list.split_active
        && next.is_multiple_of(cut_limit)
        && list
            .host
            .as_ref()
            .is_some_and(|h| h.alloc_kind() == crate::allocators::DIRECT && !h.queries().open())
    {
        let _ = split_here(list, crate::rt::P78_SPLIT_OTHER);
    }
}

fn ours(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: COM-like object whose first field is its vtable pointer.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == LIST_FUNCTIONS.0.as_ptr().cast() || table == NEWER_LIST_FUNCTIONS.0.as_ptr().cast()
}

/// Flushes any pending MDEI indirect-draw run buffered in `list.state` onto
/// `list.host` before any non-indirect GPU command, list split, or close.
#[inline(always)]
fn flush_pending_mdei(list: &List) {
    if list.state.has_pending_mdei()
        && let Some(host) = list.host.as_ref()
    {
        list.state.borrow_mut().flush_mdei(host);
    }
}

/// Flushes split-encoded and pending MDEI draws on `this` before emitting
/// `ID3D12GraphicsCommandList5::RSSetShadingRate` directly on an open host list
/// (or queuing it lazily when list open is deferred). Clean-room `WL-A15`.
pub(crate) fn flush_and_set_shading_rate(
    this: This,
    base: u32,
    combiners: Option<[u32; 2]>,
) -> bool {
    if !ours(this) || !crate::host::host_is_ready() {
        return false;
    }
    // SAFETY: `ours(this)` verified the vtable; recording lists are single-threaded.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.state.is_sane() {
        warn_insane_state(this);
        return false;
    }
    exit_split_mode(list);
    flush_pending_mdei(list);
    if let Some(host) = list.host.as_deref() {
        crate::vrs::set_shading_rate(host, base, combiners);
        list.state.borrow_mut().record_shading_rate_emitted(base, combiners);
    } else {
        list.state.borrow_mut().set_shading_rate(base, combiners);
    }
    true
}

fn split_here(list: &mut List, caller_kind: usize) -> bool {
    let prof_on = crate::rt::p78_prof_enabled();
    let t_total = prof_on.then(std::time::Instant::now);
    exit_split_mode(list);
    let t_mdei = prof_on.then(std::time::Instant::now);
    flush_pending_mdei(list);
    let mdei_ns = t_mdei.map_or(0, |t| t.elapsed().as_nanos() as u64);
    let Some(current) = ensure_host_mut(list) else {
        return false;
    };
    if current.untouched() {
        if let Some(t) = t_total {
            let ns = t.elapsed().as_nanos() as u64;
            crate::rt::p78_record_split_here(true, false, ns, mdei_ns, 0, 0, 0);
            crate::rt::p78_record_split_caller(caller_kind, ns);
        }
        return true;
    }
    let t_fresh = prof_on.then(std::time::Instant::now);
    let Some((fresh, idle_hit)) = fresh_list_tagged(current.alloc_kind()) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("command lists: no host list for cut at ray-tracing structure builds (said once)")
        });
        return false;
    };
    let fresh_ns = t_fresh.map_or(0, |t| t.elapsed().as_nanos() as u64);
    let t_close = prof_on.then(std::time::Instant::now);
    let open = crate::query::hand_over(current);
    current.close();
    let close_ns = t_close.map_or(0, |t| t.elapsed().as_nanos() as u64);
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
    }
    let t_replay = prof_on.then(std::time::Instant::now);
    if let Some(host) = list.host.as_ref() {
        list.state.borrow_mut().replay(host);
        crate::query::take_over(host, open);
    }
    let replay_ns = t_replay.map_or(0, |t| t.elapsed().as_nanos() as u64);
    if let Some(t) = t_total {
        let ns = t.elapsed().as_nanos() as u64;
        crate::rt::p78_record_split_here(
            false,
            idle_hit,
            ns,
            mdei_ns,
            fresh_ns,
            close_ns,
            replay_ns,
        );
        crate::rt::p78_record_split_caller(caller_kind, ns);
    }
    true
}

/// The submission of `lists` has run: each gives its descriptor tables'
/// slots back ([`crate::draw::State::tables_done`]). A list cut at waits
/// keeps them: its state goes with its last part.
pub(crate) fn tables_done(lists: &[This]) {
    for &this in lists {
        if this.is_null() {
            continue;
        }
        // SAFETY: the title passes our lists, closed and finished running.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        resolve_pending_parts(list);
        if !waits_in(list) {
            for part in &mut list.earlier {
                if let PartHost::Ready(_, Some(st)) = &mut part.host {
                    st.tables_done();
                }
            }
            if list.state.is_dirty() {
                list.state.borrow_mut().tables_done();
            }
        }
    }
}

/// The host lists a title list was recorded into, as the addresses the
/// host knows them by: its earlier parts, then the one it records in.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_parts(this: This) -> Vec<usize> {
    use windows::core::Interface;
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    resolve_pending_parts(list);
    (list.earlier.iter().filter_map(Part::ready_host).chain(list.host.as_deref()))
        .map(|h| h.list.as_raw() as usize)
        .collect()
}

/// The host list behind a title list if already materialized (read-only peek;
/// never creates a D3D12 command list).
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*this.cast::<List>()).host.as_deref() }
}

/// Lazily defer native `ID3D12GraphicsCommandList::Reset()` until the first real
/// GPU command (`LARP_DEFER_LIST_OPEN`, default ON). Empty lists (state-only or
/// zero-draw worker lists) skip both `Reset()` and `Close()` completely.
/// Cached in `AtomicU8` (`0=uninit, 1=off, 2=on`).
static DEFER_LIST_OPEN_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cold]
#[inline(never)]
fn init_defer_list_open() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        !std::env::var("LARP_DEFER_LIST_OPEN")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    });
    DEFER_LIST_OPEN_CACHE.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Release);
    on
}

#[inline(always)]
fn defer_list_open() -> bool {
    match DEFER_LIST_OPEN_CACHE.load(std::sync::atomic::Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_defer_list_open(),
    }
}

const TLS_PENDING_MAX: usize = 4;
const IDLE_PENDING_MAX: usize = 64;
static IDLE_PENDING: std::sync::Mutex<Vec<Box<crate::barriers::PendingBarriers>>> =
    std::sync::Mutex::new(Vec::new());
thread_local! {
    static TLS_PENDING: std::cell::RefCell<Vec<Box<crate::barriers::PendingBarriers>>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static TLS_RESOLVED: std::cell::RefCell<Vec<Box<crate::barriers::ResolvedPendingBarriers>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn take_pooled_box<T: Default>(
    tls: &'static std::thread::LocalKey<std::cell::RefCell<Vec<Box<T>>>>,
    global: &std::sync::Mutex<Vec<Box<T>>>,
) -> Box<T> {
    if let Some(hit) = tls.with(|cell| cell.try_borrow_mut().ok().and_then(|mut v| v.pop())) {
        return hit;
    }
    global
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .pop()
        .unwrap_or_default()
}

#[inline]
fn keep_pooled_box<T>(
    mut item: Box<T>,
    clear: impl FnOnce(&mut T),
    tls: &'static std::thread::LocalKey<std::cell::RefCell<Vec<Box<T>>>>,
    tls_max: usize,
    global: &std::sync::Mutex<Vec<Box<T>>>,
    global_max: usize,
) {
    clear(&mut item);
    let overflow = tls.with(|cell| {
        if let Ok(mut v) = cell.try_borrow_mut()
            && v.len() < tls_max
        {
            v.push(item);
            None
        } else {
            Some(item)
        }
    });
    if let Some(item) = overflow {
        let mut pool = global.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < global_max {
            pool.push(item);
        }
    }
}

#[inline]
fn take_pending_barriers() -> Box<crate::barriers::PendingBarriers> {
    take_pooled_box(&TLS_PENDING, &IDLE_PENDING)
}

#[inline]
fn keep_pending_barriers(pending: Box<crate::barriers::PendingBarriers>) {
    keep_pooled_box(
        pending,
        |p| p.clear(),
        &TLS_PENDING,
        TLS_PENDING_MAX,
        &IDLE_PENDING,
        IDLE_PENDING_MAX,
    );
}

const TLS_RESOLVED_MAX: usize = 8;
const IDLE_RESOLVED_MAX: usize = 256;
static IDLE_RESOLVED: std::sync::Mutex<Vec<Box<crate::barriers::ResolvedPendingBarriers>>> =
    std::sync::Mutex::new(Vec::new());

#[inline]
fn take_resolved_barriers() -> Box<crate::barriers::ResolvedPendingBarriers> {
    take_pooled_box(&TLS_RESOLVED, &IDLE_RESOLVED)
}

#[inline]
fn keep_resolved_barriers(resolved: Box<crate::barriers::ResolvedPendingBarriers>) {
    keep_pooled_box(
        resolved,
        |r| r.clear(),
        &TLS_RESOLVED,
        TLS_RESOLVED_MAX,
        &IDLE_RESOLVED,
        IDLE_RESOLVED_MAX,
    );
}

// Bounded CPU upload-block pool for `allocate_upload`: recycles exact-size-class
// `Vec<u8>` allocations ONLY after `recycle_batch` confirms the GPU submission landed
// and `reclaim_split()` verified no sibling split still owns the `Arc<SplitRecording>`,
// or during `reset` after `resolve_pending_parts`. Total cap: `16 * 340 KiB = 5.44 MiB`
// global + `368 KiB` per recording thread.
const UPLOAD_BUCKET_SIZES: [usize; 4] = [4096, 16384, 65536, 262144];
const UPLOAD_TLS_CAP: [usize; 4] = [4, 2, 1, 1];
const UPLOAD_GLOBAL_CAP: usize = 16;

static GLOBAL_UPLOADS: [std::sync::Mutex<Vec<Vec<u8>>>; 4] =
    [const { std::sync::Mutex::new(Vec::new()) }; 4];
thread_local! {
    static TLS_UPLOADS: std::cell::RefCell<[Vec<Vec<u8>>; 4]> =
        const { std::cell::RefCell::new([Vec::new(), Vec::new(), Vec::new(), Vec::new()]) };
}

#[inline]
fn upload_bucket_for_len(len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    UPLOAD_BUCKET_SIZES.iter().position(|&sz| len <= sz)
}

#[inline]
fn upload_bucket_exact(cap: usize) -> Option<usize> {
    UPLOAD_BUCKET_SIZES.iter().position(|&sz| cap == sz)
}

#[inline]
fn take_upload_block(len: usize) -> Vec<u8> {
    let Some(b) = upload_bucket_for_len(len) else {
        return vec![0u8; len];
    };
    let cached = TLS_UPLOADS
        .with(|cell| cell.try_borrow_mut().ok().and_then(|mut arr| arr[b].pop()))
        .or_else(|| GLOBAL_UPLOADS[b].lock().unwrap_or_else(|e| e.into_inner()).pop());
    let mut block = match cached {
        Some(v) => v,
        None => Vec::with_capacity(UPLOAD_BUCKET_SIZES[b]),
    };
    debug_assert!(block.capacity() >= len);
    block.clear();
    block.resize(len, 0);
    block
}

#[inline]
fn recycle_upload_blocks(uploads: Vec<Vec<u8>>, dropped: &mut Vec<Vec<u8>>) {
    for mut block in uploads {
        let Some(b) = upload_bucket_exact(block.capacity()) else {
            dropped.push(block);
            continue;
        };
        block.clear();
        let mut pool = GLOBAL_UPLOADS[b].lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < UPLOAD_GLOBAL_CAP {
            pool.push(block);
        } else {
            drop(pool);
            dropped.push(block);
        }
    }
}

#[inline]
fn recycle_upload_blocks_tls(uploads: Vec<Vec<u8>>) {
    for mut block in uploads {
        let Some(b) = upload_bucket_exact(block.capacity()) else {
            continue;
        };
        block.clear();
        let overflow = TLS_UPLOADS.with(|cell| {
            if let Ok(mut arr) = cell.try_borrow_mut()
                && arr[b].len() < UPLOAD_TLS_CAP[b]
            {
                arr[b].push(block);
                None
            } else {
                Some(block)
            }
        });
        if let Some(block) = overflow {
            let mut pool = GLOBAL_UPLOADS[b].lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < UPLOAD_GLOBAL_CAP {
                pool.push(block);
            }
        }
    }
}

#[inline(always)]
fn has_pending_barriers(list: &List) -> bool {
    list.pending_barriers.as_ref().is_some_and(|p| !p.is_empty())
}

#[inline(always)]
fn has_pending_writes(list: &List) -> bool {
    !list.pending_writes.is_empty()
}

#[inline(always)]
fn has_pending_work(list: &List) -> bool {
    has_pending_barriers(list) || has_pending_writes(list)
}

#[inline(always)]
fn can_defer_barriers(list: &List) -> bool {
    !cfg!(feature = "diagnostics")
        && list.host.is_none()
        && !list.split_active
        && !list.needs_replay
        && list.kind == 0
        && list.syncs.load(std::sync::atomic::Ordering::Relaxed) == 0
        && defer_list_open()
        && crate::host::late()
        && !crate::host::dred_on()
        && !crate::cardzones::active()
}

#[inline(always)]
fn can_defer_writes(list: &List) -> bool {
    !cfg!(feature = "diagnostics")
        && list.host.is_none()
        && !list.split_active
        && list.gate.is_empty()
        && !list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
        && list.syncs.load(std::sync::atomic::Ordering::Relaxed) == 0
        && defer_list_open()
        && crate::host::late()
        && crate::host::host_is_ready()
        && !crate::host::dred_on()
        && !crate::cardzones::active()
}

/// Fail-closed materialization for a closed title list that still holds deferred
/// `pending_barriers` or `pending_writes` (e.g. `host_lists_of` or repeat-sync edge cases).
#[cold]
fn materialize_closed_pending(list: &mut List) {
    if list.host.is_none() && has_pending_work(list) {
        materialize_host_mut(list);
        if let Some(host) = list.host.as_deref() {
            host.close_title();
        }
    }
}

/// Lazily materializes an open `HostList` of `alloc_kind` on `list` on first
/// recording call, draining and replaying any deferred `pending_barriers` and
/// `pending_writes` in exact FIFO order before the caller records its command.
#[cold]
fn materialize_host_with_kind(list: &mut List, alloc_kind: usize) {
    if let Some(fresh) = fresh_list(alloc_kind) {
        if list.needs_replay {
            list.needs_replay = false;
            list.state.borrow_mut().replay(&fresh);
        } else {
            crate::cardzones::own(&fresh, crate::cardzones::START);
        }
        if let Some(pending) = list.pending_barriers.as_deref_mut()
            && !pending.is_empty()
        {
            pending.replay_onto(&fresh);
            pending.clear();
        }
        if !list.pending_writes.is_empty() {
            for (address, what, bytes) in list.pending_writes.drain(..) {
                defer_write_on(&fresh, address, what, usize::from(bytes));
            }
        }
        list.host = Some(fresh);
    }
}

#[cold]
fn materialize_host_mut(list: &mut List) {
    materialize_host_with_kind(list, crate::queues::title_allocator_kind(list.kind));
}

/// Ensures `list.host` is materialized on its title queue kind (rescuing any
/// deferred `TYPE_COMPUTE` recording back to `DIRECT` on non-compute calls).
#[inline]
fn ensure_host_mut(list: &mut List) -> Option<&crate::host::HostList> {
    if list.kind == 0
        && list
            .host
            .as_ref()
            .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
    {
        rescue_compute_to_direct(list);
    }
    if list.host.is_none() {
        materialize_host_mut(list);
    }
    list.host.as_deref()
}

/// Variant of [`ensure_host`] that preserves an already-open deferred
/// `TYPE_COMPUTE` host list for compute-safe continuations (e.g. UAV barriers
/// and unwaited bottom-of-pipe `defer_write`).
#[inline]
fn ensure_host_allow_compute<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if list.host.is_none() {
        materialize_host_mut(list);
    }
    let host = list.host.as_deref()?;
    flush_pending_mdei(list);
    Some(host)
}

#[inline]
fn ensure_host_for_state<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if list.kind == 0
        && list
            .host
            .as_ref()
            .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
    {
        rescue_compute_to_direct(list);
    }
    if list.host.is_none() {
        materialize_host_mut(list);
    }
    list.host.as_deref()
}

/// Returns the host list behind `this`, lazily materializing an open `HostList`
/// on first recording use so pre-allocated title lists that are immediately
/// closed and never reset consume zero D3D12 command lists or private RAM.
#[inline]
fn ensure_host<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let host = ensure_host_for_state(this)?;
    // SAFETY: `ensure_host_for_state` verified `this` is non-null and live.
    flush_pending_mdei(unsafe { &*this.cast::<List>() });
    Some(host)
}

/// All the host lists a closed title list was recorded into, in order: its
/// earlier parts (cut at its value writes and waits), then its current
/// one. For a submission that runs them at once, which takes only lists
/// without waits.
pub(crate) fn host_lists_of<'a>(this: This) -> Vec<&'a crate::host::HostList> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed: nothing records
    // into it.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    resolve_pending_parts(list);
    if list.host.is_none() && has_pending_work(list) {
        materialize_closed_pending(list);
    }
    list.earlier.iter().filter_map(Part::ready_host).chain(list.host.as_deref()).collect()
}

/// Runs `f` on the host list and draw state of the title's list `this`, if it is one of
/// ours (its function table is ours) and has a host list: for work of the layer's that a
/// hooked call of the title records in the middle of the list (`crate::rt`).
pub(crate) fn with_recording<R>(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State) -> R,
) -> Option<R> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes a command list, ours or not: an object whose first field is
    // its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    if table != LIST_FUNCTIONS.0.as_ptr().cast() && table != NEWER_LIST_FUNCTIONS.0.as_ptr().cast() {
        return None;
    }
    // SAFETY: one of our lists, by its table.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.state.is_sane() {
        warn_insane_state(this);
        return None;
    }
    exit_split_mode(list);
    if list.kind == 0
        && list
            .host
            .as_ref()
            .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
    {
        rescue_compute_to_direct(list);
    }
    if list.host.is_none() {
        materialize_host_mut(list);
    }
    let host = list.host.as_deref()?;
    let mut state = list.state.borrow_mut();
    state.flush_mdei(host);
    crate::barriers::loom_layer(host);
    host.note_prior_indirect_hazard();
    Some(f(host, &mut state))
}

/// Non-blocking check whether a closed title list has any host work (ready or
/// async-pending) without waiting for `resolve_pending_parts`.
#[inline]
pub(crate) fn has_any_host_lists(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: closed title command list passed to `ExecuteCommandLists`.
    let list = unsafe { &*this.cast::<List>() };
    !list.earlier.is_empty() || list.host.is_some() || has_pending_work(list)
}

struct PendingDetached {
    handle: crate::encode::ChunkHandle,
    /// Deferred `LARP_READBACKS_WHOLE` hold, forwarded to each resolved
    /// `HostList` inside [`resolve_detached`].
    readback_hold: Option<(std::sync::Arc<crate::copyback::buffers::Held>, bool)>,
}

struct PendingBarriersDetached {
    pending: Box<crate::barriers::PendingBarriers>,
    readback_hold: Option<(std::sync::Arc<crate::copyback::buffers::Held>, bool)>,
}

enum DetachedHost {
    Ready(Box<crate::host::HostList>),
    Pending(Box<PendingDetached>),
    Barriers(Box<PendingBarriersDetached>),
    ResolvedBarriers(Box<crate::barriers::ResolvedPendingBarriers>),
}

/// Waits can put one recording into separate submissions. A queue can drop
/// a waiting tail while the GPU still reads an earlier part. Each submission
/// that names the recording therefore shares ownership of its dynamic slots
/// and upload memory (`W8A-14`).
struct SplitRecording {
    state: Option<Box<crate::draw::State>>,
    uploads: Vec<Vec<u8>>,
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
///
/// Stage 3.3: may carry `Pending(ChunkHandle)` off the title's submit thread
/// and join cleanly on `larp-submit` via [`resolve_detached`].
pub(crate) struct Detached {
    inner: DetachedHost,
    _uploads: Vec<Vec<u8>>,
    /// The recording's draw state; none with an earlier part of a list cut
    /// at waits unless shared via `split`.
    _state: Option<Box<crate::draw::State>>,
    split: Option<std::sync::Arc<SplitRecording>>,
}

impl Detached {
    #[inline]
    fn ready(
        host: Box<crate::host::HostList>,
        uploads: Vec<Vec<u8>>,
        state: Option<Box<crate::draw::State>>,
    ) -> Self {
        Self {
            inner: DetachedHost::Ready(host),
            _uploads: uploads,
            _state: state,
            split: None,
        }
    }

    #[inline]
    fn pending(handle: crate::encode::ChunkHandle) -> Self {
        Self {
            inner: DetachedHost::Pending(Box::new(PendingDetached { handle, readback_hold: None })),
            _uploads: Vec::new(),
            _state: None,
            split: None,
        }
    }

    #[inline]
    fn barriers(
        pending: Box<crate::barriers::PendingBarriers>,
        uploads: Vec<Vec<u8>>,
        state: Option<Box<crate::draw::State>>,
    ) -> Self {
        Self {
            inner: DetachedHost::Barriers(Box::new(PendingBarriersDetached {
                pending,
                readback_hold: None,
            })),
            _uploads: uploads,
            _state: state,
            split: None,
        }
    }

    /// Attaches a split-submission readback hold (`LARP_READBACKS_WHOLE`),
    /// deferring attachment onto resolved `HostList`s if this chunk is still
    /// encoding asynchronously (`DetachedHost::Pending`) or virtualized as
    /// barrier-only (`DetachedHost::Barriers`).
    #[inline]
    pub(crate) fn hold_readbacks(
        &mut self,
        held: std::sync::Arc<crate::copyback::buffers::Held>,
        last: bool,
    ) {
        match &mut self.inner {
            DetachedHost::Ready(h) => h.hold_readbacks(held, last),
            DetachedHost::Pending(p) => p.readback_hold = Some((held, last)),
            DetachedHost::Barriers(b) => b.readback_hold = Some((held, last)),
            DetachedHost::ResolvedBarriers(_) => {
                unreachable!("hold_readbacks must run before resolve_barriers")
            }
        }
    }

    /// Reclaims `state` and `uploads` back into this `Detached` for pooling
    /// when it is the final remaining owner of a split recording.
    #[inline]
    fn reclaim_split(&mut self) {
        if let Some(split) = self.split.take()
            && let Ok(mut owned) = std::sync::Arc::try_unwrap(split)
        {
            if self._state.is_none() {
                self._state = owned.state.take();
            }
            if self._uploads.is_empty() {
                self._uploads = std::mem::take(&mut owned.uploads);
            } else {
                self._uploads.append(&mut owned.uploads);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn is_pending(&self) -> bool {
        matches!(self.inner, DetachedHost::Pending(_))
    }

    #[inline(always)]
    pub(crate) fn is_barriers(&self) -> bool {
        matches!(self.inner, DetachedHost::Barriers(_))
    }

    #[inline(always)]
    pub(crate) fn is_resolved_barriers(&self) -> bool {
        matches!(self.inner, DetachedHost::ResolvedBarriers(_))
    }

    #[inline(always)]
    pub(crate) fn has_readback_hold(&self) -> bool {
        match &self.inner {
            DetachedHost::Barriers(pb) => pb.readback_hold.is_some(),
            DetachedHost::Pending(p) => p.readback_hold.is_some(),
            DetachedHost::ResolvedBarriers(rb) => rb.readback_hold.is_some(),
            DetachedHost::Ready(h) => h.readbacks_held().is_some(),
        }
    }

    /// Resolves a virtualized barrier-only list into layout/`Touch` metadata
    /// (retained on `Detached`) plus prelude `Batch`es (returned to `Host::submit`)
    /// without opening or closing a native D3D12 list. Returns `None` if a real
    /// `HostList` is needed (caller calls [`Self::materialize_barriers`]).
    #[inline]
    pub(crate) fn try_resolve_barriers(
        &mut self,
    ) -> Option<(Vec<crate::barriers::Batch>, Vec<crate::barriers::PreludeCmd>)> {
        let DetachedHost::Barriers(ref pb) = self.inner else {
            return None;
        };
        let prof = crate::hitch::enabled();
        let t0 = prof.then(std::time::Instant::now);
        let mut resolved = take_resolved_barriers();
        let Some((batches, side_effects)) =
            crate::barriers::resolve_pending_barriers_into(&pb.pending, &mut resolved)
        else {
            keep_resolved_barriers(resolved);
            if let Some(t) = t0 {
                crate::barriers::note_virt_try_fail(t.elapsed().as_micros() as u64);
            }
            return None;
        };
        if let Some(t) = t0 {
            crate::barriers::note_virt_try_ok(t.elapsed().as_micros() as u64);
        }
        let old = std::mem::replace(
            &mut self.inner,
            DetachedHost::ResolvedBarriers(resolved),
        );
        if let DetachedHost::Barriers(pb) = old {
            if let DetachedHost::ResolvedBarriers(ref mut rb) = self.inner {
                rb.readback_hold = pb.readback_hold;
            }
            keep_pending_barriers(pb.pending);
        }
        Some((batches, side_effects))
    }

    /// Fail-closed materialization of a virtualized barrier-only list into a
    /// closed native `HostList` (for diagnostics, side effects, `readback_hold`,
    /// non-graphics queues, or duplicated indices within one submission).
    #[cold]
    pub(crate) fn materialize_barriers(&mut self) -> bool {
        if !matches!(self.inner, DetachedHost::Barriers(_)) {
            return false;
        }
        let prof = crate::hitch::enabled();
        let t0 = prof.then(std::time::Instant::now);
        let Some(fresh) = fresh_list(crate::allocators::DIRECT) else {
            return false;
        };
        let old = std::mem::replace(&mut self.inner, DetachedHost::Ready(fresh));
        let DetachedHost::Barriers(pb) = old else {
            unreachable!()
        };
        if let DetachedHost::Ready(ref host) = self.inner {
            pb.pending.replay_onto(host);
            host.close_title();
            if let Some((held, last)) = pb.readback_hold {
                host.hold_readbacks(held, last);
            }
        }
        keep_pending_barriers(pb.pending);
        if let Some(t) = t0 {
            crate::barriers::note_materialize(t.elapsed().as_micros() as u64);
        }
        true
    }

    #[inline(always)]
    pub(crate) fn as_resolved_barriers(&self) -> Option<&crate::barriers::ResolvedPendingBarriers> {
        match &self.inner {
            DetachedHost::ResolvedBarriers(rb) => Some(rb.as_ref()),
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) fn as_host(&self) -> Option<&crate::host::HostList> {
        match &self.inner {
            DetachedHost::Ready(h) => Some(h.as_ref()),
            DetachedHost::Barriers(_) | DetachedHost::ResolvedBarriers(_) => None,
            DetachedHost::Pending(_) => {
                unreachable!("resolve_detached must run before reading Detached::as_host")
            }
        }
    }
}

/// True iff `next` can safely coalesce into the preceding pending detached chunk
/// run without crossing distinct split-recording lifetimes or readback-hold groups.
///
/// - If `prev_hold` already carries `last = true`, the readback hold closes on
///   that chunk, so `next` starts a fresh run.
/// - `next_hold` is compatible when `None`, or when both share the exact same
///   `Arc<Held>` group (preserving `prev.hold_readbacks(held, part_is_last)`).
/// - `next_split` is compatible when `None`, or when both share the exact same
///   `Arc<SplitRecording>` (or `first_split` is `None`, since the absorption
///   path transfers `next.split` onto `prev.split`).
#[inline]
fn can_coalesce_detached_next<H, S>(
    first_split: &Option<std::sync::Arc<S>>,
    prev_hold: &Option<(std::sync::Arc<H>, bool)>,
    next_split: &Option<std::sync::Arc<S>>,
    next_hold: &Option<(std::sync::Arc<H>, bool)>,
) -> bool {
    if matches!(prev_hold, Some((_, true))) {
        return false;
    }
    let hold_ok = match (prev_hold, next_hold) {
        (_, None) => true,
        (Some((h0, false)), Some((h1, _))) => std::sync::Arc::ptr_eq(h0, h1),
        (None, Some(_)) => false,
        (Some((_, true)), Some(_)) => false,
    };
    if !hold_ok {
        return false;
    }
    match (first_split, next_split) {
        (_, None) => true,
        (Some(s0), Some(s1)) => std::sync::Arc::ptr_eq(s0, s1),
        (None, Some(_)) => false,
    }
}

/// Expands any `DetachedHost::Pending(ChunkHandle)` entries inside `lists`
/// (on `larp-submit` / `recycle`) and remaps `order` indices accordingly.
/// O(N) branch-only no-op when no pending chunks are present.
pub(crate) fn resolve_detached(lists: &mut Vec<Detached>, order: &mut Vec<usize>) {
    if !lists.iter().any(Detached::is_pending) {
        return;
    }
    let old = std::mem::take(lists);
    let allow_coalesce = crate::encode::coalesce_lists();
    // Steal and encode any still-queued chunks belonging to THIS submission
    // inline while background encode workers finish earlier in-flight chunks,
    // coalescing maximal contiguous runs of compatible queued chunks into ONE
    // `HostList` + `State` (`V3-3.3` / `V5-D2`) without re-replaying `initial_state`
    // when `LARP_COALESCE_LISTS=1` (default ON; `=0` steals single chunks only).
    loop {
        let mut stole = false;
        let mut i = 0usize;
        while i < old.len() {
            if let DetachedHost::Pending(ref first_p) = old[i].inner
                && !first_p.handle.is_ready()
            {
                let n = if allow_coalesce {
                    let mut run: Vec<&crate::encode::ChunkHandle> = vec![&first_p.handle];
                    let mut prev_hold = &first_p.readback_hold;
                    let mut j = i + 1;
                    while j < old.len() {
                        if let DetachedHost::Pending(ref next_p) = old[j].inner
                            && !next_p.handle.is_ready()
                            && can_coalesce_detached_next(
                                &old[i].split,
                                prev_hold,
                                &old[j].split,
                                &next_p.readback_hold,
                            )
                        {
                            run.push(&next_p.handle);
                            if next_p.readback_hold.is_some() {
                                prev_hold = &next_p.readback_hold;
                            }
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    crate::encode::ChunkHandle::try_steal_run(&run)
                } else {
                    usize::from(first_p.handle.try_steal_self())
                };
                if n > 0 {
                    stole = true;
                    i += n;
                    continue;
                }
            }
            i += 1;
        }
        if !stole {
            break;
        }
    }
    let mut map: Vec<std::ops::Range<usize>> = Vec::with_capacity(old.len());
    lists.reserve(old.len());
    for item in old {
        let start = lists.len();
        match item.inner {
            DetachedHost::Ready(h) => {
                let mut d = Detached::ready(h, item._uploads, item._state);
                d.split = item.split;
                lists.push(d);
            }
            DetachedHost::Pending(pending) => {
                let PendingDetached { handle, readback_hold } = *pending;
                let mut ups = item._uploads;
                let split = item.split;
                if let Some(encoded) = handle.wait() {
                    let count = encoded.hosts.len();
                    if count == 0 {
                        let mut st = encoded.state;
                        st.clear();
                        keep_spare_state(st);
                    } else {
                        let mut st = Some(encoded.state);
                        for (idx, h) in encoded.hosts.into_iter().enumerate() {
                            let is_last = idx + 1 == count;
                            if let Some((ref held, part_is_last)) = readback_hold {
                                h.hold_readbacks(std::sync::Arc::clone(held), part_is_last && is_last);
                            }
                            let part_state = if is_last { st.take() } else { None };
                            let part_ups = if is_last { std::mem::take(&mut ups) } else { Vec::new() };
                            let mut d = Detached::ready(h, part_ups, part_state);
                            if is_last {
                                d.split = split.clone();
                            }
                            lists.push(d);
                        }
                    }
                } else if let Some(prev) = lists.last_mut() {
                    // Absorbed into the preceding coalesced `HostList`: keep any
                    // trailing uploads, readback hold, or shared split state alive
                    // until the merged host list lands.
                    if !ups.is_empty() {
                        if prev._uploads.is_empty() {
                            prev._uploads = std::mem::take(&mut ups);
                        } else {
                            prev._uploads.append(&mut ups);
                        }
                    }
                    if let Some((held, part_is_last)) = readback_hold {
                        prev.hold_readbacks(held, part_is_last);
                    }
                    if prev.split.is_none() && split.is_some() {
                        prev.split = split.clone();
                    }
                }
                if let Some(mut st) = item._state {
                    st.clear();
                    keep_spare_state(st);
                }
                drop(ups);
                drop(split);
            }
            DetachedHost::Barriers(pb) => {
                lists.push(Detached {
                    inner: DetachedHost::Barriers(pb),
                    _uploads: item._uploads,
                    _state: item._state,
                    split: item.split,
                });
            }
            DetachedHost::ResolvedBarriers(rb) => {
                lists.push(Detached {
                    inner: DetachedHost::ResolvedBarriers(rb),
                    _uploads: item._uploads,
                    _state: item._state,
                    split: item.split,
                });
            }
        }
        map.push(start..lists.len());
    }
    let old_order = std::mem::take(order);
    order.reserve(old_order.len());
    for idx in old_order {
        if let Some(range) = map.get(idx) {
            order.extend(range.clone());
        }
    }
}

/// Materializes any `DetachedHost::Barriers` entries referenced by `order`
/// into closed native `HostList`s (for synchronous `Host::execute` paths when
/// `execute_late` is not used), preserving exact command order and dropping
/// only indices that fail to allocate or are already `ResolvedBarriers`.
pub(crate) fn materialize_barriers_in(lists: &mut [Detached], order: &mut Vec<usize>) {
    if !order.iter().any(|&i| {
        lists
            .get(i)
            .is_some_and(|d| d.is_barriers() || d.is_resolved_barriers())
    }) {
        return;
    }
    let mut failed: Vec<usize> = Vec::new();
    let mut kept: Vec<usize> = Vec::with_capacity(order.len());
    for &i in order.iter() {
        let Some(entry) = lists.get_mut(i) else {
            continue;
        };
        if entry.is_barriers() {
            if failed.contains(&i) {
                continue;
            }
            if entry.materialize_barriers() {
                kept.push(i);
            } else {
                failed.push(i);
                tracing::warn!(
                    index = i,
                    "list: failed to materialize virtual barrier list for synchronous execute; skipping slot"
                );
            }
        } else if entry.is_resolved_barriers() {
            tracing::warn!(
                index = i,
                "list: pre-resolved barrier list cannot be materialized for synchronous execute; skipping slot"
            );
        } else {
            kept.push(i);
        }
    }
    *order = kept;
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
struct Idle(Box<crate::host::HostList>, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
unsafe impl Send for Idle {}

trait IdleBytes {
    fn idle_bytes(&self) -> u64;
}

impl IdleBytes for Idle {
    #[inline(always)]
    fn idle_bytes(&self) -> u64 {
        self.1
    }
}

const IDLE_SHARDS: usize = 4;

/// Cache-line-padded sharded pool slot carrying an atomic length mirror so
/// consumers skip empty shards with zero mutex acquisitions.
#[repr(align(64))]
struct PoolShard<T> {
    len: std::sync::atomic::AtomicUsize,
    inner: std::sync::Mutex<T>,
}

impl<T> PoolShard<T> {
    const fn new(val: T) -> Self {
        Self {
            len: std::sync::atomic::AtomicUsize::new(0),
            inner: std::sync::Mutex::new(val),
        }
    }
}

static NEXT_SHARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAND_SHARD_RR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn thread_shard() -> usize {
    thread_local! {
        static SHARD: std::cell::Cell<usize> = std::cell::Cell::new(
            NEXT_SHARD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % IDLE_SHARDS,
        );
    }
    SHARD.with(std::cell::Cell::get)
}

/// Host lists that have run, given back (`crate::host::HostList::release`:
/// closed, holding no allocator), bucketed by allocator kind (`DIRECT`, `COPY`, `COMPUTE`)
/// and sharded across [`IDLE_SHARDS`] cacheline-padded pools for parallel land/record access.
static IDLE: [[PoolShard<(Vec<Idle>, u64)>; IDLE_SHARDS]; 3] =
    [const { [const { PoolShard::new((Vec::new(), 0)) }; IDLE_SHARDS] }; 3];
static IDLE_COUNT: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];
static IDLE_BYTES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Maximum idle host lists kept per allocator kind (`DIRECT`, `COPY`, `COMPUTE`)
/// and maximum retained upload memory across idle lists (Wave 4D-1 / V3-4.5).
/// Override via `LARP_IDLE_LISTS_MAX=<N>` (default: 256 `DIRECT`, 48 `COMPUTE`/`COPY`,
/// 64 MiB byte cap — 4x tighter than the original 1024 cap without triggering
/// `CreateCommandList` kernel allocation churn at 60-144 FPS).
/// Whether host command memory is kept without dropping excess allocators
/// (`LARP_COMMAND_MEMORY`, default `keep` on Intel Windows via
/// [`crate::host::is_intel_windows`], `release` elsewhere; `02-larpcity 92a9e408`).
pub(crate) fn keep_command_memory() -> bool {
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let keep = match std::env::var("LARP_COMMAND_MEMORY")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("release" | "0" | "off" | "false" | "no") => false,
            Some("keep" | "1" | "on" | "true" | "yes") => true,
            _ => crate::host::is_intel_windows(),
        };
        if keep {
            tracing::info!("command memory: keeping reset command allocators (LARP_COMMAND_MEMORY=keep)");
        }
        keep
    })
}

const IDLE_BYTES_MOST: u64 = 64 << 20;

#[inline]
fn idle_most(kind: usize) -> (usize, u64) {
    static MAX_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let over = *MAX_OVERRIDE.get_or_init(|| {
        std::env::var("LARP_IDLE_LISTS_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 16)
    });
    let count = match over {
        Some(n) if kind == crate::allocators::DIRECT => n,
        Some(n) => n.min(64),
        None if kind == crate::allocators::DIRECT => 256,
        None => 48,
    };
    (count, IDLE_BYTES_MOST)
}

/// Draw states of lists that have run, cleared (`State::clear`), for the
/// title's lists whose state goes with their submission ([`detach`]). The
/// pool is bounded by both state count and estimated retained allocation bytes.
// Keep normal heavy-scene list states warm without letting outlier leaks pin memory.
const SPARE_STATES_COUNT_MOST: usize = 256;
const SPARE_STATE_BYTES_MOST: usize = 16 << 20;
const SPARE_STATES_BYTES_MOST: usize = 128 << 20;

#[derive(Default)]
struct SpareStates {
    states: Vec<(Box<crate::draw::State>, usize)>,
    bytes: usize,
}

impl SpareStates {
    #[cfg_attr(not(test), allow(dead_code))]
    fn take(&mut self) -> Option<Box<crate::draw::State>> {
        let (state, bytes) = self.states.pop()?;
        self.bytes -= bytes;
        Some(state)
    }

    fn take_with_bytes(&mut self) -> Option<(Box<crate::draw::State>, usize)> {
        let (state, bytes) = self.states.pop()?;
        self.bytes -= bytes;
        Some((state, bytes))
    }

    fn push_reserved(&mut self, state: Box<crate::draw::State>, bytes: usize) {
        self.bytes += bytes;
        self.states.push((state, bytes));
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn keep(&mut self, state: Box<crate::draw::State>, bytes: usize) -> Result<(), Box<crate::draw::State>> {
        if bytes > SPARE_STATE_BYTES_MOST
            || self.states.len() >= SPARE_STATES_COUNT_MOST
            || self.bytes.saturating_add(bytes) > SPARE_STATES_BYTES_MOST
        {
            return Err(state);
        }
        self.bytes += bytes;
        self.states.push((state, bytes));
        Ok(())
    }
}

static SPARE_STATES: [PoolShard<SpareStates>; IDLE_SHARDS] =
    [const {
        PoolShard::new(SpareStates {
            states: Vec::new(),
            bytes: 0,
        })
    }; IDLE_SHARDS];
static SPARE_STATES_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SPARE_STATES_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Atomically reserves up to `want` global count slots in ONE CAS loop.
#[inline]
fn reserve_count_batch(
    count: &std::sync::atomic::AtomicUsize,
    want: usize,
    max_count: usize,
) -> usize {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    if want == 0 {
        return 0;
    }
    let mut c = count.load(Relaxed);
    loop {
        if c >= max_count {
            return 0;
        }
        let take = want.min(max_count - c);
        match count.compare_exchange_weak(c, c + take, AcqRel, Relaxed) {
            Ok(_) => return take,
            Err(actual) => c = actual,
        }
    }
}

#[inline]
fn try_reserve_bytes_u64(
    total_bytes: &std::sync::atomic::AtomicU64,
    add_bytes: u64,
    max_bytes: u64,
) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    if add_bytes == 0 {
        return true;
    }
    if add_bytes > max_bytes {
        return false;
    }
    let mut b = total_bytes.load(Relaxed);
    loop {
        let Some(next) = b.checked_add(add_bytes) else {
            return false;
        };
        if next > max_bytes {
            return false;
        }
        match total_bytes.compare_exchange_weak(b, next, AcqRel, Relaxed) {
            Ok(_) => return true,
            Err(actual) => b = actual,
        }
    }
}

#[inline]
fn try_reserve_bytes_usize(
    total_bytes: &std::sync::atomic::AtomicUsize,
    add_bytes: usize,
    max_bytes: usize,
) -> bool {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed};
    if add_bytes == 0 {
        return true;
    }
    if add_bytes > max_bytes {
        return false;
    }
    let mut b = total_bytes.load(Relaxed);
    loop {
        let Some(next) = b.checked_add(add_bytes) else {
            return false;
        };
        if next > max_bytes {
            return false;
        }
        match total_bytes.compare_exchange_weak(b, next, AcqRel, Relaxed) {
            Ok(_) => return true,
            Err(actual) => b = actual,
        }
    }
}

#[inline]
fn try_reserve_u64(
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicU64,
    add_bytes: u64,
    max_count: usize,
    max_bytes: u64,
) -> bool {
    use std::sync::atomic::Ordering::AcqRel;
    if add_bytes > max_bytes || reserve_count_batch(count, 1, max_count) == 0 {
        return false;
    }
    if !try_reserve_bytes_u64(total_bytes, add_bytes, max_bytes) {
        count.fetch_sub(1, AcqRel);
        return false;
    }
    true
}

#[inline]
fn try_reserve_usize(
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicUsize,
    add_bytes: usize,
    max_single_bytes: usize,
    max_count: usize,
    max_bytes: usize,
) -> bool {
    use std::sync::atomic::Ordering::AcqRel;
    if add_bytes > max_single_bytes
        || add_bytes > max_bytes
        || reserve_count_batch(count, 1, max_count) == 0
    {
        return false;
    }
    if !try_reserve_bytes_usize(total_bytes, add_bytes, max_bytes) {
        count.fetch_sub(1, AcqRel);
        return false;
    }
    true
}

fn pop_spare_state_shard(
    shards: &[PoolShard<SpareStates>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicUsize,
    shard: usize,
) -> Option<Box<crate::draw::State>> {
    if shards[shard].len.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut spare = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
    let (state, bytes) = spare.take_with_bytes()?;
    shards[shard]
        .len
        .store(spare.states.len(), std::sync::atomic::Ordering::Release);
    drop(spare);
    if bytes > 0 {
        total_bytes.fetch_sub(bytes, std::sync::atomic::Ordering::AcqRel);
    }
    count.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    Some(state)
}

fn take_spare_state_from(
    shards: &[PoolShard<SpareStates>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicUsize,
    shard: usize,
) -> Option<Box<crate::draw::State>> {
    if let Some(state) = pop_spare_state_shard(shards, count, total_bytes, shard) {
        return Some(state);
    }
    if count.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    for offset in 1..IDLE_SHARDS {
        let victim = (shard + offset) % IDLE_SHARDS;
        if let Some(state) = pop_spare_state_shard(shards, count, total_bytes, victim) {
            return Some(state);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn keep_spare_states_into(
    shards: &[PoolShard<SpareStates>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicUsize,
    shard: usize,
    sized: Vec<(Box<crate::draw::State>, usize)>,
    max_single_bytes: usize,
    max_count: usize,
    max_bytes: usize,
) -> Vec<Box<crate::draw::State>> {
    let mut rejected = Vec::new();
    if sized.is_empty() {
        return rejected;
    }
    // Filter oversized states before reserving global count/bytes outside the shard lock.
    let mut eligible = Vec::with_capacity(sized.len());
    for (state, bytes) in sized {
        if bytes > max_single_bytes || bytes > max_bytes {
            rejected.push(state);
        } else {
            eligible.push((state, bytes));
        }
    }
    if eligible.is_empty() {
        return rejected;
    }
    let take = reserve_count_batch(count, eligible.len(), max_count);
    if take == 0 {
        rejected.extend(eligible.into_iter().map(|(s, _)| s));
        return rejected;
    }
    for (s, _) in eligible.drain(take..) {
        rejected.push(s);
    }
    let sum_bytes = eligible
        .iter()
        .fold(0usize, |acc, &(_, b)| acc.saturating_add(b));
    if try_reserve_bytes_usize(total_bytes, sum_bytes, max_bytes) {
        let mut spare = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes += sum_bytes;
        spare.states.extend(eligible);
        shards[shard]
            .len
            .store(spare.states.len(), std::sync::atomic::Ordering::Release);
        return rejected;
    }
    // Near byte cap: reserve per-item and refund unused count slots cleanly.
    let mut accepted = Vec::with_capacity(eligible.len());
    let mut accepted_bytes = 0usize;
    let mut unfit = 0usize;
    for (state, bytes) in eligible {
        if try_reserve_bytes_usize(total_bytes, bytes, max_bytes) {
            accepted_bytes += bytes;
            accepted.push((state, bytes));
        } else {
            unfit += 1;
            rejected.push(state);
        }
    }
    if unfit > 0 {
        count.fetch_sub(unfit, std::sync::atomic::Ordering::AcqRel);
    }
    if !accepted.is_empty() {
        let mut spare = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes += accepted_bytes;
        spare.states.extend(accepted);
        shards[shard]
            .len
            .store(spare.states.len(), std::sync::atomic::Ordering::Release);
    }
    rejected
}

fn pop_idle_shard_from<T: IdleBytes>(
    shards: &[PoolShard<(Vec<T>, u64)>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicU64,
    shard: usize,
) -> Option<T> {
    if shards[shard].len.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut slot = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
    let item = slot.0.pop()?;
    let bytes = item.idle_bytes();
    slot.1 -= bytes;
    shards[shard]
        .len
        .store(slot.0.len(), std::sync::atomic::Ordering::Release);
    drop(slot);
    if bytes > 0 {
        total_bytes.fetch_sub(bytes, std::sync::atomic::Ordering::AcqRel);
    }
    count.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    Some(item)
}

fn take_idle_from<T: IdleBytes>(
    shards: &[PoolShard<(Vec<T>, u64)>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicU64,
    shard: usize,
) -> Option<T> {
    if let Some(item) = pop_idle_shard_from(shards, count, total_bytes, shard) {
        return Some(item);
    }
    if count.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    for offset in 1..IDLE_SHARDS {
        let victim = (shard + offset) % IDLE_SHARDS;
        if let Some(item) = pop_idle_shard_from(shards, count, total_bytes, victim) {
            return Some(item);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn push_idle_batch_into<T: IdleBytes>(
    shards: &[PoolShard<(Vec<T>, u64)>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicU64,
    shard: usize,
    mut items: Vec<T>,
    max_count: usize,
    max_bytes: u64,
    rejected: &mut Vec<T>,
) {
    if items.is_empty() {
        return;
    }
    let take = reserve_count_batch(count, items.len(), max_count);
    if take == 0 {
        rejected.extend(items);
        return;
    }
    rejected.extend(items.drain(take..));
    let sum_bytes = items
        .iter()
        .fold(0u64, |acc, item| acc.saturating_add(item.idle_bytes()));
    if try_reserve_bytes_u64(total_bytes, sum_bytes, max_bytes) {
        let mut slot = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
        slot.0.extend(items);
        slot.1 += sum_bytes;
        shards[shard]
            .len
            .store(slot.0.len(), std::sync::atomic::Ordering::Release);
        return;
    }
    let mut accepted = Vec::with_capacity(items.len());
    let mut accepted_bytes = 0u64;
    let mut unfit = 0usize;
    for item in items {
        let bytes = item.idle_bytes();
        if try_reserve_bytes_u64(total_bytes, bytes, max_bytes) {
            accepted_bytes += bytes;
            accepted.push(item);
        } else {
            unfit += 1;
            rejected.push(item);
        }
    }
    if unfit > 0 {
        count.fetch_sub(unfit, std::sync::atomic::Ordering::AcqRel);
    }
    if !accepted.is_empty() {
        let mut slot = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
        slot.0.extend(accepted);
        slot.1 += accepted_bytes;
        shards[shard]
            .len
            .store(slot.0.len(), std::sync::atomic::Ordering::Release);
    }
}

fn push_idle_one_into<T: IdleBytes>(
    shards: &[PoolShard<(Vec<T>, u64)>; IDLE_SHARDS],
    count: &std::sync::atomic::AtomicUsize,
    total_bytes: &std::sync::atomic::AtomicU64,
    shard: usize,
    item: T,
    max_count: usize,
    max_bytes: u64,
) -> Result<(), T> {
    let bytes = item.idle_bytes();
    if !try_reserve_u64(count, total_bytes, bytes, max_count, max_bytes) {
        return Err(item);
    }
    let mut slot = shards[shard].inner.lock().unwrap_or_else(|e| e.into_inner());
    slot.0.push(item);
    slot.1 += bytes;
    shards[shard]
        .len
        .store(slot.0.len(), std::sync::atomic::Ordering::Release);
    Ok(())
}

/// Takes a cleared draw state from [`SPARE_STATES`], trying this thread's shard
/// first and round-robin stealing from non-empty sibling shards only when the
/// global count is non-zero.
fn take_spare_state() -> Option<Box<crate::draw::State>> {
    take_spare_state_from(
        &SPARE_STATES,
        &SPARE_STATES_COUNT,
        &SPARE_STATES_BYTES,
        thread_shard(),
    )
}

/// A cleared boxed draw state ([`SPARE_STATES`]), or a new one.
pub(crate) fn spare_state() -> Box<crate::draw::State> {
    take_spare_state().unwrap_or_default()
}

/// Distributes cleared boxed states across [`IDLE_SHARDS`] so `title: submits`
/// and recording threads hit local shards without contending on shard 0.
fn keep_spare_states(mut sized: Vec<(Box<crate::draw::State>, usize)>) {
    if sized.is_empty() {
        return;
    }
    let base = LAND_SHARD_RR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % IDLE_SHARDS;
    let mut rejected = Vec::new();
    if sized.len() < IDLE_SHARDS * 2 {
        rejected = keep_spare_states_into(
            &SPARE_STATES,
            &SPARE_STATES_COUNT,
            &SPARE_STATES_BYTES,
            base,
            sized,
            SPARE_STATE_BYTES_MOST,
            SPARE_STATES_COUNT_MOST,
            SPARE_STATES_BYTES_MOST,
        );
    } else {
        let chunk = sized.len().div_ceil(IDLE_SHARDS);
        for offset in 0..IDLE_SHARDS {
            if sized.is_empty() {
                break;
            }
            let take = chunk.min(sized.len());
            let slice: Vec<_> = sized.drain(sized.len() - take..).collect();
            let mut r = keep_spare_states_into(
                &SPARE_STATES,
                &SPARE_STATES_COUNT,
                &SPARE_STATES_BYTES,
                (base + offset) % IDLE_SHARDS,
                slice,
                SPARE_STATE_BYTES_MOST,
                SPARE_STATES_COUNT_MOST,
                SPARE_STATES_BYTES_MOST,
            );
            rejected.append(&mut r);
        }
    }
    if !rejected.is_empty() {
        crate::host::reap_now(0, rejected);
    }
}

/// Distributes recycled idle host lists of `kind` across [`IDLE_SHARDS`] so
/// parallel recording threads hit their own local shard instead of contending
/// on `larp-land-0`'s single shard.
fn push_idle_distributed(kind: usize, mut hosts: Vec<Idle>, dropped_hosts: &mut Vec<Idle>) {
    if hosts.is_empty() {
        return;
    }
    let (max_count, max_bytes) = idle_most(kind);
    let base = LAND_SHARD_RR.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % IDLE_SHARDS;
    if hosts.len() < IDLE_SHARDS * 2 {
        push_idle_batch_into(
            &IDLE[kind],
            &IDLE_COUNT[kind],
            &IDLE_BYTES[kind],
            base,
            hosts,
            max_count,
            max_bytes,
            dropped_hosts,
        );
    } else {
        let chunk = hosts.len().div_ceil(IDLE_SHARDS);
        for offset in 0..IDLE_SHARDS {
            if hosts.is_empty() {
                break;
            }
            let take = chunk.min(hosts.len());
            let slice: Vec<_> = hosts.drain(hosts.len() - take..).collect();
            push_idle_batch_into(
                &IDLE[kind],
                &IDLE_COUNT[kind],
                &IDLE_BYTES[kind],
                (base + offset) % IDLE_SHARDS,
                slice,
                max_count,
                max_bytes,
                dropped_hosts,
            );
        }
    }
}

/// Keep only a reasonably sized boxed state. Offload rejected drops to `larp-reaper`.
fn keep_spare_state(state: Box<crate::draw::State>) {
    let bytes = state.retained_bytes();
    if !try_reserve_usize(
        &SPARE_STATES_COUNT,
        &SPARE_STATES_BYTES,
        bytes,
        SPARE_STATE_BYTES_MOST,
        SPARE_STATES_COUNT_MOST,
        SPARE_STATES_BYTES_MOST,
    ) {
        crate::host::reap_now(0, state);
        return;
    }
    let shard = thread_shard();
    let mut spare = SPARE_STATES[shard]
        .inner
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    spare.push_reserved(state, bytes);
    SPARE_STATES[shard]
        .len
        .store(spare.states.len(), std::sync::atomic::Ordering::Release);
}

/// A host list of `kind` that has run and was given back ([`IDLE`]), if one is kept.
fn idle_list(kind: usize) -> Option<Box<crate::host::HostList>> {
    take_idle_from(&IDLE[kind], &IDLE_COUNT[kind], &IDLE_BYTES[kind], thread_shard())
        .map(|Idle(list, _)| list)
}

/// A host list of `kind` open for recording on one of this thread's allocators (for
/// the part after a cut): one that has run, or a new one.
pub(crate) fn fresh_list(kind: usize) -> Option<Box<crate::host::HostList>> {
    fresh_list_tagged(kind).map(|(list, _)| list)
}

fn fresh_list_tagged(kind: usize) -> Option<(Box<crate::host::HostList>, bool)> {
    match idle_list(kind) {
        Some(list) => {
            list.open();
            Some((list, true))
        }
        None => crate::host::host().and_then(|h| h.new_list_of(kind).ok().map(|l| (Box::new(l), false))),
    }
}

/// A closed host list of `kind` on no allocator, for a title list whose host side a
/// submission takes: the title's next call on its list is a reset, which
/// opens it on the thread that records ([`reset`]). One that has run, or a
/// new one.
fn spare_list(kind: usize) -> Option<Box<crate::host::HostList>> {
    idle_list(kind).or_else(|| crate::host::host().and_then(|h| h.new_closed_list_of(kind).ok().map(Box::new)))
}

/// Recycles many landed flights' detached host lists in place (ZERO `Detached`
/// copies!) on a `larp-land-*` worker with one local `DeferredReap`, one
/// `SHADER_HEAPS` read lock, one `stage::ORDER` lock, one sharded `SPARE_STATES`
/// return lock, one sharded `IDLE` return lock per allocator kind, and one
/// `reap_now` handoff for rejected/offloaded drops.
pub(crate) fn recycle_batch(batch: Vec<(Vec<Detached>, Vec<usize>)>) {
    if batch.is_empty() {
        return;
    }
    let shard = thread_shard();
    if !crate::perf_flags::opt_list_reuse() {
        let mut ran_vec: Vec<bool> = Vec::new();
        for (mut lists, mut ran) in batch {
            resolve_detached(&mut lists, &mut ran);
            let n_lists = lists.len();
            let mut ran_bits = 0u64;
            if n_lists <= 64 {
                for &idx in &ran {
                    if idx < 64 {
                        ran_bits |= 1u64 << idx;
                    }
                }
            } else {
                ran_vec.clear();
                ran_vec.resize(n_lists, false);
                for &idx in &ran {
                    if let Some(slot) = ran_vec.get_mut(idx) {
                        *slot = true;
                    }
                }
            }
            for (i, mut detached) in lists.into_iter().enumerate() {
                detached.reclaim_split();
                let Detached { inner, _uploads, _state, split: _ } = detached;
                let host = match inner {
                    DetachedHost::Ready(host) => host,
                    DetachedHost::Barriers(pb) => {
                        if let Some(mut state) = _state {
                            state.clear();
                            keep_spare_state(state);
                        }
                        drop(_uploads);
                        keep_pending_barriers(pb.pending);
                        continue;
                    }
                    DetachedHost::ResolvedBarriers(rb) => {
                        if let Some(mut state) = _state {
                            state.clear();
                            keep_spare_state(state);
                        }
                        drop(_uploads);
                        keep_resolved_barriers(rb);
                        continue;
                    }
                    DetachedHost::Pending(_) => continue,
                };
                if let Some(mut state) = _state {
                    state.clear();
                    keep_spare_state(state);
                }
                drop(_uploads);
                let was_ran = if n_lists <= 64 {
                    (ran_bits & (1u64 << i)) != 0
                } else {
                    ran_vec.get(i).copied().unwrap_or(false)
                };
                if !was_ran {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
                    continue;
                }
                let kind = host.alloc_kind();
                let (max_count, max_bytes) = idle_most(kind);
                if IDLE_COUNT[kind].load(std::sync::atomic::Ordering::Relaxed) >= max_count {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                    continue;
                }
                host.release();
                let bytes = host.idle_bytes();
                if push_idle_one_into(
                    &IDLE[kind],
                    &IDLE_COUNT[kind],
                    &IDLE_BYTES[kind],
                    shard,
                    Idle(host, bytes),
                    max_count,
                    max_bytes,
                )
                .is_err()
                {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                }
            }
        }
        return;
    }
    let rb_start = std::time::Instant::now();
    let mut clear_us = 0u64;
    let mut release_us = 0u64;
    let mut tail_wait_us = 0u64;
    let mut deferred_tail: Vec<(usize, u64, Box<crate::host::HostList>)> = Vec::new();
    let mut uploads_n = 0usize;
    let total_lists: usize = batch.iter().map(|(l, _)| l.len()).sum();
    let mut next_list_id = crate::host::fresh_id_batch(total_lists as u64);
    let mut states: Vec<(Box<crate::draw::State>, usize)> = Vec::with_capacity(total_lists);
    let mut to_idle: [Vec<Idle>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut dropped_hosts: Vec<Idle> = Vec::new();
    let mut dropped_uploads: Vec<Vec<u8>> = Vec::new();
    let mut reap = crate::host::DeferredReap::default();
    let mut projected: [usize; 3] = [
        IDLE_COUNT[0].load(std::sync::atomic::Ordering::Relaxed),
        IDLE_COUNT[1].load(std::sync::atomic::Ordering::Relaxed),
        IDLE_COUNT[2].load(std::sync::atomic::Ordering::Relaxed),
    ];
    let mut ran_vec: Vec<bool> = Vec::new();
    for (mut lists, mut ran) in batch {
        resolve_detached(&mut lists, &mut ran);
        let n_lists = lists.len();
        let mut ran_bits = 0u64;
        if n_lists <= 64 {
            for &idx in &ran {
                if idx < 64 {
                    ran_bits |= 1u64 << idx;
                }
            }
        } else {
            ran_vec.clear();
            ran_vec.resize(n_lists, false);
            for &idx in &ran {
                if let Some(slot) = ran_vec.get_mut(idx) {
                    *slot = true;
                }
            }
        }
        let mut iter = lists.into_iter().enumerate().peekable();
        while let Some((i, mut detached)) = iter.next() {
            // Two-stage software prefetch hiding cross-core L3 RFO misses on `larp-land-*`:
            // Stage 1: prefetch `cur.host` (needed right after `state.clear_into`) and
            // `next._state` head (needed on the next iteration's `state.clear_into`).
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                const HOST_PREFETCH: usize = if std::mem::size_of::<crate::host::HostList>() < 1024 {
                    std::mem::size_of::<crate::host::HostList>()
                } else {
                    1024
                };
                const STATE_PREFETCH_HEAD: usize = if std::mem::size_of::<crate::draw::State>() < 1536 {
                    std::mem::size_of::<crate::draw::State>()
                } else {
                    1536
                };
                if let DetachedHost::Ready(ref ch) = detached.inner {
                    let p = (&**ch as *const crate::host::HostList).cast::<i8>();
                    for off in (0..HOST_PREFETCH).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(p.add(off));
                    }
                }
                if let Some((_, next)) = iter.peek()
                    && let Some(ref ns) = next._state
                {
                    let p = (&**ns as *const crate::draw::State).cast::<i8>();
                    for off in (0..STATE_PREFETCH_HEAD).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(p.add(off));
                    }
                }
            }
            detached.reclaim_split();
            let Detached { inner, _uploads, _state, split: _ } = detached;
            let mut host = match inner {
                DetachedHost::Ready(host) => host,
                DetachedHost::Barriers(pb) => {
                    if let Some(mut state) = _state {
                        state.clear_into(&mut reap);
                        let bytes = state.retained_bytes_cached();
                        states.push((state, bytes));
                    }
                    if !_uploads.is_empty() {
                        recycle_upload_blocks(_uploads, &mut dropped_uploads);
                    }
                    keep_pending_barriers(pb.pending);
                    continue;
                }
                DetachedHost::ResolvedBarriers(rb) => {
                    if let Some(mut state) = _state {
                        state.clear_into(&mut reap);
                        let bytes = state.retained_bytes_cached();
                        states.push((state, bytes));
                    }
                    if !_uploads.is_empty() {
                        recycle_upload_blocks(_uploads, &mut dropped_uploads);
                    }
                    keep_resolved_barriers(rb);
                    continue;
                }
                DetachedHost::Pending(_) => continue,
            };
            if let Some(mut state) = _state {
                let _z = larp_tracy::zone!("recycle: state.clear_into");
                let t = std::time::Instant::now();
                state.clear_into(&mut reap);
                clear_us = clear_us.saturating_add(t.elapsed().as_micros() as u64);
                let bytes = state.retained_bytes_cached();
                states.push((state, bytes));
            }
            if !_uploads.is_empty() {
                uploads_n += _uploads.len();
                recycle_upload_blocks(_uploads, &mut dropped_uploads);
            }
            // Stage 2 prefetch: bring `next.host` and `next._state` tail into L1/L2
            // while releasing `cur.host`.
            #[cfg(target_arch = "x86_64")]
            if let Some((_, next)) = iter.peek() {
                unsafe {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    const HOST_PREFETCH: usize = if std::mem::size_of::<crate::host::HostList>() < 1024 {
                        std::mem::size_of::<crate::host::HostList>()
                    } else {
                        1024
                    };
                    const STATE_PREFETCH_TAIL: usize = if std::mem::size_of::<crate::draw::State>() < 2048 {
                        std::mem::size_of::<crate::draw::State>()
                    } else {
                        2048
                    };
                    if let DetachedHost::Ready(ref nh) = next.inner {
                        let p = (&**nh as *const crate::host::HostList).cast::<i8>();
                        for off in (0..HOST_PREFETCH).step_by(64) {
                            _mm_prefetch::<_MM_HINT_T0>(p.add(off));
                        }
                    }
                    if STATE_PREFETCH_TAIL > 1536
                        && let Some(ref ns) = next._state
                    {
                        let p = (&**ns as *const crate::draw::State).cast::<i8>();
                        for off in (1536..STATE_PREFETCH_TAIL).step_by(64) {
                            _mm_prefetch::<_MM_HINT_T0>(p.add(off));
                        }
                    }
                }
            }
            let was_ran = if n_lists <= 64 {
                (ran_bits & (1u64 << i)) != 0
            } else {
                ran_vec.get(i).copied().unwrap_or(false)
            };
            if !was_ran {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsNotRun, 1);
                // W4A (`51-larp-battlemage 1615401`): an unrun closed host list
                // (e.g. dropped after a periodic/Battlemage cut or empty batch)
                // is already idle on the GPU — release and recycle into `IDLE`
                // instead of dropping and churning fresh D3D12 command lists.
            }
            let kind = host.alloc_kind();
            if projected[kind] >= idle_most(kind).0 {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HostListsOver, 1);
                dropped_hosts.push(Idle(host, 0));
                continue;
            }
            {
                let _z = larp_tracy::zone!("recycle: release_owned");
                let id = next_list_id;
                next_list_id += 1;
                if !host.released() {
                    if host.tail_copy_pending() {
                        // BNT-219: defer pending TailQueue::done fence waits past Pass 1
                        // so non-waiting lists refill IDLE pools without head-of-line stalling.
                        // Reserve its projected IDLE slot now so Pass 1 does not over-admit.
                        projected[kind] += 1;
                        deferred_tail.push((kind, id, host));
                        continue;
                    }
                    let t = std::time::Instant::now();
                    let tw = host.release_owned_with_id(id, &mut reap);
                    tail_wait_us = tail_wait_us.saturating_add(tw);
                    release_us =
                        release_us.saturating_add((t.elapsed().as_micros() as u64).saturating_sub(tw));
                }
            }
            let bytes = host.idle_bytes();
            to_idle[kind].push(Idle(host, bytes));
            projected[kind] += 1;
        }
    }
    let t_flush = std::time::Instant::now();
    {
        let _z = larp_tracy::zone!("recycle: flush_recycled");
        reap.flush_recycled();
    }
    let flush_us = t_flush.elapsed().as_micros() as u64;
    let t_states = std::time::Instant::now();
    let states_n = states.len();
    if !states.is_empty() {
        let _z = larp_tracy::zone!("recycle: keep_spare_states");
        keep_spare_states(states);
    }
    let states_us = t_states.elapsed().as_micros() as u64;
    let t_idle = std::time::Instant::now();
    {
        let _z = larp_tracy::zone!("recycle: push_idle_batch");
        for (kind, hosts) in to_idle.into_iter().enumerate() {
            if hosts.is_empty() {
                continue;
            }
            let before = dropped_hosts.len();
            push_idle_distributed(kind, hosts, &mut dropped_hosts);
            #[cfg(feature = "diagnostics")]
            {
                let over = dropped_hosts.len() - before;
                if over > 0 {
                    crate::copystat::add(crate::copystat::C::HostListsOver, over as u64);
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = before;
        }
    }
    let idle_us = t_idle.elapsed().as_micros() as u64;
    // BNT-219 Pass 2: now that non-waiting lists are already published back to IDLE,
    // wait on any lists still awaiting TailQueue::done and recycle them safely.
    if !deferred_tail.is_empty() {
        let mut tail_idle: [Vec<Idle>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut tail_reap = crate::host::DeferredReap::default();
        for (kind, id, mut host) in deferred_tail {
            let t = std::time::Instant::now();
            let tw = host.release_owned_with_id(id, &mut tail_reap);
            tail_wait_us = tail_wait_us.saturating_add(tw);
            release_us =
                release_us.saturating_add((t.elapsed().as_micros() as u64).saturating_sub(tw));
            let bytes = host.idle_bytes();
            tail_idle[kind].push(Idle(host, bytes));
        }
        tail_reap.flush_recycled();
        for (kind, hosts) in tail_idle.into_iter().enumerate() {
            if !hosts.is_empty() {
                push_idle_distributed(kind, hosts, &mut dropped_hosts);
            }
        }
        if !tail_reap.is_empty() {
            let upload_bytes = tail_reap.upload_bytes();
            crate::host::reap_now(upload_bytes, (tail_reap, Vec::<Idle>::new(), Vec::<Vec<u8>>::new()));
        }
    }
    let t_reap = std::time::Instant::now();
    let dropped_n = dropped_hosts.len();
    if !reap.is_empty() || !dropped_hosts.is_empty() || !dropped_uploads.is_empty() {
        let _z = larp_tracy::zone!("recycle: reap_now");
        let upload_bytes = reap.upload_bytes();
        crate::host::reap_now(upload_bytes, (reap, dropped_hosts, dropped_uploads));
    }
    let reap_us = t_reap.elapsed().as_micros() as u64;
    let rb_us = rb_start.elapsed().as_micros() as u64;
    if rb_us >= 8_000 {
        tracing::warn!(
            total_ms = format_args!("{:.2}", rb_us as f64 / 1000.0),
            lists_n = total_lists,
            states_n,
            uploads_n,
            dropped_n,
            clear_ms = format_args!("{:.2}", clear_us as f64 / 1000.0),
            release_ms = format_args!("{:.2}", release_us as f64 / 1000.0),
            tail_wait_ms = format_args!("{:.2}", tail_wait_us as f64 / 1000.0),
            flush_ms = format_args!("{:.2}", flush_us as f64 / 1000.0),
            states_ms = format_args!("{:.2}", states_us as f64 / 1000.0),
            idle_ms = format_args!("{:.2}", idle_us as f64 / 1000.0),
            reap_ms = format_args!("{:.2}", reap_us as f64 / 1000.0),
            "land: slow list::recycle_batch (>8 ms) sub-phase breakdown"
        );
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are given back
/// (their allocators with them) and kept for [`fresh_list`] and
/// [`spare_list`].
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if lists.is_empty() {
        return;
    }
    recycle_batch(vec![(lists, ran.to_vec())]);
}

/// A wait for a memory value recorded into list `this`: the list is cut
/// there (`crate::queue`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
///
/// The host list after a wait begins with no barrier: what another queue
/// wrote before the value, ordered on the console by the signal and the
/// wait alone, ran in an earlier `ExecuteCommandLists` call, whose
/// completion orders it (`crate::barriers`, the module header).
///
/// A bottom-of-pipe value write that a queue may wait for ends its host
/// list too ([`end_at_write`]), so that a waiter goes behind what was
/// recorded before the write and nothing after it.
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        waited_at(&wait, 0);
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    waited_at(&wait, list.kind);
    if list.split_active {
        if let Some(enc) = list.encoder.as_deref_mut() {
            if let Some(handle) = enc.seal_remaining() {
                let waits = std::mem::take(&mut list.gate);
                list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
                list.has_pending_chunks = true;
            }
            // Hard synchronization cut: prevent worker-side chunk coalescing
            // from merging post-`ValueWait` ops into a pre-wait `HostList`.
            enc.break_coalesce_chain();
        }
        list.gate.push(wait);
        return;
    }
    flush_pending_mdei(list);
    // Preserve barrier-before-wait ordering if deferred barriers were recorded on this list.
    if list.host.is_none() && has_pending_barriers(list) {
        materialize_host_mut(list);
    }
    // A wait before any GPU command in this part (lazy host open or deferred
    // `end_at_write`) needs no host list: attach directly to `list.gate`.
    let Some(current) = list.host.as_ref() else {
        list.gate.push(wait);
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list(current.alloc_kind()) else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("command lists: no host list for the part after a wait; the wait moves to the part's start (said once)"));
        list.gate.push(wait);
        return;
    };
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(parts = list.earlier.len() + 2, "command lists: a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state.borrow_mut().replay(host);
        crate::query::take_over(host, open);
    }
}

/// Work of another API's that has to run on the queue between two places of
/// list `this` (`crate::nr`): finalizes any Phase 19B parallel-encoded split
/// chunks and pending MDEI draws first, then cuts the recording here so `job`
/// runs on the host queue right after the first half (`crate::host`).
pub(crate) fn cut_for_queue(this: This, job: crate::host::QueueJob) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    exit_split_mode(list);
    resolve_pending_parts(list);
    flush_pending_mdei(list);
    if list.host.is_none() && has_pending_work(list) {
        materialize_host_mut(list);
    }
    let Some(current) = list.host.as_ref() else {
        return false;
    };
    let Some(fresh) = fresh_list(current.alloc_kind()) else {
        return false;
    };
    let open = crate::query::hand_over(current);
    current.set_queue_job(job);
    current.close();
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
    }
    if let Some(host) = list.host.as_ref() {
        list.state.borrow_mut().replay(host);
        crate::query::take_over(host, open);
    }
    true
}

/// The memory value waits have named, as the 8-byte words they read: a
/// bottom-of-pipe value write into one of them ends its host list
/// ([`end_at_write`]). The title waits for values in slots it keeps for
/// the purpose and writes them every frame (its cross-queue fences), so a
/// slot is named by the first frame's waits; a write into a slot no wait
/// has named yet counts when its flight has run, later than its place,
/// never earlier.
/// Default ON (`LARP_SCOPED_WRITE_CUT=0` disables): only split a command list
/// at a bottom-of-pipe `WriteValue` when a *different* host queue class
/// (graphics vs compute) has waited on that word. Same-queue waits are already
/// ordered by FIFO execution on that queue, avoiding unnecessary list splits.
#[inline]
fn scoped_write_cut_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_SCOPED_WRITE_CUT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "command lists: cross-queue scoped WriteValue cuts (LARP_SCOPED_WRITE_CUT)");
        on
    })
}

/// Queue-class bitmask for [`WAITED`]: bit 0 = graphics/direct, bit 1 = compute.
#[inline]
fn queue_kind_bit(kind: u32) -> u8 {
    if crate::queues::for_kind(kind) == crate::queues::COMPUTE { 2 } else { 1 }
}

/// Lock-free open-addressed table of 8-byte aligned memory words named by title
/// `ValueWait`s (`WAITED`, Wave B.3 / Wall V2-9), backed by an overflow `RwLock`
/// map if more than 512 unique words are ever registered. Eliminates the global
/// `WAITED` mutex on every bottom-of-pipe `WriteValue` call!
const WAITED_SLOTS: usize = 512;
const WAITED_MASK: usize = WAITED_SLOTS - 1;
static WAITED_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WAITED_KEYS: [std::sync::atomic::AtomicU64; WAITED_SLOTS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; WAITED_SLOTS];
static WAITED_BITS: [std::sync::atomic::AtomicU8; WAITED_SLOTS] =
    [const { std::sync::atomic::AtomicU8::new(0) }; WAITED_SLOTS];
static WAITED_OVERFLOW_NONEMPTY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WAITED_OVERFLOW: std::sync::RwLock<Option<crate::host::FastMap<u64, u8>>> = std::sync::RwLock::new(None);

#[inline(always)]
fn waited_hash(word: u64) -> usize {
    (word.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize & WAITED_MASK
}

#[inline]
fn waited_insert_word(word: u64, bit: u8) {
    // 8-byte aligned words always have bit 0 == 0; store `word | 1` so 0 stays empty sentinel.
    let key = word | 1;
    let start = waited_hash(word);
    for probe in 0..WAITED_SLOTS {
        let idx = (start + probe) & WAITED_MASK;
        let cur = WAITED_KEYS[idx].load(std::sync::atomic::Ordering::Acquire);
        if cur == key {
            WAITED_BITS[idx].fetch_or(bit, std::sync::atomic::Ordering::Release);
            WAITED_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
            return;
        }
        if cur == 0 {
            match WAITED_KEYS[idx].compare_exchange(
                0,
                key,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            ) {
                Ok(_) => {
                    WAITED_BITS[idx].fetch_or(bit, std::sync::atomic::Ordering::Release);
                    WAITED_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
                    return;
                }
                Err(existing) if existing == key => {
                    WAITED_BITS[idx].fetch_or(bit, std::sync::atomic::Ordering::Release);
                    WAITED_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
                    return;
                }
                Err(_) => {}
            }
        }
    }
    let mut ov = WAITED_OVERFLOW.write().unwrap_or_else(|e| e.into_inner());
    *ov.get_or_insert_with(Default::default).entry(word).or_insert(0) |= bit;
    WAITED_OVERFLOW_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
    WAITED_NONEMPTY.store(true, std::sync::atomic::Ordering::Release);
}

#[inline]
fn waited_lookup_word(word: u64) -> u8 {
    let key = word | 1;
    let start = waited_hash(word);
    for probe in 0..WAITED_SLOTS {
        let idx = (start + probe) & WAITED_MASK;
        let cur = WAITED_KEYS[idx].load(std::sync::atomic::Ordering::Acquire);
        if cur == key {
            return WAITED_BITS[idx].load(std::sync::atomic::Ordering::Acquire);
        }
        if cur == 0 {
            return 0;
        }
    }
    if WAITED_OVERFLOW_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        let ov = WAITED_OVERFLOW.read().unwrap_or_else(|e| e.into_inner());
        ov.as_ref().and_then(|m| m.get(&word).copied()).unwrap_or(0)
    } else {
        0
    }
}

/// Notes the memory `wait` reads ([`WAITED_KEYS`]) along with the waiting list's queue class.
fn waited_at(wait: &ValueWait, waiter_kind: u32) {
    let (address, bytes) = wait.place();
    if address == 0 {
        return;
    }
    let bit = queue_kind_bit(waiter_kind);
    for word in (address as u64 & !7..address as u64 + bytes as u64).step_by(8) {
        waited_insert_word(word, bit);
    }
}

/// Whether a value wait has named any of the `bytes` at `address`
/// ([`WAITED_KEYS`]), requiring a mid-list cut for a writer of `writer_kind`.
fn waited(address: u64, bytes: usize, writer_kind: u32) -> bool {
    if !WAITED_NONEMPTY.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let scoped = scoped_write_cut_enabled();
    let other_mask = !queue_kind_bit(writer_kind);
    (address & !7..address + bytes as u64).step_by(8).any(|word| {
        let mask = waited_lookup_word(word);
        if scoped { (mask & other_mask) != 0 } else { mask != 0 }
    })
}

/// A bottom-of-pipe value write into memory a value wait has named
/// ([`WAITED`]), recorded into list `this`: on the console it is made when
/// the work recorded before it in the queue has run, and a queue waiting
/// for it goes on from there, while the work recorded after it runs on.
/// So the host list so far takes the write as its last thing, is closed
/// and kept as a part of its own ([`Part`], with no wait before the part
/// after it), and the title's calls record into a new host list from here
/// on, which takes what the title set so far, as at a wait ([`cut`]). The
/// submission sends the lists in groups, a fence signal behind each list
/// that ends at such a write (`crate::host::Host::submit`), and a queue
/// waiting for the value goes behind that signal.
///
/// With nothing recorded since a part that ended at a write, and no wait
/// between, the write joins that part: nothing lies between the two
/// places. Without a new host list the write stays in the host list it was
/// recorded in and counts when that one has run (said once, counted).
fn end_at_write(this: This, address: u64, what: Written, bytes: usize) {
    use crate::queues::{WRITE_ENDED, WRITE_JOINED, WRITE_NO_LIST, write};
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    exit_split_mode(list);
    flush_pending_mdei(list);
    // Join consecutive bottom-of-pipe writes onto the preceding `ends_at_write`
    // part without materializing an empty intermediate HostList.
    if list.gate.is_empty()
        && list.host.as_ref().is_none_or(|h| h.untouched())
        && !has_pending_work(list)
        && let Some(last) = list.earlier.last()
        && let Some(last_host) = last.ready_host()
        && last_host.ends_at_write()
    {
        defer_write_on(last_host, address, what, bytes);
        write(WRITE_JOINED);
        return;
    }
    let Some(current) = ensure_host_mut(list) else {
        return;
    };
    defer_write_on(current, address, what, bytes);
    // The title's queries open here go on in the next part.
    let open = crate::query::hand_over(current);
    // When `defer_list_open` is active and no queries are open across the cut,
    // close `current` into `list.earlier` and leave `list.host = None` with
    // `needs_replay = true` so trailing `WriteValue` + `Close()` avoids opening,
    // replaying, closing, and recycling an empty HostList (~28-39/frame).
    if defer_list_open() && open.is_empty() {
        current.end_at_write();
        current.close();
        static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            tracing::debug!(
                parts = list.earlier.len() + 1,
                address = format_args!("{address:#x}"),
                "command lists: a host list ends at a bottom-of-pipe write (deferred next part)"
            );
        }
        if let Some(done) = list.host.take() {
            let waits = std::mem::take(&mut list.gate);
            list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
        }
        list.needs_replay = true;
        write(WRITE_ENDED);
        return;
    }
    let Some(fresh) = fresh_list(current.alloc_kind()) else {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "command lists: no host list for the part after a bottom-of-pipe write; it counts when its list has run \
                 (said once)"
            )
        });
        write(WRITE_NO_LIST);
        return;
    };
    current.end_at_write();
    current.close();
    static ENDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if ENDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::debug!(
            parts = list.earlier.len() + 2,
            address = format_args!("{address:#x}"),
            "command lists: a host list ends at a bottom-of-pipe write a queue may wait for"
        );
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: PartHost::Ready(done, None) });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state.borrow_mut().replay(host);
        crate::query::take_over(host, open);
    }
    write(WRITE_ENDED);
}

/// Whether title list `list` recorded a wait for a memory value: then a
/// submission gives it to its queue part by part ([`detach_parts`]).
fn waits_in(list: &List) -> bool {
    !list.gate.is_empty() || list.earlier.iter().any(|p| !p.waits.is_empty())
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists, closed and submitted: nothing records
    // into it.
    waits_in(unsafe { &*this.cast::<List>() })
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

#[inline]
fn flush_carry_writes_onto(host: &crate::host::HostList, carry: &mut Vec<(u64, Written, u8)>) {
    for (address, what, bytes) in carry.drain(..) {
        defer_write_on(host, address, what, usize::from(bytes));
    }
}

/// Fail-closed fallback: materializes at most ONE closed `HostList` to carry
/// any trailing deferred `pending_writes` when a submission (or wait-delimited
/// group) has no eligible non-`ends_at_write` `Ready` host.
#[cold]
fn flush_carry_writes_fallback(
    carry: &mut Vec<(u64, Written, u8)>,
    carry_kind: u32,
    taken: &mut Vec<Detached>,
    order: &mut Vec<usize>,
) {
    if carry.is_empty() {
        return;
    }
    if let Some(fresh) = fresh_list(crate::queues::title_allocator_kind(carry_kind)) {
        flush_carry_writes_onto(&fresh, carry);
        fresh.close_title();
        let place = taken.len();
        taken.push(Detached::ready(fresh, Vec::new(), None));
        order.push(place);
    } else {
        for (address, what, bytes) in carry.drain(..) {
            what.write(address as *mut u8, usize::from(bytes));
        }
    }
}

#[inline]
fn attach_or_carry_writes(
    mut pending: Vec<(u64, Written, u8)>,
    list_kind: u32,
    taken: &[Detached],
    last_open_ready: Option<usize>,
    carry: &mut Vec<(u64, Written, u8)>,
    carry_kind: &mut u32,
) {
    if pending.is_empty() {
        return;
    }
    if let Some(idx) = last_open_ready
        && let Some(DetachedHost::Ready(h)) = taken.get(idx).map(|d| &d.inner)
    {
        flush_carry_writes_onto(h, &mut pending);
    } else {
        carry.extend(pending);
        *carry_kind = list_kind;
    }
}

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a closed host list for its next reset, as
/// [`detach`] does. What comes back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has no wait and its host lists are in the entry being filled;
/// otherwise the second naming is dropped (logged once).
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    // The lists taken: where its host lists are (entry, places), or none
    // for a list with a wait.
    let mut seen = crate::host::FastMap::<This, Option<(usize, Vec<usize>)>>::default();
    let mut carry_writes: Vec<(u64, Written, u8)> = Vec::new();
    let mut carry_kind: u32 = 0;
    let mut last_open_ready: Option<usize> = None;
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(at) = seen.get(&this) {
            match at {
                Some((entry, places)) if entry + 1 == parts.len() => parts[*entry].2.extend_from_slice(places),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            "command lists: a list named twice by a submission that waits for memory values runs once \
                             (said once)"
                        )
                    });
                }
            }
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        // Wall V2-8: defer `PartHost::Pending(ChunkHandle)` resolution onto
        // `larp-submit` (`resolve_detached`) identically to `detach()`, only
        // blocking here if there is no ready host anywhere to anchor `taking()`.
        if list.has_pending_chunks
            && list.earlier.first().and_then(Part::ready_host).is_none()
            && list.host.is_none()
        {
            resolve_pending_parts(list);
        }
        if list.host.is_none() && !list.earlier.is_empty() && has_pending_barriers(list) {
            materialize_closed_pending(list);
        }
        if list.host.is_none() && list.earlier.is_empty() {
            let list_pending_writes = std::mem::take(&mut list.pending_writes);
            if !has_pending_barriers(list) && list_pending_writes.is_empty() {
                continue;
            }
            if has_pending_barriers(list) {
                if list.syncs.load(std::sync::atomic::Ordering::Relaxed) == 0 && defer_list_open() {
                    if let Some(pending) = list.pending_barriers.take() {
                        let again = list.taken.swap(true, std::sync::atomic::Ordering::Relaxed);
                        if !again {
                            list.worked.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let gate = std::mem::take(&mut list.gate);
                        let uploads = if list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
                            && list.has_uploads.swap(false, std::sync::atomic::Ordering::Relaxed)
                        {
                            std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()))
                        } else {
                            Vec::new()
                        };
                        let state = if list.state.is_dirty() {
                            Some(list.state.replace(spare_state()))
                        } else {
                            None
                        };
                        let single = gate.is_empty();
                        if !gate.is_empty() {
                            if !carry_writes.is_empty() {
                                let (_, prev_taken, prev_order) = parts.last_mut().unwrap();
                                flush_carry_writes_fallback(
                                    &mut carry_writes,
                                    carry_kind,
                                    prev_taken,
                                    prev_order,
                                );
                            }
                            parts.push((gate, Vec::new(), Vec::new()));
                            last_open_ready = None;
                        }
                        let entry = parts.len() - 1;
                        let (_, taken, order) = &mut parts[entry];
                        let place = taken.len();
                        order.push(place);
                        taken.push(Detached::barriers(pending, uploads, state));
                        attach_or_carry_writes(
                            list_pending_writes,
                            list.kind,
                            taken,
                            last_open_ready,
                            &mut carry_writes,
                            &mut carry_kind,
                        );
                        seen.insert(this, single.then(|| (entry, vec![place])));
                        continue;
                    }
                }
                list.pending_writes = list_pending_writes;
                materialize_closed_pending(list);
                if list.host.is_none() {
                    continue;
                }
            } else {
                // Pure write-only list: coalesce writes onto an eligible `Ready` host
                // in the current wait-delimited entry (or 1 shared fallback host).
                let again = list.taken.swap(true, std::sync::atomic::Ordering::Relaxed);
                if !again {
                    list.worked.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                let gate = std::mem::take(&mut list.gate);
                if !gate.is_empty() {
                    if !carry_writes.is_empty() {
                        let (_, prev_taken, prev_order) = parts.last_mut().unwrap();
                        flush_carry_writes_fallback(
                            &mut carry_writes,
                            carry_kind,
                            prev_taken,
                            prev_order,
                        );
                    }
                    parts.push((gate, Vec::new(), Vec::new()));
                    last_open_ready = None;
                }
                let (_, taken, _) = parts.last().unwrap();
                attach_or_carry_writes(
                    list_pending_writes,
                    list.kind,
                    taken,
                    last_open_ready,
                    &mut carry_writes,
                    &mut carry_kind,
                );
                seen.insert(this, None);
                continue;
            }
        }
        let list_pending_writes = if list.host.is_none() {
            std::mem::take(&mut list.pending_writes)
        } else {
            Vec::new()
        };
        list.needs_replay = false;
        let need_spare = !defer_list_open() || list.syncs.load(std::sync::atomic::Ordering::Relaxed) > 0;
        let host: Option<Box<crate::host::HostList>> = if list.host.is_some() {
            if need_spare {
                let Some(fresh) = spare_list(crate::queues::title_allocator_kind(list.kind)) else {
                    continue;
                };
                list.host.replace(fresh)
            } else {
                list.host.take()
            }
        } else {
            if need_spare
                && let Some(fresh) = spare_list(crate::queues::title_allocator_kind(list.kind))
            {
                list.host = Some(fresh);
            }
            // Rare edge case: a trailing `ValueWait` recorded after a deferred `end_at_write`
            // with no commands after it still needs a host placeholder to carry `list.gate`.
            if !list.gate.is_empty() {
                spare_list(crate::queues::title_allocator_kind(list.kind))
            } else {
                None
            }
        };
        let Some(first_host) = list
            .earlier
            .iter()
            .find_map(Part::ready_host)
            .or(host.as_deref())
        else {
            continue;
        };
        taking(list, first_host);
        let earlier = std::mem::take(&mut list.earlier);
        list.has_pending_chunks = false;
        let gate = std::mem::take(&mut list.gate);
        let uploads = if list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
            && list.has_uploads.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            Vec::new()
        };
        let state = if list.state.is_dirty() {
            Some(list.state.replace(spare_state()))
        } else {
            None
        };
        let single = gate.is_empty() && earlier.iter().all(|part| part.waits.is_empty());
        let mut last_ready_no_state: Option<usize> = None;
        let mut pieces: Vec<(Vec<ValueWait>, Detached)> = Vec::with_capacity(earlier.len() + 1);
        let mut carried_waits: Vec<ValueWait> = Vec::new();
        for part in earlier {
            let mut waits = if carried_waits.is_empty() {
                part.waits
            } else {
                let mut merged = std::mem::take(&mut carried_waits);
                merged.extend(part.waits);
                merged
            };
            match part.host {
                PartHost::Ready(h, chunk_state) => {
                    if chunk_state.is_none() {
                        last_ready_no_state = Some(pieces.len());
                    }
                    pieces.push((
                        waits,
                        Detached::ready(h, Vec::new(), chunk_state),
                    ));
                }
                PartHost::Pending(handle) => match handle.try_take() {
                    Ok(Some(encoded)) => {
                        let count = encoded.hosts.len();
                        if count == 0 {
                            let mut st = encoded.state;
                            st.clear();
                            keep_spare_state(st);
                            carried_waits.extend(waits);
                        } else {
                            let mut st = Some(encoded.state);
                            for (idx, h) in encoded.hosts.into_iter().enumerate() {
                                let part_state = if idx + 1 == count { st.take() } else { None };
                                if part_state.is_none() {
                                    last_ready_no_state = Some(pieces.len());
                                }
                                let part_waits = if idx == 0 { std::mem::take(&mut waits) } else { Vec::new() };
                                pieces.push((part_waits, Detached::ready(h, Vec::new(), part_state)));
                            }
                        }
                    }
                    Ok(None) => {
                        carried_waits.extend(waits);
                    }
                    Err(still_pending) => {
                        pieces.push((waits, Detached::pending(still_pending)));
                    }
                },
            }
        }
        let gate = if carried_waits.is_empty() {
            gate
        } else {
            carried_waits.extend(gate);
            carried_waits
        };
        let return_state = |st: Option<Box<crate::draw::State>>| {
            if let Some(mut st) = st {
                st.clear();
                keep_spare_state(st);
            }
        };
        if let Some(host) = host {
            pieces.push((gate, Detached::ready(host, uploads, state)));
        } else if !gate.is_empty() {
            // Preserve any carried wait if there was no trailing host list.
            if let Some(placeholder) = spare_list(crate::queues::title_allocator_kind(list.kind)) {
                pieces.push((gate, Detached::ready(placeholder, uploads, state)));
            } else {
                return_state(state);
            }
        } else if let Some(idx) = last_ready_no_state {
            pieces[idx].1._uploads = uploads;
            pieces[idx].1._state = state;
        } else if let Some((_, last)) = pieces.last_mut() {
            last._uploads = uploads;
            return_state(state);
        } else {
            return_state(state);
        }
        // A leading wait does not divide the recording, and cuts at writes
        // without intervening waits travel in one submission. When an internal
        // wait separates pieces into distinct submissions, share ownership of
        // the recording's draw state and upload buffers across every group so
        // abandoning a waiting tail cannot free slots or uploads still read by
        // an earlier part (`W8A-14`).
        if pieces.len() > 1 && pieces[1..].iter().any(|(w, _)| !w.is_empty()) {
            let mut shared_state = None;
            let mut shared_uploads = Vec::new();
            for (_, detached) in &mut pieces {
                if shared_state.is_none() && detached._state.is_some() {
                    shared_state = detached._state.take();
                }
                if !detached._uploads.is_empty() {
                    if shared_uploads.is_empty() {
                        shared_uploads = std::mem::take(&mut detached._uploads);
                    } else {
                        shared_uploads.append(&mut detached._uploads);
                    }
                }
            }
            if shared_state.is_some() || !shared_uploads.is_empty() {
                let split = std::sync::Arc::new(SplitRecording {
                    state: shared_state,
                    uploads: shared_uploads,
                });
                pieces[0].1.split = Some(split.clone());
                for (waits, detached) in &mut pieces[1..] {
                    if !waits.is_empty() {
                        detached.split = Some(split.clone());
                    }
                }
            }
        }
        let mut places = Vec::new();
        for (waits, detached) in pieces {
            if !waits.is_empty() {
                if !carry_writes.is_empty() {
                    let (_, prev_taken, prev_order) = parts.last_mut().unwrap();
                    flush_carry_writes_fallback(
                        &mut carry_writes,
                        carry_kind,
                        prev_taken,
                        prev_order,
                    );
                }
                parts.push((waits, Vec::new(), Vec::new()));
                last_open_ready = None;
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            if let DetachedHost::Ready(ref h) = taken[place].inner {
                if !h.ends_at_write() && !h.released() {
                    if !carry_writes.is_empty() {
                        flush_carry_writes_onto(h, &mut carry_writes);
                    }
                    last_open_ready = Some(place);
                } else if h.ends_at_write() {
                    last_open_ready = None;
                }
            }
            places.push(place);
        }
        if !list_pending_writes.is_empty() {
            let (_, taken, _) = parts.last().unwrap();
            attach_or_carry_writes(
                list_pending_writes,
                list.kind,
                taken,
                last_open_ready,
                &mut carry_writes,
                &mut carry_kind,
            );
        }
        seen.insert(this, single.then(|| (parts.len() - 1, places)));
    }
    if !carry_writes.is_empty() {
        let (_, taken, order) = parts.last_mut().unwrap();
        flush_carry_writes_fallback(&mut carry_writes, carry_kind, taken, order);
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// A submission takes `host`, the first host list of title list `list`:
/// it is told what the title's list holds that the host lists do not show
/// ([`crate::host::Repeat`]). A list submitted again with no reset since
/// (the title's setup lists, recorded once) has a host side given back by
/// then, holding nothing (it is not run): what its first submission ran is
/// not run again, but its pipeline syncs are ([`crate::host::Host`]'s
/// submission).
fn taking(list: &List, host: &crate::host::HostList) {
    use std::sync::atomic::Ordering::Relaxed;
    let again = list.taken.swap(true, Relaxed);
    if !again {
        list.worked.store(!host.untouched(), Relaxed);
    }
    host.mark(crate::host::Repeat {
        syncs: list.syncs.load(Relaxed) > 0,
        again,
        worked: again && list.worked.load(Relaxed),
    });
}

/// Takes the host sides of submitted lists without waits for memory values
/// (each once, however often the submission names it) and leaves each list
/// a closed host list for its next reset ([`spare_list`]): what was taken,
/// and which of them run in what order. A list cut at its bottom-of-pipe
/// writes ([`end_at_write`]) gives its parts in order, its upload memory and
/// draw state going with the last.
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<Detached> = Vec::with_capacity(lists.len());
    // Skip `FastMap` heap allocation on single-list submissions (`lists.len() <= 1`).
    let mut seen = (lists.len() > 1)
        .then(crate::host::FastMap::<This, std::ops::Range<usize>>::default);
    let mut order = Vec::with_capacity(lists.len());
    let mut carry_writes: Vec<(u64, Written, u8)> = Vec::new();
    let mut carry_kind: u32 = 0;
    let mut last_open_ready: Option<usize> = None;
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(ref map) = seen
            && let Some(places) = map.get(&this)
        {
            order.extend(places.clone());
            continue;
        }
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.has_pending_chunks
            && list.earlier.first().and_then(Part::ready_host).is_none()
            && list.host.is_none()
        {
            resolve_pending_parts(list);
        }
        if list.host.is_none() && !list.earlier.is_empty() && has_pending_barriers(list) {
            materialize_closed_pending(list);
        }
        if list.host.is_none() && list.earlier.is_empty() {
            let list_pending_writes = std::mem::take(&mut list.pending_writes);
            if !has_pending_barriers(list) && list_pending_writes.is_empty() {
                continue;
            }
            if has_pending_barriers(list) {
                if list.syncs.load(std::sync::atomic::Ordering::Relaxed) == 0 && defer_list_open() {
                    if let Some(pending) = list.pending_barriers.take() {
                        let again = list.taken.swap(true, std::sync::atomic::Ordering::Relaxed);
                        if !again {
                            list.worked.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        let uploads = if list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
                            && list.has_uploads.swap(false, std::sync::atomic::Ordering::Relaxed)
                        {
                            std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()))
                        } else {
                            Vec::new()
                        };
                        let state = if list.state.is_dirty() {
                            Some(list.state.replace(spare_state()))
                        } else {
                            None
                        };
                        let start = taken.len();
                        taken.push(Detached::barriers(pending, uploads, state));
                        attach_or_carry_writes(
                            list_pending_writes,
                            list.kind,
                            &taken,
                            last_open_ready,
                            &mut carry_writes,
                            &mut carry_kind,
                        );
                        let places = start..taken.len();
                        order.extend(places.clone());
                        if let Some(ref mut map) = seen {
                            map.insert(this, places);
                        }
                        continue;
                    }
                }
                list.pending_writes = list_pending_writes;
                materialize_closed_pending(list);
                if list.host.is_none() {
                    continue;
                }
            } else {
                // Pure write-only list: coalesce writes onto an eligible `Ready` host
                // (or 1 shared fallback host at the end of `detach`).
                let again = list.taken.swap(true, std::sync::atomic::Ordering::Relaxed);
                if !again {
                    list.worked.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                attach_or_carry_writes(
                    list_pending_writes,
                    list.kind,
                    &taken,
                    last_open_ready,
                    &mut carry_writes,
                    &mut carry_kind,
                );
                if let Some(ref mut map) = seen {
                    map.insert(this, 0..0);
                }
                continue;
            }
        }
        let list_pending_writes = if list.host.is_none() {
            std::mem::take(&mut list.pending_writes)
        } else {
            Vec::new()
        };
        list.needs_replay = false;
        let need_spare = !defer_list_open() || list.syncs.load(std::sync::atomic::Ordering::Relaxed) > 0;
        let host: Option<Box<crate::host::HostList>> = if list.host.is_some() {
            if need_spare {
                let Some(fresh) = spare_list(crate::queues::title_allocator_kind(list.kind)) else {
                    continue;
                };
                list.host.replace(fresh)
            } else {
                list.host.take()
            }
        } else {
            if need_spare
                && let Some(fresh) = spare_list(crate::queues::title_allocator_kind(list.kind))
            {
                list.host = Some(fresh);
            }
            None
        };
        let Some(first_host) = list.earlier.first().and_then(Part::ready_host).or(host.as_deref()) else {
            continue;
        };
        taking(list, first_host);
        let earlier = std::mem::take(&mut list.earlier);
        list.has_pending_chunks = false;
        let uploads = if list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
            && list.has_uploads.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            Vec::new()
        };
        let state = if list.state.is_dirty() {
            Some(list.state.replace(spare_state()))
        } else {
            None
        };
        let start = taken.len();
        let mut last_ready_no_state: Option<usize> = None;
        for part in earlier {
            match part.host {
                PartHost::Ready(h, chunk_state) => {
                    if chunk_state.is_none() {
                        last_ready_no_state = Some(taken.len());
                    }
                    taken.push(Detached::ready(h, Vec::new(), chunk_state));
                }
                PartHost::Pending(handle) => match handle.try_take() {
                    Ok(Some(encoded)) => {
                        let count = encoded.hosts.len();
                        if count == 0 {
                            let mut st = encoded.state;
                            st.clear();
                            keep_spare_state(st);
                        } else {
                            let mut st = Some(encoded.state);
                            for (idx, h) in encoded.hosts.into_iter().enumerate() {
                                let part_state = if idx + 1 == count { st.take() } else { None };
                                if part_state.is_none() {
                                    last_ready_no_state = Some(taken.len());
                                }
                                taken.push(Detached::ready(h, Vec::new(), part_state));
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(still_pending) => {
                        taken.push(Detached::pending(still_pending));
                    }
                },
            }
        }
        let return_state = |st: Option<Box<crate::draw::State>>| {
            if let Some(mut st) = st {
                st.clear();
                keep_spare_state(st);
            }
        };
        if let Some(host) = host {
            taken.push(Detached::ready(host, uploads, state));
        } else if let Some(idx) = last_ready_no_state {
            taken[idx]._uploads = uploads;
            taken[idx]._state = state;
        } else if let Some(last) = taken.last_mut() {
            last._uploads = uploads;
            return_state(state);
        } else {
            return_state(state);
        }
        for idx in start..taken.len() {
            if let DetachedHost::Ready(ref h) = taken[idx].inner {
                if !h.ends_at_write() && !h.released() {
                    if !carry_writes.is_empty() {
                        flush_carry_writes_onto(h, &mut carry_writes);
                    }
                    last_open_ready = Some(idx);
                } else if h.ends_at_write() {
                    last_open_ready = None;
                }
            }
        }
        attach_or_carry_writes(
            list_pending_writes,
            list.kind,
            &taken,
            last_open_ready,
            &mut carry_writes,
            &mut carry_kind,
        );
        let places = start..taken.len();
        order.extend(places.clone());
        if let Some(ref mut map) = seen {
            map.insert(this, places);
        }
    }
    if !carry_writes.is_empty() {
        flush_carry_writes_fallback(&mut carry_writes, carry_kind, &mut taken, &mut order);
    }
    (taken, order)
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command lists: console command list made");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command lists: made");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        has_uploads: std::sync::atomic::AtomicBool::new(false),
        // Lazily materialized on first Reset or recording command so title list
        // pools that close unused lists without ever resetting them consume zero
        // D3D12 command lists (~150-200 MB driver private RAM saved).
        host: None,
        state: {
            let mut state = Box::new(crate::draw::State::default());
            let dirty = !pipeline.is_null();
            if dirty {
                state.reset(pipeline);
            }
            StateCell::new(state, dirty)
        },
        earlier: Vec::new(),
        gate: Vec::new(),
        taken: std::sync::atomic::AtomicBool::new(false),
        worked: std::sync::atomic::AtomicBool::new(false),
        syncs: std::sync::atomic::AtomicU32::new(0),
        needs_replay: false,
        draw_ops: 0,
        split_active: false,
        has_pending_chunks: false,
        encoder: None,
        pending_barriers: None,
        pending_writes: Vec::new(),
    });
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _zone = larp_tracy::zone!("list: close");
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.split_active {
            if let Some(enc) = list.encoder.as_deref_mut()
                && let Some(handle) = enc.seal_remaining()
            {
                let waits = std::mem::take(&mut list.gate);
                list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
                list.has_pending_chunks = true;
            }
            list.split_active = false;
            return S_OK;
        }
        flush_pending_mdei(list);
        if let Some(host) = list.host.as_deref() {
            crate::barriers::flush_open_guest_splits(host);
            host.close_title();
        }
    }
    S_OK
}
/// Clean-room `ID3D12GraphicsCommandList::ClearState(pPipelineState)` (slot 11 / `0x58`):
/// resets bound graphics/compute pipeline, root signatures/tables/constants/views,
/// descriptor heaps, IA/OM/RS state (and binds `pipeline` if non-null) while
/// preserving all already-recorded commands, earlier split chunks, deferred
/// barriers/writes, upload blocks, and held resource references.
extern "system" fn clear_state(this: This, pipeline: This) {
    let _zone = larp_tracy::zone_fine!("list: clear state");
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists, recorded by one thread at a time.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    if !list.state.is_sane() {
        warn_insane_state(this);
        return;
    }
    exit_split_mode_this(this);
    flush_pending_mdei(list);
    list.state.borrow_mut().clear_state(pipeline);
    list.needs_replay = false;
    if let Some(host) = list.host.as_deref() {
        host.mark_heaps_and_compute_lost();
        host.leave_mesh_pipeline();
        // SAFETY: open host command list; `ClearState(None)` resets only bound
        // pipeline/RS/IA/OM/root/heap state and preserves recorded commands.
        unsafe {
            host.list
                .ClearState(None::<&windows::Win32::Graphics::Direct3D12::ID3D12PipelineState>);
        }
    }
}

extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    larp_tracy::title_thread_name("title: records lists");
    crate::profile::role(crate::profile::RECORDS);
    let _zone = larp_tracy::zone!("list: reset");
    crate::dlssfg::discard_recording(this);
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists, and neither records
    // into it nor submits it during its reset.
    let spare = {
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        list.split_active = false;
        list.draw_ops = 0;
        if let Some(enc) = list.encoder.as_deref_mut() {
            enc.reset();
        }
        // Ensure any unsubmitted pending encode workers finish before Reset so
        // no worker thread can read transient title memory after Reset returns.
        resolve_pending_parts(list);
        if list.has_uploads.load(std::sync::atomic::Ordering::Relaxed)
            && list.has_uploads.swap(false, std::sync::atomic::Ordering::Relaxed)
        {
            let old = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
            recycle_upload_blocks_tls(old);
        }
        // The parts of a recording that was cut and never submitted go back to
        // `IDLE` (`51-larp-battlemage 1615401`) instead of dropping closed lists.
        if !list.earlier.is_empty() {
            let mut reap = crate::host::DeferredReap::default();
            for part in list.earlier.drain(..) {
                if let PartHost::Ready(mut old, st) = part.host {
                    if let Some(mut st) = st {
                        st.clear_into(&mut reap);
                        keep_spare_state(st);
                    }
                    if !old.released() {
                        crate::barriers::discard_open_guest_splits(&old);
                        old.release_owned(&mut reap);
                    }
                    let kind = old.alloc_kind();
                    let (max_count, max_bytes) = idle_most(kind);
                    let bytes = old.idle_bytes();
                    if let Err(rejected) = push_idle_one_into(
                        &IDLE[kind],
                        &IDLE_COUNT[kind],
                        &IDLE_BYTES[kind],
                        thread_shard(),
                        Idle(old, bytes),
                        max_count,
                        max_bytes,
                    ) {
                        crate::host::reap_now(0, rejected);
                    }
                }
            }
            reap.flush();
        }
        if !list.gate.is_empty() {
            list.gate.clear();
        }
        if let Some(pending) = list.pending_barriers.as_deref_mut() {
            pending.clear();
        }
        if !list.pending_writes.is_empty() {
            list.pending_writes.clear();
        }
        list.taken.store(false, std::sync::atomic::Ordering::Relaxed);
        list.worked.store(false, std::sync::atomic::Ordering::Relaxed);
        list.syncs.store(0, std::sync::atomic::Ordering::Relaxed);
        list.needs_replay = false;
        if defer_list_open() {
            // Release any previously attached closed host list back to `IDLE`
            // without opening a native D3D12 command list; `ensure_host` opens
            // lazily on the first real GPU command (skipping Reset+Close on all
            // empty / state-only title lists).
            if let Some(mut old) = list.host.take() {
                if !old.released() {
                    crate::barriers::discard_open_guest_splits(&old);
                    let mut reap = crate::host::DeferredReap::default();
                    old.release_owned(&mut reap);
                    reap.flush();
                }
                let kind = old.alloc_kind();
                let (max_count, max_bytes) = idle_most(kind);
                let bytes = old.idle_bytes();
                if let Err(rejected) = push_idle_one_into(
                    &IDLE[kind],
                    &IDLE_COUNT[kind],
                    &IDLE_BYTES[kind],
                    thread_shard(),
                    Idle(old, bytes),
                    max_count,
                    max_bytes,
                ) {
                    crate::host::reap_now(0, rejected);
                }
            }
            list.state.reset_with(pipeline);
            return S_OK;
        }
        let mut spare = false;
        if list.host.is_none() {
            list.host = spare_list(crate::queues::title_allocator_kind(list.kind));
            spare = list.host.is_some();
        }
        spare
    };
    if let Some(host) = ensure_host_for_state(this) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // Skip the redundant second clear on a list freshly taken from the idle
        // pool or created closed (`01-vodka d96453a` / `#4111`).
        host.reset_for_recording(spare && spare_no_double_clear_enabled());
        crate::cardzones::own(host, crate::cardzones::START);
        // SAFETY: `ensure_host_for_state` verified `this` is non-null and live.
        unsafe { &*this.cast::<List>() }.state.reset_with(pipeline);
        #[cfg(feature = "diagnostics")]
        crate::copystat::recorded(started);
    }
    S_OK
}

/// Default ON (`LARP_SPARE_NO_DOUBLE_CLEAR=0` disables for A/B testing).
#[inline(always)]
const fn spare_no_double_clear_enabled() -> bool {
    true
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

// SAFETY: `Barrier` stores opaque title resource addresses resolved on thread-safe
// `crate::resource` / `crate::shadow` tables during recording.
unsafe impl Send for Barrier {}

enum LegacyBarrierHost<T, H> {
    Null,
    Owned(This, H),
    Twin(This, T),
}

/// Resolves a legacy aliasing (`kind == 1`) or UAV (`kind == 2`) barrier to
/// host resource pointers and commits list retention (`hold_twin` / `hold_owned`)
/// only if every non-null resource on the barrier resolves (`#4011`).
fn resolve_legacy_barrier<T, H>(
    b: &Barrier,
    mut resolve: impl FnMut(This, bool) -> Option<LegacyBarrierHost<T, H>>,
    mut hold_twin: impl FnMut(T),
    mut hold_owned: impl FnMut(H),
) -> Option<Barrier> {
    let mut commit = |resolved: Option<LegacyBarrierHost<T, H>>, fallback: This| -> This {
        match resolved {
            None => fallback,
            Some(LegacyBarrierHost::Null) => std::ptr::null(),
            Some(LegacyBarrierHost::Owned(ptr, owned)) => {
                hold_owned(owned);
                ptr
            }
            Some(LegacyBarrierHost::Twin(ptr, twin)) => {
                hold_twin(twin);
                ptr
            }
        }
    };
    match b.kind {
        1 => {
            let first = if b.first.is_null() { None } else { Some(resolve(b.first, false)?) };
            let second = if b.second == 0 { None } else { Some(resolve(b.second as This, false)?) };
            Some(Barrier {
                first: commit(first, b.first),
                second: commit(second, std::ptr::null()) as u64,
                ..*b
            })
        }
        2 => {
            let first = if b.first.is_null() { None } else { Some(resolve(b.first, true)?) };
            Some(Barrier {
                first: commit(first, b.first),
                ..*b
            })
        }
        _ => None,
    }
}

/// `D3D12_RESOURCE_BARRIER_FLAG` Xbox extension requesting no pipeline flush on
/// metadata-only transitions (`VIBox/VIBox` `c5f0031a`, GPL-3.0-or-later).
const PREVENT_PIPELINE_FLUSH: u32 = 0x10000;
/// Xbox DCC/FMASK/HTILE metadata state bits (`d3d12_xs.h`).
const XBOX_META_MASK: u32 = 0x7E00_0000;

/// True when a legacy transition carries `PREVENT_PIPELINE_FLUSH` and only
/// changes Xbox metadata bits (no host PC state change).
#[inline]
fn is_metadata_only_transition(flags: u32, before: u32, after: u32) -> bool {
    (flags & PREVENT_PIPELINE_FLUSH != 0)
        && (before & !XBOX_META_MASK) == (after & !XBOX_META_MASK)
}

/// True when a legacy buffer barrier (`kind == 0` transition or `kind == 2` UAV)
/// requires a host UAV barrier; returns `false` only for pure read-to-read
/// transitions (non-zero `D3D12_RESOURCE_STATES` consisting strictly of read-only
/// bits after stripping `XBOX_META_MASK`, so `COMMON == 0`, all write states,
/// `RAYTRACING_ACCELERATION_STRUCTURE`, and reserved/unknown bits stay conservative).
#[inline]
fn legacy_buffer_needs_uav(kind: u32, before: u32, after: u32) -> bool {
    // D3D12_RESOURCE_STATES read-only bits (`d3d12.h`): VB/CBV, IB, DEPTH_READ,
    // NON_PIXEL_SRV, PIXEL_SRV, INDIRECT_ARGUMENT/PREDICATION, COPY_SOURCE,
    // RESOLVE_SOURCE, VIDEO_{DECODE,PROCESS,ENCODE}_READ, SHADING_RATE_SOURCE.
    const READ_ONLY_STATES: u32 =
        0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x1_0000 | 0x4_0000 | 0x20_0000 | 0x100_0000;
    if kind != 0 {
        return true;
    }
    let b = before & !XBOX_META_MASK;
    let a = after & !XBOX_META_MASK;
    b == 0 || a == 0 || ((b | a) & !READ_ONLY_STATES) != 0
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far), or is a transition of a texture:
/// recorded here as the texture barrier it stands for
/// (`crate::barriers::title_transition`).
fn host_barrier(
    list: &crate::host::HostList,
    b: &Barrier,
    transitions: &mut Vec<crate::barriers::Transition>,
) -> Option<Barrier> {
    use windows::core::Interface;
    if b.kind == 0 {
        // Honor guest D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY / END_ONLY split
        // barriers through Enhanced SYNC_SPLIT when legal (`V7-E2`).
        const BEGIN_ONLY: u32 = 1;
        const END_ONLY: u32 = 2;
        let (subresource, before) = (b.second as u32, (b.second >> 32) as u32);
        let after = b.last as u32;
        if crate::barriers::sync_decode_enabled()
            && is_metadata_only_transition(b.flags, before, after)
        {
            return None;
        }
        if b.flags & (BEGIN_ONLY | END_ONLY) != 0
            && crate::barriers::guest_split_barrier_on(
                list,
                b.first as usize,
                subresource,
                before,
                after,
                b.flags,
            )
        {
            return None;
        }
        if b.flags & BEGIN_ONLY != 0 {
            return None;
        }
        if crate::resource::host_side(b.first).is_some() {
            transitions.push(crate::barriers::Transition {
                resource: b.first as usize,
                sub: subresource,
                before,
                after,
            });
        }
        return None;
    }
    if b.kind == 1 {
        list.twin_forget(None);
    }
    // Retain owned textures and depth colour/plane twins on `list` until reset
    // so legacy aliasing/UAV barriers never reference a host resource released
    // before GPU execution (`#4011`).
    let resolve = |r: This, prefer_twin: bool| -> Option<
        LegacyBarrierHost<
            std::sync::Arc<crate::resource::Twin>,
            std::sync::Arc<crate::resource::HostTexture>,
        >,
    > {
        let (copy, twin) = if prefer_twin {
            crate::resource::host_side_existing_twin(r)?
        } else {
            crate::resource::host_side(r)?
        };
        if prefer_twin
            && let Some(twin) = twin
        {
            let (asked_colour, asked_plane) = twin.uav_asked();
            let ptr = if asked_colour {
                twin.colour.texture.as_raw().cast_const().cast()
            } else if asked_plane
                && let Some(plane) = twin.plane()
            {
                plane.texture.as_raw().cast_const().cast()
            } else if crate::perf_flags::opt_twin_elide() {
                return None;
            } else {
                twin.colour.texture.as_raw().cast_const().cast()
            };
            return Some(LegacyBarrierHost::Twin(ptr, twin));
        }
        if copy.rest().is_some() {
            Some(LegacyBarrierHost::Owned(
                copy.texture.as_raw().cast_const().cast(),
                copy,
            ))
        } else {
            Some(LegacyBarrierHost::Null)
        }
    };
    resolve_legacy_barrier(
        b,
        resolve,
        |twin| list.holds_twin(&twin),
        |copy| list.hold(Box::new(copy)),
    )
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Zero-side-effect check for legacy `kind == 0` barriers that `barrier_on`
/// provably drops without emitting any host barrier, layout entry, or twin/copy
/// op (so `barrier()` avoids materializing/Reset/Close on an empty `HostList`).
#[inline]
fn is_noop_legacy_barrier(b: &Barrier, sync_decode: bool) -> bool {
    if b.kind != 0 {
        return false;
    }
    if b.first.is_null() {
        return true;
    }
    if crate::resource::buffer_bytes(b.first).is_some() {
        return sync_decode
            && !legacy_buffer_needs_uav(b.kind, (b.second >> 32) as u32, b.last as u32);
    }
    const BEGIN_ONLY: u32 = 1;
    if (b.flags & BEGIN_ONLY) != 0 {
        return !crate::barriers::guest_split_enabled()
            || crate::resource::host_side(b.first).is_none();
    }
    sync_decode && is_metadata_only_transition(b.flags, (b.second >> 32) as u32, b.last as u32)
}

/// Returns `true` when every legacy barrier in `slice` is either a provable
/// no-op or a texture transition (`kind == 0`, no aliasing/UAV/buffer-UAV)
/// that can be snapshotted into `List::pending_barriers` without opening a
/// native D3D12 command list.
#[inline]
fn can_defer_legacy_barriers(slice: &[Barrier], sync_decode: bool) -> bool {
    slice.iter().all(|b| {
        if b.kind != 0 {
            return false;
        }
        if b.first.is_null() {
            return true;
        }
        if crate::resource::buffer_bytes(b.first).is_some() {
            return sync_decode
                && !legacy_buffer_needs_uav(b.kind, (b.second >> 32) as u32, b.last as u32);
        }
        true
    })
}

/// Extracts a [`crate::barriers::Transition`] for a deferrable legacy `kind == 0`
/// barrier, returning `None` for no-op / split-begin / unbacked entries.
#[inline]
fn legacy_barrier_transition(b: &Barrier, sync_decode: bool) -> Option<crate::barriers::Transition> {
    if b.first.is_null() || crate::resource::buffer_bytes(b.first).is_some() {
        return None;
    }
    const BEGIN_ONLY: u32 = 1;
    if (b.flags & BEGIN_ONLY) != 0 {
        return None;
    }
    if crate::resource::host_side(b.first).is_none() {
        return None;
    }
    let (sub, before) = (b.second as u32, (b.second >> 32) as u32);
    let after = b.last as u32;
    if sync_decode && is_metadata_only_transition(b.flags, before, after) {
        return None;
    }
    Some(crate::barriers::Transition {
        resource: b.first as usize,
        sub,
        before,
        after,
    })
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _zone = larp_tracy::zone_fine!("list: barrier");
    if barriers.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: the title passes `count` barriers.
    let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
    if try_split_state_boundary(this, |enc| enc.push_legacy_barriers(slice)) {
        return 0;
    }
    // Skip native `Reset` + `Close` when no host list is open yet: first drop
    // provably zero-side-effect small no-op batches, then snapshot pure
    // transition-only batches onto `List::pending_barriers`.
    if !this.is_null() {
        // SAFETY: `this` is one of our lists when non-null.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.host.is_none() {
            let sync_decode = crate::barriers::sync_decode_enabled();
            if slice.len() <= 8 && slice.iter().all(|b| is_noop_legacy_barrier(b, sync_decode)) {
                return 0;
            }
            if can_defer_barriers(list) && can_defer_legacy_barriers(slice, sync_decode) {
                let mut start = None;
                for b in slice {
                    if let Some(t) = legacy_barrier_transition(b, sync_decode) {
                        let pb = list.pending_barriers.get_or_insert_with(take_pending_barriers);
                        if start.is_none() {
                            start = Some(pb.transitions_len());
                        }
                        pb.push_transition(t);
                    }
                }
                if let (Some(s), Some(pb)) = (start, list.pending_barriers.as_deref_mut()) {
                    pb.finish_transitions(s);
                }
                return 0;
            }
        } else if list.kind == 0
            && list
                .host
                .as_ref()
                .is_some_and(|h| h.alloc_kind() == crate::allocators::COMPUTE)
            && can_continue_compute_legacy_barriers(slice)
        {
            if let Some(host) = ensure_host_allow_compute(this) {
                barrier_on(host, slice);
            }
            return 0;
        }
    }
    if let Some(list) = ensure_host(this) {
        barrier_on(list, slice);
    }
    0
}

pub(crate) fn barrier_on(list: &crate::host::HostList, barriers: &[Barrier]) {
    list.note_barrier_after_write();
    thread_local! {
        static TRANSITIONS: std::cell::RefCell<Vec<crate::barriers::Transition>> =
            const { std::cell::RefCell::new(Vec::new()) };
        static HOST_BARRIERS: std::cell::RefCell<Vec<Barrier>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    let with_host = |f: &mut dyn FnMut(&mut Vec<Barrier>)| {
        HOST_BARRIERS.with(|cell| {
            if let Ok(mut host) = cell.try_borrow_mut() {
                host.clear();
                f(&mut host);
            } else {
                let mut host = Vec::new();
                f(&mut host);
            }
        });
    };
    with_host(&mut |host| {
        TRANSITIONS.with_borrow_mut(|transitions| {
            transitions.clear();
            for b in barriers {
                if let Some(hb) = host_barrier(list, b, transitions) {
                    host.push(hb);
                }
            }
            if !transitions.is_empty() {
                crate::barriers::title_transitions(list, transitions);
            }
        });
        // Buffers have host shadow copies, not title resources the barrier can
        // name directly: when scoped buffer barriers are enabled and every named
        // buffer resolves to a single shadow copy, emit resource-scoped UAV
        // barriers instead of a full-pipeline NULL UAV barrier.
        thread_local! {
            static BARRIER_SCRATCH: std::cell::RefCell<(Vec<usize>, Vec<std::sync::Arc<crate::shadow::Shadow>>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        let mut saw_buffer = false;
        let mut need_null_uav = false;
        let scoped_on = crate::barriers::scoped_buffer_barriers();
        let scoped_multi = scoped_on && crate::barriers::scoped_multi_barriers();
        let sync_decode = crate::barriers::sync_decode_enabled();
        BARRIER_SCRATCH.with_borrow_mut(|(scoped_bufs, copy_scratch)| {
            scoped_bufs.clear();
            copy_scratch.clear();
            let mut dir_pin: Option<crate::shadow::DirPin> = None;
            for (idx, b) in barriers.iter().enumerate() {
                if b.kind != 1
                    && !b.first.is_null()
                    && let Some((addr, len)) = crate::resource::buffer_bytes(b.first)
                {
                    if sync_decode
                        && !legacy_buffer_needs_uav(b.kind, (b.second >> 32) as u32, b.last as u32)
                    {
                        continue;
                    }
                    saw_buffer = true;
                    if scoped_on && !need_null_uav && len > 0 {
                        if dir_pin.is_none() && barriers.len() - idx > 1 {
                            dir_pin = crate::shadow::dir_pin();
                        }
                        if scoped_multi {
                            match crate::shadow::existing_copies_with(addr as u64, len, copy_scratch, |shadow| {
                                use windows::core::Interface;
                                let raw = shadow.buffer.as_raw() as usize;
                                if !scoped_bufs.contains(&raw) {
                                    scoped_bufs.push(raw);
                                    list.hold_copy(shadow);
                                    host.push(Barrier {
                                        kind: 2,
                                        flags: 0,
                                        first: raw as This,
                                        second: 0,
                                        last: 0,
                                    });
                                }
                            }) {
                                crate::shadow::ExistingCopies::Scoped(_)
                                | crate::shadow::ExistingCopies::NoneBacked => {}
                                crate::shadow::ExistingCopies::Fallback => {
                                    need_null_uav = true;
                                }
                            }
                        } else if let Some(shadow) = crate::shadow::existing_single_copy(addr as u64, len) {
                            use windows::core::Interface;
                            let raw = shadow.buffer.as_raw() as usize;
                            if !scoped_bufs.contains(&raw) {
                                scoped_bufs.push(raw);
                                list.hold_copy(&shadow);
                                host.push(Barrier {
                                    kind: 2,
                                    flags: 0,
                                    first: raw as This,
                                    second: 0,
                                    last: 0,
                                });
                            }
                        } else {
                            need_null_uav = true;
                        }
                    } else {
                        need_null_uav = true;
                    }
                }
            }
            drop(dir_pin);
            if saw_buffer {
                if need_null_uav {
                    // Drop any partial scoped UAV barriers and fall back to NULL UAV.
                    if !scoped_bufs.is_empty() {
                        host.retain(|b| !(b.kind == 2 && scoped_bufs.contains(&(b.first as usize))));
                    }
                    host.push(UAV_BARRIER);
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            if !host.is_empty() {
                crate::barriers::loom_work(list);
                #[cfg(feature = "diagnostics")]
                crate::barriers::other_barrier(list);
                // V7-E2 / FN2-GFX.1: route all global, buffer UAV, texture UAV, and
                // aliasing barriers through Enhanced Barriers (`list7`); legacy
                // `ResourceBarrier` fallback is eliminated so lists stay Enhanced-only.
                let mut enh_globals: Vec<crate::barriers::Global> = Vec::new();
                let mut enh_buffers: Vec<crate::barriers::Buffer> = Vec::new();
                let mut saw_alias = false;
                const UAV_SYNC: u32 = crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_CLEAR_UAV;
                for b in host.as_slice() {
                    if b.kind == 2 && b.first.is_null() {
                        enh_globals.push(crate::barriers::Global {
                            sync: [UAV_SYNC, UAV_SYNC],
                            access: [
                                crate::barriers::ACCESS_UNORDERED_ACCESS,
                                crate::barriers::ACCESS_UNORDERED_ACCESS,
                            ],
                        });
                    } else if b.kind == 2 && scoped_bufs.contains(&(b.first as usize)) {
                        enh_buffers.push(crate::barriers::buffer_uav_raw(b.first.cast_mut().cast(), UAV_SYNC));
                    } else if b.kind == 2 {
                        // Non-buffer twin/owned texture UAV barrier: emit a layout-preserving
                        // Enhanced global UAV barrier rather than legacy `ResourceBarrier`.
                        enh_globals.push(crate::barriers::Global {
                            sync: [UAV_SYNC, UAV_SYNC],
                            access: [
                                crate::barriers::ACCESS_UNORDERED_ACCESS,
                                crate::barriers::ACCESS_UNORDERED_ACCESS,
                            ],
                        });
                    } else if b.kind == 1 {
                        // Aliasing barrier (`barriers::aliasing_enhanced` contract).
                        saw_alias = true;
                        let alias = if list.alloc_kind() == crate::allocators::COPY {
                            crate::barriers::Global {
                                sync: [crate::barriers::SYNC_COPY, crate::barriers::SYNC_COPY],
                                access: [
                                    crate::barriers::ACCESS_COPY_DEST,
                                    crate::barriers::ACCESS_COPY_SOURCE,
                                ],
                            }
                        } else {
                            crate::barriers::FULL
                        };
                        enh_globals.push(alias);
                    }
                }
                list.mark_gpu_work();
                if !enh_globals.is_empty() || !enh_buffers.is_empty() {
                    crate::barriers::record_globals_and_buffers7(&list.list7, &enh_globals, &enh_buffers);
                    if saw_alias {
                        crate::barriers::note_cbv_write_barrier();
                    }
                }
            }
            scoped_bufs.clear();
            copy_scratch.clear();
            if scoped_bufs.capacity() > 1024 {
                scoped_bufs.shrink_to(256);
            }
            if copy_scratch.capacity() > 1024 {
                copy_scratch.shrink_to(256);
            }
        });
    });
}

/// A command of the title's about to be recorded into the list uses
/// title texture `resource` in a way that needs legacy state `state`
/// (`crate::host::HostList::uses`): nothing for a resource with no host
/// texture.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(crate) fn uses(list: &crate::host::HostList, resource: This, state: u32) {
    if let Some((copy, _)) = crate::resource::host_side(resource) {
        if copy.rest().is_some() {
            crate::barriers::loom_work(list);
        }
        list.uses(resource, &copy, state);
    }
}

const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A GPU copy of the title's, `len` bytes from title address `src` to
/// `dst`, of which a side is memory the GPU owns
/// (`crate::regions::owned`), or whose source lies in a buffer object of
/// `crate::bufobj`'s class: recorded where the list stands, on the card,
/// from the source's host copy into the destination's. A side the GPU does
/// not own is handled as a shader's read or write of its copy: the source
/// brought up to date from title memory before the lists, the destination
/// declared written and put back into title memory after the submission. A
/// buffer object's copy holds the object's bytes as they were at the
/// recording (its first use uploads them; `tex_cmd_copy`'s staging buffer
/// is released right after the copy is recorded). False otherwise: the copy
/// is done in title memory at submission, as before.
fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only.
    let owned_side = crate::regions::owned(dst as usize, n)
        || crate::regions::owned(src as usize, n)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    let (Some(from), Some(to), Some(host)) =
        (crate::shadow::find(src, len), crate::shadow::find(dst, len), crate::host::host())
    else {
        // Only a buffer object's source: done in title memory, which holds
        // its bytes.
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    };
    if from.left(src) < len || to.left(dst) < len {
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    }
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer object's copy"));
    }
    crate::barriers::buffer_copy_before(list, Some(&from.buffer), Some(&to.buffer));
    list.mark_gpu_work();
    // SAFETY: an open list; the ranges lie in the live buffers (checked
    // above), which the list keeps.
    unsafe {
        if std::sync::Arc::ptr_eq(&from, &to)
            || windows::core::Interface::as_raw(&from.buffer) == windows::core::Interface::as_raw(&to.buffer)
        {
            // One buffer (or two sub-allocated shadows inside the same slab):
            // D3D12 forbids CopyBufferRegion with pDstBuffer == pSrcBuffer.
            let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, len) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            list.list.CopyBufferRegion(&through, 0, &from.buffer, at, len);
            crate::barriers::transition_buffer_enhanced7_for_list(
                list,
                &through,
                crate::barriers::SYNC_COPY,
                crate::barriers::SYNC_COPY,
                crate::barriers::ACCESS_COPY_DEST,
                crate::barriers::ACCESS_COPY_SOURCE,
            );
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            list.list.CopyBufferRegion(&to.buffer, into, &through, 0, len);
            list.keep(&through);
        } else {
            list.list.CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
    }
    crate::barriers::buffer_copy_after(list, Some(&from.buffer), Some(&to.buffer));
    list.note_written_range(windows::core::Interface::as_raw(&to.buffer) as usize, into, len);
    true
}

/// Buffer to buffer: both are host memory, copied at submission (on the
/// card where a side is memory the GPU owns, [`copy_owned`]).
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: copy buffer region");
    if len == 0 || dst.is_null() || src.is_null() {
        return;
    }
    if try_split_state(this, |enc| {
        enc.cur.ops.push(crate::encode::EncodeOp::CopyBufferRegion {
            dst: dst as usize,
            dst_offset,
            src: src as usize,
            src_offset,
            len,
        });
    }) {
        return;
    }
    if let Some(list) = ensure_host(this) {
        copy_buffer_region_on(list, dst, dst_offset, src, src_offset, len);
    }
}

pub(crate) fn copy_buffer_region_on(
    list: &crate::host::HostList,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    if let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        list.bump_indirect_epoch();
        if !crate::rt::size_copied(list, to as usize, from as usize, len)
            && !copy_owned(list, to as u64, from as u64, len)
        {
            list.defer_copy(to, from, len as usize, crate::host::StepFrom::CopyRegion);
        }
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copies: a copy between a stand-in target and title-format texels skipped (said once)")
        });
    }
    unlike
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _zone = larp_tracy::zone_fine!("list: copy resource");
    if dst.is_null() || src.is_null() || dst == src {
        return;
    }
    if try_split_state(this, |enc| {
        enc.cur.ops.push(crate::encode::EncodeOp::CopyResource {
            dst: dst as usize,
            src: src as usize,
        });
    }) {
        return;
    }
    let Some(list) = ensure_host(this) else {
        return;
    };
    copy_resource_on(list, dst, src);
}

pub(crate) fn copy_resource_on(list: &crate::host::HostList, dst: This, src: This) {
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        if windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from)
            || unlike(dst, src)
        {
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        let (to_copy, back_from_copy) = crate::resource::host_copy(src)
            .map(|copy| crate::barriers::bracket_title_copy(list, &copy, None))
            .unwrap_or_default();
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        list.leave_mesh_pipeline();
        list.mark_gpu_work();
        let flushed_by_loom = crate::barriers::loom_flush_with_textures(list, &to_copy);
        if !flushed_by_loom {
            crate::barriers::loom_work(list);
            crate::barriers::record_textures7_for_list(list, &to_copy);
        }
        // SAFETY: an open list and live textures.
        unsafe { list.list.CopyResource(to, from) };
        crate::fsr_reactive::after_title_copy(list, src, from, to);
        if !back_from_copy.is_empty() {
            list.keep(from);
            if !crate::barriers::loom_push_textures(list, &back_from_copy) {
                crate::barriers::record_textures7_for_list(list, &back_from_copy);
            }
        }
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) {
        list.bump_indirect_epoch();
        if !copy_owned(list, to as u64, from as u64, a.min(b)) {
            list.defer_copy(to, from, a.min(b) as usize, crate::host::StepFrom::CopyResource);
        }
    }
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

// SAFETY: `CopyLocation` stores an opaque title resource address resolved via
// thread-safe `crate::resource` tables during recording.
unsafe impl Send for CopyLocation {}

/// Subresource index encoded in `CopyLocation` when `kind == 0`
/// (`D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX`).
fn copy_location_subresource(location: &CopyLocation) -> Option<u32> {
    (location.kind == 0).then_some(location.footprint.offset as u32)
}

/// Whether copying from `src_subresource` (`source_box`) to `dst_subresource`
/// at `(x, y, z)` on the same texture must be skipped: full-subresource copies
/// (`None`), degenerate/empty boxes (`min >= max`), or overlapping regions on
/// the same subresource.
fn same_subresource_copy_conflicts(
    dst_subresource: u32,
    src_subresource: u32,
    x: u32,
    y: u32,
    z: u32,
    source_box: Option<[u32; 6]>,
) -> bool {
    if dst_subresource != src_subresource {
        return false;
    }
    let Some([left, top, front, right, bottom, back]) = source_box else {
        return true;
    };
    if left >= right || top >= bottom || front >= back {
        return true;
    }
    let overlaps_1d = |src_min: u32, src_max: u32, dst_min: u32| -> bool {
        let extent = u64::from(src_max - src_min);
        let dst_max = u64::from(dst_min) + extent;
        u64::from(src_min) < dst_max && u64::from(dst_min) < u64::from(src_max)
    };
    overlaps_1d(left, right, x)
        && overlaps_1d(top, bottom, y)
        && overlaps_1d(front, back, z)
}

/// `W12A-8` (`02-larpcity abffd3829` `#262`, `ExzoTikStyle`, GPL-3.0-or-later):
/// Storage block byte size and square texel extent for a texture format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockLayout {
    bytes: u64,
    dim: u64,
}

/// How a texture-to-texture `CopyTextureRegion` between two formats executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextureCopyRoute {
    Direct,
    Staged(BlockLayout),
    Incompatible,
}

/// Validated footprints, normalized source box, and buffer size for a staged
/// cross-format texture copy.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StagedCopyPlan {
    src_footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    dst_footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    src_box: Option<windows::Win32::Graphics::Direct3D12::D3D12_BOX>,
    buffer_bytes: u64,
}

/// D3D12 casting family key for `CopyTextureRegion` compatibility: `A8_UNORM`
/// (`65`) is its own family rather than `R8_TYPELESS` (`60`).
fn copy_format_family(format: u32) -> u32 {
    if format == 65 {
        65
    } else {
        crate::resource::family(format)
    }
}

/// Storage block byte size and square texel extent for single-plane PC DXGI
/// formats (`1..=115`, excluding multi-planar depth-stencil and 2x1 packed RGB).
fn copy_format_block(format: u32) -> Option<BlockLayout> {
    if format > 115 || matches!(format, 19..=22 | 44..=47 | 68 | 69) {
        return None;
    }
    let (bytes, dim) = crate::resource::element(format)?;
    Some(BlockLayout { bytes, dim })
}

/// Resolves a single-plane `_TYPELESS` DXGI format to a concrete typed format
/// in the same casting family for `D3D12_SUBRESOURCE_FOOTPRINT::Format`.
fn concrete_copy_format(format: u32) -> u32 {
    match format {
        1 => 3,   // R32G32B32A32_TYPELESS -> R32G32B32A32_UINT
        5 => 7,   // R32G32B32_TYPELESS -> R32G32B32_UINT
        9 => 11,  // R16G16B16A16_TYPELESS -> R16G16B16A16_UNORM
        15 => 17, // R32G32_TYPELESS -> R32G32_UINT
        23 => 24, // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => 28, // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => 35, // R16G16_TYPELESS -> R16G16_UNORM
        39 => 41, // R32_TYPELESS -> R32_FLOAT
        48 => 49, // R8G8_TYPELESS -> R8G8_UNORM
        53 => 56, // R16_TYPELESS -> R16_UNORM
        60 => 61, // R8_TYPELESS -> R8_UNORM
        70 => 71, // BC1_TYPELESS -> BC1_UNORM
        73 => 74, // BC2_TYPELESS -> BC2_UNORM
        76 => 77, // BC3_TYPELESS -> BC3_UNORM
        79 => 80, // BC4_TYPELESS -> BC4_UNORM
        82 => 83, // BC5_TYPELESS -> BC5_UNORM
        90 => 87, // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => 88, // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        94 => 95, // BC6H_TYPELESS -> BC6H_UF16
        97 => 98, // BC7_TYPELESS -> BC7_UNORM
        other => other,
    }
}

/// Classifies a texture-to-texture `CopyTextureRegion` between `src_format` and
/// `dst_format`: same-family and native uncompressed <-> BC copies stay direct,
/// incompatible families with matching block layout (`BC3 <-> BC7`, `BC1 <-> BC4`,
/// `D32_FLOAT -> RGBA8`, etc.) stage via a transient `DEFAULT` buffer, and
/// mismatched block sizes count as incompatible and fall through to direct.
fn texture_copy_route(src_format: u32, dst_format: u32) -> TextureCopyRoute {
    if src_format == 0 || dst_format == 0 {
        return TextureCopyRoute::Incompatible;
    }
    if src_format == dst_format || copy_format_family(src_format) == copy_format_family(dst_format) {
        return TextureCopyRoute::Direct;
    }
    match (copy_format_block(src_format), copy_format_block(dst_format)) {
        (Some(src), Some(dst)) if src == dst => TextureCopyRoute::Staged(src),
        // D3D12 natively supports reinterpreting between uncompressed and BC
        // formats of matching block byte width (e.g. R32G32B32A32 <-> BC7).
        (Some(src), Some(dst)) if src.bytes == dst.bytes => TextureCopyRoute::Direct,
        (Some(_), Some(_)) => TextureCopyRoute::Incompatible,
        // Multi-planar depth-stencil / video formats keep direct host handling.
        _ => TextureCopyRoute::Direct,
    }
}

/// Texel `[width, height, depth]` of subresource `sub` of `desc`, or `None` if
/// `desc` is not a 1D/2D/3D texture or `sub` is out of range.
fn texture_subresource_extent(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    sub: u32,
) -> Option<[u32; 3]> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    };
    if desc.Width == 0 || desc.Height == 0 || desc.MipLevels == 0 || desc.DepthOrArraySize == 0 {
        return None;
    }
    let is_1d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    let is_2d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if !is_1d && !is_2d && !is_3d {
        return None;
    }
    let mips = u32::from(desc.MipLevels);
    let slices = if is_3d { 1 } else { u32::from(desc.DepthOrArraySize) };
    let total = mips.checked_mul(slices)?;
    if sub >= total {
        return None;
    }
    let mip = sub % mips;
    let w = u32::try_from(desc.Width.checked_shr(mip)?.max(1)).ok()?;
    let h = if is_1d {
        1
    } else {
        desc.Height.checked_shr(mip)?.max(1)
    };
    let d = if is_3d {
        u32::from(desc.DepthOrArraySize).checked_shr(mip)?.max(1)
    } else {
        1
    };
    Some([w, h, d])
}

/// Validates dimensions, block alignment, and subresource bounds for staging a
/// cross-format texture copy through an intermediate `DEFAULT` buffer.
fn plan_staged_texture_copy(
    dst_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_sub: u32,
    dst_origin: [u32; 3],
    src_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
) -> Option<StagedCopyPlan> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_SUBRESOURCE_FOOTPRINT, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    if block.bytes == 0 || block.dim == 0 {
        return None;
    }
    if src_desc.SampleDesc.Count > 1 || dst_desc.SampleDesc.Count > 1 {
        return None;
    }
    if block.dim > 1
        && (src_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D
            || dst_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D)
    {
        return None;
    }
    let [src_w, src_h, src_d] = texture_subresource_extent(src_desc, src_sub)?;
    let [dst_w, dst_h, dst_d] = texture_subresource_extent(dst_desc, dst_sub)?;
    let block_u32 = u32::try_from(block.dim).ok()?;
    let src_aligned_w = src_w.checked_next_multiple_of(block_u32)?;
    let src_aligned_h = src_h.checked_next_multiple_of(block_u32)?;
    let dst_aligned_w = dst_w.checked_next_multiple_of(block_u32)?;
    let dst_aligned_h = dst_h.checked_next_multiple_of(block_u32)?;

    if !dst_origin[0].is_multiple_of(block_u32) || !dst_origin[1].is_multiple_of(block_u32) {
        return None;
    }

    let align_edge = |edge: u32, mip_extent: u32, aligned_extent: u32| -> Option<u32> {
        if edge > aligned_extent {
            return None;
        }
        if edge.is_multiple_of(block_u32) {
            Some(edge)
        } else if edge == mip_extent {
            Some(aligned_extent)
        } else {
            None
        }
    };

    let (copy_w, copy_h, copy_d, src_box) = match source_box {
        None => (src_aligned_w, src_aligned_h, src_d, None),
        Some([left, top, front, right, bottom, back]) => {
            if left >= right || top >= bottom || front >= back {
                return None;
            }
            if !left.is_multiple_of(block_u32) || !top.is_multiple_of(block_u32) || back > src_d {
                return None;
            }
            let aligned_right = align_edge(right, src_w, src_aligned_w)?;
            let aligned_bottom = align_edge(bottom, src_h, src_aligned_h)?;
            let copy_w = aligned_right.checked_sub(left)?;
            let copy_h = aligned_bottom.checked_sub(top)?;
            let copy_d = back.checked_sub(front)?;
            let normalized = if left == 0
                && top == 0
                && front == 0
                && aligned_right == src_aligned_w
                && aligned_bottom == src_aligned_h
                && back == src_d
            {
                None
            } else {
                Some(D3D12_BOX {
                    left,
                    top,
                    front,
                    right: aligned_right,
                    bottom: aligned_bottom,
                    back,
                })
            };
            (copy_w, copy_h, copy_d, normalized)
        }
    };

    if dst_origin[0].checked_add(copy_w)? > dst_aligned_w
        || dst_origin[1].checked_add(copy_h)? > dst_aligned_h
        || dst_origin[2].checked_add(copy_d)? > dst_d
    {
        return None;
    }

    let src_fmt = u32::try_from(src_desc.Format.0).ok()?;
    let dst_fmt = u32::try_from(dst_desc.Format.0).ok()?;
    let is_depth = |desc: &D3D12_RESOURCE_DESC, fmt: u32| {
        desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) || matches!(fmt, 40 | 55)
    };
    if (is_depth(src_desc, src_fmt) || is_depth(dst_desc, dst_fmt))
        && (src_box.is_some()
            || dst_origin != [0, 0, 0]
            || copy_w != dst_aligned_w
            || copy_h != dst_aligned_h
            || copy_d != dst_d)
    {
        return None;
    }

    let blocks_x = u64::from(copy_w) / block.dim;
    let blocks_y = u64::from(copy_h) / block.dim;
    let row_bytes = blocks_x.checked_mul(block.bytes)?;
    let row_pitch_u64 =
        row_bytes.checked_next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))?;
    let row_pitch = u32::try_from(row_pitch_u64).ok()?;
    let total_rows = blocks_y.checked_mul(u64::from(copy_d))?;
    let buffer_bytes = row_pitch_u64.checked_mul(total_rows)?;
    if buffer_bytes == 0 || buffer_bytes > isize::MAX as u64 {
        return None;
    }

    let make_footprint = |fmt: u32| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT(concrete_copy_format(fmt) as i32),
            Width: copy_w,
            Height: copy_h,
            Depth: copy_d,
            RowPitch: row_pitch,
        },
    };
    Some(StagedCopyPlan {
        src_footprint: make_footprint(src_fmt),
        dst_footprint: make_footprint(dst_fmt),
        src_box,
        buffer_bytes,
    })
}

struct TextureCopySide<'a> {
    title: This,
    host: &'a windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &'a windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    subresource: u32,
}

/// Counts of cross-format texture copy routing outcomes since the previous
/// periodic report line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StagedTextureCopyStats {
    pub(crate) staged: u64,
    pub(crate) refused: u64,
    pub(crate) no_buffer: u64,
    pub(crate) incompatible: u64,
}

const STAGED_COPY_STAGED: usize = 0;
const STAGED_COPY_REFUSED: usize = 1;
const STAGED_COPY_NO_BUFFER: usize = 2;
const STAGED_COPY_INCOMPATIBLE: usize = 3;

static STAGED_COPY_COUNTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn record_staged_copy(counter: usize) {
    STAGED_COPY_COUNTS[counter].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Takes and zeroes the accumulated cross-format texture copy counters.
pub(crate) fn take_staged_texture_copy_stats() -> StagedTextureCopyStats {
    use std::sync::atomic::Ordering::Relaxed;
    StagedTextureCopyStats {
        staged: STAGED_COPY_COUNTS[STAGED_COPY_STAGED].swap(0, Relaxed),
        refused: STAGED_COPY_COUNTS[STAGED_COPY_REFUSED].swap(0, Relaxed),
        no_buffer: STAGED_COPY_COUNTS[STAGED_COPY_NO_BUFFER].swap(0, Relaxed),
        incompatible: STAGED_COPY_COUNTS[STAGED_COPY_INCOMPATIBLE].swap(0, Relaxed),
    }
}

fn format_staged_texture_copy_line(stats: StagedTextureCopyStats) -> Option<String> {
    (stats != StagedTextureCopyStats::default()).then(|| {
        format!(
            "  cross-format texture copies since the last line: {} staged, {} refused, {} no-buffer, {} incompatible (kept direct)",
            stats.staged, stats.refused, stats.no_buffer, stats.incompatible,
        )
    })
}

/// Logs periodic cross-format texture copy counters when any occurred since the
/// last report line.
pub(crate) fn staged_texture_copy_line() {
    if let Some(line) = format_staged_texture_copy_line(take_staged_texture_copy_stats()) {
        tracing::info!("{line}");
    }
}

fn note_refused_staged_texture_copy(
    src_format: i32,
    dst_format: i32,
    src_sub: u32,
    dst_sub: u32,
    dst_origin: [u32; 3],
    source_box: Option<[u32; 6]>,
) {
    record_staged_copy(STAGED_COPY_REFUSED);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            src_format,
            dst_format,
            src_sub,
            dst_sub,
            ?dst_origin,
            ?source_box,
            "copies: invalid cross-format staged texture copy kept on direct path (said once)"
        );
    });
}

fn note_no_buffer_staged_texture_copy(bytes: u64, src_format: i32, dst_format: i32) {
    record_staged_copy(STAGED_COPY_NO_BUFFER);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            bytes,
            src_format,
            dst_format,
            "copies: cross-format staged texture copy buffer allocation failed; kept on direct path (said once)"
        );
    });
}

fn note_incompatible_texture_copy(src_format: u32, dst_format: u32) {
    record_staged_copy(STAGED_COPY_INCOMPATIBLE);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            src_format,
            dst_format,
            "copies: incompatible cross-format texture copy kept on direct path (said once)"
        );
    });
}

/// Plans a staged cross-format texture copy, allocates its intermediate buffer
/// with `allocate`, and invokes `record` if both succeed. Returns `true` when
/// staged, or `false` after counting `refused` or `no_buffer` so the caller can
/// fall back to direct `CopyTextureRegion`.
#[allow(clippy::too_many_arguments)]
fn try_stage_cross_format_texture_copy<B>(
    dst_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_sub: u32,
    dst_origin: [u32; 3],
    src_desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_sub: u32,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
    allocate: impl FnOnce(u64) -> Option<B>,
    record: impl FnOnce(&StagedCopyPlan, B),
) -> bool {
    let Some(plan) = plan_staged_texture_copy(
        dst_desc,
        dst_sub,
        dst_origin,
        src_desc,
        src_sub,
        source_box,
        block,
    ) else {
        note_refused_staged_texture_copy(
            src_desc.Format.0,
            dst_desc.Format.0,
            src_sub,
            dst_sub,
            dst_origin,
            source_box,
        );
        return false;
    };
    let Some(through) = allocate(plan.buffer_bytes) else {
        note_no_buffer_staged_texture_copy(
            plan.buffer_bytes,
            src_desc.Format.0,
            dst_desc.Format.0,
        );
        return false;
    };
    record_staged_copy(STAGED_COPY_STAGED);
    record(&plan, through);
    true
}

/// Copies a subresource region between two incompatible-family textures of the
/// same block layout (`BC3 <-> BC7`, `BC1 <-> BC4`, `D32_FLOAT -> RGBA8`, etc.)
/// via a transient `DEFAULT` buffer (`COMMON -> COPY_DEST -> COPY_SOURCE`),
/// retired via `HostList::keep`. Preserves BC's `bracket_title_copy` and Loom
/// barrier flushing; returns `false` on staging failure to fall back to direct.
#[allow(clippy::too_many_arguments)]
fn stage_cross_format_texture_copy(
    list: &crate::host::HostList,
    dst: TextureCopySide<'_>,
    dst_origin: [u32; 3],
    src: TextureCopySide<'_>,
    src_copy: &std::sync::Arc<crate::resource::HostTexture>,
    source_box: Option<[u32; 6]>,
    block: BlockLayout,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION,
        D3D12_TEXTURE_COPY_LOCATION_0, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
    };

    try_stage_cross_format_texture_copy(
        dst.desc,
        dst.subresource,
        dst_origin,
        src.desc,
        src.subresource,
        source_box,
        block,
        |bytes| crate::host::host().and_then(|host| host.uav_buffer(crate::hostmem::Pool::Bind, bytes)),
        |plan, through| {
            crate::host::name(&through, || {
                format!(
                    "staged copy {}x{}x{} f{} to f{}",
                    plan.src_footprint.Footprint.Width,
                    plan.src_footprint.Footprint.Height,
                    plan.src_footprint.Footprint.Depth,
                    src.desc.Format.0,
                    dst.desc.Format.0
                )
            });
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::debug!(
                    src_format = src.desc.Format.0,
                    dst_format = dst.desc.Format.0,
                    width = plan.src_footprint.Footprint.Width,
                    height = plan.src_footprint.Footprint.Height,
                    depth = plan.src_footprint.Footprint.Depth,
                    bytes = plan.buffer_bytes,
                    "copies: staged incompatible texture copy through intermediate buffer (said once)"
                );
            });

            #[cfg(feature = "diagnostics")]
            if crate::texture::title_written(src.host) {
                crate::texture::used(src.title);
            }
            uses(list, src.title, COPY_SOURCE);
            let copy_bracket = crate::barriers::bracket_title_copy(list, src_copy, Some(src.subresource));
            uses(list, dst.title, COPY_DEST);
            crate::texture::host_written(dst.title);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!(
                    "staged copy to {:?} {}x{} f{} sub {} at {},{},{} from {:?} f{} sub {} box {:?} ({} bytes)",
                    dst.title,
                    dst.desc.Width,
                    dst.desc.Height,
                    dst.desc.Format.0,
                    dst.subresource,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    src.title,
                    src.desc.Format.0,
                    src.subresource,
                    plan.src_box,
                    plan.buffer_bytes
                )
            });

            list.mark_gpu_work();
            let flushed_by_loom = crate::barriers::loom_flush_with_textures(list, &copy_bracket.0);
            if !flushed_by_loom {
                crate::barriers::loom_work(list);
                crate::barriers::record_textures7_for_list(list, &copy_bracket.0);
            }
            // SAFETY: `list` is an open host command list; `src.host` and `dst.host`
            // are live textures; `through` is a newly allocated `DEFAULT` buffer in
            // `COMMON` state sized to `plan.buffer_bytes`, kept alive on `list` via
            // `list.keep(&through)` until list reset after GPU completion;
            // `transmute_copy` borrows the live COM pointers without changing refcounts;
            // `plan.src_box` and `dst_origin` were validated against both subresources.
            unsafe {
                let stage_dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&through),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: plan.src_footprint,
                    },
                };
                let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(src.host),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: src.subresource,
                    },
                };
                let stage_src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&through),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: plan.dst_footprint,
                    },
                };
                let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(dst.host),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: dst.subresource,
                    },
                };
                let src_box_ptr = plan.src_box.as_ref().map(|b| b as *const D3D12_BOX);
                crate::barriers::transition_buffer_enhanced7_for_list(
                    list,
                    &through,
                    crate::barriers::SYNC_ALL,
                    crate::barriers::SYNC_COPY,
                    crate::barriers::ACCESS_COMMON,
                    crate::barriers::ACCESS_COPY_DEST,
                );
                list.list
                    .CopyTextureRegion(&stage_dst, 0, 0, 0, &src_loc, src_box_ptr);
                crate::barriers::transition_buffer_enhanced7_for_list(
                    list,
                    &through,
                    crate::barriers::SYNC_COPY,
                    crate::barriers::SYNC_COPY,
                    crate::barriers::ACCESS_COPY_DEST,
                    crate::barriers::ACCESS_COPY_SOURCE,
                );
                list.list.CopyTextureRegion(
                    &dst_loc,
                    dst_origin[0],
                    dst_origin[1],
                    dst_origin[2],
                    &stage_src,
                    None,
                );
            }
            if !copy_bracket.1.is_empty() {
                list.keep(src.host);
                if !crate::barriers::loom_push_textures(list, &copy_bracket.1) {
                    crate::barriers::record_textures7_for_list(list, &copy_bracket.1);
                }
            }
            list.keep(&through);
        },
    )
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    // SAFETY: the title passes both locations (null is tolerated).
    let (Some(&dst), Some(&src)) = (unsafe { dst.as_ref() }, unsafe { src.as_ref() }) else {
        return;
    };
    // SAFETY: `source_box` is null or a valid `[u32; 6]` (`D3D12_BOX`).
    let box_val = unsafe { source_box.as_ref().copied() };
    if try_split_state(this, |enc| {
        enc.push_copy_texture_region(crate::encode::CopyTexArgs {
            dst,
            x,
            y,
            z,
            src,
            source_box: box_val,
        });
    }) {
        return;
    }
    let Some(list) = ensure_host(this) else {
        return;
    };
    copy_texture_region_on(list, dst, x, y, z, src, box_val);
}

pub(crate) fn copy_texture_region_on(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: Option<[u32; 6]>,
) {
    list.leave_mesh_pipeline();
    use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    let source_box_ptr = source_box.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        // Texture-to-buffer readback writes a private staging readback buffer (copied to
        // title memory on `larp-relay` after the list runs), never an indirect-arg buffer.
        // Texture to buffer: a read back. The list copies the texels
        // into a host buffer of ours; once it has run they go to the
        // title's buffer (`HostList::defer_read_back`).
        // The title reads two tiny float targets back every frame (5x1
        // and 1x1 RGBA32F, 80 and 16 bytes: one run), and read a buffer
        // nobody wrote.
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let made = read_back(list, dst, x, y, z, src, source_box_ptr);
        if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                return;
            }
            let source = crate::resource::host_resource(src.resource).map(|r| {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
            });
            tracing::debug!(
                copies = n,
                made = ?made,
                source = ?source,
                source_kind = src.kind,
                destination_kind = dst.kind,
                destination_offset = dst.footprint.offset,
                destination_bytes = ?dst.footprint.bytes(),
                "copies: a texture to buffer copy (a read back)"
            );
        }
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let mut from = src;
    let _upload; // keeps the source alive while this call records it
    let _src_copy; // keeps the source `HostTexture` alive for texture-to-texture copies
    let mut copy_bracket = (Vec::new(), Vec::new());
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == FOOTPRINT {
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // Memory the GPU owns: from its host copy, on the card.
        let (buffer, offset) = if crate::regions::owned(data as usize, bytes as usize) {
            let Some(placed) = owned_footprint_source(list, host, data as u64, bytes) else {
                return;
            };
            placed
        } else {
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            if crate::hairtables::note_copy_texture_region(dst.kind == FOOTPRINT, dst.resource as usize) {
                // Snapshot hair-color LUT uploads at recording before the title can reuse
                // source rows for the next frame (#4932).
                let src_readable = crate::pieces::readable(
                    data as u64,
                    bytes,
                    crate::pieces::Reader::Fill,
                ) as *const u8;
                // SAFETY: `staging` is a live mapped upload buffer sized for `bytes`.
                let dst_slice = unsafe { std::slice::from_raw_parts_mut(staging, bytes as usize) };
                if !crate::host::read_into(src_readable, dst_slice) {
                    list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
                }
            } else {
                list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            }
            (buffer, 0)
        };
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint.offset = offset;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + offset, bytes));
        }
        _upload = buffer;
    } else {
        let Some(src_copy) = crate::resource::host_copy(src.resource) else {
            return;
        };
        let texture = &src_copy.texture;
        if to.as_raw() == texture.as_raw() {
            if let (Some(dst_sub), Some(src_sub)) =
                (copy_location_subresource(&dst), copy_location_subresource(&src))
                && same_subresource_copy_conflicts(dst_sub, src_sub, x, y, z, source_box)
            {
                return;
            }
        } else if let (Some(dst_sub), Some(src_sub)) =
            (copy_location_subresource(&dst), copy_location_subresource(&src))
        {
            let src_fmt = u32::try_from(src_copy.desc_meta().1).unwrap_or(0);
            let dst_fmt = crate::resource::host_copy(dst.resource)
                .and_then(|c| u32::try_from(c.desc_meta().1).ok())
                .unwrap_or(0);
            match texture_copy_route(src_fmt, dst_fmt) {
                TextureCopyRoute::Direct => {}
                TextureCopyRoute::Staged(block) => {
                    // SAFETY: `to` and `texture` are live D3D12 texture resources.
                    let (dst_desc, src_desc) = unsafe { (to.GetDesc(), texture.GetDesc()) };
                    if stage_cross_format_texture_copy(
                        list,
                        TextureCopySide {
                            title: dst.resource,
                            host: to,
                            desc: &dst_desc,
                            subresource: dst_sub,
                        },
                        [x, y, z],
                        TextureCopySide {
                            title: src.resource,
                            host: texture,
                            desc: &src_desc,
                            subresource: src_sub,
                        },
                        &src_copy,
                        source_box,
                        block,
                    ) {
                        return;
                    }
                }
                TextureCopyRoute::Incompatible => {
                    note_incompatible_texture_copy(src_fmt, dst_fmt);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        copy_bracket = crate::barriers::bracket_title_copy(list, &src_copy, Some(src.footprint.offset as u32));
        from.resource = texture.as_raw().cast_const().cast();
        _src_copy = src_copy;
    }
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let mut to_location = dst;
    to_location.resource = to.as_raw().cast_const().cast();
    let host_box = (!source_box_ptr.is_null()).then(|| source_box_ptr.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                dst.resource,
                d.Width,
                d.Height,
                d.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == FOOTPRINT).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => list.note_read(text, range),
            None => list.note_op(text),
        }
    }
    const _: () = {
        assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        assert!(
            std::mem::offset_of!(CopyLocation, footprint)
                == std::mem::offset_of!(D3D12_TEXTURE_COPY_LOCATION, Anonymous)
        );
        assert!(std::mem::offset_of!(crate::resource::PlacedFootprint, offset) == 0);
        assert!(size_of::<[u32; 6]>() == size_of::<D3D12_BOX>());
        assert!(align_of::<[u32; 6]>() == align_of::<D3D12_BOX>());
    };
    list.mark_gpu_work();
    let flushed_by_loom = crate::barriers::loom_flush_with_textures(list, &copy_bracket.0);
    if !flushed_by_loom {
        crate::barriers::loom_work(list);
        crate::barriers::record_textures7_for_list(list, &copy_bracket.0);
    }
    // SAFETY: an open list; both locations in the host's layout, naming
    // live resources; the box is the title's (same layout).
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to_location).cast(),
            x,
            y,
            z,
            (&raw const from).cast(),
            host_box,
        )
    };
    if !copy_bracket.1.is_empty() {
        if let Some(src_tex) = crate::resource::host_resource(src.resource) {
            list.keep(src_tex);
            if !crate::barriers::loom_push_textures(list, &copy_bracket.1) {
                crate::barriers::record_textures7_for_list(list, &copy_bracket.1);
            }
        } else {
            crate::barriers::record_textures7_for_list(list, &copy_bracket.1);
        }
    }
}

/// The buffer and offset a buffer-to-texture copy reads `bytes` of title
/// memory at `data` from, memory the GPU owns: its host copy, where the
/// offset suits a placed footprint (512 bytes); else a buffer of the list's
/// own the bytes are first copied into on the card. `None` (said once) if
/// there is no host copy.
fn owned_footprint_source(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: u64,
    bytes: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    let Some(shadow) = crate::shadow::find(data, bytes).filter(|s| s.left(data) >= bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    shadow.refresh(list, data, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, data as usize, bytes as usize);
    let at = shadow.offset(data);
    crate::barriers::buffer_and_texture_copy_before(list, Some(&shadow.buffer), None, &[]);
    if at.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((shadow.buffer.clone(), at));
    }
    let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    // SAFETY: an open list; the range lies in the live copy (checked
    // above); `through` is fresh, so in the common state until this copy.
    list.mark_gpu_work();
    unsafe {
        list.list.CopyBufferRegion(&through, 0, &shadow.buffer, at, bytes);
        crate::barriers::transition_buffer_enhanced7(
            &list.list7,
            &through,
            crate::barriers::SYNC_COPY,
            crate::barriers::SYNC_COPY,
            crate::barriers::ACCESS_COPY_DEST,
            crate::barriers::ACCESS_COPY_SOURCE,
        );
    }
    list.keep(&through);
    Some((through, 0))
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    let host = crate::host::host().ok_or("no host")?;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    let extent = if host_box.is_some() {
        // SAFETY: non-null title source box has 6 u32 fields.
        let [left, top, front, right, bottom, back] = unsafe { source_box.read() };
        let extent = [
            right.checked_sub(left).ok_or("an inverted source box")?,
            bottom.checked_sub(top).ok_or("an inverted source box")?,
            back.checked_sub(front).ok_or("an inverted source box")?,
        ];
        if extent.contains(&0) {
            return Ok(());
        }
        Some(extent)
    } else {
        None
    };
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    let source_box_layout = extent.map(|extent| {
        // SAFETY: source host texture is held above.
        let format = unsafe { texture.GetDesc() }.Format.0 as u32;
        (format, extent)
    });
    let (footprint, size, dst_offset, layout) = dst
        .footprint
        .host_rows_at([x, y, z], source_box_layout)
        .ok_or("an unsupported readback format, corner, or footprint")?;
    let bytes = layout.title_bytes as u64;
    let data = buffer_range(
        dst.resource,
        dst.footprint
            .offset
            .checked_add(dst_offset)
            .ok_or("a destination outside its buffer")?,
        bytes,
    )
    .ok_or("a destination outside its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves it: the texels
    // go to title memory.
    crate::bufobj::destination(data as usize, bytes as usize);
    // Memory the GPU owns: straight into its host copy, on the card, where
    // the title's rows are pitched as the host's and the offset suits a
    // placed footprint; else not made (said once).
    let owned = if crate::regions::owned(data as usize, bytes as usize) {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        let full_bytes = dst.footprint.bytes().ok_or("an unsupported readback format or footprint")?;
        let full_data = buffer_range(dst.resource, dst.footprint.offset, full_bytes)
            .ok_or("a destination outside its buffer")?;
        let mut title = dst.footprint;
        title.offset = 0;
        let copy = crate::shadow::find(full_data as u64, full_bytes)
            .filter(|s| s.left(full_data as u64) >= full_bytes);
        let geom_ok = if (x, y, z) == (0, 0, 0) {
            title == footprint
        } else {
            title.same_pitch_and_format(&footprint)
        };
        let Some(copy) = copy.filter(|c| {
            geom_ok
                && c.offset(full_data as u64)
                    .is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        }) else {
            crate::regions::refused(crate::regions::Refused::ReadBack, data as usize, bytes as usize);
            return Err("into memory the GPU owns, with rows or an offset the host cannot copy to");
        };
        copy.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, bytes as u64));
        copy.gpu_writes(list, data as u64, bytes);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(data as usize, 0, bytes as usize);
        title.offset = copy.offset(full_data as u64);
        Some((copy.buffer.clone(), title))
    } else {
        None
    };
    if let Some((buffer, placed)) = owned {
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        let (to_copy, back_from_copy) = crate::resource::host_copy(src.resource)
            .map(|copy| crate::barriers::bracket_title_copy(list, &copy, Some(src.footprint.offset as u32)))
            .unwrap_or_default();
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = buffer.as_raw().cast_const().cast();
        to.footprint = placed;
        // Source texture is already in `COPY_SOURCE` via the title's barrier (or bracketed
        // above for DCC-compressed `SHADER_RESOURCE`); fuse the scoped host shadow buffer
        // barrier, any texture bracket, and pending Loom barriers into one `Barrier()` call.
        crate::barriers::buffer_and_texture_copy_before(list, None, Some(&buffer), &to_copy);
        list.mark_gpu_work();
        // SAFETY: an open list; both locations in the host's layout, naming
        // a live texture and the live host copy, which the list keeps; the
        // footprint and `(x, y, z)` lie in the copy (checked above); the box is the
        // title's.
        unsafe {
            list.list
                .CopyTextureRegion((&raw const to).cast(), x, y, z, (&raw const from).cast(), host_box)
        };
        if !back_from_copy.is_empty() {
            list.keep(texture);
            if !crate::barriers::loom_push_textures(list, &back_from_copy) {
                crate::barriers::record_textures7(&list.list7, &back_from_copy);
            }
        }
        crate::barriers::buffer_copy_after(list, None, Some(&buffer));
        return Ok(());
    }
    let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size).ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(src.resource);
    }
    uses(list, src.resource, COPY_SOURCE);
    let (to_copy, back_from_copy) = crate::resource::host_copy(src.resource)
        .map(|copy| crate::barriers::bracket_title_copy(list, &copy, Some(src.footprint.offset as u32)))
        .unwrap_or_default();
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        let crate::resource::ReadBackLayout { row, rows, depth, .. } = layout;
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {depth} slices of {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    list.mark_gpu_work();
    if !crate::barriers::loom_flush_with_textures(list, &to_copy) {
        crate::barriers::loom_work(list);
        crate::barriers::record_textures7(&list.list7, &to_copy);
    }
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    if !back_from_copy.is_empty() {
        list.keep(texture);
        if !crate::barriers::loom_push_textures(list, &back_from_copy) {
            crate::barriers::record_textures7(&list.list7, &back_from_copy);
        }
    }
    list.defer_read_back(buffer, data, layout);
    Ok(())
}

/// What a copy of flattened `subresource` of a title-managed texture needs
/// from the barriers, by the subresource's current host layout (`None` where
/// the lookup found no such subresource).
enum CopyBracket {
    /// `subresource` names no subresource of the texture: no copy is recorded.
    Invalid,
    /// Its layout already holds the copy's read: no layout bracket.
    Unbracketed,
    /// Its layout must be taken to COPY_SOURCE (from this one) and back.
    Around(u32),
}

fn copy_bracket(layout: Option<u32>) -> CopyBracket {
    match layout {
        None => CopyBracket::Invalid,
        Some(layout) if crate::barriers::holds(layout, crate::barriers::ACCESS_COPY_SOURCE) => {
            CopyBracket::Unbracketed
        }
        Some(layout) => CopyBracket::Around(layout),
    }
}

/// The title's copy of a readback item's level, where it states it
/// (`gctx_copy_from_texture_memory_q`, `crate::copyback::buffers`
/// `item_copy`): subresource `subresource` of title texture `resource` into
/// the item's block `buffer` at `footprint`, recorded in title list `this`
/// where it stands, as a read back of [`copy_texture_region`]'s.
/// False if there is no list or host copy, or if `subresource` names no
/// subresource of the texture.
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(copy) = crate::resource::host_copy(resource) else {
        return false;
    };
    exit_split_mode_this(this);
    let Some(list) = ensure_host(this) else {
        return false;
    };
    let texture = &copy.texture;
    let title = copy.rest().is_none();
    let bracket = if title {
        let Some((layout, from_in_list)) = list.layout_of_now_sourced(&copy, subresource) else {
            return false;
        };
        match copy_bracket(Some(layout)) {
            CopyBracket::Invalid => return false,
            CopyBracket::Unbracketed if from_in_list && crate::barriers::scoped_copy_barriers() => {
                crate::barriers::texture_copy_same_layout(
                    texture,
                    [subresource, 0, 0, 0, 0, 0],
                    layout,
                    crate::rt::active(),
                )
            }
            CopyBracket::Unbracketed => None,
            CopyBracket::Around(l) => Some(crate::barriers::around(
                texture,
                [subresource, 0, 0, 0, 0, 0],
                l,
                crate::barriers::ACCESS_COPY_SOURCE,
            )),
        }
    } else {
        None
    };
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(resource);
    }
    uses(list, resource, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    list.mark_gpu_work();
    match &bracket {
        Some([there, _]) => {
            let slice = std::slice::from_ref(there);
            if !crate::barriers::loom_flush_with_textures(list, slice) {
                crate::barriers::loom_work(list);
                crate::barriers::record_textures7_for_list(list, slice);
            }
        }
        None if title => crate::barriers::wait(list, crate::barriers::Wait::TextureCopyBefore),
        None => crate::barriers::loom_work(list),
    }
    // SAFETY: an open list; a live texture and our buffer, which the list
    // keeps until it is reset; the footprint lies in the buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    match &bracket {
        Some([_, back]) => {
            list.keep(texture);
            let slice = std::slice::from_ref(back);
            if !crate::barriers::loom_push_textures(list, slice) {
                crate::barriers::record_textures7_for_list(list, slice);
            }
        }
        None if title => crate::barriers::wait(list, crate::barriers::Wait::TextureCopyAfter),
        None => {}
    }
    list.keep(buffer);
    true
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve");
    if try_split_state(this, |enc| {
        enc.cur.ops.push(crate::encode::EncodeOp::Resolve {
            dst: dst as usize,
            dst_sub,
            src: src as usize,
            src_sub,
            format,
        });
    }) {
        return;
    }
    if let Some(list) = ensure_host(this) {
        resolve_on(list, dst, dst_sub, src, src_sub, format);
    }
}

fn resolve_extent(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    shape: [u32; 3],
    sub: u32,
) -> Result<[i32; 2], &'static str> {
    if !crate::barriers::subresource_in_range(shape, crate::barriers::WHOLE, sub) {
        return Err("subresource index out of range");
    }
    let mip = sub % shape[0];
    const OVERFLOW: &str = "resolve extent overflow";
    let width = desc.Width.checked_shr(mip).ok_or(OVERFLOW)?;
    let height = desc.Height.checked_shr(mip).ok_or(OVERFLOW)?;
    Ok([
        i32::try_from(width.max(1)).map_err(|_| OVERFLOW)?,
        i32::try_from(height.max(1)).map_err(|_| OVERFLOW)?,
    ])
}

#[derive(Debug, PartialEq)]
enum ResolveDispatch {
    Full,
    Region(windows::Win32::Foundation::RECT),
}

fn resolve_dispatch(
    dst: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    dst_shape: [u32; 3],
    dst_sub: u32,
    src: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    src_shape: [u32; 3],
    src_sub: u32,
) -> Result<ResolveDispatch, &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

    if src.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || dst.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
    {
        return Err("non-Texture2D resource");
    }
    if src.SampleDesc.Count <= 1 || dst.SampleDesc.Count != 1 {
        return Err("invalid MSAA sample counts");
    }
    let dst_extent = resolve_extent(dst, dst_shape, dst_sub)?;
    let src_extent = resolve_extent(src, src_shape, src_sub)?;
    if dst.Width == src.Width
        && dst.Height == src.Height
        && dst.DepthOrArraySize == src.DepthOrArraySize
        && dst_extent == src_extent
    {
        return Ok(ResolveDispatch::Full);
    }
    Ok(ResolveDispatch::Region(windows::Win32::Foundation::RECT {
        left: 0,
        top: 0,
        right: dst_extent[0].min(src_extent[0]),
        bottom: dst_extent[1].min(src_extent[1]),
    }))
}

pub(crate) fn resolve_on(
    list: &crate::host::HostList,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    crate::barriers::loom_work(list);
    if let (Some(to), Some(from)) = (
        crate::resource::host_copy(dst),
        crate::resource::host_copy(src),
    ) {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOLVE_MODE_AVERAGE;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // SAFETY: both host copies own their live textures.
        let (a, b) = unsafe { (to.texture.GetDesc(), from.texture.GetDesc()) };
        let dispatch = match resolve_dispatch(&a, to.shape(), dst_sub, &b, from.shape(), src_sub) {
            Ok(dispatch) => dispatch,
            Err(reason) => {
                static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                static ONCE: std::sync::Once = std::sync::Once::new();
                SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ONCE.call_once(|| {
                    tracing::warn!(
                        ?dst, dst_sub, ?src, src_sub,
                        "resolve: skipped due to {reason} (said once)"
                    );
                });
                return;
            }
        };
        uses(list, dst, RESOLVE_DEST);
        uses(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        list.mark_gpu_work();
        let (to, from) = (&to.texture, &from.texture);
        let format = if crate::resource::stands_in(dst) {
            a.Format
        } else {
            DXGI_FORMAT(format as i32)
        };
        // SAFETY: the open list holds both textures. `resolve_dispatch` checked
        // the subresources and bounded any region by both selected mips.
        unsafe {
            match dispatch {
                ResolveDispatch::Full => list
                    .list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format),
                ResolveDispatch::Region(rect) => list.list7.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                ),
            }
        }
    }
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// Validates `(count, rects)` for `ClearRenderTargetView`/`ClearDepthStencilView`:
/// returns `None` if `count > 0 && rects.is_null()` (D3D12-invalid; must not
/// silently fall back to a full-surface clear + discard).
#[inline]
fn clear_rects_arg<'a>(
    count: u32,
    rects: *const Rect,
) -> Option<Option<&'a [windows::Win32::Foundation::RECT]>> {
    if count == 0 {
        return Some(None);
    }
    if rects.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` rectangles, laid out as the host's.
    Some(Some(unsafe {
        std::slice::from_raw_parts(rects.cast::<windows::Win32::Foundation::RECT>(), count as usize)
    }))
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    let Some(record) = crate::descriptor::rtv_record(handle) else {
        return;
    };
    // SAFETY: the title passes four floats (null is tolerated).
    let Some(&color) = (unsafe { color.as_ref() }) else {
        return;
    };
    let Some(rects) = clear_rects_arg(count, rects) else {
        return;
    };
    if try_split_state_boundary(this, |enc| enc.push_clear_rtv(record, color, rects)) {
        return;
    }
    let Some(list) = ensure_host(this) else {
        return;
    };
    clear_rtv_on(list, record, &color, rects);
}

#[inline(always)]
fn canonicalize_clear_f32(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline(always)]
const fn clear_fast_on() -> bool {
    true
}

pub(crate) fn clear_rtv_on(
    list: &crate::host::HostList,
    record: crate::descriptor::RtvRecord,
    color: &[f32; 4],
    rects: Option<&[windows::Win32::Foundation::RECT]>,
) {
    crate::barriers::loom_work(list);
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    let fast = clear_fast_on();
    let canonical = if fast {
        [
            canonicalize_clear_f32(color[0]),
            canonicalize_clear_f32(color[1]),
            canonicalize_clear_f32(color[2]),
            canonicalize_clear_f32(color[3]),
        ]
    } else {
        *color
    };
    #[cfg(feature = "diagnostics")]
    let count = rects.map_or(0, <[windows::Win32::Foundation::RECT]>::len);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear colour of {:#x} {}x{} f{} to {canonical:?}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || format!("colour to {canonical:?}, {count} rectangles"));
    const RENDER_TARGET: u32 = 0x4;
    let desc = record.desc();
    let rtv = host.rtv(0, Some(texture), desc.as_ref());
    list.leave_mesh_pipeline();
    list.mark_gpu_clear_work();
    let mut halved_stack = [windows::Win32::Foundation::RECT::default(); 16];
    let mut halved_vec = Vec::new();
    let clear_rects = match rects {
        Some(rs) if crate::ui_half::is_halved(texture) => {
            if rs.len() <= halved_stack.len() {
                for (dst, src) in halved_stack[..rs.len()].iter_mut().zip(rs) {
                    *dst = crate::ui_half::scissor(src);
                }
                Some(&halved_stack[..rs.len()])
            } else {
                halved_vec.extend(rs.iter().map(crate::ui_half::scissor));
                Some(halved_vec.as_slice())
            }
        }
        other => other,
    };
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        uses(list, record.resource, RENDER_TARGET);
        if fast && clear_rects.is_none() {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_DISCARD_REGION, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RTV_DIMENSION_TEXTURE2D,
                D3D12_RTV_DIMENSION_TEXTURE2DMS,
            };
            let tex_desc = texture.GetDesc();
            if tex_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D {
                match desc.as_ref() {
                    None if tex_desc.MipLevels == 1 && tex_desc.DepthOrArraySize == 1 => {
                        list.list.DiscardResource(texture, None);
                    }
                    Some(d) if d.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D => {
                        let t2 = d.Anonymous.Texture2D;
                        if t2.PlaneSlice == 0 && t2.MipSlice < u32::from(tex_desc.MipLevels) {
                            let region = D3D12_DISCARD_REGION {
                                NumRects: 0,
                                pRects: std::ptr::null(),
                                FirstSubresource: t2.MipSlice,
                                NumSubresources: 1,
                            };
                            list.list.DiscardResource(texture, Some(&region));
                        }
                    }
                    Some(d) if d.ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS && tex_desc.DepthOrArraySize == 1 => {
                        list.list.DiscardResource(texture, None);
                    }
                    _ => {}
                }
            }
        }
        list.list.ClearRenderTargetView(rtv, &canonical, clear_rects);
        if crate::barriers::discard_zero::dag_overwrite_elide_enabled() {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_RTV_DIMENSION_TEXTURE2D, D3D12_RTV_DIMENSION_TEXTURE2DMS,
            };
            use windows::core::Interface;
            let res = texture.as_raw() as usize;
            let full_rtv_desc = match desc.as_ref() {
                None => true,
                Some(d) => match d.ViewDimension {
                    D3D12_RTV_DIMENSION_TEXTURE2D => {
                        let t2 = d.Anonymous.Texture2D;
                        t2.MipSlice == 0 && t2.PlaneSlice == 0
                    }
                    D3D12_RTV_DIMENSION_TEXTURE2DMS => true,
                    _ => false,
                },
            };
            let mut proven = 0usize;
            // Any full-RT `ClearRenderTargetView` overwrites 100% of every channel
            // regardless of the title's clear color (alpha=1.0, sky/ambient values, etc.).
            if full_rtv_desc {
                let tex_desc = texture.GetDesc();
                let rects_cover_full = match clear_rects {
                    None => true,
                    Some([r]) => {
                        r.left <= 0
                            && r.top <= 0
                            && r.right >= tex_desc.Width as i32
                            && r.bottom >= tex_desc.Height as i32
                    }
                    Some(_) => false,
                };
                if tex_desc.MipLevels == 1
                    && tex_desc.DepthOrArraySize == 1
                    && tex_desc.SampleDesc.Count == 1
                    && rects_cover_full
                {
                    proven = crate::barriers::graph::record_full_overwrite_clear_on(
                        list,
                        res,
                        tex_desc.Format.0 as u32,
                        crate::barriers::WHOLE,
                        (tex_desc.Width as u32, tex_desc.Height),
                        tex_desc.SampleDesc.Count,
                        clear_rects.map_or(0, <[windows::Win32::Foundation::RECT]>::len),
                        rects_cover_full,
                        true,
                        true,
                    );
                }
            }
            if proven == 0 {
                crate::barriers::graph::taint_pending_discards_for_resource_on(list, res);
            }
        }
    }
}

/// Depth (1) and stencil (2) bits accepted by `ClearDepthStencilView`.
/// Zero means neither plane is cleared and the call is a D3D12-invalid no-op.
fn dsv_clear_flags(flags: u32) -> Option<i32> {
    let clear = (flags & 3) as i32;
    (clear != 0).then_some(clear)
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    if dsv_clear_flags(flags).is_none() {
        return;
    }
    let Some(record) = crate::descriptor::dsv_record(handle) else {
        return;
    };
    let Some(rects) = clear_rects_arg(count, rects) else {
        return;
    };
    if try_split_state_boundary(this, |enc| enc.push_clear_dsv(record, flags, depth, stencil, rects)) {
        return;
    }
    let Some(list) = ensure_host(this) else {
        return;
    };
    clear_dsv_on(list, record, flags, depth, stencil, rects);
}

pub(crate) fn clear_dsv_on(
    list: &crate::host::HostList,
    record: crate::descriptor::RtvRecord,
    flags: u32,
    depth: f32,
    stencil: u8,
    rects: Option<&[windows::Win32::Foundation::RECT]>,
) {
    crate::barriers::loom_work(list);
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource(record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    let count = rects.map_or(0, <[windows::Win32::Foundation::RECT]>::len);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        format!(
            "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
            record.resource as usize, d.Width, d.Height, d.Format.0
        )
    });
    #[cfg(feature = "diagnostics")]
    crate::passrec::clear(list, record.resource as usize, || {
        format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
    });
    const DEPTH_WRITE: u32 = 0x10;
    uses(list, record.resource, DEPTH_WRITE);
    if crate::resource::depth_and_unordered(record.resource) {
        crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let Some(clear_flags) = dsv_clear_flags(flags) else {
        return;
    };
    let depth = if clear_fast_on() { canonicalize_clear_f32(depth) } else { depth };
    let depth_desc = record.depth_desc();
    let dsv = host.dsv(texture, depth_desc.as_ref());
    list.leave_mesh_pipeline();
    list.mark_gpu_clear_work();
    let mut halved_stack = [windows::Win32::Foundation::RECT::default(); 16];
    let mut halved_vec = Vec::new();
    let clear_rects = match rects {
        Some(rs) if crate::ui_half::is_halved(texture) => {
            if rs.len() <= halved_stack.len() {
                for (dst, src) in halved_stack[..rs.len()].iter_mut().zip(rs) {
                    *dst = crate::ui_half::scissor(src);
                }
                Some(&halved_stack[..rs.len()])
            } else {
                halved_vec.extend(rs.iter().map(crate::ui_half::scissor));
                Some(halved_vec.as_slice())
            }
        }
        other => other,
    };
    // SAFETY: an open list, a fresh view of a live texture.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags), depth, stencil, clear_rects);
        if crate::barriers::discard_zero::dag_overwrite_elide_enabled() {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_DSV_DIMENSION_TEXTURE2D, D3D12_DSV_DIMENSION_TEXTURE2DMS,
                D3D12_DSV_FLAG_NONE,
            };
            use windows::core::Interface;
            let res = texture.as_raw() as usize;
            let full_dsv_desc = match depth_desc.as_ref() {
                None => true,
                Some(d) if d.Flags == D3D12_DSV_FLAG_NONE => match d.ViewDimension {
                    D3D12_DSV_DIMENSION_TEXTURE2D => d.Anonymous.Texture2D.MipSlice == 0,
                    D3D12_DSV_DIMENSION_TEXTURE2DMS => true,
                    _ => false,
                },
                Some(_) => false,
            };
            let mut proven = 0usize;
            // Any full-plane `ClearDepthStencilView` overwrites 100% of depth/stencil
            // pixels regardless of clear depth (e.g. 1.0 or reverse-Z 0.0).
            if full_dsv_desc {
                let tex_desc = texture.GetDesc();
                let fmt = tex_desc.Format.0 as u32;
                let full_planes = !crate::barriers::discard_zero::is_depth_stencil_with_stencil(fmt)
                    || (clear_flags & 3) == 3;
                let rects_cover_full = match clear_rects {
                    None => true,
                    Some([r]) => {
                        r.left <= 0
                            && r.top <= 0
                            && r.right >= tex_desc.Width as i32
                            && r.bottom >= tex_desc.Height as i32
                    }
                    Some(_) => false,
                };
                if tex_desc.MipLevels == 1
                    && tex_desc.DepthOrArraySize == 1
                    && tex_desc.SampleDesc.Count == 1
                    && full_planes
                    && rects_cover_full
                {
                    proven = crate::barriers::graph::record_full_overwrite_clear_on(
                        list,
                        res,
                        fmt,
                        crate::barriers::WHOLE,
                        (tex_desc.Width as u32, tex_desc.Height),
                        tex_desc.SampleDesc.Count,
                        clear_rects.map_or(0, <[windows::Win32::Foundation::RECT]>::len),
                        rects_cover_full,
                        true,
                        true,
                    );
                }
            }
            if proven == 0 {
                crate::barriers::graph::taint_pending_discards_for_resource_on(list, res);
            }
        }
    };
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: copy memory");
    if dst == 0 || src == 0 || len == 0 {
        return;
    }
    exit_split_mode_this(this);
    if let Some(list) = ensure_host(this) {
        list.bump_indirect_epoch();
        if !copy_owned(list, dst, src, len) {
            let len = len as usize;
            list.defer(move || {
                if crate::texture::committed(src as *const u8, len)
                    && crate::texture::committed(dst as *const u8, len)
                {
                    // SAFETY: both ranges are committed title memory.
                    unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
                }
            });
        }
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX` calls since the last report line, by the value of their
/// flags.
#[cfg(feature = "diagnostics")]
static DISPATCH_X: std::sync::Mutex<std::collections::BTreeMap<u32, u64>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Of the `DispatchX` calls with [`USE_THREAD_DIMENSIONS`] that reached the
/// host since the last report line: the threads they asked for and the
/// groups dispatched for them.
#[cfg(feature = "diagnostics")]
static DISPATCH_X_RUN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A `DispatchX` call with [`USE_THREAD_DIMENSIONS`] goes to the host: the
/// threads it asked for and the groups dispatched for it.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dispatch_x(threads: u64, groups: u64) {
    DISPATCH_X_RUN[0].fetch_add(threads, std::sync::atomic::Ordering::Relaxed);
    DISPATCH_X_RUN[1].fetch_add(groups, std::sync::atomic::Ordering::Relaxed);
}

/// The report's line of `DispatchX` calls by flags.
#[cfg(feature = "diagnostics")]
pub(crate) fn dispatch_x_line(frames: f64) {
    let by = std::mem::take(&mut *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()));
    let by: Vec<String> = by.iter().map(|(flags, n)| format!("{flags:#x}: {:.1}", *n as f64 / frames)).collect();
    let [threads, groups] =
        [0, 1].map(|k| DISPATCH_X_RUN[k].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  DispatchX calls per frame by their flags: [{}]; those with bit 5 (x y z count threads) that ran asked for \
         {threads:.1} threads and {groups:.1} groups were dispatched (each count divided by the program's group size, \
         rounded up)",
        by.join(", ")
    );
}

/// `COMPUTE_DISPATCH_INITIATOR.USE_THREAD_DIMENSIONS` in `DispatchX`'s
/// flags: x, y and z count threads, not thread groups; such a dispatch
/// runs the groups that hold the threads it counts.
const USE_THREAD_DIMENSIONS: u32 = 1 << 5;

/// `DispatchX(x, y, z, flags)`: a dispatch with the hardware's
/// `COMPUTE_DISPATCH_INITIATOR` bits in `flags` (the ray-tracing builder
/// dispatches this way). Of them [`USE_THREAD_DIMENSIONS`] is followed;
/// bit 15, waves of 32 lanes, is the program's own.
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: dispatch");
    #[cfg(feature = "diagnostics")]
    {
        *DISPATCH_X.lock().unwrap_or_else(|e| e.into_inner()).entry(flags).or_default() += 1;
    }
    state::dispatch_x(this, x, y, z, flags & USE_THREAD_DIMENSIONS != 0);
}

/// `BeginQuery(heap, type, index)`: an occlusion query runs on the host
/// (`crate::query`).
extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    exit_split_mode_this(this);
    if let Some(host) = ensure_host(this) {
        crate::query::begin(host, heap, kind, index);
    }
}

/// `EndQuery(heap, type, index)`, likewise.
extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    exit_split_mode_this(this);
    if let Some(host) = ensure_host(this) {
        crate::query::end(host, heap, kind, index);
    }
}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Occlusion
/// counts (0) of an occlusion heap are the answers the host counted
/// (`crate::query`), each as it is when this list has run: the lists that
/// counted them ran before it. Otherwise timestamps (type 2) are the GPU
/// clock then; occlusion counts of a heap the layer does not answer say a
/// million samples passed and binary occlusion (1) visible, so nothing is
/// culled by a query.
/// shortcut: timestamps, binary occlusion and pipeline statistics are not
/// run on the host GPU; their results are plausible values, not measured
/// ones (time spans come out as the submission's length). The title
/// resolves none of them.
#[inline]
fn resolve_range_fits(offset: u64, count: u64, stride: u64, size: u64) -> bool {
    if !offset.is_multiple_of(8) {
        return false;
    }
    count
        .checked_mul(stride)
        .and_then(|bytes| offset.checked_add(bytes))
        .is_some_and(|end| end <= size)
}

extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve queries");
    exit_split_mode_this(this);
    use crate::query::{BINARY_OCCLUSION as BINARY, OCCLUSION, PIPELINE_STATISTICS, TIMESTAMP};
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    if let Some((answers, at)) = crate::query::resolved(heap, kind, first, count) {
        if !resolve_range_fits(offset, at.len() as u64, 8, size) {
            return;
        }
        if let Some(list) = ensure_host(this) {
            list.queries().hold(answers);
        }
        for (i, &from) in at.iter().enumerate() {
            // SAFETY: inside the buffer, checked above.
            let to = unsafe { data.add((offset + i as u64 * 8) as usize) };
            defer_write(this, to as u64, Written::Answer(from), 8);
        }
        return;
    }
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    if !resolve_range_fits(offset, u64::from(count), bytes, size) {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _zone = larp_tracy::zone_fine!("list: set pipeline");
    if try_split_state_boundary(this, |enc| enc.push_pipeline(pipeline)) {
        return;
    }
    with_state_only(this, |state| {
        let _ = state.set_pipeline(pipeline);
    });
}

/// Pipeline syncs `(flags, control, address, size)`: the cache
/// write-back or invalidate (vt+0x418 on newer lists) and the wait for
/// earlier work (vt+0x420) of the title's setup lists, and one cache action
/// a list after a texture is created.
/// The title orders no shader write before a read with a sync (it
/// uses barriers). The cache action records nothing (the host's barriers
/// make memory visible).
extern "system" fn sync_cache(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    #[cfg(feature = "diagnostics")]
    if let Some(list) = host_list(this) {
        crate::barriers::sync_seen(list, true, flags, control, "nothing recorded");
    }
    let _ = (this, flags, control);
}

/// The wait for earlier work of the pipeline syncs ([`sync_cache`]): a
/// global barrier ALL / COMMON to ALL / COMMON (`crate::barriers::sync_wait`).
extern "system" fn sync_wait(this: This, flags: u32, control: u32, _address: u64, _size: u64) {
    if !this.is_null() {
        // SAFETY: the title passes one of our lists.
        unsafe { &*this.cast::<List>() }.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if try_split_state(this, |enc| {
        enc.cur.ops.push(crate::encode::EncodeOp::SyncWait { flags, control });
    }) {
        return;
    }
    if let Some(list) = ensure_host(this) {
        sync_wait_on(list, flags, control);
    }
    let _ = (this, flags, control);
}

pub(crate) fn sync_wait_on(list: &crate::host::HostList, flags: u32, control: u32) {
    let recorded = crate::barriers::sync_wait_flags(list, flags, control);
    if recorded.is_some() {
        list.note_barrier_after_write();
        #[cfg(feature = "diagnostics")]
        crate::barriers::title_ordered_indirect(list);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(g) = recorded {
        let desc = format!("a global barrier {}", g.text());
        crate::barriers::sync_seen(list, false, flags, control, &desc);
    } else {
        crate::barriers::sync_seen(list, false, flags, control, "nothing recorded (RO_CACHE_ONLY)");
    }
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions and its per-geometry records there and binds
/// them as root views (and wrote through our old `E_NOTIMPL` as a
/// pointer). The block is ours, from our heap: the list's state is told
/// its range, and a root view bound inside it takes the block's bytes
/// (`crate::draw::State::upload_block`).
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let _zone = larp_tracy::zone_fine!("list: allocate upload");
    // (both 32 bits wide: the upper halves of their registers are not the title's)
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    exit_split_mode_this(this);
    let mut block = take_upload_block(len);
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    // Moving the vector keeps its heap block where it is.
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    list.has_uploads.store(true, std::sync::atomic::Ordering::Relaxed);
    with_state_only(this, |s| s.upload_block(at as u64, size));
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
mod state {
    use super::{
        This, after_direct_draw, try_split_draw, try_split_state, try_split_state_boundary,
        try_split_state_zero_weight,
        with_state, with_state_compute, with_state_only,
    };
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        if try_split_state(this, |enc| enc.push_topology(topology)) {
            return;
        }
        with_state_only(this, |s| s.set_topology(topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        let slice = items(viewports, count);
        if try_split_state(this, |enc| enc.push_viewports(slice)) {
            return;
        }
        // Cached in `State` with dirty-bitmask lazy flush at draw time.
        with_state_only(this, |s| s.set_viewports(slice));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        let slice = items(rects, count);
        if try_split_state(this, |enc| enc.push_scissors(slice)) {
            return;
        }
        with_state_only(this, |s| s.set_scissors(slice));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        // SAFETY: the title passes four floats or null.
        let val = unsafe { factor.as_ref().copied() };
        if try_split_state(this, |enc| enc.push_blend_factor(val)) {
            return;
        }
        with_state_only(this, |s| s.set_blend_factor(val.as_ref()));
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        if try_split_state(this, |enc| enc.push_stencil_ref(reference)) {
            return;
        }
        with_state_only(this, |s| s.set_stencil_ref(reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        if try_split_state(this, |enc| enc.push_depth_bounds(min, max)) {
            return;
        }
        with_state_only(this, |s| s.set_depth_bounds(min, max));
    }
    pub(super) extern "system" fn shading_rate(this: This, base: u32, combiners: *const [u32; 2]) {
        // SAFETY: title passes null or pointer to 2 `D3D12_SHADING_RATE_COMBINER` u32s.
        let comb = unsafe { combiners.as_ref().copied() };
        if try_split_state(this, |enc| enc.push_shading_rate(base, comb)) {
            return;
        }
        with_state_only(this, |s| s.set_shading_rate(base, comb));
    }
    pub(super) extern "system" fn shading_rate_image(this: This, image: This) {
        if try_split_state(this, |enc| enc.push_shading_rate_image(image)) {
            return;
        }
        with_state_only(this, |s| s.set_shading_rate_image(image));
    }
    pub(super) extern "system" fn quad_mask(this: This, mask: u64) {
        if try_split_state(this, |enc| enc.push_quad_mask(mask)) {
            return;
        }
        with_state_only(this, |s| s.set_quad_mask(mask));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        let slice = items(heaps, count);
        if try_split_state(this, |enc| enc.push_heaps(slice)) {
            return;
        }
        with_state_only(this, |s| s.set_heaps(slice));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        if try_split_state_zero_weight(this, |enc| {
            enc.push_table(true, slot, handle, crate::tablefill::noted(handle));
        }) {
            return;
        }
        with_state_only(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _zone = larp_tracy::zone_fine!("list: table");
        if try_split_state_zero_weight(this, |enc| {
            enc.push_table(false, slot, handle, crate::tablefill::noted(handle));
        }) {
            return;
        }
        with_state_only(this, |s| s.set_table(false, slot, handle));
    }
    #[inline(always)]
    fn tables_batch(this: This, compute: bool, entries: *const super::DirectTableEntry, count: usize) {
        if this.is_null() || entries.is_null() || count == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if count > 2 {
            let base = entries.cast::<i8>();
            // SAFETY: `DirectTableEntry` is 24 B, so `count > 2` (>= 72 B) covers +64
            // and `count > 5` (>= 144 B) covers +128; `prefetcht0` never faults.
            unsafe {
                std::arch::x86_64::_mm_prefetch(base.add(64), std::arch::x86_64::_MM_HINT_T0);
                if count > 5 {
                    std::arch::x86_64::_mm_prefetch(base.add(128), std::arch::x86_64::_MM_HINT_T0);
                }
            }
        }
        // SAFETY: `this` is non-null (one of our lists) and `entries` holds `count` valid items.
        let list = unsafe { &mut *this.cast_mut().cast::<super::List>() };
        let slice = unsafe { std::slice::from_raw_parts(entries, count) };
        if list.split_active {
            if let Some(enc) = list.encoder.as_deref_mut() {
                enc.push_tables_batch(compute, slice);
            }
            return;
        }
        if !crate::host::host_is_ready() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        list.state.borrow_mut().set_tables_batch(compute, slice);
        #[cfg(feature = "diagnostics")]
        crate::copystat::recorded(started);
    }
    pub(super) extern "C" fn compute_tables_batch(
        this: This,
        entries: *const super::DirectTableEntry,
        count: usize,
    ) {
        let _zone = larp_tracy::zone_fine!("list: tables batch");
        tables_batch(this, true, entries, count);
    }
    pub(super) extern "C" fn graphics_tables_batch(
        this: This,
        entries: *const super::DirectTableEntry,
        count: usize,
    ) {
        let _zone = larp_tracy::zone_fine!("list: tables batch");
        tables_batch(this, false, entries, count);
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        if try_split_state_zero_weight(this, |enc| enc.push_constants(true, slot, &[value], offset)) {
            return;
        }
        with_state_only(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        if try_split_state_zero_weight(this, |enc| enc.push_constants(false, slot, &[value], offset)) {
            return;
        }
        with_state_only(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        let slice = items(values, count);
        if try_split_state_zero_weight(this, |enc| enc.push_constants(true, slot, slice, offset)) {
            return;
        }
        with_state_only(this, |s| s.set_constants(true, slot, slice, offset));
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: constants");
        let slice = items(values, count);
        if try_split_state_zero_weight(this, |enc| enc.push_constants(false, slot, slice, offset)) {
            return;
        }
        with_state_only(this, |s| s.set_constants(false, slot, slice, offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(true, slot, address, false);
        if try_split_state_zero_weight(this, |enc| enc.push_view(true, slot, address, 0)) {
            return;
        }
        with_state_only(this, |s| s.set_view(true, slot, address, 0));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        #[cfg(feature = "diagnostics")]
        crate::writers::view(false, slot, address, false);
        if try_split_state_zero_weight(this, |enc| enc.push_view(false, slot, address, 0)) {
            return;
        }
        with_state_only(this, |s| s.set_view(false, slot, address, 0));
    }
    /// The size the engine's setter stored for a root view bound now on
    /// this thread (`crate::rootsize::bound`; 0: none, and always 0 on a
    /// build without the hooks): it goes with the view to the draws that
    /// use it. Diagnostics: the bind is counted, and with
    /// `LARP_WRITERS=1` its binder noted, apart if the hooks are in and
    /// gave no size.
    #[inline]
    fn root_size(compute: bool, uav: bool, slot: u32, address: u64) -> u64 {
        let size = crate::rootsize::bound(compute, uav, slot, address);
        #[cfg(feature = "diagnostics")]
        {
            let sizeless = crate::rootsize::is_hooked() && address != 0 && size.is_none();
            crate::writers::view(compute, slot, address, sizeless);
        }
        size.unwrap_or(0)
    }
    /// Root shader resource and unordered access views have entries of
    /// their own: bound as the views above, with the size the engine has
    /// for a shader resource view (`crate::rootsize`). UAV binds never
    /// consume a root SRV size, so skip `root_size` on non-diagnostics builds.
    #[inline]
    pub(super) fn uav_root_size(compute: bool, slot: u32, address: u64) -> u64 {
        #[cfg(feature = "diagnostics")]
        {
            root_size(compute, true, slot, address)
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = (compute, slot, address);
            0
        }
    }
    pub(super) extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(true, false, slot, address);
        if try_split_state(this, |enc| enc.push_view(true, slot, address, size)) {
            return;
        }
        with_state_only(this, |s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = root_size(false, false, slot, address);
        if try_split_state(this, |enc| enc.push_view(false, slot, address, size)) {
            return;
        }
        with_state_only(this, |s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = uav_root_size(true, slot, address);
        if try_split_state(this, |enc| enc.push_view(true, slot, address, size)) {
            return;
        }
        with_state_only(this, |s| s.set_view(true, slot, address, size));
    }
    pub(super) extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
        let _zone = larp_tracy::zone_fine!("list: root view");
        let size = uav_root_size(false, slot, address);
        if try_split_state(this, |enc| enc.push_view(false, slot, address, size)) {
            return;
        }
        with_state_only(this, |s| s.set_view(false, slot, address, size));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        let _zone = larp_tracy::zone_fine!("list: index buffer");
        // SAFETY: the title passes a view or null.
        let val = unsafe { view.as_ref() };
        if try_split_state(this, |enc| enc.push_index_buffer(val)) {
            return;
        }
        with_state_only(this, |s| s.set_index_buffer(val));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        let _zone = larp_tracy::zone_fine!("list: vertex buffers");
        if views.is_null() {
            if try_split_state(this, |enc| enc.push_clear_vertex_buffers(start, count)) {
                return;
            }
            with_state_only(this, |s| s.clear_vertex_buffers(start, count));
        } else {
            let slice = items(views, count);
            if try_split_state(this, |enc| enc.push_vertex_buffers(start, slice)) {
                return;
            }
            with_state_only(this, |s| s.set_vertex_buffers(start, slice));
        }
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: targets");
        // A copy of the handles, on the stack up to the eight targets a
        // list sets at most.
        let mut fixed = [0u64; 8];
        let more: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            match fixed.get_mut(..count as usize) {
                Some(fixed) => {
                    for (i, h) in fixed.iter_mut().enumerate() {
                        *h = first + 128 * i as u64;
                    }
                    fixed
                }
                None => {
                    more = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                    &more
                }
            }
        } else {
            items(handles, count)
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        if try_split_state_boundary(this, |enc| {
            let mut views = [crate::descriptor::RtvRecord::default_zeroed(); 8];
            let mut views_vec: Option<Vec<crate::descriptor::RtvRecord>> = None;
            let mut n = 0usize;
            for &h in handles {
                if let Some(rec) = crate::descriptor::rtv_record(h) {
                    if let Some(v) = views_vec.as_mut() {
                        v.push(rec);
                    } else if n < views.len() {
                        views[n] = rec;
                        n += 1;
                    } else {
                        let mut v = Vec::with_capacity(handles.len());
                        v.extend_from_slice(&views);
                        v.push(rec);
                        views_vec = Some(v);
                    }
                }
            }
            let slice = match views_vec.as_deref() {
                Some(v) => v,
                None => &views[..n],
            };
            let dsv = crate::descriptor::dsv_record(depth);
            enc.push_targets(handles, depth, slice, dsv);
        }) {
            return;
        }
        if !this.is_null() {
            // SAFETY: title passes a live command list; flush any active MDEI batch
            // from the previous render pass BEFORE mutating render targets (`V5-D3`).
            super::flush_pending_mdei(unsafe { &*this.cast::<super::List>() });
        }
        with_state_only(this, |s| s.set_targets(handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::Draw {
                vertices,
                instances,
                first,
                first_instance,
            });
        }) {
            return;
        }
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
        after_direct_draw(this);
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: dispatch");
        super::count_dispatch();
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::Dispatch { x, y, z, threads: false });
        }) {
            return;
        }
        if crate::gametaa::wanted() {
            crate::gametaa::dispatching(this);
        }
        with_state_compute(this, |list, s| s.dispatch(list, x, y, z, false));
        after_direct_draw(this);
    }
    /// `DispatchX`; `threads`: x, y and z count threads.
    pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, threads: bool) {
        super::count_dispatch();
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::Dispatch { x, y, z, threads });
        }) {
            return;
        }
        if crate::gametaa::wanted() {
            crate::gametaa::dispatching(this);
        }
        with_state_compute(this, |list, s| s.dispatch(list, x, y, z, threads));
        after_direct_draw(this);
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)"));
        }
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::DispatchMesh { x });
        }) {
            return;
        }
        with_state(this, |list, s| {
            if list.alloc_kind() == crate::allocators::COMPUTE {
                crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                return;
            }
            s.dispatch_mesh(list, x);
        });
        after_direct_draw(this);
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
            return;
        }
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::DispatchMesh { x });
        }) {
            return;
        }
        with_state(this, |list, s| {
            if list.alloc_kind() == crate::allocators::COMPUTE {
                crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                return;
            }
            s.dispatch_mesh(list, x);
        });
        after_direct_draw(this);
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _zone = larp_tracy::zone_fine!("list: draw");
        super::count_draw();
        if try_split_draw(this, |enc| {
            enc.cur.ops.push(crate::encode::EncodeOp::DrawIndexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            });
        }) {
            return;
        }
        with_state(this, |list, s| {
            if list.alloc_kind() == crate::allocators::COMPUTE {
                crate::queues::guard(crate::queues::DRAW_ON_COMPUTE);
                return;
            }
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
        after_direct_draw(this);
    }
}

#[inline(always)]
fn count_draw() {
    // Only the debug report of attempted commands reads these counters.
    // Leave the native-frame and optional card timing measurements alone.
    if cfg!(feature = "diagnostics") { DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
    crate::framewaits::happened(crate::framewaits::Then::Draw);
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
pub(crate) fn note_indirect_dropped(
    signature: This,
    stride: u32,
    kind: u32,
    max: u32,
    address: u64,
    counted: bool,
) {
    indirect_drops::note(Some(kind), indirect_drops::Reason::Dropped, || (None, None));
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    INDIRECT_DROPPED_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            kind,
            max,
            address = format_args!("{address:#x}"),
            counted,
            "indirect execution: dropped (said once per signature)"
        );
    }
}

#[cfg(test)]
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    crate::indirect::record_bytes(args, stride, max)
}

#[cfg(test)]
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    crate::indirect::Records::new(base, width, offset, bytes)?.address(0, 0)
}

extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirect");
    if max == 0 {
        return;
    }
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let make_records = |buffer, at, bytes| {
        let (base, width) = crate::resource::buffer_bytes(buffer)?;
        crate::indirect::Records::new(base as u64, width, at, bytes)
    };
    let records = crate::indirect::record_bytes(args, stride, max)
        .and_then(|bytes| make_records(arguments, offset, bytes));
    let counter = if count.is_null() {
        None
    } else {
        make_records(count, count_offset, 4).and_then(|r| r.address(0, 0))
    };
    let mut outcome = crate::draw::IndirectOutcome::Dropped;
    if let ([[kind, ..]], Some(records)) = (args, records)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        if try_split_draw(this, |enc| {
            let records_idx = enc.cur.indirect_records.len() as u32;
            enc.cur.indirect_records.push(records);
            enc.cur.ops.push(crate::encode::EncodeOp::ExecuteIndirect {
                kind,
                stride,
                max,
                records_idx,
                counter: counter.unwrap_or(0),
                has_counter: counter.is_some(),
                sig_raw: signature as usize,
            });
        }) {
            return;
        }
        let run_ei = |list: &crate::host::HostList, s: &mut crate::draw::State| {
            outcome = s.execute_indirect(list, (kind, stride, max), records, counter);
            if kind != DISPATCH && outcome != crate::draw::IndirectOutcome::MaskedOut {
                s.queried(list, outcome == crate::draw::IndirectOutcome::Ran);
            }
        };
        if kind == DISPATCH {
            with_state_compute(this, run_ei);
        } else {
            with_state(this, run_ei);
        }
        after_direct_draw(this);
    } else {
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            records.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    match outcome {
        crate::draw::IndirectOutcome::Ran
        | crate::draw::IndirectOutcome::MaskedOut
        | crate::draw::IndirectOutcome::PipelinePending => return,
        crate::draw::IndirectOutcome::Dropped => {}
    }
    let drop_kind = args.first().map(|a| a[0]);
    let drop_reason = if args.len() != 1 {
        indirect_drops::Reason::UnsupportedSignature
    } else if records.is_none() {
        indirect_drops::Reason::ArgumentsOutsideBuffers
    } else if !count.is_null() && counter.is_none() {
        indirect_drops::Reason::CountOutsideBuffers
    } else {
        indirect_drops::Reason::Dropped
    };
    indirect_drops::note(drop_kind, drop_reason, || (None, None));
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    INDIRECT_DROPPED_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max,
            address = ?records.and_then(|r| r.address(0, 0)).map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Direct `ExecuteIndirect` fast path for `larp-recomp::render::recomp_indirect_draw_offset`
/// (`+0x555e800`): accepts the graphics-heap virtual `address` directly (no
/// count buffer), skipping `crate::resource::buffer_bytes(arguments)`.
extern "system" fn execute_indirect_gfx_va(
    this: This,
    signature: This,
    max: u32,
    address: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirectGfxVa");
    if max == 0 {
        return;
    }
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        indirect_drops::note(None, indirect_drops::Reason::InvalidSignature, || (None, None));
        return;
    };
    let records = crate::indirect::record_bytes(args, stride, max)
        .and_then(|bytes| crate::indirect::Records::from_va(address, bytes));
    let mut outcome = crate::draw::IndirectOutcome::Dropped;
    if let ([[kind, ..]], Some(records)) = (args, records) {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        if try_split_draw(this, |enc| {
            let records_idx = enc.cur.indirect_records.len() as u32;
            enc.cur.indirect_records.push(records);
            enc.cur.ops.push(crate::encode::EncodeOp::ExecuteIndirect {
                kind,
                stride,
                max,
                records_idx,
                counter: 0,
                has_counter: false,
                sig_raw: signature as usize,
            });
        }) {
            return;
        }
        with_state(this, |list, s| {
            outcome = s.execute_indirect(list, (kind, stride, max), records, None);
            if kind != DISPATCH && outcome != crate::draw::IndirectOutcome::MaskedOut {
                s.queried(list, outcome == crate::draw::IndirectOutcome::Ran);
            }
        });
        after_direct_draw(this);
    } else {
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer true, count in a buffer true"
        ));
    }
    match outcome {
        crate::draw::IndirectOutcome::Ran
        | crate::draw::IndirectOutcome::MaskedOut
        | crate::draw::IndirectOutcome::PipelinePending => return,
        crate::draw::IndirectOutcome::Dropped => {}
    }
    let drop_kind = args.first().map(|a| a[0]);
    let drop_reason = if args.len() != 1 {
        indirect_drops::Reason::UnsupportedSignature
    } else if records.is_none() {
        indirect_drops::Reason::ArgumentsOutsideBuffers
    } else {
        indirect_drops::Reason::Dropped
    };
    indirect_drops::note(drop_kind, drop_reason, || (None, None));
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    INDIRECT_DROPPED_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max,
            address = format_args!("{address:#x}"),
            counted = false,
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Direct `ExecuteIndirect` fast path for `larp-recomp::render::recomp_indirect_draw_dispatch`
/// (`+0x4e33e10`) when `arguments` is not the shared graphics-heap buffer:
/// 4 register arguments (`max = 1`, no count buffer), avoiding stack spills.
extern "system" fn execute_indirect_gfx_buf(
    this: This,
    signature: This,
    arguments: This,
    offset: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: ExecuteIndirectGfxBuf");
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let records = crate::indirect::record_bytes(args, stride, 1).and_then(|bytes| {
        let (base, width) = crate::resource::buffer_bytes(arguments)?;
        crate::indirect::Records::new(base as u64, width, offset, bytes)
    });
    let mut outcome = crate::draw::IndirectOutcome::Dropped;
    if let ([[kind, ..]], Some(records)) = (args, records) {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        if try_split_draw(this, |enc| {
            let records_idx = enc.cur.indirect_records.len() as u32;
            enc.cur.indirect_records.push(records);
            enc.cur.ops.push(crate::encode::EncodeOp::ExecuteIndirect {
                kind,
                stride,
                max: 1,
                records_idx,
                counter: 0,
                has_counter: false,
                sig_raw: signature as usize,
            });
        }) {
            return;
        }
        with_state(this, |list, s| {
            outcome = s.execute_indirect(list, (kind, stride, 1), records, None);
            if kind != DISPATCH && outcome != crate::draw::IndirectOutcome::MaskedOut {
                s.queried(list, outcome == crate::draw::IndirectOutcome::Ran);
            }
        });
        after_direct_draw(this);
    } else {
        #[cfg(feature = "diagnostics")]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer true",
            records.is_some()
        ));
    }
    match outcome {
        crate::draw::IndirectOutcome::Ran
        | crate::draw::IndirectOutcome::MaskedOut
        | crate::draw::IndirectOutcome::PipelinePending => return,
        crate::draw::IndirectOutcome::Dropped => {}
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    INDIRECT_DROPPED_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::warn!(
            stride,
            ?args,
            max = 1u32,
            address = ?records.and_then(|r| r.address(0, 0)).map(|a| format!("{a:#x}")),
            counted = false,
            "indirect execution: dropped (said once per signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Every indirect execution counted in [`INDIRECT`] since the start, never reset
/// (`37-legend 4357d25` F9 `drops / misses` integrity row).
static INDIRECT_DROPPED_TOTAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Indirect executions dropped since process start.
pub(crate) fn indirect_dropped_total() -> u64 {
    INDIRECT_DROPPED_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}
fn count_dispatch() {
    if cfg!(feature = "diagnostics") { DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    mask: Option<u32>,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        let mut raw = [0u8; 8];
        (address != 0 && crate::host::read_into(address as *const u8, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, mask: Option<u32>) {
    let _zone = larp_tracy::zone_fine!("list: wait for a memory value");
    let wait = ValueWait {
        address,
        comparison,
        reference,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    cut(this, wait);
}
extern "system" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    wait_for(this, address, comparison, u64::from(reference), Some(mask));
}
extern "system" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    wait_for(this, address, comparison, reference, None);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _zone = larp_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0 {
        if try_split_state_boundary(this, |enc| enc.push_barrier_groups(count, groups)) {
            return;
        }
        if !this.is_null() {
            // SAFETY: the title passes one of our lists.
            let list = unsafe { &mut *this.cast_mut().cast::<List>() };
            if can_defer_barriers(list) {
                let pb = list.pending_barriers.get_or_insert_with(take_pending_barriers);
                pb.push_groups(count, groups);
                return;
            }
        }
        if let Some(list) = ensure_host(this) {
            list.note_barrier_after_write();
            let _orders = crate::barriers::title_groups(list, count, groups);
            #[cfg(feature = "diagnostics")]
            if _orders {
                crate::barriers::title_ordered_indirect(list);
            }
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    crate::queues::write(crate::queues::WRITE_VALUE32);
    value_written(this, address, u64::from(value));
    write_value(this, address, Written::Value(u64::from(value)), 4);
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        value_written(this, address, value);
        write_value(this, address, what, 8);
    } else {
        defer_write(this, address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
fn write_value(this: This, address: u64, what: Written, bytes: usize) {
    if address != 0 && !this.is_null() {
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.split_active {
            if crate::host::late() && waited(address, bytes, list.kind) {
                crate::queues::write(crate::queues::WRITE_WAITED);
                if let Some(enc) = list.encoder.as_deref_mut()
                    && let Some(handle) = enc.seal_end_at_write(address, what, bytes)
                {
                    let waits = std::mem::take(&mut list.gate);
                    list.earlier.push(Part { waits, host: PartHost::Pending(handle) });
                    list.has_pending_chunks = true;
                    crate::queues::write(crate::queues::WRITE_ENDED);
                    return;
                }
            }
            if let Some(enc) = list.encoder.as_deref_mut() {
                enc.cur.ops.push(crate::encode::EncodeOp::DeferWrite {
                    address,
                    what,
                    bytes: bytes as u8,
                });
                return;
            }
        }
        // Check lock-free `waited()` BEFORE materializing a D3D12 `HostList` so
        // unwaited writes on empty or barrier-only lists never trigger `Reset()`/`Close()`.
        if crate::host::late() && waited(address, bytes, list.kind) && ensure_host(this).is_some() {
            crate::queues::write(crate::queues::WRITE_WAITED);
            end_at_write(this, address, what, bytes);
            return;
        }
    }
    defer_write(this, address, what, bytes);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
fn value_written(this: This, address: u64, value: u64) {
    let _zone = larp_tracy::zone_fine!("list: write a value");
    if address == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes one of our lists.
        if unsafe { (*this.cast::<List>()).split_active } {
            return;
        }
        if let Some(host) = ensure_host(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
    }
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if try_split_state(this, |enc| {
        enc.cur.ops.push(crate::encode::EncodeOp::DeferWrite {
            address,
            what,
            bytes: bytes as u8,
        });
    }) {
        return;
    }
    if !this.is_null() {
        // SAFETY: the title passes one of our lists, recorded by one thread at a time.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if can_defer_writes(list) {
            list.pending_writes.push((address, what, bytes as u8));
            return;
        }
    }
    if let Some(list) = ensure_host_allow_compute(this) {
        defer_write_on(list, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
pub(crate) fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 55] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (11, clear_state as *const ()),               // 0x58
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_srv as *const ()),        // 0x158 SRV
    (44, state::graphics_srv as *const ()),       // 0x160 SRV
    (45, state::compute_uav as *const ()),        // 0x168 UAV
    (46, state::graphics_uav as *const ()),       // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, state::shading_rate as *const ()),       // 0x3e0 (0x3f0 on Scarlett) RSSetShadingRate
    (125, state::shading_rate_image as *const ()), // 0x3e8 (0x3f8 on Scarlett) RSSetShadingRateImage
    (126, ignored_state as *const ()),             // 0x3f0 (0x400 on Scarlett) RSSetShadingRateX
    (127, state::dispatch_mesh as *const ()),      // 0x3f8 (0x408 on Scarlett) mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),            // 0xe0 BeginQuery
    (29, end_query as *const ()),              // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs, 0x408 and 0x410 (0x418 and 0x420 on newer lists):
    // a cache action, a wait for earlier work.
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`:
/// the quad sample mask, sixteen bits of sample enables for each pixel of a
/// 2 x 2 quad, in place of the pipeline's sample mask until the next
/// pipeline set; the title sends it from its state flush before a draw, and
/// fades entities and cross-fades levels of detail with it.
/// Kept by the draw state
/// (`crate::draw::State::set_quad_mask`), which draws with a pipeline's
/// variant that kills the pixels it leaves out.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, state::quad_mask as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
/// Cross-crate compatibility shims (`apps/larp` / `larp_hle::stallfeed` bridge).
/// `LARP_RECOMP_READBACK` retired in `NS3-4.4`.
#[doc(hidden)]
pub extern "system" fn recomp_mem_on_alloc(_addr: u64, _len: u64, _cpu_access: u8, _heap_bits: u8) {}

#[doc(hidden)]
pub extern "system" fn recomp_mem_on_free(_addr: u64) {}

#[doc(hidden)]
pub fn recomp_mem_mode() -> u8 {
    0
}

static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(test)]
mod wait_tests;

#[cfg(test)]
mod spare_state_pool_tests {
    use super::*;

    #[test]
    fn spare_state_pool_enforces_per_state_and_total_byte_budgets() {
        let mut pool = SpareStates::default();
        assert!(
            pool.keep(Box::default(), SPARE_STATE_BYTES_MOST + 1)
                .is_err()
        );

        for _ in 0..(SPARE_STATES_BYTES_MOST / SPARE_STATE_BYTES_MOST) {
            assert!(
                pool.keep(Box::default(), SPARE_STATE_BYTES_MOST)
                    .is_ok()
            );
        }
        assert_eq!(pool.bytes, SPARE_STATES_BYTES_MOST);
        assert!(pool.keep(Box::default(), 1).is_err());

        let state = pool.take().expect("a pooled state");
        assert_eq!(pool.bytes, SPARE_STATES_BYTES_MOST - SPARE_STATE_BYTES_MOST);
        assert!(pool.keep(state, SPARE_STATE_BYTES_MOST).is_ok());
        assert_eq!(pool.bytes, SPARE_STATES_BYTES_MOST);
    }

    #[test]
    fn spare_state_pool_still_enforces_the_state_count_limit() {
        let mut pool = SpareStates::default();
        for _ in 0..SPARE_STATES_COUNT_MOST {
            assert!(pool.keep(Box::default(), 0).is_ok());
        }
        assert_eq!(pool.states.len(), SPARE_STATES_COUNT_MOST);
        assert!(pool.keep(Box::default(), 0).is_err());
    }

    #[derive(Debug, PartialEq, Eq)]
    struct MockIdle(usize, u64);

    impl IdleBytes for MockIdle {
        fn idle_bytes(&self) -> u64 {
            self.1
        }
    }

    fn new_spare_shards() -> [PoolShard<SpareStates>; IDLE_SHARDS] {
        [const {
            PoolShard::new(SpareStates {
                states: Vec::new(),
                bytes: 0,
            })
        }; IDLE_SHARDS]
    }

    fn new_idle_shards() -> [PoolShard<(Vec<MockIdle>, u64)>; IDLE_SHARDS] {
        [const { PoolShard::new((Vec::new(), 0)) }; IDLE_SHARDS]
    }

    #[test]
    fn sharded_spare_states_enforces_global_budgets_and_steals() {
        use std::sync::atomic::{AtomicUsize, Ordering::Acquire};
        let shards = new_spare_shards();
        let count = AtomicUsize::new(0);
        let bytes = AtomicUsize::new(0);

        // Per-state limit rejected across shards.
        let rejected = keep_spare_states_into(
            &shards,
            &count,
            &bytes,
            0,
            vec![(Box::default(), 65)],
            64,
            10,
            256,
        );
        assert_eq!(rejected.len(), 1);
        assert_eq!(count.load(Acquire), 0);
        assert_eq!(bytes.load(Acquire), 0);

        // Fill global byte budget across all 4 shards (4 x 64 = 256).
        for shard in 0..IDLE_SHARDS {
            let rejected = keep_spare_states_into(
                &shards,
                &count,
                &bytes,
                shard,
                vec![(Box::default(), 64)],
                64,
                10,
                256,
            );
            assert!(rejected.is_empty());
        }
        assert_eq!(count.load(Acquire), IDLE_SHARDS);
        assert_eq!(bytes.load(Acquire), 256);

        // Additional non-zero byte state is rejected on every shard.
        let rejected = keep_spare_states_into(
            &shards,
            &count,
            &bytes,
            2,
            vec![(Box::default(), 1)],
            64,
            10,
            256,
        );
        assert_eq!(rejected.len(), 1);
        assert_eq!(count.load(Acquire), IDLE_SHARDS);
        assert_eq!(bytes.load(Acquire), 256);

        // Drain all 4 items exclusively from shard 0: proves round-robin stealing.
        for remaining in (0..IDLE_SHARDS).rev() {
            assert!(take_spare_state_from(&shards, &count, &bytes, 0).is_some());
            assert_eq!(count.load(Acquire), remaining);
        }
        assert_eq!(bytes.load(Acquire), 0);
        assert!(take_spare_state_from(&shards, &count, &bytes, 0).is_none());

        // Enforce global count cap across shards.
        for i in 0..10 {
            let rejected = keep_spare_states_into(
                &shards,
                &count,
                &bytes,
                i % IDLE_SHARDS,
                vec![(Box::default(), 0)],
                64,
                10,
                256,
            );
            assert!(rejected.is_empty());
        }
        let rejected = keep_spare_states_into(
            &shards,
            &count,
            &bytes,
            1,
            vec![(Box::default(), 0)],
            64,
            10,
            256,
        );
        assert_eq!(rejected.len(), 1);
        assert_eq!(count.load(Acquire), 10);
    }

    #[test]
    fn sharded_idle_pool_enforces_global_budgets_and_steals() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire};
        let shards = new_idle_shards();
        let count = AtomicUsize::new(0);
        let bytes = AtomicU64::new(0);

        // Push 2 items into shard 3, 2 items into shard 1 (total 4 items, 80 bytes).
        let mut rejected = Vec::new();
        push_idle_batch_into(
            &shards,
            &count,
            &bytes,
            3,
            vec![MockIdle(1, 20), MockIdle(2, 20)],
            5,
            100,
            &mut rejected,
        );
        push_idle_batch_into(
            &shards,
            &count,
            &bytes,
            1,
            vec![MockIdle(3, 20), MockIdle(4, 20)],
            5,
            100,
            &mut rejected,
        );
        assert!(rejected.is_empty());
        assert_eq!(count.load(Acquire), 4);
        assert_eq!(bytes.load(Acquire), 80);

        // Exceeding byte limit is rejected without mutating count or bytes.
        assert!(push_idle_one_into(&shards, &count, &bytes, 0, MockIdle(5, 25), 5, 100).is_err());
        assert_eq!(count.load(Acquire), 4);
        assert_eq!(bytes.load(Acquire), 80);

        // Fits within both count (5) and bytes (100).
        assert!(push_idle_one_into(&shards, &count, &bytes, 2, MockIdle(6, 20), 5, 100).is_ok());
        assert_eq!(count.load(Acquire), 5);
        assert_eq!(bytes.load(Acquire), 100);

        // Exceeding count limit (5) is rejected even for 0-byte item.
        assert!(push_idle_one_into(&shards, &count, &bytes, 0, MockIdle(7, 0), 5, 100).is_err());
        assert_eq!(count.load(Acquire), 5);

        // Shard 0 is empty, so taking from shard 0 steals across shards 1, 2, 3.
        let mut popped = Vec::new();
        while let Some(item) = take_idle_from(&shards, &count, &bytes, 0) {
            popped.push(item.0);
        }
        assert_eq!(popped.len(), 5);
        assert_eq!(count.load(Acquire), 0);
        assert_eq!(bytes.load(Acquire), 0);
        assert!(take_idle_from(&shards, &count, &bytes, 0).is_none());
    }

    #[test]
    fn sharded_pools_preserve_concurrent_push_pop_invariants() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire};

        const MAX_COUNT: usize = 32;
        const MAX_BYTES_USIZE: usize = 1024;
        const MAX_BYTES_U64: u64 = 1024;

        let spare_shards = new_spare_shards();
        let spare_count = AtomicUsize::new(0);
        let spare_bytes = AtomicUsize::new(0);

        let idle_shards = new_idle_shards();
        let idle_count = AtomicUsize::new(0);
        let idle_bytes = AtomicU64::new(0);

        std::thread::scope(|scope| {
            for tid in 0..8usize {
                let spare_shards = &spare_shards;
                let spare_count = &spare_count;
                let spare_bytes = &spare_bytes;
                let idle_shards = &idle_shards;
                let idle_count = &idle_count;
                let idle_bytes = &idle_bytes;
                scope.spawn(move || {
                    let shard = tid % IDLE_SHARDS;
                    for iter in 0..400usize {
                        let sz = ((iter + tid) % 5) * 32;
                        let _ = keep_spare_states_into(
                            spare_shards,
                            spare_count,
                            spare_bytes,
                            shard,
                            vec![
                                (Box::default(), sz),
                                (Box::default(), 16),
                            ],
                            256,
                            MAX_COUNT,
                            MAX_BYTES_USIZE,
                        );
                        assert!(spare_count.load(Acquire) <= MAX_COUNT);
                        assert!(spare_bytes.load(Acquire) <= MAX_BYTES_USIZE);

                        let _ = take_spare_state_from(
                            spare_shards,
                            spare_count,
                            spare_bytes,
                            (shard + iter) % IDLE_SHARDS,
                        );
                        assert!(spare_count.load(Acquire) <= MAX_COUNT);
                        assert!(spare_bytes.load(Acquire) <= MAX_BYTES_USIZE);

                        let mut rej = Vec::new();
                        push_idle_batch_into(
                            idle_shards,
                            idle_count,
                            idle_bytes,
                            shard,
                            vec![MockIdle(iter, sz as u64), MockIdle(iter + 1, 16)],
                            MAX_COUNT,
                            MAX_BYTES_U64,
                            &mut rej,
                        );
                        assert!(idle_count.load(Acquire) <= MAX_COUNT);
                        assert!(idle_bytes.load(Acquire) <= MAX_BYTES_U64);

                        let _ = take_idle_from(
                            idle_shards,
                            idle_count,
                            idle_bytes,
                            (shard + iter) % IDLE_SHARDS,
                        );
                        assert!(idle_count.load(Acquire) <= MAX_COUNT);
                        assert!(idle_bytes.load(Acquire) <= MAX_BYTES_U64);
                    }
                });
            }
        });

        // Quiescent exactness check: global atomics and per-shard atomic lengths must match exact shard sums.
        let (mut sum_sc, mut sum_sb) = (0usize, 0usize);
        for s in &spare_shards {
            let g = s.inner.lock().unwrap();
            assert_eq!(s.len.load(Acquire), g.states.len());
            sum_sc += g.states.len();
            sum_sb += g.bytes;
        }
        assert_eq!(spare_count.load(Acquire), sum_sc);
        assert_eq!(spare_bytes.load(Acquire), sum_sb);

        let (mut sum_ic, mut sum_ib) = (0usize, 0u64);
        for s in &idle_shards {
            let g = s.inner.lock().unwrap();
            assert_eq!(s.len.load(Acquire), g.0.len());
            sum_ic += g.0.len();
            sum_ib += g.1;
        }
        assert_eq!(idle_count.load(Acquire), sum_ic);
        assert_eq!(idle_bytes.load(Acquire), sum_ib);

        // Drain everything and verify zero residual.
        while take_spare_state_from(&spare_shards, &spare_count, &spare_bytes, 0).is_some() {}
        while take_idle_from(&idle_shards, &idle_count, &idle_bytes, 0).is_some() {}
        assert_eq!(spare_count.load(Acquire), 0);
        assert_eq!(spare_bytes.load(Acquire), 0);
        assert_eq!(idle_count.load(Acquire), 0);
        assert_eq!(idle_bytes.load(Acquire), 0);
        for s in &spare_shards {
            assert_eq!(s.len.load(Acquire), 0);
        }
        for s in &idle_shards {
            assert_eq!(s.len.load(Acquire), 0);
        }
    }

    #[test]
    fn batch_reservation_skips_empty_shards_and_refunds_partial_byte_overflow() {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire};
        let idle_shards = new_idle_shards();
        let count = AtomicUsize::new(0);
        let bytes = AtomicU64::new(0);

        // Empty shard check succeeds without blocking even if an empty shard's mutex is held!
        let _held_empty = idle_shards[0].inner.lock().unwrap();
        assert!(take_idle_from(&idle_shards, &count, &bytes, 0).is_none());
        drop(_held_empty);

        // Partial byte-cap overflow inside a single batch must accept fitting items and
        // refund unused count reservations cleanly.
        let mut rejected = Vec::new();
        push_idle_batch_into(
            &idle_shards,
            &count,
            &bytes,
            2,
            vec![MockIdle(1, 60), MockIdle(2, 50), MockIdle(3, 30)],
            10,
            100,
            &mut rejected,
        );
        assert_eq!(rejected, vec![MockIdle(2, 50)]);
        assert_eq!(count.load(Acquire), 2);
        assert_eq!(bytes.load(Acquire), 90);
        assert_eq!(idle_shards[2].len.load(Acquire), 2);

        // Holding empty shards 0, 1, 3 must not block stealing from non-empty shard 2!
        let _h0 = idle_shards[0].inner.lock().unwrap();
        let _h1 = idle_shards[1].inner.lock().unwrap();
        let _h3 = idle_shards[3].inner.lock().unwrap();
        assert_eq!(take_idle_from(&idle_shards, &count, &bytes, 0), Some(MockIdle(3, 30)));
        assert_eq!(take_idle_from(&idle_shards, &count, &bytes, 1), Some(MockIdle(1, 60)));
        assert_eq!(count.load(Acquire), 0);
        assert_eq!(bytes.load(Acquire), 0);
    }

    #[test]
    fn boxed_list_and_state_handles_stay_compact() {
        // HostList and draw::State are multi-KiB structs; boxing them keeps
        // cross-thread handoffs, recycle pools, and Flight Vecs pointer-sized.
        assert!(
            std::mem::size_of::<StateCell>() <= 16,
            "StateCell grew unexpectedly: {} bytes",
            std::mem::size_of::<StateCell>()
        );
        assert!(
            std::mem::size_of::<Idle>() <= 24,
            "Idle grew unexpectedly: {} bytes",
            std::mem::size_of::<Idle>()
        );
        assert!(
            std::mem::size_of::<PartHost>() <= 32,
            "PartHost grew unexpectedly: {} bytes",
            std::mem::size_of::<PartHost>()
        );
        assert!(
            std::mem::size_of::<Detached>() <= 64,
            "Detached grew unexpectedly: {} bytes",
            std::mem::size_of::<Detached>()
        );
    }
}

#[cfg(test)]
mod virtual_barrier_tests {
    use super::{Detached, materialize_barriers_in, resolve_detached};
    use crate::barriers::PendingBarriers;

    #[test]
    fn barriers_and_resolved_barriers_never_panic_through_helpers() {
        let mut lists = vec![
            Detached::barriers(Box::new(PendingBarriers::default()), Vec::new(), None),
            Detached::barriers(Box::new(PendingBarriers::default()), Vec::new(), None),
        ];
        let mut order = vec![0, 1, 0];

        assert!(lists[0].is_barriers());
        assert!(!lists[0].is_resolved_barriers());
        assert!(lists[0].as_host().is_none());
        assert!(lists[0].as_resolved_barriers().is_none());

        // `resolve_detached` only expands `Pending` chunks and must preserve `Barriers`.
        resolve_detached(&mut lists, &mut order);
        assert_eq!(order, vec![0, 1, 0]);
        assert!(lists[0].is_barriers());
        assert!(lists[1].is_barriers());

        // Resolve slot 1 into `ResolvedBarriers` (as `execute_late` does).
        let (batches, side_effects) = lists[1]
            .try_resolve_barriers()
            .expect("empty PendingBarriers resolves virtually");
        assert!(batches.is_empty());
        assert!(side_effects.is_empty());
        assert!(!lists[1].is_barriers());
        assert!(lists[1].is_resolved_barriers());
        assert!(lists[1].as_host().is_none());
        assert!(lists[1].as_resolved_barriers().is_some());

        // `resolve_detached` must also preserve `ResolvedBarriers` without panicking.
        resolve_detached(&mut lists, &mut order);
        assert_eq!(order, vec![0, 1, 0]);
        assert!(lists[1].is_resolved_barriers());

        // `materialize_barriers_in` drops pre-resolved `ResolvedBarriers` (slot 1)
        // without panicking, and either materializes or fails closed consistently
        // across duplicate references to `Barriers` (slot 0).
        materialize_barriers_in(&mut lists, &mut order);
        assert!(!order.contains(&1));
        assert!(lists[1].is_resolved_barriers());
        assert!(lists[1].as_host().is_none());
        if lists[0].is_barriers() {
            assert!(order.is_empty());
            assert!(lists[0].as_host().is_none());
        } else {
            assert_eq!(order, vec![0, 0]);
            assert!(lists[0].as_host().is_some());
        }
    }
}

#[cfg(test)]
mod copy_bracket_tests {
    use super::{CopyBracket, copy_bracket};
    use crate::barriers::{
        ACCESS_COPY_SOURCE, LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
        LAYOUT_UNORDERED_ACCESS, WHOLE, holds, resolve_subresource_layout,
    };

    #[test]
    fn out_of_range_subresource_fails_closed() {
        let shape = [2, 3, 2];
        let total = shape[0] * shape[1] * shape[2];
        let entries = [(WHOLE, LAYOUT_COPY_SOURCE)];
        let last = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, total - 1).unwrap();
        assert!(matches!(copy_bracket(Some(last)), CopyBracket::Unbracketed));
        for subresource in [total, total + 1, u32::MAX] {
            assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, subresource), None);
            assert!(matches!(copy_bracket(None), CopyBracket::Invalid));
        }
    }

    #[test]
    fn copy_bracket_separates_held_and_unheld_layouts_from_invalid() {
        assert!(matches!(copy_bracket(None), CopyBracket::Invalid));
        for layout in [LAYOUT_COPY_SOURCE, LAYOUT_COMMON] {
            assert!(holds(layout, ACCESS_COPY_SOURCE));
            assert!(matches!(copy_bracket(Some(layout)), CopyBracket::Unbracketed));
        }
        for layout in [LAYOUT_COPY_DEST, LAYOUT_UNORDERED_ACCESS] {
            assert!(!holds(layout, ACCESS_COPY_SOURCE));
            assert!(matches!(copy_bracket(Some(layout)), CopyBracket::Around(l) if l == layout));
        }
    }
}

#[cfg(test)]
mod spec_guard_tests {
    use super::{
        ResolveDispatch, dsv_clear_flags, indirect_buffer_address, indirect_record_bytes,
        resolve_dispatch, resolve_range_fits, same_subresource_copy_conflicts,
    };
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    };
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    fn resolve_texture(
        width: u64,
        height: u32,
        mips: u16,
        slices: u16,
        samples: u32,
    ) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            MipLevels: mips,
            DepthOrArraySize: slices,
            SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        }
    }

    fn region(right: i32, bottom: i32) -> Result<ResolveDispatch, &'static str> {
        Ok(ResolveDispatch::Region(RECT { left: 0, top: 0, right, bottom }))
    }

    #[test]
    fn resolve_clips_equal_bases_to_the_selected_mip() {
        let dst = resolve_texture(257, 3, 4, 3, 1);
        let src = resolve_texture(257, 3, 1, 3, 4);
        assert_eq!(resolve_dispatch(&dst, [4, 3, 2], 22, &src, [1, 3, 2], 5), region(64, 1));
        assert_eq!(
            resolve_dispatch(&dst, [4, 3, 2], 24, &src, [1, 3, 2], 5),
            Err("subresource index out of range")
        );
        assert_eq!(
            resolve_dispatch(&dst, [4, 3, 2], 22, &src, [1, 3, 2], 6),
            Err("subresource index out of range")
        );
    }

    #[test]
    fn resolve_uses_region_for_matching_mips_of_different_bases() {
        let dst = resolve_texture(512, 256, 3, 2, 1);
        let src = resolve_texture(256, 128, 1, 2, 4);
        assert_eq!(resolve_dispatch(&dst, [3, 2, 1], 4, &src, [1, 2, 1], 1), region(256, 128));
    }

    #[test]
    fn resolve_uses_full_for_matching_bases_and_selected_slices() {
        let dst = resolve_texture(512, 256, 3, 3, 1);
        let src = resolve_texture(512, 256, 1, 3, 4);
        assert_eq!(
            resolve_dispatch(&dst, [3, 3, 1], 6, &src, [1, 3, 1], 1),
            Ok(ResolveDispatch::Full)
        );
    }

    #[test]
    fn resolve_uses_region_for_different_array_sizes_and_clips_axes() {
        let dst = resolve_texture(128, 64, 1, 1, 1);
        let src = resolve_texture(128, 64, 1, 2, 4);
        assert_eq!(resolve_dispatch(&dst, [1, 1, 1], 0, &src, [1, 2, 1], 1), region(128, 64));
        let dst2 = resolve_texture(256, 64, 1, 1, 1);
        let src2 = resolve_texture(128, 128, 1, 1, 4);
        assert_eq!(resolve_dispatch(&dst2, [1; 3], 0, &src2, [1; 3], 0), region(128, 64));
    }

    #[test]
    fn resolve_requires_msaa_to_single_sample_2d_and_checks_overflow() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let dst = resolve_texture(128, 64, 1, 1, 1);
        let src = resolve_texture(128, 64, 1, 1, 4);
        let volume_dst = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..dst };
        let wide = resolve_texture(i32::MAX as u64 + 1, 64, 1, 1, 1);
        let tall = resolve_texture(128, i32::MAX as u32 + 1, 1, 1, 4);
        let dispatch = |to, from| resolve_dispatch(to, [1; 3], 0, from, [1; 3], 0);
        assert_eq!(dispatch(&dst, &src), Ok(ResolveDispatch::Full));
        assert_eq!(dispatch(&volume_dst, &src), Err("non-Texture2D resource"));
        assert_eq!(dispatch(&dst, &dst), Err("invalid MSAA sample counts"));
        assert_eq!(dispatch(&src, &src), Err("invalid MSAA sample counts"));
        assert_eq!(dispatch(&wide, &src), Err("resolve extent overflow"));
        assert_eq!(dispatch(&dst, &tall), Err("resolve extent overflow"));
    }

    #[test]
    fn same_subresource_copy_conflicts_enforces_subresource_and_box_overlap() {
        assert!(!same_subresource_copy_conflicts(1, 0, 0, 0, 0, None));
        assert!(same_subresource_copy_conflicts(0, 0, 0, 0, 0, None));
        assert!(same_subresource_copy_conflicts(0, 0, 64, 0, 0, Some([8, 0, 0, 4, 16, 1])));
        assert!(!same_subresource_copy_conflicts(0, 0, 64, 0, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(same_subresource_copy_conflicts(0, 0, 32, 32, 0, Some([0, 0, 0, 64, 64, 1])));
        assert!(!same_subresource_copy_conflicts(0, 0, u32::MAX - 2, 0, 0, Some([0, 0, 0, 8, 1, 1])));
        assert!(same_subresource_copy_conflicts(
            0,
            0,
            u32::MAX - 4,
            0,
            0,
            Some([u32::MAX - 8, 0, 0, u32::MAX, 1, 1]),
        ));
    }

    #[test]
    fn dsv_clear_flags_rejects_zero_and_keeps_depth_stencil_bits() {
        assert_eq!(dsv_clear_flags(0), None);
        assert_eq!(dsv_clear_flags(0x8000_0000), None);
        assert_eq!(dsv_clear_flags(1), Some(1));
        assert_eq!(dsv_clear_flags(2), Some(2));
        assert_eq!(dsv_clear_flags(3), Some(3));
        assert_eq!(dsv_clear_flags(0xFFFF_FFFF), Some(3));
    }

    #[test]
    fn resolve_range_fits_rejects_unaligned_overflow_and_out_of_bounds() {
        assert!(resolve_range_fits(0, 4, 8, 32));
        assert!(resolve_range_fits(16, 2, 8, 32));
        assert!(!resolve_range_fits(4, 1, 8, 32));
        assert!(!resolve_range_fits(24, 2, 8, 32));
        assert!(!resolve_range_fits(u64::MAX - 7, 1, 8, u64::MAX));
    }

    #[test]
    fn indirect_guards_check_stride_alignment_and_overflow() {
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 16, 4), Some(64));
        assert_eq!(indirect_record_bytes(&[[1, 0, 0, 0]], 20, 2), Some(40));
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]], 12, 3), Some(36));
        assert_eq!(indirect_record_bytes(&[[105, 0, 0, 0]], 16, 1), Some(16));
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 16, 0), None);
        assert_eq!(indirect_record_bytes(&[[1, 0, 0, 0]], 16, 1), None);
        assert_eq!(indirect_record_bytes(&[[0, 0, 0, 0]], 18, 1), None);
        assert_eq!(indirect_buffer_address(0x1000, 64, 16, 32), Some(0x1010));
        assert_eq!(indirect_buffer_address(0x1000, 64, 2, 16), None);
        assert_eq!(indirect_buffer_address(0x1000, 64, 48, 32), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 8, 64, 16, 16), None);
    }

    #[test]
    fn list_cut_and_unrun_idle_recycle_respect_battlemage_defaults_and_caps() {
        use super::{IDLE_SHARDS, IdleBytes, PoolShard, push_idle_one_into, take_idle_from};
        use crate::vendor::IntelGen;
        assert_eq!(crate::allocators::default_list_cut_for(None, false, IntelGen::Other), 0);
        assert_eq!(crate::allocators::default_list_cut_for(None, true, IntelGen::Alchemist), 0);
        assert_eq!(crate::allocators::default_list_cut_for(None, true, IntelGen::Battlemage), 256);
        assert_eq!(crate::allocators::default_list_cut_for(Some("128"), false, IntelGen::Other), 128);
        assert_eq!(crate::allocators::default_list_cut_for(Some("0"), true, IntelGen::Battlemage), 0);

        struct LocalMockIdle(usize, u64);
        impl IdleBytes for LocalMockIdle {
            fn idle_bytes(&self) -> u64 {
                self.1
            }
        }
        // Verify unrun/cut closed lists recycle into the sharded IDLE pool up to budget.
        let shards: [PoolShard<(Vec<LocalMockIdle>, u64)>; IDLE_SHARDS] =
            [const { PoolShard::new((Vec::new(), 0)) }; IDLE_SHARDS];
        let count = std::sync::atomic::AtomicUsize::new(0);
        let bytes = std::sync::atomic::AtomicU64::new(0);
        assert!(push_idle_one_into(&shards, &count, &bytes, 0, LocalMockIdle(10, 64), 2, 1024).is_ok());
        assert!(push_idle_one_into(&shards, &count, &bytes, 1, LocalMockIdle(11, 64), 2, 1024).is_ok());
        // Over cap -> cleanly rejected for reaper instead of exceeding IDLE budget.
        assert!(push_idle_one_into(&shards, &count, &bytes, 2, LocalMockIdle(12, 64), 2, 1024).is_err());
        assert_eq!(count.load(std::sync::atomic::Ordering::Acquire), 2);
        assert_eq!(take_idle_from(&shards, &count, &bytes, 0).map(|m| m.0), Some(10));
        assert_eq!(take_idle_from(&shards, &count, &bytes, 1).map(|m| m.0), Some(11));
    }

    #[test]
    fn legacy_barrier_metadata_skip_and_rar_buffer_uav_filter() {
        use super::{PREVENT_PIPELINE_FLUSH, XBOX_META_MASK, is_metadata_only_transition, legacy_buffer_needs_uav};
        // Metadata-only transition skipped only when PREVENT_PIPELINE_FLUSH is set and PC bits match.
        assert!(is_metadata_only_transition(PREVENT_PIPELINE_FLUSH, 0x80, 0x80 | 0x0400_0000));
        assert!(is_metadata_only_transition(PREVENT_PIPELINE_FLUSH, 0x04 | XBOX_META_MASK, 0x04));
        assert!(!is_metadata_only_transition(0, 0x80, 0x80 | 0x0400_0000));
        assert!(!is_metadata_only_transition(PREVENT_PIPELINE_FLUSH, 0x80, 0x40));
        // Pure read-to-read legacy buffer transitions need no UAV barrier.
        assert!(!legacy_buffer_needs_uav(0, 0x40, 0x80)); // NON_PIXEL_SRV -> PIXEL_SRV
        assert!(!legacy_buffer_needs_uav(0, 0xAC3, 0x800 | 0x0800_0000)); // GENERIC_READ -> COPY_SOURCE + meta
        assert!(!legacy_buffer_needs_uav(0, 0x1 | 0x2, 0x200)); // VB/CBV/IB -> INDIRECT_ARG
        // COMMON (0), write states, and UAV barriers (kind=2) must keep UAV fallback.
        assert!(legacy_buffer_needs_uav(0, 0, 0x80));
        assert!(legacy_buffer_needs_uav(0, 0x80, 0));
        assert!(legacy_buffer_needs_uav(0, 0x0200_0000, 0x80)); // meta-only == COMMON after strip
        assert!(legacy_buffer_needs_uav(0, 0x8, 0x80)); // UAV -> SRV
        assert!(legacy_buffer_needs_uav(0, 0x80, 0x400)); // SRV -> COPY_DEST
        assert!(legacy_buffer_needs_uav(0, 0x8_0000, 0x80)); // VIDEO_PROCESS_WRITE -> SRV
        assert!(legacy_buffer_needs_uav(0, 0x10_0000, 0x80)); // RESERVED_INTERNAL_100000 -> SRV
        assert!(legacy_buffer_needs_uav(0, 0x40_0000, 0x80)); // RTAS -> SRV
        assert!(legacy_buffer_needs_uav(2, 0x80, 0x80)); // kind=2 UAV barrier
    }

    #[test]
    fn state_cell_dirty_tracking_and_list_hot_layout() {
        use super::{List, StateCell};
        use std::mem::{offset_of, size_of};

        // Console offsets remain intact, and hot recording fields share one 64B cache line at 0x980..0x9C0.
        assert_eq!(offset_of!(List, put), 0x18);
        assert_eq!(offset_of!(List, pipeline_shadow) + 32, 0x560);
        let after_newer = offset_of!(List, newer) + size_of::<[u32; 256]>();
        assert_eq!(after_newer, 0x960);
        let hot_start = offset_of!(List, split_active);
        let hot_end = offset_of!(List, encoder) + size_of::<Option<Box<crate::encode::ListEncoder>>>();
        assert_eq!(hot_start, 0x980);
        assert!(hot_start >= after_newer);
        assert_eq!(hot_start / 64, (hot_end - 1) / 64, "hot fields must stay in one 64B line");
        assert!(offset_of!(List, needs_replay) >= hot_start && offset_of!(List, needs_replay) < hot_end);
        assert!(offset_of!(List, draw_ops) >= hot_start && offset_of!(List, draw_ops) < hot_end);
        assert!(offset_of!(List, state) >= hot_start && offset_of!(List, state) < hot_end);
        assert!(offset_of!(List, host) >= hot_start && offset_of!(List, host) < hot_end);
        assert!(size_of::<StateCell>() <= 16);

        // Fresh StateCell starts clean; read-only queries and null reset do not dirty it.
        let cell = StateCell::default();
        assert!(!cell.is_dirty());
        assert!(!cell.has_pending_mdei());
        assert!(!cell.is_dirty());
        cell.reset_with(std::ptr::null());
        assert!(!cell.is_dirty());
        let _r = cell.borrow_ref();
        assert!(!cell.is_dirty());
        drop(_r);

        // Mutating via `borrow_mut` on a fresh `State` (whose `State::dirty` is still false)
        // must still be cleared by `reset_with(null)`. Use `set_viewports` above `KEEP_BYTES`
        // so `clear()` -> `viewports.reuse()` drops the oversized buffer and restores `retained_bytes`.
        use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;
        let base_bytes = cell.borrow_ref().retained_bytes();
        let big_vp_count = crate::host::KEEP_BYTES / size_of::<D3D12_VIEWPORT>() + 16;
        let big_vps = vec![D3D12_VIEWPORT::default(); big_vp_count];
        cell.borrow_mut().set_viewports(&big_vps);
        assert!(cell.is_dirty());
        assert!(cell.borrow_ref().retained_bytes() > base_bytes + crate::host::KEEP_BYTES);
        cell.reset_with(std::ptr::null());
        assert!(!cell.is_dirty());
        assert_eq!(cell.borrow_ref().retained_bytes(), base_bytes);

        // `reset_with(non_null)` clears prior dirty state and marks dirty; `replace` clears dirty.
        cell.borrow_mut().set_viewports(&big_vps);
        let dummy_pipe: usize = 0;
        cell.reset_with(std::ptr::from_ref(&dummy_pipe).cast());
        assert!(cell.is_dirty());
        assert_eq!(cell.borrow_ref().retained_bytes(), base_bytes);
        cell.borrow_mut().set_viewports(&big_vps);
        let old = cell.replace(Box::default());
        assert!(!cell.is_dirty());
        assert!(old.retained_bytes() > base_bytes + crate::host::KEEP_BYTES);
        assert_eq!(cell.borrow_ref().retained_bytes(), base_bytes);
    }

    #[test]
    fn cross_family_texture_copy_routing_planning_and_fallback_counters() {
        use super::{
            BlockLayout, StagedTextureCopyStats, TextureCopyRoute, concrete_copy_format,
            format_staged_texture_copy_line, note_incompatible_texture_copy,
            plan_staged_texture_copy, take_staged_texture_copy_stats, texture_copy_route,
            try_stage_cross_format_texture_copy,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BOX, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_NONE,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

        const BC16: BlockLayout = BlockLayout { bytes: 16, dim: 4 };
        const BC8: BlockLayout = BlockLayout { bytes: 8, dim: 4 };
        const TEXEL4: BlockLayout = BlockLayout { bytes: 4, dim: 1 };
        const TEXEL1: BlockLayout = BlockLayout { bytes: 1, dim: 1 };

        // Identical & same-family stay direct.
        assert_eq!(texture_copy_route(98, 98), TextureCopyRoute::Direct);
        assert_eq!(texture_copy_route(97, 98), TextureCopyRoute::Direct); // BC7 typeless -> BC7 UNORM
        assert_eq!(texture_copy_route(76, 77), TextureCopyRoute::Direct); // BC3 typeless -> BC3 UNORM
        assert_eq!(texture_copy_route(27, 28), TextureCopyRoute::Direct); // RGBA8 typeless -> UNORM
        // Native uncompressed <-> BC same block byte width stay direct.
        assert_eq!(texture_copy_route(3, 98), TextureCopyRoute::Direct);
        assert_eq!(texture_copy_route(17, 71), TextureCopyRoute::Direct);
        // Cross-family same block layout stages (`BC3 <-> BC7`, `BC1 <-> BC4`, `D32 -> RGBA8`, `A8 <-> R8`).
        assert_eq!(texture_copy_route(77, 98), TextureCopyRoute::Staged(BC16));
        assert_eq!(texture_copy_route(98, 77), TextureCopyRoute::Staged(BC16));
        assert_eq!(texture_copy_route(71, 80), TextureCopyRoute::Staged(BC8));
        assert_eq!(texture_copy_route(80, 71), TextureCopyRoute::Staged(BC8));
        assert_eq!(texture_copy_route(40, 28), TextureCopyRoute::Staged(TEXEL4)); // D32_FLOAT -> RGBA8_UNORM
        assert_eq!(texture_copy_route(65, 61), TextureCopyRoute::Staged(TEXEL1)); // A8_UNORM -> R8_UNORM
        // Mismatched block sizes or 0 format -> Incompatible.
        assert_eq!(texture_copy_route(71, 98), TextureCopyRoute::Incompatible);
        assert_eq!(texture_copy_route(0, 28), TextureCopyRoute::Incompatible);

        // Typeless concrete format resolution.
        assert_eq!(concrete_copy_format(76), 77);
        assert_eq!(concrete_copy_format(97), 98);
        assert_eq!(concrete_copy_format(27), 28);

        let tex2d = |fmt: u32, w: u64, h: u32, mips: u16, array: u16, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: array,
            MipLevels: mips,
            Format: DXGI_FORMAT(fmt as i32),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };

        // 10x10 BC mip partial box [4, 4, 0, 10, 10, 1] -> aligned right/bottom to 12x12 (copy 8x8).
        let src_bc = tex2d(76, 10, 10, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        let dst_bc = tex2d(97, 16, 16, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        let plan = plan_staged_texture_copy(
            &dst_bc,
            0,
            [4, 4, 0],
            &src_bc,
            0,
            Some([4, 4, 0, 10, 10, 1]),
            BC16,
        )
        .expect("aligned BC partial box");
        assert_eq!(plan.src_footprint.Footprint.Format, DXGI_FORMAT(77));
        assert_eq!(plan.dst_footprint.Footprint.Format, DXGI_FORMAT(98));
        assert_eq!(plan.src_footprint.Footprint.Width, 8);
        assert_eq!(plan.src_footprint.Footprint.Height, 8);
        assert_eq!(plan.src_footprint.Footprint.RowPitch, 256);
        assert_eq!(plan.buffer_bytes, 512);
        assert_eq!(
            plan.src_box,
            Some(D3D12_BOX { left: 4, top: 4, front: 0, right: 12, bottom: 12, back: 1 })
        );

        // Full D32_FLOAT -> RGBA8_UNORM succeeds; partial D32_FLOAT is refused.
        let src_d32 = tex2d(40, 64, 32, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        let dst_rgba = tex2d(28, 64, 32, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        let d32_plan = plan_staged_texture_copy(&dst_rgba, 0, [0, 0, 0], &src_d32, 0, None, TEXEL4)
            .expect("full D32 -> RGBA8");
        assert_eq!(d32_plan.buffer_bytes, 256 * 32);
        assert!(
            plan_staged_texture_copy(&dst_rgba, 0, [0, 0, 0], &src_d32, 0, Some([0, 0, 0, 32, 32, 1]), TEXEL4)
                .is_none()
        );

        // 1D BC texture refused; 3D texture depth preserved.
        let mut src_1d = src_bc;
        src_1d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        assert!(plan_staged_texture_copy(&dst_bc, 0, [0, 0, 0], &src_1d, 0, None, BC16).is_none());
        let mut src_3d = dst_rgba;
        src_3d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        src_3d.DepthOrArraySize = 4;
        let mut dst_3d = src_3d;
        dst_3d.Format = DXGI_FORMAT(87); // BGRA8
        let p3d = plan_staged_texture_copy(&dst_3d, 0, [0, 0, 0], &src_3d, 0, None, TEXEL4).expect("3D staged");
        assert_eq!(p3d.src_footprint.Footprint.Depth, 4);

        // Fallback & counter paths: drain any prior counts first.
        let _ = take_staged_texture_copy_stats();
        let mut recorded = false;
        assert!(try_stage_cross_format_texture_copy(
            &dst_bc,
            0,
            [0, 0, 0],
            &src_bc,
            0,
            None,
            BC16,
            |bytes| Some(bytes),
            |p, b| {
                assert_eq!(p.buffer_bytes, b);
                recorded = true;
            },
        ));
        assert!(recorded);
        assert!(!try_stage_cross_format_texture_copy(
            &dst_bc,
            0,
            [1, 0, 0], // unaligned destination X -> refused
            &src_bc,
            0,
            None,
            BC16,
            |_| Some(()),
            |_, _| panic!("must not record refused plan"),
        ));
        assert!(!try_stage_cross_format_texture_copy::<()>(
            &dst_bc,
            0,
            [0, 0, 0],
            &src_bc,
            0,
            None,
            BC16,
            |_| None, // allocation failure -> no_buffer fallback
            |_, _| panic!("must not record on alloc failure"),
        ));
        note_incompatible_texture_copy(71, 98);
        let stats = take_staged_texture_copy_stats();
        assert_eq!(
            stats,
            StagedTextureCopyStats { staged: 1, refused: 1, no_buffer: 1, incompatible: 1 }
        );
        assert!(format_staged_texture_copy_line(stats).is_some());
        assert!(format_staged_texture_copy_line(StagedTextureCopyStats::default()).is_none());
    }

    #[test]
    fn detached_coalesce_respects_readback_holds_and_split_lifetimes() {
        use super::can_coalesce_detached_next;
        let h1 = std::sync::Arc::new(1u8);
        let h2 = std::sync::Arc::new(2u8);
        let s1 = std::sync::Arc::new(10u8);
        let s2 = std::sync::Arc::new(20u8);

        // Plain chunks with no holds or splits coalesce freely.
        assert!(can_coalesce_detached_next::<u8, u8>(&None, &None, &None, &None));
        // Same readback hold: non-last -> non-last and non-last -> last coalesce.
        assert!(can_coalesce_detached_next::<u8, u8>(
            &None,
            &Some((std::sync::Arc::clone(&h1), false)),
            &None,
            &Some((std::sync::Arc::clone(&h1), false)),
        ));
        assert!(can_coalesce_detached_next::<u8, u8>(
            &None,
            &Some((std::sync::Arc::clone(&h1), false)),
            &None,
            &Some((std::sync::Arc::clone(&h1), true)),
        ));
        // Once `last = true` was seen, stop extending the run.
        assert!(!can_coalesce_detached_next::<u8, u8>(
            &None,
            &Some((std::sync::Arc::clone(&h1), true)),
            &None,
            &None,
        ));
        // Distinct readback holds never coalesce.
        assert!(!can_coalesce_detached_next::<u8, u8>(
            &None,
            &Some((std::sync::Arc::clone(&h1), false)),
            &None,
            &Some((std::sync::Arc::clone(&h2), false)),
        ));
        // Introducing a readback hold onto an unheld run does not coalesce.
        assert!(!can_coalesce_detached_next::<u8, u8>(
            &None,
            &None,
            &None,
            &Some((std::sync::Arc::clone(&h1), false)),
        ));
        // Shared SplitRecording coalesces; distinct or newly introduced split does not.
        assert!(can_coalesce_detached_next::<u8, u8>(
            &Some(std::sync::Arc::clone(&s1)),
            &None,
            &Some(std::sync::Arc::clone(&s1)),
            &None,
        ));
        assert!(can_coalesce_detached_next::<u8, u8>(
            &Some(std::sync::Arc::clone(&s1)),
            &None,
            &None,
            &None,
        ));
        assert!(!can_coalesce_detached_next::<u8, u8>(
            &Some(std::sync::Arc::clone(&s1)),
            &None,
            &Some(std::sync::Arc::clone(&s2)),
            &None,
        ));
        assert!(!can_coalesce_detached_next::<u8, u8>(
            &None,
            &None,
            &Some(std::sync::Arc::clone(&s1)),
            &None,
        ));
    }

    #[test]
    fn state_sane_rejects_null_low_and_misaligned_pointers() {
        let align = std::mem::align_of::<crate::draw::State>();
        assert!(!super::state_sane(0));
        assert!(!super::state_sane(0x890));
        assert!(!super::state_sane(0xffff));
        let good = 0x20_0000usize.next_multiple_of(align);
        assert!(super::state_sane(good));
        if align > 1 {
            assert!(!super::state_sane(good + 1));
        }
        let boxed = Box::new(crate::draw::State::default());
        let cell = super::StateCell::new(boxed, false);
        assert!(cell.is_sane());
    }

    #[test]
    fn pending_writes_lifecycle_and_coalescing() {
        use super::{
            LIST_FUNCTIONS, List, StateCell, Written, can_defer_writes, detach, detach_parts,
            has_any_host_lists, has_pending_writes, reset, write32,
        };
        use crate::object::Object;

        let make_list = || {
            Box::new(List {
                object: Object::new(&LIST_FUNCTIONS),
                kind: 0,
                put: [0; 5],
                reserved: [0; 64],
                graphics_root_headers: [0; 128],
                compute_root_headers: [0; 128],
                pipeline_shadow: [0; 8],
                newer: [0; 256],
                earlier: Vec::new(),
                syncs: std::sync::atomic::AtomicU32::new(0),
                taken: std::sync::atomic::AtomicBool::new(false),
                worked: std::sync::atomic::AtomicBool::new(false),
                has_uploads: std::sync::atomic::AtomicBool::new(false),
                has_pending_chunks: false,
                split_active: false,
                needs_replay: false,
                draw_ops: 0,
                state: StateCell::default(),
                host: None,
                encoder: None,
                uploads: Default::default(),
                gate: Vec::new(),
                pending_barriers: None,
                pending_writes: Vec::new(),
            })
        };

        let mut target_word: u32 = 0;
        let mut first_word: u32 = 0;
        let addr = std::ptr::addr_of_mut!(target_word) as u64;
        let first_addr = std::ptr::addr_of_mut!(first_word) as u64;
        let mut list = make_list();
        let this = std::ptr::from_mut(&mut *list).cast();

        let expected_defer = can_defer_writes(&list);
        write32(this, first_addr, 0xCAFE_BABE, 0, 0);
        assert!(list.earlier.is_empty(), "unwaited write32 must not split HostList");
        if expected_defer {
            assert!(
                list.host.is_none(),
                "unwaited write32 on empty list must NOT open a D3D12 HostList"
            );
            assert!(has_pending_writes(&list));
            assert!(has_any_host_lists(this));
            // Coalescing check: two write-only lists detached together materialize at most ONE fallback HostList.
            let mut list2 = make_list();
            list2.pending_writes.push((addr, Written::Value(0x1234_5678), 4));
            let this2 = std::ptr::from_mut(&mut *list2).cast();
            let (taken, order) = detach(&[this, this2]);
            assert_eq!(taken.len(), 1, "write-only lists must coalesce onto 1 fallback HostList");
            assert_eq!(order, vec![0]);
            assert!(!has_pending_writes(&list));
            assert!(!has_pending_writes(&list2));
            if let Some(h) = taken[0].as_host() {
                h.run_writes();
                assert_eq!(first_word, 0xCAFE_BABE);
                assert_eq!(target_word, 0x1234_5678);
            }
            drop(taken);

            // `detach_parts` also coalesces write-only lists onto 1 fallback HostList.
            list.pending_writes.push((addr, Written::Value(0x8765_4321), 4));
            let parts = detach_parts(&[this]);
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].1.len(), 1);
            assert!(!has_pending_writes(&list));
            if let Some(h) = parts[0].1[0].as_host() {
                h.run_writes();
                assert_eq!(target_word, 0x8765_4321);
            }
            drop(parts);
        } else {
            assert_eq!(first_word, 0xCAFE_BABE);
            // Manual `pending_writes` marks `has_any_host_lists` and flushes via headless fallback.
            list.pending_writes.push((addr, Written::Value(0x1234_5678), 4));
            assert!(has_pending_writes(&list));
            assert!(has_any_host_lists(this));
            let (taken, order) = detach(&[this]);
            assert!(taken.is_empty());
            assert!(order.is_empty());
            assert!(!has_pending_writes(&list));
            assert_eq!(target_word, 0x1234_5678);

            list.pending_writes.push((addr, Written::Value(0x8765_4321), 4));
            let parts = detach_parts(&[this]);
            assert!(parts.is_empty());
            assert!(!has_pending_writes(&list));
            assert_eq!(target_word, 0x8765_4321);
        }

        // `reset` discards unsubmitted `pending_writes` without executing them.
        list.pending_writes.push((addr, Written::Value(0xDEAD_BEEF), 4));
        let dummy_alloc: usize = 1;
        let hr = reset(this, std::ptr::from_ref(&dummy_alloc).cast(), std::ptr::null());
        assert_eq!(hr, crate::object::S_OK);
        assert!(!has_pending_writes(&list));
        assert_eq!(target_word, 0x8765_4321);
    }

    #[test]
    fn bounded_tls_freelist_and_upload_pool_recycle_cleanly() {
        use super::{
            UPLOAD_BUCKET_SIZES, keep_pooled_box, recycle_upload_blocks, recycle_upload_blocks_tls,
            take_pooled_box, take_upload_block,
        };
        thread_local! {
            static TEST_TLS: std::cell::RefCell<Vec<Box<Vec<u32>>>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        let global: std::sync::Mutex<Vec<Box<Vec<u32>>>> = std::sync::Mutex::new(Vec::new());
        // Push 5 items with tls_max=2, global_max=2: 2 TLS, 2 global, 1 dropped.
        for i in 0..5u32 {
            keep_pooled_box(Box::new(vec![i]), Vec::clear, &TEST_TLS, 2, &global, 2);
        }
        assert_eq!(TEST_TLS.with(|c| c.borrow().len()), 2);
        assert_eq!(global.lock().unwrap().len(), 2);
        for _ in 0..4 {
            let b = take_pooled_box(&TEST_TLS, &global);
            assert!(b.is_empty());
        }
        assert_eq!(TEST_TLS.with(|c| c.borrow().len()), 0);
        assert_eq!(global.lock().unwrap().len(), 0);

        // Dirty recycled upload block comes back exact-length zero-initialized.
        let mut b = take_upload_block(128);
        assert_eq!(b.len(), 128);
        assert_eq!(b.capacity(), UPLOAD_BUCKET_SIZES[0]);
        b.fill(0xAA);
        recycle_upload_blocks_tls(vec![b]);
        let b2 = take_upload_block(96);
        assert_eq!(b2.len(), 96);
        assert!(b2.iter().all(|&x| x == 0));
        // Oversized blocks bypass the pool cleanly into `dropped`.
        let mut dropped = Vec::new();
        recycle_upload_blocks(vec![vec![1u8; UPLOAD_BUCKET_SIZES[3] + 1]], &mut dropped);
        assert_eq!(dropped.len(), 1);
    }

    #[test]
    fn deferred_compute_open_is_strictly_per_recording_and_fail_closed() {
        use super::{
            Barrier, can_continue_compute_legacy_barriers, can_open_compute_with,
            parse_deferred_compute_switch,
        };
        // Default OFF while RenderGraph async_windows=0.0 (`NS3-3.2` W53).
        assert!(!parse_deferred_compute_switch(None));
        assert!(!parse_deferred_compute_switch(Some("")));
        assert!(!parse_deferred_compute_switch(Some("0")));
        assert!(parse_deferred_compute_switch(Some("1")));
        assert!(parse_deferred_compute_switch(Some("on")));
        assert!(parse_deferred_compute_switch(Some("true")));
        assert!(parse_deferred_compute_switch(Some("yes")));
        // Eligible pure-compute first dispatch on `kind == 0`.
        assert!(can_open_compute_with(0, true, true, false, false, true, false, 0, true));
        // Any disqualifier forces DIRECT cleanly (zero slot blacklist).
        assert!(!can_open_compute_with(2, true, true, false, false, true, false, 0, true));
        assert!(!can_open_compute_with(0, false, true, false, false, true, false, 0, true));
        assert!(!can_open_compute_with(0, true, false, false, false, true, false, 0, true));
        assert!(!can_open_compute_with(0, true, true, true, false, true, false, 0, true));
        assert!(!can_open_compute_with(0, true, true, false, true, true, false, 0, true));
        assert!(!can_open_compute_with(0, true, true, false, false, false, false, 0, true));
        assert!(!can_open_compute_with(0, true, true, false, false, true, true, 0, true));
        assert!(!can_open_compute_with(0, true, true, false, false, true, false, 1, true));
        assert!(!can_open_compute_with(0, true, true, false, false, true, false, 0, false));

        // Compute-safe legacy barrier continuation checks.
        let mk = |kind: u32, flags: u32, first: usize, before: u32, after: u32| Barrier {
            kind,
            flags,
            first: first as crate::object::This,
            second: (u64::from(before) << 32) | u64::from(u32::MAX),
            last: u64::from(after),
        };
        assert!(can_continue_compute_legacy_barriers(&[mk(0, 0, 1, 0x8, 0x40)]));
        assert!(can_continue_compute_legacy_barriers(&[mk(0, 0, 0, 0x4, 0x8)])); // null ignored
        assert!(!can_continue_compute_legacy_barriers(&[mk(0, 1, 1, 0x8, 0x40)])); // BEGIN_ONLY
        assert!(!can_continue_compute_legacy_barriers(&[mk(0, 0, 1, 0x8, 0x4)])); // RENDER_TARGET
        assert!(!can_continue_compute_legacy_barriers(&[mk(1, 0, 1, 0, 0)])); // aliasing
        assert!(!can_continue_compute_legacy_barriers(&[mk(0, 0, 1, 0x8, 0x80)])); // PIXEL_SR
    }

    #[test]
    fn b12_rootsize_uav_binds_bypass_pending_srv_size() {
        crate::rootsize::hooked();
        let addr = 0x0000_0040_0030_0000;
        crate::rootsize::learned(false, addr, 0x800);
        crate::rootsize::learned(true, addr, 0x900);
        assert_eq!(super::state::uav_root_size(false, 0, addr), 0);
        assert_eq!(super::state::uav_root_size(true, 0, addr), 0);
        // Pending SRV sizes remain intact for the actual SRV binds.
        assert_eq!(crate::rootsize::bound(false, false, 0, addr), Some(0x800));
        assert_eq!(crate::rootsize::bound(true, false, 0, addr), Some(0x900));
    }

    #[test]
    fn clear_state_slot_is_wired_in_both_tables() {
        use super::{LIST_FUNCTIONS, NEWER_LIST_FUNCTIONS, clear_state};
        assert_eq!(LIST_FUNCTIONS.0[11], clear_state as *const ());
        assert_eq!(NEWER_LIST_FUNCTIONS.0[11], clear_state as *const ());
    }

    #[test]
    fn clear_rects_arg_rejects_null_ptr_with_nonzero_count_and_preserves_all_rects() {
        use super::{Rect, clear_rects_arg};
        assert!(matches!(clear_rects_arg(0, std::ptr::null()), Some(None)));
        assert!(clear_rects_arg(1, std::ptr::null()).is_none());
        assert!(clear_rects_arg(4, std::ptr::null()).is_none());
        let sample = [
            Rect { left: 0, top: 0, right: 10, bottom: 20 },
            Rect { left: 5, top: 6, right: 30, bottom: 40 },
            Rect { left: 10, top: 12, right: 50, bottom: 60 },
        ];
        let got = clear_rects_arg(sample.len() as u32, sample.as_ptr())
            .expect("valid rects")
            .expect("non-empty slice");
        assert_eq!(got.len(), 3);
        assert_eq!((got[0].left, got[0].right, got[2].top, got[2].bottom), (0, 10, 12, 60));
    }
}
