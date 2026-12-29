//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

mod bound;
pub(crate) mod host;
pub(crate) mod indirection;
pub(crate) mod keptsweep;
pub(crate) mod mirror;
#[cfg(test)]
mod read_tests;
mod setnames;
pub(crate) mod stage;

/// Offline translation as on a host whose view heap ends in the null slot
/// `null_slot`: the translator gets the two clamps the game sets from its
/// heap (`host::probe_view_limit`), the heap's null slot and the end of the
/// title's slots.
pub fn translate_as_host(null_slot: u32) {
    larp_shader::emit::set_view_heap_limit(null_slot);
    larp_shader::emit::set_view_title_limit(host::title_end(null_slot.saturating_add(1)));
}

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

/// Monotonic identity for every [`Heap`] instance (0 is reserved for unbound
/// draw state). Prevents ABA dynamic-slot retirement when a new heap is
/// allocated at the address of a previously dropped heap (`W8A-14`).
static NEXT_HEAP_KEY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    key: usize,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`. Kept uninitialized on
    /// transient failure so subsequent attempts can retry (`01-vodka 3bf6b12` / #4842).
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    pending: std::sync::Mutex<PendingWrites>,
}

#[derive(Default)]
struct PendingWrites {
    slots: Vec<u32>,
    retry: Option<Box<HeapRetry>>,
}

/// Only allocated if creating a host heap failed. Replay reads each slot's
/// current contents, so repeated writes need no second entry during recovery.
struct HeapRetry {
    seen: std::collections::HashSet<u32>,
    next: std::time::Instant,
}

impl PendingWrites {
    fn failed(&mut self, now: std::time::Instant) {
        if let Some(retry) = &mut self.retry {
            // Allow one immediate retry, then back off to avoid a driver call per draw.
            retry.next = now + std::time::Duration::from_secs(1);
        } else {
            let mut seen = std::collections::HashSet::new();
            self.slots.retain(|&i| seen.insert(i));
            self.retry = Some(Box::new(HeapRetry { seen, next: now }));
        }
    }

    fn queue(&mut self, slot: u32) {
        if let Some(retry) = &mut self.retry {
            if retry.seen.insert(slot) {
                self.slots.push(slot);
            }
        } else {
            self.slots.push(slot);
        }
    }
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Stable monotonic heap identity (never reused across reallocations).
    #[inline(always)]
    pub(crate) fn key(&self) -> usize {
        self.key
    }

    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[inline(always)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        self.host_init()
    }

    #[cold]
    #[inline(never)]
    fn host_init(&self) -> Option<&host::HostHeap> {
        self.host_with(std::time::Instant::now, host::HostHeap::new)
    }

    fn host_with(
        &self,
        now: impl Fn() -> std::time::Instant,
        make: impl FnOnce(bool, u32) -> Option<host::HostHeap>,
    ) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        let at = now();
        if pending.retry.as_ref().is_some_and(|r| at < r.next) {
            return None;
        }
        let Some(step) = increment(self.desc.kind).map(u64::from) else {
            return None;
        };
        let Some(h) = make(self.samplers(), self.desc.count) else {
            pending.failed(at);
            return None;
        };
        for i in pending.slots.drain(..) {
            h.mirror(i, self.start + u64::from(i) * step, false);
        }
        pending.retry = None;
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        // Never store `None` here so transient failures remain retryable.
        self.host.get_or_init(|| Some(h)).as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[inline]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let shift = increment_shift(self.desc.kind)?;
        (index < self.desc.count).then(|| self.start + (u64::from(index) << shift))
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    #[inline]
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let shift = increment_shift(self.desc.kind)?;
        let at = handle.checked_sub(self.start)?;
        let index = at >> shift;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }

    /// The handle past this heap's last descriptor (its start for a kind
    /// with no step, where [`Heap::index`] finds none). A handle at or past
    /// the start lies in the heap exactly when it is below this: for
    /// integers, floor((handle - start) / step) < count is
    /// handle - start < step * count. A run of handles from one that lies in
    /// the heap is so tested with no division.
    #[inline]
    pub(crate) fn end(&self) -> u64 {
        increment_shift(self.desc.kind).map_or(self.start, |shift| self.start + (u64::from(self.desc.count) << shift))
    }

    /// Returns `(start, shift, span_bytes)` once so hot loops (`stage_lists`,
    /// `direct_constants`) avoid re-decoding `desc.kind` or dividing by 32 per slot.
    #[inline(always)]
    pub(crate) fn bounds(&self) -> Option<(u64, u32, u64)> {
        let shift = increment_shift(self.desc.kind)?;
        Some((self.start, shift, u64::from(self.desc.count) << shift))
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

#[cfg(test)]
pub(crate) fn test_view_heap() -> Box<Heap> {
    Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        key: NEXT_HEAP_KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        desc: HeapDesc { kind: VIEWS_KIND, count: 32, flags: SHADER_VISIBLE, nodes: 0 },
        start: 0,
        memory: None,
        host: Default::default(),
        pending: Default::default(),
    })
}

/// Shader-visible heaps by address range and monotonic identity:
/// `(start, end, heap_ptr, heap_key)`. Changed when a heap is made or dropped,
/// and held by [`release_dynamic`] over its use of one.
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// Number of cacheline-padded registry shards (`46-ravana` `85572445`).
const DESC_HEAP_SHARDS: usize = 16;

#[repr(align(64))]
struct HeapRegistryShard(std::sync::RwLock<Vec<(u64, u64, usize, usize)>>);

impl HeapRegistryShard {
    const fn new() -> Self {
        Self(std::sync::RwLock::new(Vec::new()))
    }
}

/// Complete copies of [`SHADER_HEAPS`] across 16 cacheline-padded shards so
/// concurrent readers (`release_dynamic`, `release_dynamic_batch`,
/// `rebind_pending`, `slots_placed_in`, `remake_placed_in`) avoid bouncing a
/// single `RwLock` line across cores. Writes update every shard sequentially
/// under [`SHADER_HEAPS`] write serialization so `Heap::drop` still guarantees
/// zero live readers hold a dropped heap pointer.
static SHADER_HEAPS_SHARDS: [HeapRegistryShard; DESC_HEAP_SHARDS] =
    [const { HeapRegistryShard::new() }; DESC_HEAP_SHARDS];

/// Whether 16-shard cacheline-padded descriptor-heap registry reads are enabled
/// (`LARP_DESC_HEAP_SHARDS`, default ON; `0`/`off`/`false`/`no` uses the single lock).
#[inline(always)]
const fn desc_heap_shards_enabled() -> bool {
    true
}

#[inline]
fn thread_heap_shard() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % DESC_HEAP_SHARDS;
    }
    SHARD.with(|&s| s)
}

#[inline]
fn read_shader_heaps() -> std::sync::RwLockReadGuard<'static, Vec<(u64, u64, usize, usize)>> {
    if desc_heap_shards_enabled() {
        SHADER_HEAPS_SHARDS[thread_heap_shard()]
            .0
            .read()
            .unwrap_or_else(|e| e.into_inner())
    } else {
        SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner())
    }
}

const SHADER_HEAPS_INLINE: usize = 8;

/// Cache-line-aligned immutable snapshot of live shader-visible descriptor heaps
/// stored as `(start, span, heap_ptr)` where `span = end.saturating_sub(start)`.
/// The first 2 heaps sit alongside `count` inside the first 64-byte cache line
/// so [`shader_slot`] resolves shader-heap hits inline without a cold call or
/// `Vec` indirection.
#[repr(align(64))]
struct ShaderHeapSnap {
    count: usize,
    entries: [(u64, u64, usize); SHADER_HEAPS_INLINE],
    overflow: Vec<(u64, u64, usize)>,
}

/// Cache-line-isolated snapshot pointer and conservative address envelope
/// `[min, min + len)` across all live shader-visible descriptor heaps, rejecting
/// the 99.14% non-shader CPU-heap writes in ONE unsigned range compare
/// (`handle.wrapping_sub(min) < len`) without dereferencing `read` or
/// false-sharing against adjacent writable statics.
#[repr(C, align(64))]
struct ShaderHeapBounds {
    len: std::sync::atomic::AtomicU64,
    min: std::sync::atomic::AtomicU64,
    read: std::sync::atomic::AtomicPtr<ShaderHeapSnap>,
}

/// [`SHADER_HEAPS`] as of its last change, for [`shader_slot`]: every
/// recording thread asks at every descriptor the title writes, and a lock's
/// count, even one only read, is a line of memory they pass between them. A
/// snapshot is published whole and stays for the run (a reader may be in it):
/// one for each heap made or dropped, a few a run. A reader in an older
/// snapshot may find a heap dropped since, where the lock had the drop wait for
/// it: only for a descriptor the title writes into a heap it is releasing,
/// whose callers used the heap past the lock as well.
static SHADER_HEAPS_BOUNDS: ShaderHeapBounds = ShaderHeapBounds {
    len: std::sync::atomic::AtomicU64::new(0),
    min: std::sync::atomic::AtomicU64::new(u64::MAX),
    read: std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()),
};

/// Changes [`SHADER_HEAPS`] by `f` and publishes it.
fn shader_heaps_change(f: impl FnOnce(&mut Vec<(u64, u64, usize, usize)>)) {
    let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    f(&mut heaps);
    for shard in &SHADER_HEAPS_SHARDS {
        let mut s = shard.0.write().unwrap_or_else(|e| e.into_inner());
        s.clone_from(&heaps);
    }
    let (mut lo, mut hi) = (u64::MAX, 0u64);
    let mut entries = [(0u64, 0u64, 0usize); SHADER_HEAPS_INLINE];
    let mut overflow = Vec::new();
    for (i, &(s, e, h, _)) in heaps.iter().enumerate() {
        lo = lo.min(s);
        hi = hi.max(e);
        let item = (s, e.saturating_sub(s), h);
        if i < SHADER_HEAPS_INLINE {
            entries[i] = item;
        } else {
            overflow.push(item);
        }
    }
    let read = Box::leak(Box::new(ShaderHeapSnap {
        count: heaps.len(),
        entries,
        overflow,
    }));
    let new_len = hi.saturating_sub(lo);
    let old_len = SHADER_HEAPS_BOUNDS.len.load(std::sync::atomic::Ordering::Relaxed);
    SHADER_HEAPS_BOUNDS.read.store(read, std::sync::atomic::Ordering::Release);
    if new_len == 0 {
        SHADER_HEAPS_BOUNDS.len.store(0, std::sync::atomic::Ordering::Release);
        SHADER_HEAPS_BOUNDS.min.store(u64::MAX, std::sync::atomic::Ordering::Release);
    } else if old_len == 0 {
        SHADER_HEAPS_BOUNDS.min.store(lo, std::sync::atomic::Ordering::Release);
        SHADER_HEAPS_BOUNDS.len.store(new_len, std::sync::atomic::Ordering::Release);
    } else {
        SHADER_HEAPS_BOUNDS.len.store(u64::MAX, std::sync::atomic::Ordering::Release);
        SHADER_HEAPS_BOUNDS.min.store(lo, std::sync::atomic::Ordering::Release);
        SHADER_HEAPS_BOUNDS.len.store(new_len, std::sync::atomic::Ordering::Release);
    }
}

/// Whether any shader-visible descriptor heap overlaps `[start, start + len)`.
#[inline]
fn shader_range_overlaps(start: u64, len: u64) -> bool {
    let Some(end) = start.checked_add(len) else {
        return true;
    };
    let span = SHADER_HEAPS_BOUNDS.len.load(std::sync::atomic::Ordering::Acquire);
    if span == 0 {
        return false;
    }
    let min = SHADER_HEAPS_BOUNDS.min.load(std::sync::atomic::Ordering::Relaxed);
    if start >= min.saturating_add(span) || end <= min {
        return false;
    }
    // SAFETY: null, or a snapshot published for the run.
    let Some(snap) = (unsafe { SHADER_HEAPS_BOUNDS.read.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
        return false;
    };
    let n = snap.count.min(SHADER_HEAPS_INLINE);
    for &(hs, hspan, _) in &snap.entries[..n] {
        if hspan > 0 && start < hs.saturating_add(hspan) && hs < end {
            return true;
        }
    }
    if snap.count > SHADER_HEAPS_INLINE {
        return snap
            .overflow
            .iter()
            .any(|&(hs, hspan, _)| hspan > 0 && start < hs.saturating_add(hspan) && hs < end);
    }
    false
}

static DRAW_CPU_OPT_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DRAW_CPU_OPT_LOGGED_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static DRAW_CPU_OPT_COUNTS: [std::sync::atomic::AtomicU64; 5] = [
    const { std::sync::atomic::AtomicU64::new(0) };
    5
];
const DRAW_CPU_OPT_FLUSH_BATCH: u32 = 4096;

#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum DrawCpuOpt {
    LookedReused = 0,
    TableGuardHoisted = 1,
    TableGuardReentrant = 2,
    TlsHeapHit = 3,
    BufShapeWay1 = 4,
}

thread_local! {
    static DRAW_CPU_OPT_TLS: [std::cell::Cell<u32>; 5] = const { [const { std::cell::Cell::new(0) }; 5] };
}

fn draw_cpu_opt_setting(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Burn-in kill-switch for Cycle 11 CPU `draw.rs` + `descriptor` hotspot opts
/// (default ON; `LARP_DRAW_CPU_OPT=0` restores prior behavior).
#[inline(always)]
pub(crate) fn draw_cpu_opt_enabled() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let s = DRAW_CPU_OPT_STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static INIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *INIT.get_or_init(|| {
            let on = draw_cpu_opt_setting(std::env::var("LARP_DRAW_CPU_OPT").ok().as_deref());
            tracing::info!(
                on,
                "draw/desc: Cycle 11 CPU hotspot opts (LARP_DRAW_CPU_OPT)"
            );
            on
        });
        DRAW_CPU_OPT_STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

#[cold]
#[inline(never)]
fn flush_draw_cpu_opt(idx: usize, bit: u8, n: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let total = DRAW_CPU_OPT_COUNTS[idx].fetch_add(u64::from(n), Relaxed) + u64::from(n);
    let prev = DRAW_CPU_OPT_LOGGED_MASK.fetch_or(bit, Relaxed);
    if (prev & bit) == 0 || total == 65_536 || (total & 0xFF_FFFF) == 0 {
        tracing::info!(
            looked_reused = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::LookedReused as usize].load(Relaxed),
            table_guard_hoisted = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::TableGuardHoisted as usize].load(Relaxed),
            table_guard_reentrant = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::TableGuardReentrant as usize].load(Relaxed),
            tls_heap_hits = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::TlsHeapHit as usize].load(Relaxed),
            buf_shape_way1_hits = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::BufShapeWay1 as usize].load(Relaxed),
            "draw/desc: c11 cpu opt active (LARP_DRAW_CPU_OPT)"
        );
    }
}

#[inline(always)]
pub(crate) fn count_draw_cpu_opt(kind: DrawCpuOpt) {
    use std::sync::atomic::Ordering::Relaxed;
    let idx = kind as usize;
    let bit = 1u8 << idx;
    if (DRAW_CPU_OPT_LOGGED_MASK.load(Relaxed) & bit) == 0 {
        flush_draw_cpu_opt(idx, bit, 1);
        return;
    }
    DRAW_CPU_OPT_TLS.with(|tls| {
        let next = tls[idx].get().wrapping_add(1);
        if next >= DRAW_CPU_OPT_FLUSH_BATCH {
            tls[idx].set(0);
            flush_draw_cpu_opt(idx, bit, next);
        } else {
            tls[idx].set(next);
        }
    });
}

#[derive(Clone, Copy)]
struct ShaderSlotTlsHint {
    snap_ptr: *const ShaderHeapSnap,
    start: u64,
    hspan: u64,
    heap_ptr: usize,
    shift: u8,
}

impl ShaderSlotTlsHint {
    const EMPTY: Self = Self {
        snap_ptr: std::ptr::null(),
        start: 0,
        hspan: 0,
        heap_ptr: 0,
        shift: 0,
    };
}

thread_local! {
    static SHADER_SLOT_HINT: std::cell::Cell<ShaderSlotTlsHint> =
        const { std::cell::Cell::new(ShaderSlotTlsHint::EMPTY) };
}

#[inline(always)]
fn cache_shader_slot_hint(snap_ptr: *const ShaderHeapSnap, heap: &Heap, at: usize) {
    // Store the exact `count << shift` span so a TLS hint hit can compute
    // `((handle - hint.start) >> hint.shift) as u32` without re-reading
    // `heap.desc.kind`, `heap.start`, or `heap.desc.count` (handles `count == 0`).
    if let Some(shift) = increment_shift(heap.desc.kind) {
        SHADER_SLOT_HINT.with(|c| {
            c.set(ShaderSlotTlsHint {
                snap_ptr,
                start: heap.start,
                hspan: u64::from(heap.desc.count) << shift,
                heap_ptr: at,
                shift: shift as u8,
            });
        });
    }
}

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[inline(always)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let span = SHADER_HEAPS_BOUNDS.len.load(std::sync::atomic::Ordering::Acquire);
    if span == 0 {
        return None;
    }
    let min = SHADER_HEAPS_BOUNDS.min.load(std::sync::atomic::Ordering::Relaxed);
    if handle.wrapping_sub(min) >= span {
        return None;
    }
    let snap_ptr = SHADER_HEAPS_BOUNDS.read.load(std::sync::atomic::Ordering::Acquire);
    if snap_ptr.is_null() {
        return None;
    }
    let opt_on = draw_cpu_opt_enabled();
    if opt_on {
        let hint = SHADER_SLOT_HINT.with(std::cell::Cell::get);
        let at = handle.wrapping_sub(hint.start);
        if hint.snap_ptr == snap_ptr && at < hint.hspan {
            count_draw_cpu_opt(DrawCpuOpt::TlsHeapHit);
            // SAFETY: `hint.snap_ptr == snap_ptr` matches the live `Acquire`-loaded
            // `SHADER_HEAPS_BOUNDS.read` snapshot (never freed/reused for the run),
            // `hint.heap_ptr` came directly from that snapshot, and `hint.hspan`
            // equals `u64::from(heap.desc.count) << hint.shift` for `hint.start == heap.start`.
            let heap = unsafe { &*(hint.heap_ptr as *const Heap) };
            return Some((heap, (at >> hint.shift) as u32));
        }
    }
    // SAFETY: null checked above, or a snapshot published for the run.
    let snap = unsafe { &*snap_ptr };
    let n = snap.count.min(SHADER_HEAPS_INLINE);
    for &(start, hspan, at) in &snap.entries[..n] {
        if handle.wrapping_sub(start) < hspan {
            // SAFETY: a heap is in the snapshot until it is dropped, and the title
            // writes no descriptor into a heap it is releasing ([`SHADER_HEAPS_READ`]).
            let heap = unsafe { &*(at as *const Heap) };
            let index = heap.index(handle)?;
            if opt_on {
                cache_shader_slot_hint(snap_ptr, heap, at);
            }
            return Some((heap, index));
        }
    }
    if snap.count > SHADER_HEAPS_INLINE {
        return shader_slot_overflow(snap, snap_ptr, handle, opt_on);
    }
    None
}

#[cold]
#[inline(never)]
fn shader_slot_overflow<'a>(
    snap: &ShaderHeapSnap,
    snap_ptr: *const ShaderHeapSnap,
    handle: u64,
    opt_on: bool,
) -> Option<(&'a Heap, u32)> {
    let &(_, _, at) = snap
        .overflow
        .iter()
        .find(|&&(start, hspan, _)| handle.wrapping_sub(start) < hspan)?;
    // SAFETY: a heap is in the snapshot until it is dropped, and the title
    // writes no descriptor into a heap it is releasing ([`SHADER_HEAPS_READ`]).
    let heap = unsafe { &*(at as *const Heap) };
    let index = heap.index(handle)?;
    if opt_on {
        cache_shader_slot_hint(snap_ptr, heap, at);
    }
    Some((heap, index))
}

/// Returns owned COM references (`add_ref` already called; caller must call
/// [`release_heap`]) to every live shader-visible view heap whose `HostHeap`
/// is already initialized. Used by `draw::prewarm_heap_pass_tick()` during
/// loading screens (`17F-2`).
pub(crate) fn initialized_view_heaps() -> Vec<This> {
    // Take write lock so we are mutually exclusive with both `Heap::drop`
    // (which removes itself under `SHADER_HEAPS.write()`) and any concurrent
    // caller. Every heap with `host.get().is_some_and(Option::is_some)` has
    // already completed `hand_out()` (`refs >= 1`); if `release_boxed` just
    // dropped its last ref (`1 -> 0`) and is paused inside `Heap::drop`,
    // `object::add_ref` observes `0 -> 1` (returns `1`) and we skip it without
    // calling `release_heap`.
    let heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for &(_, _, at, _) in heaps.iter() {
        // SAFETY: `Heap::drop` cannot drop struct fields while we hold `SHADER_HEAPS.write()`.
        let heap = unsafe { &*(at as *const Heap) };
        if !heap.samplers() && heap.host.get().is_some_and(Option::is_some) {
            let this = at as This;
            if object::add_ref(this) >= 2 {
                out.push(this);
            }
        }
    }
    out
}

/// Runs `f` on already-resolved `(heap, index)`'s host heap once materialized,
/// or queues `index` in `heap.pending` for replay on first bind when
/// `heap.host` is not yet created (`28-vodka-gtx10` / `Androtim/MiniXS #469/#471`,
/// `larpcity/larp #939`, clean-room GPL-3.0-or-later, owner-approved 2026-12-21).
#[inline]
fn with_heap_slot_or_pending(
    heap: &Heap,
    index: u32,
    f: impl FnOnce(&host::HostHeap, u32),
) {
    // The host heap is there (it is published once, after the writes that
    // waited were replayed, [`Heap::host`]): nothing waits, and the lock
    // over the waiting writes is not taken.
    if let Some(host) = heap.host.get() {
        if let Some(host) = host {
            f(host, index);
        }
        return;
    }
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.queue(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                f(host, index);
            }
        }
    }
}

/// Mirrors already-resolved `(heap, index)` at `handle`.
#[inline]
fn mirror_slot(heap: &Heap, index: u32, handle: u64, by: host::By) {
    with_heap_slot_or_pending(heap, index, |host, idx| {
        host.mirror_by_discard(idx, handle, by);
    });
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
fn mirror(handle: u64, by: host::By) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    mirror_slot(heap, index, handle, by);
}

/// Makes the host slot for the record at `handle` now, inside a
/// submission's drain (`crate::texevents`: after the copy of what it shows
/// is submitted, or once a slot held on what it showed may show it, or its
/// hold ended), or, on the thread that does it, as `crate::slotfree` gives
/// a freed slot back to the title's pool
/// (`crate::texevents::slots_returning_batch`: its record names no view, and the
/// slot is made null).
pub(crate) fn mirror_now(handle: u64) {
    mirror(handle, host::By::Drain);
}

/// `LARP_BATCH_MIRRORS` (default ON; `0`/`off`/`false`/`no` disables):
/// resolves `texture_drain` mirrors in a single batched `FREED` + `REGISTRY` +
/// `HELD` pass before fanning out lock-free descriptor writes in parallel,
/// eliminating the 7-thread `REGISTRY` + `HELD` lock convoy (`17A-2`).
fn batch_mirrors_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_BATCH_MIRRORS").ok().as_deref(),
            Some("0" | "false" | "off" | "no")
        );
        if !on {
            tracing::info!("LARP_BATCH_MIRRORS=0: using per-handle mirror_now");
        }
        on
    })
}

fn mirror_now_ref(handle: &u64) {
    mirror_now(*handle);
}

fn remake_drain_ref(handle: &u64) {
    remake(*handle, host::By::Drain);
}

/// 2-phase batch-resolved equivalent of calling [`mirror_now`] on every
/// handle in `handles` (`Host::texture_drain`, `17A-2`):
/// - Step 0: claims each registry-texture slot with `BATCH_PENDING` under its
///   `made_locks` stripe so concurrent writers/makers wait cleanly.
/// - Phase 1: resolves all claimed slots in ONE `FREED` + ONE `REGISTRY` +
///   ONE `HELD` pass (`texevents::hold_batch`).
/// - Phase 2: executes `CreateShaderResourceView` + `keep_shown` + `made`
///   publication in parallel via `host::run_parallel_slice` with zero
///   `REGISTRY` / `HELD` locks.
pub(crate) fn mirror_batch(handles: &[u64]) {
    mirror_batch_inner(handles, false);
}

/// Forced-remake counterpart of [`mirror_batch`] (`again = true`) for
/// `finish_mips_slots`: batches mip-handle descriptor refreshes under one
/// `REGISTRY` + `HELD` lock and parallel lock-free `CreateSRV` writes.
pub(crate) fn remake_batch(handles: &[u64]) {
    mirror_batch_inner(handles, true);
}

fn mirror_batch_inner(handles: &[u64], again: bool) {
    if handles.is_empty() {
        return;
    }
    if !batch_mirrors_enabled() || handles.len() < 8 {
        if handles.len() >= 64 {
            if again {
                crate::host::run_parallel_slice(handles, remake_drain_ref);
            } else {
                crate::host::run_parallel_slice(handles, mirror_now_ref);
            }
        } else {
            let _retire_batch = (handles.len() >= 8).then(host::batch_retire_guard);
            if again {
                for &handle in handles {
                    remake(handle, host::By::Drain);
                }
            } else {
                for &handle in handles {
                    mirror_now(handle);
                }
            }
        }
        return;
    }

    struct ClaimedSlot {
        host: *const host::HostHeap,
        index: u32,
        handle: u64,
        key: u64,
        prev_made: u64,
        view: View,
        was_reg_tex: bool,
    }

    struct BatchPendingCleanup {
        slots: Vec<(*const host::HostHeap, u32)>,
    }

    impl Drop for BatchPendingCleanup {
        fn drop(&mut self) {
            for &(host_ptr, index) in &self.slots {
                // SAFETY: `host_ptr` remains valid for the synchronous duration of `mirror_batch`.
                unsafe { (*host_ptr).clear_batch_pending_if_set(index) };
            }
        }
    }

    let mut claimed: Vec<ClaimedSlot> = Vec::with_capacity(handles.len());
    let mut cleanup = BatchPendingCleanup { slots: Vec::with_capacity(handles.len()) };
    let mut reverted: Vec<u64> = Vec::new();
    let mut fallback: Vec<u64> = Vec::new();

    // Step 0: filter to shader-visible slots and claim `BATCH_PENDING`,
    // caching the last resolved heap across sorted handles.
    let mut cached_heap: Option<(u64, u64, &Heap, Option<&Option<host::HostHeap>>)> = None;
    for &handle in handles {
        let (index, host_opt) = if let Some((hs, hspan, heap, hopt)) = cached_heap
            && handle.wrapping_sub(hs) < hspan
        {
            let Some(idx) = heap.index(handle) else {
                continue;
            };
            (idx, hopt)
        } else if let Some((heap, idx)) = shader_slot(handle) {
            let hs = heap.start;
            let hspan = heap.end().saturating_sub(hs);
            let hopt = heap.host.get();
            cached_heap = Some((hs, hspan, heap, hopt));
            (idx, hopt)
        } else {
            continue;
        };
        let Some(host_opt) = host_opt else {
            fallback.push(handle);
            continue;
        };
        let Some(host_ref) = host_opt.as_ref() else {
            continue;
        };
        match host_ref.try_claim_batch_mirror(index, handle, again) {
            host::BatchClaim::Skip => {}
            host::BatchClaim::Reverted => reverted.push(handle),
            host::BatchClaim::Fallback => fallback.push(handle),
            host::BatchClaim::Claimed { key, prev_made, view, was_reg_tex } => {
                let host_ptr = std::ptr::from_ref(host_ref);
                cleanup.slots.push((host_ptr, index));
                claimed.push(ClaimedSlot { host: host_ptr, index, handle, key, prev_made, view, was_reg_tex });
            }
        }
    }

    // Phase 1: single batched `FREED` + `REGISTRY` + `HELD` resolution.
    if !claimed.is_empty() || !reverted.is_empty() {
        let decisions = {
            let inputs: Vec<crate::texevents::BatchHoldInput<'_>> = claimed
                .iter()
                .map(|c| crate::texevents::BatchHoldInput {
                    handle: c.handle,
                    key: c.key,
                    view: &c.view,
                    was_reg_tex: c.was_reg_tex,
                })
                .collect();
            crate::texevents::hold_batch(&inputs, &reverted)
        };
        let mut resolved: Vec<host::ResolvedMirror> = Vec::with_capacity(claimed.len());
        for (slot, decision) in claimed.into_iter().zip(decisions.into_iter()) {
            match decision {
                crate::texevents::Hold::Keep => {
                    // SAFETY: `slot.host` stays valid for `mirror_batch`.
                    unsafe { (*slot.host).restore_batch_pending(slot.index, slot.prev_made) };
                }
                crate::texevents::Hold::Make(making, found) => {
                    resolved.push(host::ResolvedMirror {
                        host: slot.host,
                        index: slot.index,
                        handle: slot.handle,
                        key: slot.key,
                        prev_made: slot.prev_made,
                        view: slot.view,
                        making,
                        found: found.take(),
                    });
                }
            }
        }

        // Phase 2: parallel lock-free descriptor writes (`CreateSRV` + `keep_shown` + `made`).
        // `c57-mirror-xray-b1` showed `res=64..127` serial at 8.58 us/res (0.93 ms)
        // vs parallel `>=128` at 2.62 us/res (0.57 ms, 3.3x faster with ticket-reclaim).
        if resolved.len() >= 64 {
            crate::host::run_parallel_slice_cfg(&resolved, 64, 64, host::apply_resolved_mirror);
        } else if !resolved.is_empty() {
            let _retire_batch = host::batch_retire_guard();
            for item in &resolved {
                host::apply_resolved_mirror(item);
            }
        }
    }

    // Scrub any residual `BATCH_PENDING` in case a worker panicked inside `catch_unwind`.
    drop(cleanup);

    // Step 3: rare non-registry / buffer / null / uninitialized fallback slots.
    if !fallback.is_empty() {
        if fallback.len() >= 128 {
            if again {
                crate::host::run_parallel_slice_cfg(&fallback, 128, 64, remake_drain_ref);
            } else {
                crate::host::run_parallel_slice_cfg(&fallback, 128, 64, mirror_now_ref);
            }
        } else {
            let _retire_batch = (fallback.len() >= 8).then(host::batch_retire_guard);
            if again {
                for handle in fallback {
                    remake(handle, host::By::Drain);
                }
            } else {
                for handle in fallback {
                    mirror_now(handle);
                }
            }
        }
    }
}

/// The title is about to give the view slot at `handle` back to its pool
/// of single views (`desc_view_pool_free`), which has not run yet: what the
/// slot showed of the texture registry is over (`crate::texevents`
/// `slot_freed`), told before the free because the pool gives the slot to
/// the next view made on any thread.
pub fn view_slot_freeing(handle: u64) {
    crate::texevents::slot_freed(handle);
    if crate::slotfree::active()
        && let Some((heap, index)) = shader_slot(handle)
        && let Some(Some(host)) = heap.host.get()
    {
        host.buffer_slot_freeing(index);
    }
}

/// The title gave the view slot at `handle` back to its pool of single
/// views (`desc_view_pool_free`), with no device call, and the first word
/// of the slot's record, where our tag is, was cleared for it
/// (`crate::slotfree`, which holds the slot back from the pool and lets the
/// title's function store the free list's link there later). The record
/// names no view from there on ([`view`]), and this is the only word of
/// it: what keeps, from pass to pass, what a slot
/// holding a buffer view reads (`crate::draw`'s pass over the buffer views
/// shaders pick by index) is told the slot changed.
pub fn view_slot_freed(handle: u64) {
    if let Some((heap, index)) = shader_slot(handle)
        && let Some(Some(host)) = heap.host.get()
    {
        host.buffer_slot_freed(index);
    }
}

/// `crate::slotfree` is about to give the view slot at `handle` back to
/// the title's pool: a host slot that still holds a host resource is made
/// from its record, which names no view (null), and lets the resource go.
/// The lists that could pick the slot by an index have run by then, which
/// is all the slot held the resource for, and no view is written in it
/// until the pool has it again. A slot that showed a texture of
/// `crate::texevents`' registry was made so just before
/// (`crate::texevents::slots_returning_batch`); this is for every other: without
/// it a slot that showed a texture object held it until the pool handed the
/// slot out again. The title releases every render-size target at a change
/// of its settings and makes the new ones while the old slots still wait
/// here, so in other slots, and the old targets' memory stayed.
pub(crate) fn view_slot_returning(handle: u64) {
    if let Some((heap, index)) = shader_slot(handle)
        && let Some(Some(host)) = heap.host.get()
    {
        host.buffer_slot_returning(index);
        if host.keeps(index) {
            mirror_now(handle);
        }
    }
}

/// V3-1.1.9: Batched variant of [`view_slot_returning`] for `slotfree::finish_push`
/// grouping up to 512 returning slots per host heap into a single `CopyDescriptors`
/// call from the static 512-slot CPU null-SRV block.
pub(crate) fn view_slots_returning(handles: &[u64]) {
    if handles.len() <= 1 {
        for &h in handles {
            view_slot_returning(h);
        }
        return;
    }
    let mut groups: Vec<(&'static host::HostHeap, Vec<(u32, u64)>)> = Vec::new();
    for &handle in handles {
        let Some((heap, index)) = shader_slot(handle) else {
            continue;
        };
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        host.buffer_slot_returning(index);
        if !host.keeps(index) {
            continue;
        }
        if let Some((_, list)) = groups.iter_mut().find(|(h, _)| std::ptr::eq(*h, host)) {
            list.push((index, handle));
        } else {
            groups.push((host, vec![(index, handle)]));
        }
    }
    for (host, entries) in groups {
        for fallback in host.return_null_slots_batch(&entries) {
            mirror_now(fallback);
        }
    }
}

/// Makes the host slot for the record at `handle` again, whatever it was
/// made from (`crate::rt`: a structure view whose top level was built
/// since; a submission's drain: a slot that shows a loaded handle whose
/// levels it sent), as `by` makes it. If the shader-visible host heap has
/// not materialized yet, queues the slot in `heap.pending` so it is
/// replayed on first bind instead of being silently dropped.
pub(crate) fn remake(handle: u64, by: host::By) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    with_heap_slot_or_pending(heap, index, |host, idx| {
        host.remake(idx, handle, by);
    });
}

/// After settling, recheck only queued slots in still-live heaps (`W9A-6` /
/// `02-larpcity #6873`). The registry pins their record storage through the
/// stripe-protected make.
pub(crate) fn rebind_pending(fresh: &mut host::Refreshes) {
    let live = read_shader_heaps();
    for &(_, _, at, _) in live.iter() {
        // SAFETY: dropping a registered heap takes the write lock first.
        let heap = unsafe { &*(at as *const Heap) };
        if let Some(Some(host)) = heap.host.get() {
            host.rebind_pending(heap, fresh);
        }
    }
}

/// The view slots, as `(title heap, index)`, that show a resource placed in
/// one of `heaps` (replaced layouts of the alias pool, `02-larpcity #6070`)
/// which their records no longer name.
pub(crate) fn slots_placed_in(heaps: &[usize]) -> Vec<(usize, u32)> {
    let live = read_shader_heaps();
    let mut slots = Vec::new();
    for &(start, _, at, _) in live.iter() {
        // SAFETY: registered heaps are live (removed when dropped under the lock).
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), Some(step)) = (heap.host.get(), increment(heap.desc.kind)) {
            let there = host.slots_placed_in(heaps, |index| start + u64::from(index) * u64::from(step));
            slots.extend(there.into_iter().map(|index| (at, index)));
        }
    }
    slots
}

/// Remakes each slot in `slots` (`slots_placed_in`) from its record after
/// settling flights so replaced alias-pool heaps can be freed (`02-larpcity #6070`,
/// `#6873`). Appends refreshed buffer ranges to `fresh`.
pub(crate) fn remake_placed_in(
    slots: &[(usize, u32)],
    heaps: &[usize],
    fresh: &mut host::Refreshes,
) -> Vec<usize> {
    let live = read_shader_heaps();
    let mut let_go = vec![0; heaps.len()];
    for &(at, index) in slots {
        if !live.iter().any(|h| h.2 == at) {
            continue;
        }
        // SAFETY: as in `slots_placed_in`.
        let heap = unsafe { &*(at as *const Heap) };
        if let (Some(Some(host)), Some(handle)) = (heap.host.get(), heap.handle(index))
            && let Some(which) = host.remake_placed_in(index, handle, heaps, fresh)
        {
            let_go[which] += 1;
        }
    }
    let_go
}

/// The title address of the top level that the structure view at `handle`
/// names, if a shader-visible heap holds one there.
pub(crate) fn structure_view_at(handle: u64) -> Option<u64> {
    shader_slot(handle)?;
    view(handle).as_ref().and_then(structure_address)
}

/// The title address of the top level a structure view (a shader view of
/// dimension 11, `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE`)
/// names: description words 4 and 5.
pub(crate) fn structure_address(view: &View) -> Option<u64> {
    match view {
        View::Shader(_, Some(d)) if d[1] == 11 => Some(u64::from(d[4]) | u64::from(d[5]) << 32),
        _ => None,
    }
}

/// Makes the host slot behind `handle` null if it shows `texture`, a
/// texture whose memory the title released, at the end of the slot's
/// linger (`crate::texevents::lingered`), and the linger is still over
/// (`host::HostHeap::unmake_shown`). True if it did.
pub(crate) fn unmake_shown(handle: u64, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) -> bool {
    let Some((heap, index)) = shader_slot(handle) else {
        return false;
    };
    match heap.host.get() {
        Some(Some(host)) => host.unmake_shown(index, handle, texture),
        _ => false,
    }
}

/// Gives back dynamic slots of the host heap behind the title heap with
/// monotonic identity `key`, if that heap still exists.
pub(crate) fn release_dynamic(key: usize, first: u32, n: u32) {
    let heaps = read_shader_heaps();
    if let Some(&(_, _, heap, _)) = heaps.iter().find(|&&(_, _, _, k)| k == key)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

/// Gives back a list's batch of dynamic slot allocations under a single
/// `SHADER_HEAPS` read lock (keyed by monotonic [`Heap::key`]).
pub(crate) fn release_dynamic_batch(items: &[(usize, u32, u32)]) {
    if items.is_empty() {
        return;
    }
    let heaps = read_shader_heaps();
    let mut cached_key = 0usize;
    let mut cached_host: Option<&host::HostHeap> = None;
    let mut batch = [(0u32, 0u32); 32];
    let mut batch_len = 0usize;
    for &(key, first, n) in items {
        if key != cached_key {
            if batch_len > 0 {
                if let Some(host) = cached_host {
                    host.release_runs(&batch[..batch_len]);
                }
                batch_len = 0;
            }
            cached_key = key;
            cached_host = if let Some(&(_, _, heap, _)) = heaps.iter().find(|&&(_, _, _, k)| k == key) {
                // SAFETY: registered heaps are live (removed when dropped) while `heaps` is held.
                unsafe { &*(heap as *const Heap) }.host.get().and_then(|o| o.as_ref())
            } else {
                None
            };
        }
        if cached_host.is_some() {
            batch[batch_len] = (first, n);
            batch_len += 1;
            if batch_len == batch.len() {
                if let Some(host) = cached_host {
                    host.release_runs(&batch[..batch_len]);
                }
                batch_len = 0;
            }
        }
    }
    if batch_len > 0
        && let Some(host) = cached_host
    {
        host.release_runs(&batch[..batch_len]);
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        shader_heaps_change(|heaps| heaps.retain(|&(_, _, h, _)| h != at));
        // Defer dropping the host descriptor heap until in-flight GPU work
        // that may still have it bound finishes (`56-mothercore da828bd`, GPL-3.0-or-later).
        if let Some(Some(host)) = self.host.take() {
            if host::PAGING_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0 {
                host.forget_paging_slots();
            }
            crate::host::retire(host);
        }
    }
}

/// Log2 bytes per descriptor, by heap type (`32, 16, 128, 128` -> `5, 4, 7, 7`).
#[inline(always)]
fn increment_shift(kind: u32) -> Option<u32> {
    [5, 4, 7, 7].get(kind as usize).copied()
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
#[inline(always)]
fn increment(kind: u32) -> Option<u32> {
    increment_shift(kind).map(|s| 1u32 << s)
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
// SAFETY: plain words; `resource` is a title object's address, never
// followed through the record itself (a draw state keeps the records of
// the targets it set, and spare states are shared between threads).
unsafe impl Send for RtvRecord {}
impl RtvRecord {
    pub(crate) const fn default_zeroed() -> Self {
        Self {
            tag: 0,
            described: 0,
            resource: std::ptr::null_mut(),
            desc: [0; 6],
        }
    }
}

const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        if self.described != 0 {
            let mut words = self.desc;
            words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
            // SAFETY: 24-byte host view description in this layout.
            return Some(unsafe {
                (&raw const words)
                    .cast::<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC>()
                    .read_unaligned()
            });
        }
        let (fmt, dim, depth_or_array, samples) = crate::resource::null_view_shape(self.resource)?;
        let fmt = crate::resource::target_format(crate::resource::pc_format(fmt));
        build_null_rtv_desc(fmt, dim, depth_or_array, samples)
    }

    /// The depth view description in the host's type (the same layout).
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        if self.described != 0 {
            let mut words = self.desc;
            words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
            // SAFETY: 24-byte host view description in this layout.
            return Some(unsafe {
                (&raw const words)
                    .cast::<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC>()
                    .read_unaligned()
            });
        }
        let (fmt, dim, depth_or_array, samples) = crate::resource::null_view_shape(self.resource)?;
        let fmt = crate::resource::target_format(crate::resource::pc_format(fmt));
        build_null_dsv_desc(fmt, dim, depth_or_array, samples)
    }
}

/// Builds a typed `D3D12_RENDER_TARGET_VIEW_DESC` for a null-desc RTV on a typeless
/// texture across all 7 D3D12 RTV dimensions (`TEX1D`, `TEX1DARRAY`, `TEX2D`,
/// `TEX2DARRAY`, `TEX2DMS`, `TEX2DMSARRAY`, `TEX3D`).
fn build_null_rtv_desc(
    format: u32,
    dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    const RES_TEX1D: u32 = 2;
    const RES_TEX2D: u32 = 3;
    const RES_TEX3D: u32 = 4;
    let array = u32::from(depth_or_array.max(1));
    let msaa = sample_count > 1;
    let fmt = DXGI_FORMAT(format as i32);
    let desc = match dimension {
        RES_TEX1D if array > 1 => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE1DARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_RTV {
                    MipSlice: 0,
                    FirstArraySlice: 0,
                    ArraySize: array,
                },
            },
        },
        RES_TEX1D => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE1D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_RTV { MipSlice: 0 },
            },
        },
        RES_TEX2D if msaa && array > 1 => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_RTV {
                    FirstArraySlice: 0,
                    ArraySize: array,
                },
            },
        },
        RES_TEX2D if msaa => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMS,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_RTV::default(),
            },
        },
        RES_TEX2D if array > 1 => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                    MipSlice: 0,
                    FirstArraySlice: 0,
                    ArraySize: array,
                    PlaneSlice: 0,
                },
            },
        },
        RES_TEX2D => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_RTV { MipSlice: 0, PlaneSlice: 0 },
            },
        },
        RES_TEX3D => D3D12_RENDER_TARGET_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_RTV {
                    MipSlice: 0,
                    FirstWSlice: 0,
                    WSize: array,
                },
            },
        },
        _ => return None,
    };
    Some(desc)
}

/// Builds a typed `D3D12_DEPTH_STENCIL_VIEW_DESC` for a null-desc DSV on a typeless
/// texture across all 6 D3D12 DSV dimensions (`TEX1D`, `TEX1DARRAY`, `TEX2D`,
/// `TEX2DARRAY`, `TEX2DMS`, `TEX2DMSARRAY`), returning `None` for invalid `TEX3D`.
fn build_null_dsv_desc(
    format: u32,
    dimension: u32,
    depth_or_array: u16,
    sample_count: u32,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    const RES_TEX1D: u32 = 2;
    const RES_TEX2D: u32 = 3;
    let array = u32::from(depth_or_array.max(1));
    let msaa = sample_count > 1;
    let fmt = DXGI_FORMAT(format as i32);
    let desc = match dimension {
        RES_TEX1D if array > 1 => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE1DARRAY,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_DSV {
                    MipSlice: 0,
                    FirstArraySlice: 0,
                    ArraySize: array,
                },
            },
        },
        RES_TEX1D => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE1D,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_DSV { MipSlice: 0 },
            },
        },
        RES_TEX2D if msaa && array > 1 => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_DSV {
                    FirstArraySlice: 0,
                    ArraySize: array,
                },
            },
        },
        RES_TEX2D if msaa => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DMS,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2DMS: D3D12_TEX2DMS_DSV::default(),
            },
        },
        RES_TEX2D if array > 1 => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                    MipSlice: 0,
                    FirstArraySlice: 0,
                    ArraySize: array,
                },
            },
        },
        RES_TEX2D => D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_DSV { MipSlice: 0 },
            },
        },
        _ => return None,
    };
    Some(desc)
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(32))]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

const _: () = {
    assert!(std::mem::size_of::<View>() == 128);
    assert!(std::mem::align_of::<View>() == 32);
    assert!(std::mem::size_of::<Option<View>>() == 128);
};

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory): such views get host slots only for
    /// draws. So does an unordered-access view of a texture the title
    /// placed, which gets no host view on any path (`host::make`).
    pub(crate) fn is_buffer(&self) -> bool {
        const BUFFER: u32 = 1;
        match self {
            // A shader view of a texture the title placed has its host
            // texture whenever its record is there: the registry's
            // (`crate::texevents`), or the texture of the object at its
            // memory (`host::placed_texture`), whose bytes come at that
            // object's statements or from the card. Its slot is made at
            // the write.
            View::Placed(unordered, resource, _) => *unordered || resource[0] == BUFFER,
            View::Constant(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// A named view read from a compute/graphics root descriptor table (used by
/// `crate::gametaa`, `crate::rrspec`, and diagnostics `crate::passrec`).
pub(crate) struct TableView {
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) stage: &'static str,
    pub(crate) slot: u8,
    pub(crate) entry: u32,
    pub(crate) view: View,
}

/// Returns `(title_resource_ptr, is_uav)` if `view` references a texture resource object.
pub(crate) fn texture_of(view: &View) -> Option<(usize, bool)> {
    match view {
        View::Shader(r, _) if *r != 0 && crate::resource::buffer_bytes(*r as This).is_none() => Some((*r, false)),
        View::Unordered(r, _, _) if *r != 0 && crate::resource::buffer_bytes(*r as This).is_none() => Some((*r, true)),
        _ => None,
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second. So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// sizes of buffers, however often it moves them).
enum ViewIndexEntry {
    Single(u32),
    Collisions(Box<[u32]>),
}

/// Indexes canonical views in Views::list by a compact hash. The list owns
/// each full view; the index stores only hashes and slots in an O(1) FastMap,
/// verifying matches against the canonical view and resolving collisions exactly.
struct ViewIndex(Option<crate::host::FastMap<u64, ViewIndexEntry>>);

impl ViewIndex {
    const fn new() -> Self {
        Self(None)
    }

    #[inline]
    fn get(&self, hash: u64, view: &View, list: &ViewList) -> Option<u32> {
        match self.0.as_ref()?.get(&hash)? {
            ViewIndexEntry::Single(index) => {
                list.get(*index).is_some_and(|(v, _)| v == view).then_some(*index)
            }
            ViewIndexEntry::Collisions(indices) => indices
                .iter()
                .copied()
                .find(|&index| list.get(index).is_some_and(|(v, _)| v == view)),
        }
    }

    fn insert(&mut self, hash: u64, index: u32, list: &ViewList) {
        use std::collections::hash_map::Entry;

        let target = list.get(index).map(|(v, _)| v);
        let map = self.0.get_or_insert_with(Default::default);
        match map.entry(hash) {
            Entry::Vacant(entry) => {
                entry.insert(ViewIndexEntry::Single(index));
            }
            Entry::Occupied(entry) => {
                let value = entry.into_mut();
                match value {
                    ViewIndexEntry::Single(existing) => {
                        let previous = *existing;
                        if list.get(previous).map(|(v, _)| v) == target {
                            debug_assert_eq!(previous, index);
                        } else {
                            *value = ViewIndexEntry::Collisions(
                                vec![previous, index].into_boxed_slice(),
                            );
                        }
                    }
                    ViewIndexEntry::Collisions(indices) => {
                        if indices
                            .iter()
                            .any(|&existing| list.get(existing).map(|(v, _)| v) == target)
                        {
                            return;
                        }
                        let mut extended = Vec::with_capacity(indices.len() + 1);
                        extended.extend_from_slice(indices);
                        extended.push(index);
                        *indices = extended.into_boxed_slice();
                    }
                }
            }
        }
    }

    fn remove(&mut self, hash: u64, index: u32) {
        let Some(map) = self.0.as_mut() else {
            return;
        };
        let mut remove = false;
        let mut promote = None;
        if let Some(value) = map.get_mut(&hash) {
            match value {
                ViewIndexEntry::Single(existing) => remove = *existing == index,
                ViewIndexEntry::Collisions(indices) => {
                    if let Some(at) = indices.iter().position(|&found| found == index) {
                        let mut remaining = indices.to_vec();
                        remaining.swap_remove(at);
                        match remaining.len() {
                            0 => remove = true,
                            1 => promote = Some(remaining[0]),
                            _ => *indices = remaining.into_boxed_slice(),
                        }
                    }
                }
            }
        }
        if remove {
            map.remove(&hash);
        } else if let Some(remaining) = promote {
            map.insert(hash, ViewIndexEntry::Single(remaining));
        }
    }

    fn maybe_shrink(&mut self) {
        if let Some(map) = self.0.as_mut() {
            let cap = map.capacity();
            let len = map.len();
            if cap >= 32_768 && len.saturating_mul(4) <= cap {
                map.shrink_to(len.saturating_mul(2));
            }
        }
    }

    #[cfg(feature = "diagnostics")]
    fn len(&self) -> usize {
        self.0.as_ref().map_or(0, |map| {
            map.values()
                .map(|entry| match entry {
                    ViewIndexEntry::Single(_) => 1,
                    ViewIndexEntry::Collisions(indices) => indices.len(),
                })
                .sum()
        })
    }

    #[cfg(feature = "diagnostics")]
    fn memory_bytes(&self) -> u64 {
        let Some(map) = self.0.as_ref() else {
            return 0;
        };
        let entries = map.capacity() as u64
            * std::mem::size_of::<(u64, ViewIndexEntry)>() as u64;
        let collisions = map
            .values()
            .map(|entry| match entry {
                ViewIndexEntry::Single(_) => 0,
                ViewIndexEntry::Collisions(indices) => {
                    indices.len() as u64 * std::mem::size_of::<u32>() as u64
                }
            })
            .sum::<u64>();
        entries + collisions
    }
}

/// Odd mixed multipliers for the 4-lane wide placed-view pattern hash
/// (`46-ravana` `b14062c7`, breaking the serial multiply chain of `KeyHasher`).
const WIDE_LANE_KEYS: [u64; 4] = [
    0x9E37_79B9_7F4A_7C15,
    0xC2B2_AE3D_27D4_EB4F,
    0x1656_67B1_9E37_79F9,
    0x85EB_CA77_C2B2_AE63,
];

/// Whether 4-lane wide view hashing is enabled (`LARP_PATTERNS_HASH_WIDE`,
/// default ON; `0`/`off`/`false`/`no` falls back to sequential `KeyHasher`).
#[inline(always)]
fn patterns_hash_wide_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = true;
        tracing::info!(
            on,
            "descriptor: 4-lane wide placed-view pattern hash (LARP_PATTERNS_HASH_WIDE)"
        );
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// Hashes a placed view's description words 64 bits at a time across 4
/// independent multiply lanes (`46-ravana` `b14062c7`), reducing the ~30-step
/// serial dependency chain down to 4 short parallel chains.
#[inline]
fn wide_placed_hash(unordered: bool, res: &[u32; 14], view_words: &[u32; 16]) -> u64 {
    let mut lanes = [u64::from(unordered), 1, 2, 3];
    let mut idx = 0usize;
    for pair in res.chunks_exact(2).chain(view_words.chunks_exact(2)) {
        let lane = idx & 3;
        let words = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
        lanes[lane] = (lanes[lane] ^ words).wrapping_mul(WIDE_LANE_KEYS[lane]);
        idx += 1;
    }
    let [a, b, c, d] = lanes;
    let mut hash = a ^ b.rotate_left(17) ^ c.rotate_left(31) ^ d.rotate_left(47);
    hash = (hash ^ (hash >> 32)).wrapping_mul(WIDE_LANE_KEYS[0]);
    hash ^ (hash >> 29)
}

#[derive(Clone, Copy)]
struct WideKeyHasher {
    lanes: [u64; 4],
    idx: usize,
}

impl Default for WideKeyHasher {
    #[inline]
    fn default() -> Self {
        Self {
            lanes: [0, 1, 2, 3],
            idx: 0,
        }
    }
}

impl std::hash::Hasher for WideKeyHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        let [a, b, c, d] = self.lanes;
        let mut hash = a ^ b.rotate_left(17) ^ c.rotate_left(31) ^ d.rotate_left(47);
        hash = (hash ^ (hash >> 32)).wrapping_mul(WIDE_LANE_KEYS[0]);
        hash ^ (hash >> 29)
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.write_u64(u64::from_ne_bytes(chunk.try_into().unwrap()));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.write_u64(tail);
        }
    }

    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        let lane = self.idx & 3;
        self.lanes[lane] = (self.lanes[lane] ^ x).wrapping_mul(WIDE_LANE_KEYS[lane]);
        self.idx = self.idx.wrapping_add(1);
    }

    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }

    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.write_u64(u64::from(x));
    }

    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.write_u64(u64::from(x));
    }
}

#[inline]
fn view_hash(view: &View) -> u64 {
    if patterns_hash_wide_enabled() {
        if let View::Placed(unordered, res, words) = view {
            return wide_placed_hash(*unordered, res, words);
        }
        let mut hasher = WideKeyHasher::default();
        std::hash::Hash::hash(view, &mut hasher);
        std::hash::Hasher::finish(&hasher)
    } else {
        let mut hasher = crate::descriptor::stage::KeyHasher::default();
        std::hash::Hash::hash(view, &mut hasher);
        std::hash::Hasher::finish(&hasher)
    }
}

/// Entries per [`ViewList`] page (`W6A-20`, adapted from `05-larp-dilih` `2409bb1`,
/// GPL-3.0-or-later): caps each allocation to ~0.5 MiB instead of a single
/// ever-growing `Vec<(View, u32)>` and releases emptied pages back to the
/// allocator while preserving live indices and monotonic generations (0 ABA).
const VIEW_PAGE: usize = 1 << 12;
const VIEW_PAGE_WORDS: usize = VIEW_PAGE / 64;
const VIEW_PAGE_SUMMARY: usize = VIEW_PAGE_WORDS.div_ceil(64);
/// First entries whose pages stay allocated (never given back).
const VIEW_TABLE_KEEP: usize = 1 << 14;
/// Empty pages past [`VIEW_TABLE_KEEP`] held as hysteresis spares before release.
const VIEW_TABLE_SPARE: usize = 4;

/// Whether `LARP_VIEWS_TABLE_TRIM` is enabled (default ON; `0`/`off`/`false`/`no`
/// disables releasing emptied [`ViewList`] pages).
#[inline(always)]
const fn views_table_trim() -> bool {
    true
}

#[inline]
fn next_view_generation(g: u32) -> u32 {
    ((g + 1) & GENERATIONS).max(1)
}

struct ViewPageFree {
    summary: [u64; VIEW_PAGE_SUMMARY],
    words: [u64; VIEW_PAGE_WORDS],
}

impl ViewPageFree {
    fn none() -> Box<Self> {
        Box::new(Self {
            summary: [0; VIEW_PAGE_SUMMARY],
            words: [0; VIEW_PAGE_WORDS],
        })
    }

    fn first(n: usize) -> Box<Self> {
        let mut free = Self::none();
        for w in 0..n.div_ceil(64) {
            let bits = n - w * 64;
            free.words[w] = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            free.summary[w / 64] |= 1u64 << (w % 64);
        }
        free
    }

    fn set(&mut self, k: usize) {
        let w = k / 64;
        self.words[w] |= 1u64 << (k % 64);
        self.summary[w / 64] |= 1u64 << (w % 64);
    }

    fn take_lowest(&mut self) -> Option<usize> {
        let s = self.summary.iter().position(|&s| s != 0)?;
        let w = s * 64 + self.summary[s].trailing_zeros() as usize;
        let k = w * 64 + self.words[w].trailing_zeros() as usize;
        self.words[w] &= self.words[w] - 1;
        if self.words[w] == 0 {
            self.summary[s] &= !(1u64 << (w % 64));
        }
        Some(k)
    }

    fn is_empty(&self) -> bool {
        self.summary.iter().all(|&s| s == 0)
    }
}

/// 64-byte-aligned `Option<View>` (`128 B = 2` exact cache lines) stored in
/// [`ViewPage::Made::views`] so `view_at` / `View::clone` never straddles a
/// third 64-byte cache line (unlike the old 136-byte AoS `(Option<View>, u32)`).
#[repr(C, align(64))]
struct AlignedView(Option<View>);

const _: () = {
    assert!(std::mem::size_of::<AlignedView>() == 128);
    assert!(std::mem::align_of::<AlignedView>() == 64);
};

enum ViewPage {
    Made {
        views: Box<[AlignedView]>,
        /// Separate 4-byte generation array (`((), u32)`) keeps `ViewList::generation`
        /// and `keptsweep`'s `iter().map(|&(_, g)| g)` scan 34× denser while saving
        /// 16 KiB per page over the old 136-byte padded AoS slots.
        gens: Box<[((), u32)]>,
        free: Box<ViewPageFree>,
        /// Live entries currently holding `Some(View)`.
        live: u32,
        /// Freed entries currently owned by `Views::placed_free` (not in `free`).
        /// Keeps the page pinned until `placed_free` recycles them so indices
        /// cannot be double-allocated between `free` and `placed_free`.
        held_placed: u32,
        /// Highest generation ever written to any slot in this page.
        top: u32,
        /// True while queued in `ViewList::emptied`.
        held: bool,
        /// True if any slot wrapped past `GENERATIONS`; prevents `Given`
        /// collapse so a wrapped slot cannot alias an older generation.
        wrapped: bool,
    },
    /// Backing storage released; carries `((), top)` so `ViewListIter` yields
    /// `&((), u32)` with the elevated generation for `keptsweep`.
    Given(((), u32)),
}

struct ViewListIter<'a> {
    pages: &'a [ViewPage],
    index: usize,
    len: usize,
}

impl<'a> Iterator for ViewListIter<'a> {
    type Item = &'a ((), u32);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.len {
            return None;
        }
        let i = self.index;
        self.index = i + 1;
        match &self.pages[i / VIEW_PAGE] {
            ViewPage::Made { gens, .. } => Some(&gens[i % VIEW_PAGE]),
            ViewPage::Given(empty) => Some(empty),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len.saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ViewListIter<'_> {}

struct ViewList {
    pages: Vec<ViewPage>,
    len: u32,
    with_free: Vec<u64>,
    low: usize,
    free_len: usize,
    emptied: std::collections::VecDeque<u32>,
    #[cfg(test)]
    give_back: Option<bool>,
    #[cfg(test)]
    spare: Option<usize>,
    #[cfg(test)]
    keep: Option<usize>,
}

impl ViewList {
    const fn new() -> Self {
        Self {
            pages: Vec::new(),
            len: 0,
            with_free: Vec::new(),
            low: 0,
            free_len: 0,
            emptied: std::collections::VecDeque::new(),
            #[cfg(test)]
            give_back: None,
            #[cfg(test)]
            spare: None,
            #[cfg(test)]
            keep: None,
        }
    }

    #[cfg(test)]
    fn with_policy(give_back: bool, spare: usize, keep: usize) -> Self {
        Self {
            give_back: Some(give_back),
            spare: Some(spare),
            keep: Some(keep),
            ..Self::new()
        }
    }

    #[inline]
    fn gives_back(&self) -> bool {
        #[cfg(test)]
        if let Some(v) = self.give_back {
            return v;
        }
        views_table_trim()
    }

    #[inline]
    fn spare_limit(&self) -> usize {
        #[cfg(test)]
        if let Some(v) = self.spare {
            return v;
        }
        VIEW_TABLE_SPARE
    }

    #[inline]
    fn keep_entries(&self) -> usize {
        #[cfg(test)]
        if let Some(v) = self.keep {
            return v;
        }
        VIEW_TABLE_KEEP
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    #[cfg(any(feature = "diagnostics", test))]
    fn free_len(&self) -> usize {
        self.free_len
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn pages_held(&self) -> usize {
        self.pages.iter().filter(|p| matches!(p, ViewPage::Made { .. })).count()
    }

    #[inline]
    pub(super) fn iter(&self) -> ViewListIter<'_> {
        ViewListIter {
            pages: &self.pages,
            index: 0,
            len: self.len as usize,
        }
    }

    #[inline]
    fn get(&self, i: u32) -> Option<(&View, u32)> {
        if i >= self.len {
            return None;
        }
        match self.pages.get(i as usize / VIEW_PAGE)? {
            ViewPage::Made { views, gens, .. } => {
                let k = i as usize % VIEW_PAGE;
                let view = views[k].0.as_ref()?;
                Some((view, gens[k].1))
            }
            ViewPage::Given(_) => None,
        }
    }

    #[inline]
    fn generation(&self, i: u32) -> Option<u32> {
        if i >= self.len {
            return None;
        }
        match self.pages.get(i as usize / VIEW_PAGE)? {
            ViewPage::Made { gens, .. } => Some(gens[i as usize % VIEW_PAGE].1),
            ViewPage::Given((_, start)) => Some(*start),
        }
    }

    fn make_page(start: u32, free: Box<ViewPageFree>) -> ViewPage {
        let views = (0..VIEW_PAGE)
            .map(|_| AlignedView(None))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let gens = vec![((), start); VIEW_PAGE].into_boxed_slice();
        ViewPage::Made {
            views,
            gens,
            free,
            live: 0,
            held_placed: 0,
            top: start,
            held: false,
            wrapped: false,
        }
    }

    fn take_free(&mut self) -> Option<u32> {
        while let Some(&bits) = self.with_free.get(self.low) {
            if bits == 0 {
                self.low += 1;
                continue;
            }
            let p = self.low * 64 + bits.trailing_zeros() as usize;
            if let ViewPage::Given((_, start)) = self.pages[p] {
                let used_in_page = (self.len as usize - p * VIEW_PAGE).min(VIEW_PAGE);
                self.pages[p] = Self::make_page(start, ViewPageFree::first(used_in_page));
            }
            let ViewPage::Made { free, .. } = &mut self.pages[p] else {
                unreachable!("page made above");
            };
            let k = free.take_lowest().expect("page marked with free entry");
            if free.is_empty() {
                self.with_free[p / 64] &= !(1u64 << (p % 64));
            }
            self.free_len -= 1;
            return Some((p * VIEW_PAGE + k) as u32);
        }
        None
    }

    fn add(&mut self, view: View) -> (u32, u32) {
        let i = match self.take_free() {
            Some(i) => i,
            None => {
                let i = self.len;
                if i as usize / VIEW_PAGE == self.pages.len() {
                    self.pages.push(Self::make_page(1, ViewPageFree::none()));
                    if self.with_free.len() * 64 < self.pages.len() {
                        self.with_free.push(0);
                    }
                }
                self.len += 1;
                i
            }
        };
        let ViewPage::Made { views, gens, live, .. } = &mut self.pages[i as usize / VIEW_PAGE] else {
            unreachable!("target page is made");
        };
        let k = i as usize % VIEW_PAGE;
        debug_assert!(views[k].0.is_none(), "view entry {i} allocated twice");
        let generation = gens[k].1;
        if view_seqlock_enabled() {
            view_pages_store(i, generation, &view);
        }
        views[k].0 = Some(view);
        *live += 1;
        (i, generation)
    }

    fn reuse_held(&mut self, i: u32, view: View) -> (u32, u32) {
        let ViewPage::Made { views, gens, live, held_placed, .. } = &mut self.pages[i as usize / VIEW_PAGE] else {
            unreachable!("page with held_placed entry cannot be given back");
        };
        let k = i as usize % VIEW_PAGE;
        debug_assert!(views[k].0.is_none(), "held view entry {i} allocated twice");
        debug_assert!(*held_placed > 0, "held_placed underflow");
        let generation = gens[k].1;
        if view_seqlock_enabled() {
            view_pages_store(i, generation, &view);
        }
        views[k].0 = Some(view);
        *live += 1;
        *held_placed -= 1;
        (i, generation)
    }

    /// Frees entry `i` into the lowest-first free bitmap, returning `true` if
    /// at least one emptied page was given back to the allocator.
    fn remove(&mut self, i: u32) -> bool {
        if i >= self.len {
            return false;
        }
        let p = i as usize / VIEW_PAGE;
        let Some(ViewPage::Made { views, gens, free, live, held_placed, top, held, wrapped }) =
            self.pages.get_mut(p)
        else {
            return false;
        };
        let k = i as usize % VIEW_PAGE;
        if views[k].0.take().is_none() {
            return false;
        }
        let prev = gens[k].1;
        let next = next_view_generation(prev);
        gens[k].1 = next;
        if view_seqlock_enabled() {
            view_pages_clear(i, next);
        }
        if next <= prev {
            *wrapped = true;
        } else {
            *top = (*top).max(next);
        }
        *live -= 1;
        free.set(k);
        let emptied = *live == 0 && *held_placed == 0 && !*held && !*wrapped;
        self.with_free[p / 64] |= 1u64 << (p % 64);
        self.low = self.low.min(p / 64);
        self.free_len += 1;
        let mut released = false;
        if emptied && self.gives_back() && p >= self.keep_entries().div_ceil(VIEW_PAGE) {
            let spare = self.spare_limit();
            if spare == 0 {
                released = self.give_back_page(p);
            } else {
                if let ViewPage::Made { held, .. } = &mut self.pages[p] {
                    *held = true;
                }
                self.emptied.push_back(p as u32);
                while self.emptied.len() > spare {
                    let q = self.emptied.pop_front().expect("longer than spare");
                    released |= self.give_back_page(q as usize);
                }
            }
        }
        released
    }

    /// Frees entry `i` while transferring ownership to `Views::placed_free`.
    fn remove_held(&mut self, i: u32) {
        if i >= self.len {
            return;
        }
        let p = i as usize / VIEW_PAGE;
        let Some(ViewPage::Made { views, gens, live, held_placed, top, wrapped, .. }) =
            self.pages.get_mut(p)
        else {
            return;
        };
        let k = i as usize % VIEW_PAGE;
        if views[k].0.take().is_none() {
            return;
        }
        let prev = gens[k].1;
        let next = next_view_generation(prev);
        gens[k].1 = next;
        if view_seqlock_enabled() {
            view_pages_clear(i, next);
        }
        if next <= prev {
            *wrapped = true;
        } else {
            *top = (*top).max(next);
        }
        *live -= 1;
        *held_placed += 1;
    }

    fn give_back_page(&mut self, p: usize) -> bool {
        if let ViewPage::Made { live, held_placed, top, held, wrapped, .. } = &mut self.pages[p] {
            *held = false;
            if *live == 0 && *held_placed == 0 && !*wrapped {
                let start = *top;
                self.pages[p] = ViewPage::Given(((), start));
                return true;
            }
        }
        false
    }

    #[cfg(feature = "diagnostics")]
    fn count_kinds(&self) -> (u64, u64) {
        let (mut constants, mut placed) = (0u64, 0u64);
        for page in &self.pages {
            if let ViewPage::Made { views, live, .. } = page
                && *live > 0
            {
                for AlignedView(view) in views.iter() {
                    match view {
                        Some(View::Constant(..)) => constants += 1,
                        Some(View::Placed(..)) => placed += 1,
                        _ => {}
                    }
                }
            }
        }
        (constants, placed)
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn bytes(&self) -> u64 {
        let page_bytes =
            (VIEW_PAGE * (size_of::<AlignedView>() + size_of::<((), u32)>()) + size_of::<ViewPageFree>()) as u64;
        self.pages_held() as u64 * page_bytes
            + (self.pages.capacity() * size_of::<ViewPage>()) as u64
            + (self.with_free.capacity() * size_of::<u64>()) as u64
    }
}

struct Views {
    /// Each entry's view and generation, stored in reclaimable 4,096-entry pages (`W6A-20`).
    list: ViewList,
    index: ViewIndex,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    /// Table entries of views with no resource, oldest first
    /// ([`Views::entry`]). Constant views (and placed views when `LARP_CAP_GUARD=0`)
    /// use this second-chance (clock) cap (`#3237`).
    ownerless: std::collections::VecDeque<(u32, u32)>,
    /// One bit per entry: an entry of [`Views::ownerless`] asked for again
    /// since it was queued or last passed over ([`Views::entry_kept`]).
    asked_again: Vec<u64>,
    /// How many shapes of views of placed memory there are
    /// ([`SHAPE_PAGES`]; the number of each: [`SHAPE_INDEX`]).
    shapes: usize,
    /// (`LARP_CAP_GUARD`) Placed-view table entries tracked for recency-aware eviction,
    /// long-lived promotion (`SPAN`), and `grave`/`pinned` late recovery.
    placed_queue: std::collections::VecDeque<(u32, u32)>,
    placed_live: usize,
    used: Vec<u64>,
    made: Vec<u64>,
    placed_kept: usize,
    placed_free: std::collections::VecDeque<u32>,
    grave: std::collections::VecDeque<(u32, u32, u64, View)>,
    grave_base: u64,
    grave_index: Option<crate::host::FastMap<u64, u64>>,
    pinned: Option<crate::host::FastMap<u64, View>>,
}

static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: ViewList::new(),
    index: ViewIndex::new(),
    by_resource: std::collections::BTreeMap::new(),
    ownerless: std::collections::VecDeque::new(),
    asked_again: Vec::new(),
    shapes: 0,
    placed_queue: std::collections::VecDeque::new(),
    placed_live: 0,
    used: Vec::new(),
    made: Vec::new(),
    placed_kept: 0,
    placed_free: std::collections::VecDeque::new(),
    grave: std::collections::VecDeque::new(),
    grave_base: 0,
    grave_index: None,
    pinned: None,
});

// In accordance with GPL-3.0 Section 7(b), VIBox acknowledges and preserves
// upstream and community engineering contributions from: larpcity/larp, PengVIn,
// ATLAS, VIKit, VIctory-xmem. Contains work from Larp-Lite
// (oplite/Larp-Lite), GPL-3.0-or-later. The async8
// subrender and loader reference-count work is based on Larp-Lite commit
// a223f2c; the async recording work also credits soggybiscot (mackarelghost),
// GPL-3.0-or-later.
//
// `VIEW_PAGES` paged atomic-word seqlock lookup ported from L3-vibox
// `eda1398f` / origin VIne-xmem `5ab54061721520f8a9362b233820c4a1daba69b9`
// (`LARP_VIEW_SEQLOCK`, default ON; `0|off|false|no` disables).
const VIEW_SEQLOCK_PAGE_SIZE: usize = 1024;
const VIEW_SEQLOCK_MAX_PAGES: usize = 256;

const VIEW_TAG_EMPTY: u32 = 0;
const VIEW_TAG_CONSTANT: u32 = 1;
const VIEW_TAG_SHADER: u32 = 2;
const VIEW_TAG_UNORDERED: u32 = 3;
const VIEW_TAG_SAMPLER: u32 = 4;
const VIEW_TAG_CONSOLE_SAMPLER: u32 = 5;
const VIEW_TAG_PLACED: u32 = 6;

/// Whether `LARP_VIEW_SEQLOCK` is enabled (default ON; `0|off|false|no` disables).
#[inline(always)]
const fn view_seqlock_enabled() -> bool {
    true
}

struct ViewSlot {
    /// Even = quiescent; odd = single writer (`VIEWS.write()`) updating payload.
    seq: std::sync::atomic::AtomicU64,
    /// Generation currently stored in this slot (`1..=GENERATIONS`, or `0` before first write).
    generation: std::sync::atomic::AtomicU32,
    tag: std::sync::atomic::AtomicU32,
    /// Up to 31 `u32` payload words covering every [`View`] variant.
    words: [std::sync::atomic::AtomicU32; 31],
}

impl ViewSlot {
    fn new() -> Self {
        Self {
            seq: std::sync::atomic::AtomicU64::new(0),
            generation: std::sync::atomic::AtomicU32::new(0),
            tag: std::sync::atomic::AtomicU32::new(VIEW_TAG_EMPTY),
            words: std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
        }
    }

    /// Publishes `view` at `generation` (caller holds `VIEWS.write()`).
    fn store(&self, generation: u32, view: &View) {
        use std::sync::atomic::{Ordering::*, fence};
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.generation.store(generation, Relaxed);
        match *view {
            View::Constant(addr, size) => {
                self.tag.store(VIEW_TAG_CONSTANT, Relaxed);
                self.words[0].store(addr as u32, Relaxed);
                self.words[1].store((addr >> 32) as u32, Relaxed);
                self.words[2].store(size, Relaxed);
            }
            View::Shader(r, desc) => {
                let r = r as u64;
                self.tag.store(VIEW_TAG_SHADER, Relaxed);
                self.words[0].store(r as u32, Relaxed);
                self.words[1].store((r >> 32) as u32, Relaxed);
                if let Some(d) = desc {
                    self.words[2].store(1, Relaxed);
                    for (k, &w) in d.iter().enumerate() {
                        self.words[3 + k].store(w, Relaxed);
                    }
                } else {
                    self.words[2].store(0, Relaxed);
                }
            }
            View::Unordered(r, c, desc) => {
                let (r, c) = (r as u64, c as u64);
                self.tag.store(VIEW_TAG_UNORDERED, Relaxed);
                self.words[0].store(r as u32, Relaxed);
                self.words[1].store((r >> 32) as u32, Relaxed);
                self.words[2].store(c as u32, Relaxed);
                self.words[3].store((c >> 32) as u32, Relaxed);
                if let Some(d) = desc {
                    self.words[4].store(1, Relaxed);
                    for (k, &w) in d.iter().enumerate() {
                        self.words[5 + k].store(w, Relaxed);
                    }
                } else {
                    self.words[4].store(0, Relaxed);
                }
            }
            View::Sampler(d) => {
                self.tag.store(VIEW_TAG_SAMPLER, Relaxed);
                for (k, &w) in d.iter().enumerate() {
                    self.words[k].store(w, Relaxed);
                }
            }
            View::ConsoleSampler(d) => {
                self.tag.store(VIEW_TAG_CONSOLE_SAMPLER, Relaxed);
                for (k, &w) in d.iter().enumerate() {
                    self.words[k].store(w, Relaxed);
                }
            }
            View::Placed(unordered, resource, desc) => {
                self.tag.store(VIEW_TAG_PLACED, Relaxed);
                self.words[0].store(u32::from(unordered), Relaxed);
                for (k, &w) in resource.iter().enumerate() {
                    self.words[1 + k].store(w, Relaxed);
                }
                for (k, &w) in desc.iter().enumerate() {
                    self.words[15 + k].store(w, Relaxed);
                }
            }
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Invalidates the slot when its entry is freed (caller holds `VIEWS.write()`).
    fn clear(&self, next_generation: u32) {
        use std::sync::atomic::{Ordering::*, fence};
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        fence(Release);
        self.generation.store(next_generation, Relaxed);
        self.tag.store(VIEW_TAG_EMPTY, Relaxed);
        self.seq.store(s.wrapping_add(2), Release);
    }

    /// Lock-free snapshot read. Returns `None` only on a concurrent write race
    /// (caller retries or falls back to `VIEWS.read()`), `Some(None)` for a
    /// definitively stale/empty generation, or `Some(Some(view))` on hit.
    #[inline]
    fn try_read(&self, generation: u32) -> Option<Option<View>> {
        use std::sync::atomic::{Ordering::*, fence};
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let current = self.generation.load(Relaxed);
        if current != generation {
            fence(Acquire);
            return (self.seq.load(Relaxed) == s1).then_some(None);
        }
        let tag = self.tag.load(Relaxed);
        let view = match tag {
            VIEW_TAG_EMPTY => None,
            VIEW_TAG_CONSTANT => {
                let addr = u64::from(self.words[0].load(Relaxed))
                    | (u64::from(self.words[1].load(Relaxed)) << 32);
                let size = self.words[2].load(Relaxed);
                Some(View::Constant(addr, size))
            }
            VIEW_TAG_SHADER => {
                let r = (u64::from(self.words[0].load(Relaxed))
                    | (u64::from(self.words[1].load(Relaxed)) << 32)) as usize;
                let desc = if self.words[2].load(Relaxed) != 0 {
                    Some(std::array::from_fn(|k| self.words[3 + k].load(Relaxed)))
                } else {
                    None
                };
                Some(View::Shader(r, desc))
            }
            VIEW_TAG_UNORDERED => {
                let r = (u64::from(self.words[0].load(Relaxed))
                    | (u64::from(self.words[1].load(Relaxed)) << 32)) as usize;
                let c = (u64::from(self.words[2].load(Relaxed))
                    | (u64::from(self.words[3].load(Relaxed)) << 32)) as usize;
                let desc = if self.words[4].load(Relaxed) != 0 {
                    Some(std::array::from_fn(|k| self.words[5 + k].load(Relaxed)))
                } else {
                    None
                };
                Some(View::Unordered(r, c, desc))
            }
            VIEW_TAG_SAMPLER => Some(View::Sampler(std::array::from_fn(|k| {
                self.words[k].load(Relaxed)
            }))),
            VIEW_TAG_CONSOLE_SAMPLER => Some(View::ConsoleSampler(std::array::from_fn(|k| {
                self.words[k].load(Relaxed)
            }))),
            VIEW_TAG_PLACED => {
                let unordered = self.words[0].load(Relaxed) != 0;
                let resource = std::array::from_fn(|k| self.words[1 + k].load(Relaxed));
                let desc = std::array::from_fn(|k| self.words[15 + k].load(Relaxed));
                Some(View::Placed(unordered, resource, desc))
            }
            _ => return None,
        };
        fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(view)
    }

    /// Lock-free equivalent of
    /// `matches!(view, View::Placed(_, resource, _) if resource[0] == 1)`
    /// without reconstructing a 128-byte [`View`].
    #[inline]
    fn try_is_live_placed_buffer(&self, generation: u32) -> Option<bool> {
        use std::sync::atomic::{Ordering::*, fence};
        let s1 = self.seq.load(Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let current = self.generation.load(Relaxed);
        let live = if current != generation {
            false
        } else {
            self.tag.load(Relaxed) == VIEW_TAG_PLACED && self.words[1].load(Relaxed) == 1
        };
        fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(live)
    }
}

static VIEW_PAGES: [std::sync::OnceLock<Box<[ViewSlot]>>; VIEW_SEQLOCK_MAX_PAGES] =
    [const { std::sync::OnceLock::new() }; VIEW_SEQLOCK_MAX_PAGES];

#[inline]
fn view_pages_store(i: u32, generation: u32, view: &View) {
    let idx = i as usize;
    let p = idx / VIEW_SEQLOCK_PAGE_SIZE;
    if p >= VIEW_SEQLOCK_MAX_PAGES {
        return;
    }
    let page = VIEW_PAGES[p].get_or_init(|| {
        (0..VIEW_SEQLOCK_PAGE_SIZE)
            .map(|_| ViewSlot::new())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    });
    page[idx % VIEW_SEQLOCK_PAGE_SIZE].store(generation, view);
}

#[inline]
fn view_pages_clear(i: u32, next_generation: u32) {
    let idx = i as usize;
    let p = idx / VIEW_SEQLOCK_PAGE_SIZE;
    if let Some(page) = VIEW_PAGES.get(p).and_then(|slot| slot.get()) {
        page[idx % VIEW_SEQLOCK_PAGE_SIZE].clear(next_generation);
    }
}

/// Returns `Some(result)` on an uncontended seqlock snapshot, or `None` when
/// the slot lies outside `VIEW_PAGES` or raced a writer (caller falls back to
/// `VIEWS.read()`).
#[inline]
fn view_pages_read(i: u32, generation: u32) -> Option<Option<View>> {
    let idx = i as usize;
    let page = VIEW_PAGES.get(idx / VIEW_SEQLOCK_PAGE_SIZE)?.get()?;
    let slot = &page[idx % VIEW_SEQLOCK_PAGE_SIZE];
    for _ in 0..3 {
        if let Some(res) = slot.try_read(generation) {
            return Some(res);
        }
        std::hint::spin_loop();
    }
    None
}

#[inline]
fn view_pages_is_live_placed_buffer(i: u32, generation: u32) -> Option<bool> {
    let idx = i as usize;
    let page = VIEW_PAGES.get(idx / VIEW_SEQLOCK_PAGE_SIZE)?.get()?;
    let slot = &page[idx % VIEW_SEQLOCK_PAGE_SIZE];
    for _ in 0..3 {
        if let Some(res) = slot.try_is_live_placed_buffer(generation) {
            return Some(res);
        }
        std::hint::spin_loop();
    }
    None
}
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape; [`MIP`],
/// a view of a mip handle (`crate::mips`): the handle's generation and
/// index ([`crate::mips::RECORD_BITS`], in the place of the address) and
/// the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Mask for the 30 low bits of `generation` carried in inline records
/// (`CONSTANT`, `PLACED`, `MIP` all carry 62 payload bits = 30 hi + 32 lo).
const PAYLOAD_HI_MASK: u32 = (1 << KIND_SHIFT) - 1;
/// Table generations stay below both the kind bits (`30..31`) and the
/// 4 staging fast-skip flag bits (`28..31`, `stage::KEY_FLAGS_MASK`), and above 0.
const GENERATIONS: u32 = (1 << 28) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
const MIP: u32 = 3;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the 10 active view words before the
/// address (words 12..16 are console-only trailing fields zeroed by
/// [`normalize_placed_desc`]).
type Shape = (bool, [u32; 14], [u32; 10]);

/// 64-byte-aligned lock-free shape entry (`128 B = 2` exact cache lines) stored
/// in [`SHAPE_PAGES`] with `words` at offset `0` (32-byte aligned = 3 exact AVX2
/// vectors) so `cached_shape_number` / `shape_indexed` / `placed_of` never hit
/// the `+4`/`+60` 64-byte cache-line splits from wrapping `OnceLock<Shape>`.
#[repr(C, align(64))]
struct AlignedShape {
    words: std::cell::UnsafeCell<AlignedShapeWords>,
    unordered: std::cell::UnsafeCell<bool>,
    ready: std::sync::atomic::AtomicBool,
}

// SAFETY: `words` and `unordered` are written at most once under `VIEWS`' write
// lock before `ready` transitions `false -> true` with `Release` ordering;
// readers only dereference them after observing `ready == true` with `Acquire`.
unsafe impl Sync for AlignedShape {}

impl AlignedShape {
    const fn new() -> Self {
        Self {
            words: std::cell::UnsafeCell::new(AlignedShapeWords([0; 24])),
            unordered: std::cell::UnsafeCell::new(false),
            ready: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Initializes this slot once while the caller holds `VIEWS`' write lock.
    fn set_once(&self, unordered: bool, words: AlignedShapeWords) {
        if self.ready.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        // SAFETY: sole writer under `VIEWS.write()`, unpublished until `Release`.
        unsafe {
            self.words.get().write(words);
            self.unordered.get().write(unordered);
        }
        self.ready.store(true, std::sync::atomic::Ordering::Release);
    }

    #[inline(always)]
    fn get(&self) -> Option<(&AlignedShapeWords, bool)> {
        if !self.ready.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        // SAFETY: `Acquire` synchronizes with `Release` in `set_once`, after
        // which `words` and `unordered` are immutable for the lifetime of the process.
        Some(unsafe { (&*self.words.get(), *self.unordered.get()) })
    }
}

const _: () = {
    assert!(std::mem::offset_of!(AlignedShape, words) == 0);
    assert!(std::mem::size_of::<AlignedShape>() == 128);
    assert!(std::mem::align_of::<AlignedShape>() == 64);
};

/// The shapes by number, in pages made as the numbers reach them. A shape
/// is written once, under [`VIEWS`]' lock, before any record names its
/// number, and stays: a record's shape is read with no lock ([`shape_at`]).
static SHAPE_PAGES: [std::sync::OnceLock<Box<[AlignedShape]>>; SHAPES / SHAPE_PAGE] =
    [const { std::sync::OnceLock::new() }; SHAPES / SHAPE_PAGE];
const SHAPE_PAGE: usize = 1 << 10;

/// The shape numbered `n`.
#[inline(always)]
fn shape_at(n: usize) -> Option<(&'static AlignedShapeWords, bool)> {
    SHAPE_PAGES.get(n / SHAPE_PAGE)?.get()?.get(n % SHAPE_PAGE)?.get()
}

/// The shapes' numbers by their words' hash ([`shape_hash`]), read with no
/// lock: at the place a hash begins and the places after it, a shape's
/// number and one; 0 ends the search. A place is stored once, under
/// [`VIEWS`]' lock, after its shape is in its page. Twice as many places as
/// shapes, so a search ends. (The shapes are as many as the title has sizes
/// of buffers bound by address, hundreds of thousands in a session, and a
/// thread's own list holds few of them: what it does not hold is found
/// here, without the lock every recording thread would wait for.)
static SHAPE_INDEX: [std::sync::atomic::AtomicU32; SHAPES * 2] =
    [const { std::sync::atomic::AtomicU32::new(0) }; SHAPES * 2];

/// 32-byte-aligned contiguous layout of a placed view's 24 shape words
/// (`resource[0..14]` followed by `desc[0..10]` = 96 bytes = 3 exact AVX2 vectors).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct AlignedShapeWords([u32; 24]);

impl AlignedShapeWords {
    #[inline(always)]
    fn from_parts(resource: &[u32; 14], rest: &[u32; 10]) -> Self {
        let mut w = [0u32; 24];
        w[..14].copy_from_slice(resource);
        w[14..].copy_from_slice(rest);
        Self(w)
    }

    #[inline(always)]
    fn split_parts(&self) -> (&[u32; 14], &[u32; 10]) {
        let (res, rest) = self.0.split_at(14);
        // SAFETY/infallible: `self.0` has length 24, so `res` has len 14 and `rest` has len 10.
        (res.try_into().unwrap(), rest.try_into().unwrap())
    }

    #[inline(always)]
    fn from_u64s(lanes: [u64; 12]) -> Self {
        #[cfg(target_endian = "little")]
        // SAFETY: on little-endian targets `[u64; 12]` has identical layout to `[u32; 24]`.
        {
            Self(unsafe { std::mem::transmute::<[u64; 12], [u32; 24]>(lanes) })
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut w = [0u32; 24];
            for (i, &lane) in lanes.iter().enumerate() {
                w[2 * i] = lane as u32;
                w[2 * i + 1] = (lane >> 32) as u32;
            }
            Self(w)
        }
    }

    #[inline(always)]
    fn to_shape(&self, unordered: bool) -> Shape {
        let mut resource = [0u32; 14];
        let mut rest = [0u32; 10];
        resource.copy_from_slice(&self.0[..14]);
        rest.copy_from_slice(&self.0[14..]);
        (unordered, resource, rest)
    }
}

/// Converts 12 normalized little-endian-packed `u64` shape lanes into 24 `u32` words
/// (`resource[0..14]` followed by `desc[0..10]`) on cold descriptor fallback paths.
#[inline(always)]
pub(super) fn lanes_to_words24(lanes: &[u64; 12]) -> [u32; 24] {
    AlignedShapeWords::from_u64s(*lanes).0
}

/// Reconstructs `View::Placed(false, resource, desc)` from normalized 24 shape words
/// (`resource[0..14]` + `desc[0..10]`) and 64-bit `address` on cold fallback paths.
#[inline]
pub(super) fn placed_srv_view_from_words(words24: &[u32; 24], address: u64) -> View {
    let mut resource = [0u32; 14];
    resource.copy_from_slice(&words24[..14]);
    let desc = [
        words24[14],
        words24[15],
        words24[16],
        words24[17],
        words24[18],
        words24[19],
        words24[20],
        words24[21],
        words24[22],
        words24[23],
        address as u32,
        (address >> 32) as u32,
        0,
        0,
        0,
        0,
    ];
    View::Placed(false, resource, desc)
}

/// Exact same hash as [`shape_hash`], operating directly on 12 `u64` lanes in
/// registers (zero stack round-trip or mixed-width store-to-load forwarding stall).
#[inline(always)]
fn shape_hash_u64s(unordered: bool, lanes: &[u64; 12]) -> u64 {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;
    let [r0, r1, r2, r3, r4, r5, r6, d0, d1, d2, d3, d4] = *lanes;
    let mut h0 = (u64::from(unordered) ^ r0).wrapping_mul(K0);
    let mut h1 = (K1 ^ r1).wrapping_mul(K1);
    let mut h2 = (K2 ^ r2).wrapping_mul(K2);
    let mut h3 = (K3 ^ r3).wrapping_mul(K3);
    h0 = (h0 ^ r4).wrapping_mul(K0);
    h1 = (h1 ^ r5).wrapping_mul(K1);
    h2 = (h2 ^ r6).wrapping_mul(K2);
    h3 = (h3 ^ d0).wrapping_mul(K3);
    h0 = (h0 ^ d1).wrapping_mul(K0);
    h1 = (h1 ^ d2).wrapping_mul(K1);
    h2 = (h2 ^ d3).wrapping_mul(K2);
    h3 = (h3 ^ d4).wrapping_mul(K3);
    let a = (h0 ^ h1.rotate_left(31)).wrapping_mul(K0);
    let b = (h2 ^ h3.rotate_left(29)).wrapping_mul(K1);
    let h = (a ^ b.rotate_left(17)).wrapping_mul(K2);
    h ^ (h >> 29)
}

/// Exact same hash as [`shape_hash`], operating on a 32-byte-aligned
/// [`AlignedShapeWords`] with zero unaligned loads.
#[inline(always)]
fn shape_hash_words(unordered: bool, words: &AlignedShapeWords) -> u64 {
    let p = words.0.as_ptr().cast::<u64>();
    // SAFETY: `AlignedShapeWords` is 32-byte aligned and 96 bytes = 12 aligned `u64`s.
    let lanes = unsafe {
        [
            *p,
            *p.add(1),
            *p.add(2),
            *p.add(3),
            *p.add(4),
            *p.add(5),
            *p.add(6),
            *p.add(7),
            *p.add(8),
            *p.add(9),
            *p.add(10),
            *p.add(11),
        ]
    };
    shape_hash_u64s(unordered, &lanes)
}

/// 3-vector aligned AVX2 equality between two 32-byte-aligned 96-byte shape word
/// arrays: zero misaligned loads, zero 64-byte cache-line splits.
#[inline(always)]
fn aligned_words_eq(a: &AlignedShapeWords, b: &AlignedShapeWords) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: both `a` and `b` are 32-byte aligned and 96 bytes (3 × 32B).
        unsafe {
            let ap = a.0.as_ptr().cast::<__m256i>();
            let bp = b.0.as_ptr().cast::<__m256i>();
            let x0 = _mm256_xor_si256(_mm256_load_si256(ap), _mm256_load_si256(bp));
            let x1 = _mm256_xor_si256(_mm256_load_si256(ap.add(1)), _mm256_load_si256(bp.add(1)));
            let x2 = _mm256_xor_si256(_mm256_load_si256(ap.add(2)), _mm256_load_si256(bp.add(2)));
            let any = _mm256_or_si256(_mm256_or_si256(x0, x1), x2);
            _mm256_testz_si256(any, any) != 0
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        a.0 == b.0
    }
}

/// A shape's hash: its low bits place it in a thread's [`SHAPE_NUMBERS`],
/// its high bits in [`SHAPE_INDEX`].
#[inline(always)]
fn shape_hash(shape: &Shape) -> u64 {
    const K0: u64 = 0x9E37_79B9_7F4A_7C15;
    const K1: u64 = 0xBF58_476D_1CE4_E5B9;
    const K2: u64 = 0x94D0_49BB_1331_11EB;
    const K3: u64 = 0xD6E8_FEB8_6659_FD93;
    let rp = shape.1.as_ptr().cast::<u64>();
    let dp = shape.2.as_ptr().cast::<u64>();
    // SAFETY: `shape.1` is 14×u32 = 7×u64 (56 bytes) and `shape.2` is 10×u32 = 5×u64 (40 bytes).
    let (r0, r1, r2, r3, r4, r5, r6, d0, d1, d2, d3, d4) = unsafe {
        (
            rp.read_unaligned(),
            rp.add(1).read_unaligned(),
            rp.add(2).read_unaligned(),
            rp.add(3).read_unaligned(),
            rp.add(4).read_unaligned(),
            rp.add(5).read_unaligned(),
            rp.add(6).read_unaligned(),
            dp.read_unaligned(),
            dp.add(1).read_unaligned(),
            dp.add(2).read_unaligned(),
            dp.add(3).read_unaligned(),
            dp.add(4).read_unaligned(),
        )
    };
    let mut h0 = (u64::from(shape.0) ^ r0).wrapping_mul(K0);
    let mut h1 = (K1 ^ r1).wrapping_mul(K1);
    let mut h2 = (K2 ^ r2).wrapping_mul(K2);
    let mut h3 = (K3 ^ r3).wrapping_mul(K3);
    h0 = (h0 ^ r4).wrapping_mul(K0);
    h1 = (h1 ^ r5).wrapping_mul(K1);
    h2 = (h2 ^ r6).wrapping_mul(K2);
    h3 = (h3 ^ d0).wrapping_mul(K3);
    h0 = (h0 ^ d1).wrapping_mul(K0);
    h1 = (h1 ^ d2).wrapping_mul(K1);
    h2 = (h2 ^ d3).wrapping_mul(K2);
    h3 = (h3 ^ d4).wrapping_mul(K3);
    let a = (h0 ^ h1.rotate_left(31)).wrapping_mul(K0);
    let b = (h2 ^ h3.rotate_left(29)).wrapping_mul(K1);
    let h = (a ^ b.rotate_left(17)).wrapping_mul(K2);
    h ^ (h >> 29)
}

/// Bits of a [`SHAPE_INDEX`] entry holding `index + 1` (`1..=SHAPES` fits in 23 bits);
/// top 9 bits store a hash tag so probe collisions reject in 1 cycle without touching
/// [`SHAPE_PAGES`] (VODKA `8d16ed3`).
const SHAPE_INDEX_MASK: u32 = (1 << 23) - 1;
const SHAPE_TAG_SHIFT: u32 = 23;
const SHAPE_TAG_MASK: u32 = !SHAPE_INDEX_MASK;

#[inline(always)]
fn shape_tag(h: u64) -> u32 {
    ((h as u32) << SHAPE_TAG_SHIFT) & SHAPE_TAG_MASK
}

/// The number of `(unordered, words)`, whose hash is `h`, from [`SHAPE_INDEX`];
/// the place for its number if it has none.
fn shape_indexed_words(unordered: bool, words: &AlignedShapeWords, h: u64) -> Result<u32, usize> {
    const _: () = assert!((SHAPES * 2).is_power_of_two());
    const _: () = assert!(SHAPES <= SHAPE_INDEX_MASK as usize);
    let mask = (SHAPES * 2) - 1;
    let mut at = (h >> (64 - (SHAPES * 2).trailing_zeros())) as usize;
    let tag = shape_tag(h);
    loop {
        let entry = SHAPE_INDEX[at].load(std::sync::atomic::Ordering::Acquire);
        if entry == 0 {
            return Err(at);
        }
        if (entry & SHAPE_TAG_MASK) == tag {
            let n = (entry & SHAPE_INDEX_MASK) - 1;
            if shape_at(n as usize).is_some_and(|(w, u)| u == unordered && aligned_words_eq(w, words)) {
                return Ok(n);
            }
        }
        at = (at + 1) & mask;
    }
}

/// Places of a thread's [`SHAPE_NUMBERS`]. Kept at 4096 so direct-mapped TLS
/// lookups avoid birthday-paradox collisions (~850 misses/frame at 512).
const SHAPE_NUMBERS_KEPT: usize = 1 << 12;
/// A refused shape cannot become numberable later: shape storage and its
/// dictionaries are append-only.
const SHAPE_REFUSED: u32 = u32::MAX;
const _: () = assert!(SHAPES < SHAPE_REFUSED as usize);

/// Shapes numbered, by where the number was had: the thread's own list,
/// [`SHAPE_INDEX`], under [`VIEWS`]' lock (diagnostics builds).
#[cfg(feature = "diagnostics")]
static SHAPES_NUMBERED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn shapes_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [own, indexed, locked] = [0, 1, 2].map(|i| SHAPES_NUMBERED[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  placed views' shapes numbered per frame: {own:.0} from the thread's own list, {indexed:.0} from the index, \
         {locked:.1} under the views' lock"
    );
}

/// 128-entry direct-mapped (`16 KiB` = 4 pages per thread) 64-byte-aligned
/// inline hot-shape front cache ahead of `SHAPE_NUMBERS` -> `SHAPE_PAGES`.
/// Restored to 128 entries after Loop 4 uProf/ETW showed 64 entries increased
/// conflict misses (`create_placed_srv` `0.37% -> 0.49%` cycles, `0.60% -> 0.73%` ETW).
/// Each slot is exactly 128 bytes (2 cache lines) with `words: AlignedShapeWords`
/// at offset 32 (32-byte aligned, zero cache-line splits).
const HOT_SHAPES_LEN: usize = 128;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct HotShapeSlot {
    hash: u64,
    stored: u32,
    unordered: bool,
    _pad: [u8; 19],
    words: AlignedShapeWords,
}

const _: () = {
    assert!(std::mem::offset_of!(HotShapeSlot, words) == 32);
    assert!(std::mem::size_of::<HotShapeSlot>() == 128);
    assert!(std::mem::size_of::<[HotShapeSlot; HOT_SHAPES_LEN]>() == 16384);
};

impl HotShapeSlot {
    const EMPTY: Self = Self {
        hash: 0,
        stored: 0,
        unordered: false,
        _pad: [0; 19],
        words: AlignedShapeWords([0; 24]),
    };
}

thread_local! {
    static HOT_SHAPES: std::cell::UnsafeCell<[HotShapeSlot; HOT_SHAPES_LEN]> =
        const { std::cell::UnsafeCell::new([HotShapeSlot::EMPTY; HOT_SHAPES_LEN]) };
    /// Compact 32 KiB L1-resident TLS cache mapping shape hash -> `(hash_hi32, number + 1)`
    /// (instead of storing 100-byte `Shape` copies = 409 KiB/thread). Verified collision-free
    /// via lock-free read-only `shape_at(number)`.
    static SHAPE_NUMBERS: std::cell::RefCell<Vec<(u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Refused shapes (only populated if `SHAPES` ever fills up; 0 bytes in normal runs).
    static REFUSED_SHAPES: std::cell::RefCell<Vec<Shape>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Returns the thread's `HOT_SHAPES` base pointer via a 1-instruction closure so
/// `LocalKey::with` always inlines straight into `create_placed_srv` instead of
/// compiling out-of-line and spilling all 12 `u64` shape lanes (96 B) to the stack.
#[inline(always)]
fn hot_shapes_ptr() -> *mut HotShapeSlot {
    HOT_SHAPES.with(std::cell::UnsafeCell::get).cast::<HotShapeSlot>()
}

/// 128-set × 2-way associative (256 × 64B = `16 KiB`) single-cache-line
/// (64-byte per way) TLS front cache for standard D3D12 `DIMENSION_BUFFER` placed SRVs
/// (`r[0]==1, r[6]==1, r[7]==0x0001_0001, r[8]==0, r[9]==1, r[10]==0, r[11]==1, d[1]==1`).
/// Cuts `create_placed_srv` hot lookup from 2 cache lines (128 B, 16 KiB TLS) +
/// 12 chained `imul`s to 1 cache line (64 B on way-0 hit) + 2 parallel `imul`s,
/// while comparing all 18 variable words bit-for-bit with zero false positives.
/// Way 1 avoids conflict misses falling out to `resolve_placed_srv_shape_miss`
/// when `LARP_DRAW_CPU_OPT` is enabled (default ON).
const HOT_BUF_SHAPES_SETS: usize = 128;
const HOT_BUF_SHAPES_WAYS: usize = 2;
const STD_BUF_LANE3: u64 = 1u64 | (0x0001_0001u64 << 32);
const STD_BUF_LANE4: u64 = 1u64 << 32;
const STD_BUF_LANE5: u64 = 1u64 << 32;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BufHotShapeSlot {
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    r_flags_format: u64,
    mapping_d_flags: u64,
    stored: u32,
    /// Only meaningful on way 0 (`set.0[0].mru`): 0 => way 0 is MRU, 1 => way 1 is MRU.
    mru: u8,
    _pad: [u8; 11],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BufHotShapeSet([BufHotShapeSlot; HOT_BUF_SHAPES_WAYS]);

const _: () = {
    assert!(std::mem::size_of::<BufHotShapeSlot>() == 64);
    assert!(std::mem::align_of::<BufHotShapeSlot>() == 64);
    assert!(std::mem::size_of::<BufHotShapeSet>() == 128);
    assert!(std::mem::align_of::<BufHotShapeSet>() == 64);
    assert!(std::mem::size_of::<[BufHotShapeSet; HOT_BUF_SHAPES_SETS]>() == 16384);
};

impl BufHotShapeSlot {
    const EMPTY: Self = Self {
        alignment: 0,
        width: 0,
        first_element: 0,
        num_elements_stride: 0,
        r_flags_format: 0,
        mapping_d_flags: 0,
        stored: 0,
        mru: 0,
        _pad: [0; 11],
    };
}

impl BufHotShapeSet {
    const EMPTY: Self = Self([BufHotShapeSlot::EMPTY; HOT_BUF_SHAPES_WAYS]);
}

static FAST_BUF_SHAPE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static FAST_BUF_SHAPE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAST_BUF_SHAPE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAST_BUF_SHAPE_NONSTD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FAST_BUF_SHAPE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(feature = "diagnostics")]
const FAST_BUF_SHAPE_FLUSH_BATCH: u32 = 4096;

thread_local! {
    static HOT_BUF_SHAPES: std::cell::UnsafeCell<[BufHotShapeSet; HOT_BUF_SHAPES_SETS]> =
        const { std::cell::UnsafeCell::new([BufHotShapeSet::EMPTY; HOT_BUF_SHAPES_SETS]) };
    #[cfg(feature = "diagnostics")]
    static FAST_BUF_SHAPE_TLS_HITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    #[cfg(feature = "diagnostics")]
    static FAST_BUF_SHAPE_TLS_MISSES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    #[cfg(feature = "diagnostics")]
    static FAST_BUF_SHAPE_TLS_NONSTD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn fast_buf_shape_setting(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether the 1-CL `HOT_BUF_SHAPES` fast path in `create_placed_srv` is enabled
/// (default ON; `LARP_FAST_BUF_SHAPE=0` disables and restores `HOT_SHAPES`-only).
#[inline(always)]
fn fast_buf_shape_enabled() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let s = FAST_BUF_SHAPE_STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static INIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *INIT.get_or_init(|| {
            let on = true;
            tracing::info!(
                on,
                "views: 1-CL standard placed-buffer shape cache (LARP_FAST_BUF_SHAPE)"
            );
            on
        });
        FAST_BUF_SHAPE_STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

#[cold]
#[inline(never)]
fn flush_fast_buf_shape_hits(n: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let total = FAST_BUF_SHAPE_HITS.fetch_add(u64::from(n), Relaxed) + u64::from(n);
    if !FAST_BUF_SHAPE_LOGGED.swap(true, Relaxed) || total == 65_536 || (total & 0xFF_FFFF) == 0 {
        tracing::info!(
            hits = total,
            misses = FAST_BUF_SHAPE_MISSES.load(Relaxed),
            nonstd = FAST_BUF_SHAPE_NONSTD.load(Relaxed),
            "views: fast_buf_shape active (LARP_FAST_BUF_SHAPE)"
        );
    }
}

#[inline(always)]
fn count_fast_buf_shape_hit() {
    #[cfg(feature = "diagnostics")]
    FAST_BUF_SHAPE_TLS_HITS.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= FAST_BUF_SHAPE_FLUSH_BATCH {
            c.set(0);
            flush_fast_buf_shape_hits(next);
        } else {
            c.set(next);
        }
    });
    #[cfg(not(feature = "diagnostics"))]
    if !FAST_BUF_SHAPE_LOGGED.load(std::sync::atomic::Ordering::Relaxed) {
        flush_fast_buf_shape_hits(1);
    }
}

#[inline(always)]
fn count_fast_buf_shape_miss() {
    #[cfg(feature = "diagnostics")]
    FAST_BUF_SHAPE_TLS_MISSES.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= FAST_BUF_SHAPE_FLUSH_BATCH {
            c.set(0);
            FAST_BUF_SHAPE_MISSES.fetch_add(u64::from(next), std::sync::atomic::Ordering::Relaxed);
        } else {
            c.set(next);
        }
    });
}

#[inline(always)]
fn count_fast_buf_shape_nonstd() {
    #[cfg(feature = "diagnostics")]
    FAST_BUF_SHAPE_TLS_NONSTD.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= FAST_BUF_SHAPE_FLUSH_BATCH {
            c.set(0);
            FAST_BUF_SHAPE_NONSTD.fetch_add(u64::from(next), std::sync::atomic::Ordering::Relaxed);
        } else {
            c.set(next);
        }
    });
}

#[inline(always)]
fn hot_buf_shapes_ptr() -> *mut BufHotShapeSet {
    HOT_BUF_SHAPES.with(std::cell::UnsafeCell::get).cast::<BufHotShapeSet>()
}

#[inline(always)]
fn is_std_buf_srv_lanes(lanes: &[u64; 12]) -> bool {
    ((lanes[3] ^ STD_BUF_LANE3) | (lanes[4] ^ STD_BUF_LANE4) | (lanes[5] ^ STD_BUF_LANE5)) == 0
}

#[inline(always)]
fn pack_buf_rf_fmt(lanes: &[u64; 12]) -> u64 {
    u64::from(lanes[6] as u32) | (lanes[7] << 32)
}

#[inline(always)]
fn pack_buf_mp_df(lanes: &[u64; 12]) -> u64 {
    u64::from(lanes[8] as u32) | (lanes[11] << 32)
}

/// Reconstructs all 12 normalized placed buffer SRV lanes (`r0 == 1`, `dp[1] == 1`,
/// [`is_std_buf_srv_lanes`] true) from the 6 variable packed scalars already held
/// in registers on `create_placed_srv`'s hot path, avoiding volatile re-reads and
/// preventing a 96-byte `[u64; 12]` stack spill on the hot path.
#[inline(always)]
pub(super) fn std_buf_srv_lanes_from_packed(
    align: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
) -> [u64; 12] {
    [
        1u64,
        align,
        width,
        STD_BUF_LANE3,
        STD_BUF_LANE4,
        STD_BUF_LANE5,
        u64::from(rf_fmt as u32),
        (rf_fmt >> 32) | (1u64 << 32),
        u64::from(mp_df as u32),
        first_element,
        num_elements_stride,
        mp_df >> 32,
    ]
}

/// 2-multiply parallel index hash for `HOT_BUF_SHAPES` (~4 cyc critical path
/// vs ~15 cyc for `shape_hash_u64s`'s 12 chained multiplies).
#[inline(always)]
fn buf_hot_shape_index_packed(
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
) -> usize {
    const M0: u64 = 0x9E37_79B9_7F4A_7C15;
    const M1: u64 = 0xBF58_476D_1CE4_E5B9;
    let a = width ^ alignment.rotate_left(17) ^ first_element.rotate_left(31);
    let b = num_elements_stride ^ rf_fmt.rotate_left(13);
    let x = (a ^ mp_df).wrapping_mul(M0) ^ (b ^ mp_df.rotate_left(23)).wrapping_mul(M1);
    (((x ^ (x >> 32)) >> 25) as usize) & (HOT_BUF_SHAPES_SETS - 1)
}

#[cfg(test)]
#[inline(always)]
fn buf_hot_shape_index(lanes: &[u64; 12]) -> usize {
    buf_hot_shape_index_packed(
        lanes[1],
        lanes[2],
        lanes[9],
        lanes[10],
        pack_buf_rf_fmt(lanes),
        pack_buf_mp_df(lanes),
    )
}

#[inline(always)]
fn prefetch_buf_hot_shape(slot: *const BufHotShapeSet) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint; `slot` points inside `HOT_BUF_SHAPES`.
    unsafe {
        std::arch::x86_64::_mm_prefetch(slot.cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = slot;
}

#[inline(always)]
fn buf_hot_shape_slot_eq_packed(
    slot: &BufHotShapeSlot,
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
) -> bool {
    let d0 =
        (slot.alignment ^ alignment) | (slot.width ^ width) | (slot.first_element ^ first_element);
    let d1 = (slot.num_elements_stride ^ num_elements_stride)
        | (slot.r_flags_format ^ rf_fmt)
        | (slot.mapping_d_flags ^ mp_df);
    (d0 | d1) == 0
}

#[inline(always)]
unsafe fn hot_buf_shape_lookup_slot(
    slot: *const BufHotShapeSlot,
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
) -> Option<u32> {
    // SAFETY: caller ensures `slot` points to a valid `HOT_BUF_SHAPES` entry.
    let slot = unsafe { &*slot };
    if slot.stored != 0
        && buf_hot_shape_slot_eq_packed(
            slot,
            alignment,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
        )
    {
        Some(slot.stored - 1)
    } else {
        None
    }
}

#[inline(always)]
unsafe fn hot_buf_shape_lookup_set(
    set: *mut BufHotShapeSet,
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
) -> Option<u32> {
    // SAFETY: caller ensures `set` points to a valid thread-local `HOT_BUF_SHAPES` entry.
    // Keep raw pointer provenance across both ways so reading/updating `(*base).mru`
    // avoids creating an overlapping `&mut` and replaces the 128-byte `swap(0, 1)`
    // with a 1-byte MRU bit update on LRU hits only (0 writes on repeated MRU hits).
    let opt_on = draw_cpu_opt_enabled();
    let base = set.cast::<BufHotShapeSlot>();
    let mru = if opt_on {
        usize::from(unsafe { (*base).mru } & 1)
    } else {
        0
    };
    if let Some(n) = unsafe {
        hot_buf_shape_lookup_slot(
            base.add(mru),
            alignment,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
        )
    } {
        return Some(n);
    }
    if opt_on {
        let lru = mru ^ 1;
        if let Some(n) = unsafe {
            hot_buf_shape_lookup_slot(
                base.add(lru),
                alignment,
                width,
                first_element,
                num_elements_stride,
                rf_fmt,
                mp_df,
            )
        } {
            unsafe { (*base).mru = lru as u8 };
            if lru != 0 {
                count_draw_cpu_opt(DrawCpuOpt::BufShapeWay1);
            }
            return Some(n);
        }
    }
    None
}

#[cfg(test)]
#[inline(always)]
fn hot_buf_shape_lookup(idx: usize, lanes: &[u64; 12]) -> Option<u32> {
    // SAFETY: leaf TLS access, no re-entrancy; index masked to `0..HOT_BUF_SHAPES_SETS`.
    let set = unsafe { hot_buf_shapes_ptr().add(idx & (HOT_BUF_SHAPES_SETS - 1)) };
    unsafe {
        hot_buf_shape_lookup_set(
            set,
            lanes[1],
            lanes[2],
            lanes[9],
            lanes[10],
            pack_buf_rf_fmt(lanes),
            pack_buf_mp_df(lanes),
        )
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn hot_buf_shape_put_packed(
    idx: usize,
    alignment: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
    number: u32,
) {
    let new_slot = BufHotShapeSlot {
        alignment,
        width,
        first_element,
        num_elements_stride,
        r_flags_format: rf_fmt,
        mapping_d_flags: mp_df,
        stored: number + 1,
        mru: 0,
        _pad: [0; 11],
    };
    // SAFETY: leaf TLS access, no re-entrancy; index masked to `0..HOT_BUF_SHAPES_SETS`.
    let set = unsafe { &mut *hot_buf_shapes_ptr().add(idx & (HOT_BUF_SHAPES_SETS - 1)) };
    if !draw_cpu_opt_enabled() {
        set.0[0] = new_slot;
        return;
    }
    if set.0[0].stored != 0
        && buf_hot_shape_slot_eq_packed(
            &set.0[0],
            alignment,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
        )
    {
        set.0[0].stored = number + 1;
        set.0[0].mru = 0;
        return;
    }
    if set.0[1].stored != 0
        && buf_hot_shape_slot_eq_packed(
            &set.0[1],
            alignment,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
        )
    {
        set.0[1].stored = number + 1;
        set.0[0].mru = 1;
        return;
    }
    let victim = if set.0[0].stored == 0 {
        0
    } else if set.0[1].stored == 0 {
        1
    } else {
        usize::from((set.0[0].mru & 1) ^ 1)
    };
    set.0[victim] = new_slot;
    set.0[0].mru = victim as u8;
}

#[cfg(test)]
#[inline(always)]
fn hot_buf_shape_put(idx: usize, lanes: &[u64; 12], number: u32) {
    hot_buf_shape_put_packed(
        idx,
        lanes[1],
        lanes[2],
        lanes[9],
        lanes[10],
        pack_buf_rf_fmt(lanes),
        pack_buf_mp_df(lanes),
        number,
    );
}

#[inline(always)]
fn hot_shape_slot_eq_u64s(slot: &HotShapeSlot, lanes: &[u64; 12]) -> bool {
    let sp = slot.words.0.as_ptr().cast::<u64>();
    // SAFETY: `HotShapeSlot::words` is 32-byte aligned and 96 bytes = 12 `u64`s.
    // Branchless 3-accumulator scalar XOR-OR avoids Zen 4 8B->32B STLF stalls,
    // dynamic `and rsp, -0x20` realignment, `vzeroupper`, and the 12-branch
    // sequential chain (`cmp + jne`) on the ~99% hash-match hot path.
    unsafe {
        let d0 = (*sp ^ lanes[0])
            | (*sp.add(1) ^ lanes[1])
            | (*sp.add(2) ^ lanes[2])
            | (*sp.add(3) ^ lanes[3]);
        let d1 = (*sp.add(4) ^ lanes[4])
            | (*sp.add(5) ^ lanes[5])
            | (*sp.add(6) ^ lanes[6])
            | (*sp.add(7) ^ lanes[7]);
        let d2 = (*sp.add(8) ^ lanes[8])
            | (*sp.add(9) ^ lanes[9])
            | (*sp.add(10) ^ lanes[10])
            | (*sp.add(11) ^ lanes[11]);
        (d0 | d1 | d2) == 0
    }
}

#[inline(always)]
fn hot_shape_lookup_u64s(h: u64, unordered: bool, lanes: &[u64; 12]) -> Option<u32> {
    // SAFETY: leaf TLS access, no re-entrancy; index is masked to `0..HOT_SHAPES_LEN`.
    let slot = unsafe { &*hot_shapes_ptr().add((h as usize) & (HOT_SHAPES_LEN - 1)) };
    if slot.hash == h
        && slot.stored != 0
        && slot.unordered == unordered
        && hot_shape_slot_eq_u64s(slot, lanes)
    {
        Some(slot.stored - 1)
    } else {
        None
    }
}

#[inline(always)]
fn hot_shape_lookup_aligned(h: u64, unordered: bool, words: &AlignedShapeWords) -> Option<u32> {
    // SAFETY: leaf TLS access, no re-entrancy; index is masked to `0..HOT_SHAPES_LEN`.
    let slot = unsafe { &*hot_shapes_ptr().add((h as usize) & (HOT_SHAPES_LEN - 1)) };
    if slot.hash == h
        && slot.stored != 0
        && slot.unordered == unordered
        && aligned_words_eq(&slot.words, words)
    {
        Some(slot.stored - 1)
    } else {
        None
    }
}

#[inline(always)]
fn hot_shape_lookup(h: u64, shape: &Shape) -> Option<u32> {
    // SAFETY: leaf TLS access, no re-entrancy; index is masked to `0..HOT_SHAPES_LEN`.
    let slot = unsafe { &*hot_shapes_ptr().add((h as usize) & (HOT_SHAPES_LEN - 1)) };
    if slot.hash == h && slot.stored != 0 && slot.unordered == shape.0 {
        let sw = &slot.words.0;
        if sw[..14] == shape.1 && sw[14..] == shape.2 {
            return Some(slot.stored - 1);
        }
    }
    None
}

#[inline(always)]
fn hot_shape_put_words(h: u64, unordered: bool, words: &AlignedShapeWords, number: u32) {
    // SAFETY: leaf TLS access, no re-entrancy; index is masked to `0..HOT_SHAPES_LEN`.
    let slot = unsafe { &mut *hot_shapes_ptr().add((h as usize) & (HOT_SHAPES_LEN - 1)) };
    slot.hash = h;
    slot.stored = number + 1;
    slot.unordered = unordered;
    slot.words = *words;
}

#[cfg(test)]
#[inline(always)]
fn hot_shape_put(h: u64, shape: &Shape, number: u32) {
    let words = AlignedShapeWords::from_parts(&shape.1, &shape.2);
    hot_shape_put_words(h, shape.0, &words, number);
}

/// A cached shape number, or a cached refusal when the bounded shape table
/// cannot represent the shape. `None` means this thread has not cached it.
#[inline]
fn cached_shape_number(
    kept: &[(u32, u32)],
    at: usize,
    h: u64,
    unordered: bool,
    words: &AlignedShapeWords,
) -> Option<Option<u32>> {
    let &(tag, stored) = kept.get(at)?;
    if stored == 0 || tag != (h >> 32) as u32 {
        return None;
    }
    if stored == SHAPE_REFUSED {
        let shape = words.to_shape(unordered);
        return REFUSED_SHAPES.with_borrow(|r| r.contains(&shape).then_some(None));
    }
    let number = stored - 1;
    if shape_at(number as usize).is_some_and(|(w, u)| u == unordered && aligned_words_eq(w, words)) {
        hot_shape_put_words(h, unordered, words, number);
        Some(Some(number))
    } else {
        None
    }
}

/// Remember a positive or negative shape-number lookup in the thread-local cache.
fn remember_shape_number(unordered: bool, words: &AlignedShapeWords, h: u64, at: usize, number: u32) {
    let tag = (h >> 32) as u32;
    let stored = if number == SHAPE_REFUSED {
        let shape = words.to_shape(unordered);
        REFUSED_SHAPES.with_borrow_mut(|r| {
            if r.len() < 64 && !r.contains(&shape) {
                r.push(shape);
            }
        });
        SHAPE_REFUSED
    } else {
        hot_shape_put_words(h, unordered, words, number);
        number + 1
    };
    SHAPE_NUMBERS.with_borrow_mut(|kept| {
        if kept.is_empty() {
            kept.resize(SHAPE_NUMBERS_KEPT, (0, 0));
        }
        kept[at] = (tag, stored);
    });
}

/// The number of `(unordered, words)` (with precomputed hash `h`) from the
/// thread's cache, [`SHAPE_INDEX`], or under [`VIEWS`]' lock only for a new shape.
fn shape_number_hashed_words(unordered: bool, words: &AlignedShapeWords, h: u64) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    let had = |by: usize| SHAPES_NUMBERED[by].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(number) = hot_shape_lookup_aligned(h, unordered, words) {
        #[cfg(feature = "diagnostics")]
        had(0);
        return Some(number);
    }
    let at = h as usize & (SHAPE_NUMBERS_KEPT - 1);
    match SHAPE_NUMBERS.with_borrow(|kept| cached_shape_number(kept, at, h, unordered, words)) {
        Some(Some(number)) => {
            #[cfg(feature = "diagnostics")]
            had(0);
            return Some(number);
        }
        Some(None) => return None,
        None => {}
    }
    let n = match shape_indexed_words(unordered, words, h) {
        Ok(n) => {
            #[cfg(feature = "diagnostics")]
            had(1);
            n
        }
        Err(_) => {
            #[cfg(feature = "diagnostics")]
            had(2);
            match VIEWS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .shape_words(unordered, *words, h)
            {
                Some(n) => n,
                None => {
                    remember_shape_number(unordered, words, h, at, SHAPE_REFUSED);
                    return None;
                }
            }
        }
    };
    remember_shape_number(unordered, words, h, at, n);
    Some(n)
}

/// The number of `shape` (with precomputed hash `h`) from the thread's cache,
/// [`SHAPE_INDEX`], or under [`VIEWS`]' lock only for a new shape.
fn shape_number_hashed(shape: &Shape, h: u64) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    let had = |by: usize| SHAPES_NUMBERED[by].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(number) = hot_shape_lookup(h, shape) {
        #[cfg(feature = "diagnostics")]
        had(0);
        return Some(number);
    }
    let words = AlignedShapeWords::from_parts(&shape.1, &shape.2);
    shape_number_hashed_words(shape.0, &words, h)
}

/// The number of `shape` ([`Views::shape_words`]): from the thread's own list
/// where it is there, else from [`SHAPE_INDEX`], and under [`VIEWS`]' lock
/// only for a shape that has none yet.
fn shape_number(shape: &Shape) -> Option<u32> {
    let h = shape_hash(shape);
    shape_number_hashed(shape, h)
}

/// Inserts a shape whose hash `h` already missed both TLS and [`SHAPE_INDEX`]
/// (from [`shape_known`]) under [`VIEWS`]' lock without re-hashing or re-probing.
fn shape_insert_missed_words(unordered: bool, words: &AlignedShapeWords, h: u64) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    SHAPES_NUMBERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let at = h as usize & (SHAPE_NUMBERS_KEPT - 1);
    match VIEWS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .shape_words(unordered, *words, h)
    {
        Some(n) => {
            remember_shape_number(unordered, words, h, at, n);
            Some(n)
        }
        None => {
            remember_shape_number(unordered, words, h, at, SHAPE_REFUSED);
            None
        }
    }
}

fn shape_insert_missed(shape: &Shape, h: u64) -> Option<u32> {
    let words = AlignedShapeWords::from_parts(&shape.1, &shape.2);
    shape_insert_missed_words(shape.0, &words, h)
}

/// Checks whether `shape` already has a permanent shape number without allocating one.
#[inline]
fn shape_known(shape: &Shape, h: u64) -> Option<Option<u32>> {
    #[cfg(feature = "diagnostics")]
    let had = |by: usize| SHAPES_NUMBERED[by].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some(number) = hot_shape_lookup(h, shape) {
        #[cfg(feature = "diagnostics")]
        had(0);
        return Some(Some(number));
    }
    let words = AlignedShapeWords::from_parts(&shape.1, &shape.2);
    shape_known_slow_words(shape.0, &words, h)
}

#[inline(never)]
fn shape_known_slow_words(unordered: bool, words: &AlignedShapeWords, h: u64) -> Option<Option<u32>> {
    #[cfg(feature = "diagnostics")]
    let had = |by: usize| SHAPES_NUMBERED[by].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let at = h as usize & (SHAPE_NUMBERS_KEPT - 1);
    if let Some(cached) = SHAPE_NUMBERS.with_borrow(|kept| cached_shape_number(kept, at, h, unordered, words)) {
        #[cfg(feature = "diagnostics")]
        if cached.is_some() {
            had(0);
        }
        return Some(cached);
    }
    if let Ok(n) = shape_indexed_words(unordered, words, h) {
        #[cfg(feature = "diagnostics")]
        had(1);
        remember_shape_number(unordered, words, h, at, n);
        return Some(Some(n));
    }
    None
}

#[cold]
#[inline(never)]
fn named_words_cold(unordered: bool, words: &AlignedShapeWords, h: u64, address: u64, view: View) -> Option<[u32; 2]> {
    if !stage::per_frame(&view) || setnames::recurring(h) {
        return shape_insert_missed_words(unordered, words, h).map(|n| placed_words(n, address));
    }
    if let Some(name) = setnames::name(&view) {
        return Some(placed_words(setnames::FRAMED_SHAPE, name));
    }
    shape_insert_missed_words(unordered, words, h).map(|n| placed_words(n, address))
}

fn named_words(view: &View, shape: &Shape, address: u64) -> Option<[u32; 2]> {
    let h = shape_hash(shape);
    match shape_known(shape, h) {
        Some(Some(n)) => return Some(placed_words(n, address)),
        Some(None) => return None,
        None => {}
    }
    if !stage::per_frame(view) || setnames::recurring(h) {
        return shape_insert_missed(shape, h).map(|n| placed_words(n, address));
    }
    if let Some(name) = setnames::name(view) {
        return Some(placed_words(setnames::FRAMED_SHAPE, name));
    }
    shape_insert_missed(shape, h).map(|n| placed_words(n, address))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line of a diagnostics
/// build; the title's recording threads name tens of thousands a frame,
/// and a count all of them write is a line of memory they pass between
/// them).
#[cfg(feature = "diagnostics")]
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & PAYLOAD_HI_MASK) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
#[inline(always)]
pub(super) fn constant_range(i: u32, generation: u32) -> (u64, u32) {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    (payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// Decodes `(address, size)` directly from a descriptor record header
/// `(i, generation)` when `generation >> KIND_SHIFT == CONSTANT`, returning
/// `None` for any other record kind (`0`, `PLACED`, `MIP`) so callers fall
/// back cleanly to [`view_from_head`].
#[inline(always)]
pub(crate) fn constant_range_opt(i: u32, generation: u32) -> Option<(u64, u32)> {
    (generation >> KIND_SHIFT == CONSTANT).then(|| constant_range(i, generation))
}

fn constant_of(i: u32, generation: u32) -> View {
    let (addr, size) = constant_range(i, generation);
    View::Constant(addr, size)
}

/// Zeroes struct padding and unused union tail words in a placed view
/// description so uninitialized stack bytes from the title do not create
/// distinct [`Shape`] entries for identical views.
#[inline]
fn normalize_placed_desc(unordered: bool, desc: &[u32; 16]) -> [u32; 16] {
    let mut out = [0u32; 16];
    let used = if unordered {
        match desc[1] {
            1 => 9,  // Buffer (words 0..9; word 9 is tail padding)
            2 => 3,  // Texture1D
            3 => 5,  // Texture1DArray
            4 => 4,  // Texture2D
            5 => 6,  // Texture2DArray
            8 => 5,  // Texture3D
            _ => 10, // Unknown dimension: keep all 10 view words
        }
    } else {
        match desc[1] {
            1 => 9,  // Buffer (word 3 padding, words 4..9 fields, word 9 tail padding)
            2 => 7,  // Texture1D
            3 => 9,  // Texture1DArray (includes ResourceMinLODClamp at word 8)
            4 => 8,  // Texture2D
            5 => 10, // Texture2DArray
            6 => 4,  // Texture2DMS
            7 => 6,  // Texture2DMSArray
            8 => 7,  // Texture3D
            9 => 7,  // TextureCube
            10 => 9, // TextureCubeArray
            11 => 6, // RaytracingAccelerationStructure
            _ => 10, // Unknown dimension: keep all 10 view words
        }
    };
    out[..used].copy_from_slice(&desc[..used]);
    if !unordered {
        // Alignment padding between Shader4ComponentMapping (offset 8) and the 8-byte-aligned union (offset 16).
        out[3] = 0;
    }
    out[10] = desc[10];
    out[11] = desc[11];
    // Words 12..16 are console-only trailing fields never read by the host layer.
    out
}

/// Extracts a placed view's [`Shape`] and address from already-normalized
/// `resource` (`placed_desc_key`) and `desc` (`normalize_placed_desc`) arrays
/// without repeating normalization.
#[inline(always)]
fn shape_of_normalized(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let rest = [
        desc[0], desc[1], desc[2], desc[3], desc[4], desc[5], desc[6], desc[7], desc[8], desc[9],
    ];
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let resource = crate::resource::placed_desc_key(resource);
    let desc = normalize_placed_desc(unordered, desc);
    shape_of_normalized(unordered, &resource, &desc)
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

/// Whether the record words `i`, `generation` name a view via the `LARP_VIEW_SHAPES` ring.
pub(crate) fn is_ring_named(i: u32, generation: u32) -> bool {
    generation >> KIND_SHIFT == PLACED
        && (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32 == setnames::FRAMED_SHAPE
        && setnames::on()
}

/// Whether `(i, generation)` is an inline permanent key (inline constant, mip,
/// or non-ring placed view) whose `view_at` can never expire to `None`.
#[inline]
pub(crate) fn key_never_expires(i: u32, generation: u32) -> bool {
    match generation >> KIND_SHIFT {
        CONSTANT | MIP => true,
        PLACED => !is_ring_named(i, generation),
        _ => false,
    }
}

/// Returns the immutable normalized 24-word shape backing a non-ring `PLACED`
/// buffer SRV record, allowing `mirror_written_buffer_srv_slow_raw` to avoid
/// reloading guest `(rp, dp)` pointers on the cold slow path.
#[inline]
pub(super) fn placed_buffer_shape_words(i: u32, generation: u32) -> Option<&'static [u32; 24]> {
    if generation >> KIND_SHIFT != PLACED || is_ring_named(i, generation) {
        return None;
    }
    let payload = payload(i, generation);
    let (words, unordered) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize)?;
    (!unordered && words.0[0] == 1).then_some(&words.0)
}

/// Lock-free shape decode for non-ring `PLACED` buffer views (`resource[0] == 1`)
/// used by `HostHeap::make_from_with`'s `copy_run` buffer-null fast path without
/// constructing a 128-byte `View::Placed`.
#[inline]
pub(super) fn placed_buffer_shape(i: u32, generation: u32) -> Option<(bool, u64, &'static [u32; 14], &'static [u32; 10])> {
    if generation >> KIND_SHIFT != PLACED || is_ring_named(i, generation) {
        return None;
    }
    let payload = payload(i, generation);
    let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    let (words, unordered) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize)?;
    let (resource, rest) = words.split_parts();
    (resource[0] == 1).then_some((unordered, address, resource, rest))
}

/// The view of placed memory [`placed_words`] named, or of a mip handle
/// [`mip_words`] named.
fn placed_of(i: u32, generation: u32) -> Option<View> {
    let payload = payload(i, generation);
    let bits = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
    if is_ring_named(i, generation) {
        return setnames::view(bits);
    }
    let address = if generation >> KIND_SHIFT == MIP { crate::mips::from_record(bits) } else { bits };
    let (words, unordered) = shape_at((payload >> PLACED_ADDRESS_BITS) as usize)?;
    let (resource, rest) = words.split_parts();
    let desc = [
        rest[0],
        rest[1],
        rest[2],
        rest[3],
        rest[4],
        rest[5],
        rest[6],
        rest[7],
        rest[8],
        rest[9],
        address as u32,
        (address >> 32) as u32,
        0,
        0,
        0,
        0,
    ];
    Some(View::Placed(unordered, *resource, desc))
}

/// The record words that name the view of the mip handle `handle` with
/// shape number `shape`: the handle's [`crate::mips::RECORD_BITS`] bits
/// where a placed view has its address.
fn mip_words(shape: u32, handle: u64) -> [u32; 2] {
    const _: () = assert!(crate::mips::RECORD_BITS == PLACED_ADDRESS_BITS);
    kind_words(MIP, u64::from(shape) << PLACED_ADDRESS_BITS | crate::mips::to_record(handle))
}

/// How many table entries of views without a resource are kept
/// ([`Views::ownerless`]). Once the shapes of placed views are full (the
/// title makes far more of them than it has kinds of textures when their
/// padding is left as the stack held it: 4,194,304 after half an hour),
/// every placed view it writes becomes such an entry, some 15,000 a second.
/// Kept for the run they took 16.7 GB after 70 minutes and the frame time
/// doubled, which is the slowdown and the stuttering sound after long play.
/// A descriptor names the view it was written with for a frame or a few, so
/// the oldest of a million are long out of use. `LARP_OWNERLESS_VIEWS=<n>`
/// keeps `n` (0: all, as before).
fn ownerless_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_OWNERLESS_VIEWS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1 << 20)
    })
}

impl Views {
    /// The number of `(unordered, words)`, a new one if it is not there yet;
    /// `None` when the shapes are full (the view is then a table entry).
    fn shape_words(&mut self, unordered: bool, words: AlignedShapeWords, h: u64) -> Option<u32> {
        // (Another thread may have numbered it since the caller looked.)
        let place = match shape_indexed_words(unordered, &words, h) {
            Ok(n) => return Some(n),
            Err(place) => place,
        };
        if self.shapes >= bound::cap() {
            return None;
        }
        let at = self.shapes;
        let page = SHAPE_PAGES[at / SHAPE_PAGE]
            .get_or_init(|| (0..SHAPE_PAGE).map(|_| AlignedShape::new()).collect());
        page[at % SHAPE_PAGE].set_once(unordered, words);
        self.shapes += 1;
        SHAPE_INDEX[place].store(shape_tag(h) | (at as u32 + 1), std::sync::atomic::Ordering::Release);
        bound::shapes_reached(self.shapes);
        Some(at as u32)
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        self.entry_kept(view, ownerless_cap())
    }

    /// [`entry`](Self::entry), keeping at most `cap` entries of views
    /// without a resource (0: all). Placed views are managed by `LARP_CAP_GUARD`
    /// when enabled rather than blind FIFO eviction.
    fn entry_kept(&mut self, view: View, cap: usize) -> [u32; 2] {
        let guard = bound::guard();
        let placed_guarded = guard != bound::Guard::Off && matches!(view, View::Placed(..));
        let ownerless = !placed_guarded
            && view.resources() == [0, 0]
            && matches!(view, View::Constant(..) | View::Placed(..));
        let hash = view_hash(&view);
        let existing = self.index.get(hash, &view, &self.list);
        let fresh = existing.is_none();
        let words = self.entry_made(view, hash, existing, placed_guarded, guard);
        if !ownerless {
            return words;
        }
        let i = words[0] as usize;
        let bit = 1u64 << (i % 64);
        if !fresh {
            if cap != 0 {
                if self.asked_again.len() <= i / 64 {
                    self.asked_again.resize(i / 64 + 1, 0);
                }
                self.asked_again[i / 64] |= bit;
            }
            return words;
        }
        if let Some(word) = self.asked_again.get_mut(i / 64) {
            *word &= !bit;
        }
        // Make room before queueing the new entry so it is never the one passed over.
        while cap != 0 && self.ownerless.len() >= cap {
            let (i, generation) = self.ownerless.pop_front().expect("as long as cap");
            let (word, bit) = (i as usize / 64, 1u64 << (i % 64));
            let current = self.list.get(i).is_some_and(|(_, g)| g == generation);
            if current && self.asked_again.get(word).is_some_and(|bits| bits & bit != 0) {
                self.asked_again[word] &= !bit;
                self.ownerless.push_back((i, generation));
            } else {
                self.free_ownerless(i, generation);
            }
        }
        self.ownerless.push_back((words[0], words[1]));
        words
    }

    /// Frees entry `i` if it still holds the view it had at `generation`
    /// (it may have been freed and made again for another view since).
    /// A slot still naming that generation reads as no view. The host
    /// descriptor stays until the title writes the slot again: these are
    /// the oldest of a million, and a placed view is rewritten within a
    /// frame, so telling the heap pass to remake them would null a slot
    /// the title has not replaced yet.
    fn free_ownerless(&mut self, i: u32, generation: u32) {
        let hash = {
            let Some((view, current)) = self.list.get(i) else {
                return;
            };
            if current != generation {
                return;
            }
            let hash = view_hash(view);
            if self.index.get(hash, view, &self.list) != Some(i) {
                return;
            }
            hash
        };
        self.index.remove(hash, i);
        if self.list.remove(i) {
            self.index.maybe_shrink();
        }
    }

    fn entry_made(
        &mut self,
        view: View,
        hash: u64,
        existing: Option<u32>,
        placed_guarded: bool,
        guard: bound::Guard,
    ) -> [u32; 2] {
        let i = match existing {
            Some(i) => {
                if placed_guarded {
                    self.placed_used(i, guard);
                }
                i
            }
            None => {
                let resources = view.resources();
                let (i, _) = if placed_guarded {
                    match self.placed_free.pop_front() {
                        Some(i) => self.list.reuse_held(i, view),
                        None => self.list.add(view),
                    }
                } else {
                    self.list.add(view)
                };
                for r in resources.into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(hash, i, &self.list);
                if placed_guarded {
                    self.placed_made(i);
                }
                i
            }
        };
        let words = [i, self.list.generation(i).expect("live view entry")];
        if placed_guarded {
            self.bound_placed(guard);
        }
        words
    }

    fn placed_made(&mut self, i: u32) {
        bound::note_placed_active();
        let generation = self.list.generation(i).expect("live placed entry");
        if self.used.len() < self.list.len() {
            self.used.resize(self.list.len(), 0);
        }
        if self.made.len() < self.list.len() {
            self.made.resize(self.list.len(), 0);
        }
        let now = crate::frame::current() + 1;
        self.used[i as usize] = now;
        self.made[i as usize] = now;
        self.placed_queue.push_back((i, generation));
        self.placed_live += 1;
    }

    fn placed_used(&mut self, i: u32, guard: bound::Guard) {
        if let Some(used) = self.used.get_mut(i as usize) {
            *used = crate::frame::current() + 1;
        }
        if guard == bound::Guard::Verify
            && let Some(generation) = self.list.generation(i)
            && bound::marked(i).0 == generation
        {
            bound::mark(i, 0);
            self.placed_queue.push_back((i, generation));
            self.placed_live += 1;
        }
    }

    fn grave_view(&mut self, i: u32, generation: u32) -> Option<View> {
        let key = u64::from(generation) << 32 | u64::from(i);
        if let Some(view) = self.pinned.as_ref().and_then(|p| p.get(&key)) {
            return Some(view.clone());
        }
        let seq = *self.grave_index.as_ref()?.get(&key)?;
        let (gi, gg, _, view) = self.grave.get(seq.checked_sub(self.grave_base)? as usize)?;
        if *gi != i || *gg != generation {
            return None;
        }
        let view = view.clone();
        self.pinned.get_or_insert_with(Default::default).insert(key, view.clone());
        bound::add(bound::C::GravePinned);
        Some(view)
    }

    fn bury(&mut self, i: u32, generation: u32, view: View, now: u64) {
        let index = self.grave_index.get_or_insert_with(Default::default);
        let seq = self.grave_base + self.grave.len() as u64;
        self.grave.push_back((i, generation, now, view));
        index.insert(u64::from(generation) << 32 | u64::from(i), seq);
        while self.grave.len() > bound::GRAVE_MIN {
            let Some(&(oi, og, at, _)) = self.grave.front() else {
                break;
            };
            if at + bound::GRAVE_FRAMES > now && self.grave.len() <= bound::GRAVE {
                break;
            }
            let key = u64::from(og) << 32 | u64::from(oi);
            if index.get(&key) == Some(&self.grave_base) {
                index.remove(&key);
            }
            self.grave.pop_front();
            self.grave_base += 1;
            bound::add(bound::C::GraveLeft);
        }
    }

    fn bound_placed(&mut self, guard: bound::Guard) {
        let now = crate::frame::current() + 1;
        let mut looked = 0;
        while self.placed_live > bound::BOUND && looked < 16 {
            let Some((i, generation)) = self.placed_queue.pop_front() else {
                break;
            };
            looked += 1;
            let Some((view, current)) = self.list.get(i) else {
                continue;
            };
            if current != generation || !matches!(view, View::Placed(..)) {
                continue;
            }
            let last = self
                .used
                .get(i as usize)
                .copied()
                .unwrap_or(0)
                .max(stage::entry_used(i))
                .max(bound::last_bind(i));
            let made = self.made.get(i as usize).copied().unwrap_or(0);
            if made != 0 && last > made + bound::SPAN {
                self.placed_live -= 1;
                self.placed_kept += 1;
                bound::add(bound::C::BoundLongLived);
                continue;
            }
            if last + bound::AGE > now {
                self.placed_queue.push_back((i, generation));
                bound::add(bound::C::BoundKept);
                continue;
            }
            self.placed_live -= 1;
            bound::mark(i, generation);
            bound::add(bound::C::BoundEnded);
            if guard != bound::Guard::On {
                continue;
            }
            let view = view.clone();
            let hash = view_hash(&view);
            self.index.remove(hash, i);
            self.bury(i, generation, view, now);
            self.list.remove_held(i);
            self.placed_free.push_back(i);
            let mut ended = ENDED.lock().unwrap_or_else(|e| e.into_inner());
            if ended.len() == ENDED_LOG {
                ended.pop_front();
            }
            ended.push_back((ENDED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1, i));
            drop(ended);
            stage::forgot(i, generation);
        }
    }
}

/// Record words for an already-extracted placed buffer SRV `(words24, address)`:
/// checks the 64B-aligned TLS `HOT_SHAPES` cache with zero `Shape` construction
/// and zero misaligned loads on the ~95%+ hot hit path.
#[inline(always)]
fn words_for_placed_buffer_srv_aligned(
    words24: &AlignedShapeWords,
    address: u64,
) -> [u32; 2] {
    let h = shape_hash_words(false, words24);
    if address >> PLACED_ADDRESS_BITS == 0
        && let Some(n) = hot_shape_lookup_aligned(h, false, words24)
    {
        #[cfg(feature = "diagnostics")]
        {
            SHAPES_NUMBERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return placed_words(n, address);
    }
    words_for_placed_buffer_srv_miss(words24, h, address)
}

#[cold]
#[inline(never)]
fn words_for_placed_buffer_srv_miss(
    words24: &AlignedShapeWords,
    h: u64,
    address: u64,
) -> [u32; 2] {
    if address >> PLACED_ADDRESS_BITS == 0 {
        if setnames::on() {
            match shape_known_slow_words(false, words24, h) {
                Some(Some(n)) => {
                    #[cfg(feature = "diagnostics")]
                    NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return placed_words(n, address);
                }
                Some(None) => {}
                None => {
                    let view = placed_srv_view_from_words(&words24.0, address);
                    if let Some(words) = named_words_cold(false, words24, h, address, view) {
                        #[cfg(feature = "diagnostics")]
                        NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return words;
                    }
                }
            }
        } else if let Some(n) = shape_number_hashed_words(false, words24, h) {
            #[cfg(feature = "diagnostics")]
            NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return placed_words(n, address);
        }
    }
    VIEWS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .entry(placed_srv_view_from_words(&words24.0, address))
}

/// Record words for an already-normalized placed view (skipping duplicate
/// `placed_desc_key` / `normalize_placed_desc` and avoiding `View` cloning on
/// the 99.99%+ inline-record path).
fn words_for_placed(view: &View, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> [u32; 2] {
    let (shape, address) = shape_of_normalized(unordered, resource, desc);
    if resource[0] != 1
        && crate::mips::is_handle(address)
        && let Some(shape) = shape_number(&shape)
    {
        return mip_words(shape, address);
    }
    if setnames::on()
        && address >> PLACED_ADDRESS_BITS == 0
        && resource[0] == 1
        && let Some(words) = named_words(view, &shape, address)
    {
        #[cfg(feature = "diagnostics")]
        NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return words;
    }
    if address >> PLACED_ADDRESS_BITS == 0
        && let Some(shape) = shape_number(&shape)
    {
        #[cfg(feature = "diagnostics")]
        NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return placed_words(shape, address);
    }
    VIEWS.write().unwrap_or_else(|e| e.into_inner()).entry(view.clone())
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: &View) -> [u32; 2] {
    match view {
        View::Constant(address, size) => {
            if let Some(words) = constant_words(*address, *size) {
                #[cfg(feature = "diagnostics")]
                NAMED_WHOLE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return words;
            }
        }
        View::Placed(unordered, resource, desc) => {
            let (shape, address) = shape_of(*unordered, resource, desc);
            if crate::mips::is_handle(address)
                && let Some(shape) = shape_number(&shape)
            {
                return mip_words(shape, address);
            }
            if setnames::on()
                && address >> PLACED_ADDRESS_BITS == 0
                && resource[0] == 1
                && let Some(words) = named_words(view, &shape, address)
            {
                #[cfg(feature = "diagnostics")]
                NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return words;
            }
            if address >> PLACED_ADDRESS_BITS == 0
                && let Some(shape) = shape_number(&shape)
            {
                #[cfg(feature = "diagnostics")]
                NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return placed_words(shape, address);
            }
        }
        _ => {}
    }
    VIEWS.write().unwrap_or_else(|e| e.into_inner()).entry(view.clone())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: table entries and compact hash-index nodes, plus rare collision slices;
/// the shapes and their index pages); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(feature = "diagnostics")]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    debug_assert_eq!(
        views.index.len(),
        views.list.len() - views.list.free_len() - views.placed_free.len()
    );
    let shape = size_of::<AlignedShape>() as u64;
    let (constants, placed) = views.list.count_kinds();
    [
        views.list.len() as u64,
        (views.list.free_len() + views.placed_free.len()) as u64,
        views.list.bytes()
            + views.index.memory_bytes()
            + views.shapes.next_multiple_of(SHAPE_PAGE) as u64 * shape
            // (The index: a page for each shape until all its pages are touched.)
            + (views.shapes as u64 * 4096).min(SHAPES as u64 * 8),
        constants,
        placed,
        views.shapes as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
/// A texture the title fills gets its copy for them when it has both a
/// statement of the title's and a slot here, whichever comes second: at the
/// view's write if the statement stands (`host::HostHeap::mirror_by`), at
/// the statement if slots wait (`crate::texevents` `feed`). With no
/// statement its slots stay null, which read the zeros its copy would hold.
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static WAITING_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Textures given their host copy since [`make_waiting`] last ran.
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static HAS_MADE_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Textures the title fills and has stated written whose view a slot made
/// inside a submission's drain was found to hold, with no host copy
/// ([`stated_late`]): the next submission makes their copies.
static STATED_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static HAS_STATED_LATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A slot made inside a submission's drain holds a view of `resource`, a
/// texture the title fills and has stated written, which has no host copy.
/// Made there, the copy's fill (`crate::texevents` `object_made`) would be
/// sent with the next submission, behind the lists this one sends: the slot
/// waits ([`wait_for`]) and the next submission makes the copy, then the
/// slot, then sends the fill ([`make_waiting`], `Host::object_send`).
/// So does a slot whose write found no statement and whose texture was
/// stated written before the slot was waiting: that statement found no slot
/// (`host::HostHeap::mirror_by`).
pub(crate) fn stated_late(resource: usize) {
    let added = {
        let mut g = STATED_LATE.lock().unwrap_or_else(|e| e.into_inner());
        if g.contains(&resource) {
            false
        } else {
            g.push(resource);
            HAS_STATED_LATE.store(true, std::sync::atomic::Ordering::Release);
            true
        }
    };
    if added {
        crate::texevents::preload_stated_copy(resource);
    }
}

/// Whether slots wait for the host copy of texture `resource` ([`WAITING`]).
pub(crate) fn waits(resource: usize) -> bool {
    if WAITING_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return false;
    }
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).get(&resource).is_some_and(|slots| !slots.is_empty())
}

/// Diagnostics, since the start: what the title's statements made.
/// Slots made at
/// the write of a shader view the title placed at an object's memory, and
/// those of them the host made no view for; host copies of textures the
/// title fills made at a view's write because the title had stated them
/// written, and such views found by a slot made inside a drain (left to
/// the next submission); host copies made at a statement because slots
/// waited for them.
#[cfg(feature = "diagnostics")]
pub(crate) static MAKINGS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const PLACED_AT_WRITE_NULL: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_WRITE: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_LEFT_BY_DRAIN: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const COPY_AT_STATEMENT: usize = 4;

/// The report's line of [`MAKINGS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn makings_line() {
    let [placed, null, write, drain, statement] = MAKINGS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    tracing::debug!(
        "texture views made at the title's statements since the start: {placed} slots made at the write of a view \
         placed at an object's memory ({null} of them null: the host made no view); host copies of textures the \
         title fills made because the title had stated them written: {write} at a view's write ({drain} more found \
         by a slot made inside a drain and left to the next submission), {statement} at the statement for slots \
         that waited"
    );
}

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
///
/// Uses a `SeqCst` fence paired with [`wait_for`] so `texture_made` skips
/// `MADE_LATE` completely whenever no descriptor slots are waiting.
pub(crate) fn texture_made(resource: usize) {
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if WAITING_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return;
    }
    let mut g = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
    g.push(resource);
    HAS_MADE_LATE.store(true, std::sync::atomic::Ordering::Release);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        let many = slots.len() > MOST;
        WAITING_LEN.store(waiting.len(), std::sync::atomic::Ordering::Release);
        many
    };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
pub(crate) fn make_waiting() {
    // The copies a drain left to this submission ([`stated_late`]), first:
    // each making notes its texture made, for the slots below.
    if HAS_STATED_LATE.load(std::sync::atomic::Ordering::Acquire) {
        let stated = {
            let mut g = STATED_LATE.lock().unwrap_or_else(|e| e.into_inner());
            HAS_STATED_LATE.store(false, std::sync::atomic::Ordering::Release);
            std::mem::take(&mut *g)
        };
        for resource in stated {
            crate::resource::host_copy_stated(resource as This);
        }
    }
    if !HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let made = {
        let mut g = MADE_LATE.lock().unwrap_or_else(|e| e.into_inner());
        // Re-check `WAITING_LEN` under `MADE_LATE` so a concurrent `wait_for` +
        // `texture_made` can never be cleared while waiting slots exist.
        if WAITING_LEN.load(std::sync::atomic::Ordering::Acquire) == 0 {
            HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
            g.clear();
            return;
        }
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *g)
    };
    let mut drained = Vec::new();
    {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        for resource in made {
            if waiting.is_empty() {
                break;
            }
            if let Some(handles) = waiting.remove(&resource) {
                drained.push((resource, handles));
            }
        }
        WAITING_LEN.store(waiting.len(), std::sync::atomic::Ordering::Release);
    }
    let mut to_mirror: Vec<(&'static host::HostHeap, u32, u64)> = Vec::new();
    for (resource, handles) in drained {
        for handle in handles {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                to_mirror.push((host, index, handle));
            }
        }
    }
    // `make_waiting` handles only `View::Shader` / `View::Unordered` (which
    // `texevents::takes` rejects), so invoke `host.mirror(..., true)` directly
    // with batched retirement (`>= 8`) and parallel dispatch (`>= 128`) rather
    // than paying `mirror_batch`'s Step-0 claim/fallback round-trip.
    if to_mirror.len() >= 128 {
        fn mirror_waiting_ref(&(host, index, handle): &(&'static host::HostHeap, u32, u64)) {
            host.mirror(index, handle, true);
        }
        crate::host::run_parallel_slice_cfg(&to_mirror, 128, 64, mirror_waiting_ref);
    } else if !to_mirror.is_empty() {
        let _retire_batch = (to_mirror.len() >= 8).then(host::batch_retire_guard);
        for (host, index, handle) in to_mirror {
            host.mirror(index, handle, true);
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(&view);
    let carried = (!matches!(view, View::Sampler(_) | View::ConsoleSampler(_)))
        .then(|| stage::carry_kept_view(i, generation));
    write_words(handle, i, generation, carried);
    if let Some((heap, index)) = shader_slot(handle) {
        if view.is_buffer()
            && let Some(Some(host)) = heap.host.get()
        {
            host.mirror_written_buffer(index, handle, i, generation, &view, false, false);
            return;
        }
        mirror_slot(heap, index, handle, host::By::Write);
    }
}

/// Writes the record words of view entry `i` of `generation` at `handle`
/// (not 0); in a view's slot (32 bytes) with the five words `carried`
/// after them ([`Record::carried`]).
fn write_words(handle: u64, i: u32, generation: u32, carried: Option<[u32; 5]>) {
    let _writing = writing(handle);
    write_words_unstriped(handle, i, generation, carried);
}

/// Writes a record directly into a descriptor slot proven outside `SHADER_HEAPS`
/// (`shader_slot(handle).is_none()`), avoiding `writing()`'s striped seqlock atomics.
#[inline(always)]
fn write_words_unstriped(handle: u64, i: u32, generation: u32, carried: Option<[u32; 5]>) {
    match carried {
        Some([a, b, c, d, e]) => {
            #[cfg(target_endian = "little")]
            if (handle & 7) == 0 {
                let p = handle as *mut u64;
                // SAFETY: `handle` is 8-byte aligned and points to a 32-byte view descriptor slot.
                // `write_volatile` emits 4 aligned 8-byte stores instead of allowing LLVM to widen
                // them into an unaligned 32-byte `vmovdqu` store.
                unsafe {
                    p.write_volatile(u64::from(VIEW_TAG) | (u64::from(i) << 32));
                    p.add(1).write_volatile(u64::from(generation) | (u64::from(a) << 32));
                    p.add(2).write_volatile(u64::from(b) | (u64::from(c) << 32));
                    p.add(3).write_volatile(u64::from(d) | (u64::from(e) << 32));
                }
                return;
            }
            // SAFETY: the handle is a view's descriptor slot, 32 bytes.
            unsafe { (handle as *mut [u32; 8]).write_unaligned([VIEW_TAG, i, generation, a, b, c, d, e]) };
        }
        None => {
            #[cfg(target_endian = "little")]
            if (handle & 7) == 0 {
                let p = handle as *mut u64;
                // SAFETY: `handle` is 8-byte aligned and points to a descriptor slot, at least 16 bytes.
                unsafe {
                    p.write_volatile(u64::from(VIEW_TAG) | (u64::from(i) << 32));
                    p.add(1).cast::<u32>().write_volatile(generation);
                }
                return;
            }
            // SAFETY: the handle is a descriptor slot, at least 16 bytes.
            unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
        }
    }
}

/// A slot's record is read by threads other than the one that writes it:
/// the title writes records on its threads (view creation, descriptor
/// copies) while recording threads make host slots from them at binds and
/// the submitting thread at its drain ([`read_record`]). A record is
/// several words, and a read that met a write half done would take the
/// index of one record with the generation of another: a lookup that
/// misses, or names another view.
///
/// So every write of a record the layer makes is counted in a stripe of
/// record addresses ([`writing`]): the low 16 bits ([`STRIPE_WRITERS`])
/// count the writes under way, bit 16 ([`STRIPE_PARKED`]) asks the last
/// writer to wake parked readers, and the bits above ([`STRIPE_DONE`])
/// count the writes done. A reader reads the stripe's word, the record,
/// and the word again, and keeps what it read only if no write was under
/// way and none finished meanwhile; else it retries, parking in
/// `WaitOnAddress` after 32 spins unless `LARP_DESCRIPTOR_PARK=0` keeps
/// spin-only waiting (`W11C++-2`, adapted from `60-vodka-rdna` `bdc8f82` `#204`,
/// `xoykor`, GPL-3.0-or-later). The uncontended reader pays two loads and
/// takes no lock; writers in a stripe count with no lock either. The 4096
/// stripes (512 KiB, one 128-byte cache line each) are indexed by an XOR
/// hash of the 32-byte slot number so slots at power-of-two strides or
/// equal offsets in different heaps do not systematically collide.
///
/// The title's own stores into records are not counted: the pool's push
/// of a freed slot (`crate::slotfree`) stores one word, the free list's
/// link, over the tag, and the transient tables' fill
/// (`descriptor_table_fill`) copies each record as one 32-byte store. A
/// reader reads a record's first 16 bytes, which hold the tag, index and
/// generation, as one aligned 16-byte load ([`read_words`]), which the
/// processors with AVX the title needs carry out whole; against those
/// stores it reads the record before or after, never a mix.
#[repr(align(128))]
struct Stripe(std::sync::atomic::AtomicU64);
const STRIPES: usize = 4096;
static STRIPE: [Stripe; STRIPES] = [const { Stripe(std::sync::atomic::AtomicU64::new(0)) }; STRIPES];
/// Low 16 bits count active writers; bit 16 asks the last writer to wake all
/// parked readers; bits above advance on each completed write.
const STRIPE_PARKED: u64 = 1 << 16;
const STRIPE_WRITERS: u64 = STRIPE_PARKED - 1;
const STRIPE_DONE: u64 = STRIPE_PARKED << 1;

/// The stripe of the record at `handle`: by its 32-byte slot, folded with
/// higher address bits so equal offsets across heaps or 2 KiB strides do not
/// systematically collide.
#[inline(always)]
fn stripe(handle: u64) -> &'static std::sync::atomic::AtomicU64 {
    let slot = (handle >> 5) as usize;
    &STRIPE[(slot ^ (slot >> 12) ^ (slot >> 24)) % STRIPES].0
}

#[inline(always)]
pub(super) fn prefetch_stripe(handle: u64) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint; `stripe(handle)` is static.
    unsafe {
        std::arch::x86_64::_mm_prefetch(
            std::ptr::from_ref(stripe(handle)).cast::<i8>(),
            std::arch::x86_64::_MM_HINT_T0,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = handle;
}

/// A write of the record at a handle under way ([`writing`]).
pub(crate) struct Writing(&'static std::sync::atomic::AtomicU64);

impl Drop for Writing {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        // The record's words are stored before the write counts done.
        let old = self.0.fetch_add(STRIPE_DONE - 1, Ordering::Release);
        if old & (STRIPE_PARKED | STRIPE_WRITERS) == (STRIPE_PARKED | 1) {
            self.0.fetch_and(!STRIPE_PARKED, Ordering::Release);
            crate::fence::wake_address(self.0.as_ptr().cast());
        }
    }
}

/// The layer is about to write the record at `handle` (its stores follow,
/// and end when the guard goes): readers of the stripe read again until it
/// is done ([`Stripe`]). Holds no lock; nothing is to be waited for while
/// a guard is held.
pub(crate) fn writing(handle: u64) -> Writing {
    use std::sync::atomic::{Ordering, fence};
    let stripe = stripe(handle);
    stripe.fetch_add(1, Ordering::Relaxed);
    // The count is seen before any of the record's words.
    fence(Ordering::Release);
    Writing(stripe)
}

/// Parks a contending reader in `WaitOnAddress` until the stripe word changes
/// (or 1 ms safety timeout). Registers `STRIPE_PARKED` only against the exact
/// observed state so a writer finishing beforehand cancels parking without
/// stranding any waiter.
#[cold]
fn wait_for_writer(stripe: &std::sync::atomic::AtomicU64, observed: u64) {
    use std::sync::atomic::Ordering;
    let expected = observed | STRIPE_PARKED;
    if expected != observed
        && stripe
            .compare_exchange(observed, expected, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    // SAFETY: aligned live u64 values for the duration of the wait.
    unsafe {
        crate::fence::wait_on_address(
            stripe.as_ptr().cast(),
            std::ptr::from_ref(&expected).cast(),
            8,
            1,
        );
    }
}

/// The first `N` words of the record at `handle` (3: tag, index,
/// generation; 8: a view's whole record), never parts of two writes
/// ([`Stripe`]).
#[inline(always)]
pub(crate) fn read_record<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(test)]
    use read_tests::read_words;
    use std::sync::atomic::Ordering;
    let stripe = stripe(handle);
    let before = stripe.load(Ordering::Acquire);
    if before & STRIPE_WRITERS == 0 {
        let words = read_words::<N>(handle);
        // The words are read before the stripe is read again. On x86-64 TSO,
        // loads are hardware-ordered so a compiler fence suffices; other
        // architectures emit an Acquire fence.
        #[cfg(target_arch = "x86_64")]
        std::sync::atomic::compiler_fence(Ordering::Acquire);
        #[cfg(not(target_arch = "x86_64"))]
        std::sync::atomic::fence(Ordering::Acquire);
        if stripe.load(Ordering::Relaxed) == before {
            return words;
        }
    }
    read_record_slow::<N>(handle, stripe)
}

#[cold]
#[inline(never)]
fn read_record_slow<const N: usize>(handle: u64, stripe: &std::sync::atomic::AtomicU64) -> [u32; N] {
    #[cfg(test)]
    use read_tests::{park, read_words, spin_loop};
    #[cfg(not(test))]
    use std::hint::spin_loop;
    use std::sync::atomic::Ordering;
    let mut spins = 0u32;
    loop {
        let before = stripe.load(Ordering::Acquire);
        if before & STRIPE_WRITERS == 0 {
            let words = read_words::<N>(handle);
            #[cfg(target_arch = "x86_64")]
            std::sync::atomic::compiler_fence(Ordering::Acquire);
            #[cfg(not(target_arch = "x86_64"))]
            std::sync::atomic::fence(Ordering::Acquire);
            if stripe.load(Ordering::Relaxed) == before {
                #[cfg(feature = "diagnostics")]
                RECORDS[READS_RETRIED].fetch_add(1, Ordering::Relaxed);
                return words;
            }
        } else if spins >= 32 {
            #[cfg(test)]
            park(stripe, before);
            #[cfg(not(test))]
            wait_for_writer(stripe, before);
            spins = 0;
        }
        spins += 1;
        spin_loop();
    }
}

/// One-shot Stage 0 bitmask confirming which alignment paths execute in
/// production for `load_placed_buffer_srv_lanes` and `read_words`, with zero
/// per-call atomic RMWs or TLS traffic on non-diagnostic builds.
static DESC_ALIGN_SEEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
const ALIGN_SEEN_SRV_8: u8 = 1 << 0;
const ALIGN_SEEN_SRV_4: u8 = 1 << 1;
const ALIGN_SEEN_SRV_UNALIGN: u8 = 1 << 2;
const ALIGN_SEEN_RW_16: u8 = 1 << 3;
const ALIGN_SEEN_RW_8: u8 = 1 << 4;
const ALIGN_SEEN_RW_4: u8 = 1 << 5;
const ALIGN_SEEN_RW_UNALIGN: u8 = 1 << 6;

#[cfg(feature = "diagnostics")]
static DESC_ALIGN_COUNTS: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];

#[cold]
#[inline(never)]
fn note_desc_align_seen_cold(bit: u8) {
    let prev = DESC_ALIGN_SEEN.fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
    if prev & bit == 0 {
        let path = match bit {
            ALIGN_SEEN_SRV_8 => "srv_align8",
            ALIGN_SEEN_SRV_4 => "srv_align4",
            ALIGN_SEEN_SRV_UNALIGN => "srv_unaligned",
            ALIGN_SEEN_RW_16 => "rw_align16",
            ALIGN_SEEN_RW_8 => "rw_align8",
            ALIGN_SEEN_RW_4 => "rw_align4",
            ALIGN_SEEN_RW_UNALIGN => "rw_unaligned",
            _ => "unknown",
        };
        tracing::info!(
            path,
            mask = prev | bit,
            "views: descriptor aligned load path active (DESC_ALIGN_SEEN)"
        );
    }
}

#[inline(always)]
fn note_desc_align_seen(bit: u8) {
    #[cfg(feature = "diagnostics")]
    DESC_ALIGN_COUNTS[bit.trailing_zeros() as usize]
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if DESC_ALIGN_SEEN.load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
        note_desc_align_seen_cold(bit);
    }
}

#[cold]
#[inline(never)]
fn read_words_unaligned<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(feature = "diagnostics")]
    DESC_ALIGN_COUNTS[ALIGN_SEEN_RW_UNALIGN.trailing_zeros() as usize]
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    note_desc_align_seen_cold(ALIGN_SEEN_RW_UNALIGN);
    // SAFETY: the handle is a descriptor slot the title passes back.
    unsafe { (handle as *const [u32; N]).read_unaligned() }
}

/// The first `N` words at `handle`: at a 16-byte boundary (a slot of the
/// title's heaps) by 16-byte loads, each one access; otherwise by exact-width
/// naturally aligned 8-byte/4-byte volatile loads so Zen 4 never executes
/// 64-byte cache-line-splitting or 4 KiB page-splitting loads.
#[inline]
pub(super) fn read_words<const N: usize>(handle: u64) -> [u32; N] {
    #[cfg(target_arch = "x86_64")]
    if handle & 15 == 0 {
        note_desc_align_seen(ALIGN_SEEN_RW_16);
        if N == 8 {
            // Fast path for full 32-byte view records: two aligned 16-byte volatile
            // loads without zero-init or chunk loop (VODKA `8d16ed3`).
            let p = handle as *const core::arch::x86_64::__m128i;
            // SAFETY: 32-byte descriptor slot, 16-byte aligned; volatile ensures
            // each 16-byte half is loaded whole; `N == 8` means `[u32; N]` is 32 bytes.
            let pair = unsafe { [p.read_volatile(), p.add(1).read_volatile()] };
            return unsafe { std::mem::transmute_copy::<[core::arch::x86_64::__m128i; 2], [u32; N]>(&pair) };
        }
        if N == 3 {
            // Fast path for 12-byte header reads `(tag, i, generation)`.
            // SAFETY: slot is 16-byte aligned and at least 16 bytes; volatile loads all 16 bytes atomically.
            let four: [u32; 4] = unsafe {
                std::mem::transmute((handle as *const core::arch::x86_64::__m128i).read_volatile())
            };
            let three = [four[0], four[1], four[2]];
            // SAFETY: `N == 3`.
            return unsafe { std::mem::transmute_copy::<[u32; 3], [u32; N]>(&three) };
        }
        let mut words = [0; N];
        for (k, part) in words.chunks_mut(4).enumerate() {
            // SAFETY: inside the slot (16 bytes at least, 32 for a view's
            // whole record), aligned; volatile, so one load of the 16 bytes.
            let four: [u32; 4] = unsafe {
                std::mem::transmute(((handle + 16 * k as u64) as *const core::arch::x86_64::__m128i).read_volatile())
            };
            part.copy_from_slice(&four[..part.len()]);
        }
        return words;
    }
    #[cfg(target_endian = "little")]
    if handle & 7 == 0 {
        note_desc_align_seen(ALIGN_SEEN_RW_8);
        let p = handle as *const u64;
        // SAFETY: `handle` is 8-byte aligned and points to `N` readable `u32` words;
        // volatile exact-width loads prevent LLVM from widening into cache-line-splitting 16B loads.
        unsafe {
            if N == 8 {
                let quads = [
                    p.read_volatile(),
                    p.add(1).read_volatile(),
                    p.add(2).read_volatile(),
                    p.add(3).read_volatile(),
                ];
                return std::mem::transmute_copy::<[u64; 4], [u32; N]>(&quads);
            }
            if N == 3 {
                let lo = p.read_volatile();
                let w2 = p.add(1).cast::<u32>().read_volatile();
                let three = [lo as u32, (lo >> 32) as u32, w2];
                return std::mem::transmute_copy::<[u32; 3], [u32; N]>(&three);
            }
            let mut words = [0u32; N];
            let pairs = N / 2;
            for k in 0..pairs {
                let q = p.add(k).read_volatile();
                words[k * 2] = q as u32;
                words[k * 2 + 1] = (q >> 32) as u32;
            }
            if N & 1 != 0 {
                words[N - 1] = p.add(pairs).cast::<u32>().read_volatile();
            }
            return words;
        }
    }
    if handle & 3 == 0 {
        note_desc_align_seen(ALIGN_SEEN_RW_4);
        let p = handle as *const u32;
        // SAFETY: `handle` is 4-byte aligned and points to `N` readable `u32` words;
        // volatile exact-width 4B loads can never cross a 64B cache line or 4 KiB page.
        unsafe {
            if N == 3 {
                let three = [p.read_volatile(), p.add(1).read_volatile(), p.add(2).read_volatile()];
                return std::mem::transmute_copy::<[u32; 3], [u32; N]>(&three);
            }
            if N == 8 {
                let eight = [
                    p.read_volatile(),
                    p.add(1).read_volatile(),
                    p.add(2).read_volatile(),
                    p.add(3).read_volatile(),
                    p.add(4).read_volatile(),
                    p.add(5).read_volatile(),
                    p.add(6).read_volatile(),
                    p.add(7).read_volatile(),
                ];
                return std::mem::transmute_copy::<[u32; 8], [u32; N]>(&eight);
            }
            return std::array::from_fn(|k| p.add(k).read_volatile());
        }
    }
    read_words_unaligned::<N>(handle)
}

/// Diagnostics, per frame: record reads that read again for a write of the
/// layer's under way in their stripe ([`read_record`]); records of texture
/// events written ([`event_record`]), and of them those that waited for a
/// making of their slot; ends of a linger refused at the null because the
/// slot was held, shown or made again since (`host::HostHeap::unmake_shown`);
/// slots made again whatever their record ([`remake`]), and of them those
/// kept on what they showed (`host::HostHeap::remake`).
#[cfg(feature = "diagnostics")]
pub(crate) static RECORDS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
#[cfg(feature = "diagnostics")]
pub(crate) const READS_RETRIED: usize = 0;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES: usize = 1;
#[cfg(feature = "diagnostics")]
pub(crate) const EVENT_WRITES_WAITED: usize = 2;
#[cfg(feature = "diagnostics")]
pub(crate) const LINGER_REFUSED: usize = 3;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE: usize = 4;
#[cfg(feature = "diagnostics")]
pub(crate) const REMADE_KEPT: usize = 5;

/// The report's line of [`RECORDS`] (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) fn records_line(frames: f64) {
    let [retried, events, waited, refused, remade, kept] =
        RECORDS.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "  view records per frame: {retried:.2} reads read again for a write under way; {events:.1} written by \
         texture events, {waited:.2} of them after a making of their slot; {refused:.2} ends of a linger refused at \
         the null (the slot held, shown or made again since); {remade:.1} slots made again whatever their record, \
         {kept:.2} of them kept on what they showed"
    );
    let [srv8, srv4, srv_u, rw16, rw8, rw4, rw_u] =
        DESC_ALIGN_COUNTS.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if srv8 + srv4 + srv_u + rw16 + rw8 + rw4 + rw_u > 0.0 {
        tracing::debug!(
            "  descriptor align paths per frame: srv8={srv8:.1} srv4={srv4:.1} srv_unaligned={srv_u:.2} \
             rw16={rw16:.1} rw8={rw8:.1} rw4={rw4:.1} rw_unaligned={rw_u:.2}"
        );
    }
}

/// Table entries whose view a release ended ([`forget`]): the last
/// [`ENDED_LOG`] of them as (count after it, entry), and in [`ENDED_COUNT`]
/// how many there were. For what keeps, from one frame to the next, what a
/// slot's view reads without a draw naming the slot (`crate::draw`'s pass
/// over the buffer views shaders pick by index): it hears of a release
/// here. A table's entry hears of it at once (`stage::forgot`).
static ENDED: std::sync::Mutex<std::collections::VecDeque<(u64, u32)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static ENDED_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Entries [`ENDED`] keeps before trimming already-consumed entries; grows
/// dynamically up to [`ENDED_LOG_CAP`] while unread by `heap_pass` so
/// streaming bursts never trigger an 85k-slot `all=true` rescan.
const ENDED_LOG: usize = 1 << 18;
const ENDED_LOG_CAP: usize = 1 << 20;
static ENDED_CONSUMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many table entries releases have ended so far. A record read after
/// this count names a view a later release ends only with a later count.
pub(crate) fn ended_count() -> u64 {
    ENDED_COUNT.load(std::sync::atomic::Ordering::SeqCst)
}

/// The table entries whose views releases ended with counts in
/// `(after, upto]`; `None` if the log no longer has them all.
pub(crate) fn ended_in(after: u64, upto: u64) -> Option<Vec<u32>> {
    if upto <= after {
        ENDED_CONSUMED.fetch_max(upto, std::sync::atomic::Ordering::Relaxed);
        return Some(Vec::new());
    }
    let log = ENDED.lock().unwrap_or_else(|e| e.into_inner());
    ENDED_CONSUMED.fetch_max(upto, std::sync::atomic::Ordering::Relaxed);
    if log.front().is_none_or(|e| e.0 > after + 1) {
        return None;
    }
    Some(log.iter().rev().skip_while(|e| e.0 > upto).take_while(|e| e.0 > after).map(|e| e.1).collect())
}

/// The table entry named by the same record snapshot as the view (`W9A-6` /
/// `02-larpcity #6873`). A view the record holds whole is of no resource object.
#[inline]
pub(super) fn entry_of([tag, i, generation]: [u32; 3]) -> Option<u32> {
    (tag == VIEW_TAG && generation >> KIND_SHIFT == 0).then_some(i)
}

/// The table entry the record at `handle` names, if it names one: a view of
/// a resource object, which that resource's release ends ([`forget`]). A
/// view its record holds whole is of no resource object.
#[allow(dead_code)]
pub(crate) fn entry_at(handle: u64) -> Option<u32> {
    if handle == 0 {
        return None;
    }
    entry_of(read_record::<3>(handle))
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    // Under the views' lock, after the generation is changed: a record read
    // after a count names no view this release ended at or before it.
    let mut ended = ENDED.lock().unwrap_or_else(|e| e.into_inner());
    let mut staged = Vec::new();
    for i in entries {
        let (hash, generation, other_resources) = {
            let Some((view, generation)) = views.list.get(i) else {
                continue;
            };
            let resources = view.resources();
            if !resources.contains(&resource) {
                continue;
            }
            let hash = view_hash(view);
            if views.index.get(hash, view, &views.list) != Some(i) {
                continue;
            }
            (hash, generation, resources)
        };
        // Entries freed through a view's other resource may hold another
        // view by now.
        views.index.remove(hash, i);
        // Clean up the view's paired resource (e.g. UAV counter buffer) in
        // `by_resource` so stale index lists do not accumulate across long runs.
        for other in other_resources {
            if other != 0 && other != resource {
                let mut empty = false;
                if let Some(list) = views.by_resource.get_mut(&other) {
                    if let Some(pos) = list.iter().position(|&x| x == i) {
                        list.swap_remove(pos);
                    }
                    empty = list.is_empty();
                }
                if empty {
                    views.by_resource.remove(&other);
                }
            }
        }
        // (Below the bits that say a record is no table entry.)
        if views.list.remove(i) {
            views.index.maybe_shrink();
        }
        let consumed = ENDED_CONSUMED.load(std::sync::atomic::Ordering::Relaxed);
        while ended.len() >= ENDED_LOG_CAP
            || (ended.len() >= ENDED_LOG && ended.front().is_some_and(|e| e.0 <= consumed))
        {
            ended.pop_front();
        }
        // (The count is given under the log's lock: the log's are in order.)
        ended.push_back((ENDED_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1, i));
        // Under the lock: a staged view made of the entry after this asks
        // for its generation and finds the new one.
        if stage::forgot(i, generation) {
            staged.push((i, generation));
        }
    }
    // `take_kept` may hold `e.kept` while locking `VIEWS` in `view_at`, so
    // entry retirement must happen after dropping `VIEWS`.
    drop(ended);
    drop(views);
    stage::retire_released(&staged);
}

/// Non-faulting T0 prefetch of the `VIEW_PAGES` or `SHAPE_PAGES` slot targeted
/// by `view_at(i, generation)` before `make_from_with` reads `is_registry_tex`.
#[inline(always)]
pub(super) fn prefetch_view_at(i: u32, generation: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        let kind = generation >> KIND_SHIFT;
        if kind == 0 {
            let idx = i as usize;
            if let Some(cell) = VIEW_PAGES.get(idx / VIEW_SEQLOCK_PAGE_SIZE)
                && let Some(page) = cell.get()
            {
                let slot = &page[idx % VIEW_SEQLOCK_PAGE_SIZE];
                // SAFETY: `_mm_prefetch` is a non-faulting hint on a live static page.
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(slot).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        } else if (kind == PLACED || kind == MIP) && !is_ring_named(i, generation) {
            let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as usize;
            if let Some(cell) = SHAPE_PAGES.get(n / SHAPE_PAGE)
                && let Some(page) = cell.get()
                && let Some(slot) = page.get(n % SHAPE_PAGE)
            {
                // SAFETY: `_mm_prefetch` is a non-faulting hint on a live static page.
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(slot).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (i, generation);
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            // Fast shared read-lock path when `bound::placed_active()` is false
            // (100% of normal gameplay): eliminates 8-thread Mutex serialization
            // in `HeapMirrorPool` during `heap_pass` bursts.
            if !bound::placed_active() {
                if view_seqlock_enabled()
                    && let Some(hit) = view_pages_read(i, generation)
                {
                    return hit;
                }
                let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
                let (view, current) = views.list.get(i)?;
                return (current == generation).then(|| view.clone());
            }
            let mut views = VIEWS.write().unwrap_or_else(|e| e.into_inner());
            if (i as usize) >= views.list.len() {
                return None;
            }
            match views.list.get(i) {
                Some((view, current)) if current == generation => {
                    if matches!(view, View::Placed(..)) {
                        let guard = bound::guard();
                        if guard != bound::Guard::Off {
                            let view = view.clone();
                            views.placed_used(i, guard);
                            return Some(view);
                        }
                    }
                    Some(view.clone())
                }
                _ => {
                    if bound::guard() == bound::Guard::On && bound::marked(i).0 != 0 {
                        if let Some(view) = views.grave_view(i, generation) {
                            bound::add(bound::C::BoundRecovered);
                            return Some(view);
                        }
                        bound::add(bound::C::BoundRead);
                    }
                    None
                }
            }
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED | MIP => placed_of(i, generation),
        _ => None,
    }
}

/// Diagnostics: what the record at a handle names ([`named`]).
#[cfg(feature = "diagnostics")]
pub(crate) enum Named {
    /// The handle is no slot of a shader-visible view heap.
    Outside,
    /// No record of ours: the record's first word (0 from the title's free
    /// of the slot until its pool has it back, `crate::slotfree`).
    None(u32),
    /// A record of a view that has ended (its resource was released).
    Ended,
    View(View),
}

/// Diagnostics: what the record at `handle` names, for a reader of slot
/// numbers the title wrote into data (`crate::tableslots`).
#[cfg(feature = "diagnostics")]
pub(crate) fn named(handle: u64) -> Named {
    if !shader_slot(handle).is_some_and(|(heap, _)| !heap.samplers()) {
        return Named::Outside;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    if tag != VIEW_TAG {
        return Named::None(tag);
    }
    view_at(i, generation).map_or(Named::Ended, Named::View)
}

/// Reads the descriptor record header `(i, generation)` at `handle` without
/// touching `VIEWS` or decoding a 128-byte [`View`].
#[inline(always)]
pub(crate) fn view_head(handle: u64) -> Option<(u32, u32)> {
    if handle == 0 {
        return None;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    (tag == VIEW_TAG).then_some((i, generation))
}

/// Resolves a [`View`] from a header `(i, generation)` returned by [`view_head`].
#[inline(always)]
pub(crate) fn view_from_head(i: u32, generation: u32) -> Option<View> {
    view_at(i, generation)
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    let (i, generation) = view_head(handle)?;
    view_from_head(i, generation)
}

/// Fast check equivalent to
/// `matches!(view(handle), Some(View::Placed(_, resource, _)) if resource[0] == 1)`
/// without constructing or cloning a 128-byte [`View`] on the hot `heap_pass`
/// `defer_taken` path.
#[cfg(test)]
pub(crate) fn is_live_placed_buffer(handle: u64) -> bool {
    if handle == 0 {
        return false;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        0 => {
            if !bound::placed_active() {
                if view_seqlock_enabled()
                    && let Some(live) = view_pages_is_live_placed_buffer(i, generation)
                {
                    return live;
                }
                let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
                let Some((view, current)) = views.list.get(i) else {
                    return false;
                };
                return current == generation
                    && matches!(view, View::Placed(_, resource, _) if resource[0] == 1);
            }
            matches!(view_at(i, generation), Some(View::Placed(_, resource, _)) if resource[0] == 1)
        }
        CONSTANT => false,
        PLACED => {
            if is_ring_named(i, generation) {
                let bits = payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1);
                matches!(setnames::view(bits), Some(View::Placed(_, resource, _)) if resource[0] == 1)
            } else {
                placed_buffer_shape(i, generation).is_some()
            }
        }
        MIP => {
            let p = payload(i, generation);
            shape_at((p >> PLACED_ADDRESS_BITS) as usize).is_some_and(|(w, _)| w.0[0] == 1)
        }
        _ => false,
    }
}

/// Like `is_live_placed_buffer`, caching kind-0 (`VIEWS` table entry) liveness
/// by `(generation << 32) | i` across one `heap_pass` `slots.retain` pass so
/// thousands of stale slots sharing view-table entries acquire `VIEWS.read()`
/// at most once per unique entry.
pub(crate) fn is_live_placed_buffer_cached(
    handle: u64,
    cache: &mut crate::host::FastMap<u64, bool>,
) -> bool {
    if handle == 0 {
        return false;
    }
    let [tag, i, generation] = read_record::<3>(handle);
    if tag != VIEW_TAG {
        return false;
    }
    match generation >> KIND_SHIFT {
        0 => {
            let key = (u64::from(generation) << 32) | u64::from(i);
            if let Some(&live) = cache.get(&key) {
                return live;
            }
            let live = if !bound::placed_active() {
                if view_seqlock_enabled()
                    && let Some(live) = view_pages_is_live_placed_buffer(i, generation)
                {
                    live
                } else {
                    let views = VIEWS.read().unwrap_or_else(|e| e.into_inner());
                    views.list.get(i).is_some_and(|(view, current)| {
                        current == generation
                            && matches!(view, View::Placed(_, resource, _) if resource[0] == 1)
                    })
                }
            } else {
                matches!(view_at(i, generation), Some(View::Placed(_, resource, _)) if resource[0] == 1)
            };
            cache.insert(key, live);
            live
        }
        CONSTANT => false,
        PLACED => {
            if is_ring_named(i, generation) {
                let bits = payload(i, generation) & ((1 << PLACED_ADDRESS_BITS) - 1);
                matches!(setnames::view(bits), Some(View::Placed(_, resource, _)) if resource[0] == 1)
            } else {
                placed_buffer_shape(i, generation).is_some()
            }
        }
        MIP => {
            let p = payload(i, generation);
            shape_at((p >> PLACED_ADDRESS_BITS) as usize).is_some_and(|(w, _)| w.0[0] == 1)
        }
        _ => false,
    }
}

/// The address in the record words `i` and `generation`, if they name a
/// view of placed memory whole ([`placed_words`]).
pub(crate) fn placed_address(i: u32, generation: u32) -> Option<u64> {
    if generation >> KIND_SHIFT != PLACED {
        return None;
    }
    let p = payload(i, generation);
    if setnames::on() && (p >> PLACED_ADDRESS_BITS) as u32 == setnames::FRAMED_SHAPE {
        return None;
    }
    Some(p & ((1 << PLACED_ADDRESS_BITS) - 1))
}

/// A view's record as [`write_words`] wrote it into its 32-byte slot: the
/// words `i` and `generation`, and the five after them. Those carry the
/// staging slot of the host view of a view of per-frame memory, made when
/// the title made the view, or the address and length of the bytes of the
/// fed heap such a view reads (no host view made), or the entry of a shader
/// view of a placed texture or a mip handle (`stage::carry`), for a bind to
/// name without a lookup; zero for any other view. The title's table fill copies a slot's
/// 32 bytes whole (`descriptor_table_fill`) and its device calls copy slots
/// whole ([`copy_simple`]); bytes 12 to 32 are the layer's alone.
#[derive(Clone, Copy)]
pub(crate) struct Record {
    pub(crate) i: u32,
    pub(crate) generation: u32,
    pub(crate) carried: [u32; 5],
}

/// Parsed 32-byte view record decoded in a single read (avoiding separate
/// `staged_record` + `view` seqlock round-trips for constant and empty slots).
/// 16-byte aligned (matching the x86-64 stack ABI so callers like `list_entry`
/// avoid dynamic `and rsp, -0x20` stack realignment while keeping 16-byte
/// `vmovdqa xmm` loads aligned).
#[derive(Clone, Copy)]
#[repr(align(16))]
pub(crate) enum ParsedRecord {
    Staged(Record),
    Constant(u64, u32),
    Empty,
}

const _: () = {
    assert!(std::mem::size_of::<ParsedRecord>() == 32);
    assert!(std::mem::align_of::<ParsedRecord>() == 16);
};

/// Parses an already-loaded 32-byte slot (`[u64; 4]`) with zero extra memory
/// loads or stripe seqlock fences (used for thread-private immutable transient
/// descriptor tables and snapshots).
#[inline]
pub(crate) fn parse_raw_record(raw: &[u64; 4]) -> ParsedRecord {
    let tag = raw[0] as u32;
    if tag != VIEW_TAG {
        return ParsedRecord::Empty;
    }
    let i = (raw[0] >> 32) as u32;
    let generation = raw[1] as u32;
    if generation >> KIND_SHIFT == CONSTANT {
        let (address, size) = constant_range(i, generation);
        return ParsedRecord::Constant(address, size);
    }
    let a = (raw[1] >> 32) as u32;
    let b = raw[2] as u32;
    let c = (raw[2] >> 32) as u32;
    let d = raw[3] as u32;
    let e = (raw[3] >> 32) as u32;
    ParsedRecord::Staged(Record { i, generation, carried: [a, b, c, d, e] })
}

/// Reads the raw 32-byte record at `handle` ONCE under its stripe seqlock.
#[inline(always)]
pub(crate) fn read_raw_record(handle: u64) -> [u64; 4] {
    if handle == 0 {
        return [0; 4];
    }
    let words = read_record::<8>(handle);
    #[cfg(target_endian = "little")]
    // SAFETY: on little-endian targets `[u32; 8]` has identical layout to `[u64; 4]`.
    {
        unsafe { std::mem::transmute(words) }
    }
    #[cfg(not(target_endian = "little"))]
    {
        [
            u64::from(words[0]) | (u64::from(words[1]) << 32),
            u64::from(words[2]) | (u64::from(words[3]) << 32),
            u64::from(words[4]) | (u64::from(words[5]) << 32),
            u64::from(words[6]) | (u64::from(words[7]) << 32),
        ]
    }
}

/// Reads the 32-byte record at `handle` ONCE under its stripe seqlock and
/// returns both raw words and parsed form.
#[inline(always)]
pub(crate) fn read_parsed_record(handle: u64) -> ([u64; 4], ParsedRecord) {
    let raw = read_raw_record(handle);
    let parsed = parse_raw_record(&raw);
    (raw, parsed)
}

/// Resolves the [`View`] named by an already-read [`Record`] without reading
/// `handle` again through the stripe seqlock.
#[inline]
pub(crate) fn view_from_record(record: &Record) -> Option<View> {
    view_at(record.i, record.generation)
}

/// The record at `handle` (a slot of a view heap), if it names a view that
/// is no constant buffer view (those name host memory of the draw's own):
/// what a staged view is found by (`stage`).
pub(crate) fn staged_record(handle: u64) -> Option<Record> {
    // (The handle is a view's descriptor slot the title passes back, 32
    // bytes.)
    let [tag, i, generation, a, b, c, d, e] = read_record::<8>(handle);
    (tag == VIEW_TAG && generation >> KIND_SHIFT != CONSTANT).then_some(Record { i, generation, carried: [a, b, c, d, e] })
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if handle == 0 {
        return;
    }
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        if let Some([i, generation]) = constant_words(address, size) {
            #[cfg(feature = "diagnostics")]
            NAMED_WHOLE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some((heap, index)) = shader_slot(handle) {
                write_words(handle, i, generation, Some([0; 5]));
                if let Some(Some(host)) = heap.host.get() {
                    let view = View::Constant(address, size);
                    host.mirror_written_buffer(index, handle, i, generation, &view, false, false);
                } else {
                    mirror_slot(heap, index, handle, host::By::Write);
                }
            } else {
                write_words_unstriped(handle, i, generation, Some([0; 5]));
            }
            return;
        }
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

#[cold]
#[inline(never)]
fn create_placed_srv_texture(resource: *const [u32; 14], desc: *const [u32; 16], handle: u64) {
    // SAFETY: caller verified `resource` and `desc` are non-null title descriptions.
    let (resource, raw_desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    let resource = crate::resource::placed_desc_key(&resource);
    let desc = normalize_placed_desc(false, &raw_desc);
    // A mip handle where the address was: the view of the handle's
    // texture (`crate::mips`; the title's view writers call it directly).
    if crate::mips::is_handle(u64::from(desc[10]) | u64::from(desc[11]) << 32) {
        crate::mips::view_of(&resource, &desc, handle, true);
        return;
    }
    let view = View::Placed(false, resource, desc);
    // A texture of `crate::texevents`: its levels go up now, and the
    // slot is made after their copy, at the next submission.
    if crate::texevents::takes(&view) {
        crate::texevents::placed(&view);
        if handle != 0 {
            event_record(handle, view);
        }
        return;
    }
    // Only counted: finding the object takes up to two locks (`37-legend 6840cac`).
    #[cfg(feature = "diagnostics")]
    crate::texevents::left(&view);
    placed_record(handle, &view);
}

#[cold]
#[inline(never)]
fn create_placed_srv_buffer_non_dim1(
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let (mut resource, raw_desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    resource[1] = 0;
    resource[13] = 0;
    let desc = normalize_placed_desc(false, &raw_desc);
    let mut w = [0u32; 24];
    w[..14].copy_from_slice(&resource);
    w[14..].copy_from_slice(&desc[..10]);
    let words24 = AlignedShapeWords(w);
    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    let [i, generation] = words_for_placed_buffer_srv_aligned(&words24, address);
    let (carried, precomputed_stride) = stage::carry_placed_buffer_srv(&words24.0, address, i, generation);
    if let Some((heap, index)) = shader_slot(handle) {
        write_words(handle, i, generation, Some(carried));
        if let Some(Some(host)) = heap.host.get() {
            host.mirror_written_buffer_srv_fast(
                index,
                handle,
                i,
                generation,
                &words24.0,
                address,
                precomputed_stride,
                stage::is_carried_bytes(&carried),
            );
        } else {
            mirror_slot(heap, index, handle, host::By::Write);
        }
    } else {
        write_words_unstriped(handle, i, generation, Some(carried));
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_res_lanes_aligned8(rp: *const u32) -> [u64; 6] {
    // SAFETY: caller verified `rp` is 8-byte aligned and covers 14 `u32`s.
    // Exact-width `read_volatile` prevents LLVM from widening adjacent `u64`s
    // into 16B `vmovups xmm` loads (which split 64B cache lines at `48 mod 64`)
    // and eliminates duplicate loads / `ymm` stack spills in `create_placed_srv`.
    unsafe {
        [
            rp.add(2).cast::<u64>().read_volatile(),
            rp.add(4).cast::<u64>().read_volatile(),
            rp.add(6).cast::<u64>().read_volatile(),
            rp.add(8).cast::<u64>().read_volatile(),
            rp.add(10).cast::<u64>().read_volatile(),
            u64::from(rp.add(12).read_volatile()),
        ]
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_res_lanes_aligned4(rp: *const u32) -> [u64; 6] {
    // SAFETY: caller verified `rp` is 4-byte aligned and covers 14 `u32`s.
    // Naturally 4-byte-aligned `read_volatile::<u32>` loads can never cross a
    // 64B cache line or 4 KiB page and prevent LLVM from re-fusing to unaligned 8B/16B.
    let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    unsafe {
        [
            pack(rp.add(2).read_volatile(), rp.add(3).read_volatile()),
            pack(rp.add(4).read_volatile(), rp.add(5).read_volatile()),
            pack(rp.add(6).read_volatile(), rp.add(7).read_volatile()),
            pack(rp.add(8).read_volatile(), rp.add(9).read_volatile()),
            pack(rp.add(10).read_volatile(), rp.add(11).read_volatile()),
            u64::from(rp.add(12).read_volatile()),
        ]
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_desc_lanes_aligned8(dp: *const u32) -> ([u64; 5], u64) {
    // SAFETY: caller verified `dp` is 8-byte aligned and covers 16 `u32`s (`dp[1] == 1`).
    unsafe {
        let d = [
            u64::from(dp.read_volatile()) | (1u64 << 32),
            u64::from(dp.add(2).read_volatile()),
            dp.add(4).cast::<u64>().read_volatile(),
            dp.add(6).cast::<u64>().read_volatile(),
            u64::from(dp.add(8).read_volatile()),
        ];
        let address = dp.add(10).cast::<u64>().read_volatile();
        (d, address)
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_desc_lanes_aligned4(dp: *const u32) -> ([u64; 5], u64) {
    // SAFETY: caller verified `dp` is 4-byte aligned and covers 16 `u32`s (`dp[1] == 1`).
    let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    unsafe {
        let d = [
            pack(dp.read_volatile(), 1),
            u64::from(dp.add(2).read_volatile()),
            pack(dp.add(4).read_volatile(), dp.add(5).read_volatile()),
            pack(dp.add(6).read_volatile(), dp.add(7).read_volatile()),
            u64::from(dp.add(8).read_volatile()),
        ];
        let address = pack(dp.add(10).read_volatile(), dp.add(11).read_volatile());
        (d, address)
    }
}

#[cfg(target_endian = "little")]
#[cold]
#[inline(never)]
unsafe fn load_placed_buffer_srv_lanes_unaligned(rp: *const u32, dp: *const u32) -> ([u64; 12], u64) {
    #[cfg(feature = "diagnostics")]
    DESC_ALIGN_COUNTS[ALIGN_SEEN_SRV_UNALIGN.trailing_zeros() as usize]
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    note_desc_align_seen_cold(ALIGN_SEEN_SRV_UNALIGN);
    let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    // SAFETY: caller verified `rp` covers 14 `u32`s (`rp[0] == 1`) and `dp` covers 16 (`dp[1] == 1`).
    unsafe {
        let lanes = [
            1u64,
            pack(rp.add(2).read_unaligned(), rp.add(3).read_unaligned()),
            pack(rp.add(4).read_unaligned(), rp.add(5).read_unaligned()),
            pack(rp.add(6).read_unaligned(), rp.add(7).read_unaligned()),
            pack(rp.add(8).read_unaligned(), rp.add(9).read_unaligned()),
            pack(rp.add(10).read_unaligned(), rp.add(11).read_unaligned()),
            u64::from(rp.add(12).read_unaligned()),
            pack(dp.read_unaligned(), 1),
            u64::from(dp.add(2).read_unaligned()),
            pack(dp.add(4).read_unaligned(), dp.add(5).read_unaligned()),
            pack(dp.add(6).read_unaligned(), dp.add(7).read_unaligned()),
            u64::from(dp.add(8).read_unaligned()),
        ];
        let address = pack(dp.add(10).read_unaligned(), dp.add(11).read_unaligned());
        (lanes, address)
    }
}

/// Loads normalized placed buffer SRV words (`resource[0] == 1, desc[1] == 1`)
/// directly into 12 `u64` register lanes + `address` using exact-width
/// naturally aligned 8-byte/4-byte volatile loads, eliminating 64-byte
/// cache-line-splitting loads (both `mod 8 == 4` `u64` splits and LLVM-widened
/// `vmovups xmm` / duplicate `ymm` spills) on Zen 4.
#[inline(always)]
pub(super) unsafe fn load_placed_buffer_srv_lanes(rp: *const u32, dp: *const u32) -> ([u64; 12], u64) {
    // SAFETY: caller verified `rp` points to 14 `u32`s (`rp[0] == 1`) and
    // `dp` points to 16 `u32`s (`dp[1] == 1`). Words `dp[12..16]` are unused.
    unsafe {
        #[cfg(target_endian = "little")]
        {
            let align_bits = (rp as usize) | (dp as usize);
            if align_bits & 7 == 0 {
                note_desc_align_seen(ALIGN_SEEN_SRV_8);
                let [r1, r2, r3, r4, r5, r6] = load_placed_res_lanes_aligned8(rp);
                let ([d0, d1, d2, d3, d4], address) = load_placed_desc_lanes_aligned8(dp);
                ([1u64, r1, r2, r3, r4, r5, r6, d0, d1, d2, d3, d4], address)
            } else if align_bits & 3 == 0 {
                note_desc_align_seen(ALIGN_SEEN_SRV_4);
                let [r1, r2, r3, r4, r5, r6] = if (rp as usize) & 7 == 0 {
                    load_placed_res_lanes_aligned8(rp)
                } else {
                    load_placed_res_lanes_aligned4(rp)
                };
                let ([d0, d1, d2, d3, d4], address) = if (dp as usize) & 7 == 0 {
                    load_placed_desc_lanes_aligned8(dp)
                } else {
                    load_placed_desc_lanes_aligned4(dp)
                };
                ([1u64, r1, r2, r3, r4, r5, r6, d0, d1, d2, d3, d4], address)
            } else {
                load_placed_buffer_srv_lanes_unaligned(rp, dp)
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
            let lanes = [
                1u64,
                pack(rp.add(2).read_unaligned(), rp.add(3).read_unaligned()),
                pack(rp.add(4).read_unaligned(), rp.add(5).read_unaligned()),
                pack(rp.add(6).read_unaligned(), rp.add(7).read_unaligned()),
                pack(rp.add(8).read_unaligned(), rp.add(9).read_unaligned()),
                pack(rp.add(10).read_unaligned(), rp.add(11).read_unaligned()),
                u64::from(rp.add(12).read_unaligned()),
                pack(dp.read_unaligned(), 1),
                u64::from(dp.add(2).read_unaligned()),
                pack(dp.add(4).read_unaligned(), dp.add(5).read_unaligned()),
                pack(dp.add(6).read_unaligned(), dp.add(7).read_unaligned()),
                u64::from(dp.add(8).read_unaligned()),
            ];
            let address = pack(dp.add(10).read_unaligned(), dp.add(11).read_unaligned());
            (lanes, address)
        }
    }
}

#[cold]
#[inline(never)]
fn mirror_unhosted_placed_srv(heap: &Heap, index: u32, handle: u64) {
    mirror_slot(heap, index, handle, host::By::Write);
}

/// Shared `HOT_SHAPES` / miss resolution for standard placed buffer SRVs
/// (`r0 == 1 && dp[1] == 1`, [`is_std_buf_srv_lanes`] true), reconstructing the
/// 12 lanes from the 6 already-loaded packed scalars so zero volatile re-read
/// and zero 96-byte `[u64; 12]` stack spill occurs on `create_placed_srv`'s hot path.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resolve_placed_srv_shape_miss(
    align: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
    address: u64,
    std_idx: usize,
) -> [u32; 2] {
    let lanes = std_buf_srv_lanes_from_packed(
        align,
        width,
        first_element,
        num_elements_stride,
        rf_fmt,
        mp_df,
    );
    let h = shape_hash_u64s(false, &lanes);
    if address >> PLACED_ADDRESS_BITS == 0
        && let Some(n) = hot_shape_lookup_u64s(h, false, &lanes)
    {
        if n < setnames::FRAMED_SHAPE {
            hot_buf_shape_put_packed(
                std_idx,
                align,
                width,
                first_element,
                num_elements_stride,
                rf_fmt,
                mp_df,
                n,
            );
        }
        #[cfg(feature = "diagnostics")]
        {
            SHAPES_NUMBERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        return placed_words(n, address);
    }
    let words24 = AlignedShapeWords::from_u64s(lanes);
    let [i, generation] = words_for_placed_buffer_srv_miss(&words24, h, address);
    if generation >> KIND_SHIFT == PLACED {
        let n = (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32;
        if n < setnames::FRAMED_SHAPE {
            hot_buf_shape_put_packed(
                std_idx,
                align,
                width,
                first_element,
                num_elements_stride,
                rf_fmt,
                mp_df,
                n,
            );
        }
    }
    [i, generation]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StdBufSrvPacked {
    align: u64,
    width: u64,
    first_element: u64,
    num_elements_stride: u64,
    rf_fmt: u64,
    mp_df: u64,
    address: u64,
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_res_std_aligned8(rp: *const u32) -> Option<(u64, u64, u32)> {
    // SAFETY: caller verified `rp` is 8-byte aligned and covers 14 `u32`s (`rp[0] == 1`).
    // Validate `r3..r5` first so they die immediately without touching `dp` on non-std buffers.
    unsafe {
        let r3 = rp.add(6).cast::<u64>().read_volatile();
        let r4 = rp.add(8).cast::<u64>().read_volatile();
        let r5 = rp.add(10).cast::<u64>().read_volatile();
        if ((r3 ^ STD_BUF_LANE3) | (r4 ^ STD_BUF_LANE4) | (r5 ^ STD_BUF_LANE5)) != 0 {
            return None;
        }
        let align = rp.add(2).cast::<u64>().read_volatile();
        let width = rp.add(4).cast::<u64>().read_volatile();
        let r_flags = rp.add(12).read_volatile();
        Some((align, width, r_flags))
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_res_std_aligned4(rp: *const u32) -> Option<(u64, u64, u32)> {
    // SAFETY: caller verified `rp` is 4-byte aligned and covers 14 `u32`s (`rp[0] == 1`).
    // Exact-width naturally aligned 4-byte volatile loads avoid cache-line/page splits.
    let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    unsafe {
        let r3 = pack(rp.add(6).read_volatile(), rp.add(7).read_volatile());
        let r4 = pack(rp.add(8).read_volatile(), rp.add(9).read_volatile());
        let r5 = pack(rp.add(10).read_volatile(), rp.add(11).read_volatile());
        if ((r3 ^ STD_BUF_LANE3) | (r4 ^ STD_BUF_LANE4) | (r5 ^ STD_BUF_LANE5)) != 0 {
            return None;
        }
        let align = pack(rp.add(2).read_volatile(), rp.add(3).read_volatile());
        let width = pack(rp.add(4).read_volatile(), rp.add(5).read_volatile());
        let r_flags = rp.add(12).read_volatile();
        Some((align, width, r_flags))
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_desc_std_aligned8(dp: *const u32) -> (u32, u32, u64, u64, u32, u64) {
    // SAFETY: caller verified `dp` is 8-byte aligned and covers 16 `u32`s (`dp[1] == 1`).
    unsafe {
        let format = dp.read_volatile();
        let mapping = dp.add(2).read_volatile();
        let first_element = dp.add(4).cast::<u64>().read_volatile();
        let num_elements_stride = dp.add(6).cast::<u64>().read_volatile();
        let d_flags = dp.add(8).read_volatile();
        let address = dp.add(10).cast::<u64>().read_volatile();
        (format, mapping, first_element, num_elements_stride, d_flags, address)
    }
}

#[cfg(target_endian = "little")]
#[inline(always)]
unsafe fn load_placed_desc_std_aligned4(dp: *const u32) -> (u32, u32, u64, u64, u32, u64) {
    // SAFETY: caller verified `dp` is 4-byte aligned and covers 16 `u32`s (`dp[1] == 1`).
    let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    unsafe {
        let format = dp.read_volatile();
        let mapping = dp.add(2).read_volatile();
        let first_element = pack(dp.add(4).read_volatile(), dp.add(5).read_volatile());
        let num_elements_stride = pack(dp.add(6).read_volatile(), dp.add(7).read_volatile());
        let d_flags = dp.add(8).read_volatile();
        let address = pack(dp.add(10).read_volatile(), dp.add(11).read_volatile());
        (format, mapping, first_element, num_elements_stride, d_flags, address)
    }
}

/// Extracts the 6 packed standard-buffer scalars and `address` directly from
/// `(rp, dp)` (`rp[0] == 1 && dp[1] == 1`) without constructing a 96-byte
/// `[u64; 12]` temporary array. Returns `Err(true)` when standard invariant lanes
/// `r3..r5` mismatch, or `Err(false)` when `address` exceeds `PLACED_ADDRESS_BITS`.
#[inline(always)]
unsafe fn load_placed_std_buf_srv_packed(
    rp: *const u32,
    dp: *const u32,
) -> Result<StdBufSrvPacked, bool> {
    // SAFETY: caller verified `rp` covers 14 `u32`s (`rp[0] == 1`) and
    // `dp` covers 16 `u32`s (`dp[1] == 1`). Words `dp[12..16]` are unused.
    unsafe {
        #[cfg(target_endian = "little")]
        let (align, width, r_flags, format, mapping, first_element, num_elements_stride, d_flags, address) = {
            let align_bits = (rp as usize) | (dp as usize);
            if align_bits & 7 == 0 {
                note_desc_align_seen(ALIGN_SEEN_SRV_8);
                let Some((align, width, r_flags)) = load_placed_res_std_aligned8(rp) else {
                    return Err(true);
                };
                let (format, mapping, first_element, num_elements_stride, d_flags, address) =
                    load_placed_desc_std_aligned8(dp);
                (align, width, r_flags, format, mapping, first_element, num_elements_stride, d_flags, address)
            } else if align_bits & 3 == 0 {
                note_desc_align_seen(ALIGN_SEEN_SRV_4);
                let res = if (rp as usize) & 7 == 0 {
                    load_placed_res_std_aligned8(rp)
                } else {
                    load_placed_res_std_aligned4(rp)
                };
                let Some((align, width, r_flags)) = res else {
                    return Err(true);
                };
                let (format, mapping, first_element, num_elements_stride, d_flags, address) =
                    if (dp as usize) & 7 == 0 {
                        load_placed_desc_std_aligned8(dp)
                    } else {
                        load_placed_desc_std_aligned4(dp)
                    };
                (align, width, r_flags, format, mapping, first_element, num_elements_stride, d_flags, address)
            } else {
                let (lanes, address) = load_placed_buffer_srv_lanes_unaligned(rp, dp);
                if address >> PLACED_ADDRESS_BITS != 0 {
                    return Err(false);
                }
                if !is_std_buf_srv_lanes(&lanes) {
                    return Err(true);
                }
                return Ok(StdBufSrvPacked {
                    align: lanes[1],
                    width: lanes[2],
                    first_element: lanes[9],
                    num_elements_stride: lanes[10],
                    rf_fmt: pack_buf_rf_fmt(&lanes),
                    mp_df: pack_buf_mp_df(&lanes),
                    address,
                });
            }
        };
        #[cfg(not(target_endian = "little"))]
        {
            let (lanes, address) = load_placed_buffer_srv_lanes(rp, dp);
            if address >> PLACED_ADDRESS_BITS != 0 {
                return Err(false);
            }
            if !is_std_buf_srv_lanes(&lanes) {
                return Err(true);
            }
            return Ok(StdBufSrvPacked {
                align: lanes[1],
                width: lanes[2],
                first_element: lanes[9],
                num_elements_stride: lanes[10],
                rf_fmt: pack_buf_rf_fmt(&lanes),
                mp_df: pack_buf_mp_df(&lanes),
                address,
            });
        }
        #[cfg(target_endian = "little")]
        {
            if address >> PLACED_ADDRESS_BITS != 0 {
                return Err(false);
            }
            Ok(StdBufSrvPacked {
                align,
                width,
                first_element,
                num_elements_stride,
                rf_fmt: u64::from(r_flags) | (u64::from(format) << 32),
                mp_df: u64::from(mapping) | (u64::from(d_flags) << 32),
                address,
            })
        }
    }
}

/// Out-of-line fallback for placed buffer SRVs when `LARP_FAST_BUF_SHAPE=0`,
/// `address` exceeds `PLACED_ADDRESS_BITS`, or descriptor invariant lanes are non-standard.
#[cold]
#[inline(never)]
unsafe fn create_placed_srv_buffer_srv_fallback(
    rp: *const u32,
    dp: *const u32,
    handle: u64,
    nonstd: bool,
) {
    if nonstd {
        count_fast_buf_shape_nonstd();
    }
    let resolved = shader_slot(handle);
    let host_ptr = if let Some((heap, index)) = resolved {
        if let Some(Some(host)) = heap.host.get() {
            host.prefetch_mirror_slot_for_buf(index);
            std::ptr::from_ref(host)
        } else {
            std::ptr::null()
        }
    } else {
        std::ptr::null()
    };
    // SAFETY: caller verified `rp` (`rp[0] == 1`) and `dp` (`dp[1] == 1`) remain live.
    let (lanes, address) = unsafe { load_placed_buffer_srv_lanes(rp, dp) };
    let h = shape_hash_u64s(false, &lanes);
    let [i, generation] = if address >> PLACED_ADDRESS_BITS == 0
        && let Some(n) = hot_shape_lookup_u64s(h, false, &lanes)
    {
        #[cfg(feature = "diagnostics")]
        {
            SHAPES_NUMBERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        placed_words(n, address)
    } else {
        let words24 = AlignedShapeWords::from_u64s(lanes);
        words_for_placed_buffer_srv_miss(&words24, h, address)
    };
    let (carried, precomputed_stride) =
        stage::carry_placed_buffer_srv_lanes(&lanes, address, i, generation);
    if let Some((heap, index)) = resolved {
        let in_fed_heap = stage::is_carried_bytes(&carried);
        write_words(handle, i, generation, Some(carried));
        if !host_ptr.is_null() {
            // SAFETY: `host_ptr` came from `heap.host.get()` (live for this call)
            // and `rp` (`rp[0] == 1`) and `dp` (`dp[1] == 1`) remain live.
            unsafe {
                (&*host_ptr).mirror_written_buffer_srv_raw(
                    index,
                    handle,
                    i,
                    generation,
                    rp,
                    dp,
                    address,
                    precomputed_stride,
                    in_fed_heap,
                );
            }
        } else {
            mirror_unhosted_placed_srv(heap, index, handle);
        }
    } else {
        write_words_unstriped(handle, i, generation, Some(carried));
    }
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if resource.is_null() || desc.is_null() {
        return;
    }
    let rp = resource.cast::<u32>();
    let dp = desc.cast::<u32>();
    // SAFETY: both pointers are non-null title resource/view descriptions.
    let r0 = unsafe { rp.read_unaligned() };
    if r0 == 1 {
        if handle == 0 {
            return;
        }
        // SAFETY: `dp` points to a 16-word view description.
        if unsafe { dp.add(1).read_unaligned() } != 1 {
            create_placed_srv_buffer_non_dim1(resource, desc, handle);
            return;
        }
        if !fast_buf_shape_enabled() {
            // SAFETY: `rp` and `dp` remain live and validated (`r0 == 1 && dp[1] == 1`).
            unsafe {
                create_placed_srv_buffer_srv_fallback(rp, dp, handle, false);
            }
            return;
        }
        // SAFETY: `r0 == 1` and `dp[1] == 1`. Extract the 6 standard-buffer scalars
        // directly without constructing a 96-byte `[u64; 12]` temporary array.
        let StdBufSrvPacked {
            align,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
            address,
        } = match unsafe { load_placed_std_buf_srv_packed(rp, dp) } {
            Ok(packed) => packed,
            Err(nonstd) => {
                // SAFETY: `rp` and `dp` remain live and validated (`r0 == 1 && dp[1] == 1`).
                unsafe {
                    create_placed_srv_buffer_srv_fallback(rp, dp, handle, nonstd);
                }
                return;
            }
        };
        let idx = buf_hot_shape_index_packed(
            align,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
        );
        // SAFETY: `idx` is masked to `0..HOT_BUF_SHAPES_SETS`.
        let shape_set = unsafe { hot_buf_shapes_ptr().add(idx) };
        prefetch_buf_hot_shape(shape_set);
        // Resolve the shader-visible heap slot and `HostHeap` once while
        // `HOT_BUF_SHAPES[idx]` is in flight, and prefetch `STRIPE[handle]`,
        // `host.made[index]`, `is_buffer`, `is_registry_tex`, and
        // `changed.bits` before the shape slot lookup.
        let resolved = shader_slot(handle);
        let host_ptr = if let Some((heap, index)) = resolved {
            prefetch_stripe(handle);
            if let Some(Some(host)) = heap.host.get() {
                host.prefetch_mirror_slot_for_buf(index);
                std::ptr::from_ref(host)
            } else {
                std::ptr::null()
            }
        } else {
            std::ptr::null()
        };
        // SAFETY: `shape_set` points to a valid `HOT_BUF_SHAPES` entry.
        let [i, generation] = if let Some(n) = unsafe {
            hot_buf_shape_lookup_set(
                shape_set,
                align,
                width,
                first_element,
                num_elements_stride,
                rf_fmt,
                mp_df,
            )
        } {
            count_fast_buf_shape_hit();
            #[cfg(feature = "diagnostics")]
            {
                SHAPES_NUMBERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                NAMED_WHOLE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            placed_words(n, address)
        } else {
            count_fast_buf_shape_miss();
            resolve_placed_srv_shape_miss(
                align,
                width,
                first_element,
                num_elements_stride,
                rf_fmt,
                mp_df,
                address,
                idx,
            )
        };
        let (carried, precomputed_stride) = stage::carry_placed_buffer_srv_std(
            align,
            width,
            first_element,
            num_elements_stride,
            rf_fmt,
            mp_df,
            address,
            i,
            generation,
        );
        if let Some((heap, index)) = resolved {
            let in_fed_heap = stage::is_carried_bytes(&carried);
            write_words(handle, i, generation, Some(carried));
            if !host_ptr.is_null() {
                // SAFETY: `host_ptr` came from `heap.host.get()` (live for this call)
                // and `rp` (`rp[0] == 1`) and `dp` (`dp[1] == 1`) remain live and validated.
                unsafe {
                    (&*host_ptr).mirror_written_buffer_srv_raw(
                        index,
                        handle,
                        i,
                        generation,
                        rp,
                        dp,
                        address,
                        precomputed_stride,
                        in_fed_heap,
                    );
                }
            } else {
                mirror_unhosted_placed_srv(heap, index, handle);
            }
        } else {
            write_words_unstriped(handle, i, generation, Some(carried));
        }
        return;
    }
    create_placed_srv_texture(resource, desc, handle);
}

/// The record of `view`, a view of a mip handle (`crate::mips`), written at
/// the title slot `handle`, as a texture event's ([`event_record`]).
pub(crate) fn write_mip_view(handle: u64, view: View) {
    event_record(handle, view);
}

/// The record of a texture event's `view` (a placed texture of
/// `crate::texevents`, [`create_placed_srv`], or a view of a mip handle,
/// [`write_mip_view`]) written at the title slot `handle`, its slot made at
/// the next drain after the texture's copies.
///
/// The record is the slot's own (`crate::texevents::slot_writing`): a
/// making judges a record of the registry by whether it is the slot's own
/// or copied into it (`crate::texevents::hold`), and so the record it reads
/// and the slot's own record it compares with must be of one time. Every
/// making holds its host heap's lock over the slot's records
/// (`host::HostHeap::mirror_by`) from its read of the record to the end of
/// its judgement; the record and its note as the slot's own are written
/// under that lock ([`apart_from_makings_resolved`]), so a making reads both before
/// the write or both after it.
fn event_record(handle: u64, view: View) {
    let [i, generation] = match &view {
        View::Placed(unordered, resource, desc) => words_for_placed(&view, *unordered, resource, desc),
        _ => words_for(&view),
    };
    let carried = stage::carry(&view, i, generation);
    #[cfg(feature = "diagnostics")]
    RECORDS[EVENT_WRITES].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Some((heap, index)) = shader_slot(handle) {
        apart_from_makings_resolved(heap, index, || {
            crate::texevents::slot_writing(handle, u64::from(generation) << 32 | u64::from(i));
            write_words(handle, i, generation, Some(carried));
        });
        crate::texevents::slot_written(handle);
    } else {
        // Non-shader CPU descriptor slot: `mirror_now` is a no-op and `hold`
        // only ever runs on shader-visible `HostHeap` slots, so skip both
        // `REGISTRY.written` (`slot_writing`) and `QUEUE.mirrors` (`slot_written`).
        write_words(handle, i, generation, Some(carried));
    }
}

/// Runs `f`, a write at an already-resolved shader-visible `(heap, index)`,
/// while no making of the slot's host slot runs: under its host heap's lock
/// over the slots' records (`host::HostHeap::apart`), or, before the host heap
/// is made, under the lock its making replays the slots written by then under
/// ([`Heap::host`]). `f` may take the texture registry's lock (after those, as
/// every making does) and no lock of this module's.
fn apart_from_makings_resolved<R>(heap: &Heap, index: u32, f: impl FnOnce() -> R) -> R {
    if let Some(host) = heap.host.get() {
        return match host {
            Some(host) => host.apart(index, f),
            None => f(),
        };
    }
    let pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        Some(Some(host)) => {
            drop(pending);
            host.apart(index, f)
        }
        _ => f(),
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    let _zone = larp_tracy::zone_fine!("views: the title creates a view");
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        let resource = crate::resource::placed_desc_key(&resource);
        let desc = normalize_placed_desc(true, &desc);
        let view = View::Placed(true, resource, desc);
        placed_record(handle, &view);
    }
}

/// [`record`] of a view of placed memory: a view of per-frame memory has
/// its host view made now, by the calling thread, and its record carries
/// the slot, or it reads bytes of the fed heap and its record carries their
/// place ([`Record::carried`], `stage::carry`). `resource` and `desc` inside
/// `view` must already be normalized (`placed_desc_key` + `normalize_placed_desc`).
fn placed_record(handle: u64, view: &View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = match view {
        View::Placed(unordered, resource, desc) => words_for_placed(view, *unordered, resource, desc),
        _ => words_for(view),
    };
    let carried = stage::carry(view, i, generation);
    write_words(handle, i, generation, Some(carried));
    // With padding normalized (`normalize_placed_desc`), a new texture placed
    // where a released texture of the same shape stood gets identical record words.
    // Force `host.remake` for placed textures so the slot never keeps the old
    // texture's descriptor (which the old texture's release nulls out, causing
    // black squares at load-in). For placed buffers, use the fast written-buffer
    // mirror path (no redundant `read_record` / `view_at` / `placed_of`).
    if let Some((heap, index)) = shader_slot(handle) {
        if let Some(Some(host)) = heap.host.get() {
            if view.is_buffer() {
                host.mirror_written_buffer(
                    index,
                    handle,
                    i,
                    generation,
                    view,
                    false,
                    stage::is_carried_bytes(&carried),
                );
            } else {
                host.remake(index, handle, host::By::Write);
            }
        } else {
            mirror_slot(heap, index, handle, host::By::Write);
        }
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Overlap-safe inline copy of `count` (`1..=16`) 32-byte descriptor slots on
/// non-shader CPU heaps, avoiding CRT `memmove` / `MoveSmall4` calls.
///
/// # Safety
/// Both `[src, src + count*32)` and `[dst, dst + count*32)` must be valid readable/writable memory.
#[inline(always)]
unsafe fn copy_slots_32_inline(src: u64, dst: u64, count: u32) {
    let n = u64::from(count);
    let len = n * 32;
    // SAFETY: caller guarantees both 32*count-byte ranges are valid; overlapping
    // forward-shifted destinations (`dst > src && dst < src + len`) copy from the back.
    unsafe {
        if !(dst > src && dst < src + len) {
            for k in 0..n {
                let at = k * 32;
                let raw = ((src + at) as *const [u64; 4]).read_unaligned();
                ((dst + at) as *mut [u64; 4]).write_unaligned(raw);
            }
        } else {
            for k in (0..n).rev() {
                let at = k * 32;
                let raw = ((src + at) as *const [u64; 4]).read_unaligned();
                ((dst + at) as *mut [u64; 4]).write_unaligned(raw);
            }
        }
    }
}

/// Overlap-safe inline copy of `count` (`1..=8`) 16-byte descriptor slots on
/// non-shader CPU heaps, avoiding CRT `memmove` / `MoveSmall4` calls.
///
/// # Safety
/// Both `[src, src + count*16)` and `[dst, dst + count*16)` must be valid readable/writable memory.
#[inline(always)]
unsafe fn copy_slots_16_inline(src: u64, dst: u64, count: u32) {
    let n = u64::from(count);
    let len = n * 16;
    // SAFETY: caller guarantees both 16*count-byte ranges are valid; overlapping
    // forward-shifted destinations (`dst > src && dst < src + len`) copy from the back.
    unsafe {
        if !(dst > src && dst < src + len) {
            for k in 0..n {
                let at = k * 16;
                let raw = ((src + at) as *const [u64; 2]).read_unaligned();
                ((dst + at) as *mut [u64; 2]).write_unaligned(raw);
            }
        } else {
            for k in (0..n).rev() {
                let at = k * 16;
                let raw = ((src + at) as *const [u64; 2]).read_unaligned();
                ((dst + at) as *mut [u64; 2]).write_unaligned(raw);
            }
        }
    }
}

fn mirror_range_fallback(dst: u64, step: u64, count: u32, check_persistent: bool) -> u64 {
    let mut skipped = 0u64;
    for i in 0..u64::from(count) {
        let handle = dst + i * step;
        if check_persistent && crate::tablefill::persistent_slot(handle) {
            if let Some((h, index)) = shader_slot(handle)
                && let Some(Some(host)) = h.host.get()
            {
                host.let_go(index, handle);
                skipped += 1;
            }
        } else {
            mirror(handle, host::By::Write);
        }
    }
    skipped
}

/// Copies one contiguous descriptor run `[src, src + count*step) -> [dst, dst + count*step)`,
/// reusing a cached shader-visible heap `(start, end, heap)` across ranges of `CopyDescriptors`.
#[inline]
fn copy_run<'a>(
    count: u32,
    dst: u64,
    src: u64,
    kind: u32,
    step: u64,
    cached_heap: &mut Option<(u64, u64, &'a Heap)>,
) {
    let len = u64::from(count) * step;
    if dst == 0 || src == 0 || count == 0 || step == 0 {
        return;
    }
    let resolved = if let Some((hs, he, heap)) = *cached_heap
        && dst >= hs
        && dst < he
    {
        heap.index(dst).map(|base| (heap, base))
    } else {
        let found = shader_slot(dst);
        if let Some((heap, _)) = found {
            let hs = heap.start;
            let he = hs + u64::from(heap.desc.count) * step;
            *cached_heap = Some((hs, he, heap));
        }
        found
    };
    if resolved.is_none() && !shader_range_overlaps(dst, len) {
        // Destination is outside all shader-visible heaps (non-shader CPU heap):
        // skip striped seqlock atomics, host mirroring, and persistent-table tracking.
        if step == 32 && count <= 16 {
            // SAFETY: both ranges are `count * 32` bytes of descriptor slots the title owns.
            unsafe { copy_slots_32_inline(src, dst, count) };
        } else if step == 16 && count <= 8 {
            // SAFETY: both ranges are `count * 16` bytes of sampler descriptor slots the title owns.
            unsafe { copy_slots_16_inline(src, dst, count) };
        } else {
            // SAFETY: both ranges are `len` bytes of descriptor slots the title owns;
            // `ptr::copy` handles both disjoint and overlapping ranges cleanly.
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        }
        return;
    }
    // Slot by slot, each write counted in its stripe ([`writing`]); from
    // the last slot back where the destination overlaps the source past
    // its start, as a copy of the whole range would.
    // Fast 32-byte register copy for `VIEWS_KIND` (`step == 32`): avoids Zen 4
    // 256-bit `vmovdqu` -> 32-bit narrow store-to-load forwarding stalls when
    // mirroring the copied slot immediately below, and keeps `count == 1`
    // `[tag, i, generation]` directly in registers with zero reload from `dst`.
    let mut single_head: Option<[u32; 3]> = None;
    if step == 32 {
        if count == 1 {
            let _writing = writing(dst);
            // SAFETY: both ranges are 32-byte descriptor slots the title owns; full load
            // completes before store so intra-slot overlap is handled cleanly.
            let raw = unsafe { (src as *const [u64; 4]).read_unaligned() };
            unsafe { (dst as *mut [u64; 4]).write_unaligned(raw) };
            single_head = Some([raw[0] as u32, (raw[0] >> 32) as u32, raw[1] as u32]);
        } else if !(dst > src && dst < src + len) {
            for k in 0..u64::from(count) {
                let at = k * 32;
                let _writing = writing(dst + at);
                // SAFETY: both ranges are 32-byte descriptor slots the title owns.
                let raw = unsafe { ((src + at) as *const [u64; 4]).read_unaligned() };
                unsafe { ((dst + at) as *mut [u64; 4]).write_unaligned(raw) };
            }
        } else {
            for k in (0..u64::from(count)).rev() {
                let at = k * 32;
                let _writing = writing(dst + at);
                // SAFETY: both ranges are 32-byte descriptor slots the title owns.
                let raw = unsafe { ((src + at) as *const [u64; 4]).read_unaligned() };
                unsafe { ((dst + at) as *mut [u64; 4]).write_unaligned(raw) };
            }
        }
    } else if step == 16 {
        if count == 1 {
            let _writing = writing(dst);
            // SAFETY: both ranges are 16-byte sampler descriptor slots the title owns; full load
            // completes before store so intra-slot overlap is handled cleanly.
            let raw = unsafe { (src as *const [u64; 2]).read_unaligned() };
            unsafe { (dst as *mut [u64; 2]).write_unaligned(raw) };
        } else if !(dst > src && dst < src + len) {
            for k in 0..u64::from(count) {
                let at = k * 16;
                let _writing = writing(dst + at);
                // SAFETY: both ranges are 16-byte sampler descriptor slots the title owns.
                let raw = unsafe { ((src + at) as *const [u64; 2]).read_unaligned() };
                unsafe { ((dst + at) as *mut [u64; 2]).write_unaligned(raw) };
            }
        } else {
            for k in (0..u64::from(count)).rev() {
                let at = k * 16;
                let _writing = writing(dst + at);
                // SAFETY: both ranges are 16-byte sampler descriptor slots the title owns.
                let raw = unsafe { ((src + at) as *const [u64; 2]).read_unaligned() };
                unsafe { ((dst + at) as *mut [u64; 2]).write_unaligned(raw) };
            }
        }
    } else {
        let back = dst > src && dst < src + len;
        for k in 0..u64::from(count) {
            let at = (if back { u64::from(count) - 1 - k } else { k }) * step;
            let _writing = writing(dst + at);
            // SAFETY: both ranges are descriptor slots the title owns.
            unsafe { std::ptr::copy((src + at) as *const u8, (dst + at) as *mut u8, step as usize) };
        }
    }
    let skip_persistent_mirror = host::should_skip_persistent_mirror_run(
        kind == VIEWS_KIND,
        kind == VIEWS_KIND && crate::grc_flush::persistent_bindless_tracking_active(),
    );
    let persistent_skipped = if let Some((heap, base)) = resolved {
        if u64::from(base) + u64::from(count) <= u64::from(heap.desc.count)
            && let Some(host_opt) = heap.host.get()
        {
            if let Some(host) = host_opt {
                if let Some(head) = single_head {
                    if skip_persistent_mirror && crate::tablefill::persistent_slot(dst) {
                        host.let_go(base, dst);
                        1
                    } else {
                        host.mirror_by_discard_known(base, dst, head, host::By::Write);
                        0
                    }
                } else if skip_persistent_mirror && crate::tablefill::persistent_overlaps(dst, len) {
                    host.mirror_copied_run_discard_skip_persistent(base, dst, step, count)
                } else {
                    host.mirror_copied_run_discard(base, dst, step, count);
                    0
                }
            } else {
                0
            }
        } else {
            let check_persistent =
                skip_persistent_mirror && crate::tablefill::persistent_overlaps(dst, len);
            mirror_range_fallback(dst, step, count, check_persistent)
        }
    } else {
        let check_persistent =
            skip_persistent_mirror && crate::tablefill::persistent_overlaps(dst, len);
        mirror_range_fallback(dst, step, count, check_persistent)
    };
    if persistent_skipped != 0 {
        crate::tablefill::note_persistent_mirror_skip(persistent_skipped);
    }
    // The only writes into the title's persistent tables.
    if kind == VIEWS_KIND {
        crate::tablefill::written(dst, len);
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let _zone = larp_tracy::zone_fine!("views: the title copies views");
    let step = u64::from(increment(kind).unwrap_or(0));
    let mut cached_heap = None;
    copy_run(count, dst, src, kind, step, &mut cached_heap);
}

/// Walks paired gather/scatter descriptor ranges without heap allocation,
/// invoking `emit(count, dst, src)` for each contiguous sub-run.
#[inline]
unsafe fn walk_copy_ranges(
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    step: u64,
    mut emit: impl FnMut(u32, u64, u64),
) {
    if dst_starts.is_null() || src_starts.is_null() || dst_ranges == 0 || src_ranges == 0 {
        return;
    }
    let mut di = 0usize;
    let mut to = 0u64;
    let mut room = 0u32;
    let dst_n = dst_ranges as usize;
    let src_n = src_ranges as usize;
    for si in 0..src_n {
        // SAFETY: caller guarantees `src_starts` (and optional `src_sizes`) cover `src_n`.
        let mut from = unsafe { *src_starts.add(si) };
        let mut left = if src_sizes.is_null() { 1 } else { unsafe { *src_sizes.add(si) } };
        while left > 0 {
            while room == 0 {
                if di >= dst_n {
                    return;
                }
                // SAFETY: caller guarantees `dst_starts` (and optional `dst_sizes`) cover `dst_n`.
                to = unsafe { *dst_starts.add(di) };
                room = if dst_sizes.is_null() { 1 } else { unsafe { *dst_sizes.add(di) } };
                di += 1;
            }
            let n = left.min(room);
            emit(n, to, from);
            let bytes = u64::from(n) * step;
            to += bytes;
            from += bytes;
            room -= n;
            left -= n;
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let _zone = larp_tracy::zone_fine!("views: the title copies views");
    let Some(step) = increment(kind) else {
        return;
    };
    let step = u64::from(step);
    let mut cached_heap = None;
    // SAFETY: the title passes `dst_ranges` / `src_ranges` valid starts and optional sizes.
    unsafe {
        walk_copy_ranges(
            dst_ranges,
            dst_starts,
            dst_sizes,
            src_ranges,
            src_starts,
            src_sizes,
            step,
            |n, to, from| copy_run(n, to, from, kind, step, &mut cached_heap),
        );
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap: created");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let key = NEXT_HEAP_KEY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        key,
        desc,
        start,
        memory,
        host: std::sync::OnceLock::new(),
        pending: Default::default(),
    });
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        shader_heaps_change(|heaps| heaps.push((start, start + size, at, key)));
    }
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

/// Drops one COM reference held by the layer on a title descriptor heap.
pub(crate) fn release_heap(this: This) {
    let _ = release(this);
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod null_view_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn null_rtv_covers_all_seven_dimensions() {
        let r1 = build_null_rtv_desc(28, 2, 1, 1).unwrap();
        assert_eq!(r1.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE1D);

        let r1a = build_null_rtv_desc(28, 2, 4, 1).unwrap();
        assert_eq!(r1a.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE1DARRAY);
        assert_eq!(unsafe { r1a.Anonymous.Texture1DArray.ArraySize }, 4);

        let r2 = build_null_rtv_desc(28, 3, 1, 1).unwrap();
        assert_eq!(r2.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2D);

        let r2a = build_null_rtv_desc(28, 3, 6, 1).unwrap();
        assert_eq!(r2a.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(unsafe { r2a.Anonymous.Texture2DArray.ArraySize }, 6);

        let r2ms = build_null_rtv_desc(28, 3, 1, 4).unwrap();
        assert_eq!(r2ms.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DMS);

        let r2msa = build_null_rtv_desc(28, 3, 3, 4).unwrap();
        assert_eq!(r2msa.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY);
        assert_eq!(unsafe { r2msa.Anonymous.Texture2DMSArray.ArraySize }, 3);

        let r3 = build_null_rtv_desc(28, 4, 16, 1).unwrap();
        assert_eq!(r3.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE3D);
        assert_eq!(unsafe { r3.Anonymous.Texture3D.WSize }, 16);
    }

    #[test]
    fn null_dsv_covers_all_six_dimensions_and_rejects_3d() {
        let d1 = build_null_dsv_desc(40, 2, 1, 1).unwrap();
        assert_eq!(d1.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE1D);

        let d1a = build_null_dsv_desc(40, 2, 4, 1).unwrap();
        assert_eq!(d1a.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE1DARRAY);
        assert_eq!(unsafe { d1a.Anonymous.Texture1DArray.ArraySize }, 4);

        let d2 = build_null_dsv_desc(40, 3, 1, 1).unwrap();
        assert_eq!(d2.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2D);

        let d2a = build_null_dsv_desc(40, 3, 6, 1).unwrap();
        assert_eq!(d2a.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(unsafe { d2a.Anonymous.Texture2DArray.ArraySize }, 6);

        let d2ms = build_null_dsv_desc(40, 3, 1, 4).unwrap();
        assert_eq!(d2ms.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMS);

        let d2msa = build_null_dsv_desc(40, 3, 3, 4).unwrap();
        assert_eq!(d2msa.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY);
        assert_eq!(unsafe { d2msa.Anonymous.Texture2DMSArray.ArraySize }, 3);

        assert!(build_null_dsv_desc(40, 4, 8, 1).is_none());
    }

    #[test]
    fn parse_raw_record_decodes_empty_constant_and_staged_identically() {
        assert!(matches!(parse_raw_record(&[0, 0, 0, 0]), ParsedRecord::Empty));

        let addr = 0x1234_5678_9000u64;
        let size = 4096u32;
        let [ci, cgen] = constant_words(addr, size).expect("aligned CBV fits in record");
        let raw_cbv = [u64::from(VIEW_TAG) | (u64::from(ci) << 32), u64::from(cgen), 0, 0];
        match parse_raw_record(&raw_cbv) {
            ParsedRecord::Constant(a, s) => {
                assert_eq!(a, addr);
                assert_eq!(s, size);
            }
            _ => panic!("expected ParsedRecord::Constant"),
        }

        let raw_staged = [
            u64::from(VIEW_TAG) | (u64::from(42u32) << 32),
            u64::from(7u32) | (u64::from(11u32) << 32),
            u64::from(22u32) | (u64::from(33u32) << 32),
            u64::from(44u32) | (u64::from(55u32) << 32),
        ];
        match parse_raw_record(&raw_staged) {
            ParsedRecord::Staged(r) => {
                assert_eq!(r.i, 42);
                assert_eq!(r.generation, 7);
                assert_eq!(r.carried, [11, 22, 33, 44, 55]);
            }
            _ => panic!("expected ParsedRecord::Staged"),
        }
    }

    #[test]
    fn shape_of_normalized_matches_shape_of() {
        let mut raw_res = [0u32; 14];
        raw_res[0] = 1; // buffer
        raw_res[4] = 4096;
        let mut raw_desc = [0u32; 16];
        raw_desc[0] = 0;
        raw_desc[1] = 1; // buffer SRV
        raw_desc[2] = 0x1688;
        raw_desc[3] = 0xDEAD_BEEF; // padding word
        raw_desc[6] = 256;
        raw_desc[10] = 0x1234_5678;
        raw_desc[11] = 0x0000_0005;
        raw_desc[14] = 0xCAFE_BABE; // console tail word

        let norm_res = crate::resource::placed_desc_key(&raw_res);
        let norm_desc = normalize_placed_desc(false, &raw_desc);
        assert_eq!(
            shape_of_normalized(false, &norm_res, &norm_desc),
            shape_of(false, &raw_res, &raw_desc)
        );
    }

    #[test]
    fn walk_copy_ranges_splits_mismatched_and_zero_sized_runs() {
        let src_starts = [1000u64, 2000, 3000];
        let src_sizes = [3u32, 0, 2];
        let dst_starts = [5000u64, 6000, 7000];
        let dst_sizes = [2u32, 0, 4];
        let mut out = Vec::new();
        unsafe {
            walk_copy_ranges(
                dst_starts.len() as u32,
                dst_starts.as_ptr(),
                dst_sizes.as_ptr(),
                src_starts.len() as u32,
                src_starts.as_ptr(),
                src_sizes.as_ptr(),
                32,
                |n, to, from| out.push((n, to, from)),
            );
        }
        assert_eq!(out, vec![(2, 5000, 1000), (1, 7000, 1064), (2, 7032, 3000)]);

        // Null size arrays default to 1 descriptor per range.
        out.clear();
        unsafe {
            walk_copy_ranges(
                2,
                dst_starts.as_ptr(),
                std::ptr::null(),
                3,
                src_starts.as_ptr(),
                std::ptr::null(),
                32,
                |n, to, from| out.push((n, to, from)),
            );
        }
        assert_eq!(out, vec![(1, 5000, 1000), (1, 6000, 2000)]);
    }

    #[test]
    fn aligned_shape_words_hash_and_eq_match_shape() {
        let mut res = [0u32; 14];
        for (i, w) in res.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x1234_5679).wrapping_add(7);
        }
        let mut rest = [0u32; 10];
        for (i, w) in rest.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(13);
        }
        for unordered in [false, true] {
            let shape: Shape = (unordered, res, rest);
            let words = AlignedShapeWords::from_parts(&res, &rest);
            assert_eq!(words.to_shape(unordered), shape);
            assert_eq!(shape_hash_words(unordered, &words), shape_hash(&shape));
            assert!(aligned_words_eq(&words, &words));
            let mut mutated = words;
            mutated.0[23] ^= 1;
            assert!(!aligned_words_eq(&words, &mutated));
            let h = shape_hash(&shape);
            hot_shape_put(h, &shape, 42);
            assert_eq!(hot_shape_lookup_aligned(h, unordered, &words), Some(42));
            assert_eq!(hot_shape_lookup(h, &shape), Some(42));
            assert_eq!(hot_shape_lookup_aligned(h, !unordered, &words), None);
        }
        // Verify scalarized `load_placed_buffer_srv_lanes` + `shape_hash_u64s` + `hot_shape_lookup_u64s`.
        let mut buf_res = res;
        buf_res[0] = 1;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest);
        desc[1] = 1;
        desc[10] = 0xDEAD_BEEF;
        desc[11] = 0x0000_0001;
        // SAFETY: `buf_res` has 14 `u32`s (`buf_res[0] == 1`) and `desc` has 16 (`desc[1] == 1`).
        let (lanes, addr) = unsafe { load_placed_buffer_srv_lanes(buf_res.as_ptr(), desc.as_ptr()) };
        assert_eq!(addr, 0x0000_0001_DEAD_BEEF);
        let expected = AlignedShapeWords::from_u64s(lanes);
        let mut norm_res = buf_res;
        norm_res[1] = 0;
        norm_res[13] = 0;
        let mut norm_rest = rest;
        norm_rest[1] = 1;
        norm_rest[3] = 0;
        norm_rest[9] = 0;
        assert_eq!(expected.0, AlignedShapeWords::from_parts(&norm_res, &norm_rest).0);
        let bh = shape_hash(&(false, norm_res, norm_rest));
        assert_eq!(shape_hash_u64s(false, &lanes), bh);
        hot_shape_put(bh, &(false, norm_res, norm_rest), 77);
        assert_eq!(hot_shape_lookup_u64s(bh, false, &lanes), Some(77));
        assert_eq!(hot_shape_lookup_u64s(bh, true, &lanes), None);
        assert_eq!(lanes_to_words24(&lanes), expected.0);
    }

    #[test]
    fn load_placed_buffer_srv_lanes_matches_across_all_alignments() {
        #[repr(align(64))]
        struct Buf([u8; 256]);
        let res_words: [u32; 14] = [
            1,
            0xAAAA_BBBB,
            0,
            u32::MAX,
            0x8000_0000,
            0x7FFF_FFFF,
            0xDEAD_BEEF,
            0xCAFE_BABE,
            0xFFFF_FFFE,
            1,
            0x0123_4567,
            0x89AB_CDEF,
            0xF00D_FACE,
            0x5555_5555,
        ];
        let desc_words: [u32; 16] = [
            0x1357_9BDF,
            1,
            0x8000_0001,
            0x9999_9999,
            u32::MAX,
            u32::MAX,
            0,
            0x8000_0000,
            0xFFFF_FFFE,
            0x7777_7777,
            0xFEDC_BA98,
            0x7654_3210,
            0x1111_1111,
            0x2222_2222,
            0x3333_3333,
            0x4444_4444,
        ];
        let pack = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
        let expected_lanes = [
            1u64,
            pack(res_words[2], res_words[3]),
            pack(res_words[4], res_words[5]),
            pack(res_words[6], res_words[7]),
            pack(res_words[8], res_words[9]),
            pack(res_words[10], res_words[11]),
            u64::from(res_words[12]),
            pack(desc_words[0], 1),
            u64::from(desc_words[2]),
            pack(desc_words[4], desc_words[5]),
            pack(desc_words[6], desc_words[7]),
            u64::from(desc_words[8]),
        ];
        let expected_addr = pack(desc_words[10], desc_words[11]);

        let mut res_buf = Buf([0xCC; 256]);
        let mut desc_buf = Buf([0xDD; 256]);
        // Cover mod 16 = 0/4/8/12, explicit 64B cache-line-crossing offsets (52/56/60), and unaligned offsets.
        let offsets = [0usize, 4, 8, 12, 52, 56, 60, 1, 3, 5, 7];
        for &ro in &offsets {
            for &doff in &offsets {
                let rp = unsafe { res_buf.0.as_mut_ptr().add(ro) };
                let dp = unsafe { desc_buf.0.as_mut_ptr().add(doff) };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        res_words.as_ptr().cast::<u8>(),
                        rp,
                        std::mem::size_of_val(&res_words),
                    );
                    std::ptr::copy_nonoverlapping(
                        desc_words.as_ptr().cast::<u8>(),
                        dp,
                        std::mem::size_of_val(&desc_words),
                    );
                    let (lanes, addr) = load_placed_buffer_srv_lanes(rp.cast::<u32>(), dp.cast::<u32>());
                    assert_eq!(lanes, expected_lanes, "lanes mismatch ro={ro} doff={doff}");
                    assert_eq!(addr, expected_addr, "addr mismatch ro={ro} doff={doff}");
                }
            }
        }
        #[cfg(target_endian = "little")]
        {
            let mask = DESC_ALIGN_SEEN.load(std::sync::atomic::Ordering::Relaxed);
            let want = ALIGN_SEEN_SRV_8 | ALIGN_SEEN_SRV_4 | ALIGN_SEEN_SRV_UNALIGN;
            assert_eq!(mask & want, want, "expected all SRV alignment paths seen, mask={mask:#x}");
        }
    }

    #[test]
    fn read_words_matches_across_all_alignments_and_sizes() {
        #[repr(align(64))]
        struct Buf([u8; 256]);
        let words: [u32; 8] = [
            0,
            u32::MAX,
            0x8000_0000,
            0x7FFF_FFFF,
            0xDEAD_BEEF,
            0xCAFE_BABE,
            0x0123_4567,
            0xFFFF_FFFE,
        ];
        let mut buf = Buf([0xAA; 256]);
        let offsets = [0usize, 4, 8, 12, 16, 52, 56, 60, 1, 3, 5];
        for &off in &offsets {
            let p = unsafe { buf.0.as_mut_ptr().add(off) };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    p,
                    std::mem::size_of_val(&words),
                );
            }
            let h = p as u64;
            assert_eq!(read_words::<1>(h), [words[0]], "N=1 off={off}");
            assert_eq!(read_words::<3>(h), [words[0], words[1], words[2]], "N=3 off={off}");
            assert_eq!(
                read_words::<5>(h),
                [words[0], words[1], words[2], words[3], words[4]],
                "N=5 off={off}"
            );
            assert_eq!(read_words::<8>(h), words, "N=8 off={off}");
        }
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        {
            let mask = DESC_ALIGN_SEEN.load(std::sync::atomic::Ordering::Relaxed);
            let want = ALIGN_SEEN_RW_16 | ALIGN_SEEN_RW_8 | ALIGN_SEEN_RW_4 | ALIGN_SEEN_RW_UNALIGN;
            assert_eq!(mask & want, want, "expected all read_words alignment paths seen, mask={mask:#x}");
        }
    }

    #[test]
    fn copy_slots_32_inline_handles_disjoint_and_overlapping() {
        for count in 1u32..=16 {
            for (src_off, dst_off) in [(0usize, 16), (16, 0), (4, 2), (2, 4), (3, 3)] {
                let mut init = [[0u64; 4]; 32];
                for (i, slot) in init.iter_mut().enumerate() {
                    let b = (i as u64 + 1) * 0x0101_0101_0000_0000;
                    *slot = [b | 1, b | 2, b | 3, b | 4];
                }
                let mut got = init;
                let mut want = init;
                let src = got.as_ptr().cast::<u8>() as u64 + (src_off as u64) * 32;
                let dst = got.as_mut_ptr().cast::<u8>() as u64 + (dst_off as u64) * 32;
                // SAFETY: `src_off + count <= 32` and `dst_off + count <= 32`.
                unsafe {
                    copy_slots_32_inline(src, dst, count);
                    std::ptr::copy(
                        want.as_ptr().add(src_off),
                        want.as_mut_ptr().add(dst_off),
                        count as usize,
                    );
                }
                assert_eq!(got, want, "count={count} src={src_off} dst={dst_off}");
            }
        }
    }

    #[test]
    fn copy_slots_16_inline_handles_disjoint_and_overlapping() {
        for count in 1u32..=8 {
            for (src_off, dst_off) in [(0usize, 8), (8, 0), (4, 2), (2, 4), (3, 3)] {
                let mut init = [[0u64; 2]; 16];
                for (i, slot) in init.iter_mut().enumerate() {
                    let b = (i as u64 + 1) * 0x0101_0101_0000_0000;
                    *slot = [b | 1, b | 2];
                }
                let mut got = init;
                let mut want = init;
                let src = got.as_ptr().cast::<u8>() as u64 + (src_off as u64) * 16;
                let dst = got.as_mut_ptr().cast::<u8>() as u64 + (dst_off as u64) * 16;
                // SAFETY: `src_off + count <= 16` and `dst_off + count <= 16`.
                unsafe {
                    copy_slots_16_inline(src, dst, count);
                    std::ptr::copy(
                        want.as_ptr().add(src_off),
                        want.as_mut_ptr().add(dst_off),
                        count as usize,
                    );
                }
                assert_eq!(got, want, "count={count} src={src_off} dst={dst_off}");
            }
        }
    }

    #[test]
    fn view_list_reclaims_empty_pages_lowest_first_without_aba() {
        let mk = |n: u64| View::Constant(n << 50, 256);
        let mut list = ViewList::with_policy(true, 1, VIEW_PAGE);
        let total = VIEW_PAGE * 4 + 3;
        let made: Vec<(u32, u32)> = (0..total as u64).map(|n| list.add(mk(n))).collect();
        assert_eq!(list.pages_held(), 5);
        assert_eq!(list.len(), total);
        let peak_bytes = list.bytes();

        // Double-bump slot 0 on page 2 before freeing pages 1 and 2.
        let p2 = VIEW_PAGE * 2;
        assert!(!list.remove(made[p2].0));
        let (reused, g_reused) = list.add(mk(99_999));
        assert_eq!(reused, p2 as u32);
        assert_eq!(g_reused, 2);

        // Free page 0 (kept), page 1 (becomes 1st spare), page 2 (evicts page 1 to Given).
        for &(i, _) in &made[..VIEW_PAGE * 3] {
            list.remove(i);
        }
        assert_eq!(list.pages_held(), 4, "page 0 kept, page 2 spare, page 1 given back, pages 3-4 live");
        assert!(list.bytes() < peak_bytes);
        assert!(matches!(list.pages[1], ViewPage::Given(_)));
        assert!(matches!(list.pages[2], ViewPage::Made { live: 0, held: true, .. }));

        // Freeing page 3 evicts page 2 (whose top generation is 3 > 2).
        for &(i, _) in &made[VIEW_PAGE * 3..VIEW_PAGE * 4] {
            list.remove(i);
        }
        assert_eq!(list.pages_held(), 3);
        assert!(matches!(list.pages[2], ViewPage::Given((_, 3))));

        // Tail live entries on page 4 remain untouched at original indices/generations.
        for &(i, g) in &made[VIEW_PAGE * 4..] {
            assert_eq!(list.get(i).map(|(_, cg)| cg), Some(g));
        }

        // Iterator matches `keptsweep`'s `|&(_, g)| g` contract and exposes elevated generations.
        let gens: Vec<u32> = list.iter().map(|&(_, g)| g).collect();
        assert_eq!(gens.len(), total);
        assert_eq!(gens[p2], 3);
        assert_ne!(gens[p2], made[p2].1);
        assert_ne!(gens[p2], g_reused);

        // Page with a `placed_free` held entry stays pinned until `reuse_held` restores it.
        let mut held_list = ViewList::with_policy(true, 0, 0);
        let (a, ga) = held_list.add(mk(1));
        held_list.remove_held(a);
        assert!(held_list.get(a).is_none());
        assert_eq!(held_list.free_len(), 0);
        assert_eq!(held_list.pages_held(), 1);
        // Normal `add` must not hand out `a` while owned by `placed_free`.
        let (b, _) = held_list.add(mk(2));
        assert_eq!(b, 1);
        let (ra, gra) = held_list.reuse_held(a, mk(3));
        assert_eq!(ra, a);
        assert_ne!(gra, ga);
        assert!(!held_list.remove(ra));
        assert!(held_list.remove(b));
        assert_eq!(held_list.pages_held(), 0);

        // Re-allocating after `Given` starts at or above the page's prior max generation (0 ABA).
        let (na, gna) = held_list.add(mk(4));
        assert_eq!(na, 0);
        assert!(gna > gra);
        assert_ne!(gna, ga);

        // `give_back = false` keeps emptied pages allocated.
        let mut keep_list = ViewList::with_policy(false, 0, 0);
        let (k0, _) = keep_list.add(mk(5));
        assert!(!keep_list.remove(k0));
        assert_eq!(keep_list.pages_held(), 1);

        // Generation wrap-around pins the page instead of collapsing to `Given`.
        let mut wrap_list = ViewList::with_policy(true, 0, 0);
        let (w, _) = wrap_list.add(mk(10));
        if let ViewPage::Made { gens, top, .. } = &mut wrap_list.pages[0] {
            gens[w as usize].1 = GENERATIONS;
            *top = GENERATIONS;
        }
        assert!(!wrap_list.remove(w));
        assert_eq!(wrap_list.pages_held(), 1);
    }

    #[test]
    fn hot_shape_direct_mapped_detects_single_bit_diffs_and_aligned_shape_roundtrips() {
        let mut raw_res = [0u32; 14];
        raw_res[0] = 1;
        raw_res[4] = 4096;
        let mut raw_desc = [0u32; 16];
        raw_desc[0] = 41;
        raw_desc[1] = 1;
        raw_desc[2] = 5768;
        raw_desc[6] = 1024;
        raw_desc[8] = 1;
        raw_desc[10] = 0x1000;
        let (lanes, addr) = unsafe { load_placed_buffer_srv_lanes(raw_res.as_ptr(), raw_desc.as_ptr()) };
        assert_eq!(addr, 0x1000);
        let h = shape_hash_u64s(false, &lanes);
        let words = AlignedShapeWords::from_u64s(lanes);
        let shape = words.to_shape(false);
        assert_eq!(h, shape_hash(&shape));
        hot_shape_put(h, &shape, 777);
        assert_eq!(hot_shape_lookup_u64s(h, false, &lanes), Some(777));
        assert_eq!(hot_shape_lookup_u64s(h, true, &lanes), None);
        for lane in 0..12 {
            let mut flipped = lanes;
            flipped[lane] ^= 1u64 << 17;
            assert_eq!(hot_shape_lookup_u64s(h, false, &flipped), None, "lane {lane} mismatch must miss");
        }
        // Two distinct indices across the 128-entry direct-mapped table coexist without evicting each other.
        let mut lanes2 = lanes;
        lanes2[10] ^= 0x5555;
        let shape2 = AlignedShapeWords::from_u64s(lanes2).to_shape(false);
        let h2 = h.wrapping_add(64); // collides in a 64-entry table, distinct in 128-entry direct-mapped
        hot_shape_put(h2, &shape2, 888);
        assert_eq!(hot_shape_lookup_u64s(h, false, &lanes), Some(777));
        assert_eq!(hot_shape_lookup_u64s(h2, false, &lanes2), Some(888));
        // `AlignedShape` stores `words` at offset 0 (64B-aligned) and publishes once lock-free.
        let entry = AlignedShape::new();
        assert!(entry.get().is_none());
        entry.set_once(false, words);
        let (got_words, got_u) = entry.get().expect("published AlignedShape");
        assert!(!got_u);
        assert!(aligned_words_eq(got_words, &words));
        assert_eq!(got_words.split_parts(), (&shape.1, &shape.2));
    }

    #[test]
    fn fast_buf_shape_cache_exact_equivalence_and_guards() {
        assert!(!fast_buf_shape_setting(Some("0")));
        assert!(!fast_buf_shape_setting(Some(" false ")));
        assert!(!fast_buf_shape_setting(Some("OFF")));
        assert!(fast_buf_shape_setting(Some("1")));
        assert!(fast_buf_shape_setting(None));

        let mut raw_res = [0u32; 14];
        raw_res[0] = 1; // BUFFER
        raw_res[2] = 0x1_0000; // alignment lo
        raw_res[4] = 8192; // width lo
        raw_res[6] = 1; // height
        raw_res[7] = 0x0001_0001; // depth=1, mips=1
        raw_res[8] = 0; // format=UNKNOWN
        raw_res[9] = 1; // sample_count
        raw_res[10] = 0; // sample_quality
        raw_res[11] = 1; // layout=ROW_MAJOR
        raw_res[12] = 0x4; // resource flags
        let mut raw_desc = [0u32; 16];
        raw_desc[0] = 41; // R32_TYPELESS
        raw_desc[1] = 1; // BUFFER
        raw_desc[2] = 5768; // component mapping
        raw_desc[4] = 16; // first_element lo
        raw_desc[6] = 2048; // num_elements
        raw_desc[7] = 0; // stride
        raw_desc[8] = 1; // RAW
        raw_desc[10] = 0x2000;

        let (lanes, _) = unsafe { load_placed_buffer_srv_lanes(raw_res.as_ptr(), raw_desc.as_ptr()) };
        assert!(is_std_buf_srv_lanes(&lanes));
        assert_eq!(
            std_buf_srv_lanes_from_packed(
                lanes[1],
                lanes[2],
                lanes[9],
                lanes[10],
                pack_buf_rf_fmt(&lanes),
                pack_buf_mp_df(&lanes),
            ),
            lanes
        );

        // Any deviation in standard D3D12 buffer invariant lanes must reject to `HOT_SHAPES`.
        for fixed_lane in 3..=5 {
            let mut nonstd = lanes;
            nonstd[fixed_lane] ^= 1;
            assert!(!is_std_buf_srv_lanes(&nonstd), "lane {fixed_lane} must reject non-std buffer");
        }

        // Empty slot misses, shape number 0 hits (`stored == 1`).
        let idx = buf_hot_shape_index(&lanes);
        unsafe { *hot_buf_shapes_ptr().add(idx) = BufHotShapeSet::EMPTY };
        assert_eq!(hot_buf_shape_lookup(idx, &lanes), None);
        hot_buf_shape_put(idx, &lanes, 0);
        assert_eq!(hot_buf_shape_lookup(idx, &lanes), Some(0));

        // Every single variable word across all 18 variable u32s must miss when flipped by 1 bit.
        let variable_bits: &[(usize, u64)] = &[
            (1, 1),
            (1, 1 << 32),
            (2, 1),
            (2, 1 << 32),
            (6, 1),
            (7, 1),
            (8, 1),
            (9, 1),
            (9, 1 << 32),
            (10, 1),
            (10, 1 << 32),
            (11, 1),
        ];
        for &(lane, bit) in variable_bits {
            let mut flipped = lanes;
            flipped[lane] ^= bit;
            assert_eq!(
                hot_buf_shape_lookup(idx, &flipped),
                None,
                "variable lane {lane} bit {bit:#x} mismatch must miss"
            );
        }

        // Stage 0 counter increments cleanly across batch flush.
        let before = FAST_BUF_SHAPE_HITS.load(std::sync::atomic::Ordering::Relaxed);
        flush_fast_buf_shape_hits(1);
        assert!(FAST_BUF_SHAPE_HITS.load(std::sync::atomic::Ordering::Relaxed) >= before + 1);

        // Packed slot lookup matches `hot_buf_shape_lookup` and `placed_buffer_shape_words`
        // rejects non-PLACED kinds cleanly.
        let slot = unsafe { &(*hot_buf_shapes_ptr().add(idx)).0[0] };
        let rf_fmt = pack_buf_rf_fmt(&lanes);
        let mp_df = pack_buf_mp_df(&lanes);
        assert_eq!(
            unsafe { hot_buf_shape_lookup_slot(slot, lanes[1], lanes[2], lanes[9], lanes[10], rf_fmt, mp_df) },
            Some(0)
        );
        assert_eq!(
            unsafe { hot_buf_shape_lookup_slot(slot, lanes[1] ^ 1, lanes[2], lanes[9], lanes[10], rf_fmt, mp_df) },
            None
        );
        assert!(placed_buffer_shape_words(0, CONSTANT << KIND_SHIFT).is_none());
        assert!(placed_buffer_shape_words(0, 1).is_none());
    }

    #[test]
    fn hot_buf_shapes_two_way_handles_collisions_mru_and_eviction() {
        assert_eq!(std::mem::size_of::<[BufHotShapeSet; HOT_BUF_SHAPES_SETS]>(), 16_384);
        assert_eq!(draw_cpu_opt_setting(None), true);
        assert_eq!(draw_cpu_opt_setting(Some("0")), false);
        assert_eq!(draw_cpu_opt_setting(Some("off")), false);
        assert_eq!(draw_cpu_opt_setting(Some("1")), true);
        let make = |width: u64| -> [u64; 12] {
            [
                1,
                0,
                width,
                STD_BUF_LANE3,
                STD_BUF_LANE4,
                STD_BUF_LANE5,
                1,
                0x0001_0001,
                0,
                0,
                16 | (4u64 << 32),
                1,
            ]
        };
        let target_idx = buf_hot_shape_index(&make(256));
        let mut colliding = Vec::new();
        for step in 1u64..100_000 {
            let cand = make(256 + step * 16);
            if buf_hot_shape_index(&cand) == target_idx {
                colliding.push(cand);
                if colliding.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(colliding.len(), 3, "failed to find 3 colliding buffer shapes");
        let (a, b, c) = (colliding[0], colliding[1], colliding[2]);
        unsafe { *hot_buf_shapes_ptr().add(target_idx) = BufHotShapeSet::EMPTY };
        let way1_before = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::BufShapeWay1 as usize]
            .load(std::sync::atomic::Ordering::Relaxed);
        hot_buf_shape_put(target_idx, &a, 10);
        hot_buf_shape_put(target_idx, &b, 20);
        if draw_cpu_opt_enabled() {
            // Both A (way 1) and B (way 0) hit without evicting each other.
            assert_eq!(hot_buf_shape_lookup(target_idx, &b), Some(20));
            assert_eq!(hot_buf_shape_lookup(target_idx, &a), Some(10));
            // Same-shape update of A (now MRU way 0) must keep B in way 1.
            hot_buf_shape_put(target_idx, &a, 11);
            assert_eq!(hot_buf_shape_lookup(target_idx, &b), Some(20));
            // B was just promoted to way 0; A is way 1. Inserting C keeps B and evicts A.
            hot_buf_shape_put(target_idx, &c, 30);
            assert_eq!(hot_buf_shape_lookup(target_idx, &c), Some(30));
            assert_eq!(hot_buf_shape_lookup(target_idx, &b), Some(20));
            assert_eq!(hot_buf_shape_lookup(target_idx, &a), None);
            assert!(
                DRAW_CPU_OPT_COUNTS[DrawCpuOpt::BufShapeWay1 as usize]
                    .load(std::sync::atomic::Ordering::Relaxed)
                    >= way1_before || DRAW_CPU_OPT_TLS.with(|t| t[DrawCpuOpt::BufShapeWay1 as usize].get() > 0)
            );
        } else {
            assert_eq!(hot_buf_shape_lookup(target_idx, &b), Some(20));
            assert_eq!(hot_buf_shape_lookup(target_idx, &a), None);
        }
    }

    #[test]
    fn hot_buf_shapes_one_bit_mru_matches_swap_lru_reference() {
        assert_eq!(std::mem::size_of::<BufHotShapeSlot>(), 64);
        assert_eq!(std::mem::align_of::<BufHotShapeSlot>(), 64);
        assert_eq!(std::mem::size_of::<BufHotShapeSet>(), 128);
        assert_eq!(std::mem::align_of::<BufHotShapeSet>(), 64);
        assert_eq!(std::mem::size_of::<[BufHotShapeSet; HOT_BUF_SHAPES_SETS]>(), 16_384);

        let make = |width: u64| -> [u64; 12] {
            [
                1,
                0,
                width,
                STD_BUF_LANE3,
                STD_BUF_LANE4,
                STD_BUF_LANE5,
                1,
                0x0001_0001,
                0,
                0,
                16 | (4u64 << 32),
                1,
            ]
        };
        let target_idx = buf_hot_shape_index(&make(512));
        let mut keys = Vec::new();
        for step in 1u64..100_000 {
            let cand = make(512 + step * 16);
            if buf_hot_shape_index(&cand) == target_idx {
                keys.push(cand);
                if keys.len() == 4 {
                    break;
                }
            }
        }
        assert_eq!(keys.len(), 4, "failed to find 4 colliding buffer shapes");
        if !draw_cpu_opt_enabled() {
            return;
        }

        // Reference swap-based 2-way LRU: index 0 = MRU, index 1 = LRU.
        let mut ref_set: [Option<([u64; 12], u32)>; 2] = [None, None];
        let ref_lookup = |s: &mut [Option<([u64; 12], u32)>; 2], k: &[u64; 12]| -> Option<u32> {
            if let Some((rk, rv)) = s[0]
                && rk == *k
            {
                return Some(rv);
            }
            if let Some((rk, rv)) = s[1]
                && rk == *k
            {
                s.swap(0, 1);
                return Some(rv);
            }
            None
        };
        let ref_put = |s: &mut [Option<([u64; 12], u32)>; 2], k: [u64; 12], v: u32| {
            if !(matches!(s[0], Some((rk, _)) if rk == k)) {
                s[1] = s[0];
            }
            s[0] = Some((k, v));
        };

        unsafe { *hot_buf_shapes_ptr().add(target_idx) = BufHotShapeSet::EMPTY };
        let mru_bit = || unsafe { (*hot_buf_shapes_ptr().add(target_idx)).0[0].mru };

        // Explicit transitions: way-0 hit, way-1 hit, repeated MRU hits leave `mru` steady,
        // same-key overwrites on both ways, and evictions when mru == 0 and mru == 1.
        hot_buf_shape_put(target_idx, &keys[0], 1);
        ref_put(&mut ref_set, keys[0], 1);
        assert_eq!(mru_bit(), 0);

        hot_buf_shape_put(target_idx, &keys[1], 2);
        ref_put(&mut ref_set, keys[1], 2);
        assert_eq!(mru_bit(), 1);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[1]), ref_lookup(&mut ref_set, &keys[1]));
        assert_eq!(mru_bit(), 1);

        // Overwrite way-1 entry (keys[1]) while way 1 is MRU -> stays MRU, preserves keys[0].
        hot_buf_shape_put(target_idx, &keys[1], 22);
        ref_put(&mut ref_set, keys[1], 22);
        assert_eq!(mru_bit(), 1);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[0]), ref_lookup(&mut ref_set, &keys[0]));
        assert_eq!(mru_bit(), 0);

        // Overwrite way-1 entry (keys[1]) while way 0 is MRU -> promotes keys[1] to MRU.
        hot_buf_shape_put(target_idx, &keys[1], 23);
        ref_put(&mut ref_set, keys[1], 23);
        assert_eq!(mru_bit(), 1);

        // Eviction while mru == 1 replaces way 0 (keys[0]) and marks way 0 as MRU.
        hot_buf_shape_put(target_idx, &keys[2], 3);
        ref_put(&mut ref_set, keys[2], 3);
        assert_eq!(mru_bit(), 0);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[0]), None);
        assert_eq!(ref_lookup(&mut ref_set, &keys[0]), None);

        // Eviction while mru == 0 replaces way 1 (keys[1]) and marks way 1 as MRU.
        hot_buf_shape_put(target_idx, &keys[3], 4);
        ref_put(&mut ref_set, keys[3], 4);
        assert_eq!(mru_bit(), 1);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[1]), None);
        assert_eq!(ref_lookup(&mut ref_set, &keys[1]), None);

        // 256-step deterministic fuzz against swap-LRU reference.
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        for step in 0u32..256 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let k_idx = ((rng >> 32) as usize) & 3;
            if (rng & 3) == 0 {
                let val = 100 + step;
                hot_buf_shape_put(target_idx, &keys[k_idx], val);
                ref_put(&mut ref_set, keys[k_idx], val);
            } else {
                let got = hot_buf_shape_lookup(target_idx, &keys[k_idx]);
                let want = ref_lookup(&mut ref_set, &keys[k_idx]);
                assert_eq!(got, want, "step {step} key {k_idx} diverged from swap LRU");
            }
            assert!(mru_bit() <= 1, "mru bit out of range");
        }

        // Invalidation of way 0 leaves way 1 live; next insert refills way 0 without evicting way 1.
        unsafe { *hot_buf_shapes_ptr().add(target_idx) = BufHotShapeSet::EMPTY };
        hot_buf_shape_put(target_idx, &keys[0], 70);
        hot_buf_shape_put(target_idx, &keys[1], 71);
        unsafe { (*hot_buf_shapes_ptr().add(target_idx)).0[0].stored = 0 };
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[0]), None);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[1]), Some(71));
        hot_buf_shape_put(target_idx, &keys[2], 72);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[1]), Some(71));
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[2]), Some(72));

        // Invalidation of way 1 leaves way 0 live; next insert refills way 1 without evicting way 0.
        unsafe { (*hot_buf_shapes_ptr().add(target_idx)).0[1].stored = 0 };
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[1]), None);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[2]), Some(72));
        hot_buf_shape_put(target_idx, &keys[3], 73);
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[2]), Some(72));
        assert_eq!(hot_buf_shape_lookup(target_idx, &keys[3]), Some(73));
    }

    #[test]
    fn load_placed_std_buf_srv_packed_matches_lanes_across_alignments() {
        let base_res: [u32; 14] = [
            1, 0, 0x0001_0000, 0x0000_0002, 0x0010_0000, 0x0000_0003, 1, 0x0001_0001, 0, 1, 0, 1,
            0x0000_0005, 0,
        ];
        let shapes: &[(u32, u32, u32, u32, u32, u32, u32, u32, u32, u32)] = &[
            // (format, mapping, fe_lo, fe_hi, num_el, stride, d_flags, addr_lo, addr_hi, r_flags)
            (41, 5768, 16, 0, 2048, 0, 1, 0x2000, 0x1, 0x4),
            (0, 5768, 0x8000_0010, 0x2, 4096, 64, 0, 0x1234_5678, 0x3, 0x0),
            (28, 0x1234, 7, 0x5, 1024, 16, 2, 0x0000_0000, 0x0, 0x10),
        ];

        #[repr(align(64))]
        struct AlignedBuf([u8; 160]);
        let mut res_buf = AlignedBuf([0u8; 160]);
        let mut desc_buf = AlignedBuf([0u8; 160]);
        let offsets = [0usize, 4, 8, 12, 1, 2, 3, 5];

        for &(fmt, map, fe_lo, fe_hi, num_el, stride, d_flags, addr_lo, addr_hi, r_flags) in shapes {
            let mut raw_res = base_res;
            raw_res[12] = r_flags;
            let raw_desc: [u32; 16] = [
                fmt, 1, map, 0, fe_lo, fe_hi, num_el, stride, d_flags, 0, addr_lo, addr_hi, 0, 0,
                0, 0,
            ];
            for &ro in &offsets {
                for &d_off in &offsets {
                    // SAFETY: buffers are 160 bytes; max offset 12 + 64 = 76 <= 160.
                    let rp = unsafe { res_buf.0.as_mut_ptr().add(ro) };
                    let dp = unsafe { desc_buf.0.as_mut_ptr().add(d_off) };
                    unsafe {
                        std::ptr::copy_nonoverlapping(raw_res.as_ptr().cast::<u8>(), rp, 56);
                        std::ptr::copy_nonoverlapping(raw_desc.as_ptr().cast::<u8>(), dp, 64);
                        let (want_lanes, want_addr) =
                            load_placed_buffer_srv_lanes(rp.cast::<u32>(), dp.cast::<u32>());
                        let got = load_placed_std_buf_srv_packed(rp.cast::<u32>(), dp.cast::<u32>())
                            .expect("standard buffer must succeed");
                        assert_eq!(got.align, want_lanes[1], "ro={ro} do={d_off}");
                        assert_eq!(got.width, want_lanes[2], "ro={ro} do={d_off}");
                        assert_eq!(got.first_element, want_lanes[9], "ro={ro} do={d_off}");
                        assert_eq!(got.num_elements_stride, want_lanes[10], "ro={ro} do={d_off}");
                        assert_eq!(got.rf_fmt, pack_buf_rf_fmt(&want_lanes), "ro={ro} do={d_off}");
                        assert_eq!(got.mp_df, pack_buf_mp_df(&want_lanes), "ro={ro} do={d_off}");
                        assert_eq!(got.address, want_addr, "ro={ro} do={d_off}");
                        assert_eq!(
                            std_buf_srv_lanes_from_packed(
                                got.align,
                                got.width,
                                got.first_element,
                                got.num_elements_stride,
                                got.rf_fmt,
                                got.mp_df,
                            ),
                            want_lanes,
                            "ro={ro} do={d_off}"
                        );
                        let [i, g] = placed_words(1, want_addr);
                        assert_eq!(
                            stage::carry_placed_buffer_srv_std(
                                got.align,
                                got.width,
                                got.first_element,
                                got.num_elements_stride,
                                got.rf_fmt,
                                got.mp_df,
                                got.address,
                                i,
                                g,
                            ),
                            stage::carry_placed_buffer_srv_lanes(&want_lanes, want_addr, i, g),
                            "ro={ro} do={d_off}"
                        );
                    }
                }
            }
        }

        // Every invariant word in r3..r5 (raw_res[6..12]) must reject with Err(true),
        // and high address bits must reject with Err(false), across 8B/4B/unaligned offsets.
        let mut raw_desc: [u32; 16] = [41, 1, 5768, 0, 16, 0, 2048, 0, 1, 0, 0x2000, 0, 0, 0, 0, 0];
        for &off in &[0usize, 4, 1] {
            let rp = unsafe { res_buf.0.as_mut_ptr().add(off) };
            let dp = unsafe { desc_buf.0.as_mut_ptr().add(off) };
            for inv_word in 6..12 {
                let mut bad_res = base_res;
                bad_res[inv_word] ^= 1;
                unsafe {
                    std::ptr::copy_nonoverlapping(bad_res.as_ptr().cast::<u8>(), rp, 56);
                    std::ptr::copy_nonoverlapping(raw_desc.as_ptr().cast::<u8>(), dp, 64);
                    assert_eq!(
                        load_placed_std_buf_srv_packed(rp.cast::<u32>(), dp.cast::<u32>()),
                        Err(true),
                        "inv_word={inv_word} off={off}"
                    );
                }
            }
            let high_addr = 1u64 << PLACED_ADDRESS_BITS;
            raw_desc[10] = high_addr as u32;
            raw_desc[11] = (high_addr >> 32) as u32;
            unsafe {
                std::ptr::copy_nonoverlapping(base_res.as_ptr().cast::<u8>(), rp, 56);
                std::ptr::copy_nonoverlapping(raw_desc.as_ptr().cast::<u8>(), dp, 64);
                assert_eq!(
                    load_placed_std_buf_srv_packed(rp.cast::<u32>(), dp.cast::<u32>()),
                    Err(false),
                    "high_addr off={off}"
                );
            }
            raw_desc[10] = 0x2000;
            raw_desc[11] = 0;
        }
    }

    #[test]
    fn shader_slot_tls_hint_hits_and_invalidates_on_new_snapshot() {
        let make_heap = |start: u64, key: usize| -> Box<Heap> {
            Box::new(Heap {
                object: Object::new(&FUNCTIONS),
                key,
                desc: HeapDesc {
                    kind: VIEWS_KIND,
                    count: 16,
                    flags: SHADER_VISIBLE,
                    nodes: 0,
                },
                start,
                memory: None,
                host: std::sync::OnceLock::new(),
                pending: std::sync::Mutex::new(PendingWrites::default()),
            })
        };
        let start = 0x0000_7E00_0000_0000u64;
        let end = start + 16 * 32;
        let heap1 = make_heap(start, 0x7FFF_FFFF_FFFF_1001usize);
        let heap2 = make_heap(start, 0x7FFF_FFFF_FFFF_1002usize);
        let entry1 = (start, end, std::ptr::from_ref(&*heap1) as usize, heap1.key);
        let entry2 = (start, end, std::ptr::from_ref(&*heap2) as usize, heap2.key);
        struct Cleanup(usize, usize);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                shader_heaps_change(|v| v.retain(|x| x.3 != self.0 && x.3 != self.1));
            }
        }
        let _cleanup = Cleanup(heap1.key, heap2.key);

        shader_heaps_change(|v| v.push(entry1));
        let (h1, idx1) = shader_slot(start + 64).expect("heap1 must resolve");
        assert_eq!(h1.key, heap1.key);
        assert_eq!(idx1, 2);
        // Second lookup against the same snapshot hits TLS hint.
        let before = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::TlsHeapHit as usize]
            .load(std::sync::atomic::Ordering::Relaxed);
        let before_tls = DRAW_CPU_OPT_TLS.with(|t| t[DrawCpuOpt::TlsHeapHit as usize].get());
        for _ in 0..8 {
            let (h, idx) = shader_slot(start + 96).expect("heap1 repeat must resolve");
            assert_eq!(h.key, heap1.key);
            assert_eq!(idx, 3);
        }
        if draw_cpu_opt_enabled() {
            let after = DRAW_CPU_OPT_COUNTS[DrawCpuOpt::TlsHeapHit as usize]
                .load(std::sync::atomic::Ordering::Relaxed);
            let after_tls = DRAW_CPU_OPT_TLS.with(|t| t[DrawCpuOpt::TlsHeapHit as usize].get());
            assert!(
                after > before || after_tls != before_tls,
                "expected tls_heap_hits counter movement"
            );
        }

        // Publishing a new snapshot replacing heap1 with heap2 at the exact same
        // address range must immediately invalidate the TLS hint.
        shader_heaps_change(|v| {
            v.retain(|x| x.3 != heap1.key);
            v.push(entry2);
        });
        let (h2, idx2) = shader_slot(start + 64).expect("heap2 must resolve after snapshot swap");
        assert_eq!(h2.key, heap2.key);
        assert_eq!(idx2, 2);

        // Removing heap2 must miss cleanly instead of returning a stale TLS pointer.
        shader_heaps_change(|v| v.retain(|x| x.3 != heap2.key));
        assert!(shader_slot(start + 64).is_none());
    }

    #[test]
    fn read_parsed_record_handles_null_empty_constant_and_staged() {
        let (raw, parsed) = read_parsed_record(0);
        assert_eq!(raw, [0; 4]);
        assert!(matches!(parsed, ParsedRecord::Empty));

        assert!(matches!(parse_raw_record(&[0; 4]), ParsedRecord::Empty));

        let [ci, cg] = constant_words(0x1_2345_6700, 512).unwrap();
        let const_raw = [u64::from(VIEW_TAG) | (u64::from(ci) << 32), u64::from(cg), 0, 0];
        assert!(matches!(parse_raw_record(&const_raw), ParsedRecord::Constant(0x1_2345_6700, 512)));

        let staged_raw = [
            u64::from(VIEW_TAG) | (42u64 << 32),
            1u64 | (7u64 << 32),
            8u64 | (9u64 << 32),
            10u64 | (11u64 << 32),
        ];
        assert!(matches!(
            parse_raw_record(&staged_raw),
            ParsedRecord::Staged(Record { i: 42, generation: 1, carried: [7, 8, 9, 10, 11] })
        ));
    }

    #[test]
    fn is_live_placed_buffer_cached_matches_uncached_and_caches_kind0() {
        let mut cache = crate::host::FastMap::default();
        assert!(!is_live_placed_buffer_cached(0, &mut cache));
        assert!(cache.is_empty());

        let mut rec = [VIEW_TAG, 0xDEAD, 1u32, 0, 0, 0, 0, 0];
        let handle = rec.as_ptr() as u64;
        assert_eq!(is_live_placed_buffer(handle), is_live_placed_buffer_cached(handle, &mut cache));
        assert_eq!(cache.len(), 1);
        // Repeat lookup hits cache cleanly without inserting another entry.
        let key = (1u64 << 32) | 0xDEADu64;
        assert_eq!(cache.get(&key), Some(&false));
        assert!(!is_live_placed_buffer_cached(handle, &mut cache));
        assert_eq!(cache.len(), 1);

        // Constant inline record does not insert into kind-0 cache.
        let [ci, cg] = constant_words(0x1_2345_6700, 512).unwrap();
        rec[1] = ci;
        rec[2] = cg;
        assert!(!is_live_placed_buffer_cached(rec.as_ptr() as u64, &mut cache));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn stripes_separate_slots_and_repeated_heap_offsets() {
        let group: std::collections::HashSet<_> = (0u64..4096)
            .map(|slot| std::ptr::from_ref(stripe(slot << 5)))
            .collect();
        assert_eq!(group.len(), 4096);
        let base = 0x1234_0000u64;
        for step in [32, 2048, 4096, 131_072, 1_048_576, 1 << 29] {
            assert!(!std::ptr::eq(stripe(base), stripe(base + step)));
        }
        assert!(std::ptr::eq(stripe(base), stripe(base + 16)));
    }

    #[test]
    fn completion_before_registration_does_not_leave_a_waiter() {
        use std::sync::atomic::{AtomicU64, Ordering};
        let word = AtomicU64::new(STRIPE_DONE);
        wait_for_writer(&word, 1);
        assert_eq!(word.load(Ordering::Acquire), STRIPE_DONE);
    }

    #[test]
    fn descriptor_readers_wait_for_the_last_writer_and_resume_together() {
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};
        #[repr(align(32))]
        struct Slot([u32; 8]);
        let slot = Slot([VIEW_TAG, 17, 23, 1, 2, 3, 4, 5]);
        let handle = slot.0.as_ptr() as u64;
        let a = writing(handle);
        let b = writing(handle);
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..6)
                .map(|_| scope.spawn(move || read_record::<8>(handle)))
                .collect();
            let until = Instant::now() + Duration::from_secs(5);
            let word = stripe(handle);
            while word.load(Ordering::Acquire) & STRIPE_PARKED == 0 && Instant::now() < until {
                std::thread::yield_now();
            }
            let parked = word.load(Ordering::Acquire) & STRIPE_PARKED != 0;
            drop(a);
            let still_blocked = readers.iter().all(|r| !r.is_finished());
            drop(b);
            assert!(parked && still_blocked);
            for reader in readers {
                assert_eq!(reader.join().unwrap(), slot.0);
            }
        });
    }

    #[test]
    fn view_slot_seqlock_round_trips_all_variants_and_handles_clear() {
        let slot = ViewSlot::new();
        let views = [
            View::Constant(0x1234_5678_9abc, 0x1000),
            View::Shader(0xfeed_face, None),
            View::Shader(0xdead_beef, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
            View::Unordered(0x1111_2222, 0x3333_4444, None),
            View::Unordered(0x5555_6666, 0x7777_8888, Some([10, 9, 8, 7, 6, 5, 4, 3, 2, 1])),
            View::Sampler(std::array::from_fn(|k| (k as u32) * 3 + 1)),
            View::ConsoleSampler(std::array::from_fn(|k| (k as u32) * 7 + 2)),
            View::Placed(
                false,
                std::array::from_fn(|k| if k == 0 { 1 } else { (k as u32) + 10 }),
                std::array::from_fn(|k| (k as u32) + 100),
            ),
            View::Placed(
                true,
                std::array::from_fn(|k| if k == 0 { 2 } else { (k as u32) + 20 }),
                std::array::from_fn(|k| (k as u32) + 200),
            ),
        ];
        for (idx, view) in views.iter().enumerate() {
            let generation = (idx as u32) + 1;
            slot.store(generation, view);
            assert_eq!(slot.try_read(generation), Some(Some(view.clone())));
            assert_eq!(slot.try_read(generation + 1), Some(None));
            let expect_placed_buf = matches!(view, View::Placed(_, r, _) if r[0] == 1);
            assert_eq!(slot.try_is_live_placed_buffer(generation), Some(expect_placed_buf));
            assert_eq!(slot.try_is_live_placed_buffer(generation + 1), Some(false));
            slot.clear(generation + 1);
            assert_eq!(slot.try_read(generation), Some(None));
            assert_eq!(slot.try_read(generation + 1), Some(None));
            assert_eq!(slot.try_is_live_placed_buffer(generation), Some(false));
        }
    }

    #[test]
    fn view_slot_seqlock_concurrent_read_write_never_tears_or_deadlocks() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let slot = ViewSlot::new();
        let done = AtomicBool::new(false);
        let retries = AtomicU64::new(0);
        let hits = AtomicU64::new(0);
        let make_view = |generation: u32| -> View {
            let k = generation & 3;
            match k {
                0 => View::Constant(0x1000_0000 + u64::from(generation) * 256, generation * 16),
                1 => View::Shader(0x2000_0000 + generation as usize, Some([generation; 10])),
                2 => View::Placed(false, [1; 14].map(|_| generation), [generation.wrapping_mul(3); 16]),
                _ => View::ConsoleSampler([generation.wrapping_add(7); 27]),
            }
        };
        let ready = std::sync::Barrier::new(5);
        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let mut local_hits = 0u64;
                        let mut local_retries = 0u64;
                        ready.wait();
                        while !done.load(Ordering::Acquire) || local_hits == 0 {
                            let s1 = slot.seq.load(Ordering::Acquire);
                            if s1 & 1 != 0 {
                                local_retries += 1;
                                std::hint::spin_loop();
                                continue;
                            }
                            let g = slot.generation.load(Ordering::Relaxed);
                            if g == 0 {
                                std::hint::spin_loop();
                                continue;
                            }
                            match slot.try_read(g) {
                                Some(Some(v)) => {
                                    // Must never observe torn fields: either exact `make_view(g)`
                                    // (or cleared if generation already advanced in flight).
                                    let expected = make_view(g);
                                    if v != expected {
                                        let g_now = slot.generation.load(Ordering::Acquire);
                                        assert_ne!(g_now, g, "torn ViewSlot snapshot for gen {g}: {v:?}");
                                    }
                                    local_hits += 1;
                                }
                                Some(None) => {}
                                None => local_retries += 1,
                            }
                        }
                        retries.fetch_add(local_retries, Ordering::Relaxed);
                        hits.fetch_add(local_hits, Ordering::Relaxed);
                    })
                })
                .collect();
            ready.wait();
            for generation in 1..=5_000u32 {
                let v = make_view(generation);
                slot.store(generation, &v);
                if generation % 17 == 0 && generation < 5_000 {
                    slot.clear(generation + 1);
                }
            }
            done.store(true, Ordering::Release);
            for r in readers {
                r.join().unwrap();
            }
        });
        assert!(hits.load(Ordering::Relaxed) > 0);
        // Verify out-of-range page falls back cleanly without panicking.
        assert_eq!(
            view_pages_read((VIEW_SEQLOCK_MAX_PAGES * VIEW_SEQLOCK_PAGE_SIZE) as u32, 1),
            None
        );
    }

    #[test]
    fn wide_placed_hash_is_deterministic_and_avalanche_sensitive() {
        let res = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
        let words = [10u32, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160];
        let base = wide_placed_hash(false, &res, &words);
        assert_eq!(base, wide_placed_hash(false, &res, &words));
        assert_ne!(base, wide_placed_hash(true, &res, &words));
        for i in 0..res.len() {
            let mut m = res;
            m[i] ^= 1;
            assert_ne!(base, wide_placed_hash(false, &m, &words), "res[{i}]");
        }
        for i in 0..words.len() {
            let mut m = words;
            m[i] ^= 1;
            assert_ne!(base, wide_placed_hash(false, &res, &m), "words[{i}]");
        }
        // `view_hash` agrees with `wide_placed_hash` when wide mode is active.
        if patterns_hash_wide_enabled() {
            assert_eq!(view_hash(&View::Placed(false, res, words)), base);
        }
    }

    #[test]
    fn sharded_heap_registry_stays_synced_across_16_shards() {
        assert_eq!(std::mem::align_of::<HeapRegistryShard>(), 64);
        assert_eq!(SHADER_HEAPS_SHARDS.len(), DESC_HEAP_SHARDS);
        let marker = (0xDEAD_BEEF_0000u64, 0xDEAD_BEEF_1000u64, 0usize, 0x7FFF_FFFF_FFFF_0001usize);
        shader_heaps_change(|v| v.push(marker));
        for (i, shard) in SHADER_HEAPS_SHARDS.iter().enumerate() {
            let guard = shard.0.read().unwrap();
            assert!(guard.contains(&marker), "shard {i} missing added heap");
        }
        shader_heaps_change(|v| v.retain(|&x| x != marker));
        for (i, shard) in SHADER_HEAPS_SHARDS.iter().enumerate() {
            let guard = shard.0.read().unwrap();
            assert!(!guard.contains(&marker), "shard {i} retained removed heap");
        }
    }

    #[test]
    fn with_heap_slot_or_pending_queues_until_host_exists() {
        let heap = Heap {
            object: Object::new(&FUNCTIONS),
            key: 0x7FFF_FFFF_FFFF_0002usize,
            desc: HeapDesc {
                kind: VIEWS_KIND,
                count: 16,
                flags: SHADER_VISIBLE,
                nodes: 0,
            },
            start: 0x1000,
            memory: None,
            host: std::sync::OnceLock::new(),
            pending: std::sync::Mutex::new(PendingWrites::default()),
        };
        let mut called = false;
        with_heap_slot_or_pending(&heap, 7, |_, _| called = true);
        assert!(!called);
        assert_eq!(heap.pending.lock().unwrap().slots, vec![7]);

        // Duplicate queueing before retry failure keeps order; once creation
        // fails, recovery deduplicates and backs off instead of poisoning
        // `OnceLock` with `None` forever (`01-vodka 3bf6b12` / #4842).
        with_heap_slot_or_pending(&heap, 7, |_, _| called = true);
        assert_eq!(heap.pending.lock().unwrap().slots, vec![7, 7]);
        let start = std::time::Instant::now();
        let attempts = std::cell::Cell::new(0usize);
        let fail = || {
            attempts.set(attempts.get() + 1);
            None
        };
        assert!(heap.host_with(|| start, |_, _| fail()).is_none());
        assert_eq!(attempts.get(), 1);
        assert_eq!(heap.pending.lock().unwrap().slots, vec![7]);
        assert!(heap.pending.lock().unwrap().retry.is_some());
        // Writes during recovery stay deduplicated.
        with_heap_slot_or_pending(&heap, 7, |_, _| called = true);
        with_heap_slot_or_pending(&heap, 9, |_, _| called = true);
        with_heap_slot_or_pending(&heap, 9, |_, _| called = true);
        assert_eq!(heap.pending.lock().unwrap().slots, vec![7, 9]);
        // One immediate retry is allowed; then a 1-second backoff applies.
        assert!(heap.host_with(|| start, |_, _| fail()).is_none());
        assert_eq!(attempts.get(), 2);
        assert!(heap.host_with(|| start + std::time::Duration::from_millis(500), |_, _| fail()).is_none());
        assert_eq!(attempts.get(), 2);
        assert!(heap.host_with(|| start + std::time::Duration::from_secs(1), |_, _| fail()).is_none());
        assert_eq!(attempts.get(), 3);
    }

    #[test]
    fn texture_made_skips_made_late_when_no_slots_wait() {
        // Save/restore global state cleanly so other descriptor tests stay isolated.
        let prev_len = WAITING_LEN.load(std::sync::atomic::Ordering::Acquire);
        let prev_has = HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire);
        let prev_made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
        WAITING_LEN.store(0, std::sync::atomic::Ordering::Release);
        HAS_MADE_LATE.store(false, std::sync::atomic::Ordering::Release);

        texture_made(0xCAFE_0001);
        assert!(!HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire));
        assert!(MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        WAITING_LEN.store(1, std::sync::atomic::Ordering::Release);
        texture_made(0xCAFE_0002);
        assert!(HAS_MADE_LATE.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(*MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()), vec![0xCAFE_0002]);

        WAITING_LEN.store(prev_len, std::sync::atomic::Ordering::Release);
        HAS_MADE_LATE.store(prev_has, std::sync::atomic::Ordering::Release);
        *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()) = prev_made;
    }

    #[test]
    fn constant_range_opt_matches_view_constant_and_rejects_other_kinds() {
        let cases = [
            (0x0000_0000_0000_0000u64, 0u32),
            (0x0000_0001_2345_6780u64, 128u32),
            (0x0000_7FFF_FFFF_FFFFu64, (1u32 << 14) - 1),
            (0x0000_0002_0000_1000u64, 1u32 << 14),
            (0x0000_5555_AAAA_1200u64, ((1u32 << 14) - 1) << 8),
        ];
        for (addr, size) in cases {
            let [i, generation] = constant_words(addr, size).expect("encodable constant range");
            assert_eq!(constant_range_opt(i, generation), Some((addr, size)));
            assert_eq!(view_from_head(i, generation), Some(View::Constant(addr, size)));
        }

        // Unencodable constant ranges return `None` from `constant_words`.
        assert!(constant_words(1u64 << CONSTANT_ADDRESS_BITS, 256).is_none());
        assert!(constant_words(0x1000, (1u32 << 14) + 1).is_none());
        assert!(constant_words(0x1000, 1u32 << 22).is_none());

        // Non-CONSTANT kinds (table/SRV/UAV/Sampler/Null = 0, PLACED = 2, MIP = 3) return `None`.
        for kind in [0u32, PLACED, MIP] {
            assert_eq!(constant_range_opt(0, kind << KIND_SHIFT), None);
            assert_eq!(constant_range_opt(42, (kind << KIND_SHIFT) | 7), None);
            assert_eq!(constant_range_opt(u32::MAX, (kind << KIND_SHIFT) | PAYLOAD_HI_MASK), None);
        }
    }
}
