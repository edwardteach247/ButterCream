//! `V5-D2` + `V6-E1` Zero-Mutex POD Bump `FrameArena`, Opcode Stream & `FrameCompiler`:
//!
//! Replaces per-list heap `Vec` alloc/drop churn on hot draw/copy/barrier/MDEI
//! POD metadata buffers inside `host.rs` and `list.rs` with contiguous
//! 64-byte-aligned bump slabs recycled in `O(1)` (`cursor = 0`) on GPU fence land.
//!
//! Four complementary layers share one sharded `FrameSlab` pool:
//! 1. [`PodArena`] + [`ArenaVec<T>`]: embedded per `HostList::deferred`, lazily
//!    allocating a single pooled 8 KiB slab for `pipe_ids`, `writes`, `card_reads`,
//!    `mdei_words`, and `mdei_raw_jobs` — resetting all of them in `O(1)` on
//!    `larp-land` (`release_owned_with_id` / `Deferred::clear`) without per-`Vec`
//!    drops or scattered L3 cache-line walks.
//! 2. Thread-local [`with_worker_scratch`] + [`on_fence_land`]: zero-mutex
//!    per-worker bump allocation for recording/submission POD scratch plus GPU
//!    fence-gated slab reclamation driven by `Host::bury(finished)`.
//! 3. [`FrameEpochArena`] (`V6-E1`): cache-line-aligned 3-ring per-frame bump
//!    arena with overflow-safe spill fallback, **zero mutexes and zero atomics**
//!    on the single-owner worker recording path, and `O(1)` epoch recycle after
//!    GPU fence completion.
//! 4. Compact `#[repr(C)]` POD Opcode Stream ([`OpcodeHeader`], [`PodStream`],
//!    [`PodStreamWriter`]) + [`FrameCompiler`] (gated by `LARP_FRAME_COMPILER=0|1`,
//!    default `0` until Batch 2 wires `host.rs`), coalescing contiguous submitted
//!    worker streams across `ExecuteCommandLists` into `8-16` physical command-list
//!    batches without breaking submit order or sync boundaries.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::{RefCell, UnsafeCell};
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

/// Plain-old-data marker for types safely stored in [`FrameSlab`] bump memory
/// with zero per-element `Drop` glue.
///
/// # Safety
/// Implementors must be `Copy + 'static` with `!std::mem::needs_drop::<Self>()`
/// and `align_of::<Self>() <= SLAB_ALIGN`.
pub(crate) unsafe trait Pod: Copy + 'static {}

unsafe impl Pod for u8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for usize {}
unsafe impl Pod for i32 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}
unsafe impl<const N: usize> Pod for [u32; N] {}
unsafe impl<const N: usize> Pod for [u64; N] {}
unsafe impl<A: Pod, B: Pod> Pod for (A, B) {}
unsafe impl<A: Pod, B: Pod, C: Pod> Pod for (A, B, C) {}
unsafe impl<A: Pod, B: Pod, C: Pod, D: Pod> Pod for (A, B, C, D) {}
unsafe impl Pod for crate::queue::Written {}
unsafe impl Pod for crate::indirect::MdeiRawJob {}
unsafe impl Pod for crate::list::Barrier {}

const SLAB_ALIGN: usize = 64;
/// Default pooled slab size for per-`HostList` [`PodArena`] (8 KiB, L1/L2-hot).
pub(crate) const LIST_SLAB_BYTES: usize = 8 << 10;
/// Default pooled slab size for per-worker [`FrameEpochArena`] (64 KiB).
pub(crate) const WORKER_SLAB_BYTES: usize = 64 << 10;

const POOL_SHARDS: usize = 8;
const MAX_LIST_SLABS_PER_SHARD: usize = 32; // 8 * 32 * 8 KiB = 2 MiB max retained
const MAX_WORKER_SLABS_PER_SHARD: usize = 8; // 8 * 8 * 64 KiB = 4 MiB max retained

#[repr(align(64))]
struct CachePadded<T>(T);

/// Contiguous 64-byte-aligned raw POD bump buffer with `O(1)` cursor reset.
pub(crate) struct FrameSlab {
    ptr: NonNull<u8>,
    cap: usize,
    cursor: usize,
}

// SAFETY: `FrameSlab` exclusively owns its heap allocation from `std::alloc`.
unsafe impl Send for FrameSlab {}

impl FrameSlab {
    fn new(cap: usize) -> Self {
        let cap = cap.max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        assert!(cap <= isize::MAX as usize, "FrameSlab capacity overflow");
        // SAFETY: `cap` is non-zero, aligned to `SLAB_ALIGN` (power of two), and <= isize::MAX.
        let layout = unsafe { Layout::from_size_align_unchecked(cap, SLAB_ALIGN) };
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        STATS[STAT_SLABS_ALLOC].fetch_add(1, Ordering::Relaxed);
        Self { ptr, cap, cursor: 0 }
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    pub(crate) fn used(&self) -> usize {
        self.cursor
    }

    /// `O(1)` reset: rewinds bump cursor to 0 with zero element drops or zeroing.
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.cursor = 0;
        STATS[STAT_RESETS].fetch_add(1, Ordering::Relaxed);
    }

    /// `O(1)` single-owner reset with zero atomics.
    #[inline(always)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn reset_local(&mut self) {
        self.cursor = 0;
    }

    #[inline(always)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn alloc_raw_local(&mut self, bytes: usize, align: usize) -> Option<NonNull<u8>> {
        debug_assert!(align.is_power_of_two() && align <= SLAB_ALIGN);
        let mask = align - 1;
        let start = self.cursor.checked_add(mask)? & !mask;
        let end = start.checked_add(bytes)?;
        if end > self.cap {
            return None;
        }
        self.cursor = end;
        // SAFETY: `start <= end <= self.cap` within the allocated slab.
        Some(unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(start)) })
    }

    #[inline(always)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn used_bytes(&self) -> &[u8] {
        if self.cursor == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr..self.ptr + self.cursor` contains initialized stream bytes.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.cursor) }
        }
    }

    #[inline(always)]
    fn alloc_raw(&mut self, bytes: usize, align: usize) -> Option<NonNull<u8>> {
        debug_assert!(align.is_power_of_two() && align <= SLAB_ALIGN);
        let mask = align - 1;
        let start = self.cursor.checked_add(mask)? & !mask;
        let end = start.checked_add(bytes)?;
        if end > self.cap {
            return None;
        }
        self.cursor = end;
        STATS[STAT_BYTES_BUMPED].fetch_add(bytes as u64, Ordering::Relaxed);
        // SAFETY: `start <= end <= self.cap` within the allocated slab.
        Some(unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(start)) })
    }

    #[inline(always)]
    fn try_grow_in_place(&mut self, ptr: *mut u8, old_bytes: usize, new_bytes: usize) -> bool {
        if new_bytes < old_bytes {
            return false;
        }
        let tip = (self.ptr.as_ptr() as usize).wrapping_add(self.cursor);
        if (ptr as usize).wrapping_add(old_bytes) != tip {
            return false;
        }
        let delta = new_bytes - old_bytes;
        let Some(next) = self.cursor.checked_add(delta) else {
            return false;
        };
        if next > self.cap {
            return false;
        }
        self.cursor = next;
        STATS[STAT_BYTES_BUMPED].fetch_add(delta as u64, Ordering::Relaxed);
        true
    }
}

impl Drop for FrameSlab {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `Layout::from_size_align_unchecked(self.cap, SLAB_ALIGN)`.
        unsafe {
            let layout = Layout::from_size_align_unchecked(self.cap, SLAB_ALIGN);
            dealloc(self.ptr.as_ptr(), layout);
        }
    }
}

struct SlabPool {
    shards: [CachePadded<Mutex<Vec<FrameSlab>>>; POOL_SHARDS],
    slab_bytes: usize,
    max_per_shard: usize,
}

impl SlabPool {
    const fn new(slab_bytes: usize, max_per_shard: usize) -> Self {
        Self {
            shards: [const { CachePadded(Mutex::new(Vec::new())) }; POOL_SHARDS],
            slab_bytes,
            max_per_shard,
        }
    }

    fn take(&self, shard: usize) -> FrameSlab {
        let s = shard & (POOL_SHARDS - 1);
        if let Some(mut slab) = self.shards[s].0.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            slab.cursor = 0;
            STATS[STAT_SLABS_REUSED].fetch_add(1, Ordering::Relaxed);
            return slab;
        }
        // Try one neighbor shard before falling back to `alloc`.
        let next = (s + 1) & (POOL_SHARDS - 1);
        if let Some(mut slab) = self.shards[next].0.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            slab.cursor = 0;
            STATS[STAT_SLABS_REUSED].fetch_add(1, Ordering::Relaxed);
            return slab;
        }
        FrameSlab::new(self.slab_bytes)
    }

    fn give_batch(&self, shard: usize, slabs: &mut Vec<FrameSlab>) {
        if slabs.is_empty() {
            return;
        }
        let s = shard & (POOL_SHARDS - 1);
        let mut guard = self.shards[s].0.lock().unwrap_or_else(|e| e.into_inner());
        for mut slab in slabs.drain(..) {
            if slab.cap == self.slab_bytes && guard.len() < self.max_per_shard {
                slab.reset();
                guard.push(slab);
            }
            // Oversized or over-cap slabs drop cleanly outside retention cap.
        }
    }
}

static LIST_SLAB_POOL: SlabPool = SlabPool::new(LIST_SLAB_BYTES, MAX_LIST_SLABS_PER_SHARD);
static WORKER_SLAB_POOL: SlabPool = SlabPool::new(WORKER_SLAB_BYTES, MAX_WORKER_SLABS_PER_SHARD);

static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static WORKER_SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
fn thread_shard() -> usize {
    WORKER_SHARD.try_with(|&s| s).unwrap_or(0)
}

/// Returns a batch of list-sized [`FrameSlab`]s collected by `DeferredReap` in
/// one sharded lock acquisition on `larp-land`.
pub(crate) fn return_list_slabs_batch(slabs: &mut Vec<FrameSlab>) {
    LIST_SLAB_POOL.give_batch(thread_shard(), slabs);
}

/// Per-`HostList` / per-submission POD bump arena with lazy primary slab and
/// `O(1)` reset on GPU fence land.
#[derive(Default)]
pub(crate) struct PodArena {
    primary: Option<FrameSlab>,
    overflow: Vec<FrameSlab>,
}

impl PodArena {
    #[inline]
    pub(crate) fn alloc_bytes(&mut self, bytes: usize, align: usize) -> NonNull<u8> {
        debug_assert!(align.is_power_of_two() && align <= SLAB_ALIGN);
        if bytes == 0 {
            // SAFETY: `align` is a power of two >= 1.
            return NonNull::without_provenance(unsafe { NonZeroUsize::new_unchecked(align) });
        }
        if let Some(active) = self.overflow.last_mut().or(self.primary.as_mut())
            && let Some(ptr) = active.alloc_raw(bytes, align)
        {
            return ptr;
        }
        let mut slab = if bytes <= LIST_SLAB_BYTES {
            LIST_SLAB_POOL.take(thread_shard())
        } else {
            FrameSlab::new(bytes.next_power_of_two())
        };
        let ptr = slab
            .alloc_raw(bytes, align)
            .expect("fresh FrameSlab must fit requested POD bytes");
        if self.primary.is_none() {
            self.primary = Some(slab);
        } else {
            self.overflow.push(slab);
        }
        ptr
    }

    #[inline]
    fn try_grow_in_place(&mut self, ptr: *mut u8, old_bytes: usize, new_bytes: usize) -> bool {
        self.overflow
            .last_mut()
            .or(self.primary.as_mut())
            .is_some_and(|active| active.try_grow_in_place(ptr, old_bytes, new_bytes))
    }

    /// `O(1)` reset: rewinds the hot primary slab cursor to `0` in place and
    /// moves any overflow slabs into `returned` for batched pool return on `larp-land`.
    #[inline]
    pub(crate) fn reset_into(&mut self, returned: &mut Vec<FrameSlab>) {
        if let Some(primary) = self.primary.as_mut() {
            if primary.cap == LIST_SLAB_BYTES {
                primary.reset();
            } else {
                self.primary = None;
            }
        }
        if !self.overflow.is_empty() {
            for mut slab in self.overflow.drain(..) {
                if slab.cap == LIST_SLAB_BYTES {
                    slab.reset();
                    returned.push(slab);
                }
            }
        }
    }

    /// Approximate heap bytes currently retained by this arena.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.primary.as_ref().map_or(0, FrameSlab::capacity)
            + self.overflow.iter().map(FrameSlab::capacity).sum::<usize>()
    }
}

/// Compact 16-byte POD vector backed by a [`PodArena`] with zero per-`Vec` heap
/// allocations and `O(1)` reset.
pub(crate) struct ArenaVec<T: Pod> {
    ptr: NonNull<T>,
    len: u32,
    cap: u32,
    _marker: PhantomData<T>,
}

// SAFETY: `T: Pod` is `Copy + 'static` (and `Send`), and the backing `FrameSlab`
// memory lives in the owning `PodArena` that moves/drops together with this `ArenaVec`.
unsafe impl<T: Pod + Send> Send for ArenaVec<T> {}

impl<T: Pod> Default for ArenaVec<T> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Pod> ArenaVec<T> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to `self.len` initialized `T` values in the arena.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len as usize) }
        }
    }

    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: unique `&mut self` grants exclusive access to `self.len` `T` values.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len as usize) }
        }
    }

    #[inline(always)]
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, arena: &mut PodArena, value: T) {
        if self.len == self.cap {
            self.grow(arena, 1);
        }
        // SAFETY: `self.len < self.cap` inside arena allocation.
        unsafe {
            self.ptr.as_ptr().add(self.len as usize).write(value);
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn reserve(&mut self, arena: &mut PodArena, additional: usize) {
        let spare = (self.cap - self.len) as usize;
        if additional > spare {
            self.grow(arena, additional);
        }
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, arena: &mut PodArena, src: &[T]) {
        if src.is_empty() {
            return;
        }
        self.reserve(arena, src.len());
        // SAFETY: `self.cap - self.len >= src.len()` and `src` cannot alias spare arena memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.ptr.as_ptr().add(self.len as usize),
                src.len(),
            );
        }
        self.len += src.len() as u32;
    }

    /// `O(1)` reset before `PodArena::reset_into`: drops zero elements and touches
    /// zero backing memory.
    #[inline(always)]
    pub(crate) fn clear_o1(&mut self) {
        self.ptr = NonNull::dangling();
        self.len = 0;
        self.cap = 0;
    }

    /// Resets logical length to `0` while keeping the current arena slice reusable
    /// within the same recording.
    #[inline(always)]
    pub(crate) fn clear_keep_cap(&mut self) {
        self.len = 0;
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, arena: &mut PodArena, additional: usize) {
        const {
            assert!(!std::mem::needs_drop::<T>());
            assert!(std::mem::align_of::<T>() <= SLAB_ALIGN);
        }
        let elem = std::mem::size_of::<T>();
        if elem == 0 {
            self.cap = u32::MAX;
            return;
        }
        let need = (self.len as usize)
            .checked_add(additional)
            .expect("ArenaVec length overflow");
        let new_cap = need
            .max((self.cap as usize).saturating_mul(2))
            .max(8);
        assert!(new_cap <= u32::MAX as usize, "ArenaVec capacity exceeds u32::MAX");
        let old_bytes = (self.cap as usize) * elem;
        let new_bytes = new_cap.checked_mul(elem).expect("ArenaVec byte overflow");
        if self.cap > 0
            && arena.try_grow_in_place(self.ptr.as_ptr().cast::<u8>(), old_bytes, new_bytes)
        {
            self.cap = new_cap as u32;
            return;
        }
        let new_ptr = arena
            .alloc_bytes(new_bytes, std::mem::align_of::<T>())
            .cast::<T>();
        if self.len > 0 {
            // SAFETY: non-overlapping newly bumped arena slice of size >= `self.len`.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len as usize);
            }
        }
        self.ptr = new_ptr;
        self.cap = new_cap as u32;
    }
}

impl<T: Pod> std::ops::Deref for ArenaVec<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Pod> std::ops::DerefMut for ArenaVec<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<'a, T: Pod> IntoIterator for &'a ArenaVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

// ---------------------------------------------------------------------------
// Per-worker zero-mutex scratch + GPU fence-epoch slab ring
// ---------------------------------------------------------------------------

struct WorkerArena {
    slab: Option<FrameSlab>,
}

impl WorkerArena {
    const fn new() -> Self {
        Self { slab: None }
    }

    #[inline]
    fn ensure_slab(&mut self) -> &mut FrameSlab {
        self.slab.get_or_insert_with(|| WORKER_SLAB_POOL.take(thread_shard()))
    }
}

thread_local! {
    static WORKER_ARENA: RefCell<WorkerArena> = const { RefCell::new(WorkerArena::new()) };
}

/// Zero-mutex scoped bump buffer backed by the calling thread's 64 KiB
/// [`FrameSlab`]. Rewinds the slab cursor in `O(1)` when the scope ends.
pub(crate) struct WorkerScratch<T: Pod> {
    slab_ptr: NonNull<u8>,
    slab_cap: usize,
    slab_cursor: usize,
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    heap_fallback: Option<Vec<T>>,
}

impl<T: Pod> WorkerScratch<T> {
    fn from_slab(slab: &FrameSlab) -> Self {
        Self {
            slab_ptr: slab.ptr,
            slab_cap: slab.cap,
            slab_cursor: slab.cursor,
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            heap_fallback: None,
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        match &self.heap_fallback {
            Some(v) => v.len(),
            None => self.len,
        }
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        match &self.heap_fallback {
            Some(v) => v.as_slice(),
            None if self.len == 0 => &[],
            None => {
                // SAFETY: `self.ptr` points to `self.len` initialized `T` values in the pinned slab.
                unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, value: T) {
        if let Some(v) = self.heap_fallback.as_mut() {
            v.push(value);
            return;
        }
        if self.len == self.cap {
            self.grow(1);
            if let Some(v) = self.heap_fallback.as_mut() {
                v.push(value);
                return;
            }
        }
        // SAFETY: `self.len < self.cap` inside the pinned worker slab.
        unsafe {
            self.ptr.as_ptr().add(self.len).write(value);
        }
        self.len += 1;
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, src: &[T]) {
        if src.is_empty() {
            return;
        }
        if let Some(v) = self.heap_fallback.as_mut() {
            v.extend_from_slice(src);
            return;
        }
        if self.cap - self.len < src.len() {
            self.grow(src.len());
            if let Some(v) = self.heap_fallback.as_mut() {
                v.extend_from_slice(src);
                return;
            }
        }
        // SAFETY: `self.cap - self.len >= src.len()` in the pinned worker slab.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
        }
        self.len += src.len();
    }

    #[inline]
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        if let Some(v) = self.heap_fallback.as_mut() {
            v.retain(keep);
            return;
        }
        let mut out = 0usize;
        for i in 0..self.len {
            // SAFETY: `i < self.len`, elements are `Copy`.
            let item = unsafe { self.ptr.as_ptr().add(i).read() };
            if keep(&item) {
                if out != i {
                    // SAFETY: `out < i < self.len`.
                    unsafe { self.ptr.as_ptr().add(out).write(item) };
                }
                out += 1;
            }
        }
        self.len = out;
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, additional: usize) {
        const {
            assert!(!std::mem::needs_drop::<T>());
            assert!(std::mem::align_of::<T>() <= SLAB_ALIGN);
        }
        let elem = std::mem::size_of::<T>();
        if elem == 0 {
            self.cap = usize::MAX;
            return;
        }
        let need = self.len.saturating_add(additional);
        let new_cap = need.max(self.cap.saturating_mul(2)).max(16);
        let align = std::mem::align_of::<T>();
        let mask = align - 1;
        let old_bytes = self.cap * elem;
        let Some(new_bytes) = new_cap.checked_mul(elem) else {
            self.spill_to_heap(new_cap);
            return;
        };
        // Fast path: extend in-place at the slab tip.
        let tip = (self.slab_ptr.as_ptr() as usize).wrapping_add(self.slab_cursor);
        if self.cap > 0 && (self.ptr.as_ptr() as usize).wrapping_add(old_bytes) == tip {
            let delta = new_bytes - old_bytes;
            if let Some(next) = self.slab_cursor.checked_add(delta)
                && next <= self.slab_cap
            {
                self.slab_cursor = next;
                self.cap = new_cap;
                STATS[STAT_BYTES_BUMPED].fetch_add(delta as u64, Ordering::Relaxed);
                return;
            }
        }
        // Otherwise bump a fresh aligned slice from the current slab.
        if let Some(start) = self.slab_cursor.checked_add(mask).map(|v| v & !mask)
            && let Some(end) = start.checked_add(new_bytes)
            && end <= self.slab_cap
        {
            // SAFETY: `start..end` lies strictly inside the pinned worker slab.
            let new_ptr = unsafe { NonNull::new_unchecked(self.slab_ptr.as_ptr().add(start)).cast::<T>() };
            if self.len > 0 {
                unsafe {
                    std::ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
                }
            }
            self.ptr = new_ptr;
            self.cap = new_cap;
            self.slab_cursor = end;
            STATS[STAT_BYTES_BUMPED].fetch_add(new_bytes as u64, Ordering::Relaxed);
            return;
        }
        // Burst larger than 64 KiB worker slab -> seamless heap fallback.
        self.spill_to_heap(new_cap);
    }

    fn spill_to_heap(&mut self, new_cap: usize) {
        let mut v = Vec::with_capacity(new_cap);
        v.extend_from_slice(self.as_slice());
        self.len = 0;
        self.cap = 0;
        self.ptr = NonNull::dangling();
        self.heap_fallback = Some(v);
    }
}

/// Runs `f` with a zero-mutex per-worker POD bump scratch buffer whose cursor
/// rewinds in `O(1)` when `f` returns (unwind-safe).
#[inline]
pub(crate) fn with_worker_scratch<T: Pod, R>(f: impl FnOnce(&mut WorkerScratch<T>) -> R) -> R {
    WORKER_ARENA.with(|cell| {
        if let Ok(mut arena) = cell.try_borrow_mut() {
            let slab = arena.ensure_slab();
            let saved = slab.cursor;
            struct Rewind<'a>(&'a mut FrameSlab, usize);
            impl Drop for Rewind<'_> {
                #[inline(always)]
                fn drop(&mut self) {
                    self.0.cursor = self.1;
                }
            }
            let mut scratch = WorkerScratch::from_slab(slab);
            let _rewind = Rewind(slab, saved);
            f(&mut scratch)
        } else {
            // Re-entrant nested call on the same thread: fall back cleanly without panicking.
            let mut fallback = WorkerScratch {
                slab_ptr: NonNull::dangling(),
                slab_cap: 0,
                slab_cursor: 0,
                ptr: NonNull::dangling(),
                len: 0,
                cap: 0,
                heap_fallback: Some(Vec::new()),
            };
            f(&mut fallback)
        }
    })
}

/// GPU fence-gated slab retirement ring for multi-frame worker POD allocations.
/// Slabs pushed via [`FrameEpochArena::seal_for_fence`] are reclaimed in `O(1)` once
/// `Host::bury(finished)` observes `finished >= slab_fence`.
static EPOCH_RING: Mutex<VecDeque<(u64, FrameSlab)>> = Mutex::new(VecDeque::new());
static EPOCH_RING_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of cache-line-aligned ring slots inside [`FrameEpochArena`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const EPOCH_RING_SLOTS: usize = 3;
/// Default primary slab size per [`FrameEpochArena`] ring slot (256 KiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const EPOCH_SLOT_BYTES: usize = 256 << 10;
/// Hard per-thread retention cap on unrecycled spill slabs so a stalled or
/// mismatched queue fence domain (e.g., per-queue `submitted[queue]` ahead of
/// submission-serial `FINISHED`) can never leak gigabytes of RAM.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MAX_SPILL_EPOCHS: usize = 32; // 32 * 256 KiB = 8 MiB max retained spill

#[cfg_attr(not(test), allow(dead_code))]
struct EpochSlot {
    slab: Option<FrameSlab>,
    overflow: Vec<FrameSlab>,
    fence: u64,
    sealed: bool,
    high_water: usize,
    bytes_bumped: u64,
}

impl EpochSlot {
    const fn new() -> Self {
        Self {
            slab: None,
            overflow: Vec::new(),
            fence: 0,
            sealed: false,
            high_water: 0,
            bytes_bumped: 0,
        }
    }

    #[inline(always)]
    #[cfg_attr(not(test), allow(dead_code))]
    fn has_data(&self) -> bool {
        self.slab.as_ref().is_some_and(|s| s.used() > 0) || !self.overflow.is_empty()
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    fn recycle_local(&mut self, slot_bytes: usize) {
        if let Some(slab) = self.slab.as_mut() {
            self.high_water = self.high_water.max(slab.used());
            if slab.cap == slot_bytes {
                slab.reset_local();
            } else {
                self.slab = None;
            }
        }
        self.overflow.clear();
        self.fence = 0;
        self.sealed = false;
    }
}

/// Snapshot of single-owner [`FrameEpochArena`] counters (no atomics required).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct EpochArenaStats {
    pub(crate) bytes_bumped: u64,
    pub(crate) overflow_allocs: u64,
    pub(crate) recycles: u64,
    pub(crate) wraps: u64,
    pub(crate) sealed_slots: usize,
    pub(crate) spill_slabs: usize,
}

/// Per-worker 3-ring fence-gated POD bump arena (`V6-E1`).
///
/// - Three cache-line-aligned ring slots avoid false sharing and let frame `N`
///   record while frames `N-1` and `N-2` remain in flight on the GPU.
/// - Zero mutexes and zero atomics on the single-owner recording path
///   (`alloc_bytes_zero_lock`, `alloc_slice`, `alloc_pod`, `begin_epoch`,
///   `seal_epoch`, `recycle_completed`).
/// - Overflow-safe: bursts larger than `slot_bytes` allocate overflow slabs and
///   when all 3 ring slots remain sealed behind incomplete GPU fences, new writes
///   spill safely into `spill_active` / `spill_epochs` instead of overwriting
///   in-flight memory.
/// - Preserves legacy [`seal_for_fence`] feeding [`on_fence_land`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct FrameEpochArena {
    slots: [CachePadded<EpochSlot>; EPOCH_RING_SLOTS],
    active: usize,
    slot_bytes: usize,
    epoch_seq: u64,
    spill_active: Option<FrameSlab>,
    spill_full: Vec<FrameSlab>,
    spill_epochs: Vec<(u64, FrameSlab)>,
    local_bytes_bumped: u64,
    local_overflow_allocs: u64,
    local_recycles: u64,
    local_wraps: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl FrameEpochArena {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { CachePadded(EpochSlot::new()) }; EPOCH_RING_SLOTS],
            active: 0,
            slot_bytes: EPOCH_SLOT_BYTES,
            epoch_seq: 0,
            spill_active: None,
            spill_full: Vec::new(),
            spill_epochs: Vec::new(),
            local_bytes_bumped: 0,
            local_overflow_allocs: 0,
            local_recycles: 0,
            local_wraps: 0,
        }
    }

    /// Creates a 3-ring arena with a custom per-slot slab size (rounded up to `SLAB_ALIGN`).
    pub(crate) fn with_slot_bytes(slot_bytes: usize) -> Self {
        let aligned = slot_bytes.max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        let mut arena = Self::new();
        arena.slot_bytes = aligned;
        arena
    }

    #[inline(always)]
    pub(crate) fn active_slot(&self) -> usize {
        self.active
    }

    #[inline(always)]
    pub(crate) fn epoch_seq(&self) -> u64 {
        self.epoch_seq
    }

    #[inline(always)]
    pub(crate) fn slot_in_flight(&self, slot: usize) -> bool {
        self.slots[slot % EPOCH_RING_SLOTS].0.sealed
    }

    #[inline(always)]
    pub(crate) fn slot_high_water(&self, slot: usize) -> usize {
        self.slots[slot % EPOCH_RING_SLOTS].0.high_water
    }

    #[inline]
    pub(crate) fn sealed_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.0.sealed).count()
    }

    #[inline]
    pub(crate) fn spill_slab_count(&self) -> usize {
        self.spill_epochs.len()
            + usize::from(self.spill_active.is_some())
            + self.spill_full.len()
    }

    #[inline]
    pub(crate) fn local_stats(&self) -> EpochArenaStats {
        EpochArenaStats {
            bytes_bumped: self.local_bytes_bumped,
            overflow_allocs: self.local_overflow_allocs,
            recycles: self.local_recycles,
            wraps: self.local_wraps,
            sealed_slots: self.sealed_slot_count(),
            spill_slabs: self.spill_slab_count(),
        }
    }

    /// `O(1)` lock-free recycle of every sealed ring slot and spill slab whose
    /// GPU fence satisfies `fence <= completed_fence`. Zero mutexes, zero atomics.
    pub(crate) fn recycle_completed(&mut self, completed_fence: u64) -> usize {
        let mut recycled = 0usize;
        let slot_bytes = self.slot_bytes;
        for slot in &mut self.slots {
            if slot.0.sealed && slot.0.fence <= completed_fence {
                slot.0.recycle_local(slot_bytes);
                recycled += 1;
            }
        }
        let mut i = 0usize;
        while i < self.spill_epochs.len() {
            if self.spill_epochs[i].0 <= completed_fence {
                self.spill_epochs.swap_remove(i);
                recycled += 1;
            } else {
                i += 1;
            }
        }
        self.local_recycles += recycled as u64;
        recycled
    }

    /// Advances to the next epoch slot modulo [`EPOCH_RING_SLOTS`], first
    /// recycling any sealed slot completed by `completed_fence`. If all 3 slots
    /// remain in flight, stays safely in spill mode without overwriting GPU data.
    pub(crate) fn begin_epoch(&mut self, completed_fence: u64) -> usize {
        self.recycle_completed(completed_fence);
        self.epoch_seq = self.epoch_seq.wrapping_add(1);
        for step in 1..=EPOCH_RING_SLOTS {
            let idx = (self.active + step) % EPOCH_RING_SLOTS;
            if !self.slots[idx].0.sealed {
                if idx < self.active || step == EPOCH_RING_SLOTS {
                    self.local_wraps += 1;
                }
                self.active = idx;
                return idx;
            }
        }
        self.local_wraps += 1;
        self.active
    }

    #[inline]
    fn find_unsealed_slot(&self) -> Option<usize> {
        for step in 0..EPOCH_RING_SLOTS {
            let idx = (self.active + step) % EPOCH_RING_SLOTS;
            if !self.slots[idx].0.sealed {
                return Some(idx);
            }
        }
        None
    }

    /// Zero-mutex, zero-atomic bump allocation in the active 3-ring slot (with
    /// automatic overflow slab or spill-mode fallback when all 3 slots are sealed).
    #[inline]
    pub(crate) fn alloc_bytes_zero_lock(&mut self, bytes: usize, align: usize) -> NonNull<u8> {
        debug_assert!(align.is_power_of_two() && align <= SLAB_ALIGN);
        if bytes == 0 {
            // SAFETY: `align` is a power of two >= 1.
            return NonNull::without_provenance(unsafe { NonZeroUsize::new_unchecked(align) });
        }
        if self.slots[self.active].0.sealed
            && let Some(idx) = self.find_unsealed_slot()
        {
            self.active = idx;
        }
        if !self.slots[self.active].0.sealed {
            let slot_bytes = self.slot_bytes;
            let slot = &mut self.slots[self.active].0;
            if let Some(active_slab) = slot.overflow.last_mut().or(slot.slab.as_mut())
                && let Some(ptr) = active_slab.alloc_raw_local(bytes, align)
            {
                slot.bytes_bumped += bytes as u64;
                self.local_bytes_bumped += bytes as u64;
                return ptr;
            }
            let fits_primary = bytes <= slot_bytes;
            let cap = if fits_primary {
                slot_bytes
            } else {
                bytes.next_power_of_two()
            };
            let mut slab = FrameSlab::new(cap);
            let ptr = slab
                .alloc_raw_local(bytes, align)
                .expect("fresh FrameEpochArena slab fits allocation");
            if fits_primary && slot.slab.is_none() {
                slot.slab = Some(slab);
            } else {
                self.local_overflow_allocs += 1;
                slot.overflow.push(slab);
            }
            slot.bytes_bumped += bytes as u64;
            self.local_bytes_bumped += bytes as u64;
            return ptr;
        }
        // All 3 ring slots are still sealed behind incomplete GPU fences: spill safely.
        if let Some(spill) = self.spill_active.as_mut()
            && let Some(ptr) = spill.alloc_raw_local(bytes, align)
        {
            self.local_bytes_bumped += bytes as u64;
            return ptr;
        }
        if let Some(prev) = self.spill_active.take() {
            self.spill_full.push(prev);
        }
        let cap = if bytes <= self.slot_bytes {
            self.slot_bytes
        } else {
            bytes.next_power_of_two()
        };
        let mut slab = FrameSlab::new(cap);
        let ptr = slab
            .alloc_raw_local(bytes, align)
            .expect("fresh FrameEpochArena spill slab fits allocation");
        self.spill_active = Some(slab);
        self.local_overflow_allocs += 1;
        self.local_bytes_bumped += bytes as u64;
        ptr
    }

    /// Zero-mutex, zero-atomic bump-allocates a copy of `src` inside this arena.
    pub(crate) fn alloc_slice<T: Pod>(&mut self, src: &[T]) -> &[T] {
        const {
            assert!(!std::mem::needs_drop::<T>());
            assert!(std::mem::align_of::<T>() <= SLAB_ALIGN);
        }
        if src.is_empty() {
            return &[];
        }
        let bytes = src
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .expect("FrameEpochArena slice overflow");
        let dst = self
            .alloc_bytes_zero_lock(bytes, std::mem::align_of::<T>())
            .cast::<T>();
        // SAFETY: freshly bumped non-overlapping aligned slice of `src.len()` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), src.len());
            std::slice::from_raw_parts(dst.as_ptr(), src.len())
        }
    }

    /// Zero-mutex, zero-atomic bump-allocates a single POD value in this arena.
    #[inline]
    pub(crate) fn alloc_pod<T: Pod>(&mut self, value: T) -> &mut T {
        const {
            assert!(!std::mem::needs_drop::<T>());
            assert!(std::mem::align_of::<T>() <= SLAB_ALIGN);
        }
        let dst = self
            .alloc_bytes_zero_lock(std::mem::size_of::<T>(), std::mem::align_of::<T>())
            .cast::<T>();
        // SAFETY: freshly bumped uniquely owned aligned slot initialized with `value`.
        unsafe {
            dst.as_ptr().write(value);
            &mut *dst.as_ptr()
        }
    }

    /// Pushes a sealed spill slab while capping `spill_epochs` at
    /// [`MAX_SPILL_EPOCHS`], evicting the lowest-fence entry on overflow.
    #[inline]
    fn push_spill_epoch(&mut self, fence: u64, slab: FrameSlab) {
        if self.spill_epochs.len() >= MAX_SPILL_EPOCHS {
            let oldest_idx = self
                .spill_epochs
                .iter()
                .enumerate()
                .min_by_key(|(_, (f, _))| *f)
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            self.spill_epochs.swap_remove(oldest_idx);
        }
        self.spill_epochs.push((fence, slab));
    }

    /// Seals the active ring slot (and any pending spill slabs) locally behind
    /// GPU `fence` with **zero mutexes and zero atomics**, then advances to the
    /// next unsealed slot if available.
    pub(crate) fn seal_epoch(&mut self, fence: u64) -> usize {
        let mut sealed = 0usize;
        while let Some(slab) = self.spill_full.pop() {
            self.push_spill_epoch(fence, slab);
            sealed += 1;
        }
        if self.spill_active.as_ref().is_some_and(|s| s.used() > 0)
            && let Some(slab) = self.spill_active.take()
        {
            self.push_spill_epoch(fence, slab);
            sealed += 1;
        }
        let cur = &mut self.slots[self.active].0;
        if !cur.sealed && cur.has_data() {
            cur.sealed = true;
            cur.fence = fence;
            sealed += usize::from(cur.slab.as_ref().is_some_and(|s| s.used() > 0))
                + cur.overflow.len();
            if let Some(next) = self.find_unsealed_slot() {
                if next <= self.active {
                    self.local_wraps += 1;
                }
                self.active = next;
            }
        }
        sealed
    }

    /// Checks out a [`PodStream`] backed by a warm slab from the active unsealed
    /// ring slot (zero mutex, zero atomic), or allocates a fresh slab when the
    /// slot slab is already checked out or all 3 slots are in flight.
    pub(crate) fn checkout_stream(
        &mut self,
        worker_id: u32,
        queue_id: u32,
        stream_seq: u64,
    ) -> PodStream {
        if self.slots[self.active].0.sealed
            && let Some(idx) = self.find_unsealed_slot()
        {
            self.active = idx;
        }
        let slot_bytes = self.slot_bytes;
        let reused = if !self.slots[self.active].0.sealed {
            self.slots[self.active].0.slab.take().map(|mut s| {
                s.reset_local();
                s
            })
        } else {
            None
        };
        let slab = reused.unwrap_or_else(|| FrameSlab::new(slot_bytes));
        PodStream::with_slab(slab, slot_bytes, worker_id, queue_id, stream_seq)
    }

    /// Returns a finished [`PodStream`]'s slabs into this arena behind GPU
    /// `fence` for `O(1)` reclamation on [`recycle_completed`]. Zero locks.
    pub(crate) fn seal_stream(&mut self, mut stream: PodStream, fence: u64) -> usize {
        let mut sealed = 0usize;
        for slab in stream.overflow.drain(..) {
            if slab.used() > 0 {
                self.push_spill_epoch(fence, slab);
                sealed += 1;
            }
        }
        if let Some(mut slab) = stream.primary.take() {
            if slab.used() == 0 {
                if slab.cap == self.slot_bytes
                    && !self.slots[self.active].0.sealed
                    && self.slots[self.active].0.slab.is_none()
                {
                    slab.reset_local();
                    self.slots[self.active].0.slab = Some(slab);
                }
            } else if slab.cap == self.slot_bytes
                && !self.slots[self.active].0.sealed
                && self.slots[self.active].0.slab.is_none()
            {
                let cur = &mut self.slots[self.active].0;
                cur.slab = Some(slab);
                cur.sealed = true;
                cur.fence = fence;
                sealed += 1;
                if let Some(next) = self.find_unsealed_slot() {
                    if next <= self.active {
                        self.local_wraps += 1;
                    }
                    self.active = next;
                }
            } else {
                self.push_spill_epoch(fence, slab);
                sealed += 1;
            }
        }
        sealed
    }

    /// Legacy global-ring seal: moves all used unsealed slabs behind GPU `fence`
    /// into `EPOCH_RING`. Once [`on_fence_land`] observes `completed >= fence`,
    /// every sealed slab resets in `O(1)` (`cursor = 0`) and returns to the pool.
    pub(crate) fn seal_for_fence(&mut self, fence: u64) -> usize {
        let mut pending = Vec::new();
        let mut slot_bytes_bumped = 0u64;
        for slot in &mut self.slots {
            if !slot.0.sealed {
                for slab in slot.0.overflow.drain(..) {
                    pending.push(slab);
                }
                if slot.0.slab.as_ref().is_some_and(|s| s.used() > 0)
                    && let Some(slab) = slot.0.slab.take()
                {
                    pending.push(slab);
                }
                slot.0.fence = 0;
                slot_bytes_bumped += slot.0.bytes_bumped;
                slot.0.bytes_bumped = 0;
                slot.0.high_water = 0;
            }
        }
        let _ = slot_bytes_bumped;
        for slab in self.spill_full.drain(..) {
            pending.push(slab);
        }
        if self.spill_active.as_ref().is_some_and(|s| s.used() > 0)
            && let Some(slab) = self.spill_active.take()
        {
            pending.push(slab);
        }
        if pending.is_empty() {
            return 0;
        }
        let sealed = pending.len();
        let mut ring = EPOCH_RING.lock().unwrap_or_else(|e| e.into_inner());
        for slab in pending {
            ring.push_back((fence, slab));
        }
        EPOCH_RING_COUNT.store(ring.len(), Ordering::Release);
        sealed
    }
}

// ---------------------------------------------------------------------------
// `V6-E1` Compact `#[repr(C)]` POD Opcode Stream + `PodStreamWriter`
// ---------------------------------------------------------------------------

/// Alignment of every opcode header and body inside a [`PodStream`] chunk.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_ALIGN: usize = 8;
/// Byte size of [`OpcodeHeader`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_HEADER_BYTES: usize = std::mem::size_of::<OpcodeHeader>();

/// Opcode tags stored in [`OpcodeHeader::kind`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum OpcodeKind {
    Nop = 0,
    Draw = 1,
    Dispatch = 2,
    Copy = 3,
    Barrier = 4,
    RootConst = 5,
    BindTable = 6,
    RtBuild = 7,
    Marker = 8,
    SyncBoundary = 9,
}

#[cfg_attr(not(test), allow(dead_code))]
impl OpcodeKind {
    #[inline(always)]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Nop),
            1 => Some(Self::Draw),
            2 => Some(Self::Dispatch),
            3 => Some(Self::Copy),
            4 => Some(Self::Barrier),
            5 => Some(Self::RootConst),
            6 => Some(Self::BindTable),
            7 => Some(Self::RtBuild),
            8 => Some(Self::Marker),
            9 => Some(Self::SyncBoundary),
            _ => None,
        }
    }

    #[inline(always)]
    pub(crate) const fn body_size(self) -> usize {
        match self {
            Self::Nop => 0,
            Self::Draw => std::mem::size_of::<DrawOp>(),
            Self::Dispatch => std::mem::size_of::<DispatchOp>(),
            Self::Copy => std::mem::size_of::<CopyOp>(),
            Self::Barrier => std::mem::size_of::<BarrierOp>(),
            Self::RootConst => std::mem::size_of::<RootConstOp>(),
            Self::BindTable => std::mem::size_of::<BindTableOp>(),
            Self::RtBuild => std::mem::size_of::<RtBuildOp>(),
            Self::Marker => std::mem::size_of::<MarkerOp>(),
            Self::SyncBoundary => std::mem::size_of::<SyncBoundaryOp>(),
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_HAS_PAYLOAD: u8 = 1 << 0;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_INDIRECT: u8 = 1 << 1;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_SYNC_BEFORE: u8 = 1 << 2;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_SYNC_AFTER: u8 = 1 << 3;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_PRESENT: u8 = 1 << 4;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_FENCE_SIGNAL: u8 = 1 << 5;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_FENCE_WAIT: u8 = 1 << 6;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const OPCODE_FLAG_ASYNC_ELIGIBLE: u8 = 1 << 7;

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const SYNC_FENCE_WAIT: u32 = 1;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const SYNC_FENCE_SIGNAL: u32 = 2;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const SYNC_PRESENT: u32 = 3;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const SYNC_UAV_FLUSH: u32 = 4;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const SYNC_EXEC_SPLIT: u32 = 5;

/// 8-byte header prefixing every variable-length record in a [`PodStream`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct OpcodeHeader {
    pub(crate) kind: u8,
    pub(crate) flags: u8,
    pub(crate) subkind: u16,
    pub(crate) payload_len: u32,
}

/// Fixed 32-byte POD body for [`OpcodeKind::Draw`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct DrawOp {
    pub(crate) pso_id: u32,
    pub(crate) vertex_or_index_count: u32,
    pub(crate) instance_count: u32,
    pub(crate) first_vertex_or_index: u32,
    pub(crate) base_vertex: i32,
    pub(crate) first_instance: u32,
    pub(crate) pass_id: u32,
    pub(crate) flags: u32,
}

/// Fixed 24-byte POD body for [`OpcodeKind::Dispatch`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct DispatchOp {
    pub(crate) pso_id: u32,
    pub(crate) groups_x: u32,
    pub(crate) groups_y: u32,
    pub(crate) groups_z: u32,
    pub(crate) pass_id: u32,
    pub(crate) flags: u32,
}

/// Fixed 32-byte POD body for [`OpcodeKind::Copy`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct CopyOp {
    pub(crate) src_addr: u64,
    pub(crate) dst_addr: u64,
    pub(crate) len_bytes: u64,
    pub(crate) kind: u32,
    pub(crate) flags: u32,
}

/// Fixed 16-byte POD body for [`OpcodeKind::Barrier`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BarrierOp {
    pub(crate) count: u32,
    pub(crate) elem_size: u32,
    pub(crate) sync_scope: u32,
    pub(crate) flags: u32,
}

/// Fixed 16-byte POD body for [`OpcodeKind::RootConst`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct RootConstOp {
    pub(crate) root_param: u16,
    pub(crate) dest_offset: u16,
    pub(crate) word_count: u32,
    pub(crate) stage_mask: u32,
    pub(crate) flags: u32,
}

/// Fixed 24-byte POD body for [`OpcodeKind::BindTable`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BindTableOp {
    pub(crate) gpu_handle: u64,
    pub(crate) root_param: u16,
    pub(crate) heap_kind: u16,
    pub(crate) word_count: u32,
    pub(crate) stage_mask: u32,
    pub(crate) flags: u32,
}

/// Fixed 32-byte POD body for [`OpcodeKind::RtBuild`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct RtBuildOp {
    pub(crate) dest_gpu_va: u64,
    pub(crate) scratch_gpu_va: u64,
    pub(crate) input_gpu_va: u64,
    pub(crate) prim_or_inst_count: u32,
    pub(crate) build_kind: u32,
}

/// Fixed 16-byte POD body for [`OpcodeKind::Marker`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct MarkerOp {
    pub(crate) tag_id: u32,
    pub(crate) color_argb: u32,
    pub(crate) name_len: u32,
    pub(crate) flags: u32,
}

/// Fixed 24-byte POD body for [`OpcodeKind::SyncBoundary`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct SyncBoundaryOp {
    pub(crate) fence_value: u64,
    pub(crate) queue_id: u32,
    pub(crate) kind: u32,
    pub(crate) flags: u32,
    pub(crate) _pad: u32,
}

unsafe impl Pod for OpcodeHeader {}
unsafe impl Pod for DrawOp {}
unsafe impl Pod for DispatchOp {}
unsafe impl Pod for CopyOp {}
unsafe impl Pod for BarrierOp {}
unsafe impl Pod for RootConstOp {}
unsafe impl Pod for BindTableOp {}
unsafe impl Pod for RtBuildOp {}
unsafe impl Pod for MarkerOp {}
unsafe impl Pod for SyncBoundaryOp {}

const _: () = {
    assert!(std::mem::align_of::<CachePadded<EpochSlot>>() >= 64);
    assert!(std::mem::size_of::<CachePadded<EpochSlot>>() % 64 == 0);
    assert!(std::mem::size_of::<OpcodeHeader>() == 8);
    assert!(std::mem::size_of::<DrawOp>() == 32);
    assert!(std::mem::size_of::<DispatchOp>() == 24);
    assert!(std::mem::size_of::<CopyOp>() == 32);
    assert!(std::mem::size_of::<BarrierOp>() == 16);
    assert!(std::mem::size_of::<RootConstOp>() == 16);
    assert!(std::mem::size_of::<BindTableOp>() == 24);
    assert!(std::mem::size_of::<RtBuildOp>() == 32);
    assert!(std::mem::size_of::<MarkerOp>() == 16);
    assert!(std::mem::size_of::<SyncBoundaryOp>() == 24);
    assert!(std::mem::size_of::<OpcodeHeader>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<DrawOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<DispatchOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<CopyOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<BarrierOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<RootConstOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<BindTableOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<RtBuildOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<MarkerOp>() % OPCODE_ALIGN == 0);
    assert!(std::mem::size_of::<SyncBoundaryOp>() % OPCODE_ALIGN == 0);
};

/// Single-owner chunked POD opcode stream backed by 64-byte-aligned [`FrameSlab`]s.
/// `Send` across threads so workers can hand sealed streams straight to
/// [`FrameCompiler`] with zero copies.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PodStream {
    primary: Option<FrameSlab>,
    overflow: Vec<FrameSlab>,
    chunk_cap: usize,
    pub(crate) worker_id: u32,
    pub(crate) queue_id: u32,
    pub(crate) stream_seq: u64,
    pub(crate) op_count: u32,
    pub(crate) draw_count: u32,
    pub(crate) dispatch_count: u32,
    pub(crate) copy_count: u32,
    pub(crate) barrier_count: u32,
    pub(crate) rt_build_count: u32,
    pub(crate) sync_flags: u8,
    pub(crate) total_bytes: u64,
    pub(crate) overflow_chunks: u32,
}

#[cfg_attr(not(test), allow(dead_code))]
impl PodStream {
    pub(crate) fn new(chunk_cap: usize, worker_id: u32, queue_id: u32, stream_seq: u64) -> Self {
        let cap = chunk_cap.max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        Self {
            primary: None,
            overflow: Vec::new(),
            chunk_cap: cap,
            worker_id,
            queue_id,
            stream_seq,
            op_count: 0,
            draw_count: 0,
            dispatch_count: 0,
            copy_count: 0,
            barrier_count: 0,
            rt_build_count: 0,
            sync_flags: 0,
            total_bytes: 0,
            overflow_chunks: 0,
        }
    }

    fn with_slab(
        slab: FrameSlab,
        chunk_cap: usize,
        worker_id: u32,
        queue_id: u32,
        stream_seq: u64,
    ) -> Self {
        let cap = chunk_cap.max(SLAB_ALIGN).next_multiple_of(SLAB_ALIGN);
        Self {
            primary: Some(slab),
            overflow: Vec::new(),
            chunk_cap: cap,
            worker_id,
            queue_id,
            stream_seq,
            op_count: 0,
            draw_count: 0,
            dispatch_count: 0,
            copy_count: 0,
            barrier_count: 0,
            rt_build_count: 0,
            sync_flags: 0,
            total_bytes: 0,
            overflow_chunks: 0,
        }
    }

    #[inline]
    pub(crate) fn chunk_count(&self) -> usize {
        usize::from(self.primary.is_some()) + self.overflow.len()
    }

    #[inline]
    fn chunk_slab(&self, idx: usize) -> Option<&FrameSlab> {
        match &self.primary {
            Some(p) if idx == 0 => Some(p),
            Some(_) => self.overflow.get(idx - 1),
            None => self.overflow.get(idx),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.op_count == 0
    }

    #[inline]
    pub(crate) fn iter(&self) -> PodStreamIter<'_> {
        PodStreamIter { stream: self, chunk_idx: 0, offset: 0, byte_end: None }
    }

    /// Iterates decoded opcodes within a single chunk byte range (used to replay
    /// [`BatchSpan`] slices emitted by [`FrameCompiler`]).
    #[inline]
    pub(crate) fn iter_span(&self, span: BatchSpan) -> PodStreamIter<'_> {
        PodStreamIter {
            stream: self,
            chunk_idx: span.chunk_idx as usize,
            offset: span.byte_start as usize,
            byte_end: Some(span.byte_end as usize),
        }
    }
}

/// Zero-lock single-owner writer appending `#[repr(C)]` opcodes and contiguous
/// payloads into a [`PodStream`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PodStreamWriter<'a> {
    stream: &'a mut PodStream,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<'a> PodStreamWriter<'a> {
    #[inline(always)]
    pub(crate) fn new(stream: &'a mut PodStream) -> Self {
        Self { stream }
    }

    /// Allocates one contiguous 8-byte-aligned record slot inside a single slab
    /// (zero mutexes, zero atomics; spills to an overflow slab if needed).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn write_record_ptrs(
        &mut self,
        kind: OpcodeKind,
        flags: u8,
        subkind: u16,
        body_ptr: *const u8,
        body_len: usize,
        payload_ptr: *const u8,
        payload_len: usize,
    ) {
        debug_assert_eq!(body_len, kind.body_size());
        let payload_u32 = u32::try_from(payload_len).expect("PodStream payload exceeds u32::MAX");
        let unpadded = OPCODE_HEADER_BYTES
            .checked_add(body_len)
            .and_then(|v| v.checked_add(payload_len))
            .expect("PodStream record size overflow");
        let record_bytes = unpadded.next_multiple_of(OPCODE_ALIGN);
        assert!(record_bytes <= u32::MAX as usize, "PodStream record exceeds u32::MAX");

        let final_flags = if payload_len > 0 {
            flags | OPCODE_FLAG_HAS_PAYLOAD
        } else {
            flags & !OPCODE_FLAG_HAS_PAYLOAD
        };

        let dst = if let Some(active) = self.stream.overflow.last_mut().or(self.stream.primary.as_mut())
            && let Some(ptr) = active.alloc_raw_local(record_bytes, OPCODE_ALIGN)
        {
            ptr
        } else {
            let cap = if record_bytes <= self.stream.chunk_cap {
                self.stream.chunk_cap
            } else {
                record_bytes.next_power_of_two()
            };
            let mut slab = FrameSlab::new(cap);
            let ptr = slab
                .alloc_raw_local(record_bytes, OPCODE_ALIGN)
                .expect("fresh PodStream slab fits record");
            if self.stream.primary.is_none() {
                self.stream.primary = Some(slab);
            } else {
                self.stream.overflow.push(slab);
                self.stream.overflow_chunks += 1;
            }
            ptr
        };

        let header = OpcodeHeader {
            kind: kind as u8,
            flags: final_flags,
            subkind,
            payload_len: payload_u32,
        };
        // SAFETY: `dst` is 8-byte aligned and uniquely owns `record_bytes` initialized below.
        unsafe {
            let base = dst.as_ptr();
            base.cast::<OpcodeHeader>().write(header);
            if body_len > 0 {
                std::ptr::copy_nonoverlapping(body_ptr, base.add(OPCODE_HEADER_BYTES), body_len);
            }
            if payload_len > 0 {
                std::ptr::copy_nonoverlapping(
                    payload_ptr,
                    base.add(OPCODE_HEADER_BYTES + body_len),
                    payload_len,
                );
            }
            // Zero trailing alignment pad bytes (0..7) so every record is deterministic.
            let pad = record_bytes - unpadded;
            if pad > 0 {
                std::ptr::write_bytes(base.add(unpadded), 0, pad);
            }
        }

        self.stream.op_count += 1;
        self.stream.total_bytes += record_bytes as u64;
        self.stream.sync_flags |= final_flags
            & (OPCODE_FLAG_SYNC_BEFORE
                | OPCODE_FLAG_SYNC_AFTER
                | OPCODE_FLAG_PRESENT
                | OPCODE_FLAG_FENCE_SIGNAL
                | OPCODE_FLAG_FENCE_WAIT);
    }

    #[inline]
    pub(crate) fn write_nop(&mut self) {
        self.write_record_ptrs(OpcodeKind::Nop, 0, 0, std::ptr::null(), 0, std::ptr::null(), 0);
    }

    #[inline]
    pub(crate) fn write_draw(&mut self, op: DrawOp, extra_flags: u8, payload: &[u8]) {
        self.write_record_ptrs(
            OpcodeKind::Draw,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<DrawOp>(),
            payload.as_ptr(),
            payload.len(),
        );
        self.stream.draw_count += 1;
    }

    #[inline]
    pub(crate) fn write_draw_pod<T: Pod>(&mut self, op: DrawOp, extra_flags: u8, payload: &[T]) {
        let bytes = std::mem::size_of_val(payload);
        self.write_record_ptrs(
            OpcodeKind::Draw,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<DrawOp>(),
            payload.as_ptr().cast::<u8>(),
            bytes,
        );
        self.stream.draw_count += 1;
    }

    #[inline]
    pub(crate) fn write_dispatch(&mut self, op: DispatchOp, extra_flags: u8, payload: &[u8]) {
        self.write_record_ptrs(
            OpcodeKind::Dispatch,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<DispatchOp>(),
            payload.as_ptr(),
            payload.len(),
        );
        self.stream.dispatch_count += 1;
    }

    #[inline]
    pub(crate) fn write_copy(&mut self, op: CopyOp, extra_flags: u8, payload: &[u8]) {
        self.write_record_ptrs(
            OpcodeKind::Copy,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<CopyOp>(),
            payload.as_ptr(),
            payload.len(),
        );
        self.stream.copy_count += 1;
    }

    /// Writes a barrier opcode with a contiguous slice of `Pod` barrier records
    /// (copied as raw bytes without forming `&[u8]` over any struct padding).
    #[inline]
    pub(crate) fn write_barrier_pod<T: Pod>(
        &mut self,
        sync_scope: u32,
        flags: u32,
        extra_flags: u8,
        barriers: &[T],
    ) {
        let op = BarrierOp {
            count: u32::try_from(barriers.len()).expect("barrier count exceeds u32::MAX"),
            elem_size: std::mem::size_of::<T>() as u32,
            sync_scope,
            flags,
        };
        let bytes = std::mem::size_of_val(barriers);
        self.write_record_ptrs(
            OpcodeKind::Barrier,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<BarrierOp>(),
            barriers.as_ptr().cast::<u8>(),
            bytes,
        );
        self.stream.barrier_count += 1;
    }

    #[inline]
    pub(crate) fn write_root_const(
        &mut self,
        root_param: u16,
        dest_offset: u16,
        stage_mask: u32,
        flags: u32,
        extra_flags: u8,
        words: &[u32],
    ) {
        let op = RootConstOp {
            root_param,
            dest_offset,
            word_count: u32::try_from(words.len()).expect("root const word count exceeds u32::MAX"),
            stage_mask,
            flags,
        };
        self.write_record_ptrs(
            OpcodeKind::RootConst,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<RootConstOp>(),
            words.as_ptr().cast::<u8>(),
            std::mem::size_of_val(words),
        );
    }

    #[inline]
    pub(crate) fn write_bind_table(&mut self, op: BindTableOp, extra_flags: u8, extra_payload: &[u8]) {
        self.write_record_ptrs(
            OpcodeKind::BindTable,
            extra_flags,
            op.heap_kind,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<BindTableOp>(),
            extra_payload.as_ptr(),
            extra_payload.len(),
        );
    }

    #[inline]
    pub(crate) fn write_rt_build(&mut self, op: RtBuildOp, extra_flags: u8, payload: &[u8]) {
        self.write_record_ptrs(
            OpcodeKind::RtBuild,
            extra_flags,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<RtBuildOp>(),
            payload.as_ptr(),
            payload.len(),
        );
        self.stream.rt_build_count += 1;
    }

    #[inline]
    pub(crate) fn write_marker(&mut self, tag_id: u32, color_argb: u32, flags: u32, name: &str) {
        let bytes = name.as_bytes();
        let op = MarkerOp {
            tag_id,
            color_argb,
            name_len: u32::try_from(bytes.len()).expect("marker name exceeds u32::MAX"),
            flags,
        };
        self.write_record_ptrs(
            OpcodeKind::Marker,
            0,
            0,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<MarkerOp>(),
            bytes.as_ptr(),
            bytes.len(),
        );
    }

    #[inline]
    pub(crate) fn write_sync_boundary(&mut self, op: SyncBoundaryOp) {
        let flags = match op.kind {
            SYNC_FENCE_WAIT => OPCODE_FLAG_FENCE_WAIT | OPCODE_FLAG_SYNC_BEFORE,
            SYNC_FENCE_SIGNAL => OPCODE_FLAG_FENCE_SIGNAL | OPCODE_FLAG_SYNC_AFTER,
            SYNC_PRESENT => OPCODE_FLAG_PRESENT | OPCODE_FLAG_SYNC_AFTER,
            SYNC_UAV_FLUSH | SYNC_EXEC_SPLIT => OPCODE_FLAG_SYNC_AFTER,
            _ => 0,
        };
        self.write_record_ptrs(
            OpcodeKind::SyncBoundary,
            flags,
            op.kind as u16,
            std::ptr::from_ref(&op).cast::<u8>(),
            std::mem::size_of::<SyncBoundaryOp>(),
            std::ptr::null(),
            0,
        );
    }
}

/// Borrowed decoded record yielded by [`PodStreamIter`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct DecodedOp<'a> {
    pub(crate) header: OpcodeHeader,
    pub(crate) kind: OpcodeKind,
    pub(crate) chunk_idx: u32,
    pub(crate) byte_start: u32,
    pub(crate) byte_end: u32,
    body_ptr: *const u8,
    payload_ptr: *const u8,
    payload_len: usize,
    _marker: PhantomData<&'a [u8]>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<'a> DecodedOp<'a> {
    #[inline]
    unsafe fn read_body<T: Pod>(&self, expected: OpcodeKind) -> Option<T> {
        if self.kind != expected {
            return None;
        }
        // SAFETY: writer always writes `body_size` initialized bytes at 8-byte alignment.
        Some(unsafe { std::ptr::read_unaligned(self.body_ptr.cast::<T>()) })
    }

    #[inline]
    pub(crate) fn as_draw(&self) -> Option<DrawOp> {
        unsafe { self.read_body(OpcodeKind::Draw) }
    }

    #[inline]
    pub(crate) fn as_dispatch(&self) -> Option<DispatchOp> {
        unsafe { self.read_body(OpcodeKind::Dispatch) }
    }

    #[inline]
    pub(crate) fn as_copy(&self) -> Option<CopyOp> {
        unsafe { self.read_body(OpcodeKind::Copy) }
    }

    #[inline]
    pub(crate) fn as_barrier(&self) -> Option<BarrierOp> {
        unsafe { self.read_body(OpcodeKind::Barrier) }
    }

    #[inline]
    pub(crate) fn as_root_const(&self) -> Option<RootConstOp> {
        unsafe { self.read_body(OpcodeKind::RootConst) }
    }

    #[inline]
    pub(crate) fn as_bind_table(&self) -> Option<BindTableOp> {
        unsafe { self.read_body(OpcodeKind::BindTable) }
    }

    #[inline]
    pub(crate) fn as_rt_build(&self) -> Option<RtBuildOp> {
        unsafe { self.read_body(OpcodeKind::RtBuild) }
    }

    #[inline]
    pub(crate) fn as_marker(&self) -> Option<MarkerOp> {
        unsafe { self.read_body(OpcodeKind::Marker) }
    }

    #[inline]
    pub(crate) fn as_sync_boundary(&self) -> Option<SyncBoundaryOp> {
        unsafe { self.read_body(OpcodeKind::SyncBoundary) }
    }

    /// Raw initialized byte slice view for byte/UTF-8 payloads.
    #[inline]
    pub(crate) fn payload_bytes(&self) -> &'a [u8] {
        if self.payload_len == 0 {
            &[]
        } else {
            // SAFETY: caller only uses this for initialized byte payloads within `chunk`.
            unsafe { std::slice::from_raw_parts(self.payload_ptr, self.payload_len) }
        }
    }

    #[inline]
    pub(crate) fn payload_str(&self) -> Option<&'a str> {
        std::str::from_utf8(self.payload_bytes()).ok()
    }

    /// Copies a contiguous POD payload (such as `u32` root constants or
    /// `Barrier` records) into `out` without alignment or padding hazards.
    pub(crate) fn copy_payload_pod<T: Pod>(&self, out: &mut Vec<T>) -> bool {
        let elem = std::mem::size_of::<T>();
        if self.payload_len == 0 {
            return true;
        }
        if elem == 0 || self.payload_len % elem != 0 {
            return false;
        }
        let count = self.payload_len / elem;
        let old_len = out.len();
        out.reserve(count);
        // SAFETY: `out` has spare capacity for `count` `T` values, and
        // `payload_ptr` holds `self.payload_len` bytes copied from `T` values.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.payload_ptr,
                out.as_mut_ptr().add(old_len).cast::<u8>(),
                self.payload_len,
            );
            out.set_len(old_len + count);
        }
        true
    }
}

/// Sequential zero-allocation iterator over a [`PodStream`] or [`BatchSpan`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct PodStreamIter<'a> {
    stream: &'a PodStream,
    chunk_idx: usize,
    offset: usize,
    byte_end: Option<usize>,
}

impl<'a> Iterator for PodStreamIter<'a> {
    type Item = DecodedOp<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let slab = self.stream.chunk_slab(self.chunk_idx)?;
            let bytes = slab.used_bytes();
            let limit = self.byte_end.map_or(bytes.len(), |end| end.min(bytes.len()));
            if self.offset >= limit {
                if self.byte_end.is_some() {
                    return None;
                }
                self.chunk_idx += 1;
                self.offset = 0;
                continue;
            }
            if limit - self.offset < OPCODE_HEADER_BYTES {
                return None;
            }
            // SAFETY: writer aligns every record start to `OPCODE_ALIGN` (8 >= align_of(4)).
            let header = unsafe {
                std::ptr::read(bytes.as_ptr().add(self.offset).cast::<OpcodeHeader>())
            };
            let kind = OpcodeKind::from_u8(header.kind)?;
            let body_len = kind.body_size();
            let payload_len = header.payload_len as usize;
            let unpadded = OPCODE_HEADER_BYTES.checked_add(body_len)?.checked_add(payload_len)?;
            let record_bytes = unpadded.next_multiple_of(OPCODE_ALIGN);
            let end = self.offset.checked_add(record_bytes)?;
            if end > limit {
                return None;
            }
            let start = self.offset;
            self.offset = end;
            // SAFETY: `start..end` lies strictly inside `bytes`.
            let (body_ptr, payload_ptr) = unsafe {
                let base = bytes.as_ptr().add(start);
                (
                    base.add(OPCODE_HEADER_BYTES),
                    base.add(OPCODE_HEADER_BYTES + body_len),
                )
            };
            return Some(DecodedOp {
                header,
                kind,
                chunk_idx: self.chunk_idx as u32,
                byte_start: start as u32,
                byte_end: end as u32,
                body_ptr,
                payload_ptr,
                payload_len,
                _marker: PhantomData,
            });
        }
    }
}

// ---------------------------------------------------------------------------
// `V6-E1` Frame Compiler (`LARP_FRAME_COMPILER=0|1`, default `0`)
// ---------------------------------------------------------------------------

static FRAME_COMPILER_CACHE: AtomicU8 = AtomicU8::new(0);

#[cfg_attr(not(test), allow(dead_code))]
fn parse_frame_compiler_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    )
}

/// Feature gate `LARP_FRAME_COMPILER=0|1` (default `0` until Batch 2 wires
/// `host.rs` and proves wins in A/B).
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn frame_compiler_enabled() -> bool {
    match FRAME_COMPILER_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_frame_compiler_enabled(),
    }
}

#[cold]
#[inline(never)]
#[cfg_attr(not(test), allow(dead_code))]
fn init_frame_compiler_enabled() -> bool {
    let raw = std::env::var("LARP_FRAME_COMPILER").ok();
    let on = parse_frame_compiler_flag(raw.as_deref());
    FRAME_COMPILER_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(on, "frame_arena: POD stream FrameCompiler (LARP_FRAME_COMPILER)");
    on
}

/// Tuning knobs for [`FrameCompiler`] coalescing into `8-16` physical batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct FrameCompilerConfig {
    pub(crate) target_min_batches: usize,
    pub(crate) target_max_batches: usize,
    pub(crate) min_ops_for_split: u32,
    pub(crate) min_weight_for_split: u64,
    /// `0` means auto-derive budget from total frame weight / target batches.
    pub(crate) max_weight_per_batch: u64,
}

impl Default for FrameCompilerConfig {
    fn default() -> Self {
        Self {
            target_min_batches: 8,
            target_max_batches: 16,
            min_ops_for_split: 16,
            min_weight_for_split: 32,
            max_weight_per_batch: 0,
        }
    }
}

/// Reason a [`CompiledBatch`] was closed.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) enum BatchSplitReason {
    None = 0,
    QueueChange = 1,
    FenceWait = 2,
    FenceSignal = 3,
    Present = 4,
    UavFlush = 5,
    Budget = 6,
    EndOfFrame = 7,
    ExecSplit = 8,
}

/// Contiguous byte range of opcodes inside one [`PodStream`] chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BatchSpan {
    pub(crate) stream_idx: u32,
    pub(crate) chunk_idx: u32,
    pub(crate) byte_start: u32,
    pub(crate) byte_end: u32,
    pub(crate) op_start: u32,
    pub(crate) op_count: u32,
}

/// One physical D3D12 command-list batch produced by [`FrameCompiler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct CompiledBatch {
    pub(crate) batch_index: u32,
    pub(crate) queue_id: u32,
    pub(crate) span_start: u32,
    pub(crate) span_len: u32,
    pub(crate) op_count: u32,
    pub(crate) draw_count: u32,
    pub(crate) dispatch_count: u32,
    pub(crate) copy_count: u32,
    pub(crate) barrier_count: u32,
    pub(crate) rt_build_count: u32,
    pub(crate) weight: u64,
    pub(crate) wait_fence: Option<u64>,
    pub(crate) signal_fence: Option<u64>,
    pub(crate) ends_with_present: bool,
    pub(crate) split_reason: BatchSplitReason,
}

/// Summary telemetry for one [`FrameCompiler`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct CompileStats {
    pub(crate) input_streams: usize,
    pub(crate) input_ops: u64,
    pub(crate) output_batches: usize,
    pub(crate) coalesced_stream_joins: u64,
    pub(crate) sync_splits: u64,
    pub(crate) budget_splits: u64,
    pub(crate) total_weight: u64,
}

/// Reusable compiled batch plan with flat span storage (zero per-batch `Vec`).
#[derive(Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct CompiledFrame {
    batches: Vec<CompiledBatch>,
    spans: Vec<BatchSpan>,
    stats: CompileStats,
}

#[cfg_attr(not(test), allow(dead_code))]
impl CompiledFrame {
    pub(crate) fn clear(&mut self) {
        self.batches.clear();
        self.spans.clear();
        self.stats = CompileStats::default();
    }

    #[inline(always)]
    pub(crate) fn batches(&self) -> &[CompiledBatch] {
        &self.batches
    }

    #[inline(always)]
    pub(crate) fn batch_spans(&self, batch: &CompiledBatch) -> &[BatchSpan] {
        let start = batch.span_start as usize;
        let end = start + batch.span_len as usize;
        &self.spans[start..end]
    }

    #[inline(always)]
    pub(crate) fn stats(&self) -> CompileStats {
        self.stats
    }
}

#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
fn op_weight(kind: OpcodeKind) -> u64 {
    match kind {
        OpcodeKind::Draw => 1,
        OpcodeKind::Dispatch => 2,
        OpcodeKind::Copy => 1,
        OpcodeKind::Barrier => 1,
        OpcodeKind::RootConst => 1,
        OpcodeKind::BindTable => 1,
        OpcodeKind::RtBuild => 16,
        OpcodeKind::Marker | OpcodeKind::Nop | OpcodeKind::SyncBoundary => 0,
    }
}

/// Late-bind frame compiler coalescing contiguous submitted worker [`PodStream`]s
/// across `ExecuteCommandLists` into `8-16` physical command-list batches while
/// preserving exact submit order and hard queue/fence/present boundaries.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct FrameCompiler {
    config: FrameCompilerConfig,
    plan: CompiledFrame,
}

impl Default for FrameCompiler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl FrameCompiler {
    pub(crate) fn new() -> Self {
        Self::with_config(FrameCompilerConfig::default())
    }

    pub(crate) fn with_config(config: FrameCompilerConfig) -> Self {
        Self { config, plan: CompiledFrame::default() }
    }

    /// Compiles `streams` into the compiler's internal reusable [`CompiledFrame`].
    pub(crate) fn compile<'a>(&'a mut self, streams: &[PodStream]) -> &'a CompiledFrame {
        let config = self.config;
        Self::compile_with_config(config, streams, &mut self.plan);
        &self.plan
    }

    /// Compiles `streams` into caller-owned `out` with zero allocations once warm.
    pub(crate) fn compile_into(&self, streams: &[PodStream], out: &mut CompiledFrame) {
        Self::compile_with_config(self.config, streams, out);
    }

    fn compile_with_config(
        config: FrameCompilerConfig,
        streams: &[PodStream],
        out: &mut CompiledFrame,
    ) {
        out.clear();
        out.stats.input_streams = streams.len();
        if streams.is_empty() {
            return;
        }

        // Pass 1: total ops and weight for balanced 8-16 batch budget sizing.
        let mut total_ops = 0u64;
        let mut total_weight = 0u64;
        for stream in streams {
            for op in stream.iter() {
                total_ops += 1;
                total_weight += op_weight(op.kind);
            }
        }
        out.stats.input_ops = total_ops;
        out.stats.total_weight = total_weight;
        if total_ops == 0 {
            return;
        }

        let min_b = config.target_min_batches.max(1);
        let max_b = config.target_max_batches.max(min_b);
        let target_b = ((min_b + max_b) / 2).clamp(1, total_ops as usize);
        let explicit_budget = config.max_weight_per_batch > 0;
        let batch_budget = if explicit_budget {
            config.max_weight_per_batch
        } else if total_ops < u64::from(config.min_ops_for_split)
            || total_weight < config.min_weight_for_split
        {
            u64::MAX
        } else {
            total_weight.div_ceil(target_b as u64).max(1)
        };

        let mut cur: Option<CompiledBatch> = None;
        let mut open_span: Option<BatchSpan> = None;
        let mut last_stream_in_batch: Option<u32> = None;
        let mut soft_splits_used = 0usize;

        let flush_span = |cur: &mut CompiledBatch, open_span: &mut Option<BatchSpan>, spans: &mut Vec<BatchSpan>| {
            if let Some(span) = open_span.take() {
                spans.push(span);
                cur.span_len += 1;
            }
        };

        let flush_batch = |cur: &mut Option<CompiledBatch>,
                           open_span: &mut Option<BatchSpan>,
                           last_stream: &mut Option<u32>,
                           out: &mut CompiledFrame,
                           reason: BatchSplitReason| {
            if let Some(mut batch) = cur.take() {
                flush_span(&mut batch, open_span, &mut out.spans);
                if batch.op_count > 0
                    || batch.wait_fence.is_some()
                    || batch.signal_fence.is_some()
                    || batch.ends_with_present
                {
                    batch.batch_index = out.batches.len() as u32;
                    batch.split_reason = reason;
                    match reason {
                        BatchSplitReason::QueueChange
                        | BatchSplitReason::FenceWait
                        | BatchSplitReason::FenceSignal
                        | BatchSplitReason::Present
                        | BatchSplitReason::UavFlush
                        | BatchSplitReason::ExecSplit => out.stats.sync_splits += 1,
                        BatchSplitReason::Budget => out.stats.budget_splits += 1,
                        BatchSplitReason::None | BatchSplitReason::EndOfFrame => {}
                    }
                    out.batches.push(batch);
                }
            }
            *last_stream = None;
        };

        fn ensure_batch(cur: &mut Option<CompiledBatch>, spans_len: usize, queue_id: u32) -> &mut CompiledBatch {
            cur.get_or_insert(CompiledBatch {
                batch_index: 0,
                queue_id,
                span_start: spans_len as u32,
                span_len: 0,
                op_count: 0,
                draw_count: 0,
                dispatch_count: 0,
                copy_count: 0,
                barrier_count: 0,
                rt_build_count: 0,
                weight: 0,
                wait_fence: None,
                signal_fence: None,
                ends_with_present: false,
                split_reason: BatchSplitReason::None,
            })
        }

        for (stream_idx, stream) in streams.iter().enumerate() {
            let s_idx = stream_idx as u32;
            if let Some(batch) = cur.as_ref()
                && batch.queue_id != stream.queue_id
            {
                flush_batch(
                    &mut cur,
                    &mut open_span,
                    &mut last_stream_in_batch,
                    out,
                    BatchSplitReason::QueueChange,
                );
            }

            let mut op_idx = 0u32;
            for op in stream.iter() {
                let weight = op_weight(op.kind);

                // Hard pre-op sync boundaries split cleanly before this op.
                let is_sync_wait_op = op.kind == OpcodeKind::SyncBoundary
                    && op.as_sync_boundary().is_some_and(|s| s.kind == SYNC_FENCE_WAIT);
                let is_pre_sync_flag =
                    (op.header.flags & (OPCODE_FLAG_SYNC_BEFORE | OPCODE_FLAG_FENCE_WAIT)) != 0;

                if is_sync_wait_op {
                    let wait_val = op.as_sync_boundary().map(|s| s.fence_value);
                    if cur.as_ref().is_some_and(|b| b.op_count > 0 || b.wait_fence.is_some()) {
                        flush_batch(
                            &mut cur,
                            &mut open_span,
                            &mut last_stream_in_batch,
                            out,
                            BatchSplitReason::FenceWait,
                        );
                    }
                    let batch = ensure_batch(&mut cur, out.spans.len(), stream.queue_id);
                    batch.wait_fence = wait_val;
                } else if is_pre_sync_flag && cur.as_ref().is_some_and(|b| b.op_count > 0) {
                    flush_batch(
                        &mut cur,
                        &mut open_span,
                        &mut last_stream_in_batch,
                        out,
                        BatchSplitReason::FenceWait,
                    );
                } else if cur.as_ref().is_some_and(|batch| {
                    batch.op_count > 0
                        && batch.weight >= batch_budget
                        && (explicit_budget || soft_splits_used + 1 < max_b)
                        && weight > 0
                }) {
                    flush_batch(
                        &mut cur,
                        &mut open_span,
                        &mut last_stream_in_batch,
                        out,
                        BatchSplitReason::Budget,
                    );
                    soft_splits_used += 1;
                }

                let batch = ensure_batch(&mut cur, out.spans.len(), stream.queue_id);
                if let Some(prev_s) = last_stream_in_batch
                    && prev_s != s_idx
                {
                    out.stats.coalesced_stream_joins += 1;
                }
                last_stream_in_batch = Some(s_idx);

                let extended = match open_span.as_mut() {
                    Some(span)
                        if span.stream_idx == s_idx
                            && span.chunk_idx == op.chunk_idx
                            && span.byte_end == op.byte_start =>
                    {
                        span.byte_end = op.byte_end;
                        span.op_count += 1;
                        true
                    }
                    _ => false,
                };
                if !extended {
                    flush_span(batch, &mut open_span, &mut out.spans);
                    open_span = Some(BatchSpan {
                        stream_idx: s_idx,
                        chunk_idx: op.chunk_idx,
                        byte_start: op.byte_start,
                        byte_end: op.byte_end,
                        op_start: op_idx,
                        op_count: 1,
                    });
                }

                batch.op_count += 1;
                batch.weight += weight;
                match op.kind {
                    OpcodeKind::Draw => batch.draw_count += 1,
                    OpcodeKind::Dispatch => batch.dispatch_count += 1,
                    OpcodeKind::Copy => batch.copy_count += 1,
                    OpcodeKind::Barrier => batch.barrier_count += 1,
                    OpcodeKind::RtBuild => batch.rt_build_count += 1,
                    OpcodeKind::RootConst
                    | OpcodeKind::BindTable
                    | OpcodeKind::Marker
                    | OpcodeKind::Nop
                    | OpcodeKind::SyncBoundary => {}
                }

                // Hard post-op sync boundaries close immediately after this op.
                let mut post_reason = BatchSplitReason::None;
                if op.kind == OpcodeKind::SyncBoundary
                    && let Some(sync) = op.as_sync_boundary()
                {
                    match sync.kind {
                        SYNC_FENCE_SIGNAL => {
                            batch.signal_fence = Some(sync.fence_value);
                            post_reason = BatchSplitReason::FenceSignal;
                        }
                        SYNC_PRESENT => {
                            batch.ends_with_present = true;
                            post_reason = BatchSplitReason::Present;
                        }
                        SYNC_UAV_FLUSH => {
                            post_reason = BatchSplitReason::UavFlush;
                        }
                        SYNC_EXEC_SPLIT => {
                            post_reason = BatchSplitReason::ExecSplit;
                        }
                        _ => {}
                    }
                } else if (op.header.flags & OPCODE_FLAG_PRESENT) != 0 {
                    batch.ends_with_present = true;
                    post_reason = BatchSplitReason::Present;
                } else if (op.header.flags & OPCODE_FLAG_FENCE_SIGNAL) != 0 {
                    post_reason = BatchSplitReason::FenceSignal;
                } else if (op.header.flags & OPCODE_FLAG_SYNC_AFTER) != 0 {
                    post_reason = BatchSplitReason::UavFlush;
                }

                if post_reason != BatchSplitReason::None {
                    flush_batch(&mut cur, &mut open_span, &mut last_stream_in_batch, out, post_reason);
                }

                op_idx += 1;
            }
        }

        if cur.is_some() {
            flush_batch(
                &mut cur,
                &mut open_span,
                &mut last_stream_in_batch,
                out,
                BatchSplitReason::EndOfFrame,
            );
        }
        out.stats.output_batches = out.batches.len();
    }
}

/// Monotonic GPU fence completion watermark feeding per-worker [`FrameEpochArena`]
/// slot recycling when `LARP_FRAME_COMPILER=1`.
static COMPLETED_FENCE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static WORKER_EPOCH_ARENA: RefCell<FrameEpochArena> = const { RefCell::new(FrameEpochArena::new()) };
}

/// Latest GPU fence completion watermark observed by [`on_fence_land`].
#[inline(always)]
#[allow(dead_code)]
pub(crate) fn completed_fence() -> u64 {
    COMPLETED_FENCE.load(Ordering::Acquire)
}

/// Runs `f` with the calling thread's lock-free 3-ring [`FrameEpochArena`],
/// recycling completed slots against [`completed_fence`] only when requested.
#[allow(dead_code)]
pub(crate) fn with_worker_epoch_arena<R>(f: impl FnOnce(&mut FrameEpochArena) -> R) -> R {
    WORKER_EPOCH_ARENA.with(|cell| {
        let mut arena = cell.borrow_mut();
        f(&mut arena)
    })
}

/// Checks out a [`PodStream`] from the calling thread's [`FrameEpochArena`]
/// after recycling any slots completed by [`completed_fence`].
#[allow(dead_code)]
pub(crate) fn checkout_worker_stream(worker_id: u32, queue_id: u32, stream_seq: u64) -> PodStream {
    let done = completed_fence();
    WORKER_EPOCH_ARENA.with(|cell| {
        let mut arena = cell.borrow_mut();
        arena.recycle_completed(done);
        arena.checkout_stream(worker_id, queue_id, stream_seq)
    })
}

/// Seals a finished [`PodStream`] behind GPU `fence` inside the calling thread's
/// [`FrameEpochArena`] for `O(1)` epoch recycling.
#[allow(dead_code)]
pub(crate) fn seal_worker_stream(stream: PodStream, fence: u64) -> usize {
    let done = completed_fence();
    WORKER_EPOCH_ARENA.with(|cell| {
        let mut arena = cell.borrow_mut();
        arena.recycle_completed(done);
        arena.seal_stream(stream, fence)
    })
}

/// Compiles submitted worker [`PodStream`]s into `out` using [`FrameCompiler`].
#[allow(dead_code)]
pub(crate) fn compile_worker_streams(streams: &[PodStream], out: &mut CompiledFrame) {
    let compiler = FrameCompiler::new();
    compiler.compile_into(streams, out);
}

/// Advances the monotonic GPU fence watermark used by per-worker
/// [`FrameEpochArena`] 3-ring slot recycling.
#[inline(always)]
pub(crate) fn advance_completed_fence(completed_fence: u64) {
    COMPLETED_FENCE.fetch_max(completed_fence, Ordering::Release);
}

/// Reclaims all sealed worker [`FrameSlab`]s with `fence <= completed_fence` in
/// `O(1)` (`cursor = 0`) back into the sharded worker slab pool. Lock-free fast
/// exit when no slabs are pending.
#[inline]
pub(crate) fn on_fence_land(completed_fence: u64) -> usize {
    if FRAME_COMPILER_CACHE.load(Ordering::Relaxed) == 2 || super::frame_compiler::enabled() {
        COMPLETED_FENCE.fetch_max(completed_fence, Ordering::Release);
    }
    if EPOCH_RING_COUNT.load(Ordering::Acquire) == 0 {
        return 0;
    }
    on_fence_land_slow(completed_fence)
}

#[cold]
#[inline(never)]
fn on_fence_land_slow(completed_fence: u64) -> usize {
    let mut ready = Vec::new();
    {
        let mut ring = EPOCH_RING.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0usize;
        while i < ring.len() {
            if ring[i].0 <= completed_fence {
                if let Some((_, slab)) = ring.swap_remove_back(i) {
                    ready.push(slab);
                }
            } else {
                i += 1;
            }
        }
        EPOCH_RING_COUNT.store(ring.len(), Ordering::Release);
    }
    let reclaimed = ready.len();
    if reclaimed > 0 {
        STATS[STAT_FENCE_RECLAIMS].fetch_add(reclaimed as u64, Ordering::Relaxed);
        WORKER_SLAB_POOL.give_batch(thread_shard(), &mut ready);
    }
    reclaimed
}

// ---------------------------------------------------------------------------
// `V6-E1` Lock-Free Per-Queue MPSC `QUEUE_RINGS` (`LARP_LOCKFREE_QUEUE_RINGS=0|1`)
// ---------------------------------------------------------------------------

static LOCKFREE_QUEUE_RINGS_CACHE: AtomicU8 = AtomicU8::new(0);

fn parse_lockfree_queue_rings_flag(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim),
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("true")
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("yes")
    )
}

/// Feature gate `LARP_LOCKFREE_QUEUE_RINGS=0|1` (default `0` for clean Tier 1 A/B).
/// Upgrades `Host`'s `QUEUE_RINGS` and per-queue submit metadata rings to true
/// lock-free bounded MPSC queues with FIFO-preserving overflow fallback.
#[inline(always)]
pub(crate) fn lockfree_queue_rings_enabled() -> bool {
    match LOCKFREE_QUEUE_RINGS_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_lockfree_queue_rings_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_lockfree_queue_rings_enabled() -> bool {
    let raw = std::env::var("LARP_LOCKFREE_QUEUE_RINGS").ok();
    let on = parse_lockfree_queue_rings_flag(raw.as_deref());
    LOCKFREE_QUEUE_RINGS_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        "frame_arena: lock-free MPSC QUEUE_RINGS (LARP_LOCKFREE_QUEUE_RINGS)"
    );
    on
}

/// Compact 32-byte submission metadata entry enqueued per queue without locking
/// `Host::submitted` when `LARP_LOCKFREE_QUEUE_RINGS=1`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SubmitBatchRecord {
    pub(crate) queue: u8,
    pub(crate) flags: u8,
    pub(crate) _pad: u16,
    pub(crate) list_count: u32,
    pub(crate) fence: u64,
    pub(crate) flight_num: u64,
    pub(crate) physical_lists: u32,
    pub(crate) logical_lists: u32,
}

const _: () = {
    assert!(std::mem::size_of::<SubmitBatchRecord>() == 32);
    assert!(std::mem::align_of::<CachePadded<AtomicUsize>>() >= 64);
};

struct MpscSlot<T> {
    seq: AtomicUsize,
    value: UnsafeCell<MaybeUninit<T>>,
}

/// Bounded lock-free Vyukov multi-producer / single-consumer (MPSC) ring buffer.
///
/// - Producers contend only on a single cache-line-padded `tail` CAS and publish
///   each slot via `seq.store(pos + 1, Release)`.
/// - The single consumer reads only when `seq.load(Acquire) == head + 1` and
///   releases the slot with `seq.store(head + cap, Release)`.
pub(crate) struct MpscSubmitRing<T> {
    tail: CachePadded<AtomicUsize>,
    head: CachePadded<AtomicUsize>,
    mask: usize,
    cap: usize,
    slots: Box<[MpscSlot<T>]>,
}

// SAFETY: Slots transfer exclusive `T` ownership from the winning producer CAS
// to the single consumer via `Acquire`/`Release` on each slot's `seq`.
unsafe impl<T: Send> Send for MpscSubmitRing<T> {}
unsafe impl<T: Send> Sync for MpscSubmitRing<T> {}

impl<T> MpscSubmitRing<T> {
    pub(crate) fn new(min_capacity: usize) -> Self {
        let cap = min_capacity
            .max(2)
            .checked_next_power_of_two()
            .expect("MpscSubmitRing capacity overflow");
        let mut slots = Vec::with_capacity(cap);
        for i in 0..cap {
            slots.push(MpscSlot {
                seq: AtomicUsize::new(i),
                value: UnsafeCell::new(MaybeUninit::uninit()),
            });
        }
        Self {
            tail: CachePadded(AtomicUsize::new(0)),
            head: CachePadded(AtomicUsize::new(0)),
            mask: cap - 1,
            cap,
            slots: slots.into_boxed_slice(),
        }
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    /// Lock-free non-blocking MPSC enqueue. Returns `Err(value)` when full.
    pub(crate) fn try_push(&self, value: T) -> Result<(), T> {
        let mut pos = self.tail.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos) as isize;
            if diff == 0 {
                match self.tail.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        // SAFETY: CAS won exclusive ownership of `slot` for `pos`.
                        unsafe {
                            (*slot.value.get()).write(value);
                        }
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return Err(value);
            } else {
                pos = self.tail.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Single-consumer non-blocking dequeue.
    ///
    /// # Safety
    /// Callers must serialize consumption (single consumer at a time).
    pub(crate) unsafe fn try_pop(&self) -> Option<T> {
        let pos = self.head.0.load(Ordering::Relaxed);
        let slot = &self.slots[pos & self.mask];
        let seq = slot.seq.load(Ordering::Acquire);
        let diff = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
        if diff == 0 {
            self.head.0.store(pos.wrapping_add(1), Ordering::Relaxed);
            // SAFETY: producer published `value` with `Release` before setting `seq = pos + 1`.
            let value = unsafe { (*slot.value.get()).assume_init_read() };
            slot.seq.store(pos.wrapping_add(self.cap), Ordering::Release);
            Some(value)
        } else {
            None
        }
    }

    /// Single-consumer batch dequeue up to `max` items.
    ///
    /// # Safety
    /// Callers must serialize consumption (single consumer at a time).
    #[allow(dead_code)]
    pub(crate) unsafe fn try_pop_batch(&self, out: &mut Vec<T>, max: usize) -> usize {
        let mut n = 0usize;
        while n < max {
            let Some(item) = (unsafe { self.try_pop() }) else {
                break;
            };
            out.push(item);
            n += 1;
        }
        n
    }

    /// Approximate queue depth for diagnostics (`0..=cap`).
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        tail.wrapping_sub(head).min(self.cap)
    }
}

impl<T> Drop for MpscSubmitRing<T> {
    fn drop(&mut self) {
        // SAFETY: `&mut self` guarantees exclusive access during drop.
        while unsafe { self.try_pop() }.is_some() {}
    }
}

/// Lock-free MPSC ring paired with a FIFO-preserving overflow queue so bursts
/// beyond ring capacity never drop submissions or reorder entries.
///
/// Linearization invariant: while `overflow_active` is `true`, new producers
/// append into `overflow` (under mutex) and the single consumer drains all
/// older ring slots before popping `overflow` and clearing `overflow_active`.
pub(crate) struct MpscQueueWithFallback<T> {
    ring: MpscSubmitRing<T>,
    overflow_active: AtomicBool,
    overflow_lock: Mutex<VecDeque<T>>,
    mpsc_pushes: AtomicU64,
    overflow_pushes: AtomicU64,
    drained: AtomicU64,
}

impl<T: Send> MpscQueueWithFallback<T> {
    pub(crate) fn new(min_capacity: usize) -> Self {
        Self {
            ring: MpscSubmitRing::new(min_capacity),
            overflow_active: AtomicBool::new(false),
            overflow_lock: Mutex::new(VecDeque::new()),
            mpsc_pushes: AtomicU64::new(0),
            overflow_pushes: AtomicU64::new(0),
            drained: AtomicU64::new(0),
        }
    }

    /// Enqueues `value` lock-free in the common case, falling back to the
    /// FIFO overflow queue if the ring is momentarily full.
    pub(crate) fn push(&self, value: T) {
        if !self.overflow_active.load(Ordering::Acquire) {
            match self.ring.try_push(value) {
                Ok(()) => {
                    self.mpsc_pushes.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(v) => {
                    let mut ov = self.overflow_lock.lock().unwrap_or_else(|e| e.into_inner());
                    self.overflow_active.store(true, Ordering::Release);
                    ov.push_back(v);
                    self.overflow_pushes.fetch_add(1, Ordering::Relaxed);
                    return;
                }
            }
        }
        let mut ov = self.overflow_lock.lock().unwrap_or_else(|e| e.into_inner());
        if ov.is_empty() && !self.overflow_active.load(Ordering::Acquire) {
            if let Err(v) = self.ring.try_push(value) {
                self.overflow_active.store(true, Ordering::Release);
                ov.push_back(v);
                self.overflow_pushes.fetch_add(1, Ordering::Relaxed);
            } else {
                self.mpsc_pushes.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        self.overflow_active.store(true, Ordering::Release);
        ov.push_back(value);
        self.overflow_pushes.fetch_add(1, Ordering::Relaxed);
    }

    /// Single-consumer pop draining older ring slots strictly before overflow.
    ///
    /// # Safety
    /// Callers must serialize consumption (single consumer at a time).
    pub(crate) unsafe fn pop(&self) -> Option<T> {
        // SAFETY: caller guarantees single consumer.
        if let Some(item) = unsafe { self.ring.try_pop() } {
            self.drained.fetch_add(1, Ordering::Relaxed);
            return Some(item);
        }
        if !self.overflow_active.load(Ordering::Acquire) {
            return None;
        }
        let mut ov = self.overflow_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = ov.pop_front() {
            if ov.is_empty() {
                self.overflow_active.store(false, Ordering::Release);
            }
            self.drained.fetch_add(1, Ordering::Relaxed);
            return Some(item);
        }
        self.overflow_active.store(false, Ordering::Release);
        None
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> (u64, u64, u64) {
        (
            self.mpsc_pushes.load(Ordering::Relaxed),
            self.overflow_pushes.load(Ordering::Relaxed),
            self.drained.load(Ordering::Relaxed),
        )
    }
}

pub(crate) const SUBMIT_RING_CAP: usize = 512;

static QUEUE_SUBMIT_RINGS: std::sync::LazyLock<[MpscQueueWithFallback<SubmitBatchRecord>; 2]> =
    std::sync::LazyLock::new(|| {
        [
            MpscQueueWithFallback::new(SUBMIT_RING_CAP),
            MpscQueueWithFallback::new(SUBMIT_RING_CAP),
        ]
    });

/// Enqueues a submitted batch metadata record onto the lock-free MPSC ring for
/// `queue` (`0 = GRAPHICS`, `1 = COMPUTE`). No-op when `LARP_LOCKFREE_QUEUE_RINGS=0`.
#[inline]
pub(crate) fn enqueue_submit_record(record: SubmitBatchRecord) {
    if !lockfree_queue_rings_enabled() {
        return;
    }
    let q = (record.queue as usize).min(1);
    QUEUE_SUBMIT_RINGS[q].push(record);
}

/// Drains up to `max` submitted batch records for `queue` (single consumer).
///
/// # Safety
/// Callers must serialize draining per queue.
#[allow(dead_code)]
pub(crate) unsafe fn drain_submit_records(
    queue: usize,
    out: &mut Vec<SubmitBatchRecord>,
    max: usize,
) -> usize {
    let q = queue.min(1);
    let mut n = 0usize;
    while n < max {
        let Some(rec) = (unsafe { QUEUE_SUBMIT_RINGS[q].pop() }) else {
            break;
        };
        out.push(rec);
        n += 1;
    }
    n
}

/// Per-queue `(mpsc_pushes, overflow_pushes, drained)` snapshot.
#[allow(dead_code)]
pub(crate) fn queue_rings_stats() -> [(u64, u64, u64); 2] {
    [QUEUE_SUBMIT_RINGS[0].stats(), QUEUE_SUBMIT_RINGS[1].stats()]
}

const STAT_SLABS_ALLOC: usize = 0;
const STAT_SLABS_REUSED: usize = 1;
const STAT_BYTES_BUMPED: usize = 2;
const STAT_RESETS: usize = 3;
const STAT_FENCE_RECLAIMS: usize = 4;

static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct FrameArenaStats {
    pub(crate) slabs_alloc: u64,
    pub(crate) slabs_reused: u64,
    pub(crate) bytes_bumped: u64,
    pub(crate) resets: u64,
    pub(crate) fence_reclaims: u64,
}

#[allow(dead_code)]
pub(crate) fn stats() -> FrameArenaStats {
    FrameArenaStats {
        slabs_alloc: STATS[STAT_SLABS_ALLOC].load(Ordering::Relaxed),
        slabs_reused: STATS[STAT_SLABS_REUSED].load(Ordering::Relaxed),
        bytes_bumped: STATS[STAT_BYTES_BUMPED].load(Ordering::Relaxed),
        resets: STATS[STAT_RESETS].load(Ordering::Relaxed),
        fence_reclaims: STATS[STAT_FENCE_RECLAIMS].load(Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pod_arena_and_arena_vec_bump_grow_in_place_overflow_and_reset_o1() {
        let mut arena = PodArena::default();
        assert_eq!(arena.retained_bytes(), 0);

        let mut u32s: ArenaVec<u32> = ArenaVec::new();
        let mut tuples: ArenaVec<(usize, usize, usize)> = ArenaVec::new();

        for i in 0..32u32 {
            u32s.push(&mut arena, i * 3);
        }
        assert_eq!(u32s.len(), 32);
        assert_eq!(u32s.as_slice()[0], 0);
        assert_eq!(u32s.as_slice()[31], 93);
        assert_eq!(arena.retained_bytes(), LIST_SLAB_BYTES);

        for i in 0..16usize {
            tuples.push(&mut arena, (i, i + 10, i + 20));
        }
        assert_eq!(tuples.len(), 16);
        assert_eq!(tuples.as_slice()[15], (15, 25, 35));

        // Force overflow beyond 8 KiB primary slab.
        let big = vec![0xABCD_1234u32; 3000];
        u32s.extend_from_slice(&mut arena, &big);
        assert_eq!(u32s.len(), 3032);
        assert_eq!(u32s.as_slice()[32], 0xABCD_1234);
        assert_eq!(u32s.as_slice()[3031], 0xABCD_1234);
        assert!(arena.retained_bytes() > LIST_SLAB_BYTES);

        // O(1) reset rewinds primary slab and drains overflow slabs into batch return vec.
        u32s.clear_o1();
        tuples.clear_o1();
        let mut returned = Vec::new();
        arena.reset_into(&mut returned);
        assert_eq!(arena.retained_bytes(), LIST_SLAB_BYTES);
        assert_eq!(arena.primary.as_ref().unwrap().used(), 0);
        return_list_slabs_batch(&mut returned);
        assert!(returned.is_empty());

        // Subsequent push reuses the exact warm primary slab with zero new allocations.
        let primary_ptr = arena.primary.as_ref().unwrap().ptr;
        u32s.push(&mut arena, 42);
        assert_eq!(u32s.as_slice(), &[42]);
        assert_eq!(arena.primary.as_ref().unwrap().ptr, primary_ptr);
        assert!(arena.overflow.is_empty());
    }

    #[test]
    fn worker_scratch_rewinds_o1_and_handles_nested_and_oversized() {
        let sum = with_worker_scratch::<u64, u64>(|s| {
            for i in 0..128u64 {
                s.push(i);
            }
            s.retain(|&x| x % 2 == 0);
            assert_eq!(s.len(), 64);
            // Nested call on same thread safely uses fallback without RefCell borrow panic.
            let nested = with_worker_scratch::<u32, u32>(|inner| {
                inner.extend_from_slice(&[1, 2, 3, 4]);
                inner.as_slice().iter().sum()
            });
            assert_eq!(nested, 10);
            s.as_slice().iter().sum()
        });
        assert_eq!(sum, (0..128u64).filter(|x| x % 2 == 0).sum::<u64>());

        // Cursor must have rewound to 0 after scope exit.
        WORKER_ARENA.with(|cell| {
            assert_eq!(cell.borrow().slab.as_ref().unwrap().used(), 0);
        });

        // Oversized (>64 KiB) spills seamlessly to heap and returns intact slice.
        let count = with_worker_scratch::<u64, usize>(|s| {
            for i in 0..12_000u64 {
                s.push(i);
            }
            assert_eq!(s.as_slice()[11_999], 11_999);
            s.len()
        });
        assert_eq!(count, 12_000);
    }

    static EPOCH_RING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn frame_epoch_arena_seals_and_reclaims_on_gpu_fence_land() {
        let _guard = EPOCH_RING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Drain any slabs left by other tests first.
        let _ = on_fence_land(u64::MAX);

        let mut arena = FrameEpochArena::new();
        let s1 = arena.alloc_slice(&[10u32, 20, 30, 40]);
        assert_eq!(s1, &[10, 20, 30, 40]);
        assert_eq!(arena.seal_for_fence(100), 1);

        let s2 = arena.alloc_slice(&[50u32, 60]);
        assert_eq!(s2, &[50, 60]);
        assert_eq!(arena.seal_for_fence(200), 1);

        // Fence 99 hasn't reached either epoch -> 0 reclaimed.
        assert_eq!(on_fence_land(99), 0);
        // Fence 100 reclaims epoch 100 only.
        assert_eq!(on_fence_land(100), 1);
        // Fence 199 still holds epoch 200.
        assert_eq!(on_fence_land(199), 0);
        // Fence 200 reclaims epoch 200.
        assert_eq!(on_fence_land(200), 1);
        assert_eq!(EPOCH_RING_COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn multithreaded_pod_arena_and_slab_pool_stress() {
        let threads: Vec<_> = (0..6usize)
            .map(|tid| {
                std::thread::spawn(move || {
                    let mut arena = PodArena::default();
                    let mut returned = Vec::new();
                    for round in 0..200u32 {
                        let mut v: ArenaVec<u32> = ArenaVec::new();
                        let n = if round % 17 == 0 { 2500 } else { 48 };
                        for i in 0..n {
                            v.push(&mut arena, (tid as u32) ^ round ^ i);
                        }
                        assert_eq!(v.len(), n as usize);
                        assert_eq!(v.as_slice()[n as usize - 1], (tid as u32) ^ round ^ (n - 1));
                        v.clear_o1();
                        arena.reset_into(&mut returned);
                        if returned.len() >= 4 {
                            return_list_slabs_batch(&mut returned);
                        }
                    }
                    return_list_slabs_batch(&mut returned);
                })
            })
            .collect();
        for t in threads {
            t.join().expect("FrameArena stress worker completed");
        }
    }

    #[test]
    fn frame_epoch_arena_three_ring_wraparound_overflow_and_spill_safety() {
        let mut arena = FrameEpochArena::with_slot_bytes(256);
        assert_eq!(arena.active_slot(), 0);

        // Epoch 0 on slot 0 (fence 10).
        let a = arena.alloc_pod(0xDEAD_BEEFu32);
        *a = 0xCAFE_BABE;
        assert_eq!(arena.seal_epoch(10), 1);
        assert_eq!(arena.active_slot(), 1);
        assert!(arena.slot_in_flight(0));

        // Epoch 1 on slot 1 with burst overflow > 256 B (fence 20).
        let burst = vec![7u32; 128]; // 512 B > 256 B slot
        let s = arena.alloc_slice(&burst);
        assert_eq!(s.len(), 128);
        assert_eq!(s[127], 7);
        assert_eq!(arena.seal_epoch(20), 1);
        assert_eq!(arena.active_slot(), 2);
        assert!(arena.local_stats().overflow_allocs >= 1);

        // Epoch 2 on slot 2 (fence 30) fills all 3 ring slots.
        assert_eq!(arena.alloc_slice(&[1u64, 2, 3]), &[1, 2, 3]);
        assert_eq!(arena.seal_epoch(30), 1);
        assert_eq!(arena.sealed_slot_count(), 3);

        // Wraparound while all 3 slots are still sealed MUST spill safely without overwriting slots 0..3.
        let spill = arena.alloc_slice(&[99u32, 100, 101]);
        assert_eq!(spill, &[99, 100, 101]);
        assert_eq!(arena.seal_epoch(40), 1);
        assert_eq!(arena.spill_slab_count(), 1);
        assert_eq!(arena.sealed_slot_count(), 3);

        // GPU fence 9 completes nothing.
        assert_eq!(arena.recycle_completed(9), 0);
        // GPU fence 10 recycles slot 0 in O(1); begin_epoch wraps cleanly back to slot 0!
        assert_eq!(arena.recycle_completed(10), 1);
        assert!(arena.slot_high_water(0) > 0);
        assert!(!arena.slot_in_flight(0));
        assert_eq!(arena.begin_epoch(10), 0);
        assert!(arena.local_stats().wraps >= 1);
        assert_eq!(arena.epoch_seq(), 1);

        // Reusing recycled slot 0 keeps bytes zero-lock; fence 40 clears remaining slots + spill.
        assert_eq!(arena.alloc_slice(&[5u32, 6]), &[5, 6]);
        assert_eq!(arena.recycle_completed(40), 3); // slots 1, 2 + spill slab
        assert_eq!(arena.spill_slab_count(), 0);
        assert_eq!(arena.sealed_slot_count(), 0);
    }

    #[test]
    fn pod_stream_roundtrip_all_opcodes_and_chunk_overflow() {
        let mut arena = FrameEpochArena::with_slot_bytes(256);
        let mut stream = arena.checkout_stream(2, 0, 77);
        {
            let mut w = PodStreamWriter::new(&mut stream);
            w.write_nop();
            w.write_marker(42, 0xFFF4_C97A, 1, "ShadowPass");
            let rc_words = [1u32, 2, 3, 4, 5, 6];
            w.write_root_const(0, 4, 0x3, 0, 0, &rc_words);
            w.write_bind_table(
                BindTableOp {
                    gpu_handle: 0x1000_2000_3000,
                    root_param: 2,
                    heap_kind: 0,
                    word_count: 0,
                    stage_mask: 0xF,
                    flags: 0,
                },
                0,
                &[],
            );
            w.write_barrier_pod(1, 2, 0, &[0x1111_2222u64, 0x3333_4444u64]);
            w.write_copy(
                CopyOp {
                    src_addr: 0x1000,
                    dst_addr: 0x2000,
                    len_bytes: 4096,
                    kind: 1,
                    flags: 0,
                },
                0,
                &[],
            );
            // Force overflow chunk with large draw payload (> 256 B).
            let payload = vec![0xABu8; 320];
            w.write_draw(
                DrawOp {
                    pso_id: 9,
                    vertex_or_index_count: 36,
                    instance_count: 10,
                    first_vertex_or_index: 0,
                    base_vertex: -2,
                    first_instance: 3,
                    pass_id: 5,
                    flags: 1,
                },
                OPCODE_FLAG_INDIRECT,
                &payload,
            );
            w.write_draw_pod(
                DrawOp {
                    pso_id: 10,
                    vertex_or_index_count: 3,
                    instance_count: 1,
                    first_vertex_or_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                    pass_id: 5,
                    flags: 0,
                },
                0,
                &[7u32, 8u32],
            );
            w.write_dispatch(
                DispatchOp {
                    pso_id: 11,
                    groups_x: 8,
                    groups_y: 4,
                    groups_z: 1,
                    pass_id: 6,
                    flags: 0,
                },
                OPCODE_FLAG_ASYNC_ELIGIBLE,
                &[],
            );
            w.write_rt_build(
                RtBuildOp {
                    dest_gpu_va: 0xA000,
                    scratch_gpu_va: 0xB000,
                    input_gpu_va: 0xC000,
                    prim_or_inst_count: 500,
                    build_kind: 1,
                },
                0,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp {
                fence_value: 555,
                queue_id: 0,
                kind: SYNC_FENCE_SIGNAL,
                flags: 0,
                _pad: 0,
            });
        }

        assert_eq!(stream.worker_id, 2);
        assert_eq!(stream.stream_seq, 77);
        assert!(stream.total_bytes >= 320);
        assert_eq!(stream.op_count, 11);
        assert_eq!(stream.draw_count, 2);
        assert_eq!(stream.dispatch_count, 1);
        assert_eq!(stream.copy_count, 1);
        assert_eq!(stream.barrier_count, 1);
        assert_eq!(stream.rt_build_count, 1);
        assert!(stream.overflow_chunks >= 1);
        assert!(stream.chunk_count() >= 2);
        assert!(!stream.is_empty());

        let ops: Vec<_> = stream.iter().collect();
        assert_eq!(ops.len(), 11);
        assert_eq!(ops[0].kind, OpcodeKind::Nop);
        assert_eq!(ops[1].as_marker().unwrap().tag_id, 42);
        assert_eq!(ops[1].payload_str(), Some("ShadowPass"));

        let mut words: Vec<u32> = Vec::new();
        assert!(ops[2].copy_payload_pod(&mut words));
        assert_eq!(ops[2].as_root_const().unwrap().word_count, 6);
        assert_eq!(words, [1, 2, 3, 4, 5, 6]);

        assert_eq!(ops[3].as_bind_table().unwrap().gpu_handle, 0x1000_2000_3000);
        let mut bars: Vec<u64> = Vec::new();
        assert!(ops[4].copy_payload_pod(&mut bars));
        assert_eq!(ops[4].as_barrier().unwrap().count, 2);
        assert_eq!(bars, [0x1111_2222u64, 0x3333_4444u64]);

        assert_eq!(ops[5].as_copy().unwrap().len_bytes, 4096);
        let d0 = ops[6].as_draw().unwrap();
        assert_eq!(d0.base_vertex, -2);
        assert_eq!(ops[6].payload_bytes().len(), 320);
        assert!(ops[6].payload_bytes().iter().all(|&b| b == 0xAB));
        assert_eq!(ops[7].as_draw().unwrap().pso_id, 10);
        assert_eq!(ops[8].as_dispatch().unwrap().groups_x, 8);
        assert_eq!(ops[9].as_rt_build().unwrap().prim_or_inst_count, 500);
        assert_eq!(ops[10].as_sync_boundary().unwrap().fence_value, 555);

        // Recycle stream slabs cleanly back into the 3-ring arena behind fence 555.
        assert!(arena.seal_stream(stream, 555) >= 2);
        assert_eq!(arena.recycle_completed(554), 0);
        assert!(arena.recycle_completed(555) >= 2);
    }

    #[test]
    fn frame_compiler_coalesces_to_8_16_batches_and_preserves_order_and_sync_bounds() {
        assert!(!parse_frame_compiler_flag(None));
        assert!(!parse_frame_compiler_flag(Some("0")));
        assert!(parse_frame_compiler_flag(Some("1")));
        assert!(parse_frame_compiler_flag(Some("true")));
        assert_eq!(
            frame_compiler_enabled(),
            parse_frame_compiler_flag(std::env::var("LARP_FRAME_COMPILER").ok().as_deref())
        );

        // Simulate 192 small submitted worker streams across ExecuteCommandLists (10 draws each = 1920 draws).
        let mut streams = Vec::with_capacity(192);
        let mut expected_pso_order = Vec::with_capacity(1920);
        for s in 0..192u32 {
            let mut st = PodStream::new(1024, s % 8, 0, s as u64);
            {
                let mut w = PodStreamWriter::new(&mut st);
                for d in 0..10u32 {
                    let id = s * 10 + d;
                    expected_pso_order.push(id);
                    w.write_draw(
                        DrawOp {
                            pso_id: id,
                            vertex_or_index_count: 3,
                            instance_count: 1,
                            first_vertex_or_index: 0,
                            base_vertex: 0,
                            first_instance: 0,
                            pass_id: s,
                            flags: 0,
                        },
                        0,
                        &[],
                    );
                }
            }
            streams.push(st);
        }

        let mut compiler = FrameCompiler::new();
        let frame = compiler.compile(&streams);
        let stats = frame.stats();
        assert_eq!(stats.input_streams, 192);
        assert_eq!(stats.input_ops, 1920);
        assert!(
            (8..=16).contains(&frame.batches().len()),
            "expected 8..=16 batches, got {}",
            frame.batches().len()
        );
        assert!(stats.coalesced_stream_joins > 150);
        assert!(stats.budget_splits >= 7);
        assert_eq!(stats.sync_splits, 0);
        assert_eq!(stats.total_weight, 1920);

        // Verify exact submit order across every compiled batch and span!
        let mut replayed = Vec::with_capacity(1920);
        for (i, batch) in frame.batches().iter().enumerate() {
            assert_eq!(batch.batch_index, i as u32);
            for &span in frame.batch_spans(batch) {
                assert!(span.op_start + span.op_count <= streams[span.stream_idx as usize].op_count);
                for op in streams[span.stream_idx as usize].iter_span(span) {
                    replayed.push(op.as_draw().unwrap().pso_id);
                }
            }
        }
        assert_eq!(replayed, expected_pso_order);

        // Verify hard queue-change, fence-wait, fence-signal, UAV-flush, and present splits.
        let mut s_gfx0 = PodStream::new(1024, 0, 0, 1);
        {
            let mut w = PodStreamWriter::new(&mut s_gfx0);
            w.write_draw(
                DrawOp { pso_id: 1, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 0, flags: 0 },
                0,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp { fence_value: 10, queue_id: 0, kind: SYNC_FENCE_SIGNAL, flags: 0, _pad: 0 });
            w.write_sync_boundary(SyncBoundaryOp { fence_value: 10, queue_id: 0, kind: SYNC_FENCE_WAIT, flags: 0, _pad: 0 });
            w.write_draw(
                DrawOp { pso_id: 2, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 1, flags: 0 },
                0,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp { fence_value: 0, queue_id: 0, kind: SYNC_UAV_FLUSH, flags: 0, _pad: 0 });
        }
        let mut s_cmp = PodStream::new(1024, 1, 1, 2);
        {
            let mut w = PodStreamWriter::new(&mut s_cmp);
            w.write_dispatch(
                DispatchOp { pso_id: 3, groups_x: 1, groups_y: 1, groups_z: 1, pass_id: 2, flags: 0 },
                0,
                &[],
            );
        }
        let mut s_gfx1 = PodStream::new(1024, 0, 0, 3);
        {
            let mut w = PodStreamWriter::new(&mut s_gfx1);
            w.write_draw(
                DrawOp { pso_id: 4, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 3, flags: 0 },
                OPCODE_FLAG_SYNC_BEFORE,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp { fence_value: 11, queue_id: 0, kind: SYNC_PRESENT, flags: 0, _pad: 0 });
        }

        let mut out = CompiledFrame::default();
        compiler.compile_into(&[s_gfx0, s_cmp, s_gfx1], &mut out);
        let b = out.batches();
        assert_eq!(b.len(), 4);
        assert_eq!(out.stats().sync_splits, 4);
        assert_eq!(b[0].queue_id, 0);
        assert_eq!(b[0].signal_fence, Some(10));
        assert_eq!(b[0].split_reason, BatchSplitReason::FenceSignal);
        assert_eq!(b[1].queue_id, 0);
        assert_eq!(b[1].wait_fence, Some(10));
        assert_eq!(b[1].split_reason, BatchSplitReason::UavFlush);
        assert_eq!(b[2].queue_id, 1);
        assert_eq!(b[2].dispatch_count, 1);
        assert_eq!(b[2].split_reason, BatchSplitReason::QueueChange);
        assert_eq!(b[3].queue_id, 0);
        assert!(b[3].ends_with_present);
        assert_eq!(b[3].split_reason, BatchSplitReason::Present);

        // Verify SYNC_EXEC_SPLIT splits batch and increments sync_splits.
        let mut s_split = PodStream::new(1024, 0, 0, 4);
        {
            let mut w = PodStreamWriter::new(&mut s_split);
            w.write_draw(
                DrawOp { pso_id: 5, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 4, flags: 0 },
                0,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp { fence_value: 0, queue_id: 0, kind: SYNC_EXEC_SPLIT, flags: 0, _pad: 0 });
            w.write_draw(
                DrawOp { pso_id: 6, vertex_or_index_count: 3, instance_count: 1, first_vertex_or_index: 0, base_vertex: 0, first_instance: 0, pass_id: 5, flags: 0 },
                0,
                &[],
            );
        }
        compiler.compile_into(&[s_split], &mut out);
        assert_eq!(out.batches().len(), 2);
        assert_eq!(out.batches()[0].split_reason, BatchSplitReason::ExecSplit);
        assert_eq!(out.stats().sync_splits, 1);
    }

    #[test]
    fn worker_epoch_arena_recycles_on_completed_fence_and_compiles_streams() {
        let mut s0 = checkout_worker_stream(0, 0, 1);
        {
            let mut w = PodStreamWriter::new(&mut s0);
            w.write_draw(
                DrawOp {
                    pso_id: 11,
                    vertex_or_index_count: 6,
                    instance_count: 1,
                    first_vertex_or_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                    pass_id: 1,
                    flags: 0,
                },
                0,
                &[],
            );
        }
        let mut s1 = checkout_worker_stream(1, 0, 2);
        {
            let mut w = PodStreamWriter::new(&mut s1);
            w.write_copy(
                CopyOp {
                    src_addr: 0x1000,
                    dst_addr: 0x2000,
                    len_bytes: 256,
                    kind: 1,
                    flags: 0,
                },
                0,
                &[],
            );
            w.write_sync_boundary(SyncBoundaryOp {
                fence_value: 77,
                queue_id: 0,
                kind: SYNC_FENCE_SIGNAL,
                flags: 0,
                _pad: 0,
            });
        }
        let mut compiled = CompiledFrame::default();
        compile_worker_streams(&[s0, s1], &mut compiled);
        assert_eq!(compiled.batches().len(), 1);
        assert_eq!(compiled.batches()[0].draw_count, 1);
        assert_eq!(compiled.batches()[0].copy_count, 1);
        assert_eq!(compiled.batches()[0].signal_fence, Some(77));
        assert_eq!(compiled.stats().coalesced_stream_joins, 1);

        // Seal a stream on the worker arena and verify completed_fence drives O(1) recycle.
        let mut s_seal = checkout_worker_stream(0, 0, 3);
        PodStreamWriter::new(&mut s_seal).write_nop();
        assert_eq!(seal_worker_stream(s_seal, 500), 1);
        let before = with_worker_epoch_arena(|a| a.local_stats());
        assert!(before.sealed_slots >= 1 || before.spill_slabs >= 1);
        COMPLETED_FENCE.fetch_max(500, Ordering::Release);
        let _ = checkout_worker_stream(0, 0, 4);
        let after = with_worker_epoch_arena(|a| a.local_stats());
        assert!(after.recycles > before.recycles);
    }

    #[test]
    fn epoch_arena_recycles_bounded_across_matched_and_mismatched_fences() {
        // Matched fence domain: 2,000 cycles recycle cleanly through the 3-ring with zero spill.
        let mut matched = FrameEpochArena::with_slot_bytes(256);
        for i in 1..=2_000u64 {
            matched.recycle_completed(i.saturating_sub(2));
            let mut s = matched.checkout_stream(0, 0, i);
            PodStreamWriter::new(&mut s).write_nop();
            assert_eq!(matched.seal_stream(s, i), 1);
        }
        matched.recycle_completed(2_000);
        let st = matched.local_stats();
        assert_eq!(st.sealed_slots, 0);
        assert_eq!(st.spill_slabs, 0);
        assert_eq!(st.recycles, 2_000);

        // Mismatched/ahead queue fence domain: retention stays strictly capped at MAX_SPILL_EPOCHS.
        let mut mismatched = FrameEpochArena::with_slot_bytes(256);
        for i in 1..=2_000u64 {
            mismatched.recycle_completed(i / 2);
            let mut s = mismatched.checkout_stream(0, 0, i);
            PodStreamWriter::new(&mut s).write_nop();
            assert_eq!(mismatched.seal_stream(s, 1_000_000 + i), 1);
        }
        let mst = mismatched.local_stats();
        assert!(mst.sealed_slots <= EPOCH_RING_SLOTS);
        assert!(mst.spill_slabs <= MAX_SPILL_EPOCHS);

        // Thread-local worker wrapper stays bounded across 2,000 checkout/seal/on_fence_land cycles.
        let _guard = EPOCH_RING_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for i in 1..=2_000u64 {
            let mut s = checkout_worker_stream(0, 0, i);
            PodStreamWriter::new(&mut s).write_nop();
            assert_eq!(seal_worker_stream(s, i), 1);
            let _ = on_fence_land(i);
        }
        let wst = with_worker_epoch_arena(|a| a.local_stats());
        assert!(wst.sealed_slots <= EPOCH_RING_SLOTS);
        assert!(wst.spill_slabs <= MAX_SPILL_EPOCHS);
    }

    #[test]
    fn mpsc_submit_ring_and_overflow_fallback_preserve_fifo_across_threads() {
        assert!(!parse_lockfree_queue_rings_flag(None));
        assert!(!parse_lockfree_queue_rings_flag(Some("0")));
        assert!(parse_lockfree_queue_rings_flag(Some("1")));
        assert!(parse_lockfree_queue_rings_flag(Some("true")));

        // 8-producer / 1-consumer lock-free stress test on MpscSubmitRing.
        let ring = std::sync::Arc::new(MpscSubmitRing::<(u32, u32)>::new(64));
        const PRODUCERS: u32 = 8;
        const PER_PRODUCER: u32 = 250;
        let handles: Vec<_> = (0..PRODUCERS)
            .map(|pid| {
                let r = std::sync::Arc::clone(&ring);
                std::thread::spawn(move || {
                    for seq in 0..PER_PRODUCER {
                        let mut item = (pid, seq);
                        while let Err(back) = r.try_push(item) {
                            item = back;
                            std::thread::yield_now();
                        }
                    }
                })
            })
            .collect();

        let total = (PRODUCERS * PER_PRODUCER) as usize;
        let mut seen = Vec::with_capacity(total);
        while seen.len() < total {
            // SAFETY: single consumer in test loop.
            if let Some(item) = unsafe { ring.try_pop() } {
                seen.push(item);
            } else {
                std::thread::yield_now();
            }
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(seen.len(), total);
        let mut next_expected = [0u32; PRODUCERS as usize];
        for (pid, seq) in seen {
            assert_eq!(seq, next_expected[pid as usize], "FIFO violated for producer {pid}");
            next_expected[pid as usize] += 1;
        }
        assert!(next_expected.iter().all(|&n| n == PER_PRODUCER));

        // Overflow fallback keeps strict FIFO order and returns to fast path once drained.
        let fb = MpscQueueWithFallback::<u64>::new(4);
        for i in 0..16u64 {
            fb.push(i);
        }
        let (mpsc_p, ov_p, drained0) = fb.stats();
        assert_eq!(mpsc_p, 4);
        assert_eq!(ov_p, 12);
        assert_eq!(drained0, 0);
        for i in 0..16u64 {
            // SAFETY: single consumer.
            assert_eq!(unsafe { fb.pop() }, Some(i));
        }
        // SAFETY: single consumer.
        assert_eq!(unsafe { fb.pop() }, None);
        fb.push(999);
        assert_eq!(fb.stats().0, 5, "should return to lock-free MPSC path after drain");
        // SAFETY: single consumer.
        assert_eq!(unsafe { fb.pop() }, Some(999));
    }
}
