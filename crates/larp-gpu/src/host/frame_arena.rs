//! `V5-D2` Zero-Mutex POD Bump `FrameArena`:
//!
//! Replaces per-list heap `Vec` alloc/drop churn on hot draw/copy/barrier/MDEI
//! POD metadata buffers inside `host.rs` and `list.rs` with contiguous
//! 64-byte-aligned bump slabs recycled in `O(1)` (`cursor = 0`) on GPU fence land.
//!
//! Two complementary layers share one sharded `FrameSlab` pool:
//! 1. [`PodArena`] + [`ArenaVec<T>`]: embedded per `HostList::deferred`, lazily
//!    allocating a single pooled 8 KiB slab for `pipe_ids`, `writes`, `card_reads`,
//!    `mdei_words`, and `mdei_raw_jobs` — resetting all of them in `O(1)` on
//!    `larp-land` (`release_owned_with_id` / `Deferred::clear`) without per-`Vec`
//!    drops or scattered L3 cache-line walks.
//! 2. Thread-local [`with_worker_scratch`] + [`FrameEpochArena`] (`seal_for_fence`
//!    / [`on_fence_land`]): zero-mutex per-worker bump allocation for recording
//!    and submission POD scratch (e.g., `list::barrier_on` legacy barriers and
//!    `finalize_mdei_uploads`) plus GPU fence-gated `O(1)` slab reclamation driven
//!    by `Host::bury(finished)`.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
/// Slabs pushed via [`FrameEpochArena::seal`] are reclaimed in `O(1)` once
/// `Host::bury(finished)` observes `finished >= slab_fence`.
static EPOCH_RING: Mutex<VecDeque<(u64, FrameSlab)>> = Mutex::new(VecDeque::new());
static EPOCH_RING_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Per-worker / per-frame fence-gated POD bump arena (`V5-D2`).
/// Allocates POD slices lock-free from a 64 KiB [`FrameSlab`], seals used slabs
/// with a GPU submission fence value, and reclaims them in `O(1)` when
/// [`on_fence_land`] runs from `Host::bury(finished)`.
#[allow(dead_code)]
pub(crate) struct FrameEpochArena {
    active: Option<FrameSlab>,
    full: Vec<FrameSlab>,
}

#[allow(dead_code)]
impl FrameEpochArena {
    pub(crate) const fn new() -> Self {
        Self { active: None, full: Vec::new() }
    }

    /// Zero-mutex bump-allocates a copy of `src` inside this worker's active slab.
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
        let align = std::mem::align_of::<T>();
        if let Some(active) = self.active.as_mut()
            && let Some(ptr) = active.alloc_raw(bytes, align)
        {
            let dst = ptr.cast::<T>();
            // SAFETY: freshly bumped non-overlapping aligned slice of `src.len()` elements.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), src.len());
                return std::slice::from_raw_parts(dst.as_ptr(), src.len());
            }
        }
        if let Some(prev) = self.active.take() {
            self.full.push(prev);
        }
        let mut next = if bytes <= WORKER_SLAB_BYTES {
            WORKER_SLAB_POOL.take(thread_shard())
        } else {
            FrameSlab::new(bytes.next_power_of_two())
        };
        let dst = next
            .alloc_raw(bytes, align)
            .expect("fresh worker slab fits slice")
            .cast::<T>();
        self.active = Some(next);
        // SAFETY: freshly bumped non-overlapping aligned slice of `src.len()` elements.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), src.len());
            std::slice::from_raw_parts(dst.as_ptr(), src.len())
        }
    }

    /// Seals all slabs used by this arena behind GPU fence `fence`. Once
    /// [`on_fence_land`] observes `completed >= fence`, every sealed slab resets
    /// in `O(1)` (`cursor = 0`) and returns to the sharded pool.
    pub(crate) fn seal_for_fence(&mut self, fence: u64) -> usize {
        let mut sealed = 0usize;
        let has_active = self.active.as_ref().is_some_and(|s| s.used() > 0);
        if !has_active && self.full.is_empty() {
            return 0;
        }
        let mut ring = EPOCH_RING.lock().unwrap_or_else(|e| e.into_inner());
        for slab in self.full.drain(..) {
            ring.push_back((fence, slab));
            sealed += 1;
        }
        if has_active && let Some(slab) = self.active.take() {
            ring.push_back((fence, slab));
            sealed += 1;
        }
        EPOCH_RING_COUNT.store(ring.len(), Ordering::Release);
        sealed
    }
}

/// Reclaims all sealed worker [`FrameSlab`]s with `fence <= completed_fence` in
/// `O(1)` (`cursor = 0`) back into the sharded worker slab pool. Lock-free fast
/// exit when no slabs are pending.
#[inline]
pub(crate) fn on_fence_land(completed_fence: u64) -> usize {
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
        let before_alloc = stats().slabs_alloc;
        u32s.push(&mut arena, 42);
        assert_eq!(u32s.as_slice(), &[42]);
        assert_eq!(stats().slabs_alloc, before_alloc);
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

    #[test]
    fn frame_epoch_arena_seals_and_reclaims_on_gpu_fence_land() {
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
}
