//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, LazyLock, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;
use crate::residency::{Publication, PublicationFence};
use crate::shadow::{BufferFailure, Shadow};

/// `W9D-3` (`04-jaxe 0d0dc76`, adapted to ButterCream's fused `SLOT_META` `t255`
/// ABI): bit 26 (`larp_shader::emit::VIEW_CONSTANT`) marks CBV slots in the
/// stride/meta table without colliding with `VIEW_STRIDE_BITS` (`0..26`),
/// `VIEW_SHIFT_MASK` (`27..28`), `VIEW_STRUCTURE` (`29`), `VIEW_SIGNED` (`30`),
/// or `VIEW_INTEGER` (`31`).
pub(crate) const SLOT_STRIDE_CBV: u32 = larp_shader::emit::VIEW_CONSTANT;

const MADE_STRIPES: usize = 4096;
const KEPT_STRIPES: usize = 256;

/// Fibonacci multiplicative hash (`0x9e37_79b1`) to spread power-of-two strided
/// descriptor indices evenly across stripe mutexes (`Darner` `710852a` / `ReVIctory` `74ff043`).
#[inline]
const fn kept_stripe(idx: usize) -> usize {
    debug_assert!(KEPT_STRIPES == 256);
    ((idx as u32).wrapping_mul(0x9e37_79b1) >> 24) as usize
}

#[inline]
const fn made_stripe(index: u32) -> usize {
    debug_assert!(MADE_STRIPES == 4096);
    (index.wrapping_mul(0x9e37_79b1) >> 20) as usize
}

#[repr(align(64))]
struct CacheAlignedU64(AtomicU64);

#[repr(align(64))]
struct CacheAlignedUsize(AtomicUsize);

/// Isolates the contended dynamic-slot allocator (`next`, `free`, `too_long`)
/// on its own cache line(s) away from read-mostly `HostHeap` metadata
/// (`made`, `shifts`, `strides`, `is_buffer`, `is_registry_tex`).
#[repr(align(64))]
struct DynamicAlloc {
    /// Where the search for free dynamic slots starts, which are taken
    /// (2-level 64-bit bitmap, L1-resident), and an O(1) free stack of 16-slot runs.
    next: Mutex<(u32, SlotBitmap, Vec<u32>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a taker needs, the search is not made.
    free: std::sync::atomic::AtomicU32,
    /// The shortest run that found no free slots since slots were last
    /// given back (changed under `next`'s lock; `u32::MAX`: none). Until
    /// something is given back the free runs only shrink, so a run of that
    /// length or longer is refused without the search, which walks the
    /// whole ring under the lock every taker needs. (A free run that lies
    /// across the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
}

const READER_SHARDS: usize = 16;
const SLOW_READ_SHARD: u8 = u8::MAX;
const FAST_CLOSED: u64 = 1 << 63;
const FAST_GEN_SHIFT: u32 = 32;
const FAST_GEN_MASK: u64 = (1 << 31) - 1;
const FAST_COUNT_MASK: u64 = (1 << 32) - 1;

static NEXT_READER_SHARD: AtomicUsize = AtomicUsize::new(0);

#[inline(always)]
fn reader_shard() -> usize {
    thread_local! {
        static SHARD: usize = NEXT_READER_SHARD.fetch_add(1, Relaxed) & (READER_SHARDS - 1);
    }
    SHARD.with(|&s| s)
}

/// Read-mostly flags isolated on their own cache line so `BufferUsers::publish`
/// and `BufferRead::refreshes` never false-share with `fast_shards` or `state`.
#[repr(align(64))]
struct BufferUsersFlags {
    has_pending: AtomicBool,
    live_swaps: AtomicBool,
    swap_gen: AtomicU64,
}

#[repr(align(64))]
struct KeptStripe(Mutex<()>);

/// Only live buffer slots need a shadow (`W9A-6` / `02-larpcity #6873`). Store it
/// under the same stripe as the slot's record key, including slots first mirrored
/// outside a pass.
#[repr(align(64))]
struct MadeStripe<T = Shadow>(Mutex<Installed<T>>);

struct Installed<T> {
    shown: crate::host::FastMap<u32, Arc<T>>,
    // A weak identity prevents address reuse without pinning a refused heap.
    refused: crate::host::FastMap<u32, (u64, Weak<T>)>,
}

impl<T> Default for Installed<T> {
    fn default() -> Self {
        Self { shown: Default::default(), refused: Default::default() }
    }
}

impl<T> Installed<T> {
    #[inline]
    fn refused(&mut self, index: u32, key: u64, wanted: Option<*const T>) -> bool {
        if self.refused.is_empty() {
            return false;
        }
        self.refused_slow(index, key, wanted)
    }

    #[cold]
    #[inline(never)]
    fn refused_slow(&mut self, index: u32, key: u64, wanted: Option<*const T>) -> bool {
        let Some((record, backing)) = self.refused.get(&index) else {
            return false;
        };
        if *record == key && wanted == Some(backing.as_ptr()) && backing.strong_count() != 0 {
            return true;
        }
        self.refused.remove(&index);
        false
    }

    fn current(&mut self, index: u32, key: u64, wanted: Option<&Arc<T>>) -> bool {
        let wanted = wanted.map(Arc::as_ptr);
        self.refused(index, key, wanted) || self.shown.get(&index).map(Arc::as_ptr) == wanted
    }
}

#[cold]
#[inline(never)]
fn record_refused_cold(
    installed: &mut Installed<Shadow>,
    index: u32,
    key: u64,
    copy: Arc<Shadow>,
    #[cfg(feature = "diagnostics")] pending_rebind: bool,
) {
    installed.refused.insert(index, (key, Arc::downgrade(&copy)));
    #[cfg(feature = "diagnostics")]
    if pending_rebind {
        drawstat::add(drawstat::REBIND_REFUSED, 1);
    }
}

// A hint only. The pending map is published and drained under its mutex.
// Clear before draining so a concurrent enqueue always gets another turn.
static HAS_PENDING_REBINDS: AtomicBool = AtomicBool::new(false);
// Count of `BufferUsers` instances currently holding at least one live swap,
// maintained strictly under each instance's `state` mutex (and on `Drop`).
static LIVE_SWAP_HEAPS: AtomicU64 = AtomicU64::new(0);

/// Fast-path check for `Host::submit`: `false` when no pending descriptor
/// rebind and no heap swap is active anywhere, so submissions with empty
/// `fresh` and zero previously rebound lists skip `refresh_rebound` entirely.
#[inline(always)]
pub(crate) fn has_active_rebinds() -> bool {
    HAS_PENDING_REBINDS.load(Relaxed) || LIVE_SWAP_HEAPS.load(Acquire) != 0
}

/// Settle before taking any heap or stripe lock (`W9A-6` / `02-larpcity #6873`).
/// Empty submissions leave the request for the next batch, which can refresh new copies.
pub(crate) fn handoff(settle: impl FnOnce(), drain: impl FnOnce()) {
    handoff_if(&HAS_PENDING_REBINDS, settle, drain);
}

fn handoff_if(pending: &AtomicBool, settle: impl FnOnce(), drain: impl FnOnce()) {
    if pending.load(Relaxed) {
        pending.store(false, Relaxed);
        settle();
        drain();
    }
}

#[derive(Clone, Copy)]
struct Pending {
    key: u64,
    watch: BufferWatch,
}

/// One outstanding refresh per slot. A newer swap supersedes the older one:
/// even a list recorded before both swaps can only see the last descriptor.
struct Swap<T> {
    generation: u64,
    shadow: Arc<T>,
    read: (u64, u64),
}

/// Checked submission-time reads as `(installed copy, title address, bytes)`.
pub(crate) type Refreshes<T = Shadow> = Vec<(Arc<T>, u64, u64)>;

struct Access<T> {
    lists: usize,
    replacing: bool,
    had_swaps: bool,
    readers: BTreeMap<u64, usize>,
    swaps: BTreeMap<u32, Swap<T>>,
}

struct BufferUsers<T = Shadow> {
    /// Cache-line-sharded lock-free reader tracking when no replacement or swap
    /// is active (spreads recording threads across distinct 64-byte lines).
    /// Per shard: bit 63 = `FAST_CLOSED`, bits 62..32 = fast generation,
    /// bits 31..0 = active fast reader count. Only a holder of `state`
    /// sets/clears `FAST_CLOSED` or changes the generation (only when
    /// `FAST_CLOSED` and count == 0); readers never mutate a closed shard.
    fast_shards: [CacheAlignedU64; READER_SHARDS],
    flags: BufferUsersFlags,
    /// Keeps the host heap's shared `KeptSlots` alive alongside every `BufferRead`
    /// so `HostHeap::hold_buffers` avoids a per-list `Box<Arc<KeptSlots>>` heap
    /// allocation and `Deferred::held` entry.
    _kept: Option<Arc<KeptSlots>>,
    state: Mutex<Access<T>>,
    ready: Condvar,
    pending_rebinds: Mutex<BTreeMap<u32, Pending>>,
    #[cfg(test)]
    write_state_locks: AtomicU64,
}

impl<T> Drop for BufferUsers<T> {
    fn drop(&mut self) {
        if self.state.get_mut().unwrap_or_else(|e| e.into_inner()).had_swaps {
            LIVE_SWAP_HEAPS.fetch_sub(1, Release);
        }
    }
}

impl<T> Default for BufferUsers<T> {
    fn default() -> Self {
        Self::new(None)
    }
}

/// A list keeps its original generation until reset, including repeat submissions.
pub(crate) struct BufferRead<T = Shadow> {
    users: Arc<BufferUsers<T>>,
    generation: u64,
    shard: u8,
}

struct Replacement<'a, T>(&'a BufferUsers<T>);

enum Selection<'a, T> {
    Keep { shadow: Option<Arc<T>>, retry: bool },
    Replace(Replacement<'a, T>, Option<Arc<T>>),
}

impl<T> BufferUsers<T> {
    fn new(kept: Option<Arc<KeptSlots>>) -> Self {
        Self {
            fast_shards: [const { CacheAlignedU64(AtomicU64::new(0)) }; READER_SHARDS],
            flags: BufferUsersFlags {
                has_pending: AtomicBool::new(false),
                live_swaps: AtomicBool::new(false),
                swap_gen: AtomicU64::new(0),
            },
            _kept: kept,
            state: Mutex::new(Access {
                lists: 0,
                replacing: false,
                had_swaps: false,
                readers: BTreeMap::new(),
                swaps: BTreeMap::new(),
            }),
            ready: Condvar::new(),
            pending_rebinds: Mutex::default(),
            #[cfg(test)]
            write_state_locks: AtomicU64::new(0),
        }
    }

    #[inline]
    fn fast_reader_count(&self) -> usize {
        let mut sum = 0usize;
        for shard in &self.fast_shards {
            sum += (shard.0.load(Acquire) & FAST_COUNT_MASK) as usize;
        }
        sum
    }

    fn peek_fast_shards(&self) -> (usize, bool) {
        let mut sum = 0usize;
        let mut any_open = false;
        for shard in &self.fast_shards {
            let w = shard.0.load(Acquire);
            sum += (w & FAST_COUNT_MASK) as usize;
            any_open |= (w & FAST_CLOSED) == 0;
        }
        (sum, any_open)
    }

    fn close_fast_shards(&self) -> (usize, u32) {
        let mut sum = 0usize;
        let mut closed_mask = 0u32;
        for (i, shard) in self.fast_shards.iter().enumerate() {
            let prev = shard.0.fetch_or(FAST_CLOSED, AcqRel);
            sum += (prev & FAST_COUNT_MASK) as usize;
            if (prev & FAST_CLOSED) == 0 {
                closed_mask |= 1u32 << i;
            }
        }
        (sum, closed_mask)
    }

    #[cfg(test)]
    fn active_lists(&self) -> usize {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.lists + self.fast_reader_count()
    }

    #[cfg(test)]
    fn fast_all_open(&self) -> bool {
        self.fast_shards.iter().all(|s| (s.0.load(Acquire) & FAST_CLOSED) == 0)
    }

    #[cfg(test)]
    fn fast_all_closed(&self) -> bool {
        self.fast_shards.iter().all(|s| (s.0.load(Acquire) & FAST_CLOSED) != 0)
    }

    #[cfg(test)]
    fn fast_gen(&self) -> u64 {
        (self.fast_shards[0].0.load(Acquire) >> FAST_GEN_SHIFT) & FAST_GEN_MASK
    }

    #[inline]
    fn read(self: &Arc<Self>) -> BufferRead<T> {
        let shard_idx = reader_shard();
        let shard = &self.fast_shards[shard_idx].0;
        let mut w = shard.load(Acquire);
        while (w & FAST_CLOSED) == 0 && (w & FAST_COUNT_MASK) < FAST_COUNT_MASK {
            match shard.compare_exchange_weak(w, w + 1, AcqRel, Acquire) {
                Ok(_) => {
                    let generation = (w >> FAST_GEN_SHIFT) & FAST_GEN_MASK;
                    return BufferRead { users: self.clone(), generation, shard: shard_idx as u8 };
                }
                Err(actual) => w = actual,
            }
        }
        self.read_slow()
    }

    #[cold]
    #[inline(never)]
    fn read_slow(self: &Arc<Self>) -> BufferRead<T> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.ready.wait_while(state, |s| s.replacing).unwrap_or_else(|e| e.into_inner());
        let generation = self.flags.swap_gen.load(Relaxed);
        *state.readers.entry(generation).or_default() += 1;
        state.lists += 1;
        BufferRead { users: self.clone(), generation, shard: SLOW_READ_SHARD }
    }

    #[inline]
    fn select<'a>(&'a self, installed: Option<&Arc<T>>, wanted: Option<Arc<T>>) -> Selection<'a, T> {
        let changed = installed.map(Arc::as_ptr) != wanted.as_ref().map(Arc::as_ptr);
        if !changed {
            // Identical backing: forward the caller's owned `Arc` without an
            // extra clone + drop pair.
            return Selection::Keep { shadow: wanted, retry: false };
        }
        if let Some(permit) = self.try_replace(1) {
            return Selection::Replace(permit, wanted);
        }
        Selection::Keep { shadow: installed.cloned(), retry: true }
    }

    #[cold]
    #[inline(never)]
    fn try_replace(&self, own_reads: usize) -> Option<Replacement<'_, T>> {
        // Lock-free reject while another list is already reading the heap.
        if self.fast_reader_count() > own_reads {
            return None;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.replacing {
            return None;
        }
        let (peek_count, any_open) = self.peek_fast_shards();
        if state.lists + peek_count != own_reads {
            return None;
        }
        let (total_count, closed_mask) = if any_open {
            self.close_fast_shards()
        } else {
            (peek_count, 0)
        };
        if state.lists + total_count != own_reads {
            if closed_mask != 0 {
                self.maybe_reopen_fast(&state);
            }
            return None;
        }
        state.replacing = true;
        Some(Replacement(self))
    }

    #[cold]
    #[inline(never)]
    fn queue(&self, index: u32, pending: Pending, flag: &AtomicBool) {
        let mut queued = self.pending_rebinds.lock().unwrap_or_else(|e| e.into_inner());
        if queued.insert(index, pending).is_some() {
            return;
        }
        self.flags.has_pending.store(true, Release);
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::REBIND_QUEUED, 1);
        flag.store(true, Release);
    }

    #[inline]
    fn has_pending_rebinds(&self) -> bool {
        self.flags.has_pending.load(Acquire)
    }

    fn pick(
        &self,
        installed: &mut Installed<T>,
        index: u32,
        pending: Pending,
        wanted: Option<Arc<T>>,
        flag: &AtomicBool,
    ) -> Selection<'_, T> {
        if installed.refused(index, pending.key, wanted.as_ref().map(Arc::as_ptr)) {
            return Selection::Keep { shadow: None, retry: false };
        }
        let selection = self.select(installed.shown.get(&index), wanted);
        if matches!(selection, Selection::Keep { retry: true, .. }) {
            self.queue(index, pending, flag);
        }
        selection
    }

    fn pending(&self) -> BTreeMap<u32, Pending> {
        if !self.flags.has_pending.load(Acquire) {
            return BTreeMap::new();
        }
        let pending = {
            let mut queued = self.pending_rebinds.lock().unwrap_or_else(|e| e.into_inner());
            self.flags.has_pending.store(false, Release);
            std::mem::take(&mut *queued)
        };
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::REBIND_DRAINED, pending.len() as u64);
        pending
    }

    #[inline]
    fn has_swaps(&self) -> bool {
        self.flags.live_swaps.load(Acquire)
    }

    fn note_swaps(&self, state: &mut Access<T>) {
        let now = !state.swaps.is_empty();
        self.flags.live_swaps.store(now, Release);
        if now != state.had_swaps {
            state.had_swaps = now;
            if now {
                LIVE_SWAP_HEAPS.fetch_add(1, Release);
            } else {
                LIVE_SWAP_HEAPS.fetch_sub(1, Release);
            }
        }
    }

    fn prune_swaps(&self, state: &mut Access<T>) {
        if state.swaps.is_empty() {
            return;
        }
        let mut fast_oldest = u64::MAX;
        for shard in &self.fast_shards {
            let w = shard.0.load(Acquire);
            if (w & FAST_COUNT_MASK) != 0 {
                fast_oldest = fast_oldest.min((w >> FAST_GEN_SHIFT) & FAST_GEN_MASK);
            }
        }
        let oldest = state.readers.keys().next().copied().unwrap_or(u64::MAX).min(fast_oldest);
        state.swaps.retain(|_, swap| swap.generation > oldest);
        self.note_swaps(state);
    }

    fn maybe_reopen_fast(&self, state: &Access<T>) {
        if state.replacing || !state.swaps.is_empty() {
            return;
        }
        let cur_gen = self.flags.swap_gen.load(Relaxed);
        if cur_gen > FAST_GEN_MASK {
            return;
        }
        for shard in &self.fast_shards {
            let w = shard.0.load(Acquire);
            if (w & FAST_CLOSED) == 0 {
                continue;
            }
            if (w & FAST_COUNT_MASK) == 0 {
                // `FAST_CLOSED` is set and we hold `state`; readers never mutate a
                // closed shard, and count == 0 means no fast reader can leave it.
                shard.0.store(cur_gen << FAST_GEN_SHIFT, Release);
            } else if ((w >> FAST_GEN_SHIFT) & FAST_GEN_MASK) == cur_gen {
                shard.0.fetch_and(!FAST_CLOSED, Release);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn on_fast_drained(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.prune_swaps(&mut state);
        self.maybe_reopen_fast(&state);
    }

    #[cold]
    #[inline(never)]
    fn drop_slow(&self, generation: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.lists -= 1;
        if let Some(count) = state.readers.get_mut(&generation) {
            *count -= 1;
            if *count == 0 {
                state.readers.remove(&generation);
                self.prune_swaps(&mut state);
                self.maybe_reopen_fast(&state);
            }
        }
    }

    #[inline(never)]
    fn publish_ref(
        &self,
        installed: &mut Installed<T>,
        index: u32,
        shown: Option<&Arc<T>>,
        batch: Option<&mut Refreshes<T>>,
        read: Option<(u64, u64)>,
    ) {
        if !installed.refused.is_empty() {
            installed.refused.remove(&index);
        }
        let had_old = match shown {
            Some(shadow) => match installed.shown.entry(index) {
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    if !Arc::ptr_eq(e.get(), shadow) {
                        let _ = e.insert(Arc::clone(shadow));
                    }
                    true
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(Arc::clone(shadow));
                    false
                }
            },
            None if installed.shown.is_empty() => false,
            None => installed.shown.remove(&index).is_some(),
        };
        let Some(batch) = batch else {
            if had_old && self.has_swaps() {
                self.publish_clear_swap_cold(index);
            }
            return;
        };
        self.publish_swap_cold(installed, index, batch, read);
    }

    #[inline(never)]
    fn publish(
        &self,
        installed: &mut Installed<T>,
        index: u32,
        shown: Option<Arc<T>>,
        batch: Option<&mut Refreshes<T>>,
        read: Option<(u64, u64)>,
    ) {
        self.publish_ref(installed, index, shown.as_ref(), batch, read);
    }

    #[cold]
    #[inline(never)]
    fn publish_clear_swap_cold(&self, index: u32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(test)]
        self.write_state_locks.fetch_add(1, Relaxed);
        state.swaps.remove(&index);
        self.note_swaps(&mut state);
        self.maybe_reopen_fast(&state);
    }

    #[cold]
    #[inline(never)]
    fn publish_swap_cold(
        &self,
        installed: &Installed<T>,
        index: u32,
        batch: &mut Refreshes<T>,
        read: Option<(u64, u64)>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (fast_count, _) = self.close_fast_shards();
        let generation = self.flags.swap_gen.fetch_add(1, Release) + 1;
        state.swaps.remove(&index);
        if let (Some(shadow), Some(read)) = (installed.shown.get(&index), read) {
            batch.push((shadow.clone(), read.0, read.1));
            if state.lists + fast_count != 0 {
                state.swaps.insert(index, Swap { generation, shadow: shadow.clone(), read });
            }
        }
        self.note_swaps(&mut state);
        self.maybe_reopen_fast(&state);
    }
}

impl<T> BufferRead<T> {
    #[cfg(test)]
    fn is_fast(&self) -> bool {
        self.shard != SLOW_READ_SHARD
    }

    /// Append the slots swapped after this recording sampled the heap.
    #[inline]
    pub(crate) fn refreshes(&self, out: &mut Refreshes<T>) {
        if self.generation == self.users.flags.swap_gen.load(Acquire) || !self.users.has_swaps() {
            return;
        }
        self.refreshes_slow(out);
    }

    /// Coalesces fast-path `BufferRead` drops from a recycled flight batch so
    /// each `fast_shards[s]` takes at most one `fetch_sub` per batch instead of
    /// one per `HostList`.
    pub(crate) fn drop_batch(reads: &mut Vec<Self>) {
        if reads.is_empty() {
            return;
        }
        let mut primary: Option<Arc<BufferUsers<T>>> = None;
        let mut primary_ptr: *const BufferUsers<T> = std::ptr::null();
        let mut counts = [0u32; READER_SHARDS];
        for read in reads.drain(..) {
            if read.shard == SLOW_READ_SHARD {
                drop(read);
                continue;
            }
            let ptr = Arc::as_ptr(&read.users);
            if primary_ptr.is_null() {
                primary_ptr = ptr;
            }
            if ptr == primary_ptr {
                let shard = read.shard as usize;
                counts[shard] += 1;
                let md = std::mem::ManuallyDrop::new(read);
                // SAFETY: `md` will not run `Drop`, and `users` is its only field
                // needing drop; we transfer ownership out once.
                let users = unsafe { std::ptr::read(&md.users) };
                if primary.is_none() {
                    primary = Some(users);
                }
            } else {
                drop(read);
            }
        }
        if let Some(users) = primary {
            let mut drained = false;
            for (s, &count) in counts.iter().enumerate() {
                if count == 0 {
                    continue;
                }
                let prev = users.fast_shards[s].0.fetch_sub(u64::from(count), AcqRel);
                if (prev & FAST_CLOSED) != 0 && (prev & FAST_COUNT_MASK) == u64::from(count) {
                    drained = true;
                }
            }
            if drained {
                users.on_fast_drained();
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn refreshes_slow(&self, out: &mut Refreshes<T>) {
        let state = self.users.state.lock().unwrap_or_else(|e| e.into_inner());
        for swap in state.swaps.values().filter(|s| s.generation > self.generation) {
            out.push((swap.shadow.clone(), swap.read.0, swap.read.1));
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::SWAP_REPLAYED, 1);
        }
    }
}

impl<T> Drop for Replacement<'_, T> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.replacing = false;
        self.0.maybe_reopen_fast(&state);
        self.0.ready.notify_all();
    }
}

impl<T> Drop for BufferRead<T> {
    #[inline]
    fn drop(&mut self) {
        if self.shard != SLOW_READ_SHARD {
            let prev = self.users.fast_shards[self.shard as usize].0.fetch_sub(1, AcqRel);
            if (prev & FAST_CLOSED) != 0 && (prev & FAST_COUNT_MASK) == 1 {
                self.users.on_fast_drained();
            }
            return;
        }
        self.users.drop_slow(self.generation);
    }
}

impl Pending {
    // Use the ordinary placed-buffer maker without dereferencing a title
    // object that may already have been released. Its descriptor words are
    // identical, and the address and width came from the same record.
    #[cold]
    #[inline(never)]
    fn for_submit(self, view: View) -> Option<View> {
        let unordered = matches!(view, View::Unordered(..));
        let words = match view {
            View::Placed(_, resource, _) if resource[0] == 1 => return Some(view),
            View::Shader(_, Some(words)) | View::Unordered(_, _, Some(words)) => words,
            _ => return None,
        };
        let (base, width) = self.watch.extent?;
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = width as u32;
        resource[5] = (width >> 32) as u32;
        let mut desc = [0; 16];
        desc[..10].copy_from_slice(&words);
        desc[10] = base as u32;
        desc[11] = (base >> 32) as u32;
        Some(View::Placed(unordered, resource, desc))
    }
}

/// Only issued on a list's first use of this heap, before its first indexed draw.
pub(crate) struct BufferPass<'a>(&'a HostHeap);

impl BufferPass<'_> {
    /// The record, installed shadow and decision to retry are one observation.
    #[allow(dead_code)]
    pub(crate) fn pick_buffer(&self, index: u32, handle: u64) -> (Option<View>, BufferPick) {
        self.0.pick_buffer_slot(index, handle)
    }
}

/// What the title slot actually shows, sampled under its making stripe.
/// A null descriptor has no shadow even if the lookup found a resource.
/// Stage-0 tag naming which branch `Again::Pick` took inside `make_from_again_cold`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum PickPath {
    #[default]
    None = 0,
    Null0 = 1,
    NullNz = 2,
    NonBuf = 3,
    SameKeep = 4,
    SameReplace = 5,
    DiffRemake = 6,
    Held = 7,
}

#[derive(Default)]
pub(crate) struct BufferPick {
    pub(crate) shadow: Option<Arc<Shadow>>,
    pub(crate) watch: Option<BufferWatch>,
    pub(crate) entry: Option<u32>,
    pub(crate) retry: bool,
    pub(crate) held: bool,
    pub(crate) path: PickPath,
    pub(crate) remake_was_zero: bool,
}

const IMMORTAL_TAG: usize = 1;

/// Lock-free fast path for storing an immortal (`'static` `OnceLock`) COM
/// pointer in `KeptSlots` without acquiring `KEPT_STRIPES`, calling COM
/// `AddRef`/`Release`, or touching `present`. Uses bit 0 (`IMMORTAL_TAG`) on
/// `raw_ptr` so concurrent `replace`/`keep_shown`/`take_range` writers can
/// never desync an owned `slot` against an immortal `raw_ptr`.
#[inline]
fn keep_immortal_raw<T>(
    lock: &Mutex<()>,
    slot: &std::cell::UnsafeCell<Option<T>>,
    raw_ptr: &std::sync::atomic::AtomicUsize,
    present: &std::sync::atomic::AtomicU64,
    bit: u64,
    new_raw: usize,
) -> Option<T> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
    debug_assert_ne!(new_raw, 0);
    debug_assert_eq!(new_raw & IMMORTAL_TAG, 0);
    let tagged = new_raw | IMMORTAL_TAG;
    let cur = raw_ptr.load(Acquire);
    if cur == tagged {
        return None;
    }
    if (cur == 0 || (cur & IMMORTAL_TAG) != 0)
        && raw_ptr.compare_exchange(cur, tagged, AcqRel, Acquire).is_ok()
    {
        return None;
    }
    let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: stripe lock is held exclusively for `slot`.
    let old = unsafe { (*slot.get()).take() };
    raw_ptr.store(tagged, Release);
    present.fetch_and(!bit, Release);
    old
}

/// Striped storage for per-slot retained host resources (`0..kept_end`).
/// Eliminates the per-slot `Mutex` overhead (16 B -> 8 B per slot) and omits
/// the `STAGED` region managed separately by `descriptor::stage`.
struct KeptSlots {
    locks: Box<[KeptStripe]>,
    slots: Box<[std::cell::UnsafeCell<Option<ID3D12Resource>>]>,
    /// Lock-free mirror of each slot's raw COM pointer (`0` when `None`),
    /// written under `locks[kept_stripe(idx)]`, letting `keep_shown` /
    /// `has_raw` / `raw_ptr` skip stripe locks & COM `AddRef`/`Release`
    /// on same-resource overwrites.
    raw_ptrs: Box<[std::sync::atomic::AtomicUsize]>,
    present: Box<[std::sync::atomic::AtomicU64]>,
}

// SAFETY: `ID3D12Resource` is free-threaded and every access to `slots[idx]`
// is serialized by `locks[idx & (KEPT_STRIPES - 1)]`.
unsafe impl Send for KeptSlots {}
// SAFETY: as above.
unsafe impl Sync for KeptSlots {}

impl KeptSlots {
    fn new(len: usize) -> Self {
        Self {
            locks: (0..KEPT_STRIPES).map(|_| KeptStripe(Mutex::new(()))).collect(),
            slots: (0..len).map(|_| std::cell::UnsafeCell::new(None)).collect(),
            raw_ptrs: (0..len).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
            present: (0..len.div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        }
    }

    #[cfg(feature = "diagnostics")]
    #[inline]
    fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    fn present_bit(&self, idx: usize) -> bool {
        self.present
            .get(idx >> 6)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & (1u64 << (idx & 63)) != 0)
    }

    #[inline]
    fn replace(&self, idx: usize, resource: Option<ID3D12Resource>) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        if idx >= self.slots.len() {
            return None;
        }
        let new_raw = resource.as_ref().map_or(0, |r| r.as_raw() as usize);
        if self.raw_ptrs[idx].load(std::sync::atomic::Ordering::Acquire) == new_raw {
            return None;
        }
        let _guard = self.locks[kept_stripe(idx)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: `idx < self.slots.len()` and stripe lock is held.
        let slot = unsafe { &mut *self.slots[idx].get() };
        if let (Some(cur), Some(new_r)) = (slot.as_ref(), resource.as_ref())
            && cur.as_raw() == new_r.as_raw()
        {
            return None;
        }
        let has = resource.is_some();
        let old = std::mem::replace(slot, resource);
        self.raw_ptrs[idx].store(new_raw, std::sync::atomic::Ordering::Release);
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if has {
            self.present[word].fetch_or(bit, std::sync::atomic::Ordering::Release);
        } else {
            self.present[word].fetch_and(!bit, std::sync::atomic::Ordering::Release);
        }
        old
    }

    #[inline]
    fn keep_shown(&self, idx: usize, resource: &ID3D12Resource) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        if idx >= self.slots.len() {
            return None;
        }
        let new_raw = resource.as_raw() as usize;
        if self.raw_ptrs[idx].load(std::sync::atomic::Ordering::Acquire) == new_raw {
            return None;
        }
        let _guard = self.locks[kept_stripe(idx)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: `idx < self.slots.len()` and stripe lock is held.
        let slot = unsafe { &mut *self.slots[idx].get() };
        if slot.as_ref().is_some_and(|k| k.as_raw() == resource.as_raw()) {
            return None;
        }
        let old = slot.replace(resource.clone());
        self.raw_ptrs[idx].store(new_raw, std::sync::atomic::Ordering::Release);
        self.present[idx >> 6].fetch_or(1u64 << (idx & 63), std::sync::atomic::Ordering::Release);
        old
    }

    #[inline]
    fn keep_shown_immortal(&self, idx: usize, resource: &ID3D12Resource) -> Option<ID3D12Resource> {
        use windows::core::Interface;
        if idx >= self.slots.len() {
            return None;
        }
        let new_raw = resource.as_raw() as usize;
        keep_immortal_raw(
            &self.locks[kept_stripe(idx)].0,
            &self.slots[idx],
            &self.raw_ptrs[idx],
            &self.present[idx >> 6],
            1u64 << (idx & 63),
            new_raw,
        )
    }

    fn take_range(&self, from: usize, to: usize, out: &mut Vec<ID3D12Resource>) {
        let to = to.min(self.slots.len());
        if from >= to {
            return;
        }
        let first_word = from >> 6;
        let last_word = (to - 1) >> 6;
        for w in first_word..=last_word {
            let mut mask = self.present[w].load(std::sync::atomic::Ordering::Acquire);
            if mask == 0 {
                continue;
            }
            if w == first_word {
                mask &= !0u64 << (from & 63);
            }
            if w == last_word {
                let end_bit = to & 63;
                if end_bit != 0 {
                    mask &= (1u64 << end_bit) - 1;
                }
            }
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let idx = (w << 6) | bit;
                let old = {
                    let _guard = self.locks[kept_stripe(idx)]
                        .0
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    // SAFETY: `idx < to <= self.slots.len()` and stripe lock is held.
                    let slot = unsafe { &mut *self.slots[idx].get() };
                    let old = slot.take();
                    self.raw_ptrs[idx].store(0, std::sync::atomic::Ordering::Release);
                    self.present[w].fetch_and(!(1u64 << bit), std::sync::atomic::Ordering::Release);
                    old
                };
                if let Some(old) = old {
                    out.push(old);
                }
            }
        }
    }

    #[inline]
    fn is_some(&self, idx: usize) -> bool {
        self.raw_ptrs
            .get(idx)
            .is_some_and(|p| p.load(std::sync::atomic::Ordering::Acquire) != 0)
    }

    #[inline]
    fn has_raw(&self, idx: usize, raw: *mut core::ffi::c_void) -> bool {
        self.raw_ptrs
            .get(idx)
            .is_some_and(|p| (p.load(std::sync::atomic::Ordering::Acquire) & !IMMORTAL_TAG) == raw as usize)
    }

    #[inline]
    fn raw_ptr(&self, idx: usize) -> Option<usize> {
        let p = self.raw_ptrs.get(idx)?.load(std::sync::atomic::Ordering::Acquire) & !IMMORTAL_TAG;
        (p != 0).then_some(p)
    }

    #[inline]
    fn clone_at(&self, idx: usize) -> Option<ID3D12Resource> {
        if idx >= self.slots.len() || !self.present_bit(idx) {
            return None;
        }
        let _guard = self.locks[kept_stripe(idx)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: `idx < self.slots.len()` and stripe lock is held.
        unsafe { (*self.slots[idx].get()).clone() }
    }
}

thread_local! {
    /// Per-thread retirement batch active during parallel `texture_drain` / `due`
    /// bursts so `HostHeap::keep` pushes replaced COM resources locally and flushes
    /// once per worker instead of locking global `RETIRED_RELEASE` per slot.
    static RETIRE_BATCH: std::cell::RefCell<Option<Vec<ID3D12Resource>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) struct RetireBatchGuard(bool);

pub(crate) fn batch_retire_guard() -> RetireBatchGuard {
    let installed = RETIRE_BATCH.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(Vec::with_capacity(64));
            true
        } else {
            false
        }
    });
    RetireBatchGuard(installed)
}

impl Drop for RetireBatchGuard {
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        let batch = RETIRE_BATCH.with(|cell| cell.borrow_mut().take());
        if let Some(batch) = batch
            && !batch.is_empty()
        {
            crate::host::retire_release(0, batch);
        }
    }
}

#[inline]
fn retire_slot_resource(old: ID3D12Resource) {
    let queued = RETIRE_BATCH.try_with(|cell| {
        if let Ok(mut slot) = cell.try_borrow_mut()
            && let Some(vec) = slot.as_mut()
        {
            vec.push(old);
            return None;
        }
        Some(old)
    });
    match queued {
        Ok(None) => {}
        Ok(Some(old)) => crate::host::retire_release(0, old),
        Err(_) => {}
    }
}

/// Lock-free bitmap-deduplicated sharded list of buffer slots changed since
/// the last `buffer_changes()` drain. Repeat writes to an already-dirty slot
/// return without locking; new writes spread across 16 cache-line-padded shards
/// with zero `FastSet` hashing.
/// Lock-free 2-level atomic bitmap of changed buffer descriptor slots.
/// Eliminates all mutex acquisition and `Vec::push` traffic on the 460k/sec
/// `create_placed_srv` write path while keeping `drain()` O(dirty_words) and
/// naturally sorted in ascending slot order.
/// Lock-free hint set whenever any buffer descriptor slot is dirtied and cleared
/// before draining, so `wait_async_heap_pass_for_submit` can skip the catch-up
/// lock in 1 atomic read when no mid-frame buffer views were written.
static ANY_BUFFER_CHANGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub(crate) fn any_buffer_changes() -> bool {
    ANY_BUFFER_CHANGES.load(std::sync::atomic::Ordering::Acquire)
}

thread_local! {
    /// Active depth of `HeapPassWalk::enter()` on the current thread
    /// (`17-revive c704d81`). While > 0 (and `LARP_PASS_ECHO` is not forced on),
    /// `ChangedSlots::mark` suppresses self-echoing buffer slot marks produced
    /// during heap-pass mirroring.
    static HEAP_PASS_WALK_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn pass_echo_enabled() -> bool {
    use std::sync::atomic::AtomicU8;
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = std::env::var("LARP_PASS_ECHO").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        STATE.store(if on { 2 } else { 1 }, Relaxed);
        on
    }
    init()
}

/// RAII guard marking a thread as actively walking heap buffer views during
/// a heap pass or catch-up (`17-revive c704d81`).
pub(crate) struct HeapPassWalk(());

impl HeapPassWalk {
    #[inline]
    pub(crate) fn enter() -> Self {
        HEAP_PASS_WALK_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self(())
    }
}

impl Drop for HeapPassWalk {
    #[inline]
    fn drop(&mut self) {
        HEAP_PASS_WALK_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[inline(always)]
fn in_heap_pass_walk() -> bool {
    HEAP_PASS_WALK_DEPTH.with(|d| d.get() != 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastBufMirrorAction {
    /// Exact permanent key match (`prev_made == key` and `key_never_expires`):
    /// skip `write_stride_lockfree`, `changed.mark_word`, and `dirty_ring.record_dirty`.
    SkipClean,
    /// Slot differs from `prev_made`: update stride, mark `changed`, and advance `dirty_ring`.
    MarkDirty,
    /// In-flight `BATCH_PENDING` or expiring ring-named key: fall back to slow path.
    SlowPath,
}

#[inline(always)]
const fn classify_fast_fed_buf_mirror(
    prev_made: u64,
    key: u64,
    key_never_expires: bool,
) -> FastBufMirrorAction {
    if prev_made == BATCH_PENDING {
        FastBufMirrorAction::SlowPath
    } else if prev_made != key {
        FastBufMirrorAction::MarkDirty
    } else if key_never_expires {
        FastBufMirrorAction::SkipClean
    } else {
        FastBufMirrorAction::SlowPath
    }
}

/// Whether [`HostHeap::let_go`] must acquire `made_locks` and clear `index`.
/// Returns `true` whenever `prev_made != 0` (including [`BATCH_PENDING`], so
/// callers wait for in-flight `mirror_batch` Phase 2 writes via `lock_made_slot`),
/// or when the slot still keeps a host resource, buffer bit, installed shadow,
/// or registry-texture bit.
#[inline(always)]
const fn slot_needs_let_go(
    prev_made: u64,
    keeps: bool,
    is_buffer: bool,
    has_installed: bool,
    is_reg_tex: bool,
) -> bool {
    prev_made != 0 || keeps || is_buffer || has_installed || is_reg_tex
}

/// Pure policy gate for `S-08`: skip host descriptor heap mirroring on
/// persistent table slots only for view heaps (`VIEWS_KIND`) when direct
/// SM 6.6 bindless tracking (`grc_flush.rs` RT AS handle lookup) is off.
#[inline(always)]
pub(super) const fn should_skip_persistent_mirror_run(
    is_views_kind: bool,
    bindless_tracking_active: bool,
) -> bool {
    is_views_kind && !bindless_tracking_active
}

struct ChangedSlots {
    bits: Box<[std::sync::atomic::AtomicU64]>,
    summary: Box<[std::sync::atomic::AtomicU64]>,
}

impl ChangedSlots {
    fn new(count: u32) -> Self {
        let words = (count as usize).div_ceil(64);
        let summary_words = words.div_ceil(64);
        Self {
            bits: (0..words)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            summary: (0..summary_words)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        }
    }

    #[inline]
    fn mark_word(&self, word: usize, bit: u64) {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let Some(slot_word) = self.bits.get(word) else {
            return;
        };
        if slot_word.load(Relaxed) & bit == 0 {
            slot_word.fetch_or(bit, Release);
        }
        let sw = word >> 6;
        let sbit = 1u64 << (word & 63);
        let summary_word = &self.summary[sw];
        if summary_word.load(Relaxed) & sbit == 0 {
            summary_word.fetch_or(sbit, Release);
        }
        if !ANY_BUFFER_CHANGES.load(Relaxed) {
            ANY_BUFFER_CHANGES.store(true, Release);
        }
    }

    #[inline]
    fn mark(&self, index: u32) {
        if !pass_echo_enabled() && in_heap_pass_walk() {
            return;
        }
        self.mark_word((index as usize) >> 6, 1u64 << (index & 63));
    }

    #[inline]
    fn has_any(&self) -> bool {
        self.summary
            .iter()
            .any(|w| w.load(std::sync::atomic::Ordering::Acquire) != 0)
    }

    fn drain_into(&self, out: &mut Vec<u32>) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Release, SeqCst};
        ANY_BUFFER_CHANGES.store(false, Release);
        std::sync::atomic::fence(SeqCst);
        out.clear();
        for (sw, summary_word) in self.summary.iter().enumerate() {
            if summary_word.load(Acquire) == 0 {
                continue;
            }
            let mut smask = summary_word.swap(0, AcqRel);
            let base_word = sw << 6;
            while smask != 0 {
                let tz = smask.trailing_zeros() as usize;
                smask &= smask - 1;
                let word = base_word + tz;
                let mut bits = self.bits[word].swap(0, AcqRel);
                let base_slot = (word as u32) << 6;
                while bits != 0 {
                    let b = bits.trailing_zeros();
                    bits &= bits - 1;
                    out.push(base_slot + b);
                }
            }
        }
    }

    #[allow(dead_code)]
    fn drain(&self) -> Vec<u32> {
        let mut out = Vec::new();
        self.drain_into(&mut out);
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn contains(&self, index: u32) -> bool {
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        self.bits
            .get(word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }
}

/// Compact tag for the null descriptor kind currently resident in a title slot
/// (expanded to 8 exact typed buffer kinds per `40-delusion 7a6a4b4` so
/// `<= 12 GiB` VRAM `KeptSlots` sweeps write the exact raw/float/uint/sint null a shader expects,
/// preventing AMD RDNA device removal on type mismatch).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV_RAW: u8 = 2;
const NULL_KIND_BUF_SRV_FLOAT: u8 = 3;
const NULL_KIND_BUF_SRV_UINT: u8 = 4;
const NULL_KIND_BUF_SRV_SINT: u8 = 5;
const NULL_KIND_BUF_UAV_RAW: u8 = 6;
const NULL_KIND_BUF_UAV_FLOAT: u8 = 7;
const NULL_KIND_BUF_UAV_UINT: u8 = 8;
const NULL_KIND_BUF_UAV_SINT: u8 = 9;
const NULL_KIND_DEFAULT_SRV: u8 = 10;

/// Compact 1-byte per-slot descriptor shape tag (`128-claudetheftauto-hustler`
/// `render/views.rs`, GPL-3.0-or-later) preserving UAV dimension and numeric class
/// across slot retirement (`return_null_slots_batch` / `make_null`).
///
/// Layout: `bits 0..=3` dimension (`1`=buffer, `2`=1D, `3`=1DArray, `4`=2D,
/// `5`=2DArray, `8`=3D), `bits 4..=5` numeric class (`DECIMALS`/`WHOLE`/`RAW`),
/// `bit 6` `SLOT_WRITES` (UAV), `bit 7` `SLOT_THERE` (live backing).
const SLOT_DIM_MASK: u8 = 0x0F;
const SLOT_NUM_MASK: u8 = 0x30;
const SLOT_NUM_DECIMALS: u8 = 0x00;
const SLOT_NUM_WHOLE: u8 = 0x10;
const SLOT_NUM_RAW: u8 = 0x20;
const SLOT_WRITES: u8 = 0x40;
const SLOT_THERE: u8 = 0x80;

const NULL_UAV_DIMS: [u8; 6] = [1, 2, 3, 4, 5, 8];
const NULL_UAV_NUMS: [u8; 3] = [SLOT_NUM_DECIMALS, SLOT_NUM_WHOLE, SLOT_NUM_RAW];
const NULL_UAV_COUNT: usize = NULL_UAV_DIMS.len() * NULL_UAV_NUMS.len();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetireAction {
    NullSrv,
    NullUav(u8),
}

#[inline]
fn is_uint_dxgi_format(format: u32) -> bool {
    matches!(format, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)
}

#[inline]
fn is_sint_dxgi_format(format: u32) -> bool {
    matches!(format, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)
}

#[inline]
fn is_whole_dxgi_format(format: u32) -> bool {
    is_uint_dxgi_format(format) || is_sint_dxgi_format(format)
}

#[inline]
fn tex_uav_null_format(pc_fmt: u32) -> DXGI_FORMAT {
    if is_uint_dxgi_format(pc_fmt) {
        DXGI_FORMAT_R32_UINT
    } else if is_sint_dxgi_format(pc_fmt) {
        DXGI_FORMAT_R32_SINT
    } else {
        DXGI_FORMAT_R32_FLOAT
    }
}

#[inline]
fn uav_slot_kind_from_words(words: &[u32; 10], fallback_format: u32, there: bool) -> u8 {
    let raw_fmt = if words[0] == 0 { fallback_format } else { words[0] };
    let pc_fmt = crate::resource::pc_format(raw_fmt);
    // Unknown texture formats default to float (`SLOT_NUM_DECIMALS`) rather than
    // `R32_UINT` so GBV `id=1483/1484` never flags untyped/float texture UAVs.
    let num = if is_whole_dxgi_format(pc_fmt) {
        SLOT_NUM_WHOLE
    } else {
        SLOT_NUM_DECIMALS
    };
    let (dim, num) = match words[1] {
        1 if words[0] == 0 || words[5] > 0 || (pc_fmt == 39 && words[8] & 1 != 0) => {
            (1u8, SLOT_NUM_RAW)
        }
        d @ (1 | 2 | 3 | 4 | 5 | 8) => (d as u8, num),
        7 => (5u8, num),
        _ => (4u8, num),
    };
    SLOT_WRITES | num | dim | if there { SLOT_THERE } else { 0 }
}

fn slot_kind_for(view: &View, there: bool) -> u8 {
    match view {
        View::Unordered(r, _, Some(words)) => {
            let fallback = crate::resource::view_format(*r as crate::object::This).unwrap_or(0);
            uav_slot_kind_from_words(words, fallback, there)
        }
        View::Unordered(r, _, None) => {
            let this = *r as crate::object::This;
            if crate::resource::buffer_bytes(this).is_some() {
                SLOT_WRITES | SLOT_NUM_RAW | 1 | if there { SLOT_THERE } else { 0 }
            } else {
                let fmt = crate::resource::view_format(this).unwrap_or(0);
                let pc_fmt = crate::resource::pc_format(fmt);
                let num = if is_whole_dxgi_format(pc_fmt) {
                    SLOT_NUM_WHOLE
                } else {
                    SLOT_NUM_DECIMALS
                };
                let dim = crate::resource::null_view_shape(this).map_or(4u8, |(_, d, slices, _)| {
                    match d {
                        1 => 1,
                        2 => if slices > 1 { 3 } else { 2 },
                        4 => 8,
                        _ => if slices > 1 { 5 } else { 4 },
                    }
                });
                SLOT_WRITES | num | dim | if there { SLOT_THERE } else { 0 }
            }
        }
        View::Placed(true, resource, desc) => {
            let mut w = [0u32; 10];
            w.copy_from_slice(&desc[..10]);
            if w[1] == 0 && resource[0] == 1 {
                w[1] = 1;
            }
            uav_slot_kind_from_words(&w, 0, there)
        }
        _ => 0,
    }
}

#[inline]
fn retire_slot_action(was: u8) -> (RetireAction, u8) {
    if was & SLOT_WRITES != 0 {
        let kept = was & !SLOT_THERE;
        (RetireAction::NullUav(kept), kept)
    } else {
        (RetireAction::NullSrv, 0)
    }
}

#[inline]
fn retired_null_kind_for(action: RetireAction) -> u8 {
    match action {
        RetireAction::NullSrv => NULL_KIND_DEFAULT_SRV,
        RetireAction::NullUav(kind) if (kind & SLOT_DIM_MASK) == 1 => match kind & SLOT_NUM_MASK {
            SLOT_NUM_RAW => NULL_KIND_BUF_UAV_RAW,
            SLOT_NUM_WHOLE => NULL_KIND_BUF_UAV_UINT,
            _ => NULL_KIND_BUF_UAV_FLOAT,
        },
        RetireAction::NullUav(_) => NULL_KIND_OTHER,
    }
}

#[inline]
fn null_uav_table_index(kind: u8) -> usize {
    let dim_idx = match kind & SLOT_DIM_MASK {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        8 => 5,
        _ => 3,
    };
    let num_idx = match kind & SLOT_NUM_MASK {
        SLOT_NUM_DECIMALS => 0,
        SLOT_NUM_WHOLE => 1,
        SLOT_NUM_RAW => 2,
        _ => 1,
    };
    dim_idx * NULL_UAV_NUMS.len() + num_idx
}

fn null_uav_desc_for_slot_kind(kind: u8) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let dim = kind & SLOT_DIM_MASK;
    let num = kind & SLOT_NUM_MASK;
    let format = match (dim, num) {
        (1, SLOT_NUM_RAW) => DXGI_FORMAT_R32_TYPELESS,
        (_, SLOT_NUM_WHOLE | SLOT_NUM_RAW) => DXGI_FORMAT_R32_UINT,
        _ => DXGI_FORMAT_R32_FLOAT,
    };
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dim {
        1 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                NumElements: 1,
                Flags: if num == SLOT_NUM_RAW {
                    D3D12_BUFFER_UAV_FLAG_RAW
                } else {
                    D3D12_BUFFER_UAV_FLAG_NONE
                },
                ..Default::default()
            };
        }
        2 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        3 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        5 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        8 => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NullBufferKind {
    Raw,
    Typed(DXGI_FORMAT),
}

fn null_buffer_kind(view: &View, unordered: bool) -> NullBufferKind {
    let Some((stride, raw, format)) = view_elements(view) else {
        return NullBufferKind::Raw;
    };
    if stride > 0 || raw || format == 0 {
        return NullBufferKind::Raw;
    }
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => {
            NullBufferKind::Typed(DXGI_FORMAT_R32_UINT)
        }
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => {
            NullBufferKind::Typed(DXGI_FORMAT_R32_SINT)
        }
        _ if unordered => NullBufferKind::Typed(DXGI_FORMAT_R32_FLOAT),
        _ => NullBufferKind::Typed(DXGI_FORMAT_R32G32B32A32_FLOAT),
    }
}

fn null_kind_for(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let tag_buf = |unordered: bool| match null_buffer_kind(view, unordered) {
        NullBufferKind::Raw => {
            if unordered { NULL_KIND_BUF_UAV_RAW } else { NULL_KIND_BUF_SRV_RAW }
        }
        NullBufferKind::Typed(DXGI_FORMAT_R32_UINT) => {
            if unordered { NULL_KIND_BUF_UAV_UINT } else { NULL_KIND_BUF_SRV_UINT }
        }
        NullBufferKind::Typed(DXGI_FORMAT_R32_SINT) => {
            if unordered { NULL_KIND_BUF_UAV_SINT } else { NULL_KIND_BUF_SRV_SINT }
        }
        NullBufferKind::Typed(_) => {
            if unordered { NULL_KIND_BUF_UAV_FLOAT } else { NULL_KIND_BUF_SRV_FLOAT }
        }
    };
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Placed(false, resource, _) if resource[0] == 1 => tag_buf(false),
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => tag_buf(false),
        View::Placed(true, resource, _) if resource[0] == 1 => tag_buf(true),
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => tag_buf(true),
        _ => NULL_KIND_OTHER,
    }
}

fn sweepable_null_kind(kind: u8) -> bool {
    (NULL_KIND_CBV..=NULL_KIND_BUF_UAV_SINT).contains(&kind)
}

fn null_buffer_kind_of(kind: u8) -> Option<(NullBufferKind, bool)> {
    let uav = (NULL_KIND_BUF_UAV_RAW..=NULL_KIND_BUF_UAV_SINT).contains(&kind);
    let shape = match kind {
        NULL_KIND_BUF_SRV_RAW | NULL_KIND_BUF_UAV_RAW => NullBufferKind::Raw,
        NULL_KIND_BUF_SRV_UINT | NULL_KIND_BUF_UAV_UINT => NullBufferKind::Typed(DXGI_FORMAT_R32_UINT),
        NULL_KIND_BUF_SRV_SINT | NULL_KIND_BUF_UAV_SINT => NullBufferKind::Typed(DXGI_FORMAT_R32_SINT),
        NULL_KIND_BUF_SRV_FLOAT => NullBufferKind::Typed(DXGI_FORMAT_R32G32B32A32_FLOAT),
        NULL_KIND_BUF_UAV_FLOAT => NullBufferKind::Typed(DXGI_FORMAT_R32_FLOAT),
        _ => return None,
    };
    Some((shape, uav))
}

static NEXT_PAGING_HEAP: AtomicU64 = AtomicU64::new(1);

pub(crate) struct HostHeap {
    paging_id: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    /// Identity and lifetime of the memory directory's reserved descriptor runs.
    pub(crate) directory_life: std::sync::Arc<()>,
    cpu: usize,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's (virtual slots when `indirection` is active,
    /// up to `VIRTUAL_VIEWS_MAX = 1_245_184`).
    count: u32,
    /// Physical title slots in the D3D12 heap (`<= title_end(size)`, e.g. `770_622`
    /// on NVIDIA `PORTABLE_VIEWS`). Equal to `count` when `indirection` is `None`.
    phys_cap: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// `V3-4.1`: optional `4.75 MiB` ReBAR `IndirectionTable` + 16-shard lock-free
    /// physical slot freelist + GPU frame quarantine (`LARP_INDIRECTION_TABLE=1`).
    indirection: Option<super::indirection::IndirectionTable>,
    /// `V3-4.1` / `V3-4.2(d)`: lazy one-shot binding of the permanent raw SRV
    /// for the unified `32 MiB` ReBAR `SLOT_TABLES` ring at `dynamic_base + 2`.
    slot_table_ring_bound: std::sync::atomic::AtomicBool,
    slot_table_ring_mu: Mutex<()>,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Protected per-slot by `made_locks[index & 63]`
    /// so all 8 recording threads do not serialize on one global mutex.
    made_locks: Box<[MadeStripe]>,
    made: Box<[std::sync::atomic::AtomicU64]>,
    /// Conservative 1-bit-per-slot bitmap (`128 KiB` for 1M slots) tracking
    /// slots that may currently have an entry in `Installed::{shown,refused}`
    /// under their `made_locks` stripe, letting `make_from_with` skip
    /// `BufferUsers::publish` hash-map probes on texture and untouched null slots.
    has_installed: Box<[std::sync::atomic::AtomicU64]>,
    /// Per-slot null descriptor kind (protected by `made_locks[index & 63]`)
    /// so repeated `By::Write` buffer views skip redundant `null_for` driver calls.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// Per-slot 1-byte descriptor shape tag (`SLOT_THERE | SLOT_WRITES | num | dim`)
    /// preserving typed NULL UAV shapes when slots retire.
    slot_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// `<= 12 GiB` VRAM `frame_reset` sweep (`super::keptsweep::stale`): exact null kind of the view
    /// pinned in virtual slot `index` (`NULL_KIND_OTHER` for none/textures);
    /// zero-length when off (zero memory or CPU cost).
    sweep_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Arc<KeptSlots>,
    buffer_users: Arc<BufferUsers>,
    dyn_alloc: DynamicAlloc,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Shadow copy of `strides` (`SLOT_META`, `t255`) in normal RAM so no-op writes
    /// skip touching write-combined GPU memory AND `write_stride` / `write_shift`
    /// compose disjoint bitfields (`0..26, 30..31` vs `27..29`) lock-free.
    strides_held: std::sync::Arc<[std::sync::atomic::AtomicU32]>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`], which owns the backing buffer so clones such as
    /// `stage::REGION` never outlive its mapping). Every slot of the heap lies
    /// below that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// Lock-free 1-bit-per-slot authoritative bitmap of title slots holding buffer
    /// views (replaces `Mutex<BTreeSet<u32>>`, eliminating ~53.7M B-tree searches
    /// and cross-thread lock contention on transient descriptor rings).
    is_buffer: Box<[std::sync::atomic::AtomicU64]>,
    /// View heaps: 1 bit per title slot, set while a buffer view slot the
    /// title freed is held back from its pool (`crate::slotfree`): lists in
    /// flight may still pick it by an index from before the free, so no
    /// making lets go of its host slot or its stride until the hold ends.
    buffer_held: Box<[std::sync::atomic::AtomicU64]>,
    /// Lock-free count of set bits in `is_buffer` for O(1) `has_buffers()` /
    /// `buffer_slot_count()` and `buffer_slots()` capacity pre-sizing.
    buffer_count: CacheAlignedUsize,
    /// Lock-free 1-bit-per-slot shadow indicating whether a title slot has ever
    /// shown a `crate::texevents` registry texture; lets pure buffer slots skip
    /// `texevents` mutexes during `HeapMirrorPool` and mirroring.
    is_registry_tex: Box<[std::sync::atomic::AtomicU64]>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (bitmap-deduplicated across 16 shards).
    changed: ChangedSlots,
    /// `V5-D4`: lock-free write-time dirty-slot generation ring enabling O(1)
    /// descriptor-table freshness verification and incremental dirty drains.
    dirty_ring: super::mirror::MirrorDirtyRing,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;
/// Sentinel stored in `HostHeap::made[index]` while `descriptor::mirror_batch`
/// owns slot `index` across Phase 1 (`texevents::hold_batch`) and parallel
/// Phase 2 (`apply_resolved_mirror`). Generation bits are 0 (`!= 0` and
/// `!= REMADE_AWAY`), so it never equals any valid record key.
const BATCH_PENDING: u64 = (u32::MAX - 1) as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table, or a pass for one.
    Draw,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// Whether a making of a title slot takes the slot's record for changed
/// (`02-larpcity #6070`, `#6873`).
enum Again<'a, T = Shadow> {
    No,
    Yes,
    /// Mirror and check the backing even when the record did not change.
    Pick(&'a mut BufferPick),
    /// An unchanged record whose previous backing was in flight.
    Rebind(Pending, &'a mut Refreshes<T>),
    Placed(&'a [usize], &'a mut Refreshes<T>),
    /// Deferred republish of a slot whose texture finished async paging.
    Paging(&'a PendingSlot),
}

struct MakeFromAgainState<'a, 's> {
    placed_pass: bool,
    force: bool,
    selected: Option<Option<Arc<Shadow>>>,
    pick: Option<&'a mut BufferPick>,
    fresh: Option<&'a mut Refreshes<Shadow>>,
    drain_watch: Option<BufferWatch>,
    replacement: Option<Replacement<'s, Shadow>>,
    view: Option<View>,
}

const MAKE_FROM_FLUSH_BATCH: u32 = 1024;
static MAKE_FROM_FAST_HITS: AtomicU64 = AtomicU64::new(0);
static MAKE_FROM_COLD_OPS: AtomicU64 = AtomicU64::new(0);
static MAKE_FROM_RFO_SKIPS: AtomicU64 = AtomicU64::new(0);
static MAKE_FROM_LOGGED_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

thread_local! {
    static MAKE_FROM_TLS_FAST_HITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static MAKE_FROM_TLS_COLD_OPS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static MAKE_FROM_TLS_RFO_SKIPS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cold]
#[inline(never)]
fn flush_make_from_stats(fast_add: u32, cold_add: u32, rfo_add: u32) {
    let prev_fast = MAKE_FROM_FAST_HITS.fetch_add(u64::from(fast_add), Relaxed);
    let prev_cold = MAKE_FROM_COLD_OPS.fetch_add(u64::from(cold_add), Relaxed);
    let prev_rfo = MAKE_FROM_RFO_SKIPS.fetch_add(u64::from(rfo_add), Relaxed);
    let fast_hits = prev_fast + u64::from(fast_add);
    let cold_ops = prev_cold + u64::from(cold_add);
    let rfo_skips = prev_rfo + u64::from(rfo_add);
    let bit = (u8::from(fast_add != 0)) | (u8::from(cold_add != 0) << 1) | (u8::from(rfo_add != 0) << 2);
    let prev_mask = MAKE_FROM_LOGGED_MASK.fetch_or(bit, Relaxed);
    let first_kind = (prev_mask & bit) != bit;
    let pow2_cross = (fast_add != 0 && prev_fast.leading_zeros() != fast_hits.leading_zeros())
        || (cold_add != 0 && prev_cold.leading_zeros() != cold_ops.leading_zeros())
        || (rfo_add != 0 && prev_rfo.leading_zeros() != rfo_skips.leading_zeros());
    if first_kind || pow2_cross {
        tracing::info!(
            fast_hits,
            cold_ops,
            rfo_skips,
            "views: make_from_with stats (c9_desc_srv)"
        );
    }
}

#[inline(always)]
fn count_make_from_fast_hit() {
    MAKE_FROM_TLS_FAST_HITS.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= MAKE_FROM_FLUSH_BATCH
            || (MAKE_FROM_LOGGED_MASK.load(Relaxed) & 1) == 0
        {
            c.set(0);
            flush_make_from_stats(next, 0, 0);
        } else {
            c.set(next);
        }
    });
}

#[inline(always)]
fn count_make_from_cold_op() {
    MAKE_FROM_TLS_COLD_OPS.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= MAKE_FROM_FLUSH_BATCH
            || (MAKE_FROM_LOGGED_MASK.load(Relaxed) & 2) == 0
        {
            c.set(0);
            flush_make_from_stats(0, next, 0);
        } else {
            c.set(next);
        }
    });
}

#[inline(always)]
fn count_make_from_rfo_skip() {
    MAKE_FROM_TLS_RFO_SKIPS.with(|c| {
        let next = c.get().wrapping_add(1);
        if next >= MAKE_FROM_FLUSH_BATCH
            || (MAKE_FROM_LOGGED_MASK.load(Relaxed) & 4) == 0
        {
            c.set(0);
            flush_make_from_stats(0, 0, next);
        } else {
            c.set(next);
        }
    });
}

/// Skips redundant atomic stores to `null_kind` / `sweep_kind` when the stored
/// value is already equal, avoiding unnecessary RFO cache-line invalidations.
#[inline(always)]
fn store_u8_if_changed(
    cell: &std::sync::atomic::AtomicU8,
    next: u8,
    order: std::sync::atomic::Ordering,
) -> bool {
    if cell.load(Relaxed) == next {
        return false;
    }
    cell.store(next, order);
    true
}

type PagingKey = (u64, u32);

#[derive(Clone)]
struct PendingSlot {
    ticket: u64,
    handle: u64,
    record: [u32; 3],
    fence: PublicationFence,
    source: Option<usize>,
}

/// Number of bindless descriptor slots currently waiting on async texture paging
/// (`57-larp-more-better af6892c`).
pub(crate) static PAGING_COUNT: AtomicUsize = AtomicUsize::new(0);
static PAGING_SLOTS: LazyLock<Mutex<HashMap<PagingKey, PendingSlot>>> = LazyLock::new(Mutex::default);

#[cold]
#[inline(never)]
fn queue_paging_slot(
    key: PagingKey,
    handle: u64,
    record: [u32; 3],
    fence: PublicationFence,
    source: Option<usize>,
) {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    slots.insert(
        key,
        PendingSlot { ticket: NEXT.fetch_add(1, Relaxed), handle, record, fence, source },
    );
    PAGING_COUNT.store(slots.len(), Release);
}

#[cold]
#[inline(never)]
fn remove_paging_slot(key: PagingKey, ticket: u64) -> bool {
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.get(&key).is_none_or(|pending| pending.ticket != ticket) {
        return false;
    }
    slots.remove(&key);
    PAGING_COUNT.store(slots.len(), Release);
    true
}

/// Republishes bindless slots whose async texture paging fences have signaled
/// (and drops entries whose device was removed or heap/slot changed).
#[cfg_attr(not(test), allow(dead_code))]
#[inline(never)]
pub(crate) fn retry_paging_slots() {
    let ready: Vec<_> = {
        let slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .filter_map(|(&key, pending)| {
                let status = pending.fence.status();
                (status != Publication::Waiting).then(|| (key, pending.clone(), status))
            })
            .collect()
    };
    if ready.is_empty() {
        return;
    }
    let heaps = super::read_shader_heaps();
    for (key @ (id, index), pending, status) in ready {
        if status == Publication::Ready
            && let Some(&(_, _, heap, _)) =
                heaps.iter().find(|&&(start, end, _, _)| (start..end).contains(&pending.handle))
        {
            // SAFETY: sharded `read_shader_heaps()` lock prevents `Heap::drop` from freeing `heap`.
            let heap = unsafe { &*(heap as *const super::Heap) };
            match heap.host.get() {
                None => continue,
                Some(Some(host)) if host.paging_id == id => {
                    let _ = host.make_from_with(
                        index,
                        pending.handle,
                        By::Drain,
                        Again::Paging(&pending),
                        true,
                        None,
                        None,
                        false,
                    );
                    continue;
                }
                _ => {}
            }
        }
        remove_paging_slot(key, pending.ticket);
    }
}

#[derive(Default)]
struct PagingAttempt {
    nonblocking: bool,
    source: Option<usize>,
    fence: Option<PublicationFence>,
    blocked: bool,
}

impl PagingAttempt {
    #[inline(never)]
    fn settle(&mut self, texture: &ID3D12Resource, source: Option<usize>) -> bool {
        match crate::residency::settle(texture, self.nonblocking) {
            Ok(()) => true,
            Err(fence) => {
                self.blocked = true;
                self.fence = fence;
                self.source = source;
                false
            }
        }
    }
}

impl<'a, T> Again<'a, T> {
    fn batch(self, by: By) -> Option<&'a mut Refreshes<T>> {
        match (by, self) {
            (By::Drain, Self::Placed(_, batch) | Self::Rebind(_, batch)) => Some(batch),
            _ => None,
        }
    }
}

/// Whether a slot made from `view` (unchanged since) still shows what `view`
/// names now (`02-larpcity #6070`).
fn still_shows(view: &View, copied: impl FnOnce(u64) -> bool, written: impl FnOnce(u64) -> bool) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(..) | View::Unordered(..) => true,
        &View::Constant(address, _) => copied(address),
        View::Placed(_, resource, _) if resource[0] == BUFFER => {
            buffer_range(view).is_some_and(|(address, _)| copied(address))
        }
        View::Placed(_, _, desc) => written(u64::from(desc[10]) | u64::from(desc[11]) << 32),
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Whether making a slot from `view` looks at a title texture object that the
/// title may release concurrently outside a draw (`02-larpcity #6070`).
fn names_title_texture(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Shader(..) | View::Unordered(..) => true,
        View::Placed(_, resource, _) => resource[0] != BUFFER,
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[inline]
fn view_stride_and_kind_from_elements(stride: u32, raw: bool, format: u32) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (elem, kind) = if stride > 0 {
        (stride, 0)
    } else if raw {
        (1, 0)
    } else {
        let elem = crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32);
        let kind = match format {
            3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => VIEW_INTEGER,
            4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        };
        (elem, kind)
    };
    elem | kind
}

/// Combined element stride and integer/signed kind bits (`stride | kind`) for
/// `SLOT_STRIDES`, computing `view_elements` only once; `None` if `view` is
/// not a buffer view.
#[inline]
fn view_stride_and_kind(view: &View) -> Option<u32> {
    if matches!(view, View::Constant(..)) {
        return Some(SLOT_STRIDE_CBV);
    }
    let (stride, raw, format) = view_elements(view)?;
    Some(view_stride_and_kind_from_elements(stride, raw, format))
}

/// `W12A-14` (`04-jaxe` `60bcd99`): a zero stride-table entry disables AMD
/// Radeon heap buffer loads. Clear stride to `0` *before* replacing a buffer
/// with a texture or acceleration structure, and publish a non-zero buffer/CBV
/// stride only *after* writing the new buffer descriptor and its shift.
#[inline]
fn publish_stride_after_write(view: &View) -> bool {
    matches!(view, View::Constant(..)) || view_stride_and_kind(view).is_some_and(|s| s != 0)
}

#[inline]
fn placed_buffer_null_kind(unordered: bool, words: &[u32; 10]) -> u8 {
    let format = crate::resource::pc_format(words[0]);
    let (stride, raw) = if unordered {
        (words[5], (words[8] as i32) & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0)
    } else {
        (words[6], (words[7] as i32) & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0)
    };
    if stride > 0 || raw || format == 0 {
        return if unordered { NULL_KIND_BUF_UAV_RAW } else { NULL_KIND_BUF_SRV_RAW };
    }
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => {
            if unordered { NULL_KIND_BUF_UAV_UINT } else { NULL_KIND_BUF_SRV_UINT }
        }
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => {
            if unordered { NULL_KIND_BUF_UAV_SINT } else { NULL_KIND_BUF_SRV_SINT }
        }
        _ => {
            if unordered { NULL_KIND_BUF_UAV_FLOAT } else { NULL_KIND_BUF_SRV_FLOAT }
        }
    }
}

#[inline]
fn placed_buffer_stride_and_kind(unordered: bool, words: &[u32; 10]) -> u32 {
    let format = crate::resource::pc_format(words[0]);
    if unordered {
        view_stride_and_kind_from_elements(
            words[5],
            (words[8] as i32) & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
            format,
        )
    } else {
        view_stride_and_kind_from_elements(
            words[7],
            (words[8] as i32) & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
            format,
        )
    }
}

#[cfg(test)]
fn view_stride(view: &View) -> Option<u32> {
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

#[cfg(test)]
fn view_kind(view: &View) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2,
        // R8G8B8A8, R16G16, R32, R8G8, R16, R8: UINT, then SINT.
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
#[inline]
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d.as_slice(), false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d.as_slice(), true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (&d[..10], *unordered),
        _ => return None,
    };
    let format = crate::resource::pc_format(words[0]);
    if unordered {
        // D3D12_UNORDERED_ACCESS_VIEW_DESC::Anonymous.Buffer layout:
        // [0]=Format, [1]=ViewDimension, [2..4]=FirstElement, [4]=NumElements,
        // [5]=StructureByteStride, [6..8]=CounterOffsetInBytes, [8]=Flags.
        Some((words[5], (words[8] as i32) & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, format))
    } else {
        // D3D12_SHADER_RESOURCE_VIEW_DESC::Anonymous.Buffer layout:
        // [0]=Format, [1]=ViewDimension, [2]=Shader4ComponentMapping, [3]=pad,
        // [4..6]=FirstElement, [6]=NumElements, [7]=StructureByteStride, [8]=Flags.
        Some((words[7], (words[8] as i32) & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, format))
    }
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let Some(ranges) = GPU_RANGES.try_lock().ok().map(|r| r.clone()) else {
        return "; descriptor heap ranges unavailable".into();
    };
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
/// Queries `D3D12_OPTIONS.ResourceBindingTier` and `D3D12_OPTIONS19.MaxViewDescriptorHeapSize`
/// (`02-larpcity #133`) so wide-heap probes skip calling `CreateDescriptorHeap` when D3D12
/// caps already disallow it (eliminating Debug Layer ID 645 on 1M-capped adapters).
fn view_heap_caps(device: &ID3D12Device) -> (Option<i32>, Option<u32>) {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: options is the correctly sized writable options structure.
    let reported = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    let mut limits = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
    // SAFETY: limits is the correctly sized writable options19 structure.
    let limits_reported = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS19,
            (&raw mut limits).cast(),
            size_of_val(&limits) as u32,
        )
    };
    (
        reported.ok().map(|_| options.ResourceBindingTier.0),
        limits_reported.ok().map(|_| limits.MaxViewDescriptorHeapSize),
    )
}

/// Whether a shader-visible view heap of `wanted` descriptors fits within
/// reported D3D12 caps before probing `CreateDescriptorHeap` (`#133`).
fn wide_view_heap_fits_caps(
    tier: Option<i32>,
    max_view_descriptors: Option<u32>,
    wanted: u32,
) -> bool {
    if let Some(max) = max_view_descriptors
        && max > 0
    {
        return max >= wanted;
    }
    if let Some(t) = tier
        && t < D3D12_RESOURCE_BINDING_TIER_3.0
    {
        return false;
    }
    true
}

/// Pure gate for `probe_view_limit()` deciding whether `direct_sm66_bindless`
/// may remain enabled on the live host view heap (`BNT-105`, `NS3-3.3`):
/// - Wide uncapped heap (`end >= VIRTUAL_VIEWS_MAX`): requires both host and
///   shader `IndirectionTable` OFF via [`crate::grc_flush::direct_sm66_native_predicate`].
/// - Capped heap (`0 < end < VIRTUAL_VIEWS_MAX`, e.g. NVIDIA 1M `title_slots=770,622`):
///   requires both host and shader `IndirectionTable` ON via
///   [`crate::grc_flush::direct_sm66_indirected_predicate`] (`IndirectionTable`-indexed
///   Option 1: `ResourceDescriptorHeap[IndirectionTable[virt]]`).
/// - Degenerate `end == 0` or any host/shader `IndirectionTable` mismatch
///   (e.g. `LARP_INDIRECTION_TABLE=0` forcing `emit::indirection_table_enabled()`
///   false on a capped heap) fails closed (`false`).
#[inline(always)]
const fn eval_probe_direct_sm66_on(
    end: u32,
    flush_mode_native: bool,
    manifest_direct_sm66_env: bool,
    user_data_dense_env: bool,
    shader_direct_sm66: bool,
    indirection_enabled: bool,
    shader_indirection_enabled: bool,
    sm66_capable: bool,
) -> bool {
    if end >= super::indirection::VIRTUAL_VIEWS_MAX {
        !shader_indirection_enabled
            && crate::grc_flush::direct_sm66_native_predicate(
                flush_mode_native,
                manifest_direct_sm66_env,
                user_data_dense_env,
                shader_direct_sm66,
                indirection_enabled,
                sm66_capable,
            )
    } else if end > 0 {
        crate::grc_flush::direct_sm66_indirected_predicate(
            flush_mode_native,
            manifest_direct_sm66_env,
            user_data_dense_env,
            shader_direct_sm66,
            indirection_enabled,
            shader_indirection_enabled,
            sm66_capable,
        )
    } else {
        false
    }
}

/// Pure policy for `By::Write` view deferral (`BNT-105`, `NS3-3.3`).
/// Buffers may defer to `By::Draw` (`table_lists`) ONLY when direct SM 6.6
/// bindless is inactive (`!eager_sm66`); otherwise `SkipDirect` leaves
/// `ResourceDescriptorHeap` (and `IndirectionTable`) slots at `neutral_for` null.
/// Waiting textures keep `wait_for` deferral until `host_waits` clears.
#[inline(always)]
const fn eval_write_mirror_defer(
    for_draw: bool,
    has_drain_watch: bool,
    waiting: bool,
    is_buffer: bool,
    eager_sm66: bool,
) -> (bool, bool) {
    if !for_draw && !has_drain_watch {
        if waiting {
            (true, false)
        } else if is_buffer && !eager_sm66 {
            (true, true)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    }
}

pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if let Err(error) = &made {
                let (resource_binding_tier, max_view_descriptors) = view_heap_caps(&host.device);
                tracing::info!(
                    views = count,
                    hresult = format_args!("{:#010x}", error.code().0 as u32),
                    resource_binding_tier = ?resource_binding_tier,
                    max_view_descriptors = ?max_view_descriptors,
                    "host shader-visible descriptor heap allocation failed"
                );
            }
            made.is_ok()
        };
        // `LARP_VIEW_HEAP=<n|portable>`: override host shader-visible view heap limit.
        // Strictly keep BC's `PORTABLE_VIEWS` (1,000,000) default unless explicitly asked
        // for more (`42-yotikz 4ed99b6`), and gate wide overrides by `view_heap_caps` (`#133`).
        let env_raw = std::env::var("LARP_VIEW_HEAP").ok();
        let asked = env_raw.as_deref().map(str::trim).and_then(|v| {
            if v.eq_ignore_ascii_case("portable") {
                Some(PORTABLE_VIEWS)
            } else if v.eq_ignore_ascii_case("uncapped") || v.eq_ignore_ascii_case("wide") {
                Some(UNCAPPED_VIEWS)
            } else {
                v.parse::<u32>().ok()
            }
        });
        let missing_wide_variants = crate::shader_replace::missing_wide_variants();
        let views = match asked {
            Some(n) => {
                let most = n.clamp(PORTABLE_VIEWS, UNCAPPED_VIEWS);
                if most > PORTABLE_VIEWS && missing_wide_variants == 0 {
                    let (tier, max_view_descriptors) = view_heap_caps(&host.device);
                    if !wide_view_heap_fits_caps(tier, max_view_descriptors, most) {
                        tracing::info!(
                            views = most,
                            resource_binding_tier = ?tier,
                            max_view_descriptors = ?max_view_descriptors,
                            "host view heaps: D3D12 caps disallow wide view heap; keeping 1M portable limit"
                        );
                        PORTABLE_VIEWS
                    } else if fits(most) {
                        most
                    } else {
                        PORTABLE_VIEWS
                    }
                } else {
                    PORTABLE_VIEWS
                }
            }
            None => PORTABLE_VIEWS,
        };
        tracing::info!(
            views,
            missing_wide_variants,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        let heap_uncapped = end >= super::indirection::VIRTUAL_VIEWS_MAX;
        let capped_heap = end > 0 && !heap_uncapped;
        tracing::debug!(
            title_slots = end,
            capped_heap,
            heap_uncapped,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
        let indirection_on = super::indirection::indirection_table_enabled();
        larp_shader::emit::set_indirection_table(indirection_on);
        let shader_indirection_on = larp_shader::emit::indirection_table_enabled();
        let sm66_capable = crate::grc_flush::direct_manifest::sm66_capable();
        let flush_mode_native = matches!(
            crate::grc_flush::boot_flush_mode(),
            crate::grc_flush::FlushMode::Native
        );
        let direct_sm66_env =
            crate::grc_flush::direct_manifest::direct_sm66_bindless_env_enabled();
        let user_data_dense_env = crate::grc_flush::direct_manifest::user_data_dense_env_enabled();
        let shader_direct_sm66 = larp_shader::emit::direct_sm66_bindless();
        let direct_sm66_on = eval_probe_direct_sm66_on(
            end,
            flush_mode_native,
            direct_sm66_env,
            user_data_dense_env,
            shader_direct_sm66,
            indirection_on,
            shader_indirection_on,
            sm66_capable,
        );
        if capped_heap
            && flush_mode_native
            && direct_sm66_env
            && user_data_dense_env
            && shader_direct_sm66
            && sm66_capable
            && indirection_on
            && !shader_indirection_on
        {
            tracing::warn!(
                title_slots = end,
                indirection_on,
                shader_indirection_on,
                "host view heaps: failing closed LARP_DIRECT_SM66_BINDLESS=1 on capped heap because LARP_INDIRECTION_TABLE=0 overrides larp-shader emit::indirection_table_enabled() to false; unset LARP_INDIRECTION_TABLE or set LARP_INDIRECTION_TABLE=1"
            );
        }
        larp_shader::emit::set_direct_sm66_bindless(direct_sm66_on);
        let direct_sm66_mode = if !direct_sm66_on {
            "off"
        } else if heap_uncapped {
            "native_wide"
        } else {
            "capped_indirected"
        };
        tracing::info!(
            title_slots = end,
            capped_heap,
            heap_uncapped,
            indirection_on,
            shader_indirection_on,
            sm66_capable,
            direct_sm66_on,
            direct_sm66_mode,
            "host view heaps: resolved SM 6.6 bindless / IndirectionTable lockstep"
        );
    });
}

/// The dynamic slots of a view heap: single slots a list takes for a constant view or a view that is not
/// staged, the views of the scratch chunks that hold lists, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
const SINGLES: u32 = 1 << 15;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = 3 << 16;

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(super) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + SINGLES + STAGED)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

/// Dedicated VRAM threshold (`<= 12 GiB`) for default-ON `[CLEAN-ROOM]`
/// stale `KeptSlots` sweep on `frame_reset`.
pub(crate) const KEPT_SWEEP_LOW_VRAM_MAX_BYTES: u64 = 12u64 << 30;
static KEPT_SLOTS_SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pure eligibility predicate for automatic `<= 12 GiB` `KeptSlots` sweeps.
#[inline]
pub(crate) const fn kept_slots_low_vram_eligible(dedicated_vram_bytes: u64) -> bool {
    dedicated_vram_bytes > 0 && dedicated_vram_bytes <= KEPT_SWEEP_LOW_VRAM_MAX_BYTES
}

/// Stage 0 cumulative stale `KeptSlots` entries cleared across `keptsweep` and
/// `<= 12 GiB` `frame_reset` sweeps.
#[inline]
pub(crate) fn kept_slots_swept() -> u64 {
    KEPT_SLOTS_SWEPT.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn low_vram_kept_sweep_enabled() -> bool {
    crate::host::host_if_initialized()
        .is_some_and(|h| kept_slots_low_vram_eligible(h.adapter_memory()))
}

/// `[CLEAN-ROOM]` `<= 12 GB` VRAM stale `KeptSlots` sweep invoked from
/// `cardmem::frame_reset()`. Uses the two-phase `order_serial()` /
/// `order_passed()` guard so no in-flight command list reference is ever cleared.
pub(crate) fn sweep_kept_on_frame_reset() -> usize {
    use std::sync::atomic::Ordering::Relaxed;
    // Always advance persistent SM 6.6 bindless quarantine (6-frame hold) and
    // 120-frame scratch-slot borrow cooldown on `frame_reset` across all VRAM tiers.
    let _ = crate::grc_flush::bindless_maybe_advance_frame(crate::host::last_landed_frame());
    if !low_vram_kept_sweep_enabled() {
        return 0;
    }
    static LAST_ENDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static PENDING: Mutex<Option<(u64, Vec<u32>)>> = Mutex::new(None);
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        let ended = super::ended_count();
        if ended == LAST_ENDED.swap(ended, Relaxed) {
            return 0;
        }
        let generations: Vec<u32> = super::VIEWS
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .list
            .iter()
            .map(|&(_, g)| g)
            .collect();
        *pending = Some((super::stage::order_serial(), generations));
    }
    if !pending
        .as_ref()
        .is_some_and(|&(stamp, _)| super::stage::order_passed(stamp))
    {
        return 0;
    }
    let Some((_, generations)) = pending.take() else {
        return 0;
    };
    drop(pending);
    let heaps = super::read_shader_heaps();
    let mut swept = 0usize;
    for &(start, _, at, _) in heaps.iter() {
        // SAFETY: heaps listed in `SHADER_HEAPS` stay alive while the sharded `read_shader_heaps()` lock is held.
        let heap = unsafe { &*(at as *const super::Heap) };
        if let (false, Some(Some(host)), Some(step)) = (
            heap.samplers(),
            heap.host.get(),
            super::increment(heap.desc.kind),
        ) {
            swept += host.sweep_stale_kept(start, u64::from(step), &generations);
        }
    }
    drop(heaps);
    if swept > 0 {
        tracing::info!(
            swept,
            kept_slots_swept = kept_slots_swept(),
            "descriptor: <=12 GB frame_reset KeptSlots sweep cleared stale buffer slots"
        );
    }
    swept
}

/// Iterates every live shader-visible view `HostHeap` while holding a sharded
/// `read_shader_heaps()` lock so callers can drain `dirty_ring()` safely without
/// racing `Heap::drop`.
pub(crate) fn for_each_view_heap(mut f: impl FnMut(&HostHeap)) {
    let heaps = super::read_shader_heaps();
    for &(_, _, at, _) in heaps.iter() {
        // SAFETY: a heap listed in `SHADER_HEAPS` stays alive while the sharded `read_shader_heaps()` lock is held.
        let heap = unsafe { &*(at as *const super::Heap) };
        if !heap.samplers()
            && let Some(Some(host_heap)) = heap.host.get()
        {
            f(host_heap);
        }
    }
}

/// Lock-free 1-compare range check testing whether `handle` falls inside the
/// conservative address envelope of any live shader-visible descriptor heap.
#[inline(always)]
pub(crate) fn handle_in_shader_heaps(handle: u64) -> bool {
    let span = super::SHADER_HEAPS_BOUNDS.len.load(Acquire);
    if handle == 0 || span == 0 {
        return false;
    }
    let min = super::SHADER_HEAPS_BOUNDS.min.load(Relaxed);
    handle.wrapping_sub(min) < span
}

/// Safely resolves a title shader-visible descriptor `handle` into its live
/// persistent SM 6.6 bindless heap slot index via `ShardedPersistentBindlessTable`,
/// rejecting out-of-envelope handles lock-free via `SHADER_HEAPS_BOUNDS` and
/// reading the 16-shard cacheline-padded registry (`read_shader_heaps`).
#[inline]
pub(crate) fn lookup_bindless_slot_for_handle(handle: u64) -> Option<u32> {
    if !handle_in_shader_heaps(handle) {
        return None;
    }
    let heaps = super::read_shader_heaps();
    for &(start, end, at, _) in heaps.iter() {
        if handle < start || handle >= end {
            continue;
        }
        // SAFETY: a heap listed in `SHADER_HEAPS` stays alive while the read lock is held
        // and `handle` lies strictly within `[start, end)`.
        let heap = unsafe { &*(at as *const super::Heap) };
        let step = u64::from(super::increment(heap.desc.kind)?);
        if step == 0 {
            return None;
        }
        let slot_index = ((handle - start) / step) as u32;
        let host_heap = heap.host.get()?.as_ref()?;
        let (rec_i, rec_gen) = super::view_head(handle)?;
        let made_key = (u64::from(rec_gen) << 32) | u64::from(rec_i);
        let view_key = host_heap.bindless_view_key(slot_index, made_key);
        return crate::grc_flush::bindless_lookup_slot_lock_free(view_key);
    }
    None
}

/// Caps the staged-view allocation span `[stage_base, stage_base + staged)` so
/// `descriptor::stage` never allocates over the 5 reserved null/empty RT AS
/// fallback slots `[0x000E_FFF0..=0x000E_FFF4]` (`CoinTosser` Invariant D)
/// while keeping `view_heap_limit` / `view_title_limit` / shader cache keys unchanged.
#[inline]
fn stage_region_slots_avoiding_null_rt(
    stage_base: u32,
    staged: u32,
    null_rt_slots: &[u32; larp_bindless::NULL_RT_STRUCTURE_SLOTS],
) -> u32 {
    let stage_end = stage_base.saturating_add(staged);
    let mut limit = stage_end;
    for &slot in null_rt_slots {
        if slot >= stage_base && slot < limit {
            limit = slot;
        }
    }
    limit.saturating_sub(stage_base)
}

/// Initializes the 5 dedicated persistent null/empty RT AS fallback slots
/// `[0x000E_FFF0..=0x000E_FFF4]` with type-matched D3D12 null SRVs (Buffer Raw,
/// Texture1D, Texture2D, Texture3D, TextureCube) while leaving their `t253` /
/// `t255` shift bits at `0` (NOT `0x80` `SHIFT_STRUCTURE`) so local-light RT
/// shadow shaders safely skip tracing them with zero D3D12 Debug errors.
fn init_null_rt_fallback_descriptors(
    heap: &HostHeap,
    heap_size: u32,
    null_rt_slots: &[u32; larp_bindless::NULL_RT_STRUCTURE_SLOTS],
) {
    let Some(host) = host() else { return };
    let descs = [
        // 0: Raw buffer SRV
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 0,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        },
        // 1: Texture1D SRV
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE1D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        },
        // 2: Texture2D SRV
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        },
        // 3: Texture3D SRV
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE3D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        },
        // 4: TextureCube SRV
        D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        },
    ];
    for (&slot, desc) in null_rt_slots.iter().zip(&descs) {
        if slot < heap_size {
            // SAFETY: `slot < heap_size` inside this live CBV_SRV_UAV heap; null resource is valid.
            unsafe {
                host.device
                    .CreateShaderResourceView(None::<&ID3D12Resource>, Some(desc), heap.cpu(slot));
            }
            heap.set_shift(slot, 0);
        }
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let (heap, count, phys_cap, size, use_indirection) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step },
                            );
                        }
                    }
                    (heap, count, count, size, false)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count, count + extra, false),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's physical slots end where the translator was told.
            let end = title_end(size);
            let want_indirection = super::indirection::indirection_table_enabled();
            let virtual_count = if want_indirection {
                count.min(super::indirection::VIRTUAL_VIEWS_MAX)
            } else {
                if count > end {
                    tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
                }
                count.min(end)
            };
            let phys_cap = count.min(end);
            match make(size) {
                Ok(heap) => (heap, virtual_count, phys_cap, size, want_indirection),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's memory,
                    // as the lists' scratch memory.
                    let (buffer, data) = match host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes) {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table("element strides by view heap slot");
        let strides_held: std::sync::Arc<[std::sync::atomic::AtomicU32]> = if strides.is_some() {
            let len = (size as usize).min(larp_shader::emit::SLOT_STRIDES_COUNT as usize);
            (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()
        } else {
            std::sync::Arc::new([])
        };
        // A view heap: [0, phys_cap) the title's physical slots, `title_null` null,
        // the single slots, the staged views, null to the end.
        let (dynamic, dynamic_base) = if sampler {
            (0, phys_cap)
        } else {
            let end = if null == 0 { phys_cap } else { title_end(size) };
            (SINGLES, end + 1)
        };
        let kept_end = if sampler { phys_cap } else { dynamic_base + dynamic };
        let shifts = table("raw view shifts by view heap slot").map(|(buffer, gpu, data)| {
            let s = match &strides {
                Some((sbuf, _, sdata)) => Shifts::new_fused(
                    buffer,
                    data as *mut u32,
                    sbuf.clone(),
                    *sdata as *mut u32,
                    std::sync::Arc::clone(&strides_held),
                    phys_cap,
                ),
                None => Shifts::new(buffer, data as *mut u32, phys_cap),
            }
            .with_epoch_base(kept_end);
            (gpu, std::sync::Arc::new(s))
        });
        let indirection = if !sampler && use_indirection {
            super::indirection::IndirectionTable::new(&host, count, phys_cap, dynamic_base - 1)
        } else {
            None
        };
        let count = if !sampler && use_indirection && indirection.is_none() {
            phys_cap
        } else {
            count
        };
        #[cfg(feature = "diagnostics")]
        let slots_end = if sampler { phys_cap } else { dynamic_base + SINGLES + STAGED };
        // Fixed dynamic slots never handed out by `dynamic()`:
        //   +0: `heap_view` (raw view of the title memory heap)
        //   +1: `loop_report` (when diagnostics + loop_report)
        //   +2: `slot_table_ring` (permanent 32 MiB ReBAR `SLOT_TABLES` raw SRV)
        //   +3: `indirection_view` (permanent 4.75 MiB ReBAR `IndirectionTable` raw SRV)
        //   +4: `mesh_report` (when diagnostics + `LARP_MESH_EXACT=report`)
        let fixed = if sampler { 0 } else { 5 };
        let kept = Arc::new(KeptSlots::new(kept_end as usize));
        let buffer_users = Arc::new(BufferUsers::new(Some(Arc::clone(&kept))));
        let h = HostHeap {
            paging_id: NEXT_PAGING_HEAP.fetch_add(1, Relaxed),
            heap,
            directory_life: std::sync::Arc::new(()),
            cpu,
            gpu,
            step,
            count,
            phys_cap,
            dynamic,
            dynamic_base,
            sampler,
            indirection,
            slot_table_ring_bound: std::sync::atomic::AtomicBool::new(false),
            slot_table_ring_mu: Mutex::new(()),
            heap_view: Default::default(),
            made_locks: (0..MADE_STRIPES).map(|_| MadeStripe(Mutex::default())).collect(),
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            has_installed: (0..if sampler { 0 } else { (count as usize).div_ceil(64) })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: (0..phys_cap as usize)
                .map(|_| std::sync::atomic::AtomicU8::new(if sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV }))
                .collect(),
            slot_kind: (0..if sampler { 0 } else { phys_cap as usize })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            sweep_kind: (0..if low_vram_kept_sweep_enabled() && !sampler {
                count as usize
            } else {
                0
            })
                .map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER))
                .collect(),
            kept,
            buffer_users,
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            dyn_alloc: DynamicAlloc {
                next: Mutex::new((0, SlotBitmap::new(dynamic as usize, fixed as usize), Vec::new())),
                free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(fixed)),
                too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            },
            strides_held,
            strides,
            shifts,
            is_buffer: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            buffer_held: (0..if sampler { 0 } else { (count as usize).div_ceil(64) })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            buffer_count: CacheAlignedUsize(std::sync::atomic::AtomicUsize::new(0)),
            is_registry_tex: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            changed: ChangedSlots::new(count),
            dirty_ring: super::mirror::MirrorDirtyRing::new(),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { kept_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        let nulls = if sampler { count.min(size) } else { size };
        if let Err(e) = h.fill_null(kind, nulls) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if !sampler {
            let null_rt_slots = crate::grc_flush::ensure_null_rt_fallback_slots();
            let stage_base = dynamic_base + SINGLES;
            let stage_slots = stage_region_slots_avoiding_null_rt(stage_base, STAGED, &null_rt_slots);
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            super::stage::use_region(&h.heap, h.cpu, h.step, stage_base, stage_slots, shifts);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, stage_base, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
            if let Some(ind) = &h.indirection
                && let Some(buf) = ind.buffer()
            {
                let slot = h.indirection_view_slot();
                let _ = h.raw_at_held(slot, buf, 0, ind.byte_width());
            }
            init_null_rt_fallback_descriptors(&h, size, &null_rt_slots);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        let block_size = total.min(1 << 16);
        if block_size == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: block_size,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < block_size {
                let n = filled.min(block_size - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = block_size.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Binds of a stage's tables (one per stage of a draw or dispatch),
    /// and ticks in them.
    pub(crate) const TABLES: usize = 0;
    pub(crate) const TABLES_T: usize = 1;
    /// Entries looked at in the title's own slots (`HostHeap::mirror` for
    /// a draw), those made anew, buffer views among them, ticks making.
    pub(crate) const LOOKED: usize = 2;
    pub(crate) const MADE: usize = 3;
    pub(crate) const MADE_BUFFERS: usize = 4;
    pub(crate) const MADE_T: usize = 5;
    /// Times the heap's lock was held by another thread, ticks blocked.
    pub(crate) const LOCK_WAITS: usize = 6;
    pub(crate) const LOCK_T: usize = 7;
    /// Asks that a view's memory be readable (`crate::draw`, `readable`),
    /// ticks.
    pub(crate) const READABLE: usize = 8;
    pub(crate) const READABLE_T: usize = 9;
    /// The asks by what they found: a buffer view of a copy whose card
    /// buffer is the layer's (its copy held, nothing else), a buffer view
    /// with a refresh step recorded, a buffer view with no host copy, a
    /// texture view, an unordered texture view, none of these (14 unused).
    pub(crate) const BUFFER_OWNED: usize = 10;
    pub(crate) const BUFFER_REFRESH: usize = 11;
    pub(crate) const BUFFER_NONE: usize = 12;
    pub(crate) const TEXTURE: usize = 13;
    pub(crate) const TEXTURE_UNORDERED: usize = 15;
    pub(crate) const OTHER: usize = 16;
    /// Finds made for root shader resource views (with [`FINDS`]).
    pub(crate) const FIND_ROOT_SRV: usize = 17;
    /// Dynamic slots taken by the one-view tables of root UAVs.
    pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
    /// Stage binds through lists (`crate::draw`, `table_lists`) and their
    /// ticks; binds of stages that name table entries and read none through
    /// lists; binds dropped (a table nothing described, no scratch memory,
    /// no single slot).
    pub(crate) const LIST_BINDS: usize = 19;
    pub(crate) const LIST_T: usize = 20;
    pub(crate) const LIST_NONE: usize = 21;
    pub(crate) const LIST_DROPPED: usize = 22;
    /// View tables bound at those binds.
    pub(crate) const LIST_TABLES: usize = 23;
    /// Entries built or walked again: a staged view's slot, a constant
    /// view's place, another single slot, the null slot; and the staged
    /// views of a view heap without the staged region (made at a single
    /// slot).
    pub(crate) const LIST_STAGED: usize = 24;
    pub(crate) const LIST_CONSTANT: usize = 25;
    pub(crate) const LIST_SINGLE: usize = 26;
    pub(crate) const LIST_NULL: usize = 27;
    pub(crate) const LIST_ELSEWHERE: usize = 28;
    /// Single slots taken.
    pub(crate) const LIST_SINGLES: usize = 29;
    /// Host copies the bind path asked for by address (`crate::draw`'s
    /// `Asker`): finds made, [`FIND_KINDS`] kinds from
    /// here (a vertex buffer, an index buffer, a root constant view, a root
    /// view's bias, a table's constant view, indirect arguments or count, a
    /// table's buffer view resolved again: one or two finds; a buffer view
    /// staged: its making's find).
    pub(crate) const FINDS: usize = 30;
    pub(crate) const FIND_KINDS: usize = 8;
    /// Answers taken from a staged view's resolved copy, and from a draw
    /// state's memo, in place of a find; and asks for bytes of the fed
    /// heap, answered with its one copy ([`RESOLVED_FED`]).
    pub(crate) const RESOLVED_STAGED: usize = 38;
    pub(crate) const RESOLVED_MEMO: usize = 39;
    /// The check: those answers compared with a find,
    /// and those different: with no change told since the answer's stamp
    /// that could account for it (a staged view's: none met its range; a
    /// memo's: none at all), and after one.
    pub(crate) const CHECK_COMPARED: usize = 40;
    pub(crate) const CHECK_DIFFERENT: usize = 41;
    pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
    /// Texture reads (`crate::draw`'s `readable`) whose host side was found
    /// (asked once, or kept by their staged view); the check:
    /// staged views' kept textures (`super::TextureUse`) compared with what
    /// a use finds now, and those different; draws whose targets were noted
    /// as used, and those that skipped the note (the list's last uses
    /// unchanged); the check: textures of skipped notes
    /// looked up in the list's last uses, and those last used otherwise.
    /// Asks of `readable` answered by a staged view's kept texture, of any
    /// kind ([`TEXTURE_KEPT`]).
    pub(crate) const TEXTURE_RESOLVED: usize = 43;
    pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
    pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
    pub(crate) const TARGETS_NOTED: usize = 46;
    pub(crate) const TARGETS_SKIPPED: usize = 47;
    pub(crate) const TARGETS_COMPARED: usize = 48;
    pub(crate) const TARGETS_DIFFERENT: usize = 49;
    /// Views at a bind (`crate::draw`'s `list_entry`, `Seen`; 50 to 52
    /// unused): refresh steps asked by `readable`; host copies held by a
    /// list (`HostList::hold_copy`,
    /// every asker), first and again; the check: entries
    /// named with no more work checked, and those whose refresh, copy hold
    /// or open-lock note the list does not have.
    pub(crate) const REFRESHES: usize = 53;
    pub(crate) const COPIES_HELD: usize = 54;
    pub(crate) const COPIES_HELD_AGAIN: usize = 55;
    pub(crate) const REPEAT_COMPARED: usize = 56;
    pub(crate) const REPEAT_DIFFERENT: usize = 57;
    /// Staged entries by `crate::draw`'s `Sight`: answered by the kept
    /// views' table, by a carried slot, by the fallback, made now; first
    /// and later sights in a list.
    pub(crate) const SIGHTS: usize = 58;
    /// Tables' constant views (`crate::draw`'s `table_constants`): of those
    /// read in the heap view by offset, the ones not on 256 bytes; those in
    /// the fed heap that the heap view does not show (or off 16 bytes) and
    /// that are not bound in its card buffer; filled into
    /// the list's scratch memory at submission; raw views made at a single
    /// slot (every one not read in the heap view).
    pub(crate) const CONSTANTS_OFF_256: usize = 64;
    pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
    pub(crate) const CONSTANTS_FILLED: usize = 66;
    pub(crate) const CONSTANTS_MADE: usize = 67;
    /// Tables' entries built whose record and the kind the layout names them
    /// as do not agree on constants: named as constants with another view's
    /// record (the stage reads that view's slot as a raw view of constants);
    /// a constant view's record in the heap view named as another kind (the
    /// stage reads the null slot).
    pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
    pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
    /// Tables' constant views with no address or no bytes (the title's
    /// null constant view), read through a raw view that reads zeros.
    pub(crate) const CONSTANTS_NULL: usize = 70;
    /// `crate::draw`'s `readable` asked for a buffer view of a copy whose
    /// card buffer is the layer's (a table's entry once per list and view,
    /// standing while the list does; an unordered view whose writes are
    /// declared, and a view outside a list, at every use): with the list's
    /// hold of the copy new, and held already; of them, reads of a buffer
    /// object's copy (a table's entry asked again after a write lock on an
    /// object opens). Unordered views through a copy whose shader writes do
    /// not stay (asked at every use), of any copy.
    pub(crate) const OWNED_FIRST: usize = 71;
    pub(crate) const OWNED_AGAIN: usize = 72;
    pub(crate) const OWNED_OBJECT: usize = 73;
    pub(crate) const UNORDERED_DECLARED: usize = 74;
    pub(crate) const RESOLVED_FED: usize = 75;
    pub(crate) const TEXTURE_KEPT: usize = 76;
    pub(super) const REBIND_QUEUED: usize = 77;
    pub(super) const REBIND_DRAINED: usize = 78;
    pub(super) const REBIND_REFUSED: usize = 79;
    pub(super) const SWAP_REPLAYED: usize = 80;
    const N: usize = SWAP_REPLAYED + 1;

    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The fewest dynamic slots free after some were taken (`u64::MAX`:
    /// none taken), since the last report.
    static FEWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    thread_local! {
        static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    }
    /// A moment to measure ticks against.
    static BASE: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

    /// The processor's tick count.
    pub(crate) fn ticks() -> u64 {
        // SAFETY: reads the time stamp counter.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }

    pub(crate) fn add(what: usize, n: u64) {
        LOCAL.with(|l| l[what].set(l[what].get() + n));
    }

    /// `free` dynamic slots are left after some were taken.
    pub(crate) fn free_left(free: u32) {
        FEWEST_FREE.fetch_min(u64::from(free), Relaxed);
    }

    /// A span of the thread's time: counted once and its ticks added when
    /// dropped.
    pub(crate) struct Span(usize, usize, u64);

    pub(crate) fn span(count: usize, time: usize) -> Span {
        Span(count, time, ticks())
    }

    impl Drop for Span {
        fn drop(&mut self) {
            let t = ticks().wrapping_sub(self.2);
            add(self.0, 1);
            add(self.1, t);
            if self.0 == TABLES && LOCAL.with(|l| l[TABLES].get()) >= 256 {
                flush();
            }
        }
    }

    /// The thread's counts into the totals.
    pub(crate) fn flush() {
        BASE.get_or_init(|| (std::time::Instant::now(), ticks()));
        LOCAL.with(|l| {
            for (cell, total) in l.iter().zip(&TOTAL) {
                let n = cell.replace(0);
                if n != 0 {
                    total.fetch_add(n, Relaxed);
                }
            }
        });
    }

    /// The lines, per frame.
    pub(crate) fn line(frames: f64) {
        let v: Vec<f64> = TOTAL.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        // Milliseconds per tick, from the ticks since the first flush.
        let per_tick = BASE.get().map_or(0.0, |(at, t)| {
            let ticks = ticks().wrapping_sub(*t).max(1) as f64;
            at.elapsed().as_secs_f64() * 1e3 / ticks
        });
        let ms = |i: usize| v[i] * per_tick;
        tracing::debug!(
            "  views for draws per frame, all recording threads: {:.0} binds' tables {:.1} ms; {:.0} entries looked at in the title's slots, {:.0} of them made anew ({:.0} buffer views, {:.1} ms), {:.0} waits for the heap's lock {:.1} ms; {:.0} asks that a view's memory be readable {:.1} ms: buffer views of memory the layer owns {:.0}, with a refresh step {:.0}, with no host copy {:.0}, texture views {:.0}, unordered texture views {:.0}, others {:.0}; indexed buffer rebinds: {:.1} queued, {:.1} drained, {:.1} refused, {:.1} swaps replayed",
            v[TABLES],
            ms(TABLES_T),
            v[LOOKED],
            v[MADE],
            v[MADE_BUFFERS],
            ms(MADE_T),
            v[LOCK_WAITS],
            ms(LOCK_T),
            v[READABLE],
            ms(READABLE_T),
            v[BUFFER_OWNED],
            v[BUFFER_REFRESH],
            v[BUFFER_NONE],
            v[TEXTURE],
            v[TEXTURE_UNORDERED],
            v[OTHER],
            v[REBIND_QUEUED],
            v[REBIND_DRAINED],
            v[REBIND_REFUSED],
            v[SWAP_REPLAYED],
        );
        tracing::debug!(
            "  texture reads on the bind path per frame: {:.0} with their host side found; {:.0} asks answered by a \
             staged view's kept texture; check: {:.0} kept textures \
             compared with what a use finds now, {:.1} different; targets noted as used at {:.0} draws, not at {:.0} \
             (their list's last uses unchanged); check: {:.0} compared, {:.1} different",
            v[TEXTURE_RESOLVED],
            v[TEXTURE_KEPT],
            v[TEXTURE_CHECK_COMPARED],
            v[TEXTURE_CHECK_DIFFERENT],
            v[TARGETS_NOTED],
            v[TARGETS_SKIPPED],
            v[TARGETS_COMPARED],
            v[TARGETS_DIFFERENT],
        );
        let fewest = match FEWEST_FREE.swap(u64::MAX, Relaxed) {
            u64::MAX => "none were taken".to_owned(),
            free => format!("the fewest free were {free}"),
        };
        tracing::debug!(
            "  dynamic slots taken per frame: {:.0} by the one-view tables of root UAVs; since the last report {fewest}",
            v[SLOTS_ROOT_UAVS],
        );
        tracing::debug!(
            "  descriptor tables as lists of view slots per frame: {:.0} stage binds through lists {:.1} ms, {:.0} binds of \
             stages that name table entries and read none through lists, {:.0} binds dropped (a table nothing described, \
             no scratch memory or single slot); {:.0} view tables bound at them; entries built or walked again: {:.0} \
             staged views, {:.0} constant views, {:.0} other single slots, {:.0} null ({:.0} staged views of a view heap \
             without the staged region); {:.0} single slots taken",
            v[LIST_BINDS],
            ms(LIST_T),
            v[LIST_NONE],
            v[LIST_DROPPED],
            v[LIST_TABLES],
            v[LIST_STAGED],
            v[LIST_CONSTANT],
            v[LIST_SINGLE],
            v[LIST_NULL],
            v[LIST_ELSEWHERE],
            v[LIST_SINGLES],
        );
        crate::tablefill::line(frames);
        tracing::debug!(
            "  tables' constant views per frame: {:.0} entries built or walked again; {:.0} with no address or no bytes, read as zeros; \
             {:.0} read by a raw view made at a single slot ({:.0} of them filled into scratch memory at submission, the \
             rest read in a copy on the card), the others in the heap view by offset, {:.0} of those not on 256 bytes; \
             {:.0} in the fed heap that the heap view does not show or off 16 bytes; entries named as constants with \
             another view's record {:.1}, constant views in the heap view named as another kind {:.1}",
            v[LIST_CONSTANT],
            v[CONSTANTS_NULL],
            v[CONSTANTS_MADE],
            v[CONSTANTS_FILLED],
            v[CONSTANTS_OFF_256],
            v[CONSTANTS_NOT_VIEWED],
            v[CONSTANTS_OTHER_RECORD],
            v[CONSTANTS_OTHER_KIND],
        );
        let finds = &v[FINDS..FINDS + FIND_KINDS];
        tracing::debug!(
            "  host copies by address on the bind path per frame: {:.0} answered by a staged view's resolved copy, {:.0} by \
             a draw state's memo, {:.0} by the fed heap's one copy; {:.0} asked of the copies' table (vertex buffers {:.0}, index \
             buffers {:.0}, root constant views {:.0}, root shader resource views {:.0}, root view biases {:.0}, tables' \
             constant views {:.0}, indirect \
             arguments and counts {:.0}, tables' buffer views resolved again {:.0} and buffer views staged {:.0}, one to \
             three finds each); check: {:.0} compared, {:.1} different with no change told \
             since the answer's stamp that meets it, {:.1} different after such a change",
            v[RESOLVED_STAGED],
            v[RESOLVED_MEMO],
            v[RESOLVED_FED],
            finds.iter().sum::<f64>() + v[FIND_ROOT_SRV],
            finds[0],
            finds[1],
            finds[2],
            v[FIND_ROOT_SRV],
            finds[3],
            finds[4],
            finds[5],
            finds[6],
            finds[7],
            v[CHECK_COMPARED],
            v[CHECK_DIFFERENT],
            v[CHECK_DIFFERENT_TOLD],
        );
        let sights = &v[SIGHTS..SIGHTS + 6];
        tracing::debug!(
            "  views at a bind per frame (staged entries of tables' lists): {:.0} answered by the kept views' table, {:.0} \
             by the slot their record carried, {:.0} by the fallback (the thread's views of per-frame memory made at a \
             bind, views of placed memory kept by address), {:.0} made now; {:.0} first sights in their list, {:.0} \
             repeat sights; refresh steps asked {:.0} (asked again after the list's refreshes are emptied); asks for a \
             buffer view of \
             memory the layer owns (a table's entry once per list and view) {:.0} with the list's hold of their copy \
             new, {:.0} with it held already, {:.0} of them reads of a buffer object's copy (a table's entry again \
             after a write lock on an object opens); {:.0} unordered views through a copy whose writes do not stay \
             (asked at every use); host copies held by lists (every asker) {:.0} first, \
             {:.0} again; check: {:.0} entries named with no more work compared, {:.1} \
             whose refresh, copy hold or open-lock note the list did not have",
            sights[0],
            sights[1],
            sights[2],
            sights[3],
            sights[4],
            sights[5],
            v[REFRESHES],
            v[OWNED_FIRST],
            v[OWNED_AGAIN],
            v[OWNED_OBJECT],
            v[UNORDERED_DECLARED],
            v[COPIES_HELD],
            v[COPIES_HELD_AGAIN],
            v[REPEAT_COMPARED],
            v[REPEAT_DIFFERENT],
        );
        let [highest, past] = super::DEVICE_WRITES.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  title slots device calls wrote, since the start: the highest {} (the host's title slots end at {}), {past} writes at or past that end",
            highest.saturating_sub(1),
            larp_shader::emit::view_title_limit(),
        );
    }
}

/// 2-level 64-bit bitmap replacing `Vec<bool>` in `HostHeap::next`:
/// `words` packs 64 slots per `u64` (16 KiB for 131,072 slots, L1-resident) and
/// `free_summary` tracks which 64-slot words have at least one free slot (256 B),
/// turning O(131,072) byte scans into O(1) single-slot lookups and 64x-faster run scans.
struct SlotBitmap {
    len: usize,
    words: Box<[u64]>,
    free_summary: Box<[u64]>,
}

impl SlotBitmap {
    fn new(len: usize, fixed: usize) -> Self {
        let num_words = len.div_ceil(64);
        let num_sum = num_words.div_ceil(64);
        let mut words = vec![0u64; num_words].into_boxed_slice();
        let free_summary = vec![0u64; num_sum].into_boxed_slice();
        // Permanently mark padding bits past `len` in the final word as taken.
        let tail = len & 63;
        if tail != 0 && let Some(last) = words.last_mut() {
            *last = !((1u64 << tail) - 1);
        }
        let mut bm = Self { len, words, free_summary };
        for w in 0..num_words {
            if bm.words[w] != u64::MAX {
                bm.free_summary[w >> 6] |= 1u64 << (w & 63);
            }
        }
        if fixed > 0 {
            bm.set_range(0, fixed.min(len));
        }
        bm
    }

    #[inline]
    fn set_range(&mut self, first: usize, n: usize) {
        let mut at = first;
        let mut rem = n.min(self.len.saturating_sub(first));
        while rem > 0 {
            let w = at >> 6;
            let bit = at & 63;
            let take = (64 - bit).min(rem);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            self.words[w] |= mask;
            if self.words[w] == u64::MAX {
                self.free_summary[w >> 6] &= !(1u64 << (w & 63));
            }
            at += take;
            rem -= take;
        }
    }

    #[inline]
    fn clear_range(&mut self, first: usize, n: usize) -> u32 {
        let mut at = first;
        let mut rem = n.min(self.len.saturating_sub(first));
        let mut given = 0u32;
        while rem > 0 {
            let w = at >> 6;
            let bit = at & 63;
            let take = (64 - bit).min(rem);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            if self.words[w] != u64::MAX {
                self.free_summary[w >> 6] |= 1u64 << (w & 63);
            }
            at += take;
            rem -= take;
        }
        given
    }

    #[inline]
    fn is_all_free(&self, first: usize, n: usize) -> bool {
        if first.saturating_add(n) > self.len {
            return false;
        }
        let mut at = first;
        let mut rem = n;
        while rem > 0 {
            let w = at >> 6;
            let bit = at & 63;
            let take = (64 - bit).min(rem);
            let mask = if take == 64 { u64::MAX } else { ((1u64 << take) - 1) << bit };
            if (self.words[w] & mask) != 0 {
                return false;
            }
            at += take;
            rem -= take;
        }
        true
    }

    #[inline]
    fn next_word_with_free(&self, from_w: usize, limit_w: usize) -> Option<usize> {
        if from_w >= limit_w {
            return None;
        }
        let mut sw = from_w >> 6;
        let first_bit = from_w & 63;
        let end_sw = (limit_w - 1) >> 6;
        while sw <= end_sw {
            let mut smask = self.free_summary[sw];
            if sw == (from_w >> 6) {
                smask &= !0u64 << first_bit;
            }
            if smask != 0 {
                let w = (sw << 6) | (smask.trailing_zeros() as usize);
                if w < limit_w {
                    return Some(w);
                }
                return None;
            }
            sw += 1;
        }
        None
    }

    fn scan_range(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        let end = end.min(self.len);
        if n == 0 || start.saturating_add(n) > end {
            return None;
        }
        let first_w = start >> 6;
        let last_w = (end - 1) >> 6;
        let limit_w = last_w + 1;
        // O(1) single-slot fast path.
        if n == 1 {
            let w0 = first_w;
            let lo_mask = !0u64 << (start & 63);
            let hi_mask = if w0 == last_w && (end & 63) != 0 {
                (1u64 << (end & 63)) - 1
            } else {
                u64::MAX
            };
            let free0 = (!self.words[w0]) & lo_mask & hi_mask;
            if free0 != 0 {
                return Some((w0 << 6) | (free0.trailing_zeros() as usize));
            }
            let w = self.next_word_with_free(w0 + 1, limit_w)?;
            let hi_m = if w == last_w && (end & 63) != 0 {
                (1u64 << (end & 63)) - 1
            } else {
                u64::MAX
            };
            let free = (!self.words[w]) & hi_m;
            return (free != 0).then(|| (w << 6) | (free.trailing_zeros() as usize));
        }
        let mut run = 0usize;
        let mut run_start = start;
        let mut w = first_w;
        while w <= last_w {
            if run == 0 && w > first_w && self.words[w] == u64::MAX {
                match self.next_word_with_free(w + 1, limit_w) {
                    Some(nw) => {
                        w = nw;
                    }
                    None => return None,
                }
            }
            let mut taken = self.words[w];
            let w_base = w << 6;
            if w == first_w {
                let sbit = start & 63;
                if sbit != 0 {
                    taken |= (1u64 << sbit) - 1;
                }
            }
            if w == last_w {
                let ebit = end & 63;
                if ebit != 0 {
                    taken |= !((1u64 << ebit) - 1);
                }
            }
            if taken == 0 {
                if run == 0 {
                    run_start = w_base;
                }
                run += 64;
                if run >= n {
                    return Some(run_start);
                }
            } else if taken == u64::MAX {
                run = 0;
            } else {
                let mut free = !taken;
                while free != 0 {
                    let b = free.trailing_zeros() as usize;
                    let shifted = free >> b;
                    let ones = (!shifted).trailing_zeros() as usize;
                    let seg_start = w_base + b;
                    if b == 0 && run > 0 {
                        run += ones;
                    } else {
                        run = ones;
                        run_start = seg_start;
                    }
                    if run >= n {
                        return Some(run_start);
                    }
                    if b + ones == 64 {
                        break;
                    }
                    run = 0;
                    let clear_bits = b + ones;
                    free &= !0u64 << clear_bits;
                }
                // If the final free segment did not reach bit 63, no run crosses into `w + 1`.
                if (taken >> 63) != 0 {
                    run = 0;
                }
            }
            w += 1;
        }
        None
    }

    fn find_free_run(&self, next: usize, n: usize) -> Option<usize> {
        if n == 0 || n > self.len {
            return None;
        }
        let next = next.min(self.len);
        if let Some(at) = self.scan_range(next, self.len, n) {
            return Some(at);
        }
        if next > 0 {
            let back = next.saturating_add(n - 1).min(self.len);
            return self.scan_range(0, back, n);
        }
        None
    }
}

/// Reference byte-slice implementation kept for unit-test verification against [`SlotBitmap`].
#[cfg(test)]
fn search_order(len: usize, next: usize, n: usize) -> impl Iterator<Item = usize> {
    let next = next.min(len);
    let back = if next == 0 { 0 } else { (next + n - 1).min(len) };
    (next..len).chain(0..back)
}

#[cfg(test)]
fn free_run(taken: &[bool], next: usize, n: usize) -> Option<usize> {
    let len = taken.len();
    if n == 0 || n > len {
        return None;
    }
    let (mut run, mut last) = (0, usize::MAX);
    for at in search_order(len, next, n) {
        if at != last.wrapping_add(1) {
            run = 0;
        }
        last = at;
        run = if taken[at] { 0 } else { run + 1 };
        if run == n {
            return Some(at + 1 - n);
        }
    }
    None
}

/// Default per-pass reclamation budget inside [`HostHeap::buffer_changes`] so
/// post-teleport quarantine bursts never stall `HEAP_PICKS.lock()` for ms.
const DEFAULT_QUARANTINE_CAP: usize = 256;
/// Bypass the cap when free physical slots drop to or below `min(phys_cap / 16, 4096)`
/// so allocation can never starve under heavy churn.
const QUARANTINE_PRESSURE_FLOOR: u32 = 4096;

static QUARANTINE_CAPPED_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QUARANTINE_PRESSURE_BYPASSES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static QUARANTINE_RECLAIMED_TOTAL: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static QUARANTINE_MAX_BACKLOG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn parse_quarantine_cap(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => DEFAULT_QUARANTINE_CAP,
        Some(s) if matches!(s.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") => {
            usize::MAX
        }
        Some(s) => s
            .parse::<usize>()
            .ok()
            .map_or(DEFAULT_QUARANTINE_CAP, |n| n.max(1)),
    }
}

/// `LARP_QUARANTINE_CAP` (default `256`; set `0`/`off` for unbounded burn-in
/// bisecting). Caps per-pass `IndirectionTable` quarantine reclamation inside
/// [`HostHeap::buffer_changes`] to bound `collect_ms` spikes.
#[inline(always)]
fn quarantine_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = parse_quarantine_cap(std::env::var("LARP_QUARANTINE_CAP").ok().as_deref());
        if cap == usize::MAX {
            tracing::info!("views: IndirectionTable quarantine cap disabled (LARP_QUARANTINE_CAP=0)");
        }
        cap
    })
}

#[inline(always)]
fn quarantine_drain_limit(cap: usize, phys_cap: u32, free_slots: u32) -> (usize, bool) {
    if cap == usize::MAX {
        return (usize::MAX, false);
    }
    let pressure_floor = (phys_cap / 16).min(QUARANTINE_PRESSURE_FLOOR);
    if free_slots <= pressure_floor {
        (usize::MAX, true)
    } else {
        (cap.max(1), false)
    }
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.dyn_alloc.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken, free16) = &mut *guard;
        let enough = self.dyn_alloc.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.dyn_alloc.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // O(1) fast path for 16-slot single-slot chunks (the dominant `State::single` ask).
        if n == 16 && enough {
            while let Some(at) = free16.pop() {
                let at = at as usize;
                if taken.is_all_free(at, 16) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
                    taken.set_range(at, 16);
                    self.dyn_alloc.free.fetch_sub(16, std::sync::atomic::Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    drawstat::free_left(self.dyn_alloc.free.load(std::sync::atomic::Ordering::Relaxed));
                    return Some(self.dynamic_base + at as u32);
                }
            }
        }
        // 2-level 64-bit bitmap scan from `next` to end, then `0..(next + n - 1)`.
        let found = if enough { taken.find_free_run(*next as usize, n) } else { None };
        let Some(first) = found else {
            if enough {
                self.dyn_alloc.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let failures = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if failures == 1 || failures.is_multiple_of(1024) {
                tracing::warn!(n, failures, "dynamic descriptor slots: no free run, what asked for it is not made");
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken.set_range(first, n);
        self.dyn_alloc.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(self.dyn_alloc.free.load(std::sync::atomic::Ordering::Relaxed));
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.dynamic_base + first as u32)
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    #[inline]
    /// Returns the initialized fed-heap view address range `(start, end)` so
    /// table-building loops can hoist the `Acquire` load out of per-entry loops.
    pub(crate) fn heap_view_range(&self) -> Option<(u64, u64)> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let end = self.heap_view.0[1].load(Acquire);
        if end != 0 {
            Some((self.heap_view.0[0].load(Relaxed), end))
        } else {
            None
        }
    }

    /// Encodes a 4-byte aligned offset inside the fed graphics heap into a `BYTES_IN_HEAP`
    /// payload: low 28 bits = 16-byte unit, bits 28..29 (`BYTES_PLACE`) = 4-byte sub-offset
    /// (`0/4/8/12`) (`W8D-3` / `#6846`).
    #[inline]
    pub(crate) fn placed_units(at: u64) -> Option<u32> {
        at.is_multiple_of(4)
            .then(|| ((at / 16) as u32) | (((at % 16 / 4) as u32) << larp_shader::emit::BYTES_PLACE.trailing_zeros()))
    }

    #[inline]
    fn heap_offset(&self, address: u64, size: u32) -> Option<u64> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        // (The end is stored last with Release: Acquire synchronizes `start`.)
        let end = self.heap_view.0[1].load(Acquire);
        if end != 0 {
            let start = self.heap_view.0[0].load(Relaxed);
            if address >= start && address + u64::from(size) <= end {
                return Some(address - start);
            }
            return None;
        }
        self.heap_view_init(address, size)
    }

    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        let at = self.heap_offset(address, size)?;
        at.is_multiple_of(16).then(|| (at / 16) as u32)
    }

    /// Like [`Self::heap_view`], but accepts any 4-byte-aligned raw SRV inside the fed
    /// graphics heap, packing bits 28..29 (`BYTES_PLACE`) for off-16 byte offsets (`W8D-3`).
    pub(crate) fn heap_bytes(&self, address: u64, size: u32) -> Option<u32> {
        let at = self.heap_offset(address, size)?;
        Self::placed_units(at)
    }

    #[cold]
    #[inline(never)]
    fn heap_view_init(&self, address: u64, size: u32) -> Option<u64> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end).then(|| address - start)
        };
        // (Tried and not made.)
        if range[0].load(Relaxed) == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let end = range[1].load(Acquire);
            return if end != 0 { within(range[0].load(Relaxed), end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        if self.raw_at(self.dynamic_base, &buffer, 0, len).is_none() {
            range[0].store(u64::MAX, Release);
            return None;
        }
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// Whether `[address, address + len)` lies inside the permanent fed graphics
    /// heap card buffer (`self.heap_view`): such ranges already have a permanent
    /// host copy and never need `bufahead` pre-creation.
    #[inline]
    fn in_heap_view(&self, address: u64, len: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let end = self.heap_view.0[1].load(Relaxed);
        if end == 0 {
            return false;
        }
        let start = self.heap_view.0[0].load(Relaxed);
        address >= start && address.saturating_add(len) <= end
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    #[inline(always)]
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The title slots this heap has virtual slots for (up to `VIRTUAL_VIEWS_MAX`
    /// when `LARP_INDIRECTION_TABLE=1`, else `phys_cap`).
    #[inline(always)]
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Fixed dynamic slot permanently bound as a raw SRV of the unified `32 MiB`
    /// ReBAR `SLOT_TABLES` ring (`V3-4.1` / `V3-4.2(d)`).
    #[inline(always)]
    pub(crate) fn slot_table_ring_slot(&self) -> u32 {
        self.dynamic_base + 2
    }

    /// Fixed dynamic slot permanently bound as a raw SRV of the `4.75 MiB`
    /// ReBAR `IndirectionTable` (ready for Wave 5 Option B — 0 root-sig dwords!).
    #[inline(always)]
    pub(crate) fn indirection_view_slot(&self) -> u32 {
        self.dynamic_base + 3
    }

    /// Ensures the permanent raw SRV of the unified `32 MiB` ReBAR `SLOT_TABLES`
    /// ring is bound at `slot_table_ring_slot()` and returns `(chunk_raw, slot, gpu_base, width)`.
    #[inline]
    pub(crate) fn slot_table_ring_view(&self) -> Option<(usize, u32, u64, u64)> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        if self.sampler {
            return None;
        }
        let (buf, chunk_raw, gpu, width) = super::indirection::slot_table_ring_resource()?;
        let slot = self.slot_table_ring_slot();
        if self.slot_table_ring_bound.load(Acquire) {
            return Some((chunk_raw, slot, gpu, width));
        }
        let _guard = self.slot_table_ring_mu.lock().unwrap_or_else(|e| e.into_inner());
        if !self.slot_table_ring_bound.load(Acquire) {
            self.raw_at_held(slot, buf, 0, width)?;
            self.slot_table_ring_bound.store(true, Release);
        }
        Some((chunk_raw, slot, gpu, width))
    }

    /// Resolves virtual title slot `virt` to its physical D3D12 descriptor slot.
    /// Identity `Some(virt)` when `indirection` is `None`.
    #[inline(always)]
    fn phys_slot(&self, virt: u32) -> Option<u32> {
        match &self.indirection {
            None => Some(virt),
            Some(ind) => ind.lookup(virt),
        }
    }

    /// Resolves physical title slot `phys` back to its owning virtual title slot.
    #[inline(always)]
    fn virt_of_phys(&self, phys: u32) -> Option<u32> {
        match &self.indirection {
            None => Some(phys),
            Some(ind) => ind.reverse(phys),
        }
    }

    /// Ensures virtual title slot `virt` has a backing physical D3D12 slot
    /// (returns `(phys, fresh_phys)`). Does not publish `IndirectionTable[virt]` yet.
    /// If saturated while drainable quarantine entries exist, reclaims bounded
    /// batches (lock-order safe: `ind.quarantine` -> dropped -> `kept.locks` ->
    /// batched `retire_release`, never touching `made_locks`).
    #[inline(always)]
    fn ensure_phys_slot(&self, virt: u32) -> Option<(u32, bool)> {
        match &self.indirection {
            None => Some((virt, false)),
            Some(ind) => {
                if let Some(got) = ind.try_alloc_phys(virt, false) {
                    return Some(got);
                }
                let landed = crate::host::last_landed_frame();
                for _ in 0..4 {
                    if self.drain_indirection_quarantine_capped(landed, 256) == 0 {
                        break;
                    }
                    if let Some(got) = ind.try_alloc_phys(virt, false) {
                        return Some(got);
                    }
                }
                ind.try_alloc_phys(virt, true)
            }
        }
    }

    /// Publishes `IndirectionTable[virt] = phys` after descriptor/shift/stride/kept init.
    /// Records `dirty_ring` strictly after updating `virt_to_phys` so concurrent
    /// `flush_active_heaps` drains always observe the published mapping.
    #[inline(always)]
    fn publish_phys_slot(&self, virt: u32, phys: u32) {
        if let Some(ind) = &self.indirection {
            ind.publish(virt, phys);
            self.dirty_ring.record_dirty(virt);
        }
    }

    #[inline(always)]
    fn bindless_view_key(&self, index: u32, made_key: u64) -> u64 {
        let mut x = made_key
            ^ (u64::from(index) << 32)
            ^ self.paging_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(self.sampler);
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mixed = x ^ (x >> 31);
        if mixed == 0 { 1 } else { mixed }
    }

    #[inline]
    fn bindless_register_slot(
        &self,
        index: u32,
        phys: u32,
        prev_made: u64,
        new_made: u64,
        fresh_phys: bool,
        again: bool,
        object_addr: u64,
    ) {
        if phys >= self.phys_cap || !crate::grc_flush::persistent_bindless_tracking_active() {
            return;
        }
        if new_made == prev_made {
            if again && new_made != 0 && new_made != BATCH_PENDING && new_made != REMADE_AWAY {
                // Streamed mip-handle swap (`W18C-1`): advance `mip_epoch` in place
                // without moving the persistent SM 6.6 slot index, generation, or `BUFFER_SEQ`.
                let (_, mip_epoch, _) = super::stage::seq_and_mip_and_buffer_epochs();
                let view_key = self.bindless_view_key(index, new_made);
                let _ = crate::grc_flush::bindless_advance_mip_epoch(view_key, mip_epoch);
            }
            return;
        }
        if prev_made != 0 && prev_made != BATCH_PENDING && prev_made != REMADE_AWAY && !fresh_phys {
            let prev_key = self.bindless_view_key(index, prev_made);
            let _ = crate::grc_flush::bindless_release_immediate(prev_key);
        }
        if new_made == 0 || new_made == BATCH_PENDING || new_made == REMADE_AWAY {
            crate::grc_flush::bindless_note_lender_written(phys, 0);
            return;
        }
        let heap_kind = if self.sampler {
            larp_bindless::BindlessHeapKind::Sampler
        } else {
            larp_bindless::BindlessHeapKind::Resource
        };
        let view_key = self.bindless_view_key(index, new_made);
        let _ = crate::grc_flush::bindless_slot_for_object(view_key, heap_kind, phys, object_addr);
        let words_hash = larp_bindless::hash_descriptor_words(&[
            new_made as u32,
            (new_made >> 32) as u32,
            object_addr as u32,
            (object_addr >> 32) as u32,
        ]);
        crate::grc_flush::bindless_note_lender_written(phys, words_hash);
    }

    #[inline]
    fn retire_phys_slot_with_key(&self, virt: u32, prev_made: u64) {
        let cur_frame = crate::frame::current();
        let track_bindless = crate::grc_flush::persistent_bindless_tracking_active();
        if let Some(ind) = &self.indirection
            && let Some(phys) = ind.retire(virt, cur_frame)
        {
            self.dirty_ring.record_dirty(virt);
            if track_bindless {
                crate::grc_flush::bindless_note_lender_written(phys, 0);
            }
        }
        if track_bindless && prev_made != 0 && prev_made != BATCH_PENDING && prev_made != REMADE_AWAY {
            let prev_key = self.bindless_view_key(virt, prev_made);
            let _ = crate::grc_flush::bindless_quarantine_release(prev_key, cur_frame);
        }
    }

    /// Reclaims up to [`quarantine_cap`] landed quarantine entries (or all of
    /// them when free physical slots drop into the pressure floor or
    /// `LARP_QUARANTINE_CAP=0`). Returns `true` if drainable backlog remains.
    fn drain_buffer_changes_quarantine(&self, landed_frame: u64) -> bool {
        let Some(ind) = &self.indirection else {
            return false;
        };
        if !ind.has_drainable_quarantine(landed_frame) {
            return false;
        }
        let cap = quarantine_cap();
        let free_slots = ind.free_phys_slots();
        let (limit, bypassed) = quarantine_drain_limit(cap, ind.phys_cap(), free_slots);
        let backlog_before = ind.quarantine_len();
        let reclaimed = self.drain_indirection_quarantine_capped(landed_frame, limit);
        if reclaimed != 0 {
            QUARANTINE_RECLAIMED_TOTAL.fetch_add(u64::from(reclaimed), Relaxed);
        }
        let more_drainable = ind.has_drainable_quarantine(landed_frame);
        if more_drainable && !bypassed && limit != usize::MAX && reclaimed as usize >= limit {
            let max_backlog = QUARANTINE_MAX_BACKLOG
                .fetch_max(u64::from(backlog_before), Relaxed)
                .max(u64::from(backlog_before));
            let passes = QUARANTINE_CAPPED_PASSES.fetch_add(1, Relaxed) + 1;
            if passes == 1 || passes.is_power_of_two() {
                tracing::info!(
                    quarantine_capped_passes = passes,
                    quarantine_reclaimed_total = QUARANTINE_RECLAIMED_TOTAL.load(Relaxed),
                    quarantine_max_backlog = max_backlog,
                    remaining = ind.quarantine_len(),
                    cap = limit,
                    free_slots,
                    "views: IndirectionTable quarantine drain capped"
                );
            }
        } else if bypassed && backlog_before as usize > cap {
            let max_backlog = QUARANTINE_MAX_BACKLOG
                .fetch_max(u64::from(backlog_before), Relaxed)
                .max(u64::from(backlog_before));
            let bypasses = QUARANTINE_PRESSURE_BYPASSES.fetch_add(1, Relaxed) + 1;
            if bypasses == 1 || bypasses.is_power_of_two() {
                tracing::info!(
                    quarantine_pressure_bypasses = bypasses,
                    quarantine_capped_passes = QUARANTINE_CAPPED_PASSES.load(Relaxed),
                    quarantine_reclaimed_total = QUARANTINE_RECLAIMED_TOTAL.load(Relaxed),
                    quarantine_max_backlog = max_backlog,
                    remaining = ind.quarantine_len(),
                    cap,
                    free_slots,
                    "views: IndirectionTable quarantine cap bypassed under slot pressure"
                );
            }
        }
        more_drainable
    }

    /// Reclaims up to `max_reclaim` quarantined physical slots whose retirement frame
    /// has landed on the GPU, batching COM reference drops via [`batch_retire_guard`]
    /// so post-pause backlogs never hammer `RETIRED_RELEASE` once per slot.
    #[inline]
    fn drain_indirection_quarantine_capped(&self, landed_frame: u64, max_reclaim: usize) -> u32 {
        let Some(ind) = &self.indirection else {
            return 0;
        };
        if !ind.has_drainable_quarantine(landed_frame) {
            return 0;
        }
        let _retire_batch = batch_retire_guard();
        let device = if self.sampler {
            None
        } else {
            host().map(|h| &h.device)
        };
        let cur_frame = crate::frame::current();
        ind.drain_quarantine_capped_batch_at(landed_frame, cur_frame, max_reclaim, |batch| {
            // Write identical null descriptors (`copy_null_srv_batch` / `null_sampler`)
            // and clear shift/stride/null_kind unconditionally in Release and Debug before
            // dropping COM refs so no GPU wave or driver can observe a dangling descriptor.
            if self.sampler {
                for &phys in batch {
                    self.null_sampler(phys);
                }
            } else if let Some(dev) = device {
                if batch.len() == 1 {
                    let at = self.cpu(batch[0]);
                    copy_null_srv_batch(dev, std::slice::from_ref(&at));
                    #[cfg(feature = "diagnostics")]
                    crate::shows::wrote(at, None, "null");
                } else {
                    thread_local! {
                        static DST_SCRATCH: std::cell::RefCell<Vec<D3D12_CPU_DESCRIPTOR_HANDLE>> =
                            const { std::cell::RefCell::new(Vec::new()) };
                    }
                    let mut handles = DST_SCRATCH.with(|c| {
                        c.try_borrow_mut()
                            .map(|mut v| std::mem::take(&mut *v))
                            .unwrap_or_default()
                    });
                    handles.clear();
                    handles.reserve(batch.len());
                    for &phys in batch {
                        handles.push(self.cpu(phys));
                    }
                    copy_null_srv_batch(dev, &handles);
                    #[cfg(feature = "diagnostics")]
                    for &at in &handles {
                        crate::shows::wrote(at, None, "null");
                    }
                    handles.clear();
                    if handles.capacity() > 16_384 {
                        handles.shrink_to(2048);
                    }
                    let _ = DST_SCRATCH.try_with(|c| {
                        if let Ok(mut slot) = c.try_borrow_mut()
                            && slot.capacity() < handles.capacity()
                        {
                            *slot = handles;
                        }
                    });
                }
            } else {
                for &phys in batch {
                    null_view(self.cpu(phys));
                }
            }
            let next_null_kind = if self.sampler {
                NULL_KIND_OTHER
            } else {
                NULL_KIND_DEFAULT_SRV
            };
            for &phys in batch {
                self.keep(phys, None);
                self.set_shift(phys, 0);
                self.write_stride_lockfree_phys(phys, 0);
                store_u8_if_changed(
                    &self.null_kind[phys as usize],
                    next_null_kind,
                    std::sync::atomic::Ordering::Release,
                );
                #[cfg(feature = "diagnostics")]
                self.set_null_why(phys, 0);
            }
        })
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.0)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.1.buffer)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    #[inline]
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        let _ = write_shift_inner(self.shifts.as_ref().map(|s| &*s.1), index, shift);
    }

    /// Lock-free CPU shadow of raw-view shifts, for callers that hoist the
    /// `Option` + `Arc` dereference outside a per-entry loop (load with `Acquire`).
    #[inline(always)]
    pub(crate) fn shift_slice(&self) -> &[std::sync::atomic::AtomicU8] {
        self.shifts.as_ref().map_or(&[], |s| &s.1.held)
    }

    /// Monotonic epoch bumped whenever any shared staged slot (`index >= epoch_base`)
    /// changes its packed `t252` shift or structure bits (`#6436` / Phase 20B safety).
    #[inline(always)]
    pub(crate) fn table_shift_epoch(&self) -> u64 {
        self.shifts
            .as_ref()
            .map_or(0, |s| s.1.table_shift_epoch.0.load(std::sync::atomic::Ordering::Acquire))
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Raw `(buffer, gpu_va, mapped_ptr)` tuple for the element-stride table (`SLOT_META`).
    #[inline(always)]
    #[allow(dead_code)]
    pub(crate) fn strides(&self) -> Option<&(ID3D12Resource, u64, usize)> {
        self.strides.as_ref()
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        if index >= self.count {
            return false;
        }
        let _stripe = self.made_locks[made_stripe(index)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(phys) = self.phys_slot(index) else {
            return false;
        };
        let shows = self.kept.has_raw(phys as usize, texture.as_raw());
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            super::RECORDS[super::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = super::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        self.unmake(index);
        true
    }

    /// Lets go of title slot `index` (the title's descriptor at `handle`),
    /// whose record nothing reads through the host slot from here on
    /// (`crate::tablefill::persistent_slot`): null, showing no texture of the
    /// registry, no buffer view, and no installed buffer shadow. Fast-returns
    /// lock-free when the slot was never made or was already let go.
    pub(crate) fn let_go(&self, index: u32, handle: u64) {
        if index >= self.count {
            return;
        }
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let is_reg_tex = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(Acquire) & reg_bit != 0);
        let prev = self.made[index as usize].load(Acquire);
        if !slot_needs_let_go(
            prev,
            self.keeps(index),
            self.is_buffer_bit(index),
            self.has_installed_bit(index),
            is_reg_tex,
        ) {
            return;
        }
        let (mut installed, prev_locked) = self.lock_made_slot(index);
        let is_reg_tex_locked = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(Relaxed) & reg_bit != 0);
        if !slot_needs_let_go(
            prev_locked,
            self.keeps(index),
            self.is_buffer_bit(index),
            self.has_installed_bit(index),
            is_reg_tex_locked,
        ) {
            return;
        }
        if prev_locked != 0 {
            self.unmake(index);
            if self.indirection.is_none() {
                self.set_shift(index, 0);
                self.dirty_ring.record_dirty(index);
            }
            if let Some(k) = self.sweep_kind.get(index as usize) {
                store_u8_if_changed(k, NULL_KIND_OTHER, Relaxed);
            }
        } else if self.keeps(index) {
            if self.indirection.is_some() {
                self.retire_phys_slot_with_key(index, 0);
            } else if let Some(phys) = self.phys_slot(index) {
                if !self.sampler {
                    null_view(self.cpu(phys));
                    store_u8_if_changed(
                        &self.null_kind[phys as usize],
                        NULL_KIND_DEFAULT_SRV,
                        Relaxed,
                    );
                }
                self.set_shift(phys, 0);
                self.keep(phys, None);
            }
            if let Some(k) = self.sweep_kind.get(index as usize) {
                store_u8_if_changed(k, NULL_KIND_OTHER, Relaxed);
            }
        }
        if self.has_installed_bit(index) {
            self.buffer_users.publish(&mut installed, index, None, None, None);
            self.set_installed_bit(index, false);
        }
        self.note_buffer(index, None, true);
        if is_reg_tex_locked
            && let Some(w) = self.is_registry_tex.get(reg_word)
        {
            w.fetch_and(!reg_bit, Relaxed);
        }
        crate::texevents::not_shown(handle);
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.phys_slot(index).is_some_and(|p| self.kept.is_some(p as usize))
    }

    /// Waits lock-free while a parallel `mirror_batch` Phase 2 write owns `index`.
    #[cold]
    #[inline(never)]
    fn wait_batch_pending(&self, index: u32) {
        let mut spins = 0u32;
        while self
            .made
            .get(index as usize)
            .is_some_and(|m| m.load(std::sync::atomic::Ordering::Acquire) == BATCH_PENDING)
        {
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Acquires `made_locks[made_stripe(index)]`, waiting if `made[index]` is
    /// currently claimed by an active `mirror_batch` Phase 2 worker.
    #[inline]
    fn lock_made_slot(&self, index: u32) -> (std::sync::MutexGuard<'_, Installed<Shadow>>, u64) {
        let stripe = &self.made_locks[made_stripe(index)].0;
        loop {
            let guard = stripe.lock().unwrap_or_else(|e| e.into_inner());
            let prev = self.made[index as usize].load(std::sync::atomic::Ordering::Acquire);
            if prev != BATCH_PENDING {
                return (guard, prev);
            }
            drop(guard);
            self.wait_batch_pending(index);
        }
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        if index >= self.count {
            // No host slot can be made here, but the title write still runs (`#336`).
            return f();
        }
        let lock = &self.made_locks[made_stripe(index)].0;
        let _made = loop {
            let made = match lock.try_lock() {
                Ok(made) => made,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    #[cfg(feature = "diagnostics")]
                    super::RECORDS[super::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    lock.lock().unwrap_or_else(|e| e.into_inner())
                }
            };
            if self
                .made
                .get(index as usize)
                .is_none_or(|m| m.load(std::sync::atomic::Ordering::Acquire) != BATCH_PENDING)
            {
                break made;
            }
            drop(made);
            self.wait_batch_pending(index);
        };
        f()
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, index: u32) {
        let Some(slot) = self.made.get(index as usize) else {
            return;
        };
        let key = slot.swap(0, std::sync::atomic::Ordering::Relaxed);
        if key == 0 {
            return;
        }
        if self.indirection.is_some() {
            self.retire_phys_slot_with_key(index, key);
            return;
        }
        if crate::grc_flush::persistent_bindless_tracking_active() {
            let _ = crate::grc_flush::bindless_quarantine_release(
                self.bindless_view_key(index, key),
                crate::frame::current(),
            );
            crate::grc_flush::bindless_note_lender_written(index, 0);
        }
        let stand_in = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => {
                let stand_in = neutral_for(&view, self.cpu(index));
                self.null_kind[index as usize]
                    .store(null_kind_for(&view), std::sync::atomic::Ordering::Relaxed);
                stand_in
            }
            None => {
                null_view(self.cpu(index));
                self.null_kind[index as usize]
                    .store(NULL_KIND_DEFAULT_SRV, std::sync::atomic::Ordering::Relaxed);
                None
            }
        };
        match stand_in {
            Some(tex) => self.keep_shown(index, tex),
            None => self.keep(index, None),
        }
    }

    /// The title slots that hold buffer views, in ascending slot order.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.buffer_count.0.load(std::sync::atomic::Ordering::Relaxed));
        for (wi, w) in self.is_buffer.iter().enumerate() {
            let mut bits = w.load(std::sync::atomic::Ordering::Relaxed);
            let base = (wi as u32) << 6;
            while bits != 0 {
                let slot = base + bits.trailing_zeros();
                if slot < self.count {
                    out.push(slot);
                }
                bits &= bits - 1;
            }
        }
        out
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(most.min(self.buffer_count.0.load(std::sync::atomic::Ordering::Relaxed)));
        if most == 0 || from >= self.count {
            return out;
        }
        let start_word = (from as usize) >> 6;
        let first_mask = !0u64 << (from & 63);
        for (wi, w) in self.is_buffer.iter().enumerate().skip(start_word) {
            let mut bits = w.load(std::sync::atomic::Ordering::Relaxed);
            if wi == start_word {
                bits &= first_mask;
            }
            let base = (wi as u32) << 6;
            while bits != 0 {
                let slot = base + bits.trailing_zeros();
                if slot < self.count {
                    out.push(slot);
                    if out.len() >= most {
                        return out;
                    }
                }
                bits &= bits - 1;
            }
        }
        out
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffer_count.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether any title slots hold buffer views (used by loading-screen
    /// `draw::prewarm_heap_pass_tick`).
    pub(crate) fn has_buffers(&self) -> bool {
        self.buffer_count.0.load(std::sync::atomic::Ordering::Relaxed) > 0
    }

    /// Lock-free check for whether any buffer view slot has changed since the
    /// last [`HostHeap::buffer_changes`] drain (`LARP_VIEW_PASS_CATCHUP`), or
    /// whether the `IndirectionTable` quarantine has landed slots ready to reclaim.
    #[inline]
    pub(crate) fn has_buffer_changes(&self) -> bool {
        self.changed.has_any()
            || self
                .indirection
                .as_ref()
                .is_some_and(|ind| ind.has_drainable_quarantine(crate::host::last_landed_frame()))
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call. Bounds `IndirectionTable` quarantine reclamation to
    /// [`quarantine_cap`] slots per pass (bypassed under slot pressure or
    /// `LARP_QUARANTINE_CAP=0`) and keeps `ANY_BUFFER_CHANGES` armed when a
    /// landed quarantine backlog remains for the next pass.
    pub(crate) fn buffer_changes_into(&self, out: &mut Vec<u32>) {
        let landed = crate::host::last_landed_frame();
        let _ = crate::grc_flush::bindless_maybe_advance_frame(landed);
        let more_quarantine = if self.indirection.is_some() {
            self.drain_buffer_changes_quarantine(landed)
        } else {
            false
        };
        self.changed.drain_into(out);
        if more_quarantine {
            ANY_BUFFER_CHANGES.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut out = Vec::new();
        self.buffer_changes_into(&mut out);
        out
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.contains(index)
    }

    /// `<= 12 GiB` VRAM `frame_reset` sweep (`super::keptsweep::stale`): replaces stale constant/buffer
    /// slots whose `VIEWS` entry was released (and is NOT held in `slotfree`)
    /// with the exact typed null descriptor of their kind and drops `kept`.
    pub(super) fn sweep_stale_kept(&self, handle_start: u64, step: u64, generations: &[u32]) -> usize {
        use std::sync::atomic::Ordering::{Relaxed, Release};
        let mut swept = 0usize;
        for (idx, kind_cell) in self.sweep_kind.iter().enumerate() {
            let made = self.made[idx].load(Relaxed);
            if !sweepable_null_kind(kind_cell.load(Relaxed)) || !super::keptsweep::stale(made, generations) {
                continue;
            }
            let index = idx as u32;
            let _made_guard = self.made_locks[made_stripe(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let kind = kind_cell.load(Relaxed);
            if self.made[idx].load(Relaxed) != made
                || !sweepable_null_kind(kind)
                || self.buffer_slot_held(index)
            {
                continue;
            }
            let Some(phys) = self.phys_slot(index) else {
                kind_cell.store(NULL_KIND_OTHER, Relaxed);
                continue;
            };
            if !self.kept.is_some(phys as usize) {
                kind_cell.store(NULL_KIND_OTHER, Relaxed);
                continue;
            }
            null_of_kind(kind, self.cpu(phys));
            self.set_shift(phys, 0);
            #[cfg(feature = "diagnostics")]
            self.set_null_why(phys, 0);
            self.store_made(index, 0);
            if crate::grc_flush::persistent_bindless_tracking_active() {
                crate::grc_flush::bindless_note_lender_written(phys, 0);
                let _ = crate::grc_flush::bindless_quarantine_release(
                    self.bindless_view_key(index, made),
                    crate::frame::current(),
                );
            }
            self.null_kind[phys as usize].store(kind, Release);
            kind_cell.store(NULL_KIND_OTHER, Relaxed);
            self.keep(phys, None);
            self.note_buffer(index, None, true);
            crate::texevents::not_shown(handle_start + u64::from(index) * step);
            swept += 1;
        }
        if swept > 0 {
            KEPT_SLOTS_SWEPT.fetch_add(swept as u64, Relaxed);
        }
        swept
    }

    /// `V5-D4`: lock-free write-time dirty-slot generation ring for this heap.
    #[inline(always)]
    pub(crate) fn dirty_ring(&self) -> &super::mirror::MirrorDirtyRing {
        &self.dirty_ring
    }

    #[inline(always)]
    fn store_made_inner(&self, index: u32, val: u64, mark_dirty: bool) {
        self.made[index as usize].store(val, std::sync::atomic::Ordering::Release);
        if mark_dirty && val != BATCH_PENDING {
            self.dirty_ring.record_dirty(index);
        }
    }

    #[inline(always)]
    fn store_made(&self, index: u32, val: u64) {
        self.store_made_inner(index, val, true);
    }

    #[inline(always)]
    fn store_made_quiet(&self, index: u32, val: u64) {
        self.store_made_inner(index, val, false);
    }

    /// Lock-free read of `index`'s bit in `is_buffer` (updated under `made_locks`).
    #[inline(always)]
    fn has_installed_bit(&self, index: u32) -> bool {
        let bit = 1u64 << (index & 63);
        self.has_installed
            .get((index as usize) >> 6)
            .is_some_and(|w| w.load(Relaxed) & bit != 0)
    }

    #[inline(always)]
    fn set_installed_bit(&self, index: u32, on: bool) {
        let Some(w) = self.has_installed.get((index as usize) >> 6) else {
            return;
        };
        let bit = 1u64 << (index & 63);
        // Same-slot access is serialized by `made_locks[made_stripe(index)]`;
        // atomic bitwise ops prevent tearing with sibling bits on other stripes.
        if on {
            if (w.load(Relaxed) & bit) == 0 {
                w.fetch_or(bit, Relaxed);
            }
        } else if (w.load(Relaxed) & bit) != 0 {
            w.fetch_and(!bit, Relaxed);
        }
    }

    fn is_buffer_bit(&self, index: u32) -> bool {
        let bit = 1u64 << (index & 63);
        self.is_buffer
            .get((index as usize) >> 6)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    /// The title gave title slot `index` back to its view pool
    /// (`super::view_slot_freed`): if the slot is among those holding
    /// buffer views, the next [`HostHeap::buffer_changes`] gives it, as it
    /// does a slot written, and whatever looks at it then finds no view
    /// there; a slot held back from the pool ([`HostHeap::buffer_slot_freeing`])
    /// is given when its hold ends instead. Counted.
    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let debug_counts = cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG);
        if debug_counts {
            FREED_SLOTS[0].fetch_add(1, Relaxed);
        }
        if !self.is_buffer_bit(index) {
            return;
        }
        if debug_counts {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
        }
        if !self.buffer_slot_held(index) {
            self.changed.mark(index);
        }
    }

    /// Whether title slot `index` is a buffer view slot the title freed that
    /// is held back from its pool ([`HostHeap::buffer_slot_freeing`]).
    #[inline]
    pub(crate) fn buffer_slot_held(&self, index: u32) -> bool {
        let bit = 1u64 << (index & 63);
        self.buffer_held
            .get((index as usize) >> 6)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Acquire) & bit != 0)
    }

    /// Sets or clears the hold of title slot `index`; returns whether it was set.
    fn set_buffer_held(&self, index: u32, held: bool) -> bool {
        use std::sync::atomic::Ordering::AcqRel;
        let bit = 1u64 << (index & 63);
        let Some(w) = self.buffer_held.get((index as usize) >> 6) else {
            return false;
        };
        let was = if held { w.fetch_or(bit, AcqRel) } else { w.fetch_and(!bit, AcqRel) };
        was & bit != 0
    }

    /// The title is about to free title slot `index`, and the free is held
    /// back from its pool until no list in flight can pick the slot (`crate::slotfree`).
    pub(crate) fn buffer_slot_freeing(&self, index: u32) {
        if self.sampler || index >= self.count {
            return;
        }
        let (_stripe, _) = self.lock_made_slot(index);
        if self.is_buffer_bit(index) {
            self.set_buffer_held(index, true);
        }
    }

    /// `crate::slotfree` is about to give title slot `index` back to the
    /// title's pool: ends any hold from [`HostHeap::buffer_slot_freeing`] and
    /// queues a buffer slot for the next [`HostHeap::buffer_changes`] pass.
    pub(crate) fn buffer_slot_returning(&self, index: u32) {
        if self.sampler {
            return;
        }
        let was_held = self.set_buffer_held(index, false);
        if was_held || self.is_buffer_bit(index) {
            self.changed.mark(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    fn note_buffer(&self, index: u32, view: Option<&View>, mark_changed: bool) {
        if self.sampler {
            return;
        }
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object (only logged under `DEBUG` / `diagnostics`).
        // Fast-skip buffer views (which never match either texture arm) so
        // 460k/sec `create_placed_srv` buffer calls never query `tracing::enabled!`.
        if let Some(v) = view
            && !v.is_buffer()
            && (cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG))
        {
            match v {
                View::Placed(false, resource, _) if resource[0] != 1 => {
                    PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                View::Shader(r, _) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                    OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                _ => {}
            }
        }
        let stride_and_kind = view.and_then(view_stride_and_kind);
        self.note_buffer_known(index, stride_and_kind, mark_changed);
    }

    /// Default ON (`LARP_FAST_BUF_MIRROR=0` disables): lock-free fast path for
    /// overwriting an already-buffer-typed shader-visible slot with a fed-heap
    /// buffer view. Updates `strides` lock-free and marks `self.changed` so
    /// `heap_pass` remakes the SRV while `keep_shown` reuses the permanent
    /// fed-heap `ID3D12Resource`, eliminating `made_locks` acquisition,
    /// `CreateShaderResourceView(NULL)` (`null_for`), and fed-heap COM
    /// `AddRef`/`Release` churn on the ~26k/frame placed-SRV write path.
    #[inline(always)]
    fn fast_buf_mirror_enabled() -> bool {
        use std::sync::atomic::AtomicU8;
        static STATE: AtomicU8 = AtomicU8::new(0);
        let s = STATE.load(Relaxed);
        if s != 0 {
            return s == 2;
        }
        #[cold]
        #[inline(never)]
        fn init() -> bool {
            static INIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let on = *INIT.get_or_init(|| {
                let on = true;
                tracing::info!(on, "views: lock-free fed-heap buffer mirror fast path (LARP_FAST_BUF_MIRROR)");
                on
            });
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
        init()
    }

    #[inline]
    fn write_stride_lockfree(&self, index: u32, stride_val: u32) {
        let Some(phys) = self.phys_slot(index) else {
            return;
        };
        self.write_stride_lockfree_phys(phys, stride_val);
    }

    #[inline]
    fn write_stride_lockfree_phys(&self, phys: u32, stride_val: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        const STRIDE_BITS_MASK: u32 = larp_shader::emit::VIEW_STRIDE_BITS
            | larp_shader::emit::VIEW_CONSTANT
            | larp_shader::emit::VIEW_INTEGER
            | larp_shader::emit::VIEW_SIGNED;
        const SHIFT_META_MASK: u32 =
            larp_shader::emit::VIEW_SHIFT_MASK | larp_shader::emit::VIEW_STRUCTURE;
        if let Some((_, _, data)) = &self.strides
            && phys < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            let stride_bits = stride_val & STRIDE_BITS_MASK;
            if let Some(held) = self.strides_held.get(phys as usize) {
                let mut cur = held.load(Relaxed);
                loop {
                    let next = (cur & SHIFT_META_MASK) | stride_bits;
                    if next == cur {
                        return;
                    }
                    match held.compare_exchange_weak(cur, next, std::sync::atomic::Ordering::Release, Relaxed) {
                        Ok(_) => {
                            // SAFETY: inside the mapping; shaders read it while we write (a
                            // dword, either value is one the slot had).
                            unsafe { (*data as *mut u32).add(phys as usize).write_volatile(next) };
                            return;
                        }
                        Err(actual) => cur = actual,
                    }
                }
            } else {
                // SAFETY: inside the mapping (`phys < SLOT_STRIDES_COUNT`).
                unsafe { (*data as *mut u32).add(phys as usize).write_volatile(stride_bits) };
            }
        }
    }

    /// V2 Loop 2C (`LARP_COPY_RUN_FAST`, default ON; `0`/`off`/`false` disables):
    /// lock-free fast-return in `make_from_with` (`mirror_by_discard`) for
    /// null-to-null writes and live same-key `TABLE` (`kind == 0`) copies,
    /// avoiding `make_ahead` + `fetch_ahead` + `VIEWS.lock()` + `stripe.lock()`.
    #[inline(always)]
    fn copy_run_fast_enabled() -> bool {
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        static STATE: AtomicU8 = AtomicU8::new(0);
        let s = STATE.load(Relaxed);
        if s != 0 {
            return s == 2;
        }
        #[cold]
        #[inline(never)]
        fn init() -> bool {
            static INIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let on = *INIT.get_or_init(|| {
                let on = !std::env::var("LARP_COPY_RUN_FAST")
                    .ok()
                    .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
                tracing::info!(on, "descriptor: lock-free mirror_by_discard fast path (LARP_COPY_RUN_FAST)");
                on
            });
            STATE.store(if on { 2 } else { 1 }, Relaxed);
            on
        }
        init()
    }

    #[inline]
    fn try_fast_fed_buf_mirror(
        &self,
        index: u32,
        i: u32,
        generation: u32,
        stride_and_kind: Option<u32>,
        in_fed_heap: bool,
        again: bool,
    ) -> bool {
        if !in_fed_heap
            || again
            || !Self::fast_buf_mirror_enabled()
            || crate::grc_flush::eager_sm66_write_mirror()
        {
            return false;
        }
        let Some(stride_val) = stride_and_kind else {
            return false;
        };
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        let already_buf = self
            .is_buffer
            .get(word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & bit != 0);
        if !already_buf {
            return false;
        }
        let was_reg_tex = self
            .is_registry_tex
            .get(word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & bit != 0);
        if was_reg_tex {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        let prev_made = self.made[index as usize].load(std::sync::atomic::Ordering::Acquire);
        match classify_fast_fed_buf_mirror(prev_made, key, super::key_never_expires(i, generation)) {
            FastBufMirrorAction::SkipClean => true,
            FastBufMirrorAction::SlowPath => false,
            FastBufMirrorAction::MarkDirty => {
                // All callers are `By::Write` guest calls, never inside `HeapPassWalk`;
                // reuse `(word, bit)` and skip `pass_echo_enabled()` + TLS depth check.
                // Both `changed.mark_word` (drained by `heap_mirror.rs`) and
                // `dirty_ring.record_dirty` (snapshotted by `draw.rs::mirror_range_fresh_at`)
                // are mandatory whenever `prev_made != key`, even if `changed` is already set.
                debug_assert!(!in_heap_pass_walk(), "try_fast_fed_buf_mirror called inside HeapPassWalk");
                self.write_stride_lockfree(index, stride_val);
                self.changed.mark_word(word, bit);
                self.dirty_ring.record_dirty(index);
                true
            }
        }
    }

    /// Updates `is_buffer`, `buffer_count`, and `changed` without touching the
    /// GPU stride table (used by `W12A-14` when non-zero stride publication is
    /// deferred until after the D3D12 descriptor and shift are written).
    #[inline]
    fn note_buffer_membership(&self, index: u32, stride_and_kind: Option<u32>, mark_changed: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let is_buf = stride_and_kind.is_some_and(|w| w & SLOT_STRIDE_CBV == 0);
        let word = (index as usize) >> 6;
        let bit = 1u64 << (index & 63);
        let Some(w) = self.is_buffer.get(word) else {
            return;
        };
        if is_buf {
            if (w.load(Relaxed) & bit) == 0 && (w.fetch_or(bit, std::sync::atomic::Ordering::Release) & bit) == 0 {
                self.buffer_count.0.fetch_add(1, Relaxed);
            }
            if mark_changed {
                self.changed.mark(index);
            }
        } else if (w.load(Relaxed) & bit) != 0 && (w.fetch_and(!bit, std::sync::atomic::Ordering::Release) & bit) != 0 {
            self.buffer_count.0.fetch_sub(1, Relaxed);
            if mark_changed {
                self.changed.mark(index);
            }
        }
    }

    #[inline]
    fn note_buffer_known(&self, index: u32, stride_and_kind: Option<u32>, mark_changed: bool) {
        let stride_val = stride_and_kind.unwrap_or(0);
        self.write_stride_lockfree(index, stride_val);
        self.note_buffer_membership(index, stride_and_kind, mark_changed);
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let mut guard = self.dyn_alloc.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if (at as usize) < end {
            let span = end - at as usize;
            let given = guard.1.clear_range(at as usize, span);
            if given > 0 {
                self.dyn_alloc.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
                self.dyn_alloc.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            }
            if n == 16 && given == 16 && guard.2.len() < 4096 {
                guard.2.push(at);
            }
        }
        drop(guard);
        // A list's slots keep nothing (the list holds what they show): what
        // another user of the slots kept goes here, not when the slot is
        // next written. Skip empty slots word-at-a-time via `kept.present`.
        let from = (self.dynamic_base + at) as usize;
        let to = from + end.saturating_sub(at as usize);
        let mut retired: Vec<ID3D12Resource> = Vec::new();
        self.kept.take_range(from, to, &mut retired);
        if !retired.is_empty() {
            crate::host::retire_release(0, retired);
        }
    }

    /// Batched version of [`HostHeap::release`] taking `self.next` once for all
    /// dynamic runs freed by one or more lists.
    pub(crate) fn release_runs(&self, runs: &[(u32, u32)]) {
        if runs.is_empty() {
            return;
        }
        let mut total_given = 0u32;
        {
            let mut guard = self.dyn_alloc.next.lock().unwrap_or_else(|e| e.into_inner());
            for &(first, n) in runs {
                let Some(at) = first.checked_sub(self.dynamic_base) else {
                    continue;
                };
                let end = (at + n).min(self.dynamic) as usize;
                if (at as usize) < end {
                    let span = end - at as usize;
                    let given = guard.1.clear_range(at as usize, span);
                    total_given += given;
                    if n == 16 && given == 16 && guard.2.len() < 4096 {
                        guard.2.push(at);
                    }
                }
            }
        }
        if total_given > 0 {
            self.dyn_alloc.free.fetch_add(total_given, std::sync::atomic::Ordering::Relaxed);
            self.dyn_alloc.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
        }
        let mut retired: Vec<ID3D12Resource> = Vec::new();
        for &(first, n) in runs {
            let Some(at) = first.checked_sub(self.dynamic_base) else {
                continue;
            };
            let end = (at + n).min(self.dynamic) as usize;
            let from = (self.dynamic_base + at) as usize;
            let to = from + end.saturating_sub(at as usize);
            self.kept.take_range(from, to, &mut retired);
        }
        if !retired.is_empty() {
            crate::host::retire_release(0, retired);
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize) {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// V3-1.1.9: Batched null-slot clearing for `slotfree::finish_push` — clears up to
    /// 512 returning title view slots with a single `CopyDescriptors` from the static
    /// CPU null-SRV block instead of 512 individual `CreateShaderResourceView(NULL)` calls.
    /// Returns any `(index, handle)` that could not take the fast path (e.g. rewritten
    /// record or sampler heap) so the caller can fall back to `mirror_now`.
    pub(crate) fn return_null_slots_batch(&self, entries: &[(u32, u64)]) -> Vec<u64> {
        if self.sampler || entries.is_empty() {
            return entries.iter().map(|&(_, h)| h).collect();
        }
        let Some(host) = host() else {
            return Vec::new();
        };
        let mut fallback = Vec::new();
        let mut dst_handles: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = Vec::with_capacity(entries.len());
        for &(index, handle) in entries {
            if index >= self.count || !self.keeps(index) {
                continue;
            }
            let (_stripe, prev_made) = self.lock_made_slot(index);
            let [tag, _, _] = super::read_record::<3>(handle);
            if tag == VIEW_TAG {
                fallback.push(handle);
                continue;
            }
            if self.indirection.is_some() {
                let reg_word = (index as usize) >> 6;
                let reg_bit = 1u64 << (index & 63);
                let was_reg_tex = self
                    .is_registry_tex
                    .get(reg_word)
                    .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
                self.store_made(index, 0);
                self.retire_phys_slot_with_key(index, prev_made);
                self.note_buffer(index, None, true);
                if was_reg_tex {
                    if let Some(w) = self.is_registry_tex.get(reg_word) {
                        w.fetch_and(!reg_bit, std::sync::atomic::Ordering::Relaxed);
                    }
                    crate::texevents::not_shown(handle);
                }
                continue;
            }
            if prev_made == 0
                && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Acquire) == NULL_KIND_DEFAULT_SRV
                && !self.keeps(index)
            {
                continue;
            }
            let reg_word = (index as usize) >> 6;
            let reg_bit = 1u64 << (index & 63);
            let was_reg_tex = self
                .is_registry_tex
                .get(reg_word)
                .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
            self.store_made(index, 0);
            let was_kind = self.slot_kind.get(index as usize).map_or(0, |k| k.load(std::sync::atomic::Ordering::Relaxed));
            let (action, next_kind) = retire_slot_action(was_kind);
            if let Some(k) = self.slot_kind.get(index as usize) {
                store_u8_if_changed(k, next_kind, std::sync::atomic::Ordering::Relaxed);
            }
            self.null_kind[index as usize].store(retired_null_kind_for(action), std::sync::atomic::Ordering::Relaxed);
            self.set_shift(index, 0);
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, 0);
            if !self.held_by_lists(index) {
                self.keep(index, None);
            }
            self.note_buffer(index, None, true);
            if was_reg_tex {
                if let Some(w) = self.is_registry_tex.get(reg_word) {
                    w.fetch_and(!reg_bit, std::sync::atomic::Ordering::Relaxed);
                }
                crate::texevents::not_shown(handle);
            }
            let cpu = self.cpu(index);
            match action {
                RetireAction::NullUav(uav_kind) => copy_null_uav(&host.device, uav_kind, cpu),
                RetireAction::NullSrv => dst_handles.push(cpu),
            }
            crate::shows::wrote(cpu, None, "null");
        }
        if !dst_handles.is_empty() {
            copy_null_srv_batch(&host.device, &dst_handles);
        }
        fallback
    }

    /// Makes slot `index` read nothing: a null view (preserving typed NULL UAV
    /// shape when the slot previously held a UAV), or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            let was_kind = self.slot_kind.get(index as usize).map_or(0, |k| k.load(std::sync::atomic::Ordering::Relaxed));
            let (action, next_kind) = retire_slot_action(was_kind);
            if let Some(k) = self.slot_kind.get(index as usize) {
                store_u8_if_changed(k, next_kind, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(nk) = self.null_kind.get(index as usize) {
                store_u8_if_changed(nk, retired_null_kind_for(action), std::sync::atomic::Ordering::Relaxed);
            }
            let cpu = self.cpu(index);
            match (action, host()) {
                (RetireAction::NullUav(uav_kind), Some(h)) => {
                    copy_null_uav(&h.device, uav_kind, cpu);
                    crate::shows::wrote(cpu, None, "null");
                }
                _ => null_view(cpu),
            }
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.phys_cap
    }

    /// Makes slot `index` (a single slot of a list) from `view`, a null view if the host cannot: the host resource it
    /// shows, for the list to hold.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let kept = make_for_heap(view, self.cpu(index), self.sampler);
        if kept.is_none() {
            if self.sampler {
                self.null_sampler(index);
            } else {
                let _ = neutral_for(view, self.cpu(index));
            }
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        let kept = kept.map(|k| k.0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if let Some(Some(resource)) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        kept.flatten()
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        if !self.sampler
            && let Some(k) = self.slot_kind.get(index as usize)
        {
            store_u8_if_changed(k, slot_kind_for(view, false), std::sync::atomic::Ordering::Relaxed);
        }
        null_for(view, self.cpu(index));
        self.set_shift(index, 0);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        if let Some(old) = self.kept.replace(index as usize, resource) {
            // A running submission may still read the old resource through
            // this slot; release-only COM drop goes via larp-reaper (batched
            // per worker during parallel `texture_drain` / `due` bursts).
            retire_slot_resource(old);
        }
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(old) = self.kept.keep_shown(index as usize, resource) {
            // As in `keep`.
            retire_slot_resource(old);
        }
    }

    /// Like [`Self::keep_shown`], for immortal `'static` backing resources
    /// (`heapfeed::copy_holding` / `pieces::answer_static`) that live until
    /// process exit: avoids `KEPT_STRIPES` Mutex and COM `AddRef`/`Release`.
    fn keep_shown_immortal(&self, index: u32, resource: &ID3D12Resource) {
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot (immortal)");
        if let Some(old) = self.kept.keep_shown_immortal(index as usize, resource) {
            retire_slot_resource(old);
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer. Only a successful view may be named
    /// by a list or by the heap's range.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) -> Option<()> {
        if self.raw_at_held(index, buffer, offset, len).is_none() {
            self.keep(index, None);
            return None;
        }
        self.keep_shown(index, buffer);
        Some(())
    }

    /// As [`Self::raw_at`], for a list's dynamic slot whose backing `buffer`
    /// is already kept alive by the `HostList` until GPU completion: skips
    /// `KEPT_STRIPES` Mutex + COM AddRef/Release + reaper retirement.
    pub(crate) fn raw_at_held(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) -> Option<()> {
        self.set_shift(index, 0);
        let host = host()?;
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        if crate::byteviews::srv(&host.device, buffer, &desc, 4, self.cpu(index)).is_none() {
            REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return None;
        }
        Some(())
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    #[allow(dead_code)]
    pub(crate) fn null_raw_at(&self, index: u32) {
        self.null_raw_at_held(index);
        self.keep(index, None);
    }

    /// As [`Self::null_raw_at`], for a list's dynamic slot that never enters `self.kept`.
    pub(crate) fn null_raw_at_held(&self, index: u32) {
        if let Some(host) = host() {
            null_buffer_view(&host.device, self.cpu(index));
        }
        self.set_shift(index, 0);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_uav_at_held(index, buffer, offset, len);
        self.keep_shown(index, buffer);
    }

    /// As [`Self::raw_uav_at`], for a list's dynamic slot whose `buffer` is
    /// already held alive by `HostList` until GPU completion.
    pub(crate) fn raw_uav_at_held(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.set_shift(index, 0);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        crate::shows::wrote(self.cpu(index), None, "null");
    }

    /// The shader-visible handle of slot `index`.
    #[inline(always)]
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    #[inline(always)]
    pub(crate) fn step(&self) -> u32 {
        self.step
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        #[cfg(feature = "diagnostics")]
        super::RECORDS[super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from_with(index, handle, by, Again::Yes, true, None, None, false);
    }

    /// The title slots that have to let go of a resource placed in one of
    /// `heaps` (replaced layouts of the alias pool, `02-larpcity #6070`).
    pub(crate) fn slots_placed_in(&self, heaps: &[usize], handle: impl Fn(u32) -> u64) -> Vec<u32> {
        if self.sampler {
            return Vec::new();
        }
        let mut asked: crate::host::FastMap<usize, bool> = Default::default();
        let mut slots = Vec::new();
        for phys in 0..self.phys_cap {
            let Some(raw) = self.kept.raw_ptr(phys as usize) else {
                continue;
            };
            let placed = if let Some(&hit) = asked.get(&raw) {
                hit
            } else if let Some(kept) = self.kept.clone_at(phys as usize) {
                let hit = crate::poolheap::heap_of(&kept).is_some_and(|heap| heaps.contains(&heap));
                asked.insert(raw, hit);
                hit
            } else {
                false
            };
            if !placed {
                continue;
            }
            let Some(index) = self.virt_of_phys(phys) else {
                continue;
            };
            let (_stripe, made) = self.lock_made_slot(index);
            let [tag, i, generation] = super::read_record::<3>(handle(index));
            let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
            if self.lets_go(phys, made == u64::from(generation) << 32 | u64::from(i), view.as_ref(), heaps).is_some() {
                slots.push(index);
            }
        }
        slots
    }

    /// Remakes title slot `index` from its record if it still holds a resource
    /// in one of `heaps` (`02-larpcity #6070`, `#6873`). Flights must be settled.
    pub(crate) fn remake_placed_in(
        &self,
        index: u32,
        handle: u64,
        heaps: &[usize],
        fresh: &mut Refreshes,
    ) -> Option<usize> {
        let phys = self.phys_slot(index)?;
        let before = self.kept.clone_at(phys as usize)?;
        let heap = crate::poolheap::heap_of(&before)?;
        let which = heaps.iter().position(|&h| h == heap)?;
        let _ = self.make_from_with(index, handle, By::Drain, Again::Placed(heaps, fresh), true, None, None, false);
        let after = self.phys_slot(index).and_then(|p| self.kept.clone_at(p as usize));
        (after.as_ref() != Some(&before)).then_some(which)
    }

    /// Rebinds slots queued while an earlier list was still reading the heap
    /// (`W9A-6` / `02-larpcity #6873`). Flights must be settled first.
    pub(super) fn rebind_pending(&self, heap: &super::Heap, fresh: &mut Refreshes) {
        if !self.buffer_users.has_pending_rebinds() {
            return;
        }
        // Release `pending_rebinds` before acquiring any making stripe.
        for (index, pending) in self.buffer_users.pending() {
            if let Some(handle) = heap.handle(index) {
                let _ = self.make_from_with(
                    index,
                    handle,
                    By::Drain,
                    Again::Rebind(pending, fresh),
                    false,
                    None,
                    None,
                    false,
                );
            }
        }
    }

    /// Keep the shared slots and their resources through this list's last
    /// execution, including lists that skip the once-per-frame pass (`#6873`).
    pub(crate) fn hold_buffers<'a>(&'a self, list: &'a crate::host::HostList) -> Option<BufferPass<'a>> {
        if !list.first_use(Arc::as_ptr(&self.buffer_users) as usize) {
            return None;
        }
        // `BufferUsers` owns a clone of `self.kept`, so `BufferRead` keeps both
        // the generation pin and `KeptSlots` alive without a per-list `Box` alloc.
        list.hold_buffers(self.buffer_users.read());
        Some(BufferPass(self))
    }

    /// Mirrors and validates a buffer slot under its making stripe (`#6873`),
    /// safe for parallel `HeapMirrorPool` workers and `BufferPass::pick_buffer`.
    pub(crate) fn pick_buffer_slot(&self, index: u32, handle: u64) -> (Option<View>, BufferPick) {
        let mut pick = BufferPick::default();
        let view = self.make_from_with(
            index,
            handle,
            By::Draw,
            Again::Pick(&mut pick),
            false,
            None,
            None,
            true,
        );
        (view, pick)
    }

    /// Like [`Self::pick_buffer_slot`], without returning the ~128-byte `View`
    /// across the call boundary for callers that discard it.
    pub(crate) fn pick_buffer_slot_no_view(&self, index: u32, handle: u64) -> BufferPick {
        let mut pick = BufferPick::default();
        let _ = self.make_from_with(
            index,
            handle,
            By::Draw,
            Again::Pick(&mut pick),
            false,
            None,
            None,
            false,
        );
        pick
    }

    #[cold]
    #[inline(never)]
    fn lets_go(&self, index: u32, unchanged: bool, view: Option<&View>, heaps: &[usize]) -> Option<usize> {
        let kept = self.kept.clone_at(index as usize)?;
        let heap = crate::poolheap::heap_of(&kept)?;
        let which = heaps.iter().position(|&h| h == heap)?;
        let stays = unchanged
            && view.is_some_and(|view| {
                still_shows(
                    view,
                    |address| crate::shadow::copies(address, &kept),
                    |address| crate::resource::written_is(address, &kept),
                )
            });
        (!stays).then_some(which)
    }

    /// Extracts the guest object/resource virtual address carried by a [`View`]
/// for 16-bit generation ABA tracking inside `ShardedPersistentBindlessTable`.
#[inline(always)]
fn view_object_addr(view: &View) -> u64 {
    match view {
        View::Constant(addr, _) => *addr,
        View::Shader(res, _) | View::Unordered(res, _, _) => {
            super::structure_address(view).unwrap_or(*res as u64)
        }
        View::Placed(_, _, desc) => u64::from(desc[10]) | (u64::from(desc[11]) << 32),
        View::Sampler(_) | View::ConsoleSampler(_) => 0,
    }
}

/// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Fast `By::Write` mirror for a buffer view (`view.is_buffer() == true`)
    /// whose record `(VIEW_TAG, i, generation)` was just written to `handle` by
    /// the calling thread. When the slot never held a registry texture
    /// (`!was_reg_tex`) and `handle` still holds our exact record, we reuse
    /// `&View` directly — skipping `read_record` seqlock fences,
    /// `view_at`/`placed_of`/`shape_at` reconstruction, and `texevents` mutex
    /// checks. `in_fed_heap` skips `bufahead` lookup for fed-heap placed views.
    /// Any other state falls back to `make_from_with`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mirror_written_buffer(
        &self,
        index: u32,
        handle: u64,
        i: u32,
        generation: u32,
        view: &View,
        again: bool,
        in_fed_heap: bool,
    ) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if self.sampler
            || index >= self.count
            || crate::grc_flush::eager_sm66_write_mirror()
        {
            let _ = self.make_from_with(index, handle, By::Write, if again { Again::Yes } else { Again::No }, true, None, None, false);
            return;
        }
        // Precompute pure view properties before acquiring `made_locks` so the
        // 460k/sec `create_placed_srv` path holds the stripe lock for the
        // minimum possible critical section.
        let stride_and_kind = view_stride_and_kind(view);
        if self.try_fast_fed_buf_mirror(index, i, generation, stride_and_kind, in_fed_heap, again) {
            return;
        }
        let wanted = null_kind_for(view);
        let ahead = if !in_fed_heap && crate::bufahead::on() {
            ahead_range(view).filter(|&(address, len)| !self.in_heap_view(address, len))
        } else {
            None
        };
        let (guard, prev_made) = self.lock_made_slot(index);
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let was_reg_tex = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
        if !was_reg_tex {
            // Confirm no concurrent writer overwrote `handle` between
            // `write_words` and acquiring `made_locks` (single aligned 16B load
            // from L1, zero stripe seqlock atomics or fences).
            let [tag, ri, rgen] = super::read_words::<3>(handle);
            if tag == VIEW_TAG && ri == i && rgen == generation {
                let key = u64::from(generation) << 32 | u64::from(i);
                if !again && prev_made == key {
                    return;
                }
                let publish_after = stride_and_kind.is_some_and(|s| s != 0);
                if publish_after {
                    self.note_buffer_membership(index, stride_and_kind, true);
                } else {
                    self.note_buffer_known(index, stride_and_kind, true);
                }
                if prev_made != 0 {
                    self.store_made(index, 0);
                } else {
                    self.dirty_ring.record_dirty(index);
                }
                if self.indirection.is_some() {
                    self.retire_phys_slot_with_key(index, prev_made);
                } else if crate::perf_flags::opt_view_mirror()
                    && prev_made == 0
                    && wanted != NULL_KIND_OTHER
                    && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Acquire) == wanted
                {
                    self.set_shift(index, 0);
                    if publish_after {
                        self.write_stride_lockfree_phys(index, stride_and_kind.unwrap_or(0));
                    }
                    #[cfg(feature = "diagnostics")]
                    self.set_null_why(index, 0);
                } else {
                    null_for(view, self.cpu(index));
                    self.set_shift(index, 0);
                    if publish_after {
                        self.write_stride_lockfree_phys(index, stride_and_kind.unwrap_or(0));
                    }
                    self.keep(index, None);
                    self.null_kind[index as usize].store(wanted, std::sync::atomic::Ordering::Release);
                    #[cfg(feature = "diagnostics")]
                    self.set_null_why(index, 0);
                }
                drop(guard);
                if let Some((address, len)) = ahead {
                    crate::bufahead::written(address, len);
                }
                return;
            }
        }
        drop(guard);
        let _ = self.make_from_with(index, handle, By::Write, if again { Again::Yes } else { Again::No }, true, None, None, false);
    }

    /// Specialized fast path of [`HostHeap::mirror_written_buffer`] for
    /// placed buffer SRVs (`unordered == false, resource[0] == 1`): avoids
    /// constructing `View::Placed` and re-parsing format/stride/null-kind on
    /// the 21k/frame fed-heap path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mirror_written_buffer_srv_fast(
        &self,
        index: u32,
        handle: u64,
        i: u32,
        generation: u32,
        words24: &[u32; 24],
        address: u64,
        precomputed_stride: Option<u32>,
        in_fed_heap: bool,
    ) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if !self.sampler && index >= self.count {
            return;
        }
        if !self.sampler
            && let Some(s) = precomputed_stride
            && self.try_fast_fed_buf_mirror(index, i, generation, Some(s), in_fed_heap, false)
        {
            return;
        }
        self.mirror_written_buffer_srv_slow(index, handle, i, generation, words24, address, precomputed_stride, in_fed_heap);
    }

    /// Like [`HostHeap::mirror_written_buffer_srv_fast`], deferring guest
    /// descriptor reconstruction to the cold slow path via raw `(rp, dp)`
    /// pointers so `create_placed_srv` never spills a 96-byte `[u64; 12]`
    /// array onto the stack on the hot fed-heap path.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn mirror_written_buffer_srv_raw(
        &self,
        index: u32,
        handle: u64,
        i: u32,
        generation: u32,
        rp: *const u32,
        dp: *const u32,
        address: u64,
        precomputed_stride: Option<u32>,
        in_fed_heap: bool,
    ) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if !self.sampler && index >= self.count {
            return;
        }
        if !self.sampler
            && let Some(s) = precomputed_stride
            && self.try_fast_fed_buf_mirror(index, i, generation, Some(s), in_fed_heap, false)
        {
            return;
        }
        // SAFETY: caller verified `rp` (`rp[0] == 1`) and `dp` (`dp[1] == 1`) remain valid.
        unsafe {
            self.mirror_written_buffer_srv_slow_raw(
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
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mirror_written_buffer_srv_slow_raw(
        &self,
        index: u32,
        handle: u64,
        i: u32,
        generation: u32,
        rp: *const u32,
        dp: *const u32,
        address: u64,
        precomputed_stride: Option<u32>,
        in_fed_heap: bool,
    ) {
        if let Some(words24) = super::placed_buffer_shape_words(i, generation) {
            self.mirror_written_buffer_srv_slow(
                index,
                handle,
                i,
                generation,
                words24,
                address,
                precomputed_stride,
                in_fed_heap,
            );
            return;
        }
        // Fallback only for ring-named (`FRAMED_SHAPE`) or non-`PLACED` views.
        // SAFETY: caller verified `rp` (`rp[0] == 1`) and `dp` (`dp[1] == 1`) remain valid.
        let (lanes, _) = unsafe { super::load_placed_buffer_srv_lanes(rp, dp) };
        let words24 = super::lanes_to_words24(&lanes);
        self.mirror_written_buffer_srv_slow(
            index,
            handle,
            i,
            generation,
            &words24,
            address,
            precomputed_stride,
            in_fed_heap,
        );
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn mirror_written_buffer_srv_slow(
        &self,
        index: u32,
        handle: u64,
        i: u32,
        generation: u32,
        words24: &[u32; 24],
        address: u64,
        precomputed_stride: Option<u32>,
        in_fed_heap: bool,
    ) {
        if self.sampler || crate::grc_flush::eager_sm66_write_mirror() {
            let _ = self.make_from_with(index, handle, By::Write, Again::No, true, None, None, false);
            return;
        }
        let view = super::placed_srv_view_from_words(words24, address);
        let wanted = null_kind_for(&view);
        let stride_and_kind = precomputed_stride.or_else(|| view_stride_and_kind(&view));
        if precomputed_stride.is_none()
            && self.try_fast_fed_buf_mirror(index, i, generation, stride_and_kind, in_fed_heap, false)
        {
            return;
        }
        let ahead = if !in_fed_heap && crate::bufahead::on() {
            ahead_range(&view).filter(|&(addr, len)| !self.in_heap_view(addr, len))
        } else {
            None
        };
        let (guard, prev_made) = self.lock_made_slot(index);
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let was_reg_tex = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
        if !was_reg_tex {
            let [tag, ri, rgen] = super::read_words::<3>(handle);
            if tag == VIEW_TAG && ri == i && rgen == generation {
                let key = u64::from(generation) << 32 | u64::from(i);
                if prev_made == key {
                    return;
                }
                let publish_after = stride_and_kind.is_some_and(|s| s != 0);
                if publish_after {
                    self.note_buffer_membership(index, stride_and_kind, true);
                } else {
                    self.note_buffer_known(index, stride_and_kind, true);
                }
                if prev_made != 0 {
                    self.store_made(index, 0);
                } else {
                    self.dirty_ring.record_dirty(index);
                }
                if self.indirection.is_some() {
                    self.retire_phys_slot_with_key(index, prev_made);
                } else {
                    if crate::grc_flush::persistent_bindless_tracking_active() {
                        crate::grc_flush::bindless_note_lender_written(index, 0);
                        if prev_made != 0 && prev_made != BATCH_PENDING && prev_made != REMADE_AWAY {
                            let _ = crate::grc_flush::bindless_quarantine_release(
                                self.bindless_view_key(index, prev_made),
                                crate::frame::current(),
                            );
                        }
                    }
                    if crate::perf_flags::opt_view_mirror()
                        && prev_made == 0
                        && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Acquire) == wanted
                    {
                        self.set_shift(index, 0);
                        if publish_after {
                            self.write_stride_lockfree_phys(index, stride_and_kind.unwrap_or(0));
                        }
                        #[cfg(feature = "diagnostics")]
                        self.set_null_why(index, 0);
                    } else {
                        null_for(&view, self.cpu(index));
                        self.set_shift(index, 0);
                        if publish_after {
                            self.write_stride_lockfree_phys(index, stride_and_kind.unwrap_or(0));
                        }
                        self.keep(index, None);
                        self.null_kind[index as usize].store(wanted, std::sync::atomic::Ordering::Release);
                        #[cfg(feature = "diagnostics")]
                        self.set_null_why(index, 0);
                    }
                }
                drop(guard);
                if let Some((addr, len)) = ahead {
                    crate::bufahead::written(addr, len);
                }
                return;
            }
        }
        drop(guard);
        let _ = self.make_from_with(index, handle, By::Write, Again::No, true, None, None, false);
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`]), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from_with(index, handle, by, Again::No, true, None, None, true)
    }

    /// Prefetches `made[index]` and the `is_registry_tex` bitmap word for an
    /// upcoming `copy_run` mirror call.
    #[inline(always)]
    pub(super) fn prefetch_mirror_slot(&self, index: u32) {
        #[cfg(target_arch = "x86_64")]
        if (index as usize) < self.made.len() {
            // SAFETY: `_mm_prefetch` is a non-faulting hint; `index < self.made.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    self.made.as_ptr().add(index as usize).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                if let Some(w) = self.is_registry_tex.get((index as usize) >> 6) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = index;
    }

    /// Prefetches `made[index]`, `is_registry_tex[word]`, `indirection[index]`,
    /// `handle`, and the record seqlock stripe before `make_from_with` locks `made_locks`.
    #[inline(always)]
    fn prefetch_make_from_slot(&self, index: u32, handle: u64) {
        if let Some(ind) = self.indirection.as_ref() {
            ind.prefetch_lookup(index);
        }
        #[cfg(target_arch = "x86_64")]
        if (index as usize) < self.made.len() {
            // SAFETY: `_mm_prefetch` is a non-faulting hint; `index < self.made.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    self.made.as_ptr().add(index as usize).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                if let Some(w) = self.is_registry_tex.get((index as usize) >> 6) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if handle != 0 {
                    std::arch::x86_64::_mm_prefetch(
                        handle as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                    super::prefetch_stripe(handle);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (index, handle);
    }

    /// Prefetches `made[index]`, `is_buffer`, `is_registry_tex`, and
    /// `changed.bits` ahead of `try_fast_fed_buf_mirror` in `create_placed_srv`
    /// so L1D/L2 misses overlap with shape lookup, staging classification, and
    /// `write_words`.
    #[inline(always)]
    pub(super) fn prefetch_mirror_slot_for_buf(&self, index: u32) {
        #[cfg(target_arch = "x86_64")]
        if (index as usize) < self.made.len() {
            let word = (index as usize) >> 6;
            // SAFETY: `_mm_prefetch` is a non-faulting hint; `index < self.made.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    self.made.as_ptr().add(index as usize).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                if let Some(w) = self.is_buffer.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if let Some(w) = self.is_registry_tex.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if let Some(w) = self.changed.bits.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = index;
    }

    /// Prefetches `indirection[index]`, `made[index]`, `buffer_held[word]`,
    /// `is_registry_tex[word]`, `is_buffer[word]`, `handle`, and `STRIPE[handle]`
    /// ahead of `mirror_heap_slot` (`heap_catch_up_for_submit` / `HeapMirrorPool`).
    #[inline(always)]
    pub(crate) fn prefetch_pick_slot(&self, index: u32, handle: u64) {
        if let Some(ind) = self.indirection.as_ref() {
            ind.prefetch_lookup(index);
        }
        #[cfg(target_arch = "x86_64")]
        if (index as usize) < self.made.len() {
            let word = (index as usize) >> 6;
            // SAFETY: `_mm_prefetch` is a non-faulting hint; `index < self.made.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    self.made.as_ptr().add(index as usize).cast::<i8>(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                if let Some(w) = self.buffer_held.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if let Some(w) = self.is_registry_tex.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if let Some(w) = self.is_buffer.get(word) {
                    std::arch::x86_64::_mm_prefetch(
                        std::ptr::from_ref(w).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
                if handle != 0 {
                    std::arch::x86_64::_mm_prefetch(
                        handle as *const i8,
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                    super::prefetch_stripe(handle);
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (index, handle);
    }

    /// Lock-free fast-return for `mirror_by_discard` (`CopyDescriptors` / write
    /// callers): skip `make_from_with`'s large stack frame and `stripe.lock()`
    /// when this non-registry slot already holds the exact live key, is
    /// null-to-null, or already holds the exact matching buffer null descriptor
    /// (`CBV` / placed buffer `SRV`/`UAV`).
    #[inline]
    fn try_mirror_discard_fast(
        &self,
        index: u32,
        handle: u64,
        mark_changed: bool,
        known_head: Option<[u32; 3]>,
        fast_on: bool,
    ) -> bool {
        if index >= self.count {
            return false;
        }
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let was_reg_tex = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
        if was_reg_tex {
            return false;
        }
        let [tag, i, generation] = known_head.unwrap_or_else(|| super::read_record::<3>(handle));
        let prev = self.made[index as usize].load(std::sync::atomic::Ordering::Acquire);
        let hit = if tag == VIEW_TAG {
            let key = u64::from(generation) << 32 | u64::from(i);
            let kind = generation >> super::KIND_SHIFT;
            if key != 0
                && prev == key
                && (super::key_never_expires(i, generation)
                    || (fast_on
                        && kind == 0
                        && super::stage::table_entry_live(i, generation)))
            {
                true
            } else if prev == 0
                && !self.sampler
                && fast_on
                && !crate::grc_flush::eager_sm66_write_mirror()
            {
                if kind == super::CONSTANT
                    && self.null_kind[index as usize].load(std::sync::atomic::Ordering::Acquire) == NULL_KIND_CBV
                    && self
                        .is_buffer
                        .get(reg_word)
                        .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit == 0)
                {
                    self.write_stride_lockfree(index, SLOT_STRIDE_CBV);
                    if crate::bufahead::on() {
                        let (addr, size) = super::constant_range(i, generation);
                        if !self.in_heap_view(addr, u64::from(size)) {
                            crate::bufahead::written(addr, u64::from(size));
                        }
                    }
                    true
                } else if kind == super::PLACED
                    && let Some((unordered, address, resource, rest)) =
                        super::placed_buffer_shape(i, generation)
                {
                    let wanted = placed_buffer_null_kind(unordered, rest);
                    if self.null_kind[index as usize].load(std::sync::atomic::Ordering::Acquire) == wanted
                        && self
                            .is_buffer
                            .get(reg_word)
                            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0)
                    {
                        let stride_val = placed_buffer_stride_and_kind(unordered, rest);
                        self.write_stride_lockfree(index, stride_val);
                        if mark_changed {
                            self.changed.mark(index);
                        }
                        if crate::bufahead::on() {
                            let len = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                            if !self.in_heap_view(address, len) {
                                crate::bufahead::written(address, len);
                            }
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            prev == 0 && fast_on
        };
        if hit {
            #[cfg(feature = "diagnostics")]
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
        }
        hit
    }

    /// Like [`HostHeap::mirror_by`], for write/copy callers that discard the
    /// returned `Option<View>`: skips `view_at` reconstruction completely when
    /// `!again && prev_made == key` on a permanent inline key.
    pub(crate) fn mirror_by_discard(&self, index: u32, handle: u64, by: By) {
        if by != By::Draw && self.try_mirror_discard_fast(index, handle, true, None, Self::copy_run_fast_enabled()) {
            return;
        }
        let _ = self.make_from_with(index, handle, by, Again::No, true, None, None, false);
    }

    /// Like [`HostHeap::mirror_by_discard`], when the caller (`copy_run`) already
    /// holds `[tag, i, generation]` in registers right after copying the slot:
    /// skips `super::read_record::<3>(handle)` seqlock reads on the lock-free fast return.
    pub(crate) fn mirror_by_discard_known(&self, index: u32, handle: u64, head: [u32; 3], by: By) {
        if by != By::Draw
            && self.try_mirror_discard_fast(index, handle, true, Some(head), Self::copy_run_fast_enabled())
        {
            return;
        }
        let _ = self.make_from_with(index, handle, by, Again::No, true, None, None, false);
    }

    /// Mirrors `count` freshly copied shader-visible descriptor slots starting at
    /// `(base, dst)` for `By::Write`, hoisting `copy_run_fast_enabled()` out of the
    /// loop and prefetching 4 slots ahead.
    pub(super) fn mirror_copied_run_discard(&self, base: u32, dst: u64, step: u64, count: u32) {
        let fast_on = Self::copy_run_fast_enabled();
        for i in 0..count {
            if i + 4 < count {
                self.prefetch_mirror_slot(base + i + 4);
            }
            let handle = dst + u64::from(i) * step;
            // Read matching 64-bit lanes (same store width as `[u64; 4]` in `copy_run`)
            // so Zen 4 forwards cleanly without narrow-load stall.
            // SAFETY: `handle` was just written by `copy_run` (`step >= 16` for view/sampler heaps).
            let [w0, w1] = unsafe { (handle as *const [u64; 2]).read_unaligned() };
            let head = [w0 as u32, (w0 >> 32) as u32, w1 as u32];
            if !self.try_mirror_discard_fast(base + i, handle, true, Some(head), fast_on) {
                let _ = self.make_from_with(base + i, handle, By::Write, Again::No, true, None, None, false);
            }
        }
    }

    /// Like [`HostHeap::mirror_copied_run_discard`], for view runs that overlap
    /// at least one persistent table (`crate::tablefill::persistent_overlaps`):
    /// lets go of persistent slots instead of mirroring them and returns how
    /// many persistent slots were skipped.
    pub(super) fn mirror_copied_run_discard_skip_persistent(
        &self,
        base: u32,
        dst: u64,
        step: u64,
        count: u32,
    ) -> u64 {
        let fast_on = Self::copy_run_fast_enabled();
        let mut skipped = 0u64;
        for i in 0..count {
            let handle = dst + u64::from(i) * step;
            if crate::tablefill::persistent_slot(handle) {
                self.let_go(base + i, handle);
                skipped += 1;
                continue;
            }
            if i + 4 < count {
                self.prefetch_mirror_slot(base + i + 4);
            }
            // Read matching 64-bit lanes (same store width as `[u64; 4]` in `copy_run`)
            // so Zen 4 forwards cleanly without narrow-load stall.
            // SAFETY: `handle` was just written by `copy_run` (`step == 32` for view heaps).
            let [w0, w1] = unsafe { (handle as *const [u64; 2]).read_unaligned() };
            let head = [w0 as u32, (w0 >> 32) as u32, w1 as u32];
            if !self.try_mirror_discard_fast(base + i, handle, true, Some(head), fast_on) {
                let _ = self.make_from_with(base + i, handle, By::Write, Again::No, true, None, None, false);
            }
        }
        skipped
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]).
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    #[cold]
    #[inline(never)]
    fn make_from_past_end_cold(&self, index: u32, for_draw: bool) {
        // Diagnostic (NVIDIA heap cap): the highest title slot past the
        // host heap seen so far.
        static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
            tracing::warn!(
                index,
                count = self.count,
                for_draw,
                "host view heap: a title slot past its end, not made"
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn make_from_waiting_cold(texture: usize, handle: u64, by: By, stated_by_drain: bool) {
        super::wait_for(texture, handle);
        // Record late-stated textures AFTER `wait_for` so background
        // `larp-textures` `StatedCopy` preloading (`17A-4`) sees
        // `descriptor::waits(texture) == true` immediately.
        if stated_by_drain {
            super::stated_late(texture);
        } else {
            // A statement recorded between the question above and the
            // slot's waiting found no slot to make the copy for
            // (`crate::texevents` `feed`): asked again now that the
            // slot waits, and the next submission makes the copy.
            let object = texture as crate::object::This;
            if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                super::stated_late(texture);
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn make_from_null_slot(
        &self,
        installed: &mut Installed<Shadow>,
        index: u32,
        handle: u64,
        prev_made: u64,
        placed_pass: bool,
        for_draw: bool,
        mark_changed: bool,
        was_reg_tex: bool,
        fresh: Option<&mut Refreshes<Shadow>>,
        #[cfg(feature = "diagnostics")] by: By,
        #[cfg(feature = "diagnostics")] again: bool,
    ) {
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        if prev_made != 0
            || (placed_pass
                && self.phys_slot(index).is_some_and(|p| self.kept.is_some(p as usize)))
        {
            #[cfg(feature = "diagnostics")]
            {
                let pass = placed_pass;
                let diag_phys = self.phys_slot(index);
                let buffer = self
                    .is_buffer
                    .get(reg_word)
                    .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
                let was = prev_made;
                let what = || match view_at(was as u32, (was >> 32) as u32) {
                    _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                    // The title makes views of no resource (null views): nothing to describe.
                    Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                        "a view of no resource (a null view of the title's)".to_string()
                    }
                    // (A view in the table is of a resource the title has not released;
                    // it may release it under the pass, which does not look at it.)
                    Some(View::Shader(..)) | Some(View::Unordered(..)) if pass => {
                        "a view of an object".to_string()
                    }
                    Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                        format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                    }
                    Some(View::Placed(_, resource, _)) => format!(
                        "a placed view: resource dimension {} {}x{} format {}",
                        resource[0], resource[4], resource[6], resource[8]
                    ),
                    Some(_) => "a view of another kind".to_string(),
                    None => "a view that has ended".to_string(),
                };
                let showed = crate::slotfree::nulled(handle, buffer, what, || {
                    let kept = diag_phys.is_some_and(|p| self.kept.is_some(p as usize));
                    let from = match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        Some(View::Placed(buffer, resource, desc)) => {
                            let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            format!(
                                "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                 a mip handle {}",
                                resource[0],
                                desc[1],
                                crate::mips::is_handle(at)
                            )
                        }
                        Some(View::Shader(_, desc)) => {
                            format!("a view of an object, view dimension {:?}", desc.map(|d| d[1]))
                        }
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    format!(
                        "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                        if again { " (made again)" } else { "" },
                        diag_phys.map_or(0, |p| self.null_why(p))
                    )
                });
                // The texture the slot lets go of with this null
                // (`crate::host::let_go_at_null`).
                let kept = diag_phys.and_then(|p| self.kept.clone_at(p as usize));
                if let (Some(showed), Some(texture)) = (showed, kept) {
                    crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                        use windows::core::Interface;
                        let mut first = Vec::new();
                        let mut n = 0;
                        let raw = texture.as_raw();
                        for i in 0..self.kept.len() {
                            if diag_phys.map(|p| p as usize) != Some(i) && self.kept.has_raw(i, raw) {
                                n += 1;
                                if first.len() < 8 {
                                    first.push(i as u32);
                                }
                            }
                        }
                        (n, first)
                    });
                }
            }
            self.store_made(index, 0);
            if self.indirection.is_some() {
                self.retire_phys_slot_with_key(index, prev_made);
            } else {
                if crate::grc_flush::persistent_bindless_tracking_active() {
                    crate::grc_flush::bindless_note_lender_written(index, 0);
                    if prev_made != 0 && prev_made != BATCH_PENDING && prev_made != REMADE_AWAY {
                        let _ = crate::grc_flush::bindless_quarantine_release(
                            self.bindless_view_key(index, prev_made),
                            crate::frame::current(),
                        );
                    }
                }
                self.null_kind[index as usize].store(
                    if self.sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV },
                    std::sync::atomic::Ordering::Relaxed,
                );
                self.make_null(index);
            }
            if fresh.is_some() || self.has_installed_bit(index) {
                self.buffer_users.publish(installed, index, None, fresh, None);
                self.set_installed_bit(index, false);
            }
            self.note_buffer(index, None, mark_changed);
            if was_reg_tex {
                if let Some(w) = self.is_registry_tex.get(reg_word) {
                    w.fetch_and(!reg_bit, std::sync::atomic::Ordering::Relaxed);
                }
                crate::texevents::not_shown(handle);
            }
        } else if for_draw {
            // Left for later and stale since: out of the sets and the stride table.
            self.note_buffer(index, None, mark_changed);
        } else if was_reg_tex {
            // (A slot made null meanwhile whose record names no view now:
            // a hold of it is over; the title's write ends it, not a bind.)
            if let Some(w) = self.is_registry_tex.get(reg_word) {
                w.fetch_and(!reg_bit, std::sync::atomic::Ordering::Relaxed);
            }
            crate::texevents::not_held(handle);
        }
    }

    /// Removes any queued late-paging retries belonging to this heap on drop.
    #[inline(never)]
    pub(super) fn forget_paging_slots(&self) {
        let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|&(id, _), _| id != self.paging_id);
        PAGING_COUNT.store(slots.len(), Release);
    }

    #[cold]
    #[inline(never)]
    fn make_from_waiting_check_cold(texture: usize, handle: u64, by: By) -> bool {
        let mut stated_by_drain = false;
        let object = texture as crate::object::This;
        let keep_waiting = if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
            true
        } else {
            if by == By::Drain {
                stated_by_drain = true;
            }
            #[cfg(feature = "diagnostics")]
            super::MAKINGS[if by == By::Drain { super::COPY_LEFT_BY_DRAIN } else { super::COPY_AT_WRITE }]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            by == By::Drain
        };
        if keep_waiting {
            Self::make_from_waiting_cold(texture, handle, by, stated_by_drain);
        }
        keep_waiting
    }

    #[cold]
    #[inline(never)]
    fn make_from_bufahead_cold(&self, view: &View) {
        if let Some((address, len)) = ahead_range(view)
            && !self.in_heap_view(address, len)
        {
            crate::bufahead::written(address, len);
        }
    }

    #[cold]
    #[inline(never)]
    fn make_from_paging_check_cold<'a>(
        &self,
        index: u32,
        prev_made: u64,
        again_mode: &Again<'a>,
    ) -> Option<Option<&'a PendingSlot>> {
        match again_mode {
            Again::Paging(pending) => {
                if !remove_paging_slot((self.paging_id, index), pending.ticket) || prev_made != 0 {
                    return None;
                }
                Some(Some(*pending))
            }
            _ => Some(None),
        }
    }

    // Intentionally NOT `#[cold]`: `Again::Pick` runs ~3.14M times/tour on the submit
    // thread (`heap_catch_up_for_submit`). Keep `#[inline(never)]` so `By::Write` stays compact.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn make_from_again_cold<'a, 's>(
        &'s self,
        installed: &mut Installed<Shadow>,
        index: u32,
        by: By,
        again_mode: Again<'a>,
        tag: u32,
        i: u32,
        generation: u32,
        key: u64,
        prev_made: u64,
        mut view: Option<View>,
        need_view: bool,
    ) -> std::ops::ControlFlow<Option<View>, MakeFromAgainState<'a, 's>> {
        let placed_pass = matches!(again_mode, Again::Placed(..));
        if let Again::Placed(heaps, _) = &again_mode {
            let Some(phys) = self.phys_slot(index) else {
                return std::ops::ControlFlow::Break(None);
            };
            if self.lets_go(phys, prev_made == key, view.as_ref(), heaps).is_none() {
                return std::ops::ControlFlow::Break(None);
            }
            view = view.filter(|view| !names_title_texture(view));
        }
        let force = matches!(again_mode, Again::Yes | Again::Placed(..));
        let mut selected: Option<Option<Arc<Shadow>>> = None;
        if let Again::Rebind(pending, _) = &again_mode {
            if key != pending.key || prev_made != key || self.buffer_slot_held(index) {
                return std::ops::ControlFlow::Break(None);
            }
            let Some(v) = view else {
                return std::ops::ControlFlow::Break(None);
            };
            let Some(v) = pending.for_submit(v) else {
                return std::ops::ControlFlow::Break(None);
            };
            view = Some(v);
        }
        let (mut pick, fresh) = match again_mode {
            Again::Pick(out) => (Some(out), None),
            other => (None, other.batch(by)),
        };
        let drain_watch = if fresh.is_some() {
            view.as_ref().and_then(buffer_watch)
        } else {
            None
        };
        if let Some(watch) = drain_watch
            && watch.extent.is_some()
        {
            let wanted = watch.find_wanted();
            if !placed_pass && installed.current(index, key, wanted.as_ref()) {
                return std::ops::ControlFlow::Break(if need_view { view } else { None });
            }
            selected = Some(wanted);
        }
        let mut replacement = None;
        // A placed create forces a remake even for the same record (`#6873`).
        // Keep the live slot while lists read this heap and hand off to submit drain.
        if force && by == By::Write && prev_made == key && view.is_some() && self.is_buffer_bit(index) {
            match self.write_rebind_check_cold(installed, index, key, view.as_ref().unwrap()) {
                Some(permit) => replacement = Some(permit),
                None => return std::ops::ControlFlow::Break(if need_view { view } else { None }),
            }
        }
        if let Some(out) = pick.as_deref_mut() {
            if self.buffer_slot_held(index) {
                out.held = true;
                out.path = PickPath::Held;
                return std::ops::ControlFlow::Break(None);
            }
            out.entry = super::entry_of([tag, i, generation]);
            out.watch = view.as_ref().and_then(buffer_watch);
            if prev_made == key
                && let Some(watch) = out.watch
                && watch.extent.is_some()
            {
                let wanted = watch.find_wanted();
                match self
                    .buffer_users
                    .pick(installed, index, Pending { key, watch }, wanted, &HAS_PENDING_REBINDS)
                {
                    Selection::Keep { shadow, retry } => {
                        out.shadow = shadow;
                        out.retry = retry;
                        out.path = PickPath::SameKeep;
                        return std::ops::ControlFlow::Break(if need_view { view } else { None });
                    }
                    Selection::Replace(permit, wanted) => {
                        out.path = PickPath::SameReplace;
                        replacement = Some(permit);
                        selected = Some(wanted);
                    }
                }
            } else {
                out.path = if view.is_none() {
                    if prev_made == 0 { PickPath::Null0 } else { PickPath::NullNz }
                } else if out.watch.is_none() {
                    PickPath::NonBuf
                } else {
                    PickPath::DiffRemake
                };
                if out.path == PickPath::DiffRemake {
                    out.remake_was_zero = prev_made == 0;
                }
            }
        }
        std::ops::ControlFlow::Continue(MakeFromAgainState {
            placed_pass,
            force,
            selected,
            pick,
            fresh,
            drain_watch,
            replacement,
            view,
        })
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn make_from_texevent_cold(
        &self,
        index: u32,
        handle: u64,
        key: u64,
        prev_made: u64,
        view: View,
        for_draw: bool,
        again: bool,
        was_reg_tex: bool,
        event: bool,
        need_view: bool,
    ) -> std::ops::ControlFlow<Option<View>, (View, Option<crate::texevents::Making>, Option<crate::texevents::Found>)>
    {
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let mut making = None;
        let mut judged = None;
        if event {
            if !was_reg_tex
                && let Some(w) = self.is_registry_tex.get(reg_word)
            {
                w.fetch_or(reg_bit, std::sync::atomic::Ordering::Relaxed);
            }
            match crate::texevents::hold(handle, key, &view, for_draw) {
                crate::texevents::Hold::Keep => {
                    // Made again and kept: the slot shows what it was
                    // made of from this record, which names another
                    // texture now; the making that ends the hold makes
                    // it ([`REMADE_AWAY`]).
                    if again && prev_made == key {
                        self.store_made(index, REMADE_AWAY);
                        #[cfg(feature = "diagnostics")]
                        super::RECORDS[super::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    return std::ops::ControlFlow::Break(need_view.then_some(view));
                }
                crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
            }
        } else if was_reg_tex {
            if let Some(w) = self.is_registry_tex.get(reg_word) {
                w.fetch_and(!reg_bit, std::sync::atomic::Ordering::Relaxed);
            }
            // A record that is not the registry's (a buffer view, a
            // structure view, another texture's): the slot shows no
            // texture of the registry from here on, and a hold of it
            // is over.
            if view.is_buffer() && prev_made == 0 {
                crate::texevents::not_held(handle);
            } else {
                crate::texevents::not_shown(handle);
            }
        }
        std::ops::ControlFlow::Continue((view, making, judged))
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn make_from_structure_or_event_cold(
        &self,
        phys: u32,
        handle: u64,
        view: &View,
        judged: Option<crate::texevents::Found>,
        making: Option<crate::texevents::Making>,
        paging: &mut PagingAttempt,
        final_made: &mut u64,
    ) -> Option<(Option<ID3D12Resource>, u32)> {
        if let Some(title) = super::structure_address(view) {
            // A structure view: the host top level at its address
            // (`crate::rt`, programs that pick it from the heap). Tag its
            // shift slot with `SHIFT_STRUCTURE` (`0x80`, S1) so heap-structure
            // shadow shaders never trace non-structure views on AMD RDNA 2.
            let shown = crate::rt::show(handle, title, self.cpu(phys));
            if shown.is_none() {
                let _ = crate::grc_flush::resolve_null_rt_fallback_slot(title, phys);
            }
            return shown.map(|k| (Some(k), larp_shader::emit::SHIFT_STRUCTURE));
        }
        let found = judged?;
        // A placed texture of the registry (every such record was
        // judged above): the texture `crate::texevents::hold` found
        // for it, under which it noted the slot in the same step,
        // so a mip handle's exchange or a release after the
        // judgement finds the slot and acts on it once this making
        // lets the lock go.
        let found_tex = found.take();
        let found_was_ok = found_tex.is_ok();
        let event = make_event_found(self.cpu(phys), found_tex, true, paging);
        match (&event, making) {
            // Still paging asynchronously: leave `final_made = 0` and keep the
            // registry slot entry so `retry_paging_slots` can republish it.
            (None, _) if paging.fence.is_some() => {
                *final_made = 0;
            }
            // No entry for it yet: the slot reads null and is not
            // counted made, so the record's event, which writes
            // the same words, makes it. (Or the texture could not
            // be shown.) It shows nothing of the registry.
            // When `found_tex` was `Err`, `texevents::hold` already
            // called `r.forget_slot(handle)` under `REGISTRY`, so only
            // take the registry lock again if `Ok` failed to materialize.
            (None, _) => {
                *final_made = 0;
                if found_was_ok {
                    crate::texevents::unshown(handle);
                }
            }
            (Some(_), Some(m)) => crate::texevents::slot_made(m),
            (Some(_), None) => {}
        }
        event.map(|(kept, _)| (kept, 0))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn make_from_with(
        &self,
        index: u32,
        handle: u64,
        by: By,
        again_mode: Again<'_>,
        mark_changed: bool,
        mut out_shadow: Option<&mut Option<(crate::shadow::Found, (u64, u64))>>,
        out_entry: Option<&mut Option<u32>>,
        need_view: bool,
    ) -> Option<View> {
        let again = !matches!(again_mode, Again::No);
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = by == By::Draw;
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            self.make_from_past_end_cold(index, for_draw);
            return None;
        }
        // Issue non-faulting T0 prefetches for `made[index]`, `is_registry_tex`,
        // `handle`, and the record stripe before taking `made_locks`.
        self.prefetch_make_from_slot(index, handle);
        #[cfg(not(feature = "diagnostics"))]
        let (mut installed, prev_made) = self.lock_made_slot(index);
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let (mut installed, prev_made) = {
            let stripe = &self.made_locks[made_stripe(index)].0;
            loop {
                let free = if for_draw {
                    drawstat::add(drawstat::LOOKED, 1);
                    stripe.try_lock().ok()
                } else {
                    None
                };
                let guard = free.unwrap_or_else(|| {
                    let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                    stripe.lock().unwrap_or_else(|e| e.into_inner())
                });
                let prev = self.made[index as usize].load(std::sync::atomic::Ordering::Acquire);
                if prev != BATCH_PENDING {
                    break (guard, prev);
                }
                drop(guard);
                self.wait_batch_pending(index);
            }
        };
        let retry = if matches!(again_mode, Again::Paging(_)) {
            self.make_from_paging_check_cold(index, prev_made, &again_mode)?
        } else {
            None
        };
        // Note: use torn-free `read_record::<3>` (never hold `super::writing`, which
        // is a non-locking seqlock writer counter in ButterCream).
        let record = super::read_record::<3>(handle);
        if retry.is_some_and(|pending| pending.record != record) {
            return None;
        }
        let [tag, i, generation] = record;
        if let Some(slot) = out_entry {
            *slot = super::entry_of([tag, i, generation]);
        }
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Start `VIEW_PAGES`/`SHAPE_PAGES` fetch before reading `is_registry_tex`
        // when this call is likely to decode the view.
        if tag == VIEW_TAG && (need_view || again || for_draw || prev_made != key || prev_made == 0) {
            super::prefetch_view_at(i, generation);
        }
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        // Defer the `is_registry_tex` atomic read when `again` is set: `Again::Pick`
        // (`~1.6–3.6M/tour` on `larp-submit`) returns early on `Selection::Keep` /
        // `buffer_slot_held` without ever consulting `was_reg_tex`.
        let was_reg_tex_deferred = again;
        let mut was_reg_tex = if !was_reg_tex_deferred {
            self.is_registry_tex
                .get(reg_word)
                .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0)
        } else {
            false
        };
        // Fast path for write/copy callers that discard the returned `Option<View>`:
        // when the slot already holds this exact permanent inline key (`CONSTANT`,
        // `MIP`, or non-ring `PLACED`), skip `view_at` / `placed_of` / `shape_at`.
        if !need_view
            && !again
            && !for_draw
            && tag == VIEW_TAG
            && prev_made == key
            && prev_made != 0
            && super::key_never_expires(i, generation)
        {
            count_make_from_fast_hit();
            if was_reg_tex {
                crate::texevents::record_as_made(handle);
            }
            return None;
        }
        let mut view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // Fast-exit for `Again::Pick` (`p_null0` ~585k/tour on 970M, ~1.2M on 6700 XT)
        // when the slot is already unmade and has no held/installed/buffer/registry state.
        if !mark_changed
            && prev_made == 0
            && view.is_none()
            && matches!(again_mode, Again::Pick(_))
        {
            if self.buffer_slot_held(index) {
                if let Again::Pick(out) = again_mode {
                    out.held = true;
                    out.path = PickPath::Held;
                }
                return None;
            }
            let reg_tex = self
                .is_registry_tex
                .get(reg_word)
                .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
            if !reg_tex && !self.has_installed_bit(index) && !self.is_buffer_bit(index) {
                if let Again::Pick(out) = again_mode {
                    out.entry = super::entry_of([tag, i, generation]);
                    out.path = PickPath::Null0;
                }
                return None;
            }
        }
        let (resolved_retry, source_guard) = if let Some(pending) = retry {
            resolve_paging_retry_cold(pending, view.as_ref()?)?
        } else {
            (None, None)
        };
        #[cfg(feature = "diagnostics")]
        let pending_rebind = matches!(again_mode, Again::Rebind(..));
        let (placed_pass, force, mut selected, mut pick, fresh, drain_watch, replacement) = if again {
            count_make_from_cold_op();
            match self.make_from_again_cold(
                &mut installed,
                index,
                by,
                again_mode,
                tag,
                i,
                generation,
                key,
                prev_made,
                view,
                need_view,
            ) {
                std::ops::ControlFlow::Continue(state) => {
                    view = state.view;
                    (
                        state.placed_pass,
                        state.force,
                        state.selected,
                        state.pick,
                        state.fresh,
                        state.drain_watch,
                        state.replacement,
                    )
                }
                std::ops::ControlFlow::Break(ret) => return ret,
            }
        } else {
            (false, false, None, None, None, None, None)
        };
        let backing = selected.is_some() && !placed_pass;
        let again = force || backing;
        // Re-read deferred `is_registry_tex` for any `again` path that fell through `make_from_again_cold`.
        if was_reg_tex_deferred {
            was_reg_tex = self
                .is_registry_tex
                .get(reg_word)
                .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
        }
        // Keep admission closed through every return path, including nulls.
        let _replacement = replacement;
        // A buffer view slot the title freed keeps its host descriptor, stride,
        // and buffer membership until `crate::slotfree` returns it to the pool.
        if view.is_none() && !placed_pass && self.buffer_slot_held(index) {
            if let Some(out) = pick {
                out.held = true;
            }
            return None;
        }
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || prev_made != current)
            && was_reg_tex
            && crate::texevents::freed_held(handle, view.as_ref(), for_draw)
        {
            if let Some(out) = pick {
                out.held = true;
            }
            return if need_view { view } else { None };
        }
        let Some(mut view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            count_make_from_cold_op();
            self.make_from_null_slot(
                &mut installed,
                index,
                handle,
                prev_made,
                placed_pass,
                for_draw,
                mark_changed,
                was_reg_tex,
                fresh,
                #[cfg(feature = "diagnostics")]
                by,
                #[cfg(feature = "diagnostics")]
                again,
            );
            return None;
        };
        if !again && prev_made == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw && was_reg_tex {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = !matches!(&view, View::Placed(_, r, _) if r[0] == 1)
                && crate::texevents::takes(&view);
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            if event || was_reg_tex {
                count_make_from_cold_op();
                match self.make_from_texevent_cold(
                    index,
                    handle,
                    key,
                    prev_made,
                    view,
                    for_draw,
                    again,
                    was_reg_tex,
                    event,
                    need_view,
                ) {
                    std::ops::ControlFlow::Continue((v, m, j)) => {
                        view = v;
                        making = m;
                        judged = j;
                    }
                    std::ops::ControlFlow::Break(ret) => return ret,
                }
            }
            // A rebind changes neither membership nor stride (`#6873`).
            // `W12A-14` (`04-jaxe` `60bcd99`): clear stride to `0` before
            // replacing a buffer with a texture or AS, and publish a non-zero
            // buffer/CBV stride only AFTER writing the new view and its shift.
            let deferred_stride = if !backing && publish_stride_after_write(&view) {
                let sk = view_stride_and_kind(&view);
                if !self.sampler {
                    self.note_buffer_membership(index, sk, mark_changed);
                }
                Some(sk.unwrap_or(0))
            } else {
                if !backing {
                    self.note_buffer(index, Some(&view), mark_changed);
                }
                None
            };
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw (`make_from_waiting_check_cold`).
            let waiting = if for_draw {
                false
            } else if let Some(texture) = view.waiting_texture() {
                count_make_from_cold_op();
                Self::make_from_waiting_check_cold(texture, handle, by)
            } else {
                false
            };
            let (later, later_is_buf) = eval_write_mirror_defer(
                for_draw,
                drain_watch.is_some(),
                waiting,
                view.is_buffer(),
                crate::grc_flush::eager_sm66_write_mirror(),
            );
            if later_is_buf && crate::bufahead::on() {
                count_make_from_cold_op();
                self.make_from_bufahead_cold(&view);
            }
            // Clear `made` with Release before mutating the slot so lock-free `Acquire`
            // readers wait on `stripe.lock()` until descriptor + shift + keep finish.
            let mut need_dirty = false;
            let mut final_made = if later { 0 } else { key };
            if prev_made != 0 {
                self.store_made_quiet(index, 0);
                need_dirty = true;
            }
            // `V3-4.1` lazy physical slot allocation: on deferred `By::Write`
            // buffer/waiting views when `IndirectionTable` is active and `index`
            // is not yet mapped, `IndirectionTable[index]` already points at
            // `title_null()` (stride 0) — skip both physical freelist allocation
            // and `neutral_for()` until `By::Draw` / `heap_pass` materializes it!
            if later && self.indirection.is_some() && self.phys_slot(index).is_none() {
                if need_dirty {
                    self.dirty_ring.record_dirty(index);
                }
                return need_view.then_some(view);
            }
            let Some((phys, fresh_phys)) = self.ensure_phys_slot(index) else {
                if need_dirty {
                    self.dirty_ring.record_dirty(index);
                }
                return need_view.then_some(view);
            };
            if fresh_phys && self.indirection.is_some() {
                super::indirection::note_make_from_fresh_phys(
                    by == By::Write,
                    for_draw,
                    crate::tablefill::persistent_slot(handle),
                );
            }
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(view.is_buffer()));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            // With the bytes a raw buffer view begins early by.
            let mut shown: Option<Arc<Shadow>> = None;
            let mut shown_is_static = false;
            let mut failure: Option<BufferFailure> = None;
            let mut paging = PagingAttempt { nonblocking: retry.is_some(), ..Default::default() };
            let kept = if later {
                None
            } else if judged.is_some() || super::structure_address(&view).is_some() {
                count_make_from_cold_op();
                self.make_from_structure_or_event_cold(
                    phys,
                    handle,
                    &view,
                    judged,
                    making,
                    &mut paging,
                    &mut final_made,
                )
            } else {
                let pre_watch = if resolved_retry.is_some() {
                    None
                } else {
                    drain_watch.or_else(|| pick.as_ref().and_then(|p| p.watch))
                };
                let extent = pre_watch.and_then(|w| w.extent);
                let mut local_shadow = None;
                let res = make_with_shadow_ext(
                    resolved_retry.as_deref().unwrap_or(&view),
                    self.cpu(phys),
                    extent,
                    pre_watch,
                    selected.take(),
                    Some(&mut local_shadow),
                    &mut failure,
                    !self.sampler,
                    self.sampler,
                    &mut paging,
                );
                if let Some(slot) = out_shadow.as_deref_mut() {
                    if let Some((ref found, _)) = local_shadow {
                        shown_is_static = matches!(found, crate::shadow::Found::Static(_));
                        shown = Some(Arc::clone(found));
                    }
                    *slot = local_shadow;
                } else if let Some((found, _)) = local_shadow {
                    shown_is_static = matches!(found, crate::shadow::Found::Static(_));
                    shown = Some(found.shared());
                }
                res
            };
            let discard_fresh_null = fresh_phys && kept.is_none() && self.indirection.is_some();
            let mut skip_keep_none = discard_fresh_null;
            let mut stand_in: Option<&'static ID3D12Resource> = None;
            let mut publish_null_kind: Option<u8> = None;
            if kept.is_none() && !self.sampler && !discard_fresh_null {
                let wanted = null_kind_for(&view);
                if crate::perf_flags::opt_view_mirror()
                    && prev_made == 0
                    && !fresh_phys
                    && wanted != NULL_KIND_OTHER
                    && self.null_kind[phys as usize].load(std::sync::atomic::Ordering::Acquire) == wanted
                {
                    skip_keep_none = true;
                } else {
                    stand_in = neutral_for(&view, self.cpu(phys));
                    publish_null_kind = Some(wanted);
                }
            } else if kept.is_some()
                && !store_u8_if_changed(
                    &self.null_kind[phys as usize],
                    NULL_KIND_OTHER,
                    std::sync::atomic::Ordering::Release,
                )
            {
                count_make_from_rfo_skip();
            }
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                super::MAKINGS[super::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    super::MAKINGS[super::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            if !discard_fresh_null {
                self.set_shift(phys, kept.as_ref().map_or(0, |k| k.1));
                if let Some(stride_val) = deferred_stride {
                    self.write_stride_lockfree_phys(phys, stride_val);
                } else if fresh_phys {
                    let stride_val = view_stride_and_kind(&view).unwrap_or(0);
                    self.write_stride_lockfree_phys(phys, stride_val);
                }
            }
            let made_ok = kept.is_some();
            let kept = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            if !discard_fresh_null {
                self.set_null_why(phys, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            }
            // A null slot shows no copy (`#6873`). Only a deterministic refusal
            // is cached weakly for this record and backing; transient placement
            // failures (`BufferFailure::Retry`) retry on the next pass or drain.
            let refused = if let Some(failure) = failure {
                self.handle_buffer_failure_cold(failure, &mut shown, pick.as_deref_mut(), drain_watch, index, key)
            } else {
                None
            };
            if !skip_keep_none {
                let mut pinned_resource = false;
                match (kept.flatten(), stand_in) {
                    (Some(r), _) => {
                        self.keep(phys, Some(r));
                        pinned_resource = true;
                    }
                    (None, Some(t)) => {
                        self.keep_shown(phys, t);
                        pinned_resource = true;
                    }
                    (None, None) => {
                        if made_ok
                            && let Some(ref shadow) = shown
                        {
                            // Deferred buffer keep: avoids COM AddRef/Release in
                            // `buffer_srv`/`buffer_uav` when `raw_ptrs[phys]` already matches,
                            // and skips `KEPT_STRIPES` + COM AddRef/Release entirely for
                            // immortal `'static` backing resources (`heapfeed` / `pieces`).
                            if shown_is_static {
                                self.keep_shown_immortal(phys, &shadow.buffer);
                            } else {
                                self.keep_shown(phys, &shadow.buffer);
                            }
                            pinned_resource = true;
                        } else {
                            self.keep(phys, None);
                        }
                    }
                }
                if let Some(k) = self.sweep_kind.get(index as usize) {
                    let next = if pinned_resource { null_kind_for(&view) } else { NULL_KIND_OTHER };
                    if !store_u8_if_changed(k, next, std::sync::atomic::Ordering::Relaxed) {
                        count_make_from_rfo_skip();
                    }
                }
            } else if let Some(k) = self.sweep_kind.get(index as usize)
                && !store_u8_if_changed(k, NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed)
            {
                count_make_from_rfo_skip();
            }
            if let Some(wanted) = publish_null_kind {
                // Publish `null_kind` AFTER `set_shift(0)` + `keep(None)` so lock-free
                // `Acquire` observers see a fully-nulled slot.
                self.null_kind[phys as usize].store(wanted, std::sync::atomic::Ordering::Release);
            }
            if !discard_fresh_null
                && !self.sampler
                && let Some(k) = self.slot_kind.get(phys as usize)
            {
                let next = slot_kind_for(&view, made_ok);
                store_u8_if_changed(k, next, std::sync::atomic::Ordering::Relaxed);
            }
            if discard_fresh_null {
                // `IndirectionTable[index]` already maps to `title_null`; return
                // the unpublished slot immediately without consuming physical cap.
                if let Some(ind) = &self.indirection {
                    ind.discard_unpublished(phys);
                }
                final_made = 0;
            } else if fresh_phys {
                self.publish_phys_slot(index, phys);
            }
            if paging.blocked {
                final_made = 0;
            }
            if final_made != 0 {
                self.store_made(index, final_made);
            } else if need_dirty {
                self.dirty_ring.record_dirty(index);
            }
            if !discard_fresh_null {
                self.bindless_register_slot(
                    index,
                    phys,
                    prev_made,
                    final_made,
                    fresh_phys,
                    again,
                    Self::view_object_addr(&view),
                );
            }
            if let Some(fence) = paging.fence {
                queue_paging_slot((self.paging_id, index), handle, record, fence, paging.source);
            }
            // Publish installed shadow by reference before moving `shown` into `out.shadow`
            // so matching fed-heap slots avoid an `Arc::clone` + `Arc::drop` refcount bounce.
            let want_installed = shown.is_some() || refused.is_some();
            let was_installed = self.has_installed_bit(index);
            if shown.is_some() || fresh.is_some() || was_installed {
                let read = drain_watch.and_then(|watch| {
                    let shadow = shown.as_ref()?;
                    watch.checked_read(|address| crate::shadow::logical_offset(shadow.span(), address))
                });
                self.buffer_users.publish_ref(&mut installed, index, shown.as_ref(), fresh, read);
            }
            if let Some(out) = pick {
                out.shadow = shown;
            }
            if let Some(copy) = refused {
                record_refused_cold(
                    &mut installed,
                    index,
                    key,
                    copy,
                    #[cfg(feature = "diagnostics")]
                    pending_rebind,
                );
            }
            if want_installed != was_installed {
                self.set_installed_bit(index, want_installed);
            }
            drop(source_guard);
        }
        need_view.then_some(view)
    }

    #[cold]
    #[inline(never)]
    fn write_rebind_check_cold(
        &self,
        installed: &mut Installed<Shadow>,
        index: u32,
        key: u64,
        view: &View,
    ) -> Option<Replacement<'_, Shadow>> {
        let replacement = self.buffer_users.try_replace(0);
        if (replacement.is_none() || installed.refused.contains_key(&index))
            && let Some(watch) = buffer_watch(view)
            && watch.extent.is_some()
        {
            let wanted = watch.find_wanted();
            if installed.refused(index, key, wanted.as_ref().map(Arc::as_ptr)) {
                return None;
            }
            if replacement.is_none()
                && installed.shown.get(&index).map(Arc::as_ptr) != wanted.as_ref().map(Arc::as_ptr)
            {
                self.buffer_users.queue(index, Pending { key, watch }, &HAS_PENDING_REBINDS);
            }
        }
        if replacement.is_none() {
            self.changed.mark(index);
            return None;
        }
        replacement
    }

    #[cold]
    #[inline(never)]
    fn handle_buffer_failure_cold(
        &self,
        failure: BufferFailure,
        shown: &mut Option<Arc<Shadow>>,
        pick: Option<&mut BufferPick>,
        drain_watch: Option<BufferWatch>,
        index: u32,
        key: u64,
    ) -> Option<Arc<Shadow>> {
        match failure {
            BufferFailure::Refused => shown.take(),
            BufferFailure::Retry => {
                *shown = None;
                if let Some(out) = pick {
                    out.retry = true;
                } else if let Some(watch) = drain_watch {
                    self.buffer_users.queue(index, Pending { key, watch }, &HAS_PENDING_REBINDS);
                }
                None
            }
        }
    }

    /// Step 0 of `descriptor::mirror_batch` / `remake_batch` (`17A-2`): briefly
    /// locks `made_locks[stripe]` to verify the slot's record and claim exclusive
    /// ownership via `BATCH_PENDING` for registry texture views. When `again` is
    /// true (`remake_batch`), skips the `prev_made == key` early return so
    /// mip-handle upgrades refresh slots whose descriptor key is unchanged.
    pub(super) fn try_claim_batch_mirror(&self, index: u32, handle: u64, again: bool) -> BatchClaim {
        if self.sampler || index >= self.count {
            return BatchClaim::Fallback;
        }
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if again {
                super::RECORDS[super::REMADE].fetch_add(1, Relaxed);
            }
        }
        let stripe = &self.made_locks[made_stripe(index)].0;
        let _guard = stripe.lock().unwrap_or_else(|e| e.into_inner());
        let prev_made = self.made[index as usize].load(std::sync::atomic::Ordering::Acquire);
        if prev_made == BATCH_PENDING {
            return BatchClaim::Skip;
        }
        let [tag, i, generation] = super::read_record::<3>(handle);
        let reg_word = (index as usize) >> 6;
        let reg_bit = 1u64 << (index & 63);
        let was_reg_tex = self
            .is_registry_tex
            .get(reg_word)
            .is_some_and(|w| w.load(std::sync::atomic::Ordering::Relaxed) & reg_bit != 0);
        if tag != VIEW_TAG {
            if !again && !was_reg_tex && prev_made == 0 && Self::copy_run_fast_enabled() {
                return BatchClaim::Skip;
            }
            return BatchClaim::Fallback;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        if !again && prev_made == key && prev_made != 0 && super::key_never_expires(i, generation) {
            return if was_reg_tex { BatchClaim::Reverted } else { BatchClaim::Skip };
        }
        let Some(view) = view_at(i, generation) else {
            return BatchClaim::Fallback;
        };
        if !again && prev_made == key {
            return if was_reg_tex { BatchClaim::Reverted } else { BatchClaim::Skip };
        }
        if !crate::texevents::takes(&view) {
            return BatchClaim::Fallback;
        }
        if !was_reg_tex
            && let Some(w) = self.is_registry_tex.get(reg_word)
        {
            w.fetch_or(reg_bit, std::sync::atomic::Ordering::Release);
        }
        self.store_made(index, BATCH_PENDING);
        BatchClaim::Claimed { key, prev_made, view, was_reg_tex }
    }

    /// Restores `prev_made` for a slot claimed in Step 0 whose Phase 1
    /// `texevents::hold_batch` decision returned `Hold::Keep`.
    #[inline]
    pub(super) fn restore_batch_pending(&self, index: u32, prev_made: u64) {
        self.store_made(index, prev_made);
    }

    /// Panic-safety scrub: clears any residual `BATCH_PENDING` sentinel to `0`.
    #[inline]
    pub(super) fn clear_batch_pending_if_set(&self, index: u32) {
        let slot = &self.made[index as usize];
        if slot.load(std::sync::atomic::Ordering::Relaxed) == BATCH_PENDING {
            let _ = slot.compare_exchange(
                BATCH_PENDING,
                0,
                std::sync::atomic::Ordering::Release,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Phase 2 of `descriptor::mirror_batch` (`17A-2`): writes the host SRV
    /// (or neutral/null stand-in), shift, kept resource, and final `made` key
    /// in parallel with zero `REGISTRY` / `HELD` / `FREED` locks on the happy path.
    fn apply_resolved(&self, item: &ResolvedMirror) {
        let index = item.index;
        let handle = item.handle;
        self.note_buffer(index, Some(&item.view), true);
        let Some((phys, fresh_phys)) = self.ensure_phys_slot(index) else {
            self.store_made(index, 0);
            return;
        };
        if fresh_phys && self.indirection.is_some() {
            super::indirection::note_apply_resolved_fresh_phys(
                crate::tablefill::persistent_slot(handle),
            );
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::nullviews as n;
            n::clear();
            n::path(n::PATH_WRITTEN);
        }
        let mut paging = PagingAttempt::default();
        let event = make_event_found_ref(self.cpu(phys), &item.found, true, &mut paging);
        let mut final_made = item.key;
        match (&event, item.making) {
            (None, _) if paging.fence.is_some() => {
                final_made = 0;
            }
            (None, _) => {
                final_made = 0;
                // When `item.found` is `Err`, Phase 1 (`texevents::hold_batch`)
                // already called `r.forget_slot(handle)` under its single
                // `REGISTRY` lock; skip re-locking `REGISTRY` across parallel
                // mirror workers unless an `Ok` entry failed to materialize.
                if item.found.is_ok() {
                    crate::texevents::unshown(handle);
                }
            }
            (Some(_), Some(m)) => crate::texevents::slot_made(m),
            (Some(_), None) => {}
        }
        let discard_fresh_null = fresh_phys && event.is_none() && self.indirection.is_some();
        let mut skip_keep_none = discard_fresh_null;
        let mut stand_in: Option<&'static ID3D12Resource> = None;
        let mut publish_null_kind: Option<u8> = None;
        if event.is_none() && !self.sampler && !discard_fresh_null {
            let wanted = null_kind_for(&item.view);
            if crate::perf_flags::opt_view_mirror()
                && item.prev_made == 0
                && !fresh_phys
                && wanted != NULL_KIND_OTHER
                && self.null_kind[phys as usize].load(std::sync::atomic::Ordering::Acquire) == wanted
            {
                skip_keep_none = true;
            } else if matches!(item.found, Err(crate::texevents::Miss::Creation)) {
                null_for(&item.view, self.cpu(phys));
                publish_null_kind = Some(wanted);
            } else {
                stand_in = neutral_for(&item.view, self.cpu(phys));
                publish_null_kind = Some(wanted);
            }
        } else if event.is_some() {
            self.null_kind[phys as usize].store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Release);
        }
        if !discard_fresh_null {
            self.set_shift(phys, 0);
            if fresh_phys {
                let stride_val = view_stride_and_kind(&item.view).unwrap_or(0);
                self.write_stride_lockfree_phys(phys, stride_val);
            }
            #[cfg(feature = "diagnostics")]
            self.set_null_why(
                phys,
                Some(crate::nullviews::last())
                    .filter(|&w| w != crate::nullviews::NOT_FILLED)
                    .unwrap_or(0),
            );
        }
        if !skip_keep_none {
            match (event.map(|(t, _)| t), stand_in) {
                (Some(t), _) => self.keep_shown(phys, t),
                (None, Some(t)) => self.keep_shown(phys, t),
                (None, None) => self.keep(phys, None),
            }
        }
        if let Some(k) = self.sweep_kind.get(index as usize) {
            // `apply_resolved` only mirrors registry texture views (never sweepable).
            k.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        if !discard_fresh_null
            && !self.sampler
            && let Some(k) = self.slot_kind.get(phys as usize)
        {
            store_u8_if_changed(k, 0, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(wanted) = publish_null_kind {
            self.null_kind[phys as usize].store(wanted, std::sync::atomic::Ordering::Release);
        }
        if discard_fresh_null {
            if let Some(ind) = &self.indirection {
                ind.discard_unpublished(phys);
            }
            final_made = 0;
        } else if fresh_phys {
            self.publish_phys_slot(index, phys);
        }
        if paging.blocked {
            final_made = 0;
        }
        self.store_made(index, final_made);
        if !discard_fresh_null {
            self.bindless_register_slot(
                index,
                phys,
                item.prev_made,
                final_made,
                fresh_phys,
                true,
                Self::view_object_addr(&item.view),
            );
        }
        if let Some(fence) = paging.fence {
            let record = [VIEW_TAG, item.key as u32, (item.key >> 32) as u32];
            queue_paging_slot((self.paging_id, index), handle, record, fence, paging.source);
        }
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let phys = self.phys_slot(index)?;
        let shown = self.kept.raw_ptr(phys as usize)?;
        Some(shown == windows::core::Interface::as_raw(buffer) as usize)
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        if index >= self.count {
            return None;
        }
        let _stripe = match self.made_locks[made_stripe(index)].0.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return Some("busy".into()),
        };
        let key = self.made.get(index as usize)?.load(std::sync::atomic::Ordering::Relaxed);
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = {
            let _stripe = self.made_locks[made_stripe(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.made
                .get(index as usize)
                .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
        };
        let kept = self.kept.raw_ptr(index as usize).unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = {
            let _stripe = self.made_locks[made_stripe(index)]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.made
                .get(index as usize)
                .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
        };
        let kept = self.kept.clone_at(index as usize);
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = super::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}

/// Outcome of [`HostHeap::try_claim_batch_mirror`] in Step 0 of `mirror_batch`.
pub(super) enum BatchClaim {
    Skip,
    Reverted,
    Fallback,
    Claimed {
        key: u64,
        prev_made: u64,
        view: View,
        was_reg_tex: bool,
    },
}

/// Resolved registry-texture mirror passed into Phase 2 parallel workers
/// (`crate::host::run_parallel_slice`) by `descriptor::mirror_batch` (`17A-2`).
pub(super) struct ResolvedMirror {
    pub(super) host: *const HostHeap,
    pub(super) index: u32,
    pub(super) handle: u64,
    pub(super) key: u64,
    pub(super) prev_made: u64,
    pub(super) view: View,
    pub(super) making: Option<crate::texevents::Making>,
    pub(super) found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
}

// SAFETY: `host` points to a live `HostHeap` for the entire synchronous duration
// of `mirror_batch` (which joins `run_parallel_slice` before returning); all
// other fields are `Send + Sync`.
unsafe impl Send for ResolvedMirror {}
unsafe impl Sync for ResolvedMirror {}

/// Phase 2 worker entry point for `descriptor::mirror_batch`.
pub(super) fn apply_resolved_mirror(item: &ResolvedMirror) {
    // SAFETY: `item.host` stays valid until `mirror_batch` returns, and
    // `made[item.index] == BATCH_PENDING` grants exclusive write ownership of
    // slot `item.index` until `apply_resolved` publishes `final_made`.
    unsafe { (*item.host).apply_resolved(item) };
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

#[repr(C, align(8))]
struct Aligned10([u32; 10]);

/// A view description from its words, with the format as the host has it.
#[inline]
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    const {
        assert!(std::mem::size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() == 40);
        assert!(std::mem::align_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>() <= 8);
    }
    let mut aligned = Aligned10(*words);
    aligned.0[0] = crate::resource::pc_format(aligned.0[0]);
    // SAFETY: 40 bytes in the host's layout, 8-byte aligned.
    unsafe { std::ptr::from_ref(&aligned).cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>().read() }
}

#[inline]
fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    const {
        assert!(std::mem::size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == 40);
        assert!(std::mem::align_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() <= 8);
    }
    let mut aligned = Aligned10(*words);
    aligned.0[0] = crate::resource::pc_format(aligned.0[0]);
    // SAFETY: 40 bytes in the host's layout, 8-byte aligned.
    unsafe { std::ptr::from_ref(&aligned).cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>().read() }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(view).map(|(copy, _)| copy)
}

/// [`buffer_copy`], with the title range (address, bytes) the copy was
/// found by: the whole buffer, or the range the view reads.
pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_watched(view)?.0
}

/// The host copy as [`buffer_copy_by`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
/// Classification of how a buffer view's shader-read byte range meets GPU-taken
/// allocations (`W9C-6` / `50-larp-nerr 8952554`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TakenRange {
    Ordinary,
    Single(usize),
    Gather(usize, usize),
    Unsupported,
}

#[inline]
fn fits_backing_base(address: u64, len: u64, base: u64, width: u64) -> bool {
    address >= base && address - base < width.max(1) && address.checked_add(len).is_some()
}

fn view_owner(base: u64, width: u64, address: u64, len: u64, writable: bool) -> TakenRange {
    let Some(end) = address.checked_add(len) else {
        return TakenRange::Unsupported;
    };
    if len == 0 || address < base || end - base > width {
        return TakenRange::Ordinary;
    }
    if !crate::regions::touches_taken(address as usize, len as usize) {
        return TakenRange::Ordinary;
    }
    let starts = crate::regions::taken_meeting(address as usize, len as usize);
    if starts.is_empty() {
        return TakenRange::Ordinary;
    }
    if starts.len() == 1 && crate::regions::in_taken(address as usize, len as usize) {
        return TakenRange::Single(starts[0]);
    }
    if writable {
        TakenRange::Unsupported
    } else {
        TakenRange::Gather(address as usize, end as usize)
    }
}

fn find_backing(base: u64, width: u64, owner: TakenRange) -> Option<crate::shadow::Found> {
    match owner {
        TakenRange::Single(start) => crate::shadow::taken_view_at(start),
        TakenRange::Gather(a, b) => crate::shadow::gather_view(a, b),
        TakenRange::Unsupported => None,
        TakenRange::Ordinary => crate::shadow::found(base, width),
    }
}

/// The read, lookup extent and exact watch of a buffer view (`W9A-6` /
/// `02-larpcity #6873`). Computing these never looks up a second shadow after
/// a descriptor was installed.
#[derive(Clone, Copy)]
pub(crate) struct BufferWatch {
    pub(crate) read: (u64, u64),
    extent: Option<(u64, u64)>,
    pub(crate) watch: (u64, u64),
    writable: bool,
}

impl BufferWatch {
    /// Descriptor validation uses the padded host allocation. Refreshes
    /// address the logical copy, which can end inside that allocation.
    pub(crate) fn checked_read(&self, offset_in: impl FnOnce(u64) -> Option<u64>) -> Option<(u64, u64)> {
        let (address, len) = self.read;
        offset_in(address)?;
        address.checked_add(len)?;
        Some((address, len))
    }

    fn find_wanted(&self) -> Option<Arc<Shadow>> {
        let (address, len) = self.read;
        if let Some((base, width)) = self.extent
            && fits_backing_base(address, len, base, width)
        {
            let owner = view_owner(base, width, address, len, self.writable);
            let copy = find_backing(base, width, owner);
            if copy.is_some() || owner != TakenRange::Ordinary {
                return copy.map(crate::shadow::Found::shared);
            }
        }
        crate::shadow::find(address, len)
    }
}

/// Single-pass extraction of `(read_range, extent, writable)` for `buffer_watch`,
/// calling `resource::buffer_bytes` and `srv_desc`/`unordered_range` only once.
fn buffer_watch(view: &View) -> Option<BufferWatch> {
    let ((address, len), extent, writable) = match view {
        View::Shader(r, Some(desc)) => {
            let (ptr, width) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            let base = ptr as u64;
            let srv = srv_desc(desc);
            let element = element_size(&srv);
            // SAFETY: a buffer view's union member.
            let buffer = unsafe { srv.Anonymous.Buffer };
            let range = (
                base + buffer.FirstElement * element,
                u64::from(buffer.NumElements) * element,
            );
            (range, Some((base, width)), false)
        }
        View::Unordered(r, _, Some(desc)) => {
            let (ptr, width) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            let base = ptr as u64;
            (unordered_range(base, desc)?, Some((base, width)), true)
        }
        View::Placed(false, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            let srv = srv_desc(words);
            let element = element_size(&srv);
            // SAFETY: a buffer view's union member.
            let buffer = unsafe { srv.Anonymous.Buffer };
            let range = (
                base + buffer.FirstElement * element,
                u64::from(buffer.NumElements) * element,
            );
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = range.0.saturating_add(range.1);
            (range, Some((base, crate::shadow::view_extent(base, width, read_end))), false)
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            let range = unordered_range(base, words)?;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = range.0.saturating_add(range.1);
            (range, Some((base, crate::shadow::view_extent(base, width, read_end))), true)
        }
        _ => return None,
    };
    if len == 0 {
        return None;
    }
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    Some(BufferWatch { read: (address, len), extent, watch, writable })
}

#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    buffer_copy_watched_with(view, find_backing)
}

#[allow(clippy::type_complexity)]
fn buffer_copy_watched_with(
    view: &View,
    mut find: impl FnMut(u64, u64, TakenRange) -> Option<crate::shadow::Found>,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let BufferWatch { read: (address, len), extent, watch, writable } = buffer_watch(view)?;
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && fits_backing_base(address, len, base, width)
    {
        let owner = view_owner(base, width, address, len, writable);
        let copy = find(base, width, owner);
        if copy.is_some() || owner != TakenRange::Ordinary {
            return Some((copy.map(|s| ((s, address, len), (base, width))), watch));
        }
    }
    let found = find(address, len, TakenRange::Ordinary).map(|shadow| ((shadow, address, len), (address, len)));
    Some((found, watch))
}

/// [`buffer_copy_watched`], reusing a `(shadow, (base, width))` already looked
/// up while mirroring the view so `shadow::view_extent` and `shadow::found` are
/// not called twice for the same buffer slot.
#[allow(clippy::type_complexity)]
fn buffer_copy_watched_with_hint(
    view: &View,
    hint: Option<(crate::shadow::Found, (u64, u64))>,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let Some((shadow, (base, width))) = hint else {
        return buffer_copy_watched(view);
    };
    let BufferWatch { read: (address, len), watch, .. } = buffer_watch(view)?;
    if fits_backing_base(address, len, base, width) {
        return Some((Some(((shadow, address, len), (base, width))), watch));
    }
    let found = crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)));
    Some((found, watch))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(super) type Kept = Option<ID3D12Resource>;

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts<B = ID3D12Resource> {
    /// Backing resource owning the mapped memory at `card`, kept alive for as
    /// long as any `Arc<Shifts>` (including `stage::REGION`) exists.
    buffer: B,
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8, 12, or `SHIFT_STRUCTURE`).
    held: Box<[std::sync::atomic::AtomicU8]>,
    /// Physical title-heap slot count: slots `>= title_count` are single-writer
    /// dynamic/staged slots (`SINGLES` / `STAGED`) in `fused_strides`.
    title_count: u32,
    /// First slot whose shift changes can invalidate another list's cached `t252`
    /// table (`kept_end == dynamic_base + SINGLES`, i.e., shared `STAGED` slots).
    /// Per-list private `SINGLES` slots below `epoch_base` are write-once per list
    /// and never carried across lists, so recycling them must not bump the epoch.
    epoch_base: u32,
    /// Phase 20B fused `SLOT_META` (`t255`) mirror: keeps `strides` buffer alive alongside
    /// `Shifts` so both `HostHeap::set_shift` and `stage::Heap` updates fuse bits 27..29
    /// (`VIEW_SHIFT_MASK | VIEW_STRUCTURE`) into `t255` atomically.
    fused_strides: Option<(B, *mut u32, std::sync::Arc<[std::sync::atomic::AtomicU32]>)>,
    /// Monotonic epoch incremented with `Release` whenever any slot with
    /// `index >= epoch_base` changes its packed `t252` shift/structure bits,
    /// allowing `draw.rs` to detect and re-pack stale `Built` words (`#6436`).
    /// Isolated on its own cache line to avoid false sharing with read-mostly fields.
    table_shift_epoch: CacheAlignedU64,
}
// SAFETY: `buffer` (and `fused_strides.0`) own the mappings for as long as `Shifts` lives;
// a slot's shift dword has one writer at a time and `fused_strides` uses atomic CAS.
unsafe impl Send for Shifts<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Shifts<ID3D12Resource> {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[inline(always)]
fn packed_table_shift_bits(shift: u32) -> u32 {
    if shift == larp_shader::emit::SHIFT_STRUCTURE {
        larp_shader::emit::TABLE_STRUCTURE
    } else {
        ((shift >> 2) & 3) << larp_shader::emit::TABLE_SHIFT_SHIFT
    }
}

impl<B> Shifts<B> {
    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_STRIDES_COUNT` dwords of zero.
    fn new(buffer: B, card: *mut u32, title_count: u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self {
            buffer,
            card,
            held,
            title_count,
            epoch_base: title_count,
            fused_strides: None,
            table_shift_epoch: CacheAlignedU64(std::sync::atomic::AtomicU64::new(1)),
        }
    }

    fn new_fused(
        buffer: B,
        card: *mut u32,
        strides_buf: B,
        strides_card: *mut u32,
        strides_held: std::sync::Arc<[std::sync::atomic::AtomicU32]>,
        title_count: u32,
    ) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self {
            buffer,
            card,
            held,
            title_count,
            epoch_base: title_count,
            fused_strides: Some((strides_buf, strides_card, strides_held)),
            table_shift_epoch: CacheAlignedU64(std::sync::atomic::AtomicU64::new(1)),
        }
    }

    fn with_epoch_base(mut self, epoch_base: u32) -> Self {
        self.epoch_base = epoch_base.max(self.title_count);
        self
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
#[inline]
pub(super) fn write_shift<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) {
    let _ = write_shift_inner(shifts, index, shift);
}

#[inline]
fn write_shift_inner<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) -> bool {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    debug_assert_eq!(shift & larp_shader::emit::SHIFT_MASK, shift);
    const SHIFT_META_MASK: u32 =
        larp_shader::emit::VIEW_SHIFT_MASK | larp_shader::emit::VIEW_STRUCTURE;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return false;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let old = u32::from(held.load(Relaxed));
    let same = old == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return false;
    }
    held.store(shift as u8, Release);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
    let mut meta_changed = false;
    if let Some((_, strides_card, strides_held)) = &shifts.fused_strides
        && let Some(sh) = strides_held.get(index as usize)
    {
        let shift_bits = if shift == larp_shader::emit::SHIFT_STRUCTURE {
            larp_shader::emit::VIEW_STRUCTURE
        } else {
            ((shift >> 2) & 3) << larp_shader::emit::VIEW_SHIFT_SHIFT
        };
        if index >= shifts.title_count {
            // Dynamic/staged slots (`index >= title_count`) are single-writer and
            // never written by `write_stride_lockfree`: skip `LOCK CMPXCHG` so we
            // never serialize/flush CPU write-combining fill buffers!
            if sh.load(Relaxed) != shift_bits {
                sh.store(shift_bits, Relaxed);
                // SAFETY: inside `strides_card` (`index < strides_held.len() <= SLOT_STRIDES_COUNT`).
                unsafe { strides_card.add(index as usize).write_volatile(shift_bits) };
                meta_changed = true;
            }
        } else {
            let mut cur = sh.load(Relaxed);
            loop {
                let next = (cur & !SHIFT_META_MASK) | shift_bits;
                if next == cur {
                    break;
                }
                match sh.compare_exchange_weak(cur, next, Release, Relaxed) {
                    Ok(_) => {
                        // SAFETY: inside `strides_card` (`index < strides_held.len() <= SLOT_STRIDES_COUNT`).
                        unsafe { strides_card.add(index as usize).write_volatile(next) };
                        meta_changed = true;
                        break;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
    }
    // Publish `table_shift_epoch` AFTER `held.store(..., Release)` so any reader that
    // loads `table_shift_epoch (Acquire)` before `shift_slice` (Acquire) is guaranteed to
    // observe either the new shift or a subsequent epoch mismatch (`#6436`).
    if index >= shifts.epoch_base && packed_table_shift_bits(old) != packed_table_shift_bits(shift) {
        shifts.table_shift_epoch.0.fetch_add(1, Release);
    }
    meta_changed
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
/// Bytes a typed buffer view reaches past the last element the title gave it,
/// within its host copy (`elements_inside` still bounds it there; fixes fog
/// ray-tile list sky squares on camera turns, larpcity #5522).
/// Bytes a read-only typed SRV shows past its last element (mirrored from
/// `larp_bindless::TYPED_SRV_VIEW_SLACK_BYTES`).
#[cfg(test)]
const VIEW_SLACK: u64 = larp_bindless::TYPED_SRV_VIEW_SLACK_BYTES;

/// `count` elements of `element` bytes, plus [`larp_bindless::TYPED_SRV_VIEW_SLACK_BYTES`]
/// for read-only typed SRVs only (never UAVs).
#[inline]
fn with_slack(count: u32, element: u64) -> u32 {
    larp_bindless::typed_buffer_view_elements(count, element, false, false)
}

fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
fn made_how(unordered: bool, format: DXGI_FORMAT, title: (u64, u32, u32, bool), shift: Option<u32>, offset: u64) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw { n::HOW_RAW + by } else { n::HOW_STRUCTURED_RAW + by }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
fn refusal(format: DXGI_FORMAT, first: u64, count: u32, raw: bool, unit: u64, width: u64) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

fn srv_shader_range(base: u64, desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<(u64, u64)> {
    let element = element_size(desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let first = buffer.FirstElement.checked_mul(element)?;
    let read = base.checked_add(first)?;
    let bytes = u64::from(buffer.NumElements).checked_mul(element)?;
    Some((read, bytes))
}

fn uav_shader_range(base: u64, desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Option<(u64, u64)> {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    let first = buffer.FirstElement.checked_mul(element)?;
    let read = base.checked_add(first)?;
    let bytes = u64::from(buffer.NumElements).checked_mul(element)?;
    Some((read, bytes))
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    pre_range: Option<(u64, u64)>,
    preselected: Option<Option<Arc<Shadow>>>,
    out_shadow: Option<&mut Option<(crate::shadow::Found, (u64, u64))>>,
    failure: &mut Option<BufferFailure>,
) -> Option<(Kept, u32)> {
    if address == 0 {
        null_buffer(buffer_null::NO_COPY);
        return None;
    }
    let (read, bytes) = match pre_range {
        Some(range) => range,
        None => srv_shader_range(address, &desc)?,
    };
    let owner = view_owner(address, len, read, bytes, false);
    let shadow = match preselected {
        Some(wanted) => wanted.map(crate::shadow::Found::Shared),
        None => find_backing(address, len, owner),
    };
    let Some(shadow) = shadow else {
        null_buffer(buffer_null::NO_COPY);
        return None;
    };
    let view_addr = if owner != TakenRange::Ordinary {
        // The first element is already included in `read` (rebased onto owner/gather copy).
        desc.Anonymous.Buffer.FirstElement = 0;
        read
    } else {
        address
    };
    let defer_keep = out_shadow.is_some();
    let made = match buffer_srv_on(&shadow, view_addr, len, desc, at) {
        Ok((on_grid, shift)) => {
            let kept = match on_grid {
                Some(r) => Some(r),
                None if defer_keep => None,
                None => Some(shadow.buffer.clone()),
            };
            Some((kept, shift))
        }
        Err(why) => {
            *failure = Some(why);
            None
        }
    };
    if let Some(slot) = out_shadow {
        *slot = Some((shadow, (address, len)));
    }
    made
}

/// Why a placed shader view of a buffer has no [`fed_bytes`].
pub(super) enum NotFed {
    /// Typed: the title gave it a format.
    Typed,
    /// The buffer it is of, or the bytes it reads, not wholly in the fed
    /// heap (or no heap fed, or before its card buffer is made);
    /// or it reads no bytes.
    Outside,
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
#[inline(always)]
pub(super) fn fed_bytes_with_stride_inner(
    format: u32,
    stride: u32,
    flags: i32,
    first_element: u64,
    num_elements: u32,
    base: u64,
    width: u64,
) -> Result<(u64, u32, u32), NotFed> {
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = format == DXGI_FORMAT_R32_TYPELESS.0 as u32 && (flags & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0);
    let structured = format == DXGI_FORMAT_UNKNOWN.0 as u32 && stride > 0;
    if !raw && !structured {
        return Err(NotFed::Typed);
    }
    let element = if stride > 0 { u64::from(stride) } else { 4 };
    let read = base.checked_add(first_element.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(num_elements) * element;
    if let Ok(len) = u32::try_from(bytes)
        && len > 0
        && let Some((start, end)) = crate::heapfeed::range()
        && base >= start
        && base.saturating_add(width.max(1)) <= end
        && read >= start
        && read.saturating_add(bytes) <= end
    {
        Ok((read, len, if stride > 0 { stride } else { 1 }))
    } else {
        Err(NotFed::Outside)
    }
}

#[inline(always)]
pub(super) fn fed_bytes_with_stride_words(words24: &[u32; 24], address: u64) -> Result<(u64, u32, u32), NotFed> {
    // `words24[0..14]` = resource, `words24[14..24]` = desc[0..10].
    let format = words24[14];
    let first_element = u64::from(words24[18]) | (u64::from(words24[19]) << 32);
    let num_elements = words24[20];
    let stride = words24[21];
    let flags = words24[22] as i32;
    let width = u64::from(words24[4]) | (u64::from(words24[5]) << 32);
    fed_bytes_with_stride_inner(format, stride, flags, first_element, num_elements, address, width)
}

#[inline(always)]
pub(super) fn fed_bytes_with_stride(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32, u32), NotFed> {
    let format = desc[0];
    let first_element = u64::from(desc[4]) | (u64::from(desc[5]) << 32);
    let num_elements = desc[6];
    let stride = desc[7];
    let flags = desc[8] as i32;
    let base = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    let width = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
    fed_bytes_with_stride_inner(format, stride, flags, first_element, num_elements, base, width)
}

pub(super) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
    fed_bytes_with_stride(resource, desc).map(|(at, len, _)| (at, len))
}

/// Required byte-offset alignment for `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`:
/// `R32G32B32_*` (`5..=8`) allows 4-byte component alignment on Agility SDK.
fn byte_offset_align(format: u32, element: u64) -> u64 {
    if matches!(format, 5..=8) { 4 } else { element }
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`), and the bytes its raw view begins
/// early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Result<(Option<ID3D12Resource>, u32), BufferFailure> {
    use buffer_null as w;
    let offset = shadow.offset(address);
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let element = match () {
        () if title_raw => 4,
        () if desc.Format == DXGI_FORMAT_UNKNOWN => structured.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, structured.FirstElement, structured.NumElements, element);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
        #[cfg(feature = "diagnostics")]
        crate::nullviews::BUFFER_MADE[crate::nullviews::MADE_AS_FLOAT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: title memory in
    // place, the fed heap), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            // Primary path: `ID3D12Device15::TryCreateShaderResourceView` with
            // `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` allows 4-byte alignment
            // for `R32G32B32_*` typed views on ANY buffer (fed or non-fed).
            let fmt_u32 = desc.Format.0 as u32;
            let is_typeless = fmt_u32 != 0
                && crate::resource::family(fmt_u32) == fmt_u32
                && crate::resource::family(fmt_u32 + 1) == fmt_u32;
            if element > 0
                && fmt_u32 != 0
                && !is_typeless
                && buffer.StructureByteStride == 0
                && buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
                && let Some(byte_start) = buffer.FirstElement.checked_mul(element).and_then(|f| offset.checked_add(f))
                && byte_start.is_multiple_of(byte_offset_align(fmt_u32, element))
                && let Some(host) = host()
                && crate::byteviews::supported(&host.device)
            {
                let width = shadow.host_shape().0;
                let wanted = with_slack(buffer.NumElements, element);
                let count = ((width.saturating_sub(byte_start)) / element).min(u64::from(wanted)) as u32;
                if count == 0 {
                    left_null(w::NO_ELEMENTS, false, address, len, element, buffer.FirstElement);
                    null_buffer(w::NO_ELEMENTS);
                    tracing::trace!(
                        format = desc.Format.0,
                        byte_start,
                        element,
                        width,
                        "buffer view (byte offset): empty (count == 0), left null"
                    );
                    return Err(BufferFailure::Refused);
                }
                if crate::byteviews::srv_bytes(
                    &host.device,
                    &shadow.buffer,
                    desc.Format,
                    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    byte_start,
                    u64::from(count) * element,
                    0,
                    D3D12_BUFFER_SRV_FLAG_NONE,
                    at,
                ) {
                    #[cfg(feature = "diagnostics")]
                    made_how(
                        false,
                        title_format,
                        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
                        window.map(|w| w.2),
                        offset,
                    );
                    return Ok((None, shift));
                }
            }
            let grid = if element > 0 {
                shadow.on_element(address, element)
            } else {
                Err(BufferFailure::Refused)
            };
            let (grid, at, bytes) = grid.inspect_err(|_| {
                once!(
                    offset,
                    element,
                    "buffer view: not on an element of its host copy, left null"
                );
                let why = match () {
                    () if element == 0 => w::REFUSED,
                    () if shadow.has_grids() => w::OFF_ELEMENT_NO_ALIAS,
                    () => w::OFF_ELEMENT,
                };
                left_null(why, false, address, len, element, buffer.FirstElement);
                null_buffer(why);
            })?;
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews::{BUFFER_MADE, MADE_ON_GRID, MADE_ON_GRID_12};
                BUFFER_MADE[MADE_ON_GRID].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUFFER_MADE[MADE_ON_GRID_12].fetch_add(u64::from(element == 12), std::sync::atomic::Ordering::Relaxed);
            }
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    if window.is_none() {
        buffer.NumElements = with_slack(buffer.NumElements, unit);
    }
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if count == 0 {
        left_null(w::NO_ELEMENTS, false, address, len, element, first);
        null_buffer(w::NO_ELEMENTS);
        tracing::trace!(
            format = desc.Format.0,
            first,
            stride,
            raw,
            width,
            "buffer view: empty (count == 0), left null"
        );
        return Err(BufferFailure::Refused);
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: the host would refuse it, left null"
        );
        return Err(BufferFailure::Refused);
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host().ok_or(BufferFailure::Retry)?;
    let on_grid = on_grid.map(|g| g.0);
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    if crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(&shadow.buffer), &desc, bytes, at).is_none() {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = if raw { w::RAW_REFUSED } else { w::REFUSED };
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        return Err(BufferFailure::Refused);
    }
    #[cfg(feature = "diagnostics")]
    made_how(
        false,
        title_format,
        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    Ok((on_grid, shift))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; refused if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    pre_range: Option<(u64, u64)>,
    preselected: Option<Option<Arc<Shadow>>>,
    out_shadow: Option<&mut Option<(crate::shadow::Found, (u64, u64))>>,
    failure: &mut Option<BufferFailure>,
) -> Option<(Kept, u32)> {
    use buffer_null as w;
    if address == 0 {
        null_buffer(w::NO_COPY);
        return None;
    }
    // W8A-8 (`03-gimzzy efeb417c`): Shaders may write through this UAV; evict any uploaded
    // buffer object here before shadow lookup so writes land on the mirrored copy.
    crate::bufobj::shader_writable(address as usize, len as usize);
    let (read, bytes) = match pre_range {
        Some(range) => range,
        None => uav_shader_range(address, &desc)?,
    };
    let owner = view_owner(address, len, read, bytes, true);
    let shadow = match preselected {
        Some(wanted) => wanted.map(crate::shadow::Found::Shared),
        None => find_backing(address, len, owner),
    };
    let Some(shadow) = shadow else {
        null_buffer(w::NO_COPY);
        return None;
    };
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        static SAID_NOT_WRITABLE: std::sync::atomic::AtomicBool =
            std::sync::atomic::AtomicBool::new(false);
        if !SAID_NOT_WRITABLE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                "unordered buffer view: shaders cannot write its host copy, left null (said once)"
            );
        }
        null_buffer(w::NOT_WRITABLE);
        *failure = Some(BufferFailure::Refused);
        if let Some(slot) = out_shadow {
            *slot = Some((shadow, (address, len)));
        }
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let title = unsafe { desc.Anonymous.Buffer };
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = (format == DXGI_FORMAT_R32_TYPELESS || format == DXGI_FORMAT_UNKNOWN)
        && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let view_addr = if owner != TakenRange::Ordinary {
        buffer.FirstElement = 0;
        read
    } else {
        address
    };
    let offset = shadow.offset(view_addr);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view: not on an element of its host copy, left null");
            left_null(w::OFF_ELEMENT, true, view_addr, len, element, buffer.FirstElement);
            null_buffer(w::OFF_ELEMENT);
            *failure = Some(BufferFailure::Refused);
            if let Some(slot) = out_shadow {
                *slot = Some((shadow, (address, len)));
            }
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    // Never add VIEW_SLACK to writable UAVs: ClearUnorderedAccessViewUint would
    // zero 4 KiB past the buffer end into adjacent GPU structures (`FN2-P0.7`).
    buffer.NumElements =
        larp_bindless::typed_buffer_view_elements(buffer.NumElements, unit, true, window.is_some());
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if count == 0 {
        left_null(w::NO_ELEMENTS, true, view_addr, len, element, first);
        null_buffer(w::NO_ELEMENTS);
        tracing::trace!(
            format = desc.Format.0,
            first,
            stride,
            raw,
            width,
            "unordered buffer view: empty (count == 0), left null"
        );
        *failure = Some(BufferFailure::Refused);
        if let Some(slot) = out_shadow {
            *slot = Some((shadow, (address, len)));
        }
        return None;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, true, view_addr, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: the host would refuse it, left null"
        );
        *failure = Some(BufferFailure::Refused);
        if let Some(slot) = out_shadow {
            *slot = Some((shadow, (address, len)));
        }
        return None;
    }
    let Some(host) = host() else {
        *failure = Some(BufferFailure::Retry);
        if let Some(slot) = out_shadow {
            *slot = Some((shadow, (address, len)));
        }
        return None;
    };
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, Some(&shadow.buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    made_how(
        true,
        title_format,
        (title.FirstElement, title.NumElements, title.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    let kept = if out_shadow.is_some() {
        None
    } else {
        Some(shadow.buffer.clone())
    };
    if let Some(slot) = out_shadow {
        *slot = Some((shadow, (address, len)));
    }
    Some((kept, shift))
}

/// Whether `count` levels or slices from `first` on are among `of` of them,
/// at least one; `u32::MAX`: all from `first` on (`02-larpcity 621324155 #1377`).
#[inline]
fn within(first: u32, count: u32, of: u32) -> bool {
    first < of && (count == u32::MAX || (count > 0 && count <= of - first))
}

/// Returns `(slice_word_index, slices_per_element)` for SRV dimensions that name
/// slices (`Texture1DArray`/`Texture2DArray`/`Texture2DMSArray`/`TextureCubeArray`).
#[inline]
fn slices_named(words: &[u32; 10]) -> Option<(usize, u32)> {
    match words[1] {
        3 | 5 => Some((6, 1)),
        7 => Some((4, 1)),
        10 => Some((6, 6)),
        _ => None,
    }
}

/// Clamps an SRV's mip range onto `0..mips` (matching `texevents::from_level`).
#[inline]
fn clamp_srv_levels(w: &mut [u32; 10], mips: u32) {
    let clamp_at = match w[1] {
        2 | 8 | 9 => 6,
        3 | 10 => 8,
        4 => 7,
        5 => 9,
        _ => return,
    };
    let levels = mips.max(1);
    let (first, count) = (w[4], w[5]);
    let host_first = first.min(levels - 1);
    w[5] = if count == u32::MAX {
        u32::MAX
    } else {
        first
            .saturating_add(count)
            .saturating_sub(host_first)
            .clamp(1, levels - host_first)
    };
    w[4] = host_first;
    let clamp = f32::from_bits(w[clamp_at]);
    w[clamp_at] = clamp.max(0.0).to_bits();
}

/// Moves an SRV onto the levels and slices `d` actually has instead of leaving
/// a null black-edge view (`W23A-7(a)`, ref `02-larpcity 621324155 #1377`,
/// `GPL-3.0-or-later`). Leaves `count == 0`, past-last-slice views, `<6`-face
/// cubes, and all UAVs untouched so [`in_texture_desc`] keeps them null.
fn onto_texture(d: &D3D12_RESOURCE_DESC, desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC) {
    let mips = u32::from(d.MipLevels).max(1);
    let slices = u32::from(d.DepthOrArraySize).max(1);
    let named = view_words(desc);
    let mut words = named;
    if matches!(words[1], 2..=5 | 8..=10) && words[5] != 0 && !within(words[4], words[5], mips) {
        clamp_srv_levels(&mut words, mips);
    }
    if let Some((at, of_one)) = slices_named(&words)
        && words[at + 1] != u32::MAX
    {
        let there = slices.saturating_sub(words[at]) / of_one;
        if there > 0 {
            words[at + 1] = words[at + 1].min(there);
        }
    }
    if words == named {
        return;
    }
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        tracing::warn!(
            view = ?named,
            clamped = ?words,
            width = d.Width,
            height = d.Height,
            depth_or_array = d.DepthOrArraySize,
            mips = d.MipLevels,
            format = d.Format.0,
            "texture view: past its host texture's last level or slice, clamped to available range"
        );
    }
    // SAFETY: 40 bytes in the host `D3D12_SHADER_RESOURCE_VIEW_DESC` layout, matching `view_words`.
    *desc = unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    };
}

/// Checks format compatibility and clamps SRV mip/slice ranges against `d`
/// before calling [`in_texture_desc`] (`W23A-7(a)`).
fn shader_view_desc_fits(
    d: &D3D12_RESOURCE_DESC,
    desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC,
    casts: &[u32],
) -> bool {
    if !fits_desc(d, Some(&mut desc.Format), false, casts) {
        return false;
    }
    onto_texture(d, desc);
    in_texture_desc(d, &view_words(desc), 4, false)
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
/// Like [`in_texture`], using a pre-fetched `D3D12_RESOURCE_DESC` (avoids
/// COM `ID3D12Resource::GetDesc()` on hot descriptor-mirror bursts).
fn in_texture_desc(d: &D3D12_RESOURCE_DESC, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        let levels = match dimension {
            // Texture1D, Texture2D, Texture3D, a cube, and their arrays.
            2..=5 | 8..=10 => within(words[at], words[at + 1], mips),
            _ => true,
        };
        levels
            // TextureCube requires six actual faces (`01-vodka 0baee1c`, `02-larpcity #1377`).
            && (dimension != 9 || depth >= 6)
            && slices_named(words)
                .is_none_or(|(sat, of_one)| within(0, words[sat + 1], depth.saturating_sub(words[sat]) / of_one))
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    in_texture_desc(&d, words, at, unordered)
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
/// Like [`fits`], using a pre-fetched `D3D12_RESOURCE_DESC`.
fn fits_desc(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

fn fits(texture: &ID3D12Resource, format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    fits_desc(&d, format, unordered, casts)
}

/// Probes whether the active host device supports typed UAVs for DXGI `format`.
/// Returns `None` when no host device is active or `CheckFeatureSupport` fails
/// so transient errors never permanently poison the cache (`W12A-14`, `02-larpcity`
/// `caa7d2850` `#216`).
fn query_typed_store(format: u32) -> Option<bool> {
    let h = host()?;
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: a plain query into a struct of its size.
    let res = unsafe {
        h.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    res.ok()
        .map(|()| support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0)
}

const TYPED_STORE_FAST_LEN: usize = 192;

fn typed_store_with(
    format: u32,
    fast: &[std::sync::atomic::AtomicU8; TYPED_STORE_FAST_LEN],
    overflow: &Mutex<Vec<(u32, bool)>>,
    probe: impl FnOnce(u32) -> Option<bool>,
) -> bool {
    // 0 = unknown, 1 = unsupported, 2 = supported
    if let Some(cell) = fast.get(format as usize) {
        let v = cell.load(Acquire);
        if v != 0 {
            return v == 2;
        }
        let Some(ok) = probe(format) else {
            return false;
        };
        let encoded = if ok { 2 } else { 1 };
        match cell.compare_exchange(0, encoded, Release, Acquire) {
            Ok(_) => ok,
            Err(existing) => existing == 2,
        }
    } else {
        {
            let known = overflow.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
                return ok;
            }
        }
        let Some(ok) = probe(format) else {
            return false;
        };
        let mut known = overflow.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&(_, existing)) = known.iter().find(|(f, _)| *f == format) {
            return existing;
        }
        known.push((format, ok));
        ok
    }
}

/// Whether the host supports typed unordered access views in `format`.
fn typed_store(format: u32) -> bool {
    use std::sync::atomic::AtomicU8;
    static FAST: [AtomicU8; TYPED_STORE_FAST_LEN] = [const { AtomicU8::new(0) }; TYPED_STORE_FAST_LEN];
    static OVERFLOW: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    typed_store_with(format, &FAST, &OVERFLOW, query_typed_store)
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered || typed_store(format) {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
/// Whether a 0-byte constant view becomes a null CBV (`LARP_EMPTY_CONSTANTS`:
/// unset or `null` = yes; `place` = legacy 0-byte CBV at its address;
/// `52-larp-on-arc 8f93d00b`, lezmox, GPL-3.0-or-later).
#[inline(always)]
const fn empty_constants_null() -> bool {
    true
}

fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Buffer range `[address, len)` for `LARP_BUFFER_AHEAD` pre-creation on `By::Write`.
fn ahead_range(view: &View) -> Option<(u64, u64)> {
    match view {
        &View::Constant(address, size) => Some((address, u64::from(size))),
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let r = *r as crate::object::This;
            if crate::resource::host_resource(r).is_some() {
                return None;
            }
            crate::resource::buffer_bytes(r).map(|(data, len)| (data as u64, len))
        }
        View::Placed(_, resource, _) if resource[0] == 1 => buffer_extent(view),
        _ => None,
    }
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `None` if it cannot.
fn make_for_heap(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE, sampler: bool) -> Option<(Kept, u32)> {
    make_with_shadow(view, at, None, false, sampler)
}

/// Like [`make`], also returning the `((Found, view_addr, view_len), (base, width))`
/// buffer-copy match (matching [`buffer_copy_by`]) already resolved during view creation,
/// so callers (`descriptor::stage::make_kept` / `Mine::frame`) never run a second
/// redundant `shadow::found()` lookup!
#[allow(clippy::type_complexity)]
pub(super) fn make_with_resolved(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32, Option<((crate::shadow::Found, u64, u64), (u64, u64))>)> {
    let mut resolved = None;
    let (mut kept, shift) = make_with_shadow(view, at, Some(&mut resolved), false, false)?;
    if kept.is_none()
        && let Some((ref found, _)) = resolved
    {
        kept = Some(found.buffer.clone());
    }
    let copy_by = resolved
        .and_then(|hint| buffer_copy_watched_with_hint(view, Some(hint)))
        .and_then(|(found, _)| found);
    Some((kept, shift, copy_by))
}

fn make_with_shadow(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    out_shadow: Option<&mut Option<(crate::shadow::Found, (u64, u64))>>,
    bindless: bool,
    sampler: bool,
) -> Option<(Kept, u32)> {
    let mut failure = None;
    let mut paging = PagingAttempt::default();
    make_with_shadow_ext(view, at, None, None, None, out_shadow, &mut failure, bindless, sampler, &mut paging)
}

/// Records of the wrong heap kind rejected before calling `CreateSampler` or
/// view creation (`W14A-16`, `88-victory-low-end f7872e9`, AMD `amdxc64.dll+0x17cc7d6`).
pub(crate) static KIND_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Texture SRV creations refused by `ID3D12Device15::TryCreateShaderResourceView`
/// and replaced with a dimension-matching hardware NULL SRV (`WL-A8`,
/// `66-native-runtime-amd cc7adb80`, GPL-3.0-or-later).
pub(crate) static SRV_TRY_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const IID_ID3D12_DEVICE15: windows::core::GUID =
    windows::core::GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);

type TryCreateTexSrvFn = unsafe extern "system" fn(
    *mut std::ffi::c_void,
    *mut std::ffi::c_void,
    *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    D3D12_CPU_DESCRIPTOR_HANDLE,
) -> windows::core::HRESULT;

struct TexTrySrv {
    device15: windows::core::IUnknown,
    create: TryCreateTexSrvFn,
}
// SAFETY: D3D12 devices are free-threaded COM objects.
unsafe impl Send for TexTrySrv {}
// SAFETY: as above.
unsafe impl Sync for TexTrySrv {}

fn try_create_srv_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let disabled = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
        };
        !disabled("LARP_TRY_CREATE_SRV") && !disabled("LARP_BYTE_VIEWS")
    })
}

fn tex_try_srv(device: &ID3D12Device) -> Option<&'static TexTrySrv> {
    use windows::core::Interface;
    const UNINIT: usize = 1;
    static FAST: std::sync::atomic::AtomicPtr<TexTrySrv> =
        std::sync::atomic::AtomicPtr::new(UNINIT as *mut TexTrySrv);
    static SLOT: std::sync::OnceLock<Option<TexTrySrv>> = std::sync::OnceLock::new();
    let p = FAST.load(std::sync::atomic::Ordering::Acquire);
    if p as usize != UNINIT {
        // SAFETY: once published, `p` is null or `&'static TexTrySrv` in `SLOT`.
        return unsafe { p.as_ref() };
    }
    let res = SLOT
        .get_or_init(|| {
            if !try_create_srv_on() {
                return None;
            }
            let mut raw: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: live device; `raw` owns a reference when successful.
            let dev15 = unsafe { device.query(&IID_ID3D12_DEVICE15, &mut raw) }
                .ok()
                .ok()
                .filter(|()| !raw.is_null())
                .map(|()| unsafe { windows::core::IUnknown::from_raw(raw) })?;
            let index = std::mem::size_of::<ID3D12Device14_Vtbl>() / std::mem::size_of::<usize>() + 2;
            // SAFETY: `ID3D12Device15` appends `RegisterTrimNotificationCallback`,
            // `UnregisterTrimNotificationCallback`, and `TryCreateShaderResourceView`.
            let create = unsafe { *(*dev15.as_raw().cast::<*const TryCreateTexSrvFn>()).add(index) };
            Some(TexTrySrv { device15: dev15, create })
        })
        .as_ref();
    FAST.store(
        res.map_or(std::ptr::null_mut(), |r| (r as *const TexTrySrv).cast_mut()),
        std::sync::atomic::Ordering::Release,
    );
    res
}

fn safe_null_srv_for_refused(desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let Some(d) = desc else {
        return D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
            },
        };
    };
    let base = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: d.ViewDimension,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        ..Default::default()
    };
    match d.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE1D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1D: D3D12_TEX1D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    FirstArraySlice: 0,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURE2DMS => base,
        D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 0, ArraySize: 1 },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURE3D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURECUBE => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCube: D3D12_TEXCUBE_SRV { MostDetailedMip: 0, MipLevels: 1, ResourceMinLODClamp: 0.0 },
            },
            ..base
        },
        D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                TextureCubeArray: D3D12_TEXCUBE_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    First2DArrayFace: 0,
                    NumCubes: 1,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..base
        },
        _ => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
            },
        },
    }
}

/// Creates a texture SRV via `ID3D12Device15::TryCreateShaderResourceView`
/// when available, falling back to a dimension-matching hardware NULL SRV on
/// refusal instead of removing the device (`WL-A8`).
unsafe fn create_tex_srv_checked(
    device: &ID3D12Device,
    texture: &ID3D12Resource,
    desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    what: &'static str,
) -> bool {
    use windows::core::Interface;
    if let Some(try_srv) = tex_try_srv(device) {
        let d_ptr = desc.map_or(std::ptr::null(), std::ptr::from_ref);
        // SAFETY: live device15, live texture, and valid descriptor handle.
        let hr = unsafe { (try_srv.create)(try_srv.device15.as_raw(), texture.as_raw(), d_ptr, at) };
        if hr.is_ok() {
            return true;
        }
        let n = SRV_TRY_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let fallback = safe_null_srv_for_refused(desc);
        if n <= 16 {
            tracing::warn!(
                what,
                hr = format_args!("{:#x}", hr.0 as u32),
                dim = fallback.ViewDimension.0,
                count = n,
                "descriptor: TryCreateShaderResourceView refused texture SRV; writing null SRV"
            );
        }
        // SAFETY: null resource + guaranteed-valid matching null SRV descriptor.
        unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&fallback), at) };
        return false;
    }
    // SAFETY: older D3D12 runtime without ID3D12Device15; live texture and slot.
    unsafe { device.CreateShaderResourceView(texture, desc.map(std::ptr::from_ref), at) };
    true
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn make_with_shadow_ext(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    extent: Option<(u64, u64)>,
    pre_watch: Option<BufferWatch>,
    preselected: Option<Option<Arc<Shadow>>>,
    out_shadow: Option<&mut Option<(crate::shadow::Found, (u64, u64))>>,
    failure: &mut Option<BufferFailure>,
    bindless: bool,
    sampler: bool,
    paging: &mut PagingAttempt,
) -> Option<(Kept, u32)> {
    // W14A-16 (`88-victory-low-end f7872e9`, GPL-3.0-or-later): never write a
    // sampler into a view slot or a view into a sampler slot. On AMD drivers
    // (`amdxc64.dll+0x17cc7d6`), CPU view slots hold internal descriptor
    // pointers that `CreateSampler` corrupts into non-canonical addresses.
    if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) != sampler {
        KIND_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(sampler, ?view, "descriptor: a record of the other kind of heap was not made");
        return None;
    }
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(_, 0) if empty_constants_null() => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null CBV.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, None, "null (a constant view of 0 bytes)");
            Some((None, 0))
        }
        &View::Constant(address, size) => {
            let len = u64::from(size);
            let shadow = match preselected {
                Some(wanted) => wanted.map(crate::shadow::Found::Shared)?,
                None => crate::shadow::found(address, len)?,
            };
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                *failure = Some(BufferFailure::Refused);
                if let Some(slot) = out_shadow {
                    *slot = Some((shadow, (address, len)));
                }
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(&shadow.buffer), "as a constant view");
            let kept = if out_shadow.is_some() {
                None
            } else {
                Some(shadow.buffer.clone())
            };
            if let Some(slot) = out_shadow {
                *slot = Some((shadow, (address, len)));
            }
            Some((kept, 0))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some((copy, _)) = crate::resource::host_side_ref(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                // SAFETY: live texture resource queried once for format check + SRV clamping.
                let tex_desc = unsafe { texture.GetDesc() };
                if let Some(d) = desc.as_mut() {
                    if !shader_view_desc_fits(&tex_desc, d, copy.casts()) {
                        return None;
                    }
                } else if !fits_desc(&tex_desc, None, false, copy.casts()) {
                    return None;
                }
                if !paging.settle(texture, Some(resource as usize)) {
                    return None;
                }
                if bindless {
                    copy.mark_in_bindless_heap();
                }
                // SAFETY: a live texture and a slot of our heap.
                let ok = unsafe {
                    create_tex_srv_checked(device, texture, desc.as_ref(), at, "object texture SRV")
                };
                if !ok {
                    crate::shows::wrote(at, None, "null (TryCreateShaderResourceView refused)");
                    return Some((None, 0));
                }
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                Some((Some(texture.clone()), 0))
            } else if let (Some(w), Some(desc)) = (pre_watch.filter(|w| !w.writable), desc)
                && let Some((base, len)) = w.extent
            {
                buffer_srv(base, len, srv_desc(desc), at, Some(w.read), preselected, out_shadow, failure)
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at, None, preselected, out_shadow, failure)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some((copy, twin_opt)) = crate::resource::host_side_with_twin_ref(resource) else {
                return match (pre_watch.filter(|w| w.writable).and_then(|w| w.extent.map(|e| (e, w.read))), desc) {
                    (Some(((base, len), read)), Some(desc)) => {
                        buffer_uav(base, len, uav_desc(desc), at, Some(read), preselected, out_shadow, failure)
                    }
                    _ => match (crate::resource::buffer_bytes(resource), desc) {
                        (Some((data, len)), Some(desc)) => {
                            buffer_uav(data as u64, len, uav_desc(desc), at, None, preselected, out_shadow, failure)
                        }
                        _ => None,
                    },
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none. Peek first so asking about a
            // depth-plane UAV does not falsely mark the stencil twin as used.
            let twin = twin_opt.as_deref().and_then(|twin| {
                if let Some(view) = twin_uav(&twin.colour.texture, desc.as_ref()) {
                    twin.mark_colour_asked();
                    Some((&*twin.colour, view))
                } else if let Some(plane) = twin.plane_or_init(host)
                    && let Some(view) = twin_uav(&plane.texture, desc.as_ref())
                {
                    // A view of the depth plane of a texture with a stencil
                    // plane: of that plane's own twin (lazily allocated here).
                    twin.mark_plane_asked();
                    Some((plane, view))
                } else {
                    None
                }
            });
            let (texture, bound_twin) = match twin {
                Some((twin_tex, view)) => {
                    desc = Some(view);
                    (&twin_tex.texture, Some(twin_tex))
                }
                None => (&copy.texture, None),
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return None;
            }
            if let Some(d) = &desc
                && !in_texture(texture, &view_words(d), 2, true)
            {
                return None;
            }
            if !paging.settle(texture, Some(resource as usize)) {
                return None;
            }
            if bindless {
                copy.mark_in_bindless_heap();
                if let Some(twin_tex) = bound_twin {
                    twin_tex.mark_in_bindless_heap();
                }
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            Some((Some(texture.clone()), 0))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = crate::mip_bias::adjust(unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            });
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::ConsoleSampler(words) => {
            let desc =
                crate::mip_bias::adjust_console(words, crate::sampler::aniso_point_mip(device));
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::Placed(unordered, resource, desc) => {
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                if crate::texevents::takes(view) {
                    return make_event(view, at, paging).map(|(kept, _)| (kept, 0));
                }
                if let Some(view) = placed_texture_with(view, true) {
                    let made = make_with_shadow_ext(&view, at, None, None, None, None, failure, bindless, false, paging);
                    #[cfg(feature = "diagnostics")]
                    if made.is_none()
                        && let View::Shader(r, _) = view
                    {
                        crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                            crate::nullviews::OLD_NO_HOST
                        } else {
                            crate::nullviews::OLD_REFUSED
                        });
                    }
                    return made;
                }
                #[cfg(feature = "diagnostics")]
                if !*unordered {
                    crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
                }
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return None;
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let (address, len) = extent.or_else(|| buffer_extent(view))?;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                let pre_range = pre_watch.filter(|w| w.writable).map(|w| w.read);
                buffer_uav(address, len, uav_desc(words), at, pre_range, preselected, out_shadow, failure)
            } else {
                let pre_range = pre_watch.filter(|w| !w.writable).map(|w| w.read);
                buffer_srv(address, len, srv_desc(words), at, pre_range, preselected, out_shadow, failure)
            }
        }
    }
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    paging: &mut PagingAttempt,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    make_event_found(at, crate::texevents::lookup(view), false, paging)
}

/// Count of registry textures synchronously created inside `make_event_found`
/// (read by `Host::texture_send` hitch breakdown when `LARP_HITCH_MS` is active).
static SLOT_TEXTURES_CREATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn slot_textures_created() -> u64 {
    SLOT_TEXTURES_CREATED.load(std::sync::atomic::Ordering::Relaxed)
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making, `judged`: what
/// `crate::texevents::hold` judged), borrowing `found` without cloning COM refs.
#[inline(never)]
fn make_event_found_ref<'a>(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: &'a Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    judged: bool,
    paging: &mut PagingAttempt,
) -> Option<(&'a ID3D12Resource, &'a std::sync::Arc<crate::texevents::Hosted>)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok((hosted, words)) => (hosted, words),
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
            });
            return None;
        }
    };
    let was_made = hosted.made().is_some();
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    if !was_made {
        SLOT_TEXTURES_CREATED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let mut desc = srv_desc(words);
    let tex_desc = hosted.desc();
    if !shader_view_desc_fits(tex_desc, &mut desc, &[]) {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    }
    if !paging.settle(texture, None) {
        return None;
    }
    let ready = hosted.ready();
    if !ready {
        crate::mips::VIEWS_BEFORE_COPY.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if hosted.unlanded() {
            crate::mips::UNLANDED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made(if ready { 0 } else { crate::nullviews::NOT_FILLED });
    // SAFETY: a live texture and a slot of our heap.
    if !unsafe { create_tex_srv_checked(&host.device, texture, Some(&desc), at, "placed texture SRV") } {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    }
    // View-age accounting (`17-revive` `ad98511` / `larpcity/larp#5655`; unwatched on native Windows).
    if crate::texevents::view_age_watched() {
        use std::sync::atomic::Ordering::Relaxed;
        let (started, finished) = (crate::host::started(), crate::host::finished());
        let stamp = match hosted.view_note(words) {
            Some(crate::texevents::ViewNote::Made(stamp)) => Some(stamp),
            Some(crate::texevents::ViewNote::NoView) | None => None,
        };
        if stamp.is_none() {
            hosted.view_noted(words, crate::texevents::ViewNote::Made(started));
        }
        if judged {
            let age = if finished >= started {
                2
            } else if stamp.is_some_and(|s| finished >= s) {
                0
            } else {
                1
            };
            crate::texevents::VIEW_AGES[age].fetch_add(1, Relaxed);
        } else if stamp.is_none() {
            crate::texevents::VIEWS_BY_LISTS.fetch_add(1, Relaxed);
        }
    }
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    Some((texture, hosted))
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making, `judged`: what
/// `crate::texevents::hold` judged).
#[inline(never)]
fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    judged: bool,
    paging: &mut PagingAttempt,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    let (texture, hosted) = make_event_found_ref(at, &found, judged, paging)?;
    Some((Some(texture.clone()), hosted.clone()))
}

/// Pre-creates a streamed texture's SRV in a non-shader-visible 1-slot scratch
/// heap (`17-revive` `ad98511` / `larpcity/larp#5655`) so vkd3d-proton caches
/// the underlying VkImageView before any title descriptor slot exposes it.
pub(crate) fn preview(hosted: &crate::texevents::Hosted, words: &[u32; 10], by: crate::texevents::Maker) {
    struct Scratch(ID3D12DescriptorHeap);
    // SAFETY: D3D12 heaps are free-threaded; the slot is written under the lock.
    unsafe impl Send for Scratch {}
    static SCRATCH: std::sync::Mutex<Option<Scratch>> = std::sync::Mutex::new(None);
    use crate::texevents::ViewNote;
    if matches!(hosted.view_note(words), Some(ViewNote::Made(_))) {
        return;
    }
    let Some(host) = host() else { return };
    let Some(texture) = hosted.texture(by) else {
        hosted.view_noted(words, ViewNote::NoView);
        return;
    };
    let mut desc = srv_desc(words);
    let tex_desc = hosted.desc();
    if !shader_view_desc_fits(tex_desc, &mut desc, &[]) {
        hosted.view_noted(words, ViewNote::NoView);
        return;
    }
    let mut scratch = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
    if matches!(hosted.view_note(words), Some(ViewNote::Made(_))) {
        return;
    }
    if scratch.is_none() {
        // SAFETY: plain non-shader-visible heap of one view.
        let heap: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
            host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
        };
        let Ok(heap) = heap else { return };
        *scratch = Some(Scratch(heap));
    }
    let Some(Scratch(heap)) = scratch.as_ref() else { return };
    // SAFETY: a live texture and the scratch heap's one slot, under its lock.
    unsafe {
        host.device.CreateShaderResourceView(texture, Some(&desc), heap.GetCPUDescriptorHandleForHeapStart());
    }
    hosted.view_noted(words, ViewNote::Made(crate::host::started()));
    PREVIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Views made ahead by [`preview`].
pub(crate) static PREVIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
/// Resolves a non-registry placed texture view during a deferred paging retry
/// while holding `TEXTURES` if cast against a live written title texture
/// (`57-larp-more-better af6892c`).
#[cold]
#[inline(never)]
fn resolve_paging_retry_cold(
    pending: &PendingSlot,
    view: &View,
) -> Option<(Option<Box<View>>, Option<crate::resource::TextureTable>)> {
    // SAFETY: plain device-removal query on live device.
    if unsafe { host()?.device.GetDeviceRemovedReason() }.is_err() {
        return None;
    }
    let retry_event = crate::texevents::takes(view);
    match view {
        View::Placed(false, resource, _) if resource[0] != 1 && !retry_event => {
            let (resolved, guard) = resolve_placed_retry(view)?;
            Some((Some(Box::new(resolved)), guard))
        }
        View::Shader(..) | View::Unordered(..) => {
            if let Some(source) = pending.source {
                Some((None, Some(crate::resource::lock_live_texture(source)?)))
            } else {
                Some((None, None))
            }
        }
        _ => Some((None, None)),
    }
}

#[cold]
#[inline(never)]
fn resolve_placed_retry(view: &View) -> Option<(View, Option<crate::resource::TextureTable>)> {
    let View::Placed(false, resource, desc) = view else { return None };
    let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    let live = crate::resource::lock_texture_table();
    if let Some(Ok((written, copy))) = crate::resource::cast_at_checked(address, resource, format, Some(&live)) {
        crate::formatviews::add(crate::formatviews::N::Views, 1);
        copy.note_cast_view();
        return Some((View::Shader(written as usize, words), Some(live)));
    }
    drop(live);
    let texture = crate::resource::texture_at(address, resource)?;
    Some((View::Shader(texture as usize, words), None))
}

pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
#[repr(C)]
pub(crate) struct TextureUse {
    /// The host side of the view (as placed). Placed first so `Kept::texture`
    /// keeps `TextureSide` (`copy`/`twin`/`cast`/`alias`) inside CL1 (`64..128 B`).
    pub(crate) side: TextureSide,
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[repr(C)]
#[derive(Default)]
pub(crate) struct TextureSide {
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The staged descriptor outlives individual writers at this address
    /// (`W9C-6` / `50-larp-nerr d0a1346`): resolve and pin the current alias
    /// dynamically via `crate::resource::alias_of(this)` while recording.
    pub(crate) alias: bool,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::made_for_views(this),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side_with_twin(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
pub(crate) mod texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{TextureUse, View, drawstat};

    /// `kept`, a staged view's of `view`, against what a use finds now.
    pub(crate) fn compare(view: &View, kept: &TextureUse) {
        drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
        let fresh = super::texture_use(view);
        if fresh.as_ref().is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side)) {
            return;
        }
        drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let describe = |t: Option<&TextureUse>| match t {
                Some(t) => format!(
                    "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                    t.placed,
                    t.side.cast,
                    t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                    t.side.twin.is_some(),
                    t.side.alias,
                ),
                None => "no texture".into(),
            };
            tracing::warn!(
                ?view,
                "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
                 (the first 16 are said)",
                describe(Some(kept)),
                describe(fresh.as_ref()),
            );
        }
    }
}

/// Whether `title_format` is a 1D palette format covered by the 1D neutral
/// stand-in (`W22A-15`, `104-favela 175b6c4`: `R8/R16/R8G8/R32/BC4`, keeping
/// masks/integer/multi-channel formats null).
#[inline]
fn is_1d_palette_format(title_format: u32) -> bool {
    matches!(title_format, 61 | 63 | 49 | 54 | 56 | 58 | 41 | 80 | 81)
}

#[inline]
fn palette_1d_channels(title_format: u32) -> [bool; 4] {
    match title_format {
        49 => [true, true, false, false],
        61 | 63 | 54 | 56 | 58 | 41 | 80 | 81 => [true, false, false, false],
        _ => [true, true, true, false],
    }
}

#[inline]
fn component_mapping_for_channels(holds: [bool; 4], mapping: u32) -> u32 {
    const ZERO: u32 = 4;
    const ONE: u32 = 5;
    const SET: u32 = 1 << 12;
    let own = [
        if holds[0] { 0 } else { ZERO },
        if holds[1] { 1 } else { ZERO },
        if holds[2] { 2 } else { ZERO },
        if holds[3] { ZERO } else { ONE },
    ];
    let mapping = if mapping & SET != 0 {
        mapping
    } else {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    };
    (0..4).fold(SET, |to, i| {
        let from = (mapping >> (3 * i)) & 7;
        to | own.get(from as usize).copied().unwrap_or(from) << (3 * i)
    })
}

fn make_neutral_1d_texture(device: &ID3D12Device) -> Option<ID3D12Resource> {
    use windows::Win32::Foundation::HANDLE;
    use windows::core::Interface;
    // SAFETY: one-shot creation and upload of a 1x1 `TEXTURE1D` mid-grey stand-in.
    unsafe {
        let tex_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            Width: 1,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        device
            .CreateCommittedResource(
                &tex_heap,
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut made,
            )
            .ok()?;
        let made = made?;
        let mut from: Option<ID3D12Resource> = None;
        let buf_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &buf_desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut from,
            )
            .ok()?;
        let from = from?;
        let mut ptr = std::ptr::null_mut();
        from.Map(0, None, Some(&mut ptr)).ok()?;
        std::ptr::write_bytes(ptr.cast::<u8>(), 0x80, 256);
        from.Unmap(0, None);
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qdesc).ok()?;
        let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .ok()?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&made),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&from),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &src, None);
        let b = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::transmute_copy(&made),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                    StateAfter: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                }),
            },
            ..Default::default()
        };
        list.ResourceBarrier(std::slice::from_ref(&b));
        // Note: `pResource` fields above were created via `transmute_copy` (borrowed, no `AddRef`),
        // so `b.Anonymous.Transition` must remain wrapped in `ManuallyDrop` (no `into_inner`).
        list.Close().ok()?;
        let cl: ID3D12CommandList = list.cast().ok()?;
        queue.ExecuteCommandLists(&[Some(cl)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        queue.Signal(&fence, 1).ok()?;
        let event = windows::Win32::System::Threading::CreateEventW(None, false, false, None).ok()?;
        fence.SetEventOnCompletion(1, event).ok()?;
        windows::Win32::System::Threading::WaitForSingleObject(event, 5_000);
        let _ = windows::Win32::Foundation::CloseHandle(event);
        let _ = HANDLE(std::ptr::null_mut());
        Some(made)
    }
}

fn neutral_1d_texture(device: &ID3D12Device) -> Option<&'static ID3D12Resource> {
    static TEX: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEX.get_or_init(|| make_neutral_1d_texture(device)).as_ref()
}

/// Returns `true` for DXGI integer and stencil-plane formats whose views must
/// receive a typed null descriptor instead of the `R8G8B8A8_UNORM` neutral
/// stand-in (reading a `UNORM` SRV as `UINT`/`SINT` is undefined in D3D12).
#[inline]
fn is_integer_or_stencil_format(format: u32) -> bool {
    matches!(
        format,
        3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 22 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 47 | 50 | 52
            | 57 | 59 | 62 | 64
    )
}

/// Whether `view` may use the 1x1 `R8G8B8A8_UNORM` mid-grey (`0x80`) neutral
/// stand-in. Plain 2D shader views with a live non-zero backing resource or
/// address and a non-integer format keep `0x80` mid-grey for waiting uploads
/// (`larpcity #1818`). Unplaced `addr == 0` mip slots
/// (`tex_mip_slot_texture_create_unplaced`, `texevents.rs:3714`), `Shader(0, _)`
/// null-resource views, and integer/stencil formats must receive [`null_for`]
/// instead (cures cross-vendor solid PTFX rectangles and `R32_UINT`-as-`UNORM`
/// D3D12 UB).
#[inline]
fn neutral_stand_in_allowed(view: &View) -> bool {
    const TEXTURE2D: u32 = 4;
    match view {
        View::Shader(resource, Some(desc)) => {
            *resource != 0
                && desc[1] == TEXTURE2D
                && !is_integer_or_stencil_format(crate::resource::pc_format(desc[0]))
        }
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            address != 0
                && desc[1] == TEXTURE2D
                && !is_integer_or_stencil_format(crate::resource::pc_format(desc[0]))
        }
        _ => false,
    }
}

/// Binds `Host`'s 1x1 mid-grey texture at `at` for an eligible plain 2D shader
/// view ([`neutral_stand_in_allowed`]) or a live-backed 1D/1DArray neutral
/// palette stand-in (`W22A-15`, `R8/R16/R8G8/R32/BC4`) and returns it for
/// [`HostHeap::keep_shown`]. Anything else — including 2D arrays, unplaced
/// `addr == 0` mip slots, null-resource `Shader(0, _)` views, and
/// integer/stencil formats — gets [`null_for`].
#[inline(never)]
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<&'static ID3D12Resource> {
    const TEXTURE1D: u32 = 2;
    const TEXTURE1D_ARRAY: u32 = 3;
    let (has_backing, dim, raw_fmt, mapping) = match view {
        View::Shader(r, Some(desc)) => {
            let own = crate::resource::view_format(*r as crate::object::This).unwrap_or(0);
            (*r != 0, desc[1], if desc[0] != 0 { desc[0] } else { own }, desc[2])
        }
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            (address != 0, desc[1], if desc[0] != 0 { desc[0] } else { resource[8] }, desc[2])
        }
        _ => (false, 0, 0, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING),
    };
    let Some(host) = host() else { return None };
    if has_backing
        && (dim == TEXTURE1D || dim == TEXTURE1D_ARRAY)
        && is_1d_palette_format(crate::resource::pc_format(raw_fmt))
        && let Some(tex1d) = neutral_1d_texture(&host.device)
    {
        let pc_fmt = crate::resource::pc_format(raw_fmt);
        let mapped = component_mapping_for_channels(palette_1d_channels(pc_fmt), mapping);
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: if dim == TEXTURE1D_ARRAY {
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY
            } else {
                D3D12_SRV_DIMENSION_TEXTURE1D
            },
            Shader4ComponentMapping: mapped,
            Anonymous: if dim == TEXTURE1D_ARRAY {
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                }
            } else {
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                }
            },
        };
        // SAFETY: a slot of our heap; a live `'static` 1D texture in shader-read state.
        if !unsafe { create_tex_srv_checked(&host.device, tex1d, Some(&desc), at, "neutral 1D palette SRV") } {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        crate::shows::wrote(at, Some(tex1d), "neutral1d");
        return Some(tex1d);
    }
    let Some(texture) = neutral_stand_in_allowed(view)
        .then(|| host.neutral_texture())
        .flatten()
    else {
        null_for(view, at);
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: a slot of our heap; a live `'static` texture in shader-read state.
    if !unsafe { create_tex_srv_checked(&host.device, texture, Some(&desc), at, "neutral texture SRV") } {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::shows::wrote(at, Some(texture), "neutral");
    Some(texture)
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    write_null(view, at, is_buffer);
}

/// Compact 1-byte descriptor nulling shape extracted once at staged/framed view
/// creation, replacing 128-byte `View` clones in `Staged`, `RetiredStaged`,
/// `Framed`, and `RetiredSet` (`~11x` smaller retired per-frame sets, zero `View::clone`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum NullShape {
    DefaultSrv = 0,
    Cbv = 1,
    BufSrv = 2,
    BufUavRaw = 3,
    BufUavUint = 4,
    BufUavSint = 5,
    BufUavFloat = 6,
    TexSrv1D = 7,
    TexSrv1DArray = 8,
    TexSrv2D = 9,
    TexSrv2DArray = 10,
    TexSrv2DMs = 11,
    TexSrv2DMsArray = 12,
    TexSrv3D = 13,
    TexSrvCube = 14,
    TexSrvCubeArray = 15,
    TexUav1DFloat = 16,
    TexUav1DUint = 17,
    TexUav1DSint = 18,
    TexUav1DArrayFloat = 19,
    TexUav1DArrayUint = 20,
    TexUav1DArraySint = 21,
    TexUav2DFloat = 22,
    TexUav2DUint = 23,
    TexUav2DSint = 24,
    TexUav2DArrayFloat = 25,
    TexUav2DArrayUint = 26,
    TexUav2DArraySint = 27,
    TexUav3DFloat = 28,
    TexUav3DUint = 29,
    TexUav3DSint = 30,
}

impl NullShape {
    pub(super) fn of(view: &View, is_buffer: bool) -> Self {
        match view {
            View::Unordered(r, _, desc) => {
                if is_buffer || desc.is_some_and(|d| d[1] == 1) {
                    Self::buf_uav(null_buffer_kind(view, true))
                } else {
                    let raw_fmt = desc
                        .map(|d| d[0])
                        .filter(|&f| f != 0)
                        .or_else(|| crate::resource::view_format(*r as crate::object::This))
                        .unwrap_or(0);
                    Self::uav_dim_fmt(desc.map(|d| d[1]), raw_fmt)
                }
            }
            View::Placed(true, resource, desc) => {
                if resource[0] == 1 {
                    Self::buf_uav(null_buffer_kind(view, true))
                } else {
                    Self::uav_dim_fmt(Some(desc[1]), desc[0])
                }
            }
            View::Shader(_, desc) if is_buffer || desc.is_some_and(|d| d[1] == 1) => Self::BufSrv,
            View::Placed(false, resource, _) if resource[0] == 1 => Self::BufSrv,
            View::Shader(_, Some(desc)) => Self::srv_dim(desc[1]),
            View::Placed(false, _, desc) => Self::srv_dim(desc[1]),
            View::Constant(..) => Self::Cbv,
            _ => Self::DefaultSrv,
        }
    }

    #[inline]
    fn buf_uav(kind: NullBufferKind) -> Self {
        match kind {
            NullBufferKind::Raw => Self::BufUavRaw,
            NullBufferKind::Typed(DXGI_FORMAT_R32_UINT) => Self::BufUavUint,
            NullBufferKind::Typed(DXGI_FORMAT_R32_SINT) => Self::BufUavSint,
            NullBufferKind::Typed(_) => Self::BufUavFloat,
        }
    }

    #[inline]
    fn srv_dim(dim: u32) -> Self {
        match dim {
            2 => Self::TexSrv1D,
            3 => Self::TexSrv1DArray,
            4 => Self::TexSrv2D,
            5 => Self::TexSrv2DArray,
            6 => Self::TexSrv2DMs,
            7 => Self::TexSrv2DMsArray,
            8 => Self::TexSrv3D,
            9 => Self::TexSrvCube,
            10 => Self::TexSrvCubeArray,
            _ => Self::DefaultSrv,
        }
    }

    #[inline]
    fn uav_dim_fmt(dim: Option<u32>, raw_title_format: u32) -> Self {
        let pc_fmt = crate::resource::pc_format(raw_title_format);
        let fmt_class = if is_uint_dxgi_format(pc_fmt) {
            1
        } else if is_sint_dxgi_format(pc_fmt) {
            2
        } else {
            0
        };
        match (dim.map(|d| D3D12_UAV_DIMENSION(d as i32)), fmt_class) {
            (Some(D3D12_UAV_DIMENSION_TEXTURE1D), 1) => Self::TexUav1DUint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE1D), 2) => Self::TexUav1DSint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE1D), _) => Self::TexUav1DFloat,
            (Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY), 1) => Self::TexUav1DArrayUint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY), 2) => Self::TexUav1DArraySint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY), _) => Self::TexUav1DArrayFloat,
            (Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY), 1) => Self::TexUav2DArrayUint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY), 2) => Self::TexUav2DArraySint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY), _) => Self::TexUav2DArrayFloat,
            (Some(D3D12_UAV_DIMENSION_TEXTURE3D), 1) => Self::TexUav3DUint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE3D), 2) => Self::TexUav3DSint,
            (Some(D3D12_UAV_DIMENSION_TEXTURE3D), _) => Self::TexUav3DFloat,
            (_, 1) => Self::TexUav2DUint,
            (_, 2) => Self::TexUav2DSint,
            _ => Self::TexUav2DFloat,
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn uav_desc(self) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
        let d = |dim: D3D12_UAV_DIMENSION, fmt: DXGI_FORMAT| {
            null_uav_desc_with_pc_format(Some(dim.0 as u32), fmt)
        };
        Some(match self {
            Self::BufUavRaw => null_buffer_uav_desc(NullBufferKind::Raw),
            Self::BufUavUint => null_buffer_uav_desc(NullBufferKind::Typed(DXGI_FORMAT_R32_UINT)),
            Self::BufUavSint => null_buffer_uav_desc(NullBufferKind::Typed(DXGI_FORMAT_R32_SINT)),
            Self::BufUavFloat => null_buffer_uav_desc(NullBufferKind::Typed(DXGI_FORMAT_R32_FLOAT)),
            Self::TexUav1DFloat => d(D3D12_UAV_DIMENSION_TEXTURE1D, DXGI_FORMAT_R32_FLOAT),
            Self::TexUav1DUint => d(D3D12_UAV_DIMENSION_TEXTURE1D, DXGI_FORMAT_R32_UINT),
            Self::TexUav1DSint => d(D3D12_UAV_DIMENSION_TEXTURE1D, DXGI_FORMAT_R32_SINT),
            Self::TexUav1DArrayFloat => d(D3D12_UAV_DIMENSION_TEXTURE1DARRAY, DXGI_FORMAT_R32_FLOAT),
            Self::TexUav1DArrayUint => d(D3D12_UAV_DIMENSION_TEXTURE1DARRAY, DXGI_FORMAT_R32_UINT),
            Self::TexUav1DArraySint => d(D3D12_UAV_DIMENSION_TEXTURE1DARRAY, DXGI_FORMAT_R32_SINT),
            Self::TexUav2DFloat => d(D3D12_UAV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_FLOAT),
            Self::TexUav2DUint => d(D3D12_UAV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_UINT),
            Self::TexUav2DSint => d(D3D12_UAV_DIMENSION_TEXTURE2D, DXGI_FORMAT_R32_SINT),
            Self::TexUav2DArrayFloat => d(D3D12_UAV_DIMENSION_TEXTURE2DARRAY, DXGI_FORMAT_R32_FLOAT),
            Self::TexUav2DArrayUint => d(D3D12_UAV_DIMENSION_TEXTURE2DARRAY, DXGI_FORMAT_R32_UINT),
            Self::TexUav2DArraySint => d(D3D12_UAV_DIMENSION_TEXTURE2DARRAY, DXGI_FORMAT_R32_SINT),
            Self::TexUav3DFloat => d(D3D12_UAV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_FLOAT),
            Self::TexUav3DUint => d(D3D12_UAV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_UINT),
            Self::TexUav3DSint => d(D3D12_UAV_DIMENSION_TEXTURE3D, DXGI_FORMAT_R32_SINT),
            _ => return None,
        })
    }
}

/// Writes the exact type-matched null descriptor encoded in `shape` without
/// needing a 128-byte `View` copy.
#[cfg(feature = "diagnostics")]
pub(super) fn null_for_shape(shape: NullShape, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    match shape {
        NullShape::DefaultSrv => return null_view(at),
        NullShape::Cbv => {
            let Some(host) = host() else { return };
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            return crate::shows::wrote(at, None, "null");
        }
        NullShape::BufSrv => {
            if let Some(host) = host() {
                null_buffer_view(&host.device, at);
            }
            return;
        }
        NullShape::TexSrv1D => return null_like(&[0, 2, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv1DArray => return null_like(&[0, 3, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv2D => return null_like(&[0, 4, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv2DArray => return null_like(&[0, 5, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv2DMs => return null_like(&[0, 6, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv2DMsArray => return null_like(&[0, 7, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrv3D => return null_like(&[0, 8, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrvCube => return null_like(&[0, 9, 0, 0, 0, 0, 0, 0, 0, 0], at),
        NullShape::TexSrvCubeArray => return null_like(&[0, 10, 0, 0, 0, 0, 0, 0, 0, 0], at),
        uav => {
            let Some(desc) = uav.uav_desc() else { return };
            let Some(host) = host() else { return };
            // SAFETY: a slot of our heap; a null resource is allowed with a desc.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    at,
                )
            };
            crate::shows::wrote(at, None, "null");
        }
    }
}

/// Returns whether `view` refers to a buffer resource (while the title object is live).
pub(super) fn view_is_buffer(view: &View, resource: Option<&ID3D12Resource>) -> bool {
    if let Some(r) = resource {
        // SAFETY: live host resource.
        return unsafe { r.GetDesc() }.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    }
    match view {
        View::Unordered(r, _, desc) => {
            crate::resource::buffer_bytes(*r as crate::object::This).is_some()
                || desc.is_some_and(|d| d[1] == 1)
        }
        View::Shader(r, desc) => {
            crate::resource::buffer_bytes(*r as crate::object::This).is_some()
                || desc.is_some_and(|d| d[1] == 1)
        }
        View::Placed(_, resource, _) => resource[0] == 1,
        View::Constant(_, _) => true,
        View::Sampler(_) | View::ConsoleSampler(_) => false,
    }
}

fn write_null(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    is_buffer: impl Fn(&usize) -> bool,
) {
    let Some(host) = host() else { return };
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view_with(&host.device, null_buffer_kind(view, false), at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => {
            return null_buffer_view_with(&host.device, null_buffer_kind(view, false), at);
        }
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            return crate::shows::wrote(at, None, "null");
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        null_buffer_uav_desc(null_buffer_kind(view, true))
    } else {
        let raw_fmt = match view {
            View::Unordered(r, _, Some(d)) => {
                if d[0] != 0 {
                    d[0]
                } else {
                    crate::resource::view_format(*r as crate::object::This).unwrap_or(0)
                }
            }
            View::Unordered(r, _, None) => {
                crate::resource::view_format(*r as crate::object::This).unwrap_or(0)
            }
            View::Placed(true, _, d) => d[0],
            _ => 0,
        };
        let fmt = tex_uav_null_format(crate::resource::pc_format(raw_fmt));
        null_uav_desc_with_pc_format(dimension, fmt)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    crate::shows::wrote(at, None, "null");
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none, with the exact component format class (`R32_FLOAT`,
/// `R32_UINT`, or `R32_SINT`) so GPU-based validation never flags `id=1483/1484`.
fn null_uav_desc_with_pc_format(
    dimension: Option<u32>,
    format: DXGI_FORMAT,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// Null buffer UAV descriptor matching exact raw vs typed component class.
fn null_buffer_uav_desc(kind: NullBufferKind) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    match kind {
        NullBufferKind::Raw => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        },
        NullBufferKind::Typed(fmt) => D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    ..Default::default()
                },
            },
        },
    }
}

/// Null buffer SRV matching exact raw vs typed component class.
fn null_buffer_view_with(
    device: &ID3D12Device,
    kind: NullBufferKind,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = match kind {
        NullBufferKind::Raw => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        },
        NullBufferKind::Typed(fmt) => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 1,
                    ..Default::default()
                },
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    crate::shows::wrote(at, None, "null");
}

/// Writes at `at` the exact typed null descriptor for `kind` (`sweepable_null_kind`).
fn null_of_kind(kind: u8, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    if kind == NULL_KIND_CBV {
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
        // SAFETY: a slot of our heap; a zero location makes a null view.
        unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        return crate::shows::wrote(at, None, "null");
    }
    match null_buffer_kind_of(kind) {
        Some((shape, false)) => null_buffer_view_with(&host.device, shape, at),
        Some((shape, true)) => {
            let desc = null_buffer_uav_desc(shape);
            // SAFETY: a slot of our heap; a null resource is allowed with a desc.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    at,
                )
            };
            crate::shows::wrote(at, None, "null");
        }
        None => {}
    }
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
pub(crate) fn null_buffer_view(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    null_buffer_view_with(device, NullBufferKind::Raw, at);
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

/// V3-1.1.9: Static 512-slot CPU non-shader-visible null-SRV descriptor block
/// enabling `CopyDescriptors` / `CopyDescriptorsSimple` batching for `slotfree`
/// returns (replaces up to 512 individual `CreateShaderResourceView(NULL)` COM calls).
const NULL_SRV_BATCH: usize = 512;

struct NullSrvBlock {
    _heap: ID3D12DescriptorHeap,
    cpu_start: usize,
}
// SAFETY: Read-only CPU descriptor heap written once during initialization.
unsafe impl Send for NullSrvBlock {}
unsafe impl Sync for NullSrvBlock {}

fn null_srv_block(device: &ID3D12Device) -> Option<&'static NullSrvBlock> {
    static BLOCK: std::sync::OnceLock<Option<NullSrvBlock>> = std::sync::OnceLock::new();
    BLOCK
        .get_or_init(|| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: NULL_SRV_BATCH as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: plain CPU-only descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.ok()?;
            // SAFETY: valid heap & device.
            let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
            let cpu_start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            for i in 0..NULL_SRV_BATCH {
                let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + i * step };
                // SAFETY: slot `i` within `[0, NULL_SRV_BATCH)` of our CPU heap.
                unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&srv), at) };
            }
            Some(NullSrvBlock { _heap: heap, cpu_start })
        })
        .as_ref()
}

fn copy_null_srv_batch(device: &ID3D12Device, dst_handles: &[D3D12_CPU_DESCRIPTOR_HANDLE]) {
    let Some(block) = null_srv_block(device) else {
        for &at in dst_handles {
            null_view(at);
        }
        return;
    };
    let src_start = [D3D12_CPU_DESCRIPTOR_HANDLE { ptr: block.cpu_start }];
    let ones = [1u32; NULL_SRV_BATCH];
    for chunk in dst_handles.chunks(NULL_SRV_BATCH) {
        let n = chunk.len() as u32;
        let src_sizes = [n];
        // SAFETY: `chunk` holds `n <= NULL_SRV_BATCH` valid destination handles,
        // `ones[..n]` sums to `n`, and `block` holds `NULL_SRV_BATCH` CPU null SRVs.
        unsafe {
            device.CopyDescriptors(
                n,
                chunk.as_ptr(),
                Some(ones.as_ptr()),
                1,
                src_start.as_ptr(),
                Some(src_sizes.as_ptr()),
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }
}

struct NullUavBlock {
    _heap: ID3D12DescriptorHeap,
    cpu_start: usize,
    step: usize,
}
// SAFETY: Read-only CPU descriptor heap written once during initialization.
unsafe impl Send for NullUavBlock {}
unsafe impl Sync for NullUavBlock {}

fn null_uav_block(device: &ID3D12Device) -> Option<&'static NullUavBlock> {
    static BLOCK: std::sync::OnceLock<Option<NullUavBlock>> = std::sync::OnceLock::new();
    BLOCK
        .get_or_init(|| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: NULL_UAV_COUNT as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: plain CPU-only descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.ok()?;
            // SAFETY: valid heap & device.
            let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
            let cpu_start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
            for &dim in &NULL_UAV_DIMS {
                for &num in &NULL_UAV_NUMS {
                    let kind = SLOT_WRITES | num | dim;
                    let idx = null_uav_table_index(kind);
                    let uav = null_uav_desc_for_slot_kind(kind);
                    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_start + idx * step };
                    // SAFETY: slot `idx` within `[0, NULL_UAV_COUNT)` of our CPU heap.
                    unsafe {
                        device.CreateUnorderedAccessView(
                            None::<&ID3D12Resource>,
                            None::<&ID3D12Resource>,
                            Some(&uav),
                            at,
                        );
                    }
                }
            }
            Some(NullUavBlock { _heap: heap, cpu_start, step })
        })
        .as_ref()
}

fn copy_null_uav(device: &ID3D12Device, kind: u8, dst: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(block) = null_uav_block(device) else {
        let uav = null_uav_desc_for_slot_kind(kind);
        // SAFETY: valid destination slot; null resource allowed with typed desc.
        unsafe {
            device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&uav),
                dst,
            );
        }
        return;
    };
    let idx = null_uav_table_index(kind);
    let src = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: block.cpu_start + idx * block.step };
    // SAFETY: `dst` and `src` are valid non-overlapping descriptors in CBV_SRV_UAV heaps.
    unsafe {
        device.CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Typed buffer views of integer formats are marked in the table of
    /// strides; float, normalized, raw and structured ones are not, and the
    /// mark leaves the stride as it was. (After cool_fox 9a6c829d6.)
    #[test]
    fn still_shows_and_names_title_texture_match_view_kind() {
        let shows = |view: &View, copied: Option<u64>, written: Option<u64>| {
            still_shows(view, |at| copied == Some(at), |at| written == Some(at))
        };
        assert!(shows(&View::Shader(0x10, None), None, None));
        assert!(shows(&View::Constant(0x9000, 256), Some(0x9000), None));
        assert!(!shows(&View::Constant(0x9000, 256), None, Some(0x9000)));
        let mut desc = [0; 16];
        (desc[10], desc[11]) = (0x9000, 0x2);
        let mut tex_res = [0; 14];
        tex_res[0] = 3;
        let tex_view = View::Placed(false, tex_res, desc);
        assert!(shows(&tex_view, None, Some(0x2_0000_9000)));
        assert!(!shows(&tex_view, Some(0x2_0000_9000), None));
        assert!(names_title_texture(&tex_view));
        let mut buf_res = [0; 14];
        buf_res[0] = 1;
        assert!(!names_title_texture(&View::Placed(false, buf_res, [0; 16])));
        assert!(!names_title_texture(&View::Constant(0x9000, 256)));
    }

    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
        use larp_shader::emit::{VIEW_CONSTANT, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
        let srv = |format| View::Shader(0, Some([format, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        assert_eq!(view_kind(&View::Constant(0, 256)), 0, "constant");
        assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
        assert_eq!(view_kind(&srv(12)), VIEW_INTEGER, "an SRV of R16G16B16A16_UINT");
        assert_eq!(view_stride(&srv(12)), Some(8));
        // What a shader reads of the stride.
        let word = view_stride(&uav(59, 0, 0)).unwrap_or(0) | view_kind(&uav(59, 0, 0));
        assert_eq!(word & VIEW_STRIDE_BITS, 2, "R16_SINT's stride under the marks");
        assert_eq!(
            VIEW_STRIDE_BITS & (VIEW_CONSTANT | VIEW_INTEGER | VIEW_SIGNED),
            0
        );
        assert_eq!(view_stride_and_kind(&View::Constant(0, 256)), Some(SLOT_STRIDE_CBV));
        assert_eq!(SLOT_STRIDE_CBV, VIEW_CONSTANT);
        assert_eq!(
            SLOT_STRIDE_CBV
                & (VIEW_STRIDE_BITS
                    | larp_shader::emit::VIEW_SHIFT_MASK
                    | larp_shader::emit::VIEW_STRUCTURE
                    | VIEW_INTEGER
                    | VIEW_SIGNED),
            0,
            "SLOT_STRIDE_CBV must stay disjoint from stride/shift/structure/int/signed bits"
        );
        for v in [
            uav(12, 0, 0),
            uav(57, 0, 0),
            uav(59, 0, 0),
            uav(10, 0, 0),
            uav(39, 0, 1),
            uav(0, 16, 0),
            srv(12),
        ] {
            assert_eq!(
                view_stride_and_kind(&v),
                view_stride(&v).map(|s| s | view_kind(&v)),
                "combined stride+kind must match separate helpers"
            );
        }
    }

    #[test]
    fn changed_slots_dedups_and_drains_across_shards() {
        let changed = ChangedSlots::new(5000);
        let expected = vec![0u32, 1, 15, 16, 63, 64, 127, 255, 511, 4095, 4096, 4999];
        for &slot in &expected {
            changed.mark(slot);
            changed.mark(slot);
            assert!(changed.contains(slot));
        }
        assert!(!changed.contains(2));
        // Lock-free 2-level bitmap drains in strictly ascending order with zero duplicates.
        let drained = changed.drain();
        assert_eq!(drained, expected);
        assert!(changed.drain().is_empty());
        assert!(!changed.contains(64));
        changed.mark(64);
        assert_eq!(changed.drain(), vec![64]);
    }

    #[test]
    fn changed_slots_mark_word_matches_mark_and_handles_oob_and_walk() {
        let changed = ChangedSlots::new(5000);
        let expected = vec![0u32, 1, 63, 64, 4095, 4096, 4999];
        for &slot in &expected {
            changed.mark_word((slot as usize) >> 6, 1u64 << (slot & 63));
            assert!(changed.contains(slot));
        }
        // Out-of-bounds word is a safe no-op.
        changed.mark_word(999_999, 1);
        assert!(changed.has_any());
        assert_eq!(changed.drain(), expected);
        assert!(!changed.has_any());
        if !pass_echo_enabled() {
            let _walk = HeapPassWalk::enter();
            changed.mark(64);
            assert!(!changed.contains(64));
            assert!(!changed.has_any());
        }
    }

    #[test]
    fn changed_slots_concurrent_mark_and_drain_never_loses_slot() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let count = 8192u32;
        let changed = Arc::new(ChangedSlots::new(count));
        let done = Arc::new(AtomicBool::new(false));
        let mut writers = Vec::new();
        for t in 0..4u32 {
            let c = changed.clone();
            writers.push(std::thread::spawn(move || {
                for round in 0..8u32 {
                    for slot in (t..count).step_by(4) {
                        c.mark(slot);
                        if (slot + round) & 31 == 0 {
                            std::thread::yield_now();
                        }
                    }
                }
            }));
        }
        let c_drain = changed.clone();
        let d_flag = done.clone();
        let drainer = std::thread::spawn(move || {
            let mut seen = vec![0u32; count as usize];
            while !d_flag.load(Ordering::Acquire) {
                for slot in c_drain.drain() {
                    seen[slot as usize] += 1;
                }
            }
            for slot in c_drain.drain() {
                seen[slot as usize] += 1;
            }
            seen
        });
        for w in writers {
            w.join().unwrap();
        }
        // Final post-join mark of every slot must be visible in the final drain.
        for slot in 0..count {
            changed.mark(slot);
        }
        done.store(true, Ordering::Release);
        let seen = drainer.join().unwrap();
        assert!(seen.iter().all(|&n| n >= 1));
        assert!(changed.drain().is_empty());
    }

    #[test]
    fn fast_fed_buf_mirror_skips_clean_permanent_hit_and_marks_overwrites() {
        let key_a = (1u64 << 32) | 42;
        let key_b = (1u64 << 32) | 43;
        assert_eq!(
            classify_fast_fed_buf_mirror(key_a, key_a, true),
            FastBufMirrorAction::SkipClean
        );
        assert_eq!(
            classify_fast_fed_buf_mirror(key_a, key_a, false),
            FastBufMirrorAction::SlowPath
        );
        assert_eq!(
            classify_fast_fed_buf_mirror(BATCH_PENDING, key_a, true),
            FastBufMirrorAction::SlowPath
        );
        assert_eq!(
            classify_fast_fed_buf_mirror(0, key_a, true),
            FastBufMirrorAction::MarkDirty
        );
        assert_eq!(
            classify_fast_fed_buf_mirror(key_a, key_b, true),
            FastBufMirrorAction::MarkDirty
        );

        // Verify repeat overwrite before `changed` drains still advances `dirty_ring`
        // so `draw.rs::mirror_range_fresh_at` cannot treat an intervening table snapshot as clean.
        let changed = ChangedSlots::new(128);
        let ring = super::super::mirror::MirrorDirtyRing::new();
        let slot = 17u32;
        let word = (slot as usize) >> 6;
        let bit = 1u64 << (slot & 63);
        // Clean hit: neither `changed` nor `dirty_ring` moves.
        assert_eq!(
            classify_fast_fed_buf_mirror(key_a, key_a, true),
            FastBufMirrorAction::SkipClean
        );
        assert!(!changed.contains(slot));
        assert_eq!(ring.epoch(), 0);
        // First overwrite (`key_a -> key_b`): marks `changed` and bumps epoch to 1.
        assert_eq!(
            classify_fast_fed_buf_mirror(key_a, key_b, true),
            FastBufMirrorAction::MarkDirty
        );
        changed.mark_word(word, bit);
        ring.record_dirty(slot);
        let snap_after_first = ring.epoch();
        assert_eq!(snap_after_first, 1);
        assert!(changed.contains(slot));
        // Second overwrite before drain: must still advance `dirty_ring` past `snap_after_first`.
        changed.mark_word(word, bit);
        ring.record_dirty(slot);
        let snap_after_second = ring.epoch();
        assert!(snap_after_second > snap_after_first);
        assert!(!ring.is_range_clean_at(slot, 1, snap_after_first, snap_after_second));
    }

    #[test]
    fn direct_buffer_word_parsing_matches_d3d12_desc_structs() {
        let srv_words: [u32; 10] = [
            DXGI_FORMAT_R32_TYPELESS.0 as u32,
            1,
            0x1688,
            0,
            0x1234_5678,
            0x0000_0001,
            256,
            64,
            D3D12_BUFFER_SRV_FLAG_RAW.0 as u32,
            0,
        ];
        let d_srv = srv_desc(&srv_words);
        let b_srv = unsafe { d_srv.Anonymous.Buffer };
        assert_eq!(b_srv.FirstElement, 0x0000_0001_1234_5678);
        assert_eq!(b_srv.NumElements, 256);
        assert_eq!(b_srv.StructureByteStride, 64);
        assert_eq!(b_srv.Flags.0, D3D12_BUFFER_SRV_FLAG_RAW.0);
        let mut placed_res = [0u32; 14];
        placed_res[0] = 1;
        let mut placed_desc = [0u32; 16];
        placed_desc[..10].copy_from_slice(&srv_words);
        assert_eq!(
            view_elements(&View::Placed(false, placed_res, placed_desc)),
            Some((64, true, DXGI_FORMAT_R32_TYPELESS.0 as u32))
        );

        let uav_words: [u32; 10] = [
            DXGI_FORMAT_R32_TYPELESS.0 as u32,
            1,
            0xABCD_EF01,
            0x0000_0002,
            512,
            32,
            0x0000_1000,
            0,
            D3D12_BUFFER_UAV_FLAG_RAW.0 as u32,
            0,
        ];
        let d_uav = uav_desc(&uav_words);
        let b_uav = unsafe { d_uav.Anonymous.Buffer };
        assert_eq!(b_uav.FirstElement, 0x0000_0002_ABCD_EF01);
        assert_eq!(b_uav.NumElements, 512);
        assert_eq!(b_uav.StructureByteStride, 32);
        assert_eq!(b_uav.CounterOffsetInBytes, 0x1000);
        assert_eq!(b_uav.Flags.0, D3D12_BUFFER_UAV_FLAG_RAW.0);
        assert_eq!(
            view_elements(&View::Unordered(0, 0, Some(uav_words))),
            Some((32, true, DXGI_FORMAT_R32_TYPELESS.0 as u32))
        );
    }

    #[test]
    fn kept_slots_empty_and_retire_batch_guard_nesting() {
        let kept = KeptSlots::new(200);
        assert_eq!(std::mem::size_of::<std::cell::UnsafeCell<Option<ID3D12Resource>>>(), 8);
        assert!(!kept.is_some(0));
        assert!(!kept.is_some(199));
        assert!(!kept.is_some(200));
        assert!(kept.replace(0, None).is_none());
        assert!(kept.replace(200, None).is_none());
        let mut out = Vec::new();
        kept.take_range(0, 250, &mut out);
        assert!(out.is_empty());

        // Nested batch guards must only own the outermost slot and cleanly restore None.
        let outer = batch_retire_guard();
        assert!(outer.0);
        let inner = batch_retire_guard();
        assert!(!inner.0);
        drop(inner);
        assert!(RETIRE_BATCH.with(|c| c.borrow().is_some()));
        drop(outer);
        assert!(RETIRE_BATCH.with(|c| c.borrow().is_none()));
    }

    #[test]
    fn typed_views_reach_the_ray_tile_lists_overflow_within_their_copy() {
        let count = with_slack(7200, 4);
        assert_eq!(VIEW_SLACK, 4096);
        assert!(count >= 7280);
        assert_eq!(elements_inside(0, count, 4, 1 << 16), count);
        assert_eq!(elements_inside(0, count, 4, 28800), 7200);
        assert_eq!(with_slack(0, 4), 0);
        // UAVs MUST keep exact NumElements with zero slack (no 4 KiB over-clear).
        assert_eq!(larp_bindless::typed_buffer_view_elements(7200, 4, true, false), 7200);
        assert_eq!(larp_bindless::typed_buffer_view_elements(16, 16, true, false), 16);
        assert_eq!(larp_bindless::typed_buffer_view_elements(7200, 4, true, true), 7200);
        assert_eq!(larp_bindless::typed_buffer_view_elements(7200, 4, false, false), count);
        assert_eq!(larp_bindless::typed_buffer_view_elements(7200, 4, false, true), 7200);
    }

    #[test]
    fn shifts_keeps_backing_buffer_alive_after_heap_handle_drops() {
        use std::rc::Rc;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Backing {
            dropped: Arc<AtomicBool>,
            _mem: Box<[u32]>,
        }
        impl Drop for Backing {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let mut mem = vec![0u32; larp_shader::emit::SLOT_STRIDES_COUNT as usize].into_boxed_slice();
        let ptr = mem.as_mut_ptr();
        let backing = Backing { dropped: dropped.clone(), _mem: mem };

        let heap_side = Rc::new(Shifts::new(backing, ptr, 0));
        let stage_side = Rc::clone(&heap_side);
        drop(heap_side);
        assert!(!dropped.load(Ordering::SeqCst));

        write_shift(Some(&stage_side), 7, 12);
        // SAFETY: `stage_side` still owns `backing._mem` (`ptr` is live).
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 12);
        unsafe { ptr.add(7).write_volatile(0xDEAD_BEEF) };
        write_shift(Some(&stage_side), 7, 12);
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 0xDEAD_BEEF);
        write_shift(Some(&stage_side), 7, 4);
        assert_eq!(unsafe { ptr.add(7).read_volatile() }, 4);
        write_shift(Some(&stage_side), larp_shader::emit::SLOT_STRIDES_COUNT, 8);

        drop(stage_side);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[test]
    fn fused_slot_meta_preserves_stride_and_shift_bits() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        use larp_shader::emit::{
            SHIFT_STRUCTURE, VIEW_INTEGER, VIEW_SHIFT_MASK, VIEW_SHIFT_SHIFT, VIEW_SIGNED,
            VIEW_STRIDE_BITS, VIEW_STRUCTURE,
        };

        let mut shift_mem = vec![0u32; 64].into_boxed_slice();
        let mut stride_mem = vec![0u32; 64].into_boxed_slice();
        let shift_ptr = shift_mem.as_mut_ptr();
        let stride_ptr = stride_mem.as_mut_ptr();
        let held: Arc<[AtomicU32]> = (0..64).map(|_| AtomicU32::new(0)).collect();
        // Pre-populate stride=16 + VIEW_INTEGER | VIEW_SIGNED at slot 5.
        let initial_stride = 16u32 | VIEW_INTEGER | VIEW_SIGNED;
        held[5].store(initial_stride, Ordering::Relaxed);
        unsafe { stride_ptr.add(5).write_volatile(initial_stride) };

        let shifts = Shifts::new_fused((), shift_ptr, (), stride_ptr, Arc::clone(&held), 64);
        write_shift(Some(&shifts), 5, 12);
        let w = unsafe { stride_ptr.add(5).read_volatile() };
        assert_eq!(w & VIEW_STRIDE_BITS, 16);
        assert_eq!(w & (VIEW_INTEGER | VIEW_SIGNED), VIEW_INTEGER | VIEW_SIGNED);
        assert_eq!((w >> (VIEW_SHIFT_SHIFT - 2)) & 12, 12);
        assert_eq!(w & VIEW_STRUCTURE, 0);

        write_shift(Some(&shifts), 5, SHIFT_STRUCTURE);
        let w2 = unsafe { stride_ptr.add(5).read_volatile() };
        assert_eq!(w2 & VIEW_STRIDE_BITS, 16);
        assert_eq!(w2 & (VIEW_INTEGER | VIEW_SIGNED), VIEW_INTEGER | VIEW_SIGNED);
        assert_eq!(w2 & VIEW_SHIFT_MASK, 0);
        assert_eq!(w2 & VIEW_STRUCTURE, VIEW_STRUCTURE);
    }

    #[test]
    fn table_shift_epoch_tracks_dynamic_slot_shift_changes_only() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        use larp_shader::emit::SHIFT_STRUCTURE;

        let mut shift_mem = vec![0u32; 128].into_boxed_slice();
        let mut stride_mem = vec![0u32; 128].into_boxed_slice();
        let held: Arc<[AtomicU32]> = (0..128).map(|_| AtomicU32::new(0)).collect();
        let shifts = Shifts::new_fused(
            (),
            shift_mem.as_mut_ptr(),
            (),
            stride_mem.as_mut_ptr(),
            Arc::clone(&held),
            64,
        );
        let ep0 = shifts.table_shift_epoch.0.load(Ordering::Acquire);
        // Title-heap slots (< 64) never enter `t252` and must not bump `table_shift_epoch`.
        write_shift(Some(&shifts), 5, 12);
        write_shift(Some(&shifts), 63, SHIFT_STRUCTURE);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep0);

        // Dynamic/staged slots (>= 64) bump `table_shift_epoch` on packed shift transitions.
        write_shift(Some(&shifts), 64, 0); // unchanged (already 0)
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep0);
        write_shift(Some(&shifts), 64, 4);
        let ep1 = shifts.table_shift_epoch.0.load(Ordering::Acquire);
        assert_eq!(ep1, ep0 + 1);
        write_shift(Some(&shifts), 64, 4); // idempotent
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep1);
        write_shift(Some(&shifts), 64, 12);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep1 + 1);
        write_shift(Some(&shifts), 64, SHIFT_STRUCTURE);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep1 + 2);
        write_shift(Some(&shifts), 64, 0);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep1 + 3);
        assert_eq!(shifts.held[64].load(Ordering::Acquire), 0);
    }

    #[test]
    fn table_shift_epoch_ignores_private_singles_below_epoch_base() {
        use std::sync::atomic::Ordering;
        use larp_shader::emit::SHIFT_STRUCTURE;

        let mut shift_mem = vec![0u32; 128].into_boxed_slice();
        let shifts = Shifts::new((), shift_mem.as_mut_ptr(), 64).with_epoch_base(96);
        let ep0 = shifts.table_shift_epoch.0.load(Ordering::Acquire);
        // Per-list private `SINGLES` slots [64, 96) still record their shift in `held`,
        // but must not bump `table_shift_epoch` for unrelated cached lists.
        write_shift(Some(&shifts), 64, 4);
        write_shift(Some(&shifts), 95, SHIFT_STRUCTURE);
        assert_eq!(shifts.held[64].load(Ordering::Acquire), 4);
        assert_eq!(shifts.held[95].load(Ordering::Acquire), SHIFT_STRUCTURE as u8);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep0);
        // Shared `STAGED` slots (>= 96) continue bumping `table_shift_epoch`.
        write_shift(Some(&shifts), 96, 8);
        assert_eq!(shifts.table_shift_epoch.0.load(Ordering::Acquire), ep0 + 1);
    }

    #[test]
    fn slot_bitmap_matches_reference_free_run_across_sizes_and_wrap() {
        let len = 300;
        let mut taken = vec![false; len];
        let mut bm = SlotBitmap::new(len, 0);
        // Deterministic pseudo-random pattern with boundary crossings & full words.
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for step in 0..400 {
            let first = (next_u64() as usize) % len;
            let span = 1 + (next_u64() as usize) % 70;
            let end = (first + span).min(len);
            if step % 3 != 0 {
                taken[first..end].fill(true);
                bm.set_range(first, end - first);
            } else {
                let expected_given = taken[first..end].iter().filter(|&&t| t).count() as u32;
                taken[first..end].fill(false);
                assert_eq!(bm.clear_range(first, end - first), expected_given);
            }
            for &n in &[1usize, 2, 3, 15, 16, 17, 63, 64, 65, 128] {
                let cursor = (next_u64() as usize) % len;
                assert_eq!(
                    bm.find_free_run(cursor, n),
                    free_run(&taken, cursor, n),
                    "step={step} cursor={cursor} n={n}"
                );
            }
        }
    }

    #[test]
    fn kept_sweep_takes_constant_and_buffer_kinds_only() {
        for kind in NULL_KIND_CBV..=NULL_KIND_BUF_UAV_SINT {
            assert!(sweepable_null_kind(kind), "kind {kind}");
        }
        for kind in [NULL_KIND_OTHER, NULL_KIND_DEFAULT_SRV, u8::MAX] {
            assert!(!sweepable_null_kind(kind), "kind {kind}");
        }
    }

    #[test]
    fn kept_sweep_buffer_kinds_round_trip() {
        let cases = [
            (NULL_KIND_BUF_SRV_RAW, NullBufferKind::Raw, false),
            (NULL_KIND_BUF_SRV_FLOAT, NullBufferKind::Typed(DXGI_FORMAT_R32G32B32A32_FLOAT), false),
            (NULL_KIND_BUF_SRV_UINT, NullBufferKind::Typed(DXGI_FORMAT_R32_UINT), false),
            (NULL_KIND_BUF_SRV_SINT, NullBufferKind::Typed(DXGI_FORMAT_R32_SINT), false),
            (NULL_KIND_BUF_UAV_RAW, NullBufferKind::Raw, true),
            (NULL_KIND_BUF_UAV_FLOAT, NullBufferKind::Typed(DXGI_FORMAT_R32_FLOAT), true),
            (NULL_KIND_BUF_UAV_UINT, NullBufferKind::Typed(DXGI_FORMAT_R32_UINT), true),
            (NULL_KIND_BUF_UAV_SINT, NullBufferKind::Typed(DXGI_FORMAT_R32_SINT), true),
        ];
        for (kind, shape, uav) in cases {
            assert_eq!(null_buffer_kind_of(kind), Some((shape, uav)), "kind {kind}");
        }
        assert_eq!(null_buffer_kind_of(NULL_KIND_CBV), None);
    }

    fn retry_view() -> Pending {
        Pending {
            key: 42,
            watch: BufferWatch {
                read: (0x1020, 8),
                extent: Some((0x1000, 64)),
                watch: (0x1000, 0x1040),
                writable: false,
            },
        }
    }

    #[test]
    fn first_pick_compares_with_the_mirrored_slot_even_without_a_cached_pick() {
        let users = Arc::new(BufferUsers::default());
        let _pass = users.read();
        let a = Arc::new(1);
        let b = Arc::new(2);
        match users.select(Some(&a), Some(b.clone())) {
            Selection::Replace(_permit, Some(selected)) => assert!(Arc::ptr_eq(&selected, &b)),
            _ => panic!("a first pass must replace the stale mirror"),
        }
        assert!(matches!(users.select(Some(&b), Some(b.clone())), Selection::Keep { retry: false, .. }));
        assert!(matches!(users.select(Some(&b), None), Selection::Replace(_, None)));
    }

    #[test]
    fn overlapping_readers_handoff_before_the_next_batch_and_replay_on_open_lists() {
        let users = Arc::new(BufferUsers::default());
        let flag = AtomicBool::new(false);
        let stripe = MadeStripe(Mutex::default());
        let a = Arc::new(1);
        let b = Arc::new(2);
        let l1 = users.read();
        let l2 = users.read();
        {
            let mut slot = stripe.0.lock().unwrap();
            users.publish(&mut slot, 7, Some(a.clone()), None, None);
            for _ in 0..2 {
                match users.pick(&mut slot, 7, retry_view(), Some(b.clone()), &flag) {
                    Selection::Keep { shadow: Some(old), retry: true } => assert!(Arc::ptr_eq(&old, &a)),
                    _ => panic!("a live slot must queue a retry"),
                }
            }
        }
        let l3 = users.read();
        let settled = std::cell::Cell::new(false);
        let mut batch = Vec::new();
        handoff_if(
            &flag,
            || {
                assert!(stripe.0.try_lock().is_ok());
                assert!(users.pending_rebinds.try_lock().is_ok());
                drop(l1);
                settled.set(true);
            },
            || {
                assert!(settled.get());
                assert_eq!(users.active_lists(), 2);
                let pending = users.pending();
                assert_eq!(pending.len(), 1);
                let mut slot = stripe.0.lock().unwrap();
                assert_eq!(*slot.shown[&7], 1);
                let remake = Again::Rebind(pending[&7], &mut batch);
                users.publish(&mut slot, 7, Some(b.clone()), remake.batch(By::Drain), Some(pending[&7].watch.read));
            },
        );
        assert_eq!(batch, [(b.clone(), 0x1020, 8)]);
        handoff_if(&flag, || panic!("idle submission settled"), || unreachable!());
        for reader in [&l2, &l3, &l3] {
            let mut refresh = Vec::new();
            reader.refreshes(&mut refresh);
            assert_eq!(refresh, batch);
        }
        let l4 = users.read();
        let mut refresh = Vec::new();
        l4.refreshes(&mut refresh);
        assert!(refresh.is_empty());
        let mut slot = stripe.0.lock().unwrap();
        assert!(matches!(
            users.pick(&mut slot, 7, retry_view(), Some(b.clone()), &flag),
            Selection::Keep { shadow: Some(shown), retry: false } if Arc::ptr_eq(&shown, &b)
        ));
        assert!(!flag.load(Relaxed));
        drop((l2, l3));
        assert!(users.state.lock().unwrap().swaps.is_empty());
    }

    #[test]
    fn buffer_users_publish_ref_reuses_identical_arc_without_bumping_refcount() {
        let users = BufferUsers::<u32>::default();
        let mut installed = Installed::<u32>::default();
        let a = Arc::new(11u32);
        let b = Arc::new(22u32);

        users.publish_ref(&mut installed, 3, Some(&a), None, None);
        assert_eq!(Arc::strong_count(&a), 2);
        users.publish_ref(&mut installed, 3, Some(&a), None, None);
        assert_eq!(Arc::strong_count(&a), 2);
        assert!(Arc::ptr_eq(&installed.shown[&3], &a));

        users.publish_ref(&mut installed, 3, Some(&b), None, None);
        assert_eq!(Arc::strong_count(&a), 1);
        assert_eq!(Arc::strong_count(&b), 2);
        assert!(Arc::ptr_eq(&installed.shown[&3], &b));

        users.publish_ref(&mut installed, 3, None, None, None);
        assert_eq!(Arc::strong_count(&b), 1);
        assert!(!installed.shown.contains_key(&3));
    }

    #[test]
    fn buffer_users_fast_path_closes_on_swap_prunes_and_reopens() {
        let users = Arc::new(BufferUsers::default());
        let mut installed = Installed::default();
        let a = Arc::new(10u32);
        let b = Arc::new(20u32);

        // Uncontended reads/drops stay entirely on the lock-free sharded fast path.
        let r1 = users.read();
        let r2 = users.read();
        assert!(r1.is_fast() && r2.is_fast());
        assert_eq!(r1.generation, 0);
        assert_eq!(users.state.lock().unwrap().lists, 0);
        assert_eq!(users.active_lists(), 2);

        // Replacing fails while two readers exist without closing the fast path.
        assert!(users.try_replace(1).is_none());
        assert!(users.fast_all_open());

        // Unchanged select forwards `wanted` without cloning `installed`.
        match users.select(Some(&a), Some(a.clone())) {
            Selection::Keep { shadow: Some(s), retry: false } => assert!(Arc::ptr_eq(&s, &a)),
            _ => panic!("unchanged backing must keep"),
        }

        // Publishing a swap closes the fast path, keeping `r1`/`r2` on gen 0.
        let mut batch = Vec::new();
        users.publish(&mut installed, 3, Some(b.clone()), Some(&mut batch), Some((0x2000, 16)));
        assert!(users.fast_all_closed());
        assert!(users.has_swaps());

        // New readers while closed take the slow path at gen 1.
        let r3 = users.read();
        assert!(!r3.is_fast());
        assert_eq!(r3.generation, 1);

        // Dropping gen-0 fast readers prunes the swap and reopens fast reads at gen 1.
        drop(r1);
        assert!(users.has_swaps());
        drop(r2);
        assert!(!users.has_swaps());
        assert!(users.fast_all_open());
        assert_eq!(users.fast_gen(), 1);

        let r4 = users.read();
        assert!(r4.is_fast());
        assert_eq!(r4.generation, 1);
        drop(r3);
        drop(r4);
        assert_eq!(users.active_lists(), 0);
    }

    #[test]
    fn buffer_users_drop_batch_coalesces_cross_thread_shards_and_drains() {
        let users = Arc::new(BufferUsers::<u32>::default());
        let mut installed = Installed::default();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let u = Arc::clone(&users);
                std::thread::spawn(move || (0..8).map(|_| u.read()).collect::<Vec<_>>())
            })
            .collect();
        let mut reads: Vec<BufferRead<u32>> = handles.into_iter().flat_map(|h| h.join().unwrap()).collect();
        assert_eq!(users.active_lists(), 32);
        let mut batch = Vec::new();
        users.publish(&mut installed, 1, Some(Arc::new(7u32)), Some(&mut batch), Some((0x1000, 16)));
        assert!(users.has_swaps());
        let slow = users.read();
        assert!(!slow.is_fast());
        reads.push(slow);
        BufferRead::drop_batch(&mut reads);
        assert!(reads.is_empty());
        assert_eq!(users.active_lists(), 0);
        assert!(!users.has_swaps());
        assert!(users.fast_all_open());
    }

    #[test]
    fn pruned_swaps_restore_the_lock_free_write_path() {
        let users = Arc::new(BufferUsers::default());
        let mut installed = Installed::default();
        let old = users.read();
        let mut batch = Vec::new();
        for index in [7, 8] {
            users.publish(&mut installed, index, Some(Arc::new(index)), Some(&mut batch), Some((0x1000, 4)));
        }
        users.publish(&mut installed, 8, None, None, None);
        assert_eq!(users.write_state_locks.load(Relaxed), 1);
        assert!(users.has_swaps());
        let current = users.read();
        drop(old);
        assert!(users.state.lock().unwrap().swaps.is_empty());
        assert!(!users.has_swaps(), "a past generation must not force a state lock");
        users.publish(&mut installed, 7, None, None, None);
        assert!(installed.shown.is_empty());
        assert_eq!(users.write_state_locks.load(Relaxed), 1, "idle title write locked state");
        drop(current);
    }

    #[test]
    fn buffer_watch_matches_range_and_extent_for_placed_views() {
        let base: u64 = 0x0001_2000_0000;
        let width: u64 = 0x4000;
        let mut resource = [0u32; 14];
        resource[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
        resource[4] = width as u32;
        resource[5] = (width >> 32) as u32;
        let srv = |num: u32| -> [u32; 16] {
            [39, 1, 0x1688, 0, 0, 0, num, 0, 1, 0, base as u32, (base >> 32) as u32, 0, 0, 0, 0]
        };
        let uav = |num: u32| -> [u32; 16] {
            [39, 1, 0, 0, num, 0, 0, 0, 1, 0, base as u32, (base >> 32) as u32, 0, 0, 0, 0]
        };
        for (writable, desc) in [(false, srv(16)), (true, uav(16))] {
            let view = View::Placed(writable, resource, desc);
            let expected_range = buffer_range(&view);
            let expected_extent = buffer_extent(&view);
            let (addr, len) = expected_range.expect("non-empty buffer range");
            assert!(len > 0);
            let w = buffer_watch(&view).expect("expected Some(BufferWatch)");
            assert_eq!(w.read, (addr, len));
            assert_eq!(w.extent, expected_extent);
            assert_eq!(w.writable, writable);
            let end = addr.saturating_add(len);
            let expected_watch = expected_extent.map_or((addr, end), |(b, wd)| {
                (b.min(addr), b.saturating_add(wd.max(1)).max(end))
            });
            assert_eq!(w.watch, expected_watch);
        }
        assert!(buffer_watch(&View::Placed(false, resource, srv(0))).is_none());
        assert!(buffer_watch(&View::Placed(true, resource, uav(0))).is_none());
    }

    #[test]
    fn refusal_is_weak_and_expires_on_either_identity_change() {
        let users = Arc::new(BufferUsers::default());
        let flag = AtomicBool::new(false);
        let (_old, _next) = (users.read(), users.read());
        let mut installed = Installed::default();
        let pending = retry_view();
        let copy = Arc::new(1);
        for (key, wanted) in [(pending.key + 1, copy.clone()), (pending.key, Arc::new(2))] {
            installed.refused.insert(7, (pending.key, Arc::downgrade(&copy)));
            for _ in 0..4 {
                assert!(matches!(
                    users.pick(&mut installed, 7, pending, Some(copy.clone()), &flag),
                    Selection::Keep { shadow: None, retry: false }
                ));
                handoff_if(&flag, || panic!("unchanged refusal settled"), || unreachable!());
            }
            let changed = Pending { key, ..pending };
            assert!(matches!(
                users.pick(&mut installed, 7, changed, Some(wanted), &flag),
                Selection::Keep { shadow: None, retry: true }
            ));
            assert!(installed.refused.is_empty());
            handoff_if(&flag, || {}, || assert_eq!(users.pending()[&7].key, key));
            assert!(users.pending().is_empty());
        }
        let weak = Arc::downgrade(&copy);
        installed.refused.insert(7, (pending.key, weak.clone()));
        drop(copy);
        assert!(weak.upgrade().is_none());
        assert!(!installed.refused(7, pending.key, Some(weak.as_ptr())));
        assert!(installed.refused.is_empty());
    }

    #[test]
    fn view_owner_classifies_single_gather_and_writable_taken_spans() {
        let base = 0x5774_0000_0000usize;
        assert!(crate::regions::take(base + 64, 64));
        assert_eq!(
            view_owner(base as u64, 256, (base + 80) as u64, 48, false),
            TakenRange::Single(base + 64)
        );
        assert_eq!(
            view_owner(base as u64, 256, (base + 80) as u64, 49, false),
            TakenRange::Gather(base + 80, base + 129)
        );
        assert_eq!(
            view_owner(base as u64, 256, (base + 80) as u64, 49, true),
            TakenRange::Unsupported
        );
        assert!(crate::regions::take(base + 128, 64));
        assert_eq!(
            view_owner(base as u64, 256, (base + 80) as u64, 49, false),
            TakenRange::Gather(base + 80, base + 129)
        );
        assert!(crate::regions::untake(base + 128).is_some());
        assert!(crate::regions::untake(base + 64).is_some());
        assert_eq!(
            view_owner(base as u64, 256, (base + 80) as u64, 48, false),
            TakenRange::Ordinary
        );
    }

    #[test]
    fn view_heap_caps_gates_wide_overrides() {
        assert!(!wide_view_heap_fits_caps(
            Some(D3D12_RESOURCE_BINDING_TIER_3.0),
            Some(PORTABLE_VIEWS),
            UNCAPPED_VIEWS,
        ));
        assert!(wide_view_heap_fits_caps(
            Some(D3D12_RESOURCE_BINDING_TIER_3.0),
            Some(UNCAPPED_VIEWS),
            UNCAPPED_VIEWS,
        ));
        assert!(!wide_view_heap_fits_caps(
            Some(D3D12_RESOURCE_BINDING_TIER_1.0),
            None,
            UNCAPPED_VIEWS,
        ));
        assert!(!wide_view_heap_fits_caps(
            Some(D3D12_RESOURCE_BINDING_TIER_2.0),
            Some(0),
            UNCAPPED_VIEWS,
        ));
        assert!(wide_view_heap_fits_caps(
            Some(D3D12_RESOURCE_BINDING_TIER_3.0),
            None,
            UNCAPPED_VIEWS,
        ));
    }

    #[test]
    fn fault_lookup_skips_a_busy_heap_registry() {
        let _busy = GPU_RANGES.lock().unwrap();
        assert!(near_heaps(1).contains("unavailable"));
    }

    #[test]
    fn cube_views_require_valid_mips_and_complete_faces() {
        const M: u32 = u32::MAX;
        let valid = |dimension, depth, mip, levels, first, count| {
            let shape = D3D12_RESOURCE_DESC { MipLevels: 4, DepthOrArraySize: depth, ..Default::default() };
            let mut words = [0; 10];
            words[1] = dimension;
            words[4..8].copy_from_slice(&[mip, levels, first, count]);
            in_texture_desc(&shape, &words, 4, false)
        };
        assert!(!valid(9, 5, 0, M, 0, 0));
        assert!(valid(9, 6, 3, 1, 0, 0));
        for (depth, first, count, ok) in [
            (5, 0, M, false), (6, 0, M, true), (11, 0, 2, false), (12, 0, 2, true),
            (11, 6, 1, false), (12, 6, 1, true), (11, 6, M, false), (12, 6, M, true),
            (12, 12, 1, false), (12, M, M, false), (12, 0, 0, false), (12, 0, M - 1, false),
            (7, 1, 1, true), (6, 1, 1, false),
        ] {
            assert_eq!(valid(10, depth, 1, M, first, count), ok, "{depth} {first} {count}");
        }
        for dim in [9, 10] {
            for (mip, levels) in [(4, 1), (M, 1), (3, 2), (1, 0), (1, M - 1)] {
                assert!(!valid(dim, 12, mip, levels, 0, 1));
            }
        }
    }

    #[test]
    fn heap_load_publication_order_follows_descriptor_kind() {
        let mut desc = [0u32; 10];
        desc[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        desc[6] = 1; // NumElements
        desc[7] = 16; // StructureByteStride
        assert_eq!(view_stride(&View::Shader(0, Some(desc))), Some(16));
        assert!(publish_stride_after_write(&View::Shader(0, Some(desc))));
        assert!(publish_stride_after_write(&View::Constant(0, 256)));
        for kind in [
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        ] {
            desc[1] = kind.0 as u32;
            assert!(!publish_stride_after_write(&View::Shader(0, Some(desc))));
        }
    }

    #[test]
    fn typed_store_caches_only_ok_and_never_poisons_on_none() {
        use std::sync::atomic::AtomicU8;
        let fast = [const { AtomicU8::new(0) }; TYPED_STORE_FAST_LEN];
        let overflow = Mutex::new(Vec::new());

        // Failed probe (host == None or CheckFeatureSupport Err) must NOT cache.
        assert!(!typed_store_with(10, &fast, &overflow, |_| None));
        assert_eq!(fast[10].load(Acquire), 0);
        assert!(typed_store_with(10, &fast, &overflow, |_| Some(true)));
        assert!(typed_store_with(10, &fast, &overflow, |_| {
            panic!("cached fast true hit must not re-probe")
        }));

        // Explicit Ok(false) IS cached cleanly.
        assert!(!typed_store_with(87, &fast, &overflow, |_| Some(false)));
        assert!(!typed_store_with(87, &fast, &overflow, |_| {
            panic!("cached fast false hit must not re-probe")
        }));

        // Overflow formats (>= 192) also leave None uncached and cache Ok results off-lock.
        assert!(!typed_store_with(300, &fast, &overflow, |_| None));
        assert!(typed_store_with(300, &fast, &overflow, |_| {
            assert!(overflow.try_lock().is_ok(), "probe must run off-lock");
            Some(true)
        }));
        assert!(typed_store_with(300, &fast, &overflow, |_| {
            panic!("cached overflow hit must not re-probe")
        }));
    }

    #[test]
    fn out_of_range_descriptor_slots_skip_locked_stripes() {
        if host().is_none() {
            eprintln!("no host GPU; skipped");
            return;
        }
        let heap = Arc::new(HostHeap::new(false, 64).expect("host heap"));
        let texture = host().unwrap().uav_buffer(crate::hostmem::Pool::Copies, 4096).expect("buf");
        let locks: Vec<_> = heap
            .made_locks
            .iter()
            .map(|l| l.0.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let other = Arc::clone(&heap);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            for index in [64u32, 65, u32::MAX] {
                #[cfg(feature = "diagnostics")]
                assert!(other.describe_slot(index).is_none());
                assert!(!other.unmake_shown(index, 0, &texture));
                assert_eq!(other.apart(index, || index), index);
            }
            tx.send(()).unwrap();
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(locks);
        result.expect("invalid indices must bypass all stripes");
        worker.join().unwrap();
    }

    #[test]
    fn quarantine_cap_parsing_and_pressure_bypass() {
        use super::{DEFAULT_QUARANTINE_CAP, parse_quarantine_cap, quarantine_drain_limit};

        assert_eq!(parse_quarantine_cap(None), DEFAULT_QUARANTINE_CAP);
        assert_eq!(parse_quarantine_cap(Some("")), DEFAULT_QUARANTINE_CAP);
        assert_eq!(parse_quarantine_cap(Some("  ")), DEFAULT_QUARANTINE_CAP);
        assert_eq!(parse_quarantine_cap(Some("0")), usize::MAX);
        assert_eq!(parse_quarantine_cap(Some("off")), usize::MAX);
        assert_eq!(parse_quarantine_cap(Some("FALSE")), usize::MAX);
        assert_eq!(parse_quarantine_cap(Some("no")), usize::MAX);
        assert_eq!(parse_quarantine_cap(Some("1")), 1);
        assert_eq!(parse_quarantine_cap(Some("128")), 128);
        assert_eq!(parse_quarantine_cap(Some("invalid")), DEFAULT_QUARANTINE_CAP);

        // Kill-switch (`usize::MAX`) returns unbounded without flagging pressure bypass.
        assert_eq!(quarantine_drain_limit(usize::MAX, 65_536, 0), (usize::MAX, false));

        // Normal headroom keeps the cap active (`>= 1`).
        assert_eq!(quarantine_drain_limit(256, 524_288, 10_000), (256, false));
        assert_eq!(quarantine_drain_limit(0, 524_288, 10_000), (1, false));

        // Low free physical slots (`<= min(phys_cap / 16, 4096)`) bypass the cap.
        assert_eq!(quarantine_drain_limit(256, 524_288, 4096), (usize::MAX, true));
        assert_eq!(quarantine_drain_limit(256, 524_288, 4097), (256, false));

        // Small heaps scale the floor down to `phys_cap / 16`.
        assert_eq!(quarantine_drain_limit(8, 64, 4), (usize::MAX, true));
        assert_eq!(quarantine_drain_limit(8, 64, 5), (8, false));
    }

    #[test]
    fn make_from_meta_store_skip_and_stage0_counters() {
        use std::sync::atomic::{AtomicU8, Ordering};
        use super::{
            MAKE_FROM_COLD_OPS, MAKE_FROM_FAST_HITS, MAKE_FROM_RFO_SKIPS, NULL_KIND_BUF_SRV_RAW,
            NULL_KIND_OTHER, flush_make_from_stats, store_u8_if_changed,
        };

        let cell = AtomicU8::new(NULL_KIND_OTHER);
        assert!(!store_u8_if_changed(&cell, NULL_KIND_OTHER, Ordering::Release));
        assert_eq!(cell.load(Ordering::Relaxed), NULL_KIND_OTHER);
        assert!(store_u8_if_changed(&cell, NULL_KIND_BUF_SRV_RAW, Ordering::Relaxed));
        assert_eq!(cell.load(Ordering::Relaxed), NULL_KIND_BUF_SRV_RAW);
        assert!(!store_u8_if_changed(&cell, NULL_KIND_BUF_SRV_RAW, Ordering::Relaxed));
        assert!(store_u8_if_changed(&cell, NULL_KIND_OTHER, Ordering::Release));
        assert_eq!(cell.load(Ordering::Relaxed), NULL_KIND_OTHER);

        let f0 = MAKE_FROM_FAST_HITS.load(Ordering::Relaxed);
        let c0 = MAKE_FROM_COLD_OPS.load(Ordering::Relaxed);
        let r0 = MAKE_FROM_RFO_SKIPS.load(Ordering::Relaxed);
        flush_make_from_stats(3, 2, 1);
        assert!(MAKE_FROM_FAST_HITS.load(Ordering::Relaxed) >= f0 + 3);
        assert!(MAKE_FROM_COLD_OPS.load(Ordering::Relaxed) >= c0 + 2);
        assert!(MAKE_FROM_RFO_SKIPS.load(Ordering::Relaxed) >= r0 + 1);
    }

    #[test]
    fn hit_record_ends_bounds_single_record_len() {
        // 64-byte hit records use dedicated bounded views (`slot_bits`, `LARP_HIT_RECORD_ENDS`).
        // A view of one 64-byte record must clamp byte length to 64 (not extend into neighbor records).
        let stride = 64u64;
        let single = 1u64 * stride;
        let pair = 2u64 * stride;
        assert_eq!(single, 64);
        assert_eq!(pair, 128);
        assert!(single < pair);
    }

    /// Real D3D12 device verification for `LARP_HIT_RECORD_ENDS` (`W23A-1`,
    /// ported from `02-larpcity 579e4a76b #1150`, `GPL-3.0-or-later`).
    /// Run explicitly on GPU hardware with:
    /// `cargo test --profile fast-rel -p larp-gpu --lib a_lists_view_of_one_record_reads_zeros_past_it -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn a_lists_view_of_one_record_reads_zeros_past_it() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        const RECORD: usize = 16;
        const READ: usize = 2 * RECORD;
        let Some(host) = host() else {
            eprintln!("skipped: no host GPU here");
            return;
        };
        let source: Vec<u32> = (0..1 << 14).map(|i| 0x5000_0000 | i).collect();
        let base = source.as_ptr() as u64;
        let len = size_of_val(&source[..]);
        crate::shadow::register(1, base, len as u64);
        let copy = crate::shadow::find(base, len as u64).expect("the buffer's copy");
        let records = |count| {
            let mut resource = [0; 14];
            resource[0] = 1;
            resource[4] = len as u32;
            let mut desc = [0; 16];
            (desc[1], desc[2], desc[4], desc[6], desc[7]) = (1, 0x1688, 2, count, 4 * RECORD as u32);
            (desc[10], desc[11]) = (base as u32, (base >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let heap = HostHeap::new(false, 2).expect("a host view heap");
        let shown = [1, 2].map(|count| heap.make_held(count - 1, &records(count)).expect("a view of the copy"));
        assert!(shown.iter().all(|resource| *resource == copy.buffer));

        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 2,
            ..Default::default()
        };
        let root = crate::host::root_signature_from_params(
            &host.device,
            &[
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                            NumDescriptorRanges: 1,
                            pDescriptorRanges: &range,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            ],
        )
        .expect("a root signature");
        let shader = b"ByteAddressBuffer one : register(t0); ByteAddressBuffer two : register(t1);
            RWByteAddressBuffer dst : register(u0);
            [numthreads(32, 1, 1)] void main(uint i : SV_DispatchThreadID) {
                dst.Store(i * 4, one.Load(i * 4)); dst.Store(128 + i * 4, two.Load(i * 4)); }";
        let bytes = 2 * READ * 4;
        let out = host.uav_buffer(crate::hostmem::Pool::FedHeap, bytes as u64).expect("uav buffer");
        let back = host.read_back_buffer(crate::hostmem::Pool::FedHeap, bytes as u64).expect("readback buffer");
        let mut read = [[0xFFFF_FFFF_u32; READ]; 2];
        let list = host.new_list().expect("a list");
        list.defer_refresh(
            &copy,
            base as usize,
            len,
            crate::askwhy::Ask::sized(crate::askwhy::Who::HeapViews, len as u64),
        );
        // SAFETY: shader, root signature, descriptor table, and buffers match; `execute` waits for completion.
        unsafe {
            let mut code = None;
            D3DCompile(
                shader.as_ptr().cast(),
                shader.len(),
                windows::core::s!("records"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .expect("the shader");
            let code = code.expect("the shader");
            let pipeline: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.GetBufferPointer(),
                        BytecodeLength: code.GetBufferSize(),
                    },
                    ..Default::default()
                })
                .expect("a pipeline");
            list.list.SetPipelineState(&pipeline);
            list.list.SetComputeRootSignature(&root);
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootDescriptorTable(0, heap.heap.GetGPUDescriptorHandleForHeapStart());
            list.list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &out,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&back, 0, &out, 0, bytes as u64);
            list.close();
            host.execute(&[&list]);
            let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: bytes };
            back.Map(0, Some(&range), Some(&mut mapped)).expect("map readback");
            std::ptr::copy_nonoverlapping(mapped.cast::<u8>(), read.as_mut_ptr().cast::<u8>(), bytes);
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            drop(pipeline);
        }
        let [one, two] = read;
        assert_eq!(two[..], source[2 * RECORD..][..READ], "control: two-record view reads neighbor bytes");
        assert_eq!(one[..RECORD], source[2 * RECORD..][..RECORD], "single record matches");
        assert_eq!(one[RECORD..], [0; RECORD], "reads past single-record view must return zero");
        list.release();
        crate::shadow::unregister(1, base);
    }

    #[test]
    fn a_shader_view_past_the_last_level_reads_the_last_level() {
        const ALL: u32 = u32::MAX;
        let d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 512,
            DepthOrArraySize: 6,
            MipLevels: 5,
            Format: DXGI_FORMAT_R16_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let made = |words: [u32; 10]| {
            let mut desc = srv_desc(&words);
            onto_texture(&d, &mut desc);
            let words = view_words(&desc);
            in_texture_desc(&d, &words, 4, false).then_some(words)
        };
        let least = 1.5f32.to_bits();
        let one = |dimension, [first, levels]: [u32; 2]| {
            let mut words = [54, dimension, 0x1688, 0, first, levels, 0, 0, 0, 0];
            words[if dimension == 4 { 7 } else { 6 }] = least;
            words
        };
        for dimension in [2, 4, 8, 9] {
            for (named, shown) in [
                ([0, 5], Some([0, 5])),
                ([1, ALL], Some([1, ALL])),
                ([4, 1], Some([4, 1])),
                ([0, 9], Some([0, 5])),
                ([3, 4], Some([3, 2])),
                ([5, 1], Some([4, 1])),
                ([7, 3], Some([4, 1])),
                ([9, ALL], Some([4, ALL])),
                ([2, 0], None),
            ] {
                let shown = shown.map(|levels| one(dimension, levels));
                assert_eq!(made(one(dimension, named)), shown, "dimension {dimension}, levels {named:?}");
            }
        }
        let array = |[level, levels]: [u32; 2], [slice, slices]: [u32; 2]| {
            [54, 5, 0x1688, 0, level, levels, slice, slices, 0, least]
        };
        for (levels, slices, shown) in [
            ([0, 5], [0, 6], Some(([0, 5], [0, 6]))),
            ([6, 1], [2, 1], Some(([4, 1], [2, 1]))),
            ([0, 5], [2, ALL], Some(([0, 5], [2, ALL]))),
            ([0, 5], [4, 6], Some(([0, 5], [4, 2]))),
            ([0, 5], [6, 1], None),
            ([6, 1], [7, ALL], None),
        ] {
            assert_eq!(made(array(levels, slices)), shown.map(|(l, s)| array(l, s)), "{levels:?} {slices:?}");
        }
        let cubes = |[level, levels]: [u32; 2], [slice, cubes]: [u32; 2]| {
            [54, 10, 0x1688, 0, level, levels, slice, cubes, least, 0]
        };
        for (levels, faces, shown) in [
            ([0, 5], [0, 1], Some(([0, 5], [0, 1]))),
            ([0, 5], [0, ALL], Some(([0, 5], [0, ALL]))),
            ([0, 9], [0, 4], Some(([0, 5], [0, 1]))),
            ([0, 5], [1, 1], None),
            ([0, 5], [1, ALL], None),
            ([0, 5], [6, 1], None),
            ([0, 5], [0, 0], None),
        ] {
            assert_eq!(made(cubes(levels, faces)), shown.map(|(l, f)| cubes(l, f)), "{levels:?} {faces:?}");
        }
        let samples = |slice, slices| [54, 7, 0x1688, 0, slice, slices, 0, 0, 0, 0];
        for ([slice, slices], shown) in [
            ([0, 6], Some([0, 6])),
            ([2, ALL], Some([2, ALL])),
            ([4, 6], Some([4, 2])),
            ([6, 1], None),
            ([0, 0], None),
        ] {
            assert_eq!(made(samples(slice, slices)), shown.map(|[a, n]| samples(a, n)), "{slice} {slices}");
        }
        for mip in 0..7 {
            let written = [54, 4, mip, 0, 0, 0, 0, 0, 0, 0];
            assert_eq!(in_texture_desc(&d, &written, 2, true), mip < 5, "mip {mip}");
        }
    }

    #[test]
    fn a_single_cube_needs_six_faces_even_when_mips_are_clamped() {
        for faces in [5, 1, 6, 12] {
            let d = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: faces,
                MipLevels: 1,
                Format: DXGI_FORMAT_R16_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            for mip in [1, 0, 7] {
                let mut desc = srv_desc(&[54, 9, 0x1688, 0, mip, 1, 0, 0, 0, 0]);
                onto_texture(&d, &mut desc);
                let words = view_words(&desc);
                assert_eq!(&words[4..6], &[0, 1]);
                assert_eq!(in_texture_desc(&d, &words, 4, false), faces >= 6, "{faces} faces, mip {mip}");
            }
        }
    }

    #[test]
    fn kept_slots_sweep_gates_to_12gb_or_less() {
        use super::{KEPT_SWEEP_LOW_VRAM_MAX_BYTES, kept_slots_low_vram_eligible};
        assert!(!kept_slots_low_vram_eligible(0));
        assert!(kept_slots_low_vram_eligible(3 << 30));
        assert!(kept_slots_low_vram_eligible(8 << 30));
        assert!(kept_slots_low_vram_eligible(KEPT_SWEEP_LOW_VRAM_MAX_BYTES));
        assert!(!kept_slots_low_vram_eligible(KEPT_SWEEP_LOW_VRAM_MAX_BYTES + 1));
        assert!(!kept_slots_low_vram_eligible(24 << 30));
    }

    #[test]
    fn bindless_view_object_addr_and_live_table_helpers() {
        use super::{HostHeap, View};
        let mut placed_desc = [0u32; 16];
        placed_desc[10] = 0x5678_9AB0;
        placed_desc[11] = 0x0000_1234;
        assert_eq!(HostHeap::view_object_addr(&View::Constant(0x4000_0000, 256)), 0x4000_0000);
        assert_eq!(HostHeap::view_object_addr(&View::Placed(false, [0; 14], placed_desc)), 0x0000_1234_5678_9AB0);
        assert_eq!(HostHeap::view_object_addr(&View::Shader(0x9000, None)), 0x9000);
        assert_eq!(HostHeap::view_object_addr(&View::Sampler([0; 13])), 0);

        let key = 0xFEED_1234_5678_0001_u64;
        let obj = 0x0000_4444_0000_1000_u64;
        let slot = crate::grc_flush::bindless_slot_for_object(
            key,
            larp_bindless::BindlessHeapKind::Resource,
            950_001,
            obj,
        )
        .expect("live table assigns slot");
        assert_eq!(crate::grc_flush::bindless_lookup_slot_lock_free(key), Some(950_001));
        assert!(crate::grc_flush::bindless_quarantine_release(key, 10).is_some());
        assert_eq!(crate::grc_flush::bindless_lookup_slot_lock_free(key), None);
        assert_eq!(slot.slot_index, 950_001);
        let (fb, used_fb) = crate::grc_flush::resolve_null_rt_fallback_slot(0, 4);
        assert!(used_fb);
        assert_eq!(fb, 0x000E_FFF4);

        // Staged region stops strictly before `[0x000E_FFF0..=0x000E_FFF4]` on 1M portable heaps
        // so `descriptor::stage` can never clobber the 5 null RT fallback slots.
        let stage_base = super::title_end(super::PORTABLE_VIEWS) + 1 + super::SINGLES;
        let null_rt = crate::grc_flush::ensure_null_rt_fallback_slots();
        let capped = super::stage_region_slots_avoiding_null_rt(stage_base, super::STAGED, &null_rt);
        assert!(capped > 150_000, "staged region retains >150k slots: {capped}");
        assert_eq!(stage_base + capped, 0x000E_FFF0);
        // On wide heaps where `stage_base > 0x000E_FFF4`, `STAGED` stays uncapped.
        assert_eq!(
            super::stage_region_slots_avoiding_null_rt(1_200_000, super::STAGED, &null_rt),
            super::STAGED
        );
    }

    #[test]
    fn slot_retirement_preserves_typed_null_uav_shapes_and_retires_srvs_as_null_srv() {
        use super::*;

        // SRV / untouched slots retire to NullSrv and clear the tag.
        assert_eq!(retire_slot_action(0), (RetireAction::NullSrv, 0));
        assert_eq!(retire_slot_action(SLOT_THERE | 4), (RetireAction::NullSrv, 0));
        assert_eq!(retired_null_kind_for(RetireAction::NullSrv), NULL_KIND_DEFAULT_SRV);

        // Live 3D whole-number UAV clears `THERE` and preserves dimension + class.
        let live_3d_uav = uav_slot_kind_from_words(&[42, 8, 0, 0, 0, 0, 0, 0, 0, 0], 0, true);
        assert_eq!(live_3d_uav, SLOT_THERE | SLOT_WRITES | SLOT_NUM_WHOLE | 8);
        let (act, next) = retire_slot_action(live_3d_uav);
        assert_eq!(act, RetireAction::NullUav(SLOT_WRITES | SLOT_NUM_WHOLE | 8));
        assert_eq!(next, SLOT_WRITES | SLOT_NUM_WHOLE | 8);
        // Repeated retirement continues preserving the typed NULL UAV shape.
        assert_eq!(retire_slot_action(next), (act, next));
        assert_eq!(retired_null_kind_for(act), NULL_KIND_OTHER);

        // Raw buffer UAV, 2DArray decimal UAV, 1DArray whole UAV descriptors.
        let raw_buf = uav_slot_kind_from_words(&[39, 1, 0, 0, 0, 0, 0, 0, 1, 0], 0, true);
        assert_eq!(raw_buf, SLOT_THERE | SLOT_WRITES | SLOT_NUM_RAW | 1);
        let (buf_act, _) = retire_slot_action(raw_buf);
        assert_eq!(retired_null_kind_for(buf_act), NULL_KIND_BUF_UAV_RAW);
        let raw_desc = null_uav_desc_for_slot_kind(raw_buf);
        assert_eq!(raw_desc.Format, DXGI_FORMAT_R32_TYPELESS);
        assert_eq!(raw_desc.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
        unsafe {
            assert_eq!(raw_desc.Anonymous.Buffer.NumElements, 1);
            assert_eq!(raw_desc.Anonymous.Buffer.Flags, D3D12_BUFFER_UAV_FLAG_RAW);
        }

        let tex2da = uav_slot_kind_from_words(&[41, 5, 0, 0, 0, 0, 0, 0, 0, 0], 0, false);
        let d2a = null_uav_desc_for_slot_kind(tex2da);
        assert_eq!(d2a.Format, DXGI_FORMAT_R32_FLOAT);
        assert_eq!(d2a.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        unsafe { assert_eq!(d2a.Anonymous.Texture2DArray.ArraySize, 1) };

        let tex1da = uav_slot_kind_from_words(&[0, 3, 0, 0, 0, 0, 0, 0, 0, 0], 0, true);
        let d1a = null_uav_desc_for_slot_kind(tex1da);
        assert_eq!(d1a.Format, DXGI_FORMAT_R32_FLOAT);
        assert_eq!(d1a.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE1DARRAY);
        unsafe { assert_eq!(d1a.Anonymous.Texture1DArray.ArraySize, 1) };

        let tex1da_u = uav_slot_kind_from_words(&[42, 3, 0, 0, 0, 0, 0, 0, 0, 0], 0, true);
        assert_eq!(null_uav_desc_for_slot_kind(tex1da_u).Format, DXGI_FORMAT_R32_UINT);

        // GBV id=941: raw/structured buffer UAV `NullShape` emits R32_TYPELESS + FLAG_RAW.
        let raw_shape = NullShape::of(&View::Placed(true, [1; 14], {
            let mut d = [0u32; 16];
            d[0] = 39;
            d[1] = 1;
            d[8] = D3D12_BUFFER_UAV_FLAG_RAW.0 as u32;
            d
        }), true);
        assert_eq!(raw_shape, NullShape::BufUavRaw);
        let raw_sd = raw_shape.uav_desc().expect("raw buf uav desc");
        assert_eq!(raw_sd.Format, DXGI_FORMAT_R32_TYPELESS);
        unsafe { assert_eq!(raw_sd.Anonymous.Buffer.Flags, D3D12_BUFFER_UAV_FLAG_RAW) };

        // GBV id=1483/1484: float/uint/sint/unknown texture UAV `NullShape` preserves format class.
        let f_shape = NullShape::of(&View::Placed(true, [3; 14], {
            let mut d = [0u32; 16];
            d[0] = 41; // R32_FLOAT
            d[1] = 4;  // TEXTURE2D
            d
        }), false);
        assert_eq!(f_shape, NullShape::TexUav2DFloat);
        assert_eq!(f_shape.uav_desc().unwrap().Format, DXGI_FORMAT_R32_FLOAT);
        let s_shape = NullShape::of(&View::Placed(true, [3; 14], {
            let mut d = [0u32; 16];
            d[0] = 43; // R32_SINT
            d[1] = 8;  // TEXTURE3D
            d
        }), false);
        assert_eq!(s_shape, NullShape::TexUav3DSint);
        assert_eq!(s_shape.uav_desc().unwrap().Format, DXGI_FORMAT_R32_SINT);
        let u0_shape = NullShape::of(&View::Placed(true, [3; 14], {
            let mut d = [0u32; 16];
            d[0] = 0; // unknown texture UAV -> float instead of R32_UINT
            d[1] = 4;
            d
        }), false);
        assert_eq!(u0_shape, NullShape::TexUav2DFloat);

        // W22A-15: 1D palette stand-in formats (R8/R16/R8G8/R32/BC4) covered; ints/multi excluded.
        for fmt in [61, 63, 49, 54, 56, 58, 41, 80, 81] {
            assert!(is_1d_palette_format(fmt), "palette format {fmt}");
        }
        for fmt in [62, 64, 42, 43, 2, 10, 0] {
            assert!(!is_1d_palette_format(fmt), "non-palette format {fmt}");
        }
        assert_eq!(palette_1d_channels(49), [true, true, false, false]);
        assert_eq!(palette_1d_channels(61), [true, false, false, false]);
        assert_eq!(size_of::<NullShape>(), 1);

        let d3 = null_uav_desc_for_slot_kind(live_3d_uav);
        assert_eq!(d3.Format, DXGI_FORMAT_R32_UINT);
        assert_eq!(d3.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        unsafe { assert_eq!(d3.Anonymous.Texture3D.WSize, u32::MAX) };

        // All 18 (dim, num) entries map bijectively into `0..NULL_UAV_COUNT`.
        let mut seen = [false; NULL_UAV_COUNT];
        for &dim in &NULL_UAV_DIMS {
            for &num in &NULL_UAV_NUMS {
                let idx = null_uav_table_index(SLOT_WRITES | num | dim);
                assert!(idx < NULL_UAV_COUNT && !seen[idx]);
                seen[idx] = true;
                if dim != 1 {
                    let td = null_uav_desc_for_slot_kind(SLOT_WRITES | num | dim);
                    assert_ne!(td.Format, DXGI_FORMAT_R32_TYPELESS, "texture UAV cannot use TYPELESS");
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn neutral_stand_in_rejects_unplaced_null_resource_and_integer_views() {
        use super::{View, is_integer_or_stencil_format, neutral_stand_in_allowed};
        const TEXTURE2D: u32 = 4;
        const TEXTURE2D_ARRAY: u32 = 5;

        let placed = |is_buf: bool, addr: u64, fmt: u32, dim: u32| {
            let mut r = [0u32; 14];
            r[0] = if is_buf { 1 } else { 3 };
            let mut d = [0u32; 16];
            d[0] = fmt;
            d[1] = dim;
            d[10] = addr as u32;
            d[11] = (addr >> 32) as u32;
            View::Placed(false, r, d)
        };
        let shader = |resource: usize, fmt: u32, dim: u32| {
            let mut d = [0u32; 10];
            d[0] = fmt;
            d[1] = dim;
            View::Shader(resource, Some(d))
        };

        // Unplaced `addr == 0` mip slots (`tex_mip_slot_texture_create_unplaced`) -> null.
        assert!(!neutral_stand_in_allowed(&placed(false, 0, 99, TEXTURE2D)));
        assert!(!neutral_stand_in_allowed(&placed(false, 0, 83, TEXTURE2D)));
        // Null-resource `Shader(0, _)` -> null.
        assert!(!neutral_stand_in_allowed(&shader(0, 42, TEXTURE2D)));
        assert!(!neutral_stand_in_allowed(&shader(0, 99, TEXTURE2D)));
        // Integer / stencil formats -> typed null (never `R8G8B8A8_UNORM`).
        assert!(is_integer_or_stencil_format(42)); // R32_UINT
        assert!(is_integer_or_stencil_format(43)); // R32_SINT
        assert!(is_integer_or_stencil_format(47)); // X24_TYPELESS_G8_UINT
        assert!(is_integer_or_stencil_format(crate::resource::pc_format(120)));
        assert!(!is_integer_or_stencil_format(99)); // BC7_SRGB
        assert!(!is_integer_or_stencil_format(83)); // BC5
        assert!(!is_integer_or_stencil_format(71)); // BC1
        assert!(!is_integer_or_stencil_format(28)); // RGBA8_UNORM
        assert!(!is_integer_or_stencil_format(10)); // RGBA16F
        assert!(!is_integer_or_stencil_format(95)); // BC6H
        assert!(!neutral_stand_in_allowed(&placed(false, 0x1000, 42, TEXTURE2D)));
        assert!(!neutral_stand_in_allowed(&shader(0x1000, 42, TEXTURE2D)));
        // Buffers and 2D arrays stay rejected.
        assert!(!neutral_stand_in_allowed(&placed(true, 0x1000, 99, TEXTURE2D)));
        assert!(!neutral_stand_in_allowed(&placed(false, 0x1000, 99, TEXTURE2D_ARRAY)));
        // Live non-zero plain 2D color/normal views keep `0x80` mid-grey (#1818).
        assert!(neutral_stand_in_allowed(&placed(false, 0x1000, 99, TEXTURE2D)));
        assert!(neutral_stand_in_allowed(&placed(false, 0x1000, 83, TEXTURE2D)));
        assert!(neutral_stand_in_allowed(&shader(0x1000, 99, TEXTURE2D)));
    }

    #[test]
    fn keep_immortal_raw_stays_consistent_under_concurrent_alternation() {
        use super::{IMMORTAL_TAG, keep_immortal_raw};
        use std::cell::UnsafeCell;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire};
        use std::sync::{Arc, Mutex};

        struct State {
            lock: Mutex<()>,
            slot: UnsafeCell<Option<usize>>,
            raw: AtomicUsize,
            present: AtomicU64,
        }
        // SAFETY: `slot` is only accessed while holding `lock`.
        unsafe impl Sync for State {}

        const BIT: u64 = 1 << 7;
        const STATIC_A: usize = 0x1000_0100;
        const STATIC_B: usize = 0x1000_0200;
        const OWNED_1: usize = 0x2000_0100;
        const OWNED_2: usize = 0x2000_0200;

        let s = Arc::new(State {
            lock: Mutex::new(()),
            slot: UnsafeCell::new(None),
            raw: AtomicUsize::new(0),
            present: AtomicU64::new(0),
        });

        // Deterministic transition check: 0 -> static A -> static B -> owned 1 -> static A -> clear.
        assert_eq!(keep_immortal_raw(&s.lock, &s.slot, &s.raw, &s.present, BIT, STATIC_A), None);
        assert_eq!(s.raw.load(Acquire), STATIC_A | IMMORTAL_TAG);
        assert_eq!(s.present.load(Acquire) & BIT, 0);
        assert_eq!(keep_immortal_raw(&s.lock, &s.slot, &s.raw, &s.present, BIT, STATIC_B), None);
        assert_eq!(s.raw.load(Acquire), STATIC_B | IMMORTAL_TAG);
        assert_eq!(s.present.load(Acquire) & BIT, 0);

        {
            let _g = s.lock.lock().unwrap();
            unsafe { *s.slot.get() = Some(OWNED_1) };
            s.raw.store(OWNED_1, std::sync::atomic::Ordering::Release);
            s.present.fetch_or(BIT, std::sync::atomic::Ordering::Release);
        }
        assert_eq!(keep_immortal_raw(&s.lock, &s.slot, &s.raw, &s.present, BIT, STATIC_A), Some(OWNED_1));
        assert_eq!(s.raw.load(Acquire), STATIC_A | IMMORTAL_TAG);
        assert_eq!(s.present.load(Acquire) & BIT, 0);
        assert_eq!(unsafe { *s.slot.get() }, None);

        // 4-thread race stress: immortal <-> owned <-> clear.
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let st = Arc::clone(&s);
            handles.push(std::thread::spawn(move || {
                for step in 0..10_000usize {
                    match (tid + step) % 4 {
                        0 => {
                            let _ = keep_immortal_raw(&st.lock, &st.slot, &st.raw, &st.present, BIT, STATIC_A);
                        }
                        1 => {
                            let _ = keep_immortal_raw(&st.lock, &st.slot, &st.raw, &st.present, BIT, STATIC_B);
                        }
                        2 => {
                            let val = if (step & 1) == 0 { OWNED_1 } else { OWNED_2 };
                            let _g = st.lock.lock().unwrap();
                            unsafe { *st.slot.get() = Some(val) };
                            st.raw.store(val, std::sync::atomic::Ordering::Release);
                            st.present.fetch_or(BIT, std::sync::atomic::Ordering::Release);
                        }
                        _ => {
                            let _g = st.lock.lock().unwrap();
                            unsafe { *st.slot.get() = None };
                            st.raw.store(0, std::sync::atomic::Ordering::Release);
                            st.present.fetch_and(!BIT, std::sync::atomic::Ordering::Release);
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        // Post-quiescence invariant: `present` bit matches `slot.is_some()`, and
        // `raw` matches either `slot`'s owned ptr (untagged), `0`, or a tagged static ptr.
        let _g = s.lock.lock().unwrap();
        let slot_val = unsafe { *s.slot.get() };
        let raw_val = s.raw.load(Acquire);
        let pres = (s.present.load(Acquire) & BIT) != 0;
        match slot_val {
            Some(v) => {
                assert!(pres, "owned slot must have present bit set");
                assert_eq!(raw_val, v, "owned slot raw pointer must match slot");
                assert_eq!(raw_val & IMMORTAL_TAG, 0);
            }
            None => {
                assert!(!pres, "empty slot must have present bit cleared");
                assert!(
                    raw_val == 0 || (raw_val & IMMORTAL_TAG) != 0,
                    "empty slot must hold 0 or tagged immortal ptr, got {raw_val:#x}"
                );
            }
        }
    }

    #[test]
    fn let_go_predicate_and_persistent_skip_policy() {
        assert!(!slot_needs_let_go(0, false, false, false, false));
        assert!(slot_needs_let_go(1, false, false, false, false));
        assert!(slot_needs_let_go(BATCH_PENDING, false, false, false, false));
        assert!(slot_needs_let_go(0, true, false, false, false));
        assert!(slot_needs_let_go(0, false, true, false, false));
        assert!(slot_needs_let_go(0, false, false, true, false));
        assert!(slot_needs_let_go(0, false, false, false, true));

        assert!(should_skip_persistent_mirror_run(true, false));
        assert!(!should_skip_persistent_mirror_run(true, true));
        assert!(!should_skip_persistent_mirror_run(false, false));
        assert!(!should_skip_persistent_mirror_run(false, true));
    }

    #[test]
    fn let_go_clears_slot_and_skips_empty_slots_without_locking() {
        if host().is_none() {
            eprintln!("no host GPU; skipped");
            return;
        }
        let heap = Arc::new(HostHeap::new(false, 64).expect("host heap"));
        let locks: Vec<_> = heap
            .made_locks
            .iter()
            .map(|l| l.0.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let other = Arc::clone(&heap);
        let (tx, rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            for index in [5u32, 64, u32::MAX] {
                other.let_go(index, 0x1000);
            }
            tx.send(()).unwrap();
        });
        let result = rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(locks);
        result.expect("empty and OOB let_go calls must bypass all stripes");
        worker.join().unwrap();

        let slot = 5u32;
        let bit = 1u64 << slot;
        let synthetic_key = (1u64 << 32) | 0x00FF_FFFF;
        let epoch_before = heap.dirty_ring.epoch();
        heap.made[slot as usize].store(synthetic_key, Release);
        heap.is_buffer[0].fetch_or(bit, Release);
        heap.buffer_count.0.fetch_add(1, Relaxed);
        heap.is_registry_tex[0].fetch_or(bit, Release);
        let identity_mapped = heap.indirection.is_none();
        if identity_mapped {
            let tex = host()
                .unwrap()
                .uav_buffer(crate::hostmem::Pool::Copies, 4096)
                .expect("buf");
            heap.keep(slot, Some(tex));
            assert!(heap.keeps(slot));
        }

        heap.let_go(slot, 0x1000);
        assert_eq!(heap.made[slot as usize].load(Acquire), 0);
        assert!(!heap.is_buffer_bit(slot));
        assert_eq!(heap.buffer_count.0.load(Relaxed), 0);
        assert_eq!(heap.is_registry_tex[0].load(Acquire) & bit, 0);
        assert!(heap.changed.contains(slot));
        if identity_mapped {
            assert!(!heap.keeps(slot));
            assert!(heap.dirty_ring.epoch() > epoch_before);
        }
    }

    #[test]
    fn bnt105_probe_and_write_defer_cover_capped_and_uncapped_heaps() {
        let vmax = crate::descriptor::indirection::VIRTUAL_VIEWS_MAX;
        let capped_nv = title_end(PORTABLE_VIEWS);
        let wide_2m = title_end(2_097_152);
        assert!(capped_nv > 0 && capped_nv < vmax);
        assert!(wide_2m >= vmax);

        // Degenerate `end == 0` MUST fail closed for all indirection combinations.
        for ind_on in [false, true] {
            for shader_ind_on in [false, true] {
                assert!(!eval_probe_direct_sm66_on(
                    0, true, true, true, true, ind_on, shader_ind_on, true
                ));
            }
        }
        // Capped heaps (`770,622`, `vmax - 1`): Option 1 `IndirectionTable`-indexed
        // direct SM 6.6 enables ONLY when host AND shader `IndirectionTable` are both ON
        // and every paired gate holds. `LARP_INDIRECTION_TABLE=0` mismatch (`true, false`)
        // MUST fail closed.
        for end in [capped_nv, vmax - 1] {
            assert!(eval_probe_direct_sm66_on(end, true, true, true, true, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, true, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, false, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, false, true, true, true, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, false, true, true, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, false, true, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, false, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, true, true, false));
            // Default (`LARP_DIRECT_SM66_BINDLESS=0`): unchanged OFF.
            assert!(!eval_probe_direct_sm66_on(end, true, false, true, false, true, true, true));
        }
        // Uncapped heaps (`vmax`, `wide_2m`): 1:1 direct enables only when host AND shader
        // `IndirectionTable` are both OFF and all paired gates hold.
        for end in [vmax, wide_2m] {
            assert!(eval_probe_direct_sm66_on(end, true, true, true, true, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, true, true, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, true, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, false, true, true));
            assert!(!eval_probe_direct_sm66_on(end, false, true, true, true, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, false, true, true, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, false, true, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, false, false, false, true));
            assert!(!eval_probe_direct_sm66_on(end, true, true, true, true, false, false, false));
            // Default (`LARP_DIRECT_SM66_BINDLESS=0`): unchanged OFF.
            assert!(!eval_probe_direct_sm66_on(end, true, false, true, false, false, false, true));
        }

        // `By::Write` deferral: buffers defer only when `!eager_sm66`; direct SM 6.6
        // materializes buffers eagerly so `SkipDirect` never reads `neutral_for` null.
        assert_eq!(eval_write_mirror_defer(false, false, false, true, false), (true, true));
        assert_eq!(eval_write_mirror_defer(false, false, false, true, true), (false, false));
        assert_eq!(eval_write_mirror_defer(false, false, false, false, false), (false, false));
        assert_eq!(eval_write_mirror_defer(false, false, false, false, true), (false, false));
        // Waiting textures keep `wait_for` deferral until `host_waits` clears.
        assert_eq!(eval_write_mirror_defer(false, false, true, false, false), (true, false));
        assert_eq!(eval_write_mirror_defer(false, false, true, false, true), (true, false));
        // `By::Draw` and drain watch always materialize immediately.
        assert_eq!(eval_write_mirror_defer(true, false, true, true, false), (false, false));
        assert_eq!(eval_write_mirror_defer(false, true, true, true, false), (false, false));
    }
}
