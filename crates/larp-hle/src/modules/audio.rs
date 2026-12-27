//! The console's audio hardware (`AcpHal.dll`):
//!
//! * the APU heap: host memory with 32-bit device addresses;
//! * SHAPE context arrays allocated from it;
//! * the audio coprocessor's command and message queues, where every
//!   command completes at once and is acknowledged as the hardware would;
//! * the XMA decoder: enabled XMA contexts are decoded on a thread of ours
//!   into their output rings, like the hardware does.
//!
//! SHAPE's other units (rate conversion, EQ, filters, mixing through
//! flowgraphs) are not emulated, so voices that need them stay silent.
//! Mixed audio leaves through the host's WASAPI, which titles and
//! middleware reach through COM like on PC. fmod's console build sets up
//! the coprocessor inside `System_Create` and waits there for its first
//! command to be acknowledged; the title uses only XMA contexts.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod dev;
mod lock;
pub(in crate::modules) mod scheduling;

pub(crate) use self::lock::{PinnedBuffer, hold_buffer};

/// Pins the calling audio worker thread's committed stack pages when `LARP_AUDIO_LOCK=1|report`
/// (`W12E-5e`, `05-larp-dilih 15c3e4a`). Zero-cost no-op when `LARP_AUDIO_LOCK` is off.
pub(crate) fn hold_audio_thread_stack(who: &'static str) {
    self::lock::this_thread_stack(who);
}

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, TryLockError};
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

/// Measures how long `Sleep(1)` takes in diagnostics builds (1 ms vs 15.6 ms).
#[cfg(feature = "diagnostics")]
pub fn timing_probe() {
    if !tracing::enabled!(tracing::Level::TRACE) {
        return;
    }
    let _ = std::thread::Builder::new().name("larp timing probe".into()).spawn(|| {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let at = Instant::now();
            // SAFETY: plain wait.
            unsafe { windows_sys::Win32::System::Threading::Sleep(1) };
            let ms = at.elapsed().as_secs_f32() * 1000.0;
            tracing::trace!(ms, "Sleep(1): took");
        }
    });
}

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// The APU heap.

/// Reference-counted ownership of a heap-allocated APU buffer so concurrent
/// `ApuFree` calls cannot deallocate backing memory while a worker or submit
/// handler is still accessing a slice inside it.
struct Backing {
    ptr: *mut u8,
    layout: Layout,
}

// SAFETY: `Backing` exclusively owns the `alloc_zeroed` allocation until the
// last `Arc<Backing>` drops, and APU buffers are shared across audio threads.
unsafe impl Send for Backing {}
// SAFETY: as above.
unsafe impl Sync for Backing {}

impl Drop for Backing {
    fn drop(&mut self) {
        self::lock::heap_unblock(self.ptr as usize);
        // SAFETY: allocated by `heap_alloc` with `self.layout`.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

struct Block {
    size: usize,
    apu: u32,
    backing: Arc<Backing>,
    /// From the non-cached heap (`APU_ALLOC_NONCACHED`).
    non_cached: bool,
}

struct Heap {
    /// By host address.
    blocks: BTreeMap<usize, Block>,
    /// Host address by device address.
    by_apu: BTreeMap<u32, usize>,
    /// Free device address ranges, start to end, merged with neighbours.
    free: BTreeMap<u32, u32>,
    /// Set by `ApuCreateHeap` or the first allocation: the heap exists.
    created: bool,
    /// The cached and non-cached sizes `ApuCreateHeap` was given (0 for a
    /// heap made by the first allocation).
    sizes: [u32; 2],
}

static HEAP: RwLock<Heap> = RwLock::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
    sizes: [0; 2],
});

/// Bumped under `HEAP.write()` on every `heap_free` so per-voice cached
/// `HeapSlice`s never retain freed backings or alias reallocated APU addresses.
static HEAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn heap_read() -> RwLockReadGuard<'static, Heap> {
    HEAP.read().unwrap_or_else(|e| e.into_inner())
}

fn heap_write() -> std::sync::RwLockWriteGuard<'static, Heap> {
    HEAP.write().unwrap_or_else(|e| e.into_inner())
}

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    /// First fit in the free ranges.
    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        if self.free.is_empty() && !self.created {
            self.free.insert(APU_BASE, u32::MAX);
        }
        self.created = true;
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }

    /// Bytes from `apu` to the end of the heap block holding it, if one does.
    fn room(&self, apu: u32) -> Option<usize> {
        let (&start, &host) = self.by_apu.range(..=apu).next_back()?;
        let size = self.blocks[&host].size;
        let offset = (apu - start) as usize;
        (offset < size).then(|| size - offset)
    }
}

/// Values turning a `LARP_*` audio switch off: `0`, `off`, `false`, `no`.
fn off_word(v: &str) -> bool {
    let v = v.trim();
    v == "0" || ["off", "false", "no"].iter().any(|w| v.eq_ignore_ascii_case(w))
}

fn default_on_value(var: Option<&str>) -> bool {
    var.is_none_or(|v| !off_word(v))
}

macro_rules! default_on_switch {
    ($fn:ident, $name:literal) => {
        fn $fn() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| {
                let on = default_on_value(std::env::var($name).ok().as_deref());
                if !on {
                    tracing::info!(concat!("audio: ", $name, "=0, previous behaviour"));
                }
                on
            })
        }
    };
}

// SMT audio stability switches (adapted from 26-mandy / skuza-oss/vodka v0.7.3, GPL-3.0-or-later).
default_on_switch!(atomic_context, "LARP_XMA_ATOMIC_CONTEXT");
default_on_switch!(notify_wait, "LARP_AUDIO_NOTIFY_WAIT");
default_on_switch!(alloc_unlocked, "LARP_APU_ALLOC_UNLOCKED");
// Non-blocking XMA enable/disable mailbox (clean-room port; concept from iamsandakelum/ravana e6f76d9c, GPL-3.0-or-later).
#[inline(always)]
const fn xma_pending() -> bool {
    true
}

/// Behavior of `LARP_XMA_RING_BOUNDS` when a voice's declared output ring
/// exceeds its own APU heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RingBounds {
    /// `0`/`off`/`false`/`no`: unchecked.
    Off,
    /// Unset/empty: write as before, count at INFO, warn once.
    Count,
    /// `1`/`on`/`true`: refuse writing blocks to an out-of-bounds ring.
    Refuse,
}

fn ring_bounds_value(var: Option<&str>) -> RingBounds {
    match var {
        None => RingBounds::Count,
        Some(v) if v.trim().is_empty() => RingBounds::Count,
        Some(v) if off_word(v) => RingBounds::Off,
        Some(_) => RingBounds::Refuse,
    }
}

fn ring_bounds() -> RingBounds {
    static MODE: OnceLock<RingBounds> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = ring_bounds_value(std::env::var("LARP_XMA_RING_BOUNDS").ok().as_deref());
        if mode != RingBounds::Count {
            tracing::info!(?mode, "audio: LARP_XMA_RING_BOUNDS");
        }
        mode
    })
}

/// Maximum time a notification word waits for an overlapping XMA frame copy.
const NOTIFY_WAIT: Duration = Duration::from_millis(1);

fn count_fix(counter: &AtomicU64, switch: &'static str, what: &'static str) {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(count = n, switch, "{what}");
    }
}

/// Context words where a concurrent title write forced a CAS retry (`LARP_XMA_ATOMIC_CONTEXT`).
static CONTEXT_RACES: AtomicU64 = AtomicU64::new(0);
/// Notification words that waited for an overlapping XMA frame copy (`LARP_AUDIO_NOTIFY_WAIT`).
static NOTIFY_OVERLAPS: AtomicU64 = AtomicU64::new(0);
/// Notification words still overlapping a pinned frame at write time (`LARP_AUDIO_NOTIFY_WAIT`).
static NOTIFY_WAIT_EXPIRED: AtomicU64 = AtomicU64::new(0);
/// Output blocks whose declared ring exceeded its allocation (`LARP_XMA_RING_BOUNDS`).
static RING_OUTSIDE: AtomicU64 = AtomicU64::new(0);
/// APU heap blocks >= 1 MiB zeroed/locked outside `HEAP` (`LARP_APU_ALLOC_UNLOCKED`).
static UNLOCKED_ALLOCS: AtomicU64 = AtomicU64::new(0);

/// Host byte spans of XMA frames currently being copied out by decoder threads.
/// Kept in a dedicated mutex separate from `HEAP` (`RwLock`) so decoder frame
/// pins never block concurrent `HEAP.read()` lookups.
static FRAME_PINS: Mutex<Vec<std::ops::Range<usize>>> = Mutex::new(Vec::new());

fn pins_overlap(pins: &[std::ops::Range<usize>], start: usize, len: usize) -> bool {
    let end = start.saturating_add(len);
    pins.iter().any(|r| r.start < end && start < r.end)
}

/// Reads `n` MSB-first bits (`n <= 32`) starting at bit `pos` of `data`.
fn read_xma_bits(data: &[u8], pos: usize, n: usize) -> Option<u32> {
    let end_bit = pos.checked_add(n)?;
    if end_bit.div_ceil(8) > data.len() {
        return None;
    }
    let mut val = 0u32;
    for i in 0..n {
        let bit_pos = pos + i;
        let bit = (data[bit_pos / 8] >> (7 - (bit_pos % 8))) & 1;
        val = (val << 1) | u32::from(bit);
    }
    Some(val)
}

/// Exact bit just past the XMA frame starting at bit `start` in `data` (walking
/// packet headers and inter-stream skip counts, without decoding payload).
fn xma_frame_end(data: &[u8], start: usize) -> Option<usize> {
    const LENGTH_BITS: usize = 15;
    const HEADER_BITS: usize = 32;
    const PACKET_BITS: usize = xma::PACKET_BYTES * 8;

    let bits = read_xma_bits(data, start, LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS || bits == 0x7fff {
        return None;
    }
    let mut pos = start;
    let mut rem = bits;
    while rem > 0 {
        if pos.is_multiple_of(PACKET_BITS) {
            let previous = pos / PACKET_BITS;
            if previous > 0 {
                pos = (previous + xma::packet(data, previous - 1)?.skip as usize) * PACKET_BITS;
            }
            pos += HEADER_BITS;
        }
        let n = rem.min(PACKET_BITS - pos % PACKET_BITS);
        pos += n;
        rem -= n;
    }
    (pos.div_ceil(8) <= data.len()).then_some(pos)
}

/// Pins the exact byte span of an XMA frame being copied out (`LARP_AUDIO_NOTIFY_WAIT`)
/// so overlapping coprocessor notifications yield briefly (<= 1 ms) before writing.
struct FramePin {
    range: Option<std::ops::Range<usize>>,
}

impl FramePin {
    fn frame(input: &HeapSlice, at: usize, register: bool) -> Self {
        if !register {
            return Self { range: None };
        }
        let data = input.as_bytes();
        let range = xma_frame_end(data, at).map(|end| {
            let first = at / (xma::PACKET_BYTES * 8) * xma::PACKET_BYTES;
            let last = (end.div_ceil(8) + 4).min(data.len());
            input.ptr as usize + first..input.ptr as usize + last
        });
        Self::range(range)
    }

    fn range(range: Option<std::ops::Range<usize>>) -> Self {
        if let Some(range) = &range {
            lock(&FRAME_PINS).push(range.clone());
        }
        Self { range }
    }
}

impl Drop for FramePin {
    fn drop(&mut self) {
        let Some(range) = &self.range else {
            return;
        };
        let mut pins = lock(&FRAME_PINS);
        if let Some(at) = pins.iter().position(|r| r == range) {
            pins.swap_remove(at);
        }
    }
}

/// Why the APU heap could not give a block.
#[derive(Debug)]
enum HeapRefusal {
    /// No free device-address range fits the request.
    NoDeviceRange { size: usize, align: usize },
    /// The host allocator returned null for the block.
    HostAllocator { len_bytes: usize },
}

impl HeapRefusal {
    /// Reports the refusal. Called with no lock held: a host refusal is
    /// written to `crashes.log`, so its cause is on record if the title fails
    /// after it.
    fn report(&self) {
        match *self {
            Self::NoDeviceRange { size, align } => tracing::warn!(
                size,
                align,
                "no free APU device-address range fits the request"
            ),
            Self::HostAllocator { len_bytes } => tracing::warn!(
                len_bytes,
                "host allocator refused APU heap allocation"
            ),
        }
    }
}

/// Zeroed host memory and its device address.
fn heap_alloc(size: usize, align: usize, non_cached: bool) -> Result<(*mut u8, u32), HeapRefusal> {
    let (bytes, eff_align) = self::lock::heap_layout(size.max(1), align.max(16));
    let mut heap = heap_write();
    let fit = Layout::from_size_align(bytes, eff_align)
        .ok()
        .and_then(|layout| {
            let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
            Some((layout, apu))
        });
    let Some((layout, apu)) = fit else {
        return Err(HeapRefusal::NoDeviceRange { size, align });
    };
    // Zeroing and VirtualLocking large APU buffers takes milliseconds. Since
    // `apu` is already reserved, release `HEAP` during allocation/zero/lock so
    // mixer notifications and XMA decoders never stall behind a big allocation
    // (`LARP_APU_ALLOC_UNLOCKED`).
    let unlocked = alloc_unlocked();
    let mut held = Some(heap);
    if unlocked {
        held = None;
    }
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if !ptr.is_null() {
        self::lock::heap_block(ptr as usize, layout.size());
    }
    let mut heap = held.unwrap_or_else(heap_write);
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return Err(HeapRefusal::HostAllocator {
            len_bytes: layout.size(),
        });
    }
    if unlocked && layout.size() >= 1 << 20 {
        count_fix(
            &UNLOCKED_ALLOCS,
            "LARP_APU_ALLOC_UNLOCKED",
            "audio heap: big blocks zeroed without holding the heap lock",
        );
    }
    heap.blocks.insert(
        ptr as usize,
        Block {
            size,
            apu,
            backing: Arc::new(Backing { ptr, layout }),
            non_cached,
        },
    );
    heap.by_apu.insert(apu, ptr as usize);
    // The big ones are named in the log: they are the title's audio memory
    // given out of our allocator, which the memory line counts as ours.
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Ok((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let block = {
        let mut heap = heap_write();
        let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
            return;
        };
        heap.by_apu.remove(&block.apu);
        heap.give_back(block.apu, block.apu + block.backing.layout.size() as u32);
        HEAP_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
        block
    };
    // Dropped outside `HEAP`; deallocation runs only once all retained
    // `HeapSlice` accesses finish.
    drop(block);
}

/// Sizes the heap once, before anything is allocated from it. The console
/// reserves both parts up front; we allocate per block, so the sizes only
/// decide whether the call is valid.
// shortcut: the cached and non-cached sizes are not enforced as limits;
// enforce them if a title relies on running out.
pub extern "system" fn ApuCreateHeap(cached: u32, non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    let mut heap = heap_write();
    if heap.created {
        return ALREADY_ALLOCATED;
    }
    heap.created = true;
    heap.sizes = [cached, non_cached];
    heap.free.insert(APU_BASE, u32::MAX);
    S_OK
}

/// The host address of a device address, null outside the heap.
pub extern "system" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

/// The device address of any byte of a heap block, 0 elsewhere.
fn heap_map(ptr: usize) -> u32 {
    let heap = heap_read();
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

/// The host address of a device address, if a heap block holds it.
fn heap_unmap(apu: u32) -> Option<*mut u8> {
    let heap = heap_read();
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    (apu < start.saturating_add(block.size.max(1) as u32))
        .then(|| (host + (apu - start) as usize) as *mut u8)
}

fn heap_range_fits(size: usize, offset: usize, len: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

/// A retained sub-slice of a live APU heap allocation. Holding this keeps the
/// backing host memory allocated even if `ApuFree` runs concurrently.
struct HeapSlice {
    _backing: Arc<Backing>,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `Backing` is `Send + Sync` and `ptr` points inside `_backing`.
unsafe impl Send for HeapSlice {}
// SAFETY: as above.
unsafe impl Sync for HeapSlice {}

impl HeapSlice {
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self._backing` keeps `[self.ptr, self.ptr + self.len)` live
        // and within the allocation (`heap_range_fits`).
        unsafe { std::slice::from_raw_parts(self.ptr.cast_const(), self.len) }
    }

    fn copy_into(&self, dst: &mut [u8]) {
        assert_eq!(self.len, dst.len());
        // SAFETY: `self._backing` keeps `self.ptr` live for `self.len` bytes and
        // `dst` is a distinct caller buffer.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.cast_const(), dst.as_mut_ptr(), self.len) };
    }

    fn write_at(&self, offset: usize, src: &[u8]) {
        assert!(heap_range_fits(self.len, offset, src.len()));
        // SAFETY: `self._backing` keeps `self.ptr` live and `offset + src.len() <= self.len`.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len()) };
    }

    fn write_zeros(&self, offset: usize, count: usize) {
        assert!(heap_range_fits(self.len, offset, count));
        // SAFETY: `self._backing` keeps `self.ptr` live and `offset + count <= self.len`.
        unsafe { std::ptr::write_bytes(self.ptr.add(offset), 0, count) };
    }
}

/// `len` bytes of title memory at a device address, if one heap block holds
/// them all, keeping the backing allocation alive until the returned handle drops.
fn heap_slice_with_gen(apu: u32, len: usize) -> Option<(HeapSlice, u64)> {
    let heap = heap_read();
    let heap_gen = HEAP_GEN.load(std::sync::atomic::Ordering::Relaxed);
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let block = &heap.blocks[&host];
    let offset = (apu - start) as usize;
    heap_range_fits(block.size, offset, len).then(|| {
        (
            HeapSlice {
                _backing: Arc::clone(&block.backing),
                // SAFETY: `heap_range_fits` guarantees `offset <= block.size <= layout.size()`.
                ptr: unsafe { block.backing.ptr.add(offset) },
                len,
            },
            heap_gen,
        )
    })
}

fn heap_slice(apu: u32, len: usize) -> Option<HeapSlice> {
    heap_slice_with_gen(apu, len).map(|(slice, _)| slice)
}

pub extern "system" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    const NON_CACHED: u32 = 2;
    let (ptr, address) = match heap_alloc(size as usize, align as usize, flags & NON_CACHED != 0) {
        Ok(block) => block,
        Err(refusal) => {
            refusal.report();
            return E_OUTOFMEMORY;
        }
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

/// `ApuHeapState`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ApuHeapState {
    pub bytes_free: u32,
    pub bytes_allocated: u32,
    pub bytes_lost: u32,
    pub largest_free_block: u32,
    pub allocations: u32,
}

/// `ApuHeapGetState(state out, APU_ALLOC_CACHED or _NONCACHED)`: what the
/// title allocated from that heap; free is what is left of the size it
/// created the heap with (nothing for a heap made by the first
/// allocation), lost what blocks were rounded up by.
// shortcut: blocks are separate host allocations, so the free space is one
// block, as large as all of it.
pub extern "system" fn ApuHeapGetState(state: *mut ApuHeapState, flags: u32) -> HRESULT {
    const NOT_ALLOCATED: HRESULT = 0x8ACA_0002_u32 as i32;
    let non_cached = match flags {
        1 => false,
        2 => true,
        _ => return E_INVALIDARG,
    };
    if state.is_null() {
        return E_INVALIDARG;
    }
    let heap = heap_read();
    if !heap.created {
        return NOT_ALLOCATED;
    }
    let mut s = ApuHeapState::default();
    let mut used = 0u64;
    for block in heap.blocks.values().filter(|b| b.non_cached == non_cached) {
        s.allocations += 1;
        s.bytes_allocated = s.bytes_allocated.saturating_add(block.size as u32);
        s.bytes_lost = s.bytes_lost.saturating_add((block.backing.layout.size() - block.size) as u32);
        used += block.backing.layout.size() as u64;
    }
    s.bytes_free = u64::from(heap.sizes[usize::from(non_cached)]).saturating_sub(used) as u32;
    s.largest_free_block = s.bytes_free;
    // SAFETY: checked non-null.
    unsafe { state.write(s) };
    S_OK
}

pub extern "system" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub extern "system" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub extern "system" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

// SHAPE context arrays.

/// Six counts (rate conversion, EQ/compression, filter/volume, DMA, XMA,
/// PCM), then the six arrays and their device addresses.
#[repr(C, packed)]
pub struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Bytes per context: rate conversion, DMA and XMA as fmod clears them;
/// the others (not seen yet) get a generous upper bound.
const CONTEXT_BYTES: [usize; 6] = [32, 256, 256, 16, 64, 256];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub extern "system" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let (ptr, apu) = match heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256, false) {
            Ok(block) => block,
            Err(refusal) => {
                arrays.iter().for_each(|&p| heap_free(p.cast()));
                drop(allocated);
                refusal.report();
                return E_OUTOFMEMORY;
            }
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    let count = counts[4] as usize;
    xma.slots = (0..count).map(|_| Slot::new()).collect();
    xma.active_mask = (0..count.div_ceil(64))
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    // Pre-allocate voice PCM, frame, and raw bitstream buffers once up front so
    // the audio and decoder threads never contend on the process heap while playing.
    let buffers: Vec<VoiceBuffers> = (0..count).map(|_| new_buffers()).collect();
    if self::lock::mode() != self::lock::Mode::Off {
        for (pcm, frame, raw, _) in &buffers {
            let (a, b) = pcm.as_slices();
            if !a.is_empty() {
                self::lock::region(self::lock::DECODE, a.as_ptr() as usize, size_of_val(a));
            }
            if !b.is_empty() {
                self::lock::region(self::lock::DECODE, b.as_ptr() as usize, size_of_val(b));
            }
            if pcm.capacity() > 0 {
                // Lock the underlying allocation for empty pre-allocated queues.
                self::lock::region(self::lock::DECODE, a.as_ptr() as usize, pcm.capacity() * size_of::<i16>());
            }
            if frame.capacity() > 0 {
                self::lock::region(self::lock::DECODE, frame.as_ptr() as usize, frame.capacity() * size_of::<i16>());
            }
            if raw.capacity() > 0 {
                self::lock::region(self::lock::DECODE, raw.as_ptr() as usize, raw.capacity());
            }
        }
    }
    *lock(&BUFFERS) = buffers;
    S_OK
}

pub extern "system" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            lock(&BUFFERS).clear();
            lock(&CARRIES).kept.clear();
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// The XMA decoder.
//
// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
//
// The overlap buffer (word 8) is how one voice's consecutive contexts go
// on from each other: the title copies it from one to the next. A context
// with one keeps what its decoder carries there when its input runs out
// (`Carry`, in a layout of ours: the title copies it as bytes), instead of
// flushing it into the output; a context enabled with one written so goes
// on from it, so the seam is not decoded from a cold state. Only inside
// the heap block holding the buffer.
// shortcut: a voice that ends on a context with an overlap buffer loses
// its last half frame (5 ms at 48 kHz), which the next context would have
// added to.

use larp_formats::xma;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioPriority {
    Normal,
    AboveNormal,
    Critical,
}

struct Tuning {
    priority: AudioPriority,
    lead_ms: u32,
    hold_ms: u32,
    refill: bool,
    device_ms: u32,
}

fn parse_ms(value: Option<&str>, default: u32, max: u32) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(default).min(max)
}

fn tuning() -> &'static Tuning {
    static TUNING: OnceLock<Tuning> = OnceLock::new();
    TUNING.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        let priority = match var("LARP_AUDIO_PRIORITY").as_deref().map(str::trim) {
            Some(v) if v.eq_ignore_ascii_case("0") || v.eq_ignore_ascii_case("normal") => AudioPriority::Normal,
            Some(v) if v.eq_ignore_ascii_case("critical") || v.eq_ignore_ascii_case("pro") => AudioPriority::Critical,
            _ => AudioPriority::AboveNormal,
        };
        let tuning = Tuning {
            priority,
            lead_ms: parse_ms(var("LARP_AUDIO_BUFFER_MS").as_deref(), 60, 500),
            hold_ms: parse_ms(var("LARP_XMA_HOLD_MS").as_deref(), 50, 1000),
            refill: var("LARP_XMA_REFILL").is_none_or(|v| v.trim() != "0"),
            device_ms: parse_ms(var("LARP_AUDIO_DEVICE_MS").as_deref(), 0, 200),
        };
        tracing::info!(
            priority = ?tuning.priority,
            buffer_ms = tuning.lead_ms,
            hold_ms = tuning.hold_ms,
            refill = tuning.refill,
            device_ms = tuning.device_ms,
            "audio switches (LARP_AUDIO_PRIORITY=normal|above|critical, LARP_AUDIO_BUFFER_MS, LARP_XMA_HOLD_MS, LARP_XMA_REFILL, LARP_AUDIO_DEVICE_MS)"
        );
        tuning
    })
}

fn lead_samples(rate_hz: u32, ms: u32) -> usize {
    rate_hz as usize * ms as usize / 1000
}

/// RAII guard for a Windows MMCSS `"Pro Audio"` registration on the calling thread.
/// The raw `HANDLE` makes it `!Send` and `!Sync` so it reverts on the owning thread's exit.
#[cfg(windows)]
#[must_use]
struct MmcssGuard(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Drop for MmcssGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned non-null by `AvSetMmThreadCharacteristicsW` on this thread.
        unsafe {
            windows_sys::Win32::System::Threading::AvRevertMmThreadCharacteristics(self.0);
        }
    }
}

#[cfg(not(windows))]
#[must_use]
struct MmcssGuard;

/// A failed Pro Audio registration can cause crackling on busy hosts (#3208).
fn mmcss_failure_hint(requested: bool, registered: bool) -> Option<&'static str> {
    (requested && !registered).then_some(concat!(
        "MMCSS registration failed; audio may crackle on CPU-bound systems. ",
        "On Windows, check the Multimedia Class Scheduler service (Get-Service MMCSS) ",
        "and repair it if stopped/broken.",
    ))
}

#[cfg(windows)]
fn raise_for_audio(mode: AudioPriority) -> (&'static str, Option<MmcssGuard>) {
    use windows_sys::Win32::System::Threading::{
        AVRT_PRIORITY_HIGH, AvSetMmThreadCharacteristicsW, AvSetMmThreadPriority, GetCurrentThread,
        SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
    };
    match mode {
        AudioPriority::Normal => ("normal", None),
        AudioPriority::AboveNormal => {
            // SAFETY: setting priority of the calling thread.
            let raised = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 };
            (if raised { "above normal" } else { "normal (raising refused)" }, None)
        }
        AudioPriority::Critical => {
            let name: Vec<u16> = "Pro Audio".encode_utf16().chain([0]).collect();
            let mut index = 0u32;
            // SAFETY: settings of the calling thread; `name` is NUL-terminated and
            // outlives the call. Returned non-null task handle is reverted on guard drop.
            let (critical, guard) = unsafe {
                let critical = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL) != 0;
                let handle = AvSetMmThreadCharacteristicsW(name.as_ptr(), &mut index);
                let guard = if handle.is_null() {
                    None
                } else {
                    let _ = AvSetMmThreadPriority(handle, AVRT_PRIORITY_HIGH);
                    Some(MmcssGuard(handle))
                };
                (critical, guard)
            };
            let label = match (guard.is_some(), critical) {
                (true, _) => "Pro Audio (MMCSS)",
                (false, true) => "time critical (MMCSS refused)",
                (false, false) => "normal (raising refused)",
            };
            if let Some(hint) = mmcss_failure_hint(true, guard.is_some()) {
                tracing::warn!("audio thread priority: {hint}");
            }
            (label, guard)
        }
    }
}

#[cfg(not(windows))]
fn raise_for_audio(_mode: AudioPriority) -> (&'static str, Option<MmcssGuard>) {
    ("normal", None)
}

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
/// Error status: the input ran out.
const INPUT_INVALID: u32 = 4;

/// Host-side XMA overlap carry (`VXO2`): the title's overlap buffer can be
/// much smaller than a half-frame of decoded PCM (~1 KiB stereo), so we only
/// write a 16-byte marker (`VXO2`, channel count, 3 zero bytes, u64 key) into
/// guest memory and keep the `xma::Carry` itself in a bounded host table.
const CARRY_TAG: [u8; 4] = *b"VXO2";
const CARRY_MARK_BYTES: usize = 16;
const CARRIES_KEPT: usize = 1024;

struct Carries {
    next: u64,
    kept: BTreeMap<u64, xma::Carry>,
}

static CARRIES: Mutex<Carries> = Mutex::new(Carries { next: 1, kept: BTreeMap::new() });

fn carry_mark(bytes: &[u8], channels: usize) -> Option<u64> {
    (bytes.len() >= CARRY_MARK_BYTES && bytes[..4] == CARRY_TAG && usize::from(bytes[4]) == channels)
        .then(|| u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
}

/// Keeps what `decoder` carries in the host table and stamps a 16-byte marker
/// into the context's overlap buffer: returns whether a marker was written.
fn save_carry(context: ContextWords, decoder: &xma::Decoder) -> bool {
    let address = context.get(8);
    let channels = decoder.channels();
    if address == 0 {
        return false;
    }
    let Some(out) = heap_slice(address, CARRY_MARK_BYTES) else {
        return false;
    };
    let mut buf = [0u8; CARRY_MARK_BYTES];
    out.copy_into(&mut buf);
    let carry = decoder.carry();
    let key = {
        let mut carries = lock(&CARRIES);
        if let Some(old) = carry_mark(&buf, channels) {
            carries.kept.remove(&old);
        }
        let key = carries.next;
        carries.next = carries.next.wrapping_add(1).max(1);
        carries.kept.insert(key, carry);
        while carries.kept.len() > CARRIES_KEPT {
            carries.kept.pop_first();
        }
        key
    };
    buf[..4].copy_from_slice(&CARRY_TAG);
    buf[4] = channels as u8;
    buf[5..8].fill(0);
    buf[8..16].copy_from_slice(&key.to_le_bytes());
    out.write_at(0, &buf);
    true
}

/// A decoder that goes on from what the context's overlap buffer marks, if
/// a context of the same channels kept it; the tag is cleared before lookup
/// so a marker is consumed once and stale/evicted markers fail closed.
fn resume_carry(
    context: ContextWords,
    channels: usize,
    rate: u32,
    spare: &mut Option<Box<xma::Decoder>>,
) -> Option<Box<xma::Decoder>> {
    let address = context.get(8);
    if address == 0 {
        return None;
    }
    let bytes = heap_slice(address, CARRY_MARK_BYTES)?;
    let mut buf = [0u8; CARRY_MARK_BYTES];
    bytes.copy_into(&mut buf);
    let key = carry_mark(&buf, channels)?;
    bytes.write_at(0, &[0u8; 4]);
    let carry = lock(&CARRIES).kept.remove(&key)?;
    let mut decoder = match spare.take() {
        Some(mut d) => {
            d.reconfigure(channels, rate);
            d
        }
        None => Box::new(xma::Decoder::new(channels, rate)),
    };
    if decoder.resume(&carry) {
        Some(decoder)
    } else {
        *spare = Some(decoder);
        None
    }
}

struct Voice {
    decoder: Option<Box<xma::Decoder>>,
    /// Pooled decoder box kept ready for lazy `reconfigure` on first frame.
    spare_decoder: Option<Box<xma::Decoder>>,
    /// Cached resolved APU `HeapSlice` for this voice's output ring `(addr, len, heap_gen, slice)`.
    ring_cache: Option<(u32, usize, u64, HeapSlice)>,
    /// Cached resolved APU `HeapSlice`s for input buffers 0 and 1 `(addr, len, heap_gen, slice)`.
    input_cache: [Option<(u32, usize, u64, HeapSlice)>; 2],
    pcm: VecDeque<i16>,
    /// Reusable per-frame PCM scratch buffer (avoids per-frame heap alloc).
    frame: Vec<i16>,
    /// Reusable per-frame raw XMA bitstream buffer (avoids per-frame heap alloc in `read_frame`).
    raw: Vec<u8>,
    /// Within-packet frame index for O(1) sequential XMA reads (LarpCity `#3828`).
    frame_cursor: xma::PacketCursor,
    /// Samples per channel still to drop (start or loop subframe skips).
    skip: usize,
    ended: bool,
    /// Both inputs ran out at this time and the tail is held back (`LARP_XMA_HOLD_MS`).
    dry_since: Option<Instant>,
    /// A frame that began in the previous input and needs the next one (`LARP_XMA_CARRY`).
    head: Option<FrameHead>,
    trace: Trace,
}

struct FrameHead {
    packets: Vec<u8>,
    start: usize,
    input: u32,
}

fn carry_split_frames() -> bool {
    static CARRY: OnceLock<bool> = OnceLock::new();
    *CARRY.get_or_init(|| std::env::var_os("LARP_XMA_CARRY").is_none_or(|v| v != "0"))
}

/// What a voice did, for the debug log when it is disabled.
struct Trace {
    since: Instant,
    /// Samples per channel written to the ring.
    produced: usize,
    frames: u32,
    bad_frames: u32,
    /// The loudest sample written.
    peak: i16,
    /// Milliseconds after enabling when the input ran out.
    ended_ms: Option<u128>,
}

/// Blocks the title took (command 18), how often, and how often it found the
/// ring less than full, guarded by `Slot::ring` so `advance_read` never blocks
/// on decoding.
#[derive(Clone, Copy, Default)]
struct Taken {
    blocks: usize,
    takes: u32,
    partial_takes: u32,
}

const PENDING_NONE: u32 = 0;
const PENDING_ENABLE: u32 = 1;
const PENDING_DISABLE: u32 = 2;

/// A context's state under two locks: `voice` for decoding state and `ring` for
/// the shared ring words. Where both are held, `voice` is taken first.
/// `pending` carries a deferred enable/disable when `LARP_XMA_PENDING` is on.
struct Slot {
    voice: Mutex<Option<Voice>>,
    ring: Mutex<Taken>,
    pending: AtomicU32,
}

impl Slot {
    fn new() -> Self {
        Self {
            voice: Mutex::new(None),
            ring: Mutex::new(Taken::default()),
            pending: AtomicU32::new(PENDING_NONE),
        }
    }

    fn try_voice(&self) -> Option<MutexGuard<'_, Option<Voice>>> {
        match self.voice.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

struct Xma {
    /// Host address of the context array.
    array: usize,
    /// One entry per context.
    slots: Vec<Slot>,
    /// Lock-free 1-bit-per-voice active mask so the 500 Hz `TIME_CRITICAL`
    /// decoder thread only locks currently enabled voices.
    active_mask: Vec<std::sync::atomic::AtomicU64>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        slots: Vec::new(),
        active_mask: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

type VoiceBuffers = (VecDeque<i16>, Vec<i16>, Vec<u8>, Option<Box<xma::Decoder>>);

/// Reusable sample, bitstream, and decoder allocations of disabled voices so enabling,
/// disabling, and decoding voices never allocate on the process heap in long sessions.
static BUFFERS: Mutex<Vec<VoiceBuffers>> = Mutex::new(Vec::new());

/// Room for a frame and a block on their way out, per channel, plus 60 ms
/// decode-ahead at 48 kHz.
const VOICE_SAMPLES: usize = 2 * (xma::FRAME_SAMPLES + SAMPLES_PER_BLOCK) + 48 * 60;
/// Maximum XMA frame bitstream bytes (15-bit length field <= 32766 bits = 4096 B).
const VOICE_RAW_BYTES: usize = 4096;

fn new_buffers() -> VoiceBuffers {
    (
        VecDeque::with_capacity(2 * VOICE_SAMPLES),
        Vec::with_capacity(2 * xma::FRAME_SAMPLES),
        Vec::with_capacity(VOICE_RAW_BYTES),
        None,
    )
}

fn take_buffers() -> VoiceBuffers {
    lock(&BUFFERS).pop().unwrap_or_else(new_buffers)
}

fn give_buffers(
    mut pcm: VecDeque<i16>,
    mut frame: Vec<i16>,
    mut raw: Vec<u8>,
    decoder: Option<Box<xma::Decoder>>,
) {
    pcm.clear();
    frame.clear();
    raw.clear();
    let mut spare = lock(&BUFFERS);
    if spare.len() < spare.capacity() {
        spare.push((pcm, frame, raw, decoder));
    } else {
        drop(spare);
        drop((pcm, frame, raw, decoder));
    }
}

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

/// A context's words in title memory.
#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    /// The word as an atomic, borrowed no longer than this `Context` value.
    fn cell(&self, word: usize) -> &AtomicU32 {
        // SAFETY: inside the 64-byte aligned context array; the XMA read guard
        // keeps it alive for the command or decoding pass.
        unsafe { AtomicU32::from_ptr(self.0.add(word)) }
    }

    fn get(self, word: usize) -> u32 {
        if atomic_context() {
            self.cell(word).load(Ordering::Acquire)
        } else {
            // SAFETY: inside the context array; the title reads and writes it
            // concurrently, like the hardware's.
            unsafe { self.0.add(word).read_volatile() }
        }
    }

    #[cfg(test)]
    fn set(self, word: usize, value: u32) {
        if atomic_context() {
            self.cell(word).store(value, Ordering::Release);
        } else {
            // SAFETY: as above.
            unsafe { self.0.add(word).write_volatile(value) }
        }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        self.set_field_with(word, shift, bits, value, atomic_context());
    }

    /// Merges one bitfield via `compare_exchange` (`LARP_XMA_ATOMIC_CONTEXT`) so
    /// concurrent title writes in the same word (e.g. input refill valid bit in
    /// word 0 while the decoder publishes write block bits 27..31) are never lost.
    fn set_field_with(self, word: usize, shift: u32, bits: u32, value: u32, atomic: bool) {
        let mask = ((1u32 << bits) - 1) << shift;
        let merge = |old: u32| (old & !mask) | ((value << shift) & mask);
        if !atomic {
            // SAFETY: as in `cell`.
            unsafe {
                let at = self.0.add(word);
                at.write_volatile(merge(at.read_volatile()));
            }
            return;
        }
        let cell = self.cell(word);
        let mut old = cell.load(Ordering::Acquire);
        let mut raced = false;
        while let Err(now) = cell.compare_exchange(old, merge(old), Ordering::AcqRel, Ordering::Acquire) {
            old = now;
            raced = true;
        }
        if raced {
            count_fix(
                &CONTEXT_RACES,
                "LARP_XMA_ATOMIC_CONTEXT",
                "XMA context: title writes kept that a plain update would have lost",
            );
        }
    }

    /// Snapshots the 10 active context words (`0..10`) while holding `Slot::ring`.
    #[inline]
    fn snapshot(self, _ring: &MutexGuard<'_, Taken>) -> ContextWords {
        ContextWords([
            self.get(0),
            self.get(1),
            self.get(2),
            self.get(3),
            self.get(4),
            self.get(5),
            self.get(6),
            self.get(7),
            self.get(8),
            self.get(9),
        ])
    }
}

/// A worker's private view of the 10 shared context words, captured under `ring`.
#[derive(Clone, Copy)]
struct ContextWords([u32; 10]);

impl ContextWords {
    fn get(&self, word: usize) -> u32 {
        self.0[word]
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.0[word] = (self.get(word) & !mask) | ((value << shift) & mask);
    }

    fn channels(&self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }

    fn rate(&self) -> u32 {
        const RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];
        RATES[self.field(1, 27, 2) as usize]
    }
}

/// Decode from a private snapshot without holding `ring`. Bit-field updates are
/// merged into the live words under the short `ring` lock so word-0 and word-1
/// never race with `advance_read`.
struct DecoderContext<'a> {
    live: Context,
    words: ContextWords,
    ring: &'a Mutex<Taken>,
}

impl<'a> DecoderContext<'a> {
    fn new(live: Context, ring: &'a Mutex<Taken>) -> Self {
        let words = live.snapshot(&lock(ring));
        Self { live, words, ring }
    }

    fn get(&self, word: usize) -> u32 {
        self.words.get(word)
    }

    fn field(&self, word: usize, shift: u32, bits: u32) -> u32 {
        self.words.field(word, shift, bits)
    }

    fn channels(&self) -> usize {
        self.words.channels()
    }

    fn rate(&self) -> u32 {
        self.words.rate()
    }

    fn set_field(&mut self, word: usize, shift: u32, bits: u32, value: u32) {
        self.words.set_field(word, shift, bits, value);
        let _ring = lock(self.ring);
        self.live.set_field(word, shift, bits, value);
    }

    /// The title can refill an input as soon as its valid bit clears. Clear the
    /// read bit offset first, switch to the waiting buffer if live-valid, clear
    /// the exhausted valid bit, and re-check the live word in case the title
    /// refilled `other` during the window (`113-build-z3r0 428519c`, `18-larpcity-neo 7efded34`).
    fn finish_input(&mut self, current: u32) {
        let other = 1 - current;
        self.set_field(2, 0, 26, 0);
        if self.live.field(0, 20 + other, 1) != 0 {
            self.set_field(4, 31, 1, other);
        }
        self.set_field(0, 20 + current, 1, 0);
        if self.live.field(0, 20 + other, 1) != 0 {
            self.set_field(4, 31, 1, other);
        }
    }
}

type RetiredVoice = (Voice, Taken, ContextWords);

fn finish_disable(index: u32, voice: Voice, taken: Taken, words: ContextWords) {
    let Voice { pcm, frame, raw, decoder, spare_decoder, trace: t, .. } = voice;
    give_buffers(pcm, frame, raw, decoder.or(spare_decoder));
    tracing::debug!(
        index,
        ms = t.since.elapsed().as_millis(),
        produced = t.produced,
        taken = taken.blocks * SAMPLES_PER_BLOCK / words.channels(),
        takes = taken.takes,
        partial_takes = taken.partial_takes,
        frames = t.frames,
        bad_frames = t.bad_frames,
        peak = t.peak,
        input_ended_ms = ?t.ended_ms,
        read_bit = words.field(2, 0, 26),
        input_bits = words.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
        "XMA voice disabled"
    );
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.slots.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    fn set_active(&self, index: u32, on: bool) {
        if let Some(word) = self.active_mask.get((index as usize) >> 6) {
            let bit = 1u64 << (index & 63);
            if on {
                word.fetch_or(bit, Ordering::Release);
            } else {
                word.fetch_and(!bit, Ordering::Release);
            }
        }
    }

    fn apply_enable(&self, index: u32, context: Context, slot: &Slot, voice: &mut Option<Voice>) {
        let words = {
            let mut ring = lock(&slot.ring);
            context.set_field(2, 26, 6, 0);
            *ring = Taken::default();
            context.snapshot(&ring)
        };
        tracing::debug!(
            index,
            words = ?words.0[..10].iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        #[cfg(feature = "diagnostics")]
        dump_input(index, context, words);
        let (pcm, frame, raw, mut spare_decoder) = match voice.take() {
            Some(old) => {
                let (mut pcm, mut frame, mut raw) = (old.pcm, old.frame, old.raw);
                pcm.clear();
                frame.clear();
                raw.clear();
                (pcm, frame, raw, old.decoder.or(old.spare_decoder))
            }
            None => take_buffers(),
        };
        // Going on from the context before it, if that one kept its carry.
        let decoder = resume_carry(words, words.channels(), words.rate(), &mut spare_decoder);
        if decoder.is_some() {
            tracing::debug!(index, "XMA voice goes on from its overlap buffer");
        }
        *voice = Some(Voice {
            decoder,
            spare_decoder,
            ring_cache: None,
            input_cache: [None, None],
            pcm,
            frame,
            raw,
            frame_cursor: xma::PacketCursor::default(),
            skip: words.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
            dry_since: None,
            head: None,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        });
        self.set_active(index, true);
    }

    fn apply_disable(
        &self,
        index: u32,
        context: Context,
        slot: &Slot,
        voice: &mut Option<Voice>,
    ) -> Option<RetiredVoice> {
        self.set_active(index, false);
        let ring = lock(&slot.ring);
        let taken = *ring;
        let words = context.snapshot(&ring);
        voice.take().map(|v| (v, taken, words))
    }

    /// Applies any deferred enable/disable stored in `slot.pending` while `voice` is held.
    /// Returns `(retired_voice, enabled)` so the caller can recycle buffers after dropping the lock.
    fn settle_pending(
        &self,
        index: u32,
        context: Context,
        slot: &Slot,
        voice: &mut Option<Voice>,
    ) -> (Option<RetiredVoice>, bool) {
        match slot.pending.swap(PENDING_NONE, Ordering::AcqRel) {
            PENDING_ENABLE => {
                self.apply_enable(index, context, slot, voice);
                (None, true)
            }
            PENDING_DISABLE => (self.apply_disable(index, context, slot, voice), false),
            _ => (None, false),
        }
    }

    /// Closes the store-vs-unlock window after releasing `slot.voice`: if a caller wrote
    /// `slot.pending` (`SeqCst`) just before `try_lock` failed against our unlock, pick it up.
    fn drain_pending_unlocked(&self, index: u32, context: Context, slot: &Slot) -> bool {
        let mut enabled = false;
        while slot.pending.load(Ordering::SeqCst) != PENDING_NONE {
            let Some(mut voice) = slot.try_voice() else {
                break;
            };
            let (retired, was_enabled) = self.settle_pending(index, context, slot, &mut voice);
            drop(voice);
            if was_enabled {
                enabled = true;
            }
            if let Some((v, taken, words)) = retired {
                finish_disable(index, v, taken, words);
            }
        }
        enabled
    }

    fn post_pending(&self, index: u32, context: Context, slot: &Slot, command: u32) {
        slot.pending.store(command, Ordering::SeqCst);
        let Some(mut voice) = slot.try_voice() else {
            return;
        };
        let (retired, _) = self.settle_pending(index, context, slot, &mut voice);
        drop(voice);
        if let Some((v, taken, words)) = retired {
            finish_disable(index, v, taken, words);
        }
        self.drain_pending_unlocked(index, context, slot);
    }

    fn enable(&self, index: u32) {
        self.enable_as(index, xma_pending(), true);
    }

    fn enable_as(&self, index: u32, defer: bool, wake: bool) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        if defer {
            self.post_pending(index, context, slot, PENDING_ENABLE);
        } else {
            let mut voice = lock(&slot.voice);
            slot.pending.store(PENDING_NONE, Ordering::Relaxed);
            self.apply_enable(index, context, slot, &mut voice);
            drop(voice);
            self.drain_pending_unlocked(index, context, slot);
        }
        if wake {
            wake_decoder(index, true);
        }
    }

    fn disable(&self, index: u32) {
        self.disable_as(index, xma_pending());
    }

    fn disable_as(&self, index: u32, defer: bool) {
        let Some(context) = self.context(index) else {
            return;
        };
        let slot = &self.slots[index as usize];
        if defer {
            self.post_pending(index, context, slot, PENDING_DISABLE);
        } else {
            let retired = {
                let mut voice = lock(&slot.voice);
                slot.pending.store(PENDING_NONE, Ordering::Relaxed);
                self.apply_disable(index, context, slot, &mut voice)
            };
            if let Some((v, taken, words)) = retired {
                finish_disable(index, v, taken, words);
            }
            self.drain_pending_unlocked(index, context, slot);
        }
    }

    /// Moves the title's read block on, which frees output space.
    fn advance_read(&self, index: u32, blocks: u32) {
        self::lock::this_thread_stack("the title's XMA reader");
        let Some(context) = self.context(index) else {
            return;
        };
        // Only takes `slot.ring` so the mixer never blocks behind decoding.
        let slot = &self.slots[index as usize];
        let mut taken = lock(&slot.ring);
        let size = context.field(0, 22, 5).max(1);
        let write = context.field(0, 27, 5);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
        }
        // Only bypass the 2 ms decoder wake cooldown when buffered blocks in the ring
        // drop to <= 2 (imminent underrun); otherwise coalesce wakes cleanly off-thread.
        let buffered = (write + size - read) % size;
        let urgent = buffered <= 2;
        taken.blocks += blocks as usize;
        taken.takes += 1;
        taken.partial_takes += u32::from(blocks < size);
        drop(taken);
        // V3-2.9: All XMA `fill_block`/`publish` work runs strictly off-thread on the
        // owning decoder shard (zero `slot.voice.try_lock()` or PCM copy on the title thread!).
        if blocks > 0 {
            wake_decoder(index, urgent);
        }
    }

    /// Fills every enabled context owned by `shard` round-robin (one block per
    /// voice per round) while keeping `LARP_AUDIO_BUFFER_MS` of PCM decoded ahead.
    fn pump_shard(
        &self,
        busy: &mut Vec<u32>,
        shard: usize,
        total_shards: usize,
        dirty: Option<&std::sync::atomic::AtomicBool>,
    ) {
        let start = Instant::now();
        if let Some(dirty) = dirty {
            dirty.store(false, std::sync::atomic::Ordering::Release);
        }
        busy.clear();
        for (word_idx, word) in self.active_mask.iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire);
            while bits != 0 {
                let bit = bits.trailing_zeros();
                let idx = (word_idx as u32) * 64 + bit;
                if (idx as usize) < self.slots.len() && (idx as usize) % total_shards == shard {
                    busy.push(idx);
                }
                bits &= bits - 1;
            }
        }
        if busy.is_empty() {
            return;
        }
        let mut active = 0u32;
        let mut first = true;
        let lead_ms = tuning().lead_ms;
        for _ in 0..64 {
            if busy.is_empty() {
                break;
            }
            busy.retain(|&index| {
                let Some(context) = self.context(index) else {
                    return false;
                };
                let slot = &self.slots[index as usize];
                let (keep, before, after) = {
                    let mut voice = lock(&slot.voice);
                    let (before, _) = self.settle_pending(index, context, slot, &mut voice);
                    let stepped = if let Some(playing) = voice.as_mut() {
                        active += u32::from(first);
                        step(index, context, playing, &slot.ring, lead_ms, &slot.pending)
                    } else {
                        false
                    };
                    let (after, reenabled) = self.settle_pending(index, context, slot, &mut voice);
                    if voice.is_none() {
                        self.set_active(index, false);
                    }
                    (voice.is_some() && (stepped || reenabled), before, after)
                };
                if let Some((v, taken, words)) = before {
                    finish_disable(index, v, taken, words);
                }
                if let Some((v, taken, words)) = after {
                    finish_disable(index, v, taken, words);
                }
                let drained_enable = self.drain_pending_unlocked(index, context, slot);
                keep || drained_enable
            });
            // Revisit newly enabled or refilled voices after each full round so
            // continuously drained rings cannot starve a new voice (`18-larpcity-neo e3d46501`).
            if dirty.is_some_and(|d| d.load(std::sync::atomic::Ordering::Acquire)) {
                break;
            }
            first = false;
        }
        let took = start.elapsed();
        if took.as_millis() >= 4 {
            tracing::debug!(shard, active, ms = took.as_millis(), "slow XMA decoding pass");
        }
    }

    #[cfg(test)]
    fn pump(&self) {
        let mut busy = Vec::new();
        self.pump_shard(&mut busy, 0, 1, None);
    }
}

fn step(
    index: u32,
    context: Context,
    voice: &mut Voice,
    ring: &Mutex<Taken>,
    lead_ms: u32,
    pending: &AtomicU32,
) -> bool {
    let mut ctx = DecoderContext::new(context, ring);
    let size = ctx.field(0, 22, 5);
    if size == 0 || pending.load(Ordering::Acquire) != PENDING_NONE {
        return false;
    }
    let mut busy = false;
    if lead_ms > 0 {
        let want = lead_samples(ctx.rate(), lead_ms) * ctx.channels();
        for _ in 0..2 {
            if pending.load(Ordering::Acquire) != PENDING_NONE
                || voice.pcm.len() >= want
                || !decode(&mut ctx, voice)
            {
                break;
            }
            busy = true;
        }
    }
    if pending.load(Ordering::Acquire) != PENDING_NONE || ctx.field(1, 31, 1) == 0 {
        return busy && pending.load(Ordering::Acquire) == PENDING_NONE;
    }
    let mut empty_steps = 0u32;
    while voice.pcm.len() < SAMPLES_PER_BLOCK {
        if pending.load(Ordering::Acquire) != PENDING_NONE {
            return false;
        }
        let before = voice.pcm.len();
        if !decode(&mut ctx, voice) {
            if voice.pcm.is_empty() || !voice.ended {
                return busy;
            }
            break;
        }
        if voice.pcm.len() == before {
            empty_steps += 1;
            if empty_steps > 16 {
                return busy;
            }
        } else {
            empty_steps = 0;
        }
    }
    if pending.load(Ordering::Acquire) != PENDING_NONE {
        return false;
    }
    let Some(write) = fill_block(index, ctx.words, voice) else {
        return busy;
    };
    if pending.load(Ordering::Acquire) != PENDING_NONE {
        return false;
    }
    let _ring = lock(ring);
    publish(context, write);
    true
}

/// Computes the output block device address without `u32` truncation wraparound.
fn step_output_address(base: u32, write: u32) -> Option<u32> {
    write
        .checked_mul(BLOCK_BYTES as u32)
        .and_then(|offset| base.checked_add(offset))
}

/// Resolves block `write` of voice `index`'s output ring when the whole ring did
/// not fit in one allocation, applying `LARP_XMA_RING_BOUNDS` (`Count`/`Refuse`/`Off`).
fn ring_block_fallback(index: u32, base: u32, size: u32, write: u32, mode: RingBounds) -> Option<HeapSlice> {
    let address = step_output_address(base, write)?;
    let (block, over) = {
        let heap = heap_read();
        let declared = size as usize * BLOCK_BYTES;
        let over = (mode != RingBounds::Off)
            .then(|| heap.room(base))
            .flatten()
            .filter(|&room| room < declared)
            .map(|room| (declared, room));
        let slice = heap.by_apu.range(..=address).next_back().and_then(|(&start, &host)| {
            let blk = &heap.blocks[&host];
            let offset = (address - start) as usize;
            heap_range_fits(blk.size, offset, BLOCK_BYTES).then(|| HeapSlice {
                _backing: Arc::clone(&blk.backing),
                // SAFETY: `heap_range_fits` guarantees `offset + BLOCK_BYTES <= blk.size`.
                ptr: unsafe { blk.backing.ptr.add(offset) },
                len: BLOCK_BYTES,
            })
        });
        (slice, over)
    };
    if let Some((declared, allocated)) = over {
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                voice = index,
                declared,
                allocated,
                refused = mode == RingBounds::Refuse,
                "XMA output ring longer than its allocation (LARP_XMA_RING_BOUNDS)"
            );
        }
        count_fix(
            &RING_OUTSIDE,
            "LARP_XMA_RING_BOUNDS",
            "XMA output blocks for a ring longer than its allocation",
        );
        if mode == RingBounds::Refuse {
            return None;
        }
    }
    block
}

fn fill_block(index: u32, context: ContextWords, voice: &mut Voice) -> Option<u32> {
    let size = context.field(0, 22, 5);
    if size == 0
        || context.field(1, 31, 1) == 0
        || voice.pcm.is_empty()
        || (voice.pcm.len() < SAMPLES_PER_BLOCK && !voice.ended)
    {
        return None;
    }
    // The write block is the title's too: taken modulo the ring before
    // the first write, which would otherwise land past the ring's end.
    let write = context.field(0, 27, 5) % size;
    let ring_addr = context.get(7);
    let ring_bytes = size as usize * BLOCK_BYTES;
    let heap_gen = HEAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let cache_hit = matches!(
        &voice.ring_cache,
        Some((a, l, g, _)) if *a == ring_addr && *l == ring_bytes && *g == heap_gen
    );
    if !cache_hit {
        voice.ring_cache = heap_slice_with_gen(ring_addr, ring_bytes).map(|(s, g)| (ring_addr, ring_bytes, g, s));
    }
    let owned_slice;
    let (out, base_off) = if let Some((_, _, _, ring)) = voice.ring_cache.as_ref() {
        (ring, write as usize * BLOCK_BYTES)
    } else {
        owned_slice = ring_block_fallback(index, ring_addr, size, write, ring_bounds())?;
        (&owned_slice, 0)
    };
    let take = voice.pcm.len().min(SAMPLES_PER_BLOCK);
    let (a, b) = voice.pcm.as_slices();
    let n_a = a.len().min(take);
    let n_b = take - n_a;
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `i16` on little-endian matches LE PCM byte representation; `n_a <= a.len()`, `n_b <= b.len()`.
        let bytes_a = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<u8>(), n_a * 2) };
        out.write_at(base_off, bytes_a);
        if n_b > 0 {
            let bytes_b = unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<u8>(), n_b * 2) };
            out.write_at(base_off + n_a * 2, bytes_b);
        }
        if take < SAMPLES_PER_BLOCK {
            out.write_zeros(base_off + take * 2, BLOCK_BYTES - take * 2);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut pcm_bytes = [0u8; BLOCK_BYTES];
        for (pair, &sample) in pcm_bytes
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(a[..n_a].iter().chain(&b[..n_b]))
        {
            *pair = sample.to_le_bytes();
        }
        out.write_at(base_off, &pcm_bytes);
    }
    if tracing::enabled!(tracing::Level::DEBUG) {
        let mut peak = voice.trace.peak;
        for &s in &a[..n_a] {
            peak = peak.max(s.saturating_abs());
        }
        for &s in &b[..n_b] {
            peak = peak.max(s.saturating_abs());
        }
        voice.trace.peak = peak;
    }
    voice.pcm.drain(..take);
    voice.trace.produced += SAMPLES_PER_BLOCK / context.channels();
    Some((write + 1) % size)
}

fn publish(context: Context, write: u32) -> bool {
    context.set_field(0, 27, 5, write);
    if write == context.field(9, 0, 5) % context.field(0, 22, 5).max(1) {
        // Full: nothing more until the title advances its read block.
        context.set_field(1, 31, 1, 0);
        true
    } else {
        false
    }
}

fn clear_input_invalid(context: &mut DecoderContext<'_>) {
    if context.field(2, 26, 5) == INPUT_INVALID {
        context.set_field(2, 26, 6, 0);
    }
}

/// Decodes the next frame of the current input into `voice.pcm`; false
/// when there is nothing left to decode.
fn decode(context: &mut DecoderContext<'_>, voice: &mut Voice) -> bool {
    let valid = context.field(0, 20, 2);
    if voice.ended {
        // `LARP_XMA_REFILL`: the title can refill either input while the
        // context stays enabled.
        if valid == 0 || !tuning().refill {
            return false;
        }
        voice.ended = false;
        clear_input_invalid(context);
    }
    if valid != 0 && voice.dry_since.take().is_some() {
        // Refilled during the hold: the decoder's overlap and partial block carry on.
        clear_input_invalid(context);
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            // Out of input. Hold briefly (`LARP_XMA_HOLD_MS`) for a refill
            // unless this context hands off via an explicit overlap buffer.
            let hold = Duration::from_millis(u64::from(tuning().hold_ms));
            if !hold.is_zero() && context.get(8) == 0 {
                let since = *voice.dry_since.get_or_insert_with(|| {
                    context.set_field(2, 26, 5, INPUT_INVALID);
                    context.set_field(2, 31, 1, 1);
                    Instant::now()
                });
                if since.elapsed() < hold {
                    return false;
                }
                voice.dry_since = None;
            }
            // What the decoder carries goes to the overlap buffer for the
            // context after this one; without a buffer, flush the tail.
            if let Some(decoder) = &mut voice.decoder
                && !save_carry(context.words, decoder)
            {
                let mut tail = Vec::new();
                decoder.flush(&mut tail);
                voice.pcm.extend(tail);
            }
            voice.ended = true;
            voice.frame_cursor = xma::PacketCursor::default();
            voice.head = None;
            voice.trace.ended_ms = Some(voice.trace.since.elapsed().as_millis());
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        voice.frame_cursor = xma::PacketCursor::default();
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let head = voice.head.take();
    let aligned = address & !0x7ff;
    let byte_len = packets as usize * xma::PACKET_BYTES;
    let slot_idx = current as usize;
    let heap_gen = HEAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let hit = matches!(
        &voice.input_cache[slot_idx],
        Some((a, l, g, _)) if *a == aligned && *l == byte_len && *g == heap_gen
    );
    if !hit {
        voice.input_cache[slot_idx] =
            heap_slice_with_gen(aligned, byte_len).map(|(s, g)| (aligned, byte_len, g, s));
    }
    let Some(cached_input) = voice.input_cache[slot_idx].take() else {
        voice.frame_cursor = xma::PacketCursor::default();
        context.finish_input(current);
        return true;
    };
    let data = cached_input.3.as_bytes();
    let mut at = context.field(2, 0, 26) as usize;
    if let Some(head) = head
        && head.input != current
        && at < 32
        && decode_across(context, voice, current, data, head)
    {
        voice.input_cache[slot_idx] = Some(cached_input);
        voice.frame_cursor = xma::PacketCursor::default();
        return true;
    }
    if at < 32 {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
        voice.frame_cursor = xma::PacketCursor::default();
    }
    let mut raw = std::mem::take(&mut voice.raw);
    let frame = {
        let _pin = FramePin::frame(&cached_input.3, at, notify_wait());
        xma::read_frame_into_with_cursor(data, at, &mut raw, &mut voice.frame_cursor)
    };
    let Some(frame) = frame else {
        voice.raw = raw;
        voice.frame_cursor = xma::PacketCursor::default();
        // This input is used up.
        if carry_split_frames() && context.field(0, 12, 8) == 0 && xma::crosses_end(data, at) {
            let packet = at / (xma::PACKET_BYTES * 8);
            voice.head = Some(FrameHead {
                packets: data[packet * xma::PACKET_BYTES..].to_vec(),
                start: at % (xma::PACKET_BYTES * 8),
                input: current,
            });
        }
        voice.input_cache[slot_idx] = Some(cached_input);
        context.finish_input(current);
        return true;
    };
    voice.input_cache[slot_idx] = Some(cached_input);
    let decoder = voice.decoder.get_or_insert_with(|| match voice.spare_decoder.take() {
        Some(mut d) => {
            d.reconfigure(channels, context.rate());
            d
        }
        None => Box::new(xma::Decoder::new(channels, context.rate())),
    });
    let mut pcm = std::mem::take(&mut voice.frame);
    pcm.clear();
    voice.trace.frames += 1;
    if let Err(e) = decoder.decode(&raw, frame.bits, &mut pcm) {
        voice.trace.bad_frames += 1;
        if voice.trace.bad_frames <= 2 {
            tracing::debug!(
                at,
                bits = frame.bits,
                head = ?&raw[..raw.len().min(8)],
                %e,
                "XMA frame did not decode"
            );
        }
    }
    voice.raw = raw;
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        pcm.truncate(keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(pcm.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&pcm[skip..]);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
        voice.frame_cursor = xma::PacketCursor::default();
    }
    if next == 0 {
        context.finish_input(current);
    } else {
        context.set_field(2, 0, 26, next as u32);
    }
    voice.frame = pcm;
    true
}

/// Reassembles an XMA frame spanning adjacent input buffers (`LARP_XMA_CARRY`),
/// reusing `voice.frame` to avoid per-frame allocations.
fn decode_across(context: &mut DecoderContext<'_>, voice: &mut Voice, current: u32, data: &[u8], head: FrameHead) -> bool {
    let seam = head.packets.len() / xma::PACKET_BYTES;
    let mut joined = head.packets;
    joined.extend_from_slice(data);
    let Ok(frame) = xma::read_frame_across(&joined, head.start, seam) else {
        return false;
    };
    let channels = context.channels();
    let decoder = voice.decoder.get_or_insert_with(|| match voice.spare_decoder.take() {
        Some(mut d) => {
            d.reconfigure(channels, context.rate());
            d
        }
        None => Box::new(xma::Decoder::new(channels, context.rate())),
    });
    let pcm = &mut voice.frame;
    pcm.clear();
    voice.trace.frames += 1;
    if let Err(error) = decoder.decode(&frame.data, frame.bits, pcm) {
        voice.trace.bad_frames += 1;
        tracing::debug!(%error, "XMA frame spanning two inputs did not decode");
    }
    let skip = (voice.skip * channels).min(pcm.len());
    voice.skip -= skip / channels;
    voice.pcm.extend(&pcm[skip..]);
    let next = frame.next.and_then(|at| at.checked_sub(seam * xma::PACKET_BYTES * 8)).unwrap_or(0);
    if next == 0 {
        context.finish_input(current);
    } else {
        context.set_field(2, 0, 26, next as u32);
    }
    true
}

/// `LARP_XMA_DUMP=<dir>`: saves the context words (`<n>-<index>.ctx`)
/// and input buffer 0 (`.xma`) of the first 32 voices enabled, to test
/// the decoder on a title's streams outside the title.
#[cfg(feature = "diagnostics")]
fn dump_input(index: u32, live: Context, context: ContextWords) {
    static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some(dir) = std::env::var_os("LARP_XMA_DUMP") else {
        return;
    };
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 32 {
        return;
    }
    let dir = std::path::PathBuf::from(dir);
    let words: Vec<u8> = (0..16).flat_map(|w| live.get(w).to_le_bytes()).collect();
    let input = heap_slice(
        context.get(5) & !0x7ff,
        context.field(0, 0, 12) as usize * xma::PACKET_BYTES,
    );
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join(format!("{n:02}-{index}.ctx")), words);
    let _ = std::fs::write(
        dir.join(format!("{n:02}-{index}.xma")),
        input.as_ref().map_or(&[][..], HeapSlice::as_bytes),
    );
}

/// The ms of `LARP_VOICE_LOG=<ms>`, shared with the Opus decoder's log.
#[cfg(feature = "diagnostics")]
pub(crate) fn voice_log_ms() -> Option<u128> {
    static MS: OnceLock<Option<u128>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("LARP_VOICE_LOG")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&ms| ms > 0)
    })
}

/// `LARP_VOICE_LOG=<ms>`: every `ms`, a line per enabled voice with the
/// samples per channel decoded into its ring and taken from it by the title
/// since it was enabled. A voice heard while these stand still would hold a
/// lip sync clip that follows its play position.
#[cfg(feature = "diagnostics")]
fn voice_log(xma: &Xma) {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Some(ms) = voice_log_ms() else {
        return;
    };
    let mut last = lock(&LAST);
    if last.is_some_and(|t| t.elapsed().as_millis() < ms) {
        return;
    }
    *last = Some(Instant::now());
    drop(last);
    for (index, slot) in xma.slots.iter().enumerate() {
        let Some(context) = xma.context(index as u32) else {
            continue;
        };
        let voice = lock(&slot.voice);
        let Some(voice) = voice.as_ref() else {
            continue;
        };
        let (taken_blocks, words) = {
            let ring = lock(&slot.ring);
            (ring.blocks, context.snapshot(&ring))
        };
        let taken = taken_blocks * SAMPLES_PER_BLOCK / words.channels();
        tracing::info!(
            index,
            ms = voice.trace.since.elapsed().as_millis(),
            produced = voice.trace.produced,
            taken,
            read_bit = words.field(2, 0, 26),
            ended = voice.ended,
            "XMA voice position"
        );
    }
}

/// Priority for the CPU-bound `larp XMA decoder` thread when `LARP_XMA_PRIORITY`
/// is unset: stays at `NORMAL` under default `AboveNormal`/`Normal` audio tuning
/// (50 ms XMA ring buffer provides ample headroom without preempting title render
/// threads), while honoring explicit `LARP_AUDIO_PRIORITY=critical`.
fn xma_decoder_priority(audio_priority: AudioPriority) -> AudioPriority {
    match audio_priority {
        AudioPriority::Critical => AudioPriority::Critical,
        AudioPriority::AboveNormal | AudioPriority::Normal => AudioPriority::Normal,
    }
}

/// Effective OS scheduling policy for the sharded `larp XMA decoder` threads
/// when `LARP_XMA_PRIORITY` is unset.
///
/// - `Critical`: `LARP_AUDIO_PRIORITY=critical` -> MMCSS "Pro Audio" + `TIME_CRITICAL`.
/// - `Normal`: narrow non-hybrid CPUs (`<= 12` logical threads, no E-cores, e.g.
///   6C/12T i7-8700K / 4C/8T laptops) keep `NORMAL` priority so heavy render/streaming
///   bursts never starve XMA2 audio below 25 FPS (GH #78).
/// - `BelowNormalBulk`: hybrid P+E CPUs (`slow_cores().is_some()`) and wide `> 12T`
///   hosts preserve Wave B.4 (`BELOW_NORMAL` + E-core/bulk placement) so CPU-bound
///   XMA decoding never preempts Tier 1 render/recording threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XmaDecoderSchedule {
    Critical,
    Normal,
    BelowNormalBulk,
}

fn xma_decoder_schedule(
    audio_priority: AudioPriority,
    logical_cpus: usize,
    has_slow_cores: bool,
) -> XmaDecoderSchedule {
    if matches!(xma_decoder_priority(audio_priority), AudioPriority::Critical) {
        return XmaDecoderSchedule::Critical;
    }
    if !has_slow_cores && logical_cpus <= 12 {
        XmaDecoderSchedule::Normal
    } else {
        XmaDecoderSchedule::BelowNormalBulk
    }
}

/// Starts the decoding thread on the first enabled voice, and has it fill
/// rings now: a voice just enabled or read from. Keeps `NORMAL` priority on
/// `<= 12T` non-hybrid CPUs (preventing low-FPS audio starvation, GH #78),
/// uses Tier 3 (`BELOW_NORMAL` + E-core/bulk placement) on hybrid or `> 12T`
/// CPUs (Wave B.4 Wall V2-18), promotes to MMCSS "Pro Audio" + `TIME_CRITICAL`
/// when `LARP_AUDIO_PRIORITY=critical`, or honors an explicit
/// `LARP_XMA_PRIORITY=<-2..2>`.
/// 2-way sharded XMA2 decoder threads (even/odd voice indices -> zero cross-shard
/// voice contention) with `SHARD_PARKED` + 2 ms non-urgent cooldown eliminating
/// >95% of kernel `unpark()` syscalls.
const XMA_SHARDS: usize = 2;
static XMA_PARKED: [std::sync::atomic::AtomicBool; XMA_SHARDS] =
    [const { std::sync::atomic::AtomicBool::new(false) }; XMA_SHARDS];
static XMA_DIRTY: [std::sync::atomic::AtomicBool; XMA_SHARDS] =
    [const { std::sync::atomic::AtomicBool::new(false) }; XMA_SHARDS];
static XMA_LAST_WAKE_US: [std::sync::atomic::AtomicU64; XMA_SHARDS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; XMA_SHARDS];

fn xma_now_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

fn wake_decoder(voice_index: u32, urgent: bool) {
    static DECODERS: OnceLock<[std::thread::Thread; XMA_SHARDS]> = OnceLock::new();
    let threads = DECODERS.get_or_init(|| {
        let explicit = std::env::var("LARP_XMA_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map(|p| p.clamp(-2, 2));
        std::array::from_fn(|shard| {
            std::thread::Builder::new()
                .name(format!("larp XMA decoder {shard}"))
                .spawn(move || {
                    // Fading voices decode to denormal floats otherwise.
                    super::placement::console_float_mode();
                    self::lock::this_thread_stack("the XMA decoder");
                    let _mmcss_guard = if let Some(priority) = explicit {
                        if shard == 0 {
                            tracing::info!(priority, shards = XMA_SHARDS, "XMA decoder: threads (LARP_XMA_PRIORITY)");
                        }
                        #[cfg(windows)]
                        if priority != 0 {
                            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                            // SAFETY: this thread's own priority.
                            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
                        }
                        None
                    } else {
                        let audio_priority = tuning().priority;
                        let logical_cpus = std::thread::available_parallelism()
                            .map(std::num::NonZeroUsize::get)
                            .unwrap_or(1);
                        let has_slow_cores = super::placement::slow_cores().is_some();
                        let schedule = xma_decoder_schedule(audio_priority, logical_cpus, has_slow_cores);
                        let (priority, guard) = match schedule {
                            XmaDecoderSchedule::Critical => raise_for_audio(AudioPriority::Critical),
                            XmaDecoderSchedule::Normal => ("normal", None),
                            XmaDecoderSchedule::BelowNormalBulk => {
                                // Wave B.1/B.4 (Wall V2-6/V2-18): keep CPU-bound XMA decoding at
                                // Tier 3 `BELOW_NORMAL` + E-core/bulk placement on hybrid / >12T
                                // hosts so it never preempts Tier 1 render/recording threads.
                                super::placement::bulk_thread("xma");
                                #[cfg(windows)]
                                unsafe {
                                    use windows_sys::Win32::System::Threading::{
                                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                                    };
                                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                                }
                                ("below normal", None)
                            }
                        };
                        if shard == 0 {
                            tracing::info!(
                                priority,
                                shards = XMA_SHARDS,
                                logical_cpus,
                                has_slow_cores,
                                audio_priority = ?audio_priority,
                                "XMA decoder threads started"
                            );
                        }
                        guard
                    };
                    super::apu::enable_audio_ftz_daz();
                    let mut busy = Vec::new();
                    loop {
                        #[cfg(feature = "diagnostics")]
                        if shard == 0 {
                            voice_log(&xma());
                        }
                        if shard == 0 {
                            self::lock::tick();
                        }
                        xma().pump_shard(&mut busy, shard, XMA_SHARDS, Some(&XMA_DIRTY[shard]));
                        if XMA_DIRTY[shard].load(std::sync::atomic::Ordering::Acquire) {
                            continue;
                        }
                        let wait_ms = if busy.is_empty() { 25 } else { 4 };
                        XMA_PARKED[shard].store(true, std::sync::atomic::Ordering::Release);
                        if !XMA_DIRTY[shard].load(std::sync::atomic::Ordering::Acquire) {
                            std::thread::park_timeout(std::time::Duration::from_millis(wait_ms));
                        }
                        XMA_PARKED[shard].store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                })
                .map_or_else(
                    |error| {
                        tracing::warn!(
                            shard,
                            %error,
                            "audio: XMA decoder worker refused by OS; falling back to caller thread handle"
                        );
                        std::thread::current()
                    },
                    |h| h.thread().clone(),
                )
        })
    });
    let shard = (voice_index as usize) % XMA_SHARDS;
    XMA_DIRTY[shard].store(true, std::sync::atomic::Ordering::Release);
    // Fast skip: if the shard thread is already awake and actively pumping, no syscall needed!
    if !XMA_PARKED[shard].load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    if !urgent {
        let now = xma_now_us();
        let last = XMA_LAST_WAKE_US[shard].load(std::sync::atomic::Ordering::Relaxed);
        if now.saturating_sub(last) < 2_000 {
            return;
        }
        XMA_LAST_WAKE_US[shard].store(now, std::sync::atomic::Ordering::Relaxed);
    }
    if XMA_PARKED[shard].swap(false, std::sync::atomic::Ordering::AcqRel) {
        threads[shard].unpark();
    }
}

/// Runs an XMA command; false for one this does not know.
fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.slots.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => {
            #[cfg(windows)]
            scheduling::mixer_read();
            xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0));
        }
        _ => return false,
    }
    true
}

// The audio coprocessor.

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    /// Message kinds the title registered for.
    mask: u32,
    messages: VecDeque<Message>,
    /// Queue size given to `connect`.
    capacity: usize,
    /// Messages lost to a full queue since the last one queued.
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// Queues a registered message; a full queue drops it and counts it in
    /// the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

/// The interface object: its method table, then our state.
#[repr(C)]
pub struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

/// Past the methods we know: a newer title's.
extern "system" fn beyond<const SLOT: usize>(_: *mut Acp) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "audio coprocessor method not implemented"
    );
    E_NOTIMPL
}

#[repr(C)]
struct AcpMethods {
    connect: extern "system" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "system" fn(*mut Acp) -> HRESULT,
    submit: extern "system" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "system" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "system" fn(*mut Acp) -> u32,
    release: extern "system" fn(*mut Acp),
    /// So that a method a newer title adds logs instead of jumping into
    /// whatever follows the table.
    spare: [extern "system" fn(*mut Acp) -> HRESULT; 8],
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
    spare: [
        beyond::<0x30>,
        beyond::<0x38>,
        beyond::<0x40>,
        beyond::<0x48>,
        beyond::<0x50>,
        beyond::<0x58>,
        beyond::<0x60>,
        beyond::<0x68>,
    ],
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "system" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "system" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

/// Writes the 4-byte completion marker `1` when `notification` is non-zero,
/// 4-byte aligned, and fits completely inside a single live APU heap block.
#[cfg(test)]
fn write_notification(notification: u32) -> bool {
    notify(notification, notify_wait())
}

#[cfg(test)]
fn notify(notification: u32, wait: bool) -> bool {
    if wait {
        wait_for_frame_copies(notification, NOTIFY_WAIT);
    }
    write_notification_with(notification, wait)
}

/// While `notification` lies on an XMA frame the decoder is copying out
/// (`FramePin`), yields outside both `FRAME_PINS` and `Acp::state` for up to
/// `limit` (`LARP_AUDIO_NOTIFY_WAIT`). Returns whether it waited.
fn wait_for_frame_copies(notification: u32, limit: Duration) -> bool {
    if notification == 0 || !notification.is_multiple_of(4) {
        return false;
    }
    let Some(word) = heap_slice(notification, size_of::<u32>()) else {
        return false;
    };
    let (start, len) = (word.ptr as usize, word.len);
    drop(word);
    let since = Instant::now();
    let mut waited = false;
    loop {
        let over = pins_overlap(&lock(&FRAME_PINS), start, len);
        if !over {
            return waited;
        }
        if !waited {
            waited = true;
            count_fix(
                &NOTIFY_OVERLAPS,
                "LARP_AUDIO_NOTIFY_WAIT",
                "audio: notification words that waited for an XMA frame copy",
            );
        }
        if since.elapsed() >= limit {
            return waited;
        }
        std::thread::yield_now();
    }
}

/// Always writes the notification word when valid, as on console. The store
/// executes under `FRAME_PINS` so no XMA frame copy begins over those bytes
/// during the write; a word still overlapping a pin is counted at INFO.
fn write_notification_with(notification: u32, checked: bool) -> bool {
    if notification == 0 || !notification.is_multiple_of(4) {
        return false;
    }
    let Some(word) = heap_slice(notification, size_of::<u32>()) else {
        return false;
    };
    let pins = lock(&FRAME_PINS);
    let pinned = checked && pins_overlap(&pins, word.ptr as usize, word.len);
    debug_assert!(word.ptr.cast::<u32>().is_aligned());
    // SAFETY: `heap_alloc` aligns block bases to >= 16 bytes, `notification`
    // is 4-byte aligned, `word._backing` retains the allocation across this
    // write, and `heap_slice(..., 4)` ensures all 4 bytes lie within the block.
    unsafe { &*word.ptr.cast::<AtomicU32>() }.store(1, Ordering::Release);
    drop(pins);
    if pinned {
        count_fix(
            &NOTIFY_WAIT_EXPIRED,
            "LARP_AUDIO_NOTIFY_WAIT",
            "audio: notification words written on an XMA frame still being copied",
        );
    }
    true
}

/// Stage 0 audit counter for non-XMA SHAPE commands/units submitted via `AcpHal`.
static SHAPE_UNHANDLED_UNITS: AtomicU64 = AtomicU64::new(0);
static SHAPE_UNHANDLED_SEEN: AtomicU64 = AtomicU64::new(0);

/// Total unhandled non-XMA SHAPE command/unit submissions seen this session.
#[allow(dead_code)]
pub(crate) fn shape_unhandled_units() -> u64 {
    SHAPE_UNHANDLED_UNITS.load(Ordering::Relaxed)
}

fn record_unhandled_shape_unit(command: u32) {
    let total = SHAPE_UNHANDLED_UNITS.fetch_add(1, Ordering::Relaxed) + 1;
    let is_first = if command < 64 {
        let bit = 1u64 << command;
        SHAPE_UNHANDLED_SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0
    } else {
        total <= 16
    };
    if is_first {
        tracing::info!(
            command,
            shape_unhandled_units = total,
            "audio SHAPE: unhandled non-XMA unit/command observed"
        );
    }
}

/// Done at once: message registrations take effect, a flowgraph completes
/// unprocessed, a command with an id is acknowledged, and its notification
/// word is set.
extern "system" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if command < 64 {
        let bit = 1u64 << command;
        if SEEN.load(std::sync::atomic::Ordering::Relaxed) & bit == 0
            && SEEN.fetch_or(bit, std::sync::atomic::Ordering::Relaxed) & bit == 0
        {
            tracing::info!(command, "first coprocessor command of this kind");
        }
    }
    // Wait for any overlapping XMA frame copy BEFORE taking `Acp::state` so
    // other coprocessor calls never wait behind it (`LARP_AUDIO_NOTIFY_WAIT`).
    let wait = notify_wait();
    if wait {
        wait_for_frame_copies(notification, NOTIFY_WAIT);
    }
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    // Wave B.4 (Wall V2-18): run XMA commands WITHOUT holding `Acp::state`
    // mutex so voice enable/disable/advance_read never serialize `pop_message`
    // or other coprocessor traffic!
    match command {
        REGISTER_MESSAGES => {
            let mut state = state(this);
            state.mask |= word(0).unwrap_or(0);
            if id != 0 {
                let mut done = [0u8; 16];
                done[..4].copy_from_slice(&command.to_le_bytes());
                done[4..12].copy_from_slice(&id.to_le_bytes());
                done[12..].copy_from_slice(&state.frame().to_le_bytes());
                state.post(COMMAND_COMPLETED, &done);
            }
        }
        UNREGISTER_MESSAGES => {
            let mut state = state(this);
            state.mask &= !word(0).unwrap_or(0);
            if id != 0 {
                let mut done = [0u8; 16];
                done[..4].copy_from_slice(&command.to_le_bytes());
                done[4..12].copy_from_slice(&id.to_le_bytes());
                done[12..].copy_from_slice(&state.frame().to_le_bytes());
                state.post(COMMAND_COMPLETED, &done);
            }
        }
        LOAD_FLOWGRAPH => {
            record_unhandled_shape_unit(command);
            let mut state = state(this);
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
            if id != 0 {
                let mut done = [0u8; 16];
                done[..4].copy_from_slice(&command.to_le_bytes());
                done[4..12].copy_from_slice(&id.to_le_bytes());
                done[12..].copy_from_slice(&state.frame().to_le_bytes());
                state.post(COMMAND_COMPLETED, &done);
            }
        }
        _ => {
            if !xma_command(command, word) {
                record_unhandled_shape_unit(command);
            }
            if id != 0 {
                let mut state = state(this);
                let mut done = [0u8; 16];
                done[..4].copy_from_slice(&command.to_le_bytes());
                done[4..12].copy_from_slice(&id.to_le_bytes());
                done[12..].copy_from_slice(&state.frame().to_le_bytes());
                state.post(COMMAND_COMPLETED, &done);
            }
        }
    }
    write_notification_with(notification, wait);
    S_OK
}

extern "system" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "system" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "system" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub extern "system" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if dev::enabled() || self::lock::mode() != self::lock::Mode::Off || tuning().device_ms > 0 {
        dev::install();
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuHeapGetState),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_lock_is_off_until_asked() {
        use super::lock::{Mode, parse_mode};
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("")), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some(" off ")), Mode::Off);
        assert_eq!(parse_mode(Some("False")), Mode::Off);
        assert_eq!(parse_mode(Some("report")), Mode::Report);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some("on")), Mode::On);
        assert_eq!(parse_mode(Some("TRUE")), Mode::On);
    }

    #[test]
    fn the_coprocessor_table_has_room_after_its_last_method() {
        let bytes = size_of::<AcpMethods>();
        assert!(bytes >= (6 + 8) * 8, "{bytes} bytes of table");
        let table = std::ptr::from_ref(&ACP_METHODS).cast::<*const ()>();
        let mut seen = Vec::new();
        for index in 6..6 + 8 {
            // SAFETY: a `repr(C)` table of function pointers, of at least this many.
            let entry = unsafe { table.add(index).read() };
            assert!(!entry.is_null(), "entry {index}");
            assert!(!seen.contains(&entry), "entry {index} repeats");
            seen.push(entry);
            type Spare = extern "system" fn(*mut Acp) -> HRESULT;
            // SAFETY: a spare entry, which takes the object and returns a result.
            let spare: Spare = unsafe { std::mem::transmute(entry) };
            assert_eq!(
                spare(std::ptr::null_mut()),
                crate::modules::xasync::E_NOTIMPL
            );
        }
    }

    #[test]
    fn heap_maps_every_byte_of_a_block() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 128, 1), S_OK);
        assert!(apu != 0 && apu.is_multiple_of(128));
        let inner = ptr.cast::<u8>().wrapping_add(0x40).cast_const().cast();
        assert_eq!(ApuMapVirtualAddress(inner), apu + 0x40);
        assert!(ApuIsVirtualAddressValid(ptr, 128));
        assert_eq!(heap_unmap(apu + 4), Some(ptr.cast::<u8>().wrapping_add(4)));
        ApuFree(ptr);
        assert_eq!(ApuMapVirtualAddress(ptr), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 0x100, 6, 1), E_INVALIDARG);
    }

    /// The context arrays and the heap exist once per process: tests that
    /// allocate from them run one at a time (a concurrent allocation could
    /// take a freed range a test expects back).
    static CONTEXT_TESTS: Mutex<()> = Mutex::new(());

    #[test]
    fn heap_reuses_freed_addresses() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut a, mut b, mut c) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        let (mut apu_a, mut apu_b, mut apu_c) = (0, 0, 0);
        assert_eq!(ApuAlloc(&mut a, &mut apu_a, 0x1000, 0x1000, 1), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut apu_b, 0x1000, 0x1000, 1), S_OK);
        ApuFree(a);
        assert_eq!(ApuAlloc(&mut c, &mut apu_c, 0x800, 0x800, 1), S_OK);
        // The freed range is free again, whichever part `c` took.
        assert!(
            heap_read()
                .free
                .iter()
                .any(|(&s, &e)| s <= apu_a + 0x800 && apu_a + 0x1000 <= e)
                || apu_c == apu_a
        );
        assert_eq!(
            ApuMapApuAddress(apu_b + 8),
            b.cast::<u8>().wrapping_add(8).cast()
        );
        assert!(ApuMapApuAddress(0).is_null());
        assert_eq!(
            ApuCreateHeap(64 << 20, 0),
            0x8ACA_0001_u32 as i32,
            "too late"
        );
        ApuFree(b);
        ApuFree(c);
    }

    /// The state of each heap counts what was allocated from it. (Other
    /// tests share the heap, so the counts are lower bounds.)
    #[test]
    fn heap_state_counts_each_heap() {
        let mut ptr = std::ptr::null_mut();
        assert_eq!(ApuAlloc(&mut ptr, std::ptr::null_mut(), 100, 64, 2), S_OK);
        let mut state = ApuHeapState::default();
        assert_eq!(ApuHeapGetState(&mut state, 2), S_OK);
        assert!(state.allocations >= 1 && state.bytes_allocated >= 100, "{state:?}");
        assert_eq!(ApuHeapGetState(&mut state, 3), E_INVALIDARG);
        assert_eq!(ApuHeapGetState(std::ptr::null_mut(), 1), E_INVALIDARG);
        assert_eq!(size_of::<ApuHeapState>(), 20);
        ApuFree(ptr);
    }

    /// Two packets of three silent mono frames each: a fixed one-subframe
    /// layout, no transmitted coefficients.
    fn silent_stream() -> Vec<u8> {
        let mut data = vec![0xffu8; 2 * xma::PACKET_BYTES];
        let mut put = |at: usize, value: u32, width: usize| {
            for i in 0..width {
                let (p, bit) = (at + i, (value >> (width - 1 - i)) & 1);
                data[p / 8] = (data[p / 8] & !(0x80 >> (p % 8))) | ((bit as u8) << (7 - p % 8));
            }
        };
        for packet in 0..2 {
            let base = packet * xma::PACKET_BYTES * 8;
            put(base, 3 << 26, 32);
            for frame in 0..3 {
                let at = base + 32 + frame * 31;
                put(at, 31, 15); // length
                put(at + 15, 0b10, 2); // fixed layout, one 512-sample subframe
                put(at + 17, 0, 8 + 1 + 3 + 2); // gain, no trim, empty subframe
            }
        }
        data
    }

    /// A read block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: a stream that loops forever fills blocks 0 and 1 and the
    /// pass ends. It used to fill the ring for good, holding the voice.
    #[test]
    fn xma_read_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last, and read block 6.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 6);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 0 and 1 written (silence), 2 and 3 left for the title.
        assert_eq!((write, writable), (2, 0));
        assert!(ring[..0x200].iter().all(|&b| b == 0));
        assert!(ring[0x200..].iter().all(|&b| b == 0x55));
    }

    /// A write block past the end of the ring (6 on a ring of four) is block
    /// 2 of it: blocks 2, 3 and 0 are filled, up to the read block (1). It
    /// used to write block 6 first, past the ring's end.
    #[test]
    fn xma_write_blocks_past_the_ring_end_wrap() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x800, 0x100, 2),
            S_OK
        );
        // SAFETY: the allocation was just made: the ring (four blocks) and a guard
        // area after it, which the pass must not touch.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x800) };

        // As in `xma_contexts_decode_into_their_output_rings`, but looping
        // forever from the first frame to the last; write block 6, read block 1.
        context.set(0, 2 | 255 << 12 | 1 << 20 | 4 << 22 | 6 << 27);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(3, 32);
        context.set(4, (xma::PACKET_BYTES * 8 + 32 + 2 * 31) as u32);
        context.set(5, input_apu);
        context.set(7, output_apu);
        context.set(9, 1);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        // A pass on a thread of its own (the decoding thread runs them too),
        // so that one that never ends fails this test instead of hanging it.
        let (done, passed) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            xma().pump();
            let _ = done.send(());
        });
        let five = std::time::Duration::from_secs(5);
        let wait = || passed.recv_timeout(five).is_ok();
        let ended = wait();
        if !ended {
            // End it as a full ring would, to release the contexts below.
            context.set_field(1, 31, 1, 0);
            assert!(wait(), "the XMA pass did not end on a full ring either");
        }
        let (write, writable) = (context.field(0, 27, 5), context.field(1, 31, 1));
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x800) }.to_vec();

        submit(DISABLE_XMA, &[1]);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(ended, "the XMA pass never ended");
        // Blocks 2, 3 and 0 written (silence), 1 left for the title, and
        // nothing past the ring.
        assert_eq!((write, writable), (1, 0));
        assert!(ring[0x400..].iter().all(|&b| b == 0x55), "written past the ring");
        let block = |n: usize| &ring[n * 0x100..(n + 1) * 0x100];
        assert!([0, 2, 3].iter().all(|&n| block(n).iter().all(|&b| b == 0)));
        assert!(block(1).iter().all(|&b| b == 0x55));
    }

    #[test]
    fn xma_contexts_decode_into_their_output_rings() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 4, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let context = Context(request.arrays[4].cast::<u32>().wrapping_add(16));

        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(
            ApuAlloc(&mut output, &mut output_apu, 0x400, 0x100, 2),
            S_OK
        );
        // SAFETY: the ring was just allocated.
        unsafe { output.cast::<u8>().write_bytes(0x55, 0x400) };

        // As the title sets one up: two packets, input 0 valid, a ring of
        // four blocks, writable, 48 kHz mono, reading from the first frame.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(7, output_apu);

        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x1000, 0x1000), S_OK);
        let submit = |command: u32, words: &[u32]| {
            assert_eq!(
                (m.submit)(acp, command, 0xf1, u32::MAX, words.as_ptr().cast(), 0),
                S_OK
            );
        };
        submit(ENABLE_XMA, &[1]);
        xma().pump();
        // Full: all four blocks written (silence), the write block wrapped
        // onto the read block, and the ring no longer writable.
        assert_eq!(context.field(0, 27, 5), 0);
        assert_eq!(context.field(1, 31, 1), 0);
        // SAFETY: the ring.
        let ring = unsafe { std::slice::from_raw_parts(output.cast::<u8>(), 0x400) };
        assert!(ring.iter().all(|&b| b == 0));

        // Read four blocks at a time until the input has run out, the dry
        // hold has elapsed so the flushed tail goes out, and the ring keeps room.
        for _ in 0..20 {
            submit(ADVANCE_XMA_READ, &[1, 4]);
            if let Some(v) = lock(&xma().slots[1].voice).as_mut()
                && v.dry_since.is_some()
            {
                v.dry_since = Instant::now().checked_sub(Duration::from_secs(2));
            }
            xma().pump();
            let ended = lock(&xma().slots[1].voice).as_ref().is_some_and(|v| v.ended);
            if ended && context.field(2, 31, 1) == 1 && context.field(1, 31, 1) == 1 {
                break;
            }
        }
        // Six frames and the flushed tail: 3,328 samples, 26 blocks.
        let produced = |x: &Xma| lock(&x.slots[1].voice).as_ref().map(|v| v.trace.produced);
        assert_eq!(produced(&xma()), Some(26 * SAMPLES_PER_BLOCK));
        assert_eq!(context.field(0, 20, 2), 0, "input used up");
        assert_eq!(context.field(2, 26, 5), INPUT_INVALID);

        // A count near `u32::MAX` wraps the read block like any other
        // (3 + 0xffff_ffff blocks on a ring of four is block 2); the sum
        // used to overflow.
        context.set_field(9, 0, 5, 3);
        submit(ADVANCE_XMA_READ, &[1, u32::MAX]);
        assert_eq!(context.field(9, 0, 5), 2);

        submit(DISABLE_XMA, &[1]);
        assert_eq!(produced(&xma()), None);
        (m.release)(acp);
        ApuFree(input);
        ApuFree(output);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    /// A context with an overlap buffer keeps its carry there when its
    /// input runs out, instead of flushing it; the next context of the voice
    /// goes on from it, once.
    #[test]
    fn consecutive_contexts_go_on_through_the_overlap_buffer() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };
        let (mut overlap, mut overlap_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut overlap, &mut overlap_apu, 0x800, 0x100, 1), S_OK);

        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, input 0 valid, 48 kHz mono, an overlap buffer.
        context.set(0, 2 | 1 << 20 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(2, 32);
        context.set(5, input_apu);
        context.set(8, overlap_apu);
        let mut voice = Voice {
            decoder: None,
            spare_decoder: None,
            ring_cache: None,
            input_cache: [None, None],
            pcm: VecDeque::new(),
            frame: Vec::new(),
            raw: Vec::new(),
            frame_cursor: xma::PacketCursor::default(),
            skip: 0,
            ended: false,
            dry_since: None,
            head: None,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        for _ in 0..32 {
            let mut ctx = DecoderContext::new(context, &ring);
            if !decode(&mut ctx, &mut voice) || voice.ended {
                break;
            }
        }
        assert!(voice.ended);
        // Six frames, and no tail: it went to the buffer.
        assert_eq!(voice.pcm.len(), 6 * xma::FRAME_SAMPLES);
        // SAFETY: the buffer just allocated.
        let kept = unsafe { std::slice::from_raw_parts(overlap.cast::<u8>(), CARRY_MARK_BYTES) };
        assert_eq!((&kept[..4], kept[4]), (&CARRY_TAG[..], 1));

        // The next context, given the same buffer, goes on from it; once.
        let mut next = [0u32; 16];
        let following = Context(next.as_mut_ptr());
        following.set(1, 3 << 27);
        following.set(8, overlap_apu);
        let follow_words = following.snapshot(&lock(&ring));
        assert!(resume_carry(follow_words, 1, follow_words.rate(), &mut None).is_some());
        assert!(resume_carry(follow_words, 1, follow_words.rate(), &mut None).is_none(), "gone on from once");
        // A context of other channels does not take it.
        assert!(save_carry(context.snapshot(&lock(&ring)), voice.decoder.as_ref().unwrap()));
        assert!(resume_carry(follow_words, 2, 48_000, &mut None).is_none());

        // Copying the 16-byte marker to another overlap buffer preserves the carry.
        let (mut copy, mut copy_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut copy, &mut copy_apu, 0x100, 0x80, 2), S_OK);
        // SAFETY: both buffers are at least 0x100 bytes.
        unsafe { std::ptr::copy_nonoverlapping(overlap.cast::<u8>(), copy.cast::<u8>(), 0x100) };
        following.set(8, copy_apu);
        let copy_words = following.snapshot(&lock(&ring));
        assert!(resume_carry(copy_words, 1, copy_words.rate(), &mut None).is_some(), "went on from the copy");
        ApuFree(input);
        ApuFree(overlap);
        ApuFree(copy);
    }

    fn overlap_words(apu: u32) -> ContextWords {
        let mut words = [0u32; 16];
        words[1] = 3 << 27;
        words[8] = apu;
        let ring = Mutex::new(Taken::default());
        Context(words.as_mut_ptr()).snapshot(&lock(&ring))
    }

    #[test]
    fn the_oldest_carry_is_dropped_and_its_marker_fails_closed() {
        let _serial = lock(&CONTEXT_TESTS);
        let decoder = xma::Decoder::new(1, 48_000);
        let (mut a, mut a_apu) = (std::ptr::null_mut(), 0);
        let (mut b, mut b_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut a, &mut a_apu, 0x100, 0x80, 2), S_OK);
        assert_eq!(ApuAlloc(&mut b, &mut b_apu, 0x100, 0x80, 2), S_OK);
        lock(&CARRIES).kept.clear();
        let (ctx_a, ctx_b) = (overlap_words(a_apu), overlap_words(b_apu));

        assert!(save_carry(ctx_a, &decoder));
        for _ in 0..CARRIES_KEPT {
            // SAFETY: the buffer just allocated.
            unsafe { b.cast::<u8>().write_bytes(0, CARRY_MARK_BYTES) };
            assert!(save_carry(ctx_b, &decoder));
        }
        assert_eq!(lock(&CARRIES).kept.len(), CARRIES_KEPT);

        let kept_before = lock(&CARRIES).kept.len();
        assert!(resume_carry(ctx_a, 1, 48_000, &mut None).is_none(), "evicted");
        // SAFETY: the buffer just allocated.
        let tag = unsafe { std::slice::from_raw_parts(a.cast::<u8>(), 4) };
        assert_eq!(tag, [0; 4], "stale marker cleared");
        assert_eq!(lock(&CARRIES).kept.len(), kept_before, "no other carry removed");
        assert!(resume_carry(ctx_b, 1, 48_000, &mut None).is_some());
        assert!(resume_carry(ctx_b, 1, 48_000, &mut None).is_none());
        lock(&CARRIES).kept.clear();
        ApuFree(a);
        ApuFree(b);
    }

    #[test]
    fn releasing_the_contexts_drops_the_carries() {
        let _serial = lock(&CONTEXT_TESTS);
        let mut request = ShapeContexts {
            counts: [0, 0, 0, 0, 1, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let (mut buffer, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut buffer, &mut apu, 0x100, 0x80, 2), S_OK);
        let ctx = overlap_words(apu);
        assert!(save_carry(ctx, &xma::Decoder::new(1, 48_000)));
        assert!(!lock(&CARRIES).kept.is_empty());

        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
        assert!(lock(&CARRIES).kept.is_empty());
        assert!(resume_carry(ctx, 1, 48_000, &mut None).is_none());
        ApuFree(buffer);
    }

    /// A loop over the first two frames, which ends after the second
    /// frame's second subframe and starts two subframes into the first.
    /// Each end of the loop is cut in its own frame.
    #[test]
    fn a_loop_skips_subframes_of_its_first_frame() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut input, mut input_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut input, &mut input_apu, 0x1000, 0x800, 1), S_OK);
        let stream = silent_stream();
        // SAFETY: two packets were allocated.
        unsafe { std::ptr::copy_nonoverlapping(stream.as_ptr(), input.cast(), stream.len()) };

        // Frames start at bits 32, 63 and 94 of each packet.
        let (first, second, third) = (32, 63, 94);
        let (end_subframe, skip_subframes) = (1, 2);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        // Two packets, one loop, input 0 valid; 48 kHz mono.
        context.set(0, 2 | 1 << 12 | 1 << 20 | 4 << 22);
        context.set(
            1,
            1 << 31 | 3 << 27 | end_subframe << 12 | skip_subframes << 17,
        );
        context.set(2, first);
        context.set(3, first);
        context.set(4, second);
        context.set(5, input_apu);
        let mut voice = Voice {
            decoder: None,
            spare_decoder: None,
            ring_cache: None,
            input_cache: [None, None],
            pcm: VecDeque::new(),
            frame: Vec::new(),
            raw: Vec::new(),
            frame_cursor: xma::PacketCursor::default(),
            skip: 0,
            ended: false,
            dry_since: None,
            head: None,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        };
        let ring = Mutex::new(Taken::default());
        let mut step = |expect_next: u32| {
            let before = voice.pcm.len();
            let mut ctx = DecoderContext::new(context, &ring);
            assert!(decode(&mut ctx, &mut voice));
            assert_eq!(context.field(2, 0, 26), expect_next);
            voice.pcm.len() - before
        };
        let subframe = xma::SUBFRAME_SAMPLES;
        // Before the loop: the first frame whole.
        assert_eq!(step(second), 4 * subframe);
        // The loop's last frame: its first two subframes, then back.
        assert_eq!(step(first), 2 * subframe, "the loop's last frame");
        assert_eq!(context.field(0, 12, 8), 0, "one loop, taken");
        // The loop's first frame again: without its first two subframes.
        assert_eq!(step(second), 2 * subframe, "the loop's first frame");
        // No loops left: both frames whole, and on to the third.
        assert_eq!(step(third), 4 * subframe);
        ApuFree(input);
    }

    #[test]
    fn full_message_queues_count_drops() {
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 16, 2), S_OK);
        let mask = COMMAND_COMPLETED;
        assert_eq!(
            (m.submit)(
                acp,
                REGISTER_MESSAGES,
                0,
                u32::MAX,
                (&raw const mask).cast(),
                0
            ),
            S_OK
        );
        for id in 1..=4 {
            assert_eq!((m.submit)(acp, 12, id, u32::MAX, std::ptr::null(), 0), S_OK);
        }
        assert_eq!((m.message_count)(acp), 2);
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message) && (m.pop_message)(acp, &mut message));
        assert_eq!((m.submit)(acp, 12, 5, u32::MAX, std::ptr::null(), 0), S_OK);
        assert!((m.pop_message)(acp, &mut message));
        let dropped = message.dropped;
        assert_eq!(dropped, 2);
        (m.release)(acp);
    }

    #[test]
    fn startup_as_fmod_does_it() {
        let _serial = lock(&CONTEXT_TESTS);
        // Context arrays: rate conversion, DMA and XMA.
        let mut request = ShapeContexts {
            counts: [0x200, 0, 0, 0x400, 0x200, 0],
            arrays: [std::ptr::null_mut(); 6],
            apu: [0; 6],
        };
        assert_eq!(size_of::<ShapeContexts>(), 0x60);
        assert_eq!(AcpHalAllocateShapeContexts(&mut request), S_OK);
        let arrays = request.arrays;
        assert!(!arrays[0].is_null() && !arrays[3].is_null() && !arrays[4].is_null());
        assert!(arrays[1].is_null());
        // SAFETY: 0x200 rate-conversion contexts of 32 bytes were allocated.
        unsafe { arrays[0].cast::<u8>().write_bytes(0, 0x200 << 5) };

        // Connect, register every message but frame starts, then wait for
        // the registration to be acknowledged.
        let mut acp = std::ptr::null_mut();
        assert_eq!(AcpHalCreate(&mut acp), S_OK);
        // SAFETY: just created.
        let m = unsafe { (*acp).vtable };
        assert_eq!((m.connect)(acp, 0x804, 0x804), S_OK);
        let mask = 0xfe_u32;
        let data = (&raw const mask).cast();
        assert_eq!(
            (m.submit)(acp, REGISTER_MESSAGES, 1, u32::MAX, data, 0),
            S_OK
        );
        let mut message = Message {
            kind: 0,
            dropped: 0,
            usec: 0,
            data: [0; 16],
        };
        assert!((m.pop_message)(acp, &mut message));
        let (kind, dropped) = (message.kind, message.dropped);
        assert_eq!((kind, dropped), (COMMAND_COMPLETED, 0));
        assert_eq!(
            u64::from_le_bytes(message.data[4..12].try_into().unwrap()),
            1
        );
        assert!(!(m.pop_message)(acp, &mut message));
        assert_eq!((m.disconnect)(acp), S_OK);
        assert_eq!((m.message_count)(acp), 1, "disconnected");
        (m.release)(acp);
        assert_eq!(AcpHalReleaseShapeContexts(), S_OK);
    }

    #[test]
    fn switch_values_parse_and_clamp() {
        assert_eq!(parse_ms(None, 60, 500), 60);
        assert_eq!(parse_ms(Some(" 80 "), 60, 500), 80);
        assert_eq!(parse_ms(Some("0"), 60, 500), 0);
        assert_eq!(parse_ms(Some("9000"), 60, 500), 500);
        assert_eq!(parse_ms(Some("lots"), 60, 500), 60);
    }

    #[test]
    fn xma_decoder_defaults_to_normal_unless_audio_priority_is_critical() {
        assert_eq!(xma_decoder_priority(AudioPriority::AboveNormal), AudioPriority::Normal);
        assert_eq!(xma_decoder_priority(AudioPriority::Normal), AudioPriority::Normal);
        assert_eq!(xma_decoder_priority(AudioPriority::Critical), AudioPriority::Critical);
    }

    fn test_voice(samples: usize) -> Voice {
        Voice {
            decoder: None,
            spare_decoder: None,
            ring_cache: None,
            input_cache: [None, None],
            pcm: (1..=samples as i16).collect(),
            frame: Vec::new(),
            raw: Vec::new(),
            frame_cursor: xma::PacketCursor::default(),
            skip: 0,
            ended: false,
            dry_since: None,
            head: None,
            trace: Trace {
                since: Instant::now(),
                produced: 0,
                frames: 0,
                bad_frames: 0,
                peak: 0,
                ended_ms: None,
            },
        }
    }

    #[test]
    fn decoded_ahead_refills_the_ring_in_whole_blocks() {
        let _serial = lock(&CONTEXT_TESTS);
        let (mut output, mut output_apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut output, &mut output_apu, 4 * BLOCK_BYTES as u32, 0x100, 2), S_OK);
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(0, 6 << 27 | 4 << 22);
        context.set(1, 1 << 31 | 3 << 27);
        context.set(7, output_apu);
        context.set(9, 2);
        let mut voice = test_voice(4 * SAMPLES_PER_BLOCK + 50);
        let ring = Mutex::new(Taken::default());
        let mut blocks = 0;
        while let Some(write) = fill_block(0, context.snapshot(&lock(&ring)), &mut voice) {
            publish(context, write);
            blocks += 1;
        }
        assert_eq!(blocks, 4, "the ring filled");
        assert_eq!((context.field(0, 27, 5), context.field(1, 31, 1)), (2, 0), "full: not writable");
        // SAFETY: the ring's first sample, of block 2: the voice's first.
        assert_eq!(unsafe { output.cast::<u8>().add(2 * BLOCK_BYTES).cast::<i16>().read() }, 1);
        context.set_field(9, 0, 5, 0);
        context.set_field(1, 31, 1, 1);
        assert_eq!(fill_block(0, context.snapshot(&lock(&ring)), &mut voice), None);
        voice.ended = true;
        let write = fill_block(0, context.snapshot(&lock(&ring)), &mut voice).expect("the padded tail");
        publish(context, write);
        assert_eq!((write, context.field(1, 31, 1), voice.pcm.len()), (3, 1, 0));
        ApuFree(output);
    }

    #[test]
    fn a_dry_voice_is_held_then_ends_then_resumes() {
        assert!(tuning().hold_ms > 0 && tuning().refill, "defaults");
        let mut words = [0u32; 16];
        let context = Context(words.as_mut_ptr());
        context.set(1, 3 << 27);
        let ring = Mutex::new(Taken::default());
        let mut voice = test_voice(0);
        assert!(!decode(&mut DecoderContext::new(context, &ring), &mut voice));
        assert!(!voice.ended && voice.dry_since.is_some(), "held");
        assert_eq!((context.field(2, 26, 5), context.field(2, 31, 1)), (INPUT_INVALID, 1));
        voice.dry_since = Instant::now().checked_sub(Duration::from_secs(2));
        assert!(!decode(&mut DecoderContext::new(context, &ring), &mut voice));
        assert!(voice.ended && voice.dry_since.is_none(), "ended past the hold");
        context.set_field(0, 20, 1, 1);
        assert!(decode(&mut DecoderContext::new(context, &ring), &mut voice));
        assert!(!voice.ended);
        assert_eq!((context.field(2, 26, 5), context.field(2, 31, 1)), (0, 0));
    }

    #[test]
    fn step_output_address_and_write_notification_bounds_and_slice_retention() {
        assert_eq!(step_output_address(0x1_0000, 0), Some(0x1_0000));
        assert_eq!(step_output_address(0xFFFF_FE00, 2), None);
        assert_eq!(step_output_address(0xFFFF_FF00, 1), None);

        let (mut ptr, mut apu) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr, &mut apu, 10, 16, 1), S_OK);
        assert!(!write_notification(0));
        assert!(!write_notification(apu + 1));
        assert!(!write_notification(apu + 8));
        assert!(write_notification(apu + 4));
        ApuFree(ptr);
        assert!(!write_notification(apu + 4));

        let (mut ptr2, mut apu2) = (std::ptr::null_mut(), 0);
        assert_eq!(ApuAlloc(&mut ptr2, &mut apu2, 512, 16, 1), S_OK);
        let slice = heap_slice(apu2, BLOCK_BYTES).expect("live slice inside block");
        let weak = Arc::downgrade(&slice._backing);
        ApuFree(ptr2);
        assert_eq!(ApuMapVirtualAddress(ptr2), 0);
        assert!(weak.upgrade().is_some());
        let payload = [0x5Au8; BLOCK_BYTES];
        slice.write_at(0, &payload);
        assert_eq!(slice.as_bytes(), &payload);
        drop(slice);
        assert!(weak.upgrade().is_none());
    }

    fn put_bits(data: &mut [u8], at: usize, n: u32, value: u32) {
        for i in 0..n as usize {
            let bit = (value >> (n as usize - 1 - i)) & 1;
            let pos = at + i;
            data[pos / 8] = (data[pos / 8] & !(0x80 >> (pos % 8))) | ((bit as u8) << (7 - pos % 8));
        }
    }

    #[test]
    fn smt_switches_and_ring_bounds_parse_cleanly() {
        assert!(default_on_value(None));
        assert!(default_on_value(Some("")));
        assert!(default_on_value(Some("1")));
        assert!(!default_on_value(Some("0")));
        assert!(!default_on_value(Some(" OFF ")));
        assert!(!default_on_value(Some("false")));
        assert!(!default_on_value(Some("no")));
        assert_eq!(ring_bounds_value(None), RingBounds::Count);
        assert_eq!(ring_bounds_value(Some(" ")), RingBounds::Count);
        assert_eq!(ring_bounds_value(Some("0")), RingBounds::Off);
        assert_eq!(ring_bounds_value(Some("no")), RingBounds::Off);
        assert_eq!(ring_bounds_value(Some("1")), RingBounds::Refuse);
    }

    #[test]
    fn atomic_set_field_keeps_concurrent_title_writes() {
        let words: &'static mut [u32; 16] = Box::leak(Box::new([0; 16]));
        let at = words.as_mut_ptr() as usize;
        let context = Context(words.as_mut_ptr());
        let flips = 20_000u32;
        for _ in 0..3 {
            let start = Arc::new(std::sync::Barrier::new(2));
            let title = {
                let start = Arc::clone(&start);
                std::thread::spawn(move || {
                    let cell = unsafe { AtomicU32::from_ptr(at as *mut u32) };
                    start.wait();
                    for _ in 0..flips {
                        cell.fetch_xor(1 << 20, Ordering::AcqRel);
                    }
                })
            };
            start.wait();
            for i in 0..flips {
                context.set_field_with(0, 27, 5, i % 32, true);
            }
            title.join().unwrap();
            assert_eq!(context.field(0, 20, 1), 0);
            assert_eq!(context.field(0, 27, 5), (flips - 1) % 32);
        }
    }

    #[test]
    fn finish_input_clears_offset_before_switching_to_waiting_input() {
        let mut live_words = [0u32; 16];
        live_words[0] = 0b11 << 20;
        live_words[2] = 1234;
        let ring = Mutex::new(Taken { blocks: 0, takes: 0, partial_takes: 0 });
        let mut ctx = DecoderContext::new(Context(live_words.as_mut_ptr()), &ring);
        ctx.finish_input(0);
        assert_eq!(ctx.live.field(2, 0, 26), 0);
        assert_eq!(ctx.live.field(0, 20, 2), 0b10);
        assert_eq!(ctx.live.field(4, 31, 1), 1);

        // Simulate the other input already empty: current remains 1 until refilled.
        ctx.finish_input(1);
        assert_eq!(ctx.live.field(0, 20, 2), 0);
        assert_eq!(ctx.live.field(4, 31, 1), 1);

        // Simulate a stale snapshot where `other` (0) becomes valid live before finish_input runs.
        ctx.live.set_field(0, 20, 1, 1);
        ctx.live.set_field(0, 21, 1, 1);
        ctx.finish_input(1);
        assert_eq!(ctx.live.field(0, 20, 2), 0b01);
        assert_eq!(ctx.live.field(4, 31, 1), 0);
    }

    #[test]
    fn frame_pin_extent_and_notification_wait_and_ring_bounds() {
        let _serial = lock(&CONTEXT_TESTS);
        let (ptr, apu) = heap_alloc(2 * xma::PACKET_BYTES, 16, false).unwrap();
        let data = unsafe { std::slice::from_raw_parts_mut(ptr, 2 * xma::PACKET_BYTES) };
        put_bits(data, 0, 32, (1 << 26) | (100 << 11));
        let at = 32 + 100;
        put_bits(data, at, 15, 200);
        let input = heap_slice(apu, 2 * xma::PACKET_BYTES).unwrap();
        let pin = FramePin::frame(&input, at, true);
        let end = (at + 200).div_ceil(8) + 4;
        assert_eq!(pin.range, Some(ptr as usize..ptr as usize + end));
        {
            let pins = lock(&FRAME_PINS);
            assert!(pins_overlap(&pins, ptr as usize + 20, 4));
            assert!(!pins_overlap(&pins, ptr as usize + 1024, 4));
        }
        // Outside pinned range -> immediate write without waiting.
        assert!(!wait_for_frame_copies(apu + 1024, NOTIFY_WAIT));
        assert!(notify(apu + 1024, true));
        assert_eq!(unsafe { ptr.add(1024).cast::<u32>().read() }, 1);
        // Inside pinned range -> waits at least NOTIFY_WAIT then writes anyway.
        let expired = NOTIFY_WAIT_EXPIRED.load(Ordering::Relaxed);
        let t0 = Instant::now();
        assert!(notify(apu + 8, true));
        assert!(t0.elapsed() >= NOTIFY_WAIT);
        assert_eq!(unsafe { ptr.add(8).cast::<u32>().read() }, 1);
        assert!(NOTIFY_WAIT_EXPIRED.load(Ordering::Relaxed) > expired);
        drop(pin);
        drop(input);
        heap_free(ptr);

        // Ring bounds: Count writes, Refuse drops, Off skips check.
        let (ring, ring_apu) = heap_alloc(BLOCK_BYTES, 256, false).unwrap();
        let counted = RING_OUTSIDE.load(Ordering::Relaxed);
        assert!(ring_block_fallback(3, ring_apu, 2, 0, RingBounds::Count).is_some());
        assert!(RING_OUTSIDE.load(Ordering::Relaxed) > counted);
        assert!(ring_block_fallback(3, ring_apu, 2, 0, RingBounds::Refuse).is_none());
        let counted2 = RING_OUTSIDE.load(Ordering::Relaxed);
        assert!(ring_block_fallback(3, ring_apu, 2, 0, RingBounds::Off).is_some());
        assert_eq!(RING_OUTSIDE.load(Ordering::Relaxed), counted2);
        heap_free(ring);
    }

    #[test]
    fn xma_pending_transitions_do_not_block_while_voice_lock_is_held() {
        let mut words = [0_u32; 32];
        let xma = Xma {
            array: words.as_mut_ptr() as usize,
            slots: vec![Slot::new(), Slot::new()],
            active_mask: vec![AtomicU64::new(0)],
        };
        let context = xma.context(0).unwrap();
        let slot = &xma.slots[0];
        std::thread::scope(|scope| {
            let mut held = slot.voice.lock().unwrap();
            for (enable, want_some) in [(true, true), (false, false)] {
                let (tx, rx) = std::sync::mpsc::channel();
                let xma_ref = &xma;
                scope.spawn(move || {
                    if enable {
                        xma_ref.enable_as(0, true, false);
                    } else {
                        xma_ref.disable_as(0, true);
                    }
                    tx.send(()).unwrap();
                });
                rx.recv_timeout(Duration::from_secs(5)).expect("deferred transition blocked");
                assert_eq!(held.is_some(), !want_some);
                let (retired, _) = xma.settle_pending(0, context, slot, &mut held);
                if let Some((v, t, w)) = retired {
                    finish_disable(0, v, t, w);
                }
                assert_eq!(held.is_some(), want_some);
                assert_eq!(xma.active_mask[0].load(Ordering::Acquire) & 1 != 0, want_some);
            }
        });
        // Uncontended deferred transitions apply immediately.
        xma.enable_as(0, true, false);
        assert!(slot.voice.lock().unwrap().is_some());
        xma.disable_as(0, true);
        assert!(slot.voice.lock().unwrap().is_none());

        // Non-deferred enable blocks until the holder releases `slot.voice`.
        let slot1 = &xma.slots[1];
        std::thread::scope(|scope| {
            let held = slot1.voice.lock().unwrap();
            let (tx, rx) = std::sync::mpsc::channel();
            let xma_ref = &xma;
            scope.spawn(move || {
                xma_ref.enable_as(1, false, false);
                tx.send(()).unwrap();
            });
            assert!(rx.recv_timeout(Duration::from_millis(80)).is_err());
            drop(held);
            rx.recv_timeout(Duration::from_secs(5)).expect("blocking enable did not complete");
        });
        assert!(slot1.voice.lock().unwrap().is_some());
        xma.disable_as(1, false);
    }

    #[test]
    fn mmcss_failure_hint_only_when_registration_failed() {
        assert!(mmcss_failure_hint(true, false).is_some_and(|h| h.contains("Get-Service MMCSS")));
        assert!(mmcss_failure_hint(true, true).is_none());
        assert!(mmcss_failure_hint(false, false).is_none());
    }

    #[test]
    fn xma_decoder_schedule_avoids_below_normal_starvation_on_narrow_non_hybrid_cpus() {
        // GH #78: 4C/8T and 6C/12T non-hybrid CPUs (e.g. i7-8700K) stay at NORMAL so
        // heavy render/streaming frames cannot starve XMA2 audio below 25 FPS.
        assert_eq!(xma_decoder_schedule(AudioPriority::AboveNormal, 8, false), XmaDecoderSchedule::Normal);
        assert_eq!(xma_decoder_schedule(AudioPriority::AboveNormal, 12, false), XmaDecoderSchedule::Normal);
        assert_eq!(xma_decoder_schedule(AudioPriority::Normal, 12, false), XmaDecoderSchedule::Normal);

        // Wide (>12T) non-hybrid (e.g. 8C/16T Zen 4) and hybrid P+E CPUs (e.g. i7-14650HX)
        // preserve Wave B.4 BELOW_NORMAL + E-core/bulk placement.
        assert_eq!(
            xma_decoder_schedule(AudioPriority::AboveNormal, 16, false),
            XmaDecoderSchedule::BelowNormalBulk
        );
        assert_eq!(
            xma_decoder_schedule(AudioPriority::AboveNormal, 12, true),
            XmaDecoderSchedule::BelowNormalBulk
        );
        assert_eq!(
            xma_decoder_schedule(AudioPriority::AboveNormal, 24, true),
            XmaDecoderSchedule::BelowNormalBulk
        );

        // Explicit Critical (Steadier Sound / LARP_AUDIO_PRIORITY=critical) wins on all topologies.
        assert_eq!(xma_decoder_schedule(AudioPriority::Critical, 12, false), XmaDecoderSchedule::Critical);
        assert_eq!(xma_decoder_schedule(AudioPriority::Critical, 16, false), XmaDecoderSchedule::Critical);
        assert_eq!(xma_decoder_schedule(AudioPriority::Critical, 24, true), XmaDecoderSchedule::Critical);
    }
}

/// Sizes and offsets as the console lays them out.
#[cfg(test)]
mod abi {
    use super::*;

    #[test]
    fn layouts_match_the_console() {
        assert_layout!(ShapeContexts, 96, { counts: 0, arrays: 24, apu: 72 });
        assert_layout!(Message, 28, { kind: 0, dropped: 4, usec: 8, data: 12 });
    }

    #[test]
    fn unhandled_shape_unit_audit_counts_unknown_opcodes() {
        let before = shape_unhandled_units();
        record_unhandled_shape_unit(63);
        record_unhandled_shape_unit(63);
        assert_eq!(shape_unhandled_units(), before + 2);
    }
}
