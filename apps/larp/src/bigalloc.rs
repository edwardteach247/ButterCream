//! Process allocator fast paths (ported from ReVIctory `bigalloc.rs`, adapted
//! for ButterCreme):
//!
//! - Small and medium blocks (`< 1 MiB`) go to `mimalloc` (`LARP_MIMALLOC`,
//!   on by default; `=0` uses `std::alloc::System`), avoiding cross-thread
//!   contention on `RtlAllocateHeap`'s heap lock.
//! - Big blocks (`>= 1 MiB`) go straight to `VirtualAlloc` with a bounded
//!   size-class reuse cache (`LARP_BIG_DIRECT`, on; `LARP_BIG_KEEP`, on;
//!   `<= 256 MiB` total, `<= 64 MiB` max block) to eliminate `VirtualAlloc`/
//!   `VirtualFree` address-space lock contention with the page copier.

use std::alloc::{GlobalAlloc, Layout, System};

#[cfg(all(windows, feature = "mimalloc"))]
use mimalloc::MiMalloc;

pub(crate) const BIG: usize = 1 << 20;
const GRANULE: usize = 64 << 10;

/// Bit 0: decided; bit 1: big blocks direct (`LARP_BIG_DIRECT`);
/// bit 2: keep big blocks (`LARP_BIG_KEEP`); bit 3: `mimalloc` (`LARP_MIMALLOC`).
static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline(always)]
fn state() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let state = ON.load(Relaxed);
    if state & 1 != 0 {
        return state;
    }
    init_state()
}

#[cfg(all(windows, feature = "mimalloc"))]
mod mi_tune {
    use std::ffi::{c_int, c_long};
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;

    // `mi_option_e` indices from `libmimalloc-sys` v2 (`mimalloc.h`):
    const MI_OPTION_ARENA_EAGER_COMMIT: c_int = 4;
    const MI_OPTION_PURGE_DELAY: c_int = 15;
    const DEFAULT_PURGE_DELAY_MS: c_long = 2_000;

    unsafe extern "C" {
        fn mi_option_set(option: c_int, value: c_long);
    }

    /// Reads an optional signed integer env var without heap allocation
    /// (safe during `GlobalAlloc` initialization).
    fn env_long(name: &str) -> Option<c_long> {
        let mut wide = [0u16; 64];
        for (to, from) in wide.iter_mut().take(63).zip(name.encode_utf16()) {
            *to = from;
        }
        let mut buf = [0u16; 32];
        // SAFETY: NUL-terminated name and valid stack buffer.
        let n = unsafe { GetEnvironmentVariableW(wide.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 || n >= buf.len() {
            return None;
        }
        let mut i = 0;
        while i < n && (buf[i] == u16::from(b' ') || buf[i] == u16::from(b'\t')) {
            i += 1;
        }
        if i >= n {
            return None;
        }
        let neg = if buf[i] == u16::from(b'-') {
            i += 1;
            true
        } else {
            false
        };
        if i >= n {
            return None;
        }
        let mut val: i64 = 0;
        let mut digits = 0usize;
        while i < n {
            let c = buf[i];
            if c >= u16::from(b'0') && c <= u16::from(b'9') {
                val = val.saturating_mul(10).saturating_add(i64::from(c - u16::from(b'0')));
                digits += 1;
                i += 1;
            } else {
                break;
            }
        }
        if digits == 0 {
            return None;
        }
        let signed = if neg { -val } else { val };
        Some(signed.clamp(c_long::MIN as i64, c_long::MAX as i64) as c_long)
    }

    /// Tunes `mimalloc` before first allocation: extend purge delay from 10 ms to
    /// 2 s (`LARP_MIMALLOC_PURGE_MS` overrides) so freed pages are not decommitted
    /// mid-frame while still releasing idle arenas quickly (keeping Peak Private RAM
    /// tight), and set `mi_option_arena_eager_commit = 0` so unused arenas do not
    /// pre-commit gigabytes of Private Commit.
    pub(super) fn configure() {
        let purge_ms = env_long("LARP_MIMALLOC_PURGE_MS").unwrap_or(DEFAULT_PURGE_DELAY_MS);
        let eager_commit = env_long("LARP_MIMALLOC_EAGER_COMMIT").unwrap_or(0);
        // SAFETY: `mi_option_set` writes static option slots with no allocation or locks.
        unsafe {
            mi_option_set(MI_OPTION_PURGE_DELAY, purge_ms);
            mi_option_set(MI_OPTION_ARENA_EAGER_COMMIT, eager_commit);
        }
    }
}

#[cold]
#[inline(never)]
fn init_state() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let mut decided = 1;
    if !switched_off("LARP_BIG_DIRECT") {
        decided |= 2;
        if !switched_off("LARP_BIG_KEEP") {
            decided |= 4;
        }
    }
    if !switched_off("LARP_MIMALLOC") {
        decided |= 8;
    }
    if ON.compare_exchange(0, decided, Relaxed, Relaxed).is_ok() && (decided & 8) != 0 {
        #[cfg(all(windows, feature = "mimalloc"))]
        mi_tune::configure();
    }
    ON.load(Relaxed)
}

#[inline(always)]
fn on() -> bool {
    state() & 2 != 0
}

#[cfg(all(windows, feature = "mimalloc"))]
#[inline(always)]
fn use_mimalloc() -> bool {
    state() & 8 != 0
}

#[inline(always)]
fn keeping() -> bool {
    state() & 4 != 0
}

/// `name=0` in the environment, read without allocating.
#[cfg(windows)]
fn switched_off(name: &str) -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut wide = [0u16; 64];
    for (to, from) in wide.iter_mut().take(63).zip(name.encode_utf16()) {
        *to = from;
    }
    let mut value = [0u16; 8];
    // SAFETY: NUL-terminated name and valid stack buffer.
    let n = unsafe { GetEnvironmentVariableW(wide.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
    n == 1 && value[0] == u16::from(b'0')
}

#[cfg(not(windows))]
fn switched_off(_: &str) -> bool {
    true
}

fn class(size: usize) -> usize {
    let top = usize::BITS - 1 - size.leading_zeros();
    let step = (1usize << top) / 4;
    size.div_ceil(step) * step
}

/// Wave C.3: Raised `KEPT_BYTES` 64 MiB -> 256 MiB and sharded across 8
/// cache-line-aligned size-class pools (`32 MiB` / `32` slots per shard) to
/// eliminate single-mutex contention and `VirtualAlloc`/`VirtualFree` churn
/// on concurrent large streaming/staging allocations.
const KEPT_SHARDS: usize = 8;
const KEPT_SHARD_BYTES: usize = 32 << 20; // 8 * 32 MiB = 256 MiB total
const KEPT_LARGEST: usize = 32 << 20;
const KEPT_SHARD_PLACES: usize = 32; // 8 * 32 = 256 total cached blocks

struct Kept {
    blocks: [(usize, usize); KEPT_SHARD_PLACES],
    bytes: usize,
}

#[repr(align(64))]
struct KeptShard(std::sync::Mutex<Kept>);

static KEPT: [KeptShard; KEPT_SHARDS] = [const {
    KeptShard(std::sync::Mutex::new(Kept {
        blocks: [(0, 0); KEPT_SHARD_PLACES],
        bytes: 0,
    }))
}; KEPT_SHARDS];

#[inline(always)]
fn kept_shard_index(size: usize) -> usize {
    let bucket = (usize::BITS - 1 - size.leading_zeros()) as usize;
    (bucket ^ (size >> 18)) & (KEPT_SHARDS - 1)
}

fn kept(size: usize) -> std::sync::MutexGuard<'static, Kept> {
    KEPT[kept_shard_index(size)]
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn take_kept(size: usize) -> Option<*mut u8> {
    let mut kept = kept(size);
    let place = kept.blocks.iter().position(|&(at, s)| at != 0 && s == size)?;
    let (at, _) = std::mem::take(&mut kept.blocks[place]);
    kept.bytes -= size;
    Some(at as *mut u8)
}

fn keep(at: *mut u8, size: usize) -> bool {
    if size > KEPT_LARGEST {
        return false;
    }
    let mut kept = kept(size);
    if kept.bytes + size > KEPT_SHARD_BYTES {
        return false;
    }
    let Some(place) = kept.blocks.iter().position(|&(at, _)| at == 0) else {
        return false;
    };
    kept.blocks[place] = (at as usize, size);
    kept.bytes += size;
    true
}

fn make(size: usize, zeroed: bool) -> *mut u8 {
    if !keeping() {
        return system_alloc(size);
    }
    let size = class(size);
    if let Some(at) = take_kept(size) {
        if zeroed {
            // SAFETY: exclusive ownership of `size` bytes.
            unsafe { std::ptr::write_bytes(at, 0, size) };
        }
        return at;
    }
    system_alloc(size)
}

fn let_go(at: *mut u8, size: usize) {
    if keeping() && keep(at, class(size)) {
        return;
    }
    system_free(at);
}

#[inline]
fn direct(layout: &Layout) -> bool {
    layout.size() >= BIG && layout.align() <= GRANULE && on()
}

#[inline]
unsafe fn backing_alloc(layout: Layout, zeroed: bool) -> *mut u8 {
    #[cfg(all(windows, feature = "mimalloc"))]
    if use_mimalloc() {
        // SAFETY: forwarded from GlobalAlloc caller.
        return unsafe { if zeroed { MiMalloc.alloc_zeroed(layout) } else { MiMalloc.alloc(layout) } };
    }
    // SAFETY: forwarded from GlobalAlloc caller.
    unsafe { if zeroed { System.alloc_zeroed(layout) } else { System.alloc(layout) } }
}

#[inline]
unsafe fn backing_dealloc(at: *mut u8, layout: Layout) {
    #[cfg(all(windows, feature = "mimalloc"))]
    if use_mimalloc() {
        // SAFETY: forwarded from GlobalAlloc caller.
        unsafe { MiMalloc.dealloc(at, layout) };
        return;
    }
    // SAFETY: forwarded from GlobalAlloc caller.
    unsafe { System.dealloc(at, layout) }
}

#[inline]
unsafe fn backing_realloc(at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    #[cfg(all(windows, feature = "mimalloc"))]
    if use_mimalloc() {
        // SAFETY: forwarded from GlobalAlloc caller.
        return unsafe { MiMalloc.realloc(at, layout, size) };
    }
    // SAFETY: forwarded from GlobalAlloc caller.
    unsafe { System.realloc(at, layout, size) }
}

#[inline]
pub(crate) unsafe fn alloc(layout: Layout, zeroed: bool) -> *mut u8 {
    if direct(&layout) {
        return make(layout.size(), zeroed);
    }
    // SAFETY: forwarded from caller.
    unsafe { backing_alloc(layout, zeroed) }
}

#[inline]
pub(crate) unsafe fn dealloc(at: *mut u8, layout: Layout) {
    if direct(&layout) {
        let_go(at, layout.size());
        return;
    }
    // SAFETY: forwarded from caller.
    unsafe { backing_dealloc(at, layout) }
}

pub(crate) unsafe fn realloc(at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    let Ok(new) = Layout::from_size_align(size, layout.align()) else {
        return std::ptr::null_mut();
    };
    if !direct(&layout) && !direct(&new) {
        // SAFETY: forwarded from caller.
        return unsafe { backing_realloc(at, layout, size) };
    }
    if keeping() && direct(&layout) && direct(&new) && class(layout.size()) == class(size) {
        return at;
    }
    // SAFETY: valid non-zero layout.
    let moved = unsafe { alloc(new, false) };
    if !moved.is_null() {
        // SAFETY: distinct valid blocks holding at least `min(old, new)` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(at, moved, layout.size().min(size));
            dealloc(at, layout);
        }
    }
    moved
}

#[cfg(windows)]
fn system_alloc(size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: fresh reservation & commit.
    unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast() }
}

#[cfg(windows)]
fn system_free(at: *mut u8) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: block made by `system_alloc`.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
}

#[cfg(not(windows))]
fn system_alloc(_: usize) -> *mut u8 {
    std::ptr::null_mut()
}

#[cfg(not(windows))]
fn system_free(_: *mut u8) {}

#[cfg(not(feature = "diagnostics"))]
pub(crate) struct Direct;

// SAFETY: delegates cleanly by layout (`< BIG` -> mimalloc/System, `>= BIG` -> VirtualAlloc cache).
#[cfg(not(feature = "diagnostics"))]
unsafe impl GlobalAlloc for Direct {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { alloc(layout, false) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { alloc(layout, true) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        unsafe { dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        unsafe { realloc(at, layout, size) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_round_up_to_a_quarter_of_their_power_of_two() {
        assert_eq!(class(BIG), BIG);
        assert_eq!(class(BIG + 1), BIG + BIG / 4);
        assert_eq!(class(3 * BIG / 2 + 7), 7 * BIG / 4);
        assert_eq!(class(2 * BIG - 1), 2 * BIG);
        assert_eq!(class(5 * BIG), 5 * BIG);
        for size in [BIG, BIG + 4095, 3 * BIG + 1, 33 * BIG + 5, 1000 * BIG + 3] {
            assert!(class(size) >= size && class(size) <= size + size / 4, "{size}");
        }
    }

    #[test]
    fn kept_blocks_come_back_for_their_class() {
        if !keeping() {
            return;
        }
        unsafe {
            let layout = Layout::from_size_align(3 * BIG + 100, 16).unwrap();
            let at = alloc(layout, false);
            std::ptr::write_bytes(at, 0x5a, layout.size());
            let grown = realloc(at, layout, 3 * BIG + 200);
            assert_eq!(grown, at, "the same class");
            dealloc(grown, Layout::from_size_align(3 * BIG + 200, 16).unwrap());
            let again = alloc(Layout::from_size_align(3 * BIG + 50, 16).unwrap(), true);
            assert!((0..3 * BIG + 50).step_by(4093).all(|i| *again.add(i) == 0), "zeroed");
            dealloc(again, Layout::from_size_align(3 * BIG + 50, 16).unwrap());
        }
    }

    #[test]
    fn big_blocks_keep_their_bytes_across_the_threshold() {
        unsafe {
            let small = Layout::from_size_align(4096, 16).unwrap();
            let at = alloc(small, false);
            assert!(!at.is_null());
            std::ptr::write_bytes(at, 0xab, 4096);
            let grown = realloc(at, small, 3 * BIG);
            assert!(!grown.is_null());
            assert!((0..4096).all(|i| *grown.add(i) == 0xab));
            let big = Layout::from_size_align(3 * BIG, 16).unwrap();
            let shrunk = realloc(grown, big, 1000);
            assert!((0..1000).all(|i| *shrunk.add(i) == 0xab));
            dealloc(shrunk, Layout::from_size_align(1000, 16).unwrap());
            let zeroed = alloc(Layout::from_size_align(BIG, 4096).unwrap(), true);
            assert!((0..BIG).step_by(4093).all(|i| *zeroed.add(i) == 0));
            dealloc(zeroed, Layout::from_size_align(BIG, 4096).unwrap());
        }
    }
}
