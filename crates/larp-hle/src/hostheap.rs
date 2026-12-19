// Ported from `68-hyperport` (`a679f41`, GPL-3.0-or-later) for `W12A-7`.
//! Guard against stale title `VirtualFree` calls overlapping allocator memory.
//!
//! The runtime's global allocator (`mimalloc`) shares the process virtual
//! address space with title `VirtualAlloc` memory, system heaps, and graphics
//! drivers. A stale `VirtualFree` on an address previously freed by the title
//! whose range has since been reused by `mimalloc` would decommit live Rust
//! objects (`Arc`s, descriptor tables, shader caches).
//!
//! When built with `feature = "mimalloc"`, this guard automatically binds
//! mimalloc's lock-free `mi_is_in_heap_region` predicate (or a test/runtime
//! override via [`set_check`]). [`touches`] inspects committed sub-regions of
//! any proposed `VirtualFree` at 64 KiB slice granularity, and
//! `modules::kernel::VirtualFree` refuses any non-`xmem` release overlapping
//! live allocator pages with `ERROR_INVALID_ADDRESS`.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether an address lies in a page the allocator currently holds.
pub type Check = fn(*const c_void) -> bool;

static CHECK: OnceLock<Check> = OnceLock::new();

/// Registers the allocator's page-map predicate ([`Check`]); overrides the
/// built-in `mimalloc` default if called before first query.
pub fn set_check(check: Check) {
    if CHECK.set(check).is_ok() {
        tracing::info!(
            "host heap guard: title VirtualFree calls overlapping allocator pages are refused"
        );
    }
}

#[cfg(feature = "mimalloc")]
fn default_check() -> Option<Check> {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        tracing::info!(
            "host heap guard: mimalloc mi_is_in_heap_region active for stale title VirtualFree protection"
        );
    });
    Some(larp_gpu::cpus::mimalloc_in_heap)
}

#[cfg(not(feature = "mimalloc"))]
fn default_check() -> Option<Check> {
    None
}

#[inline]
fn active_check() -> Option<Check> {
    CHECK.get().copied().or_else(default_check)
}

/// Mimalloc 64 KiB slice granularity.
const GRAIN: usize = 64 << 10;

/// Whether `address` lies in a live allocator page (`false` when unregistered).
pub fn holds(address: usize) -> bool {
    active_check().is_some_and(|check| check(address as *const c_void))
}

#[inline]
fn holds_any_with(check: Check, from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let mut at = from & !(GRAIN - 1);
    while at < to {
        if check(at.max(from) as *const c_void) {
            return true;
        }
        let Some(next) = at.checked_add(GRAIN) else {
            break;
        };
        at = next;
    }
    check((to - 1) as *const c_void)
}

/// Whether any live allocator page lies within `[from, to)`.
pub fn holds_any(from: usize, to: usize) -> bool {
    let Some(check) = active_check() else {
        return false;
    };
    holds_any_with(check, from, to)
}

const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;

#[cfg(windows)]
fn span(address: usize, size: usize, kind: u32) -> Option<(usize, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if address == 0 || kind & (MEM_DECOMMIT | MEM_RELEASE) == 0 {
        return None;
    }
    if size != 0 {
        return Some((address, address.checked_add(size)?));
    }
    let query = |at: usize| {
        // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid; VirtualQuery only
        // reads OS address-space bookkeeping.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        (got != 0 && info.State != MEM_FREE).then_some(info)
    };
    let first = query(address)?;
    let base = first.AllocationBase as usize;
    if kind & MEM_RELEASE != 0 && base != address {
        return None;
    }
    let mut end = first.BaseAddress as usize + first.RegionSize;
    while let Some(info) = query(end).filter(|i| i.AllocationBase as usize == base) {
        end = info.BaseAddress as usize + info.RegionSize;
    }
    Some((address, end))
}

#[cfg(not(windows))]
fn span(_: usize, _: usize, _: u32) -> Option<(usize, usize)> {
    None
}

/// Whether `VirtualFree(address, size, kind)` would free or decommit pages
/// currently owned by the runtime's allocator.
pub fn touches(address: usize, size: usize, kind: u32) -> bool {
    let Some(check) = active_check() else {
        return false;
    };
    let Some((from, to)) = span(address, size, kind) else {
        return false;
    };
    committed_held(check, from, to)
}

#[cfg(windows)]
fn committed_held(check: Check, from: usize, to: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut at = from;
    while at < to {
        // SAFETY: zeroed MEMORY_BASIC_INFORMATION is valid; VirtualQuery reads
        // address-space bookkeeping only.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `VirtualQuery` inspects OS metadata without dereferencing `at`.
        if unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } == 0
        {
            return holds_any_with(check, at, to);
        }
        let end = (info.BaseAddress as usize)
            .saturating_add(info.RegionSize)
            .min(to);
        if end <= at {
            return holds_any_with(check, at, to);
        }
        if info.State == MEM_COMMIT && holds_any_with(check, at, end) {
            return true;
        }
        at = end;
    }
    false
}

#[cfg(not(windows))]
fn committed_held(check: Check, from: usize, to: usize) -> bool {
    holds_any_with(check, from, to)
}

static REFUSED: AtomicU64 = AtomicU64::new(0);

/// Records and logs a refused stale `VirtualFree` release.
pub fn refused(address: usize, size: usize, kind: u32, caller: &str) {
    let n = REFUSED.fetch_add(1, Relaxed) + 1;
    if n <= 32 || n.is_multiple_of(1024) {
        let (from, to) = span(address, size, kind).unwrap_or((address, address.saturating_add(size)));
        tracing::error!(
            address = format_args!("{address:#x}"),
            size = format_args!("{size:#x}"),
            kind = format_args!("{kind:#x}"),
            range = format_args!("{from:#x}..{to:#x}"),
            caller,
            count = n,
            "host heap guard: refused title VirtualFree over memory held by the runtime allocator"
        );
    }
}

/// Number of refused releases since startup.
pub fn refused_count() -> u64 {
    REFUSED.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static HEAP_FROM: AtomicUsize = AtomicUsize::new(0);
    static HEAP_TO: AtomicUsize = AtomicUsize::new(0);

    fn fake_heap(p: *const c_void) -> bool {
        (HEAP_FROM.load(Relaxed)..HEAP_TO.load(Relaxed)).contains(&(p as usize))
    }

    #[cfg(windows)]
    #[test]
    fn release_over_heap_is_caught_and_adjacent_is_allowed() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        set_check(fake_heap);
        // SAFETY: test-owned virtual reservations freed below.
        unsafe {
            let heap = VirtualAlloc(std::ptr::null(), 8 * GRAIN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            let title = VirtualAlloc(std::ptr::null(), 4 * GRAIN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert!(heap != 0 && title != 0);
            HEAP_FROM.store(heap + 3 * GRAIN, Relaxed);
            HEAP_TO.store(heap + 4 * GRAIN, Relaxed);

            assert!(touches(heap, 0, MEM_RELEASE));
            assert!(touches(heap + 2 * GRAIN, 2 * GRAIN, MEM_DECOMMIT));
            assert!(!touches(heap, 2 * GRAIN, MEM_DECOMMIT));
            assert!(!touches(title, 0, MEM_RELEASE));
            assert!(!touches(title, GRAIN, MEM_DECOMMIT));
            assert!(!touches(heap + GRAIN, 0, MEM_RELEASE));

            let reserved = VirtualAlloc(std::ptr::null(), 4 * GRAIN, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(reserved, 0);
            HEAP_FROM.store(reserved + 2 * GRAIN, Relaxed);
            HEAP_TO.store(reserved + 3 * GRAIN, Relaxed);
            assert!(!touches(reserved, 0, MEM_RELEASE));
            assert!(!touches(reserved + GRAIN, 2 * GRAIN, MEM_DECOMMIT));

            assert_ne!(
                VirtualAlloc((reserved + 2 * GRAIN) as *const c_void, GRAIN, MEM_COMMIT, PAGE_READWRITE),
                std::ptr::null_mut()
            );
            assert!(touches(reserved, 0, MEM_RELEASE));
            assert!(touches(reserved + GRAIN, 2 * GRAIN, MEM_DECOMMIT));
            assert_ne!(VirtualFree(reserved as *mut c_void, 0, MEM_RELEASE), 0);

            HEAP_FROM.store(heap + 3 * GRAIN, Relaxed);
            HEAP_TO.store(heap + 4 * GRAIN, Relaxed);
            refused(heap, 0, MEM_RELEASE, "test");
            assert!(refused_count() >= 1);

            HEAP_FROM.store(0, Relaxed);
            HEAP_TO.store(0, Relaxed);
            assert_ne!(VirtualFree(heap as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(title as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn span_of_release_covers_whole_reservation() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: test-owned reservation freed below.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 4 * GRAIN, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(
                VirtualAlloc((base + GRAIN) as *const c_void, GRAIN, MEM_COMMIT, PAGE_READWRITE),
                std::ptr::null_mut()
            );
            assert_eq!(span(base, 0, MEM_RELEASE), Some((base, base + 4 * GRAIN)));
            assert_eq!(span(base + GRAIN, 0, MEM_RELEASE), None);
            assert_eq!(span(base + GRAIN, GRAIN, MEM_DECOMMIT), Some((base + GRAIN, base + 2 * GRAIN)));
            assert_eq!(span(base, 0, 0), None);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }
}
