//! `LARP_HEAPL_KEEP` (default ON; set `0`/`off` to disable): lock-light deferral of the
//! title's once-per-frame `Mem_HeapLReleaseEmptyPages` sweep so recently freed
//! 64 KiB heap-L physical pages stay mapped for immediate reuse instead of
//! thrashing `MapViewOfFile3`/`UnmapViewOfFile2` every frame.
//!
//! Redesigned without any global bookkeeping mutex or hook on `XMemMapPhysicalPages`:
//! only replaces the single once-per-frame main-thread call site `KICK_CALL`
//! (`0x23c_f786`), inspects the title's own `LISTED_N` & empty page count under the
//! title's heap lock, and skips calling `Mem_HeapLReleaseEmptyPages` while
//! `free_pages > 0 && listed < regions_limit && empty < budget_pages`.
//!
//! Tunables: `LARP_HEAPL_KEEP_MB` (default 64 MiB), `LARP_HEAPL_KEEP_REGIONS`
//! (default 256, max 480). Zero overhead when unset/0.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

const PAGE: usize = 64 << 10;
const LISTED_DANGER: usize = 480;

// Build-specific RVAs (checked byte-for-byte before installing).
const KICK_SITE: usize = 0x23c_f777;
const KICK_BYTES: [u8; 20] = [
    0x74, 0x12, 0x48, 0x8b, 0x0d, 0x40, 0x15, 0xe4, 0x07, 0x48, 0x8b, 0x01, 0xff, 0x50, 0x38, 0xe8, 0x55, 0x95, 0x74,
    0xfe,
];
const KICK_CALL: usize = 0x23c_f786;
const KICK_CALL_BYTES: [u8; 5] = [0xe8, 0x55, 0x95, 0x74, 0xfe];
const RELEASE: usize = 0x0b1_8ce0;
const RELEASE_BYTES: [u8; 189] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8d, 0x0d, 0xc2,
    0xd6, 0x69, 0x06, 0xe8, 0x45, 0xbe, 0x4e, 0xff, 0x8b, 0x05, 0x1f, 0xe7, 0x69, 0x06, 0x85, 0xc0, 0x75, 0x2a, 0xe8,
    0xb6, 0x00, 0x00, 0x00, 0xc7, 0x05, 0x0c, 0xe7, 0x69, 0x06, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x0d, 0x9d, 0xd6,
    0x69, 0x06, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xe9, 0x81,
    0x4d, 0x28, 0x04, 0x31, 0xf6, 0x48, 0x8d, 0x3d, 0xe8, 0xd6, 0x69, 0x06, 0x31, 0xdb, 0x4c, 0x8b, 0x34, 0xdf, 0x49,
    0x8b, 0x4e, 0x18, 0x66, 0xf0, 0x81, 0x21, 0xff, 0x7f, 0x41, 0x8b, 0x4e, 0x08, 0x41, 0x0f, 0xaf, 0x4e, 0x0c, 0x85,
    0xc9, 0x74, 0x4e, 0x41, 0x89, 0xcf, 0x45, 0x31, 0xe4, 0x45, 0x31, 0xed, 0x49, 0x81, 0xc7, 0xff, 0xff, 0x00, 0x00,
    0x49, 0xc1, 0xef, 0x10, 0x49, 0x8b, 0x4e, 0x18, 0x66, 0xb8, 0x00, 0x01, 0x66, 0xf0, 0x42, 0x0f, 0xb1, 0x74, 0x69,
    0x02, 0x75, 0x13, 0x49, 0x8b, 0x0e, 0x4c, 0x01, 0xe1, 0xe8, 0xda, 0xdc, 0x6f, 0x01, 0x49, 0x8b, 0x46, 0x18, 0x66,
    0xf0, 0xff, 0x08, 0x49, 0xff, 0xc5, 0x49, 0x81, 0xc4, 0x00, 0x00, 0x01, 0x00, 0x4d, 0x39, 0xef, 0x75, 0xcc,
];
const LOCK: usize = 0x71b_63b8;
const LOCK_ENTER: usize = 0x000_4b40;
const LOCK_LEAVE: usize = 0x4d9_dab0;
const LISTED: usize = 0x71b_6420;
const LISTED_N: usize = 0x71b_7420;
const FREE_PAGES: usize = 0x71b_63d8;
const HEAP_KIND: u32 = 0x2040_2000;
const HEAP_FLAGS: u64 = 0x21;
const HEAP_PROTECT: u32 = 4;

static BASE: AtomicUsize = AtomicUsize::new(0);
static INSTALLED: AtomicBool = AtomicBool::new(false);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("LARP_HEAPL_KEEP").unwrap_or_default();
        match v.trim().to_ascii_lowercase().as_str() {
            "" | "1" | "on" | "true" => true,
            "0" | "off" | "false" => false,
            other => {
                tracing::warn!(value = other, "LARP_HEAPL_KEEP: 0 or 1; defaulting to on");
                true
            }
        }
    })
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn budget_pages() -> usize {
    static PAGES: OnceLock<usize> = OnceLock::new();
    *PAGES.get_or_init(|| env_usize("LARP_HEAPL_KEEP_MB", 64).clamp(1, 1 << 16) * (1 << 20) / PAGE)
}

fn regions_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| env_usize("LARP_HEAPL_KEEP_REGIONS", 256).clamp(1, LISTED_DANGER))
}

/// Called from `XMemVirtualAlloc` on every successful reservation.
/// Installs the single `KICK_CALL` replacement when heap L's reservation is seen.
pub(crate) fn reserved(at: usize, size: usize, kind: u32, flags: u64, protect: u32) {
    if !enabled() || kind != HEAP_KIND || flags != HEAP_FLAGS || protect != HEAP_PROTECT {
        return;
    }
    if INSTALLED.swap(true, Relaxed) {
        return;
    }
    let Some(base) = crate::runtime::main_image() else { return };
    tracing::info!(at = format_args!("{at:#x}"), size, "heap L keep (LARP_HEAPL_KEEP=1): heap L reservation seen");
    // SAFETY: called during title startup before the frame loop begins; exact bytes verified below.
    unsafe { install(base) };
}

unsafe fn install(base: usize) {
    // SAFETY: `base` is the mapped title image; both slices lie inside `.text`.
    let kick_ok = unsafe { std::slice::from_raw_parts((base + KICK_SITE) as *const u8, KICK_BYTES.len()) } == KICK_BYTES;
    let rel_ok =
        unsafe { std::slice::from_raw_parts((base + RELEASE) as *const u8, RELEASE_BYTES.len()) } == RELEASE_BYTES;
    if !kick_ok || !rel_ok {
        tracing::warn!(
            kick_ok,
            rel_ok,
            "heap L keep (LARP_HEAPL_KEEP=1): title bytes did not match expected build; disabled"
        );
        return;
    }
    BASE.store(base, Relaxed);
    // SAFETY: verified 5-byte `call rel32` instruction; replaced before frame loop runs.
    if let Err(e) = unsafe {
        larp_loader::call_site(base + KICK_CALL, &KICK_CALL_BYTES, site as unsafe extern "system" fn() as usize)
    } {
        BASE.store(0, Relaxed);
        tracing::warn!(error = %e, "heap L keep (LARP_HEAPL_KEEP=1): call site patch failed; disabled");
        return;
    }
    tracing::info!(
        budget_mb = (budget_pages() * PAGE) >> 20,
        budget_pages = budget_pages(),
        regions_limit = regions_limit(),
        "heap L keep (LARP_HEAPL_KEEP=1): per-frame release deferred under budget (lock-light)"
    );
}

#[inline]
fn at(offset: usize) -> usize {
    BASE.load(Relaxed) + offset
}

/// Counts listed regions and empty 64 KiB pages (`word == 0x100`) under the title's own heap lock.
fn count_listed_and_empty() -> (usize, usize) {
    type LockFn = unsafe extern "system" fn(usize);
    // SAFETY: verified title lock helpers and heap-L metadata layout.
    unsafe {
        let enter: LockFn = std::mem::transmute::<usize, LockFn>(at(LOCK_ENTER));
        let leave: LockFn = std::mem::transmute::<usize, LockFn>(at(LOCK_LEAVE));
        enter(at(LOCK));
        let listed = (at(LISTED_N) as *const u32).read_volatile() as usize;
        let mut empty = 0usize;
        for i in 0..listed.min(512) {
            let region = (at(LISTED) as *const usize).add(i).read_volatile() as *const u8;
            if region.is_null() {
                continue;
            }
            let bytes = u64::from(region.add(8).cast::<u32>().read_unaligned())
                * u64::from(region.add(0xc).cast::<u32>().read_unaligned());
            let pages = (bytes as usize).div_ceil(PAGE);
            let words = region.add(0x18).cast::<*const u16>().read_unaligned();
            if words.is_null() {
                continue;
            }
            empty += (0..pages).filter(|&p| words.add(1 + p).read_volatile() == 0x100).count();
        }
        leave(at(LOCK));
        (listed, empty)
    }
}

/// Replaces `call Mem_HeapLReleaseEmptyPages` at `KICK_CALL` (once per frame on main thread).
/// Wave B.5 (Wall V2-20): throttle the 512-region scan under the title's heap
/// lock to 1-in-16 frames when `free > 0` instead of scanning every single frame!
unsafe extern "system" fn site() {
    type ReleaseFn = unsafe extern "system" fn();
    static TICK: AtomicUsize = AtomicUsize::new(0);
    if BASE.load(Relaxed) == 0 {
        return;
    }
    // SAFETY: volatile read of title's free-page counter word.
    let free = unsafe { (at(FREE_PAGES) as *const usize).read_volatile() };
    let run = if free == 0 {
        true
    } else if (TICK.fetch_add(1, Relaxed) & 15) != 0 {
        false
    } else {
        let (listed, empty) = count_listed_and_empty();
        listed >= regions_limit() || empty >= budget_pages()
    };
    if run {
        // SAFETY: verified entry point of `Mem_HeapLReleaseEmptyPages`.
        let release: ReleaseFn = unsafe { std::mem::transmute::<usize, ReleaseFn>(at(RELEASE)) };
        unsafe { release() };
    }
}
