//! Windows re-entrant `CRITICAL_SECTION` detour on `title+0x5247960`
//! (`unsafe extern "C" fn(slot_idx: u32)`), serializing the 8-worker `fwPool`
//! archetype load phase to prevent concurrent Loop 1 / Loop 2 UAF, non-atomic
//! bitset RMW, and SwissTable races (`08-victory-xmem a60b8e8`, credit `chefulano`,
//! GPL-3.0-or-later).
//!
//! Kill-switch: `LARP_NO_FWPOOL_GUARD=1` (or `VICTORY_NO_FWPOOL_GUARD=1`).

use std::cell::UnsafeCell;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::System::Threading::{
    CRITICAL_SECTION, EnterCriticalSection, InitializeCriticalSectionAndSpinCount,
    LeaveCriticalSection, TryEnterCriticalSection,
};

pub const NO_FWPOOL_GUARD_ENV: &str = "LARP_NO_FWPOOL_GUARD";
pub const FWPOOL_RVA: usize = 0x524_7960;
pub const FWPOOL_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];

fn is_disabled_val(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

pub fn disabled_by_env() -> bool {
    is_disabled_val(std::env::var(NO_FWPOOL_GUARD_ENV).ok().as_deref())
        || is_disabled_val(std::env::var("VICTORY_NO_FWPOOL_GUARD").ok().as_deref())
}

struct WinCriticalSection(UnsafeCell<CRITICAL_SECTION>);

// SAFETY: `CRITICAL_SECTION` is explicitly designed for concurrent access from
// any thread once initialized in-place at a fixed static address.
unsafe impl Send for WinCriticalSection {}
unsafe impl Sync for WinCriticalSection {}

// SAFETY: zero-initialized in `.bss`; initialized once via `FWPOOL_CS_INIT`
// before first use, never moved.
static FWPOOL_CS: WinCriticalSection =
    WinCriticalSection(UnsafeCell::new(unsafe { std::mem::zeroed() }));
static FWPOOL_CS_INIT: Once = Once::new();
static FWPOOL_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FWPOOL_CALLS: AtomicU64 = AtomicU64::new(0);
static FWPOOL_WAITS: AtomicU64 = AtomicU64::new(0);

fn critical_section() -> *mut CRITICAL_SECTION {
    FWPOOL_CS_INIT.call_once(|| {
        // SAFETY: `FWPOOL_CS` sits at a fixed static address for the process lifetime.
        unsafe { InitializeCriticalSectionAndSpinCount(FWPOOL_CS.0.get(), 4000) };
    });
    FWPOOL_CS.0.get()
}

struct CsLeaveGuard(*mut CRITICAL_SECTION);

impl Drop for CsLeaveGuard {
    fn drop(&mut self) {
        // SAFETY: matches acquisition on current thread.
        unsafe { LeaveCriticalSection(self.0) };
    }
}

/// Returns `(total_calls, contended_waits)` observed by `guarded_fw_pool_worker`.
pub fn stats() -> (u64, u64) {
    (
        FWPOOL_CALLS.load(Ordering::Relaxed),
        FWPOOL_WAITS.load(Ordering::Relaxed),
    )
}

unsafe extern "C" fn guarded_fw_pool_worker(slot_idx: u32) {
    let lock = critical_section();
    // SAFETY: initialized once before detour; Win32 `CRITICAL_SECTION` is re-entrant.
    unsafe {
        if TryEnterCriticalSection(lock) == 0 {
            let _wait = larp_tracy::zone!("lock wait: FWPOOL_CS");
            FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
            EnterCriticalSection(lock);
        }
    }
    let _leave = CsLeaveGuard(lock);
    FWPOOL_CALLS.fetch_add(1, Ordering::Relaxed);
    let orig_addr = FWPOOL_ORIGINAL.load(Ordering::Acquire);
    // SAFETY: `detour` publishes the relocated trampoline with Release before patching.
    let orig: unsafe extern "C" fn(u32) = unsafe { std::mem::transmute(orig_addr) };
    unsafe { orig(slot_idx) };
}

#[derive(Debug)]
pub enum InstallResult {
    DisabledByEnv,
    OutOfBounds,
    PrologueMismatch,
    Placed,
    DetourFailed(crate::DetourError),
}

/// Verifies the exact 16-byte prologue at `base + rva` (inside `image_size`),
/// pre-initializes the re-entrant `CRITICAL_SECTION`, and detours `rva` to
/// [`guarded_fw_pool_worker`].
///
/// # Safety
/// `base..base + image_size` is the verified mapped title image and no title
/// thread is running yet.
pub unsafe fn install(
    base: usize,
    image_size: usize,
    rva: usize,
    expected_prologue: &[u8],
    rip_relative: &[usize],
) -> InstallResult {
    if disabled_by_env() {
        return InstallResult::DisabledByEnv;
    }
    if rva
        .checked_add(expected_prologue.len())
        .is_none_or(|end| end > image_size)
    {
        return InstallResult::OutOfBounds;
    }
    let target = base + rva;
    // SAFETY: bounds checked above against `image_size`.
    let found = unsafe { std::slice::from_raw_parts(target as *const u8, expected_prologue.len()) };
    if found != expected_prologue {
        return InstallResult::PrologueMismatch;
    }
    let _ = critical_section();
    // SAFETY: verified mapped image, verified prologue, no title threads running yet.
    match unsafe {
        crate::detour(
            target,
            expected_prologue,
            rip_relative,
            guarded_fw_pool_worker as *const () as usize,
            &FWPOOL_ORIGINAL,
        )
    } {
        Ok(()) => InstallResult::Placed,
        Err(e) => InstallResult::DetourFailed(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parser_handles_kill_switch_values() {
        assert!(!is_disabled_val(None));
        assert!(!is_disabled_val(Some("")));
        assert!(!is_disabled_val(Some("0")));
        assert!(is_disabled_val(Some("1")));
        assert!(is_disabled_val(Some("true")));
        assert!(is_disabled_val(Some("ON")));
    }

    #[test]
    fn retail_prologue_matches_16_bytes() {
        assert_eq!(FWPOOL_RVA, 0x524_7960);
        assert_eq!(FWPOOL_PROLOGUE.len(), 16);
    }
}
