//! Windows re-entrant `CRITICAL_SECTION` detour on `title+0x5247960`
//! (`unsafe extern "C" fn(slot_idx: u32)`), serializing the 8-worker `fwPool`
//! archetype load phase to prevent concurrent Loop 1 / Loop 2 UAF, non-atomic
//! bitset RMW, and SwissTable races (`08-victory-xmem a60b8e8`, credit `chefulano`,
//! GPL-3.0-or-later).
//!
//! Kill-switch: `LARP_NO_FWPOOL_GUARD=1` (or `VICTORY_NO_FWPOOL_GUARD=1`).

use std::cell::UnsafeCell;
use std::sync::Once;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::System::Threading::{
    CRITICAL_SECTION, EnterCriticalSection, InitializeCriticalSectionAndSpinCount,
    LeaveCriticalSection, TryEnterCriticalSection,
};

pub const NO_FWPOOL_GUARD_ENV: &str = "LARP_NO_FWPOOL_GUARD";
pub const FWPOOL_RVA: usize = 0x524_7960;
pub const FWPOOL_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];
/// Verified 7-byte instruction at `base + 0x524_7970` (`target + 16`):
/// `mov rax, qword ptr [rip + 0x0256_5361]` -> loads read-only dirty-slot bitset pointer
/// from `base + 0x077A_CCD8`. When bit `slot_idx` is 0, `0x145247960` immediately returns
/// without touching any state, so checking this bit lock-free avoids >95% of `FWPOOL_CS`
/// lock acquisitions and contention (Wave C.3, Wall V2-5).
const FWPOOL_BITSET_LOAD_INSN: [u8; 7] = [0x48, 0x8B, 0x05, 0x61, 0x53, 0x56, 0x02];
const FWPOOL_BITSET_RIP_DISP: usize = 0x0256_5361;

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
/// Address of the title's global pointer to the `u32` dirty-slot bitset (`base + 0x077A_CCD8`).
static FWPOOL_BITSET_SLOT: AtomicUsize = AtomicUsize::new(0);
static FWPOOL_CALLS: AtomicU64 = AtomicU64::new(0);
static FWPOOL_WAITS: AtomicU64 = AtomicU64::new(0);
static FWPOOL_SKIPPED: AtomicU64 = AtomicU64::new(0);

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

/// Returns `(locked_calls, contended_waits)` observed by `guarded_fw_pool_worker`.
pub fn stats() -> (u64, u64) {
    (
        FWPOOL_CALLS.load(Ordering::Relaxed),
        FWPOOL_WAITS.load(Ordering::Relaxed),
    )
}

/// Returns the number of empty-slot calls returned lock-free via the dirty bitset fast-path.
pub fn skipped_empty_calls() -> u64 {
    FWPOOL_SKIPPED.load(Ordering::Relaxed)
}

/// Lock-free read-only pre-check matching `0x145247970..0x145247986`: returns `true`
/// when bit `slot_idx` in `*(bitset_slot)` is definitively 0, meaning `orig(slot_idx)`
/// would return immediately with zero side effects.
#[inline(always)]
unsafe fn slot_bit_is_clear(bitset_slot: usize, slot_idx: u32) -> bool {
    if bitset_slot == 0 {
        return false;
    }
    // SAFETY: `bitset_slot` points to the verified title global `*(base + 0x077A_CCD8)`.
    let bitset_ptr = unsafe { (*(bitset_slot as *const AtomicUsize)).load(Ordering::Acquire) };
    if bitset_ptr == 0 {
        return false;
    }
    let word_idx = (slot_idx >> 5) as usize;
    let bit_mask = 1u32 << (slot_idx & 31);
    // SAFETY: `orig(slot_idx)` itself unconditionally reads `dword ptr [rax + (slot_idx>>5)*4]`
    // as its very first memory access after loading `rax = [0x1477ACCD8]`.
    let word = unsafe { (&*(bitset_ptr as *const AtomicU32).add(word_idx)).load(Ordering::Acquire) };
    (word & bit_mask) == 0
}

unsafe extern "C" fn guarded_fw_pool_worker(slot_idx: u32) {
    let bitset_slot = FWPOOL_BITSET_SLOT.load(Ordering::Acquire);
    // SAFETY: verified against `0x145247970..0x145247986` (read-only bitset check).
    if unsafe { slot_bit_is_clear(bitset_slot, slot_idx) } {
        FWPOOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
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
/// pre-initializes the re-entrant `CRITICAL_SECTION`, verifies the read-only
/// dirty bitset load at `target + 16` for lock-free empty-slot bypass, and
/// detours `rva` to [`guarded_fw_pool_worker`].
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
    // Verify the 7-byte `mov rax, [rip + 0x0256_5361]` right after the 16-byte prologue
    // to unlock the lock-free empty-slot fast path (`FWPOOL_BITSET_SLOT`).
    let load_at = rva + expected_prologue.len();
    if load_at + FWPOOL_BITSET_LOAD_INSN.len() <= image_size {
        // SAFETY: bounds checked against `image_size`.
        let load_bytes = unsafe {
            std::slice::from_raw_parts((base + load_at) as *const u8, FWPOOL_BITSET_LOAD_INSN.len())
        };
        if load_bytes == FWPOOL_BITSET_LOAD_INSN {
            let slot_addr = base + load_at + FWPOOL_BITSET_LOAD_INSN.len() + FWPOOL_BITSET_RIP_DISP;
            FWPOOL_BITSET_SLOT.store(slot_addr, Ordering::Release);
            tracing::info!(
                bitset_slot = format_args!("{slot_addr:#x}"),
                "fwpool: lock-free dirty-bitset pre-check armed (bypasses FWPOOL_CS on clear slots)"
            );
        } else {
            FWPOOL_BITSET_SLOT.store(0, Ordering::Release);
        }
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

    #[test]
    fn lock_free_bitset_precheck_matches_clear_and_set_bits() {
        let bitset: [AtomicU32; 4] = [
            AtomicU32::new(1 << 5),
            AtomicU32::new(1 << 31),
            AtomicU32::new(0),
            AtomicU32::new(1 << 0),
        ];
        let ptr_slot = AtomicUsize::new(bitset.as_ptr() as usize);
        let slot_addr = &ptr_slot as *const AtomicUsize as usize;
        unsafe {
            assert!(slot_bit_is_clear(slot_addr, 0));
            assert!(!slot_bit_is_clear(slot_addr, 5));
            assert!(slot_bit_is_clear(slot_addr, 62));
            assert!(!slot_bit_is_clear(slot_addr, 63));
            assert!(slot_bit_is_clear(slot_addr, 64));
            assert!(!slot_bit_is_clear(slot_addr, 96));
            // Null slot falls back safely to locked path (returns false).
            assert!(!slot_bit_is_clear(0, 0));
            let null_slot = AtomicUsize::new(0);
            assert!(!slot_bit_is_clear(&null_slot as *const AtomicUsize as usize, 0));
        }
    }
}
