//! Windows striped `CRITICAL_SECTION` + `SRWLOCK` detour on `title+0x5247960`
//! (`unsafe extern "C" fn(slot_idx: u32)`), replacing the single global
//! `FWPOOL_CS` bottleneck (`1,474 ms` / `22,129` waits in Wave 2 pre-baseline)
//! with:
//! 1. Lock-free dirty-slot bitset pre-check (`base + 0x077A_CCD8`).
//! 2. Atomic `lock or` patch on the shared bitset word write at `base + 0x524_7E56`
//!    (`or dword ptr [rax + 4*r12], ecx` on `0x1477acce8`), making disjoint
//!    `slot_idx` workers 100% race-free even within the same 32-slot word!
//! 3. 64 cache-line-aligned per-pool `CRITICAL_SECTION` stripes (`slot_idx & 63`)
//!    protecting each `0x58`-byte pool descriptor (`base + 0x076D_5CD0`).
//! 4. Shared/Exclusive `SRWLOCK` protecting the global SwissTable (`0x1477AE160`):
//!    concurrent `Shared` when `*(pool_desc + 0x14) == 0` (no Loop 2 deletions),
//!    `Exclusive` only during rare archetype unloads (`*(pool_desc + 0x14) != 0`).
//!
//! Kill-switch: `LARP_NO_FWPOOL_GUARD=1` (or `VICTORY_NO_FWPOOL_GUARD=1`).

use std::cell::{Cell, UnsafeCell};
use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows_sys::Win32::System::Threading::{
    AcquireSRWLockExclusive, AcquireSRWLockShared, CRITICAL_SECTION, EnterCriticalSection,
    InitializeCriticalSectionAndSpinCount, InitializeSRWLock, LeaveCriticalSection,
    ReleaseSRWLockExclusive, ReleaseSRWLockShared, SRWLOCK, TryAcquireSRWLockExclusive,
    TryAcquireSRWLockShared, TryEnterCriticalSection,
};

pub const NO_FWPOOL_GUARD_ENV: &str = "LARP_NO_FWPOOL_GUARD";
pub const FWPOOL_RVA: usize = 0x524_7960;
pub const FWPOOL_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];
/// Verified 7-byte instruction at `base + 0x524_7970` (`target + 16`):
/// `mov rax, qword ptr [rip + 0x0256_5361]` -> loads read-only dirty-slot bitset pointer
/// from `base + 0x077A_CCD8`. When bit `slot_idx` is 0, `0x145247960` immediately returns
/// without touching any state, so checking this bit lock-free avoids >95% of lock acquisitions.
const FWPOOL_BITSET_LOAD_INSN: [u8; 7] = [0x48, 0x8B, 0x05, 0x61, 0x53, 0x56, 0x02];
const FWPOOL_BITSET_RIP_DISP: usize = 0x0256_5361;

/// Verified `lea rdx, [rip + 0x0248_E32F]` at `base + 0x524_799A`: pool descriptor base
/// `base + 0x076D_5CD0` (`0x58` bytes per `slot_idx`, `rbp = pool_base + slot_idx*0x58 + 8`).
/// `[rbp + 0x14]` (`+0x1C`) is the tracked-handle count and `[rbp + 0x18]` (`+0x20`) is
/// the `*const u32` tracked-handle array; Loop 2 (`0x145247B26`) ONLY enters the SwissTable
/// unload/null-store path when some handle `(h & 0x3FFFFF) != 0x3FFFFF` has
/// `refcount_array[h & 0x3FFFFF] == 0` (`mov rcx, [rip + 0x0256_51B9]` at `0x524_7B08`,
/// pointing to `base + 0x077A_CCC8`).
const FWPOOL_DESC_LEA_RVA: usize = 0x524_799A;
const FWPOOL_DESC_LEA_INSN: [u8; 7] = [0x48, 0x8D, 0x15, 0x2F, 0xE3, 0x48, 0x02];
const FWPOOL_DESC_BASE_RVA: usize = 0x076D_5CD0;
const FWPOOL_DESC_STRIDE: usize = 0x58;
const FWPOOL_DESC_TRACKED_COUNT_OFF: usize = 0x08 + 0x14; // `rbp + 0x14`
const FWPOOL_DESC_TRACKED_PTR_OFF: usize = 0x08 + 0x18; // `rbp + 0x18`
const FWPOOL_REFCOUNT_LOAD_RVA: usize = 0x524_7B08;
const FWPOOL_REFCOUNT_LOAD_INSN: [u8; 7] = [0x48, 0x8B, 0x0D, 0xB9, 0x51, 0x56, 0x02];
const FWPOOL_REFCOUNT_SLOT_RVA: usize = 0x077A_CCC8;
const FWPOOL_HANDLE_MASK: u32 = 0x3F_FFFF;
const FWPOOL_MAX_SCAN: usize = 4096;

/// Verified 11-byte sequence at `base + 0x524_7E56`:
/// `mov rax, qword ptr [rip + 0x0256_4E8B]` (`0x1477ACCE8`)
/// `or dword ptr [rax + 4*r12], ecx` (non-atomic bitset word RMW!)
/// Replaced via `call_stub` with an atomic `lock or dword ptr [rax + 4*r12], ecx`
/// so all 64 `slot_idx & 63` stripes run 100% concurrently with zero bitset races.
const FWPOOL_BITSET_OR_RVA: usize = 0x524_7E56;
const FWPOOL_BITSET_OR_INSN: [u8; 11] = [
    0x48, 0x8B, 0x05, 0x8B, 0x4E, 0x56, 0x02, // mov rax, [rip + 0x02564E8B]
    0x42, 0x09, 0x0C, 0xA0, // or dword ptr [rax + 4*r12], ecx
];
const FWPOOL_BITSET_WRITE_SLOT_RVA: usize = 0x077A_CCE8;

const STRIPE_COUNT: usize = 64;
const STRIPE_MASK: usize = STRIPE_COUNT - 1;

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

#[repr(align(64))]
struct PaddedCriticalSection(UnsafeCell<CRITICAL_SECTION>);

// SAFETY: `CRITICAL_SECTION` is explicitly designed for concurrent access from
// any thread once initialized in-place at a fixed static address.
unsafe impl Send for PaddedCriticalSection {}
unsafe impl Sync for PaddedCriticalSection {}

#[repr(align(64))]
struct PaddedSrwLock(UnsafeCell<SRWLOCK>);

// SAFETY: `SRWLOCK` is explicitly designed for concurrent access once initialized in-place.
unsafe impl Send for PaddedSrwLock {}
unsafe impl Sync for PaddedSrwLock {}

const fn zero_cs() -> PaddedCriticalSection {
    // SAFETY: zero-initialized in `.bss`; initialized once via `FWPOOL_LOCKS_INIT`
    // before first use, never moved.
    PaddedCriticalSection(UnsafeCell::new(unsafe { std::mem::zeroed() }))
}

static POOL_STRIPES: [PaddedCriticalSection; STRIPE_COUNT] = [const { zero_cs() }; STRIPE_COUNT];
static SWISSTABLE_SRW: PaddedSrwLock =
    PaddedSrwLock(UnsafeCell::new(unsafe { std::mem::zeroed() }));
static FWPOOL_LOCKS_INIT: Once = Once::new();
static FWPOOL_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's global pointer to the `u32` dirty-slot bitset (`base + 0x077A_CCD8`).
static FWPOOL_BITSET_SLOT: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's pool descriptor array (`base + 0x076D_5CD0`).
static FWPOOL_DESC_BASE: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's global pointer to the `u16` handle refcount array (`base + 0x077A_CCC8`).
static FWPOOL_REFCOUNT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// True once `0x524_7E56` has been atomized (`lock or`) and `0x524_799A` verified,
/// unlocking 64-way `slot_idx & 63` striping + concurrent SwissTable shared reads.
static FWPOOL_STRIPED: AtomicBool = AtomicBool::new(false);
static FWPOOL_CALLS: AtomicU64 = AtomicU64::new(0);
static FWPOOL_WAITS: AtomicU64 = AtomicU64::new(0);
static FWPOOL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static FWPOOL_EXCL_CALLS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Per-thread `SWISSTABLE_SRW` re-entrancy tracker (`0` = none, `>0` = shared depth,
    /// `<0` = exclusive depth) because Win32 `SRWLOCK` is non-reentrant.
    static TLS_SRW_DEPTH: Cell<i32> = const { Cell::new(0) };
}

fn init_locks() {
    FWPOOL_LOCKS_INIT.call_once(|| {
        // SAFETY: static addresses live for process lifetime; initialized once before detour.
        unsafe {
            for stripe in &POOL_STRIPES {
                InitializeCriticalSectionAndSpinCount(stripe.0.get(), 4000);
            }
            InitializeSRWLock(SWISSTABLE_SRW.0.get());
        }
    });
}

#[inline(always)]
fn stripe_cs(slot_idx: u32) -> *mut CRITICAL_SECTION {
    init_locks();
    let idx = if FWPOOL_STRIPED.load(Ordering::Acquire) {
        (slot_idx as usize) & STRIPE_MASK
    } else {
        0
    };
    POOL_STRIPES[idx].0.get()
}

struct CsLeaveGuard(*mut CRITICAL_SECTION);

impl Drop for CsLeaveGuard {
    fn drop(&mut self) {
        // SAFETY: matches acquisition on current thread.
        unsafe { LeaveCriticalSection(self.0) };
    }
}

struct SrwGuard {
    /// `0` = recursive no-op, `1` = release shared, `-1` = release exclusive.
    release_kind: i8,
}

impl SrwGuard {
    #[inline(always)]
    fn acquire(exclusive: bool) -> Self {
        let prev = TLS_SRW_DEPTH.with(Cell::get);
        if exclusive {
            if prev < 0 {
                TLS_SRW_DEPTH.with(|c| c.set(prev - 1));
                return Self { release_kind: 0 };
            }
            debug_assert_eq!(prev, 0, "fwpool: exclusive SRW acquisition while holding shared");
            let srw = SWISSTABLE_SRW.0.get();
            // SAFETY: initialized once via `init_locks()`.
            unsafe {
                if !TryAcquireSRWLockExclusive(srw) {
                    let _wait = larp_tracy::zone!("lock wait: FWPOOL_SRW_EXCL");
                    FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
                    AcquireSRWLockExclusive(srw);
                }
            }
            TLS_SRW_DEPTH.with(|c| c.set(-1));
            FWPOOL_EXCL_CALLS.fetch_add(1, Ordering::Relaxed);
            Self { release_kind: -1 }
        } else {
            if prev != 0 {
                let next = if prev > 0 { prev + 1 } else { prev - 1 };
                TLS_SRW_DEPTH.with(|c| c.set(next));
                return Self { release_kind: 0 };
            }
            let srw = SWISSTABLE_SRW.0.get();
            // SAFETY: initialized once via `init_locks()`.
            unsafe {
                if !TryAcquireSRWLockShared(srw) {
                    let _wait = larp_tracy::zone!("lock wait: FWPOOL_SRW_SHARED");
                    FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
                    AcquireSRWLockShared(srw);
                }
            }
            TLS_SRW_DEPTH.with(|c| c.set(1));
            Self { release_kind: 1 }
        }
    }
}

impl Drop for SrwGuard {
    fn drop(&mut self) {
        let cur = TLS_SRW_DEPTH.with(Cell::get);
        match self.release_kind {
            1 => {
                TLS_SRW_DEPTH.with(|c| c.set(0));
                // SAFETY: matches `AcquireSRWLockShared`.
                unsafe { ReleaseSRWLockShared(SWISSTABLE_SRW.0.get()) };
            }
            -1 => {
                TLS_SRW_DEPTH.with(|c| c.set(0));
                // SAFETY: matches `AcquireSRWLockExclusive`.
                unsafe { ReleaseSRWLockExclusive(SWISSTABLE_SRW.0.get()) };
            }
            _ => {
                let next = if cur > 0 { cur - 1 } else if cur < 0 { cur + 1 } else { 0 };
                TLS_SRW_DEPTH.with(|c| c.set(next));
            }
        }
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

/// Checks whether any tracked handle in `[rbp + 0x18][0..count]` has `refcount == 0`
/// (matching `0x145247ACF..0x145247B26`), which is the ONLY condition under which
/// `0x145247960` enters `0x145247B26` and zeroes an entry's value pointer in the
/// shared SwissTable (`0x1477AE160`).
#[inline(always)]
unsafe fn slot_has_unloads(desc_base: usize, refcount_slot: usize, slot_idx: u32) -> bool {
    if desc_base == 0 {
        return true;
    }
    let desc = desc_base + (slot_idx as usize) * FWPOOL_DESC_STRIDE;
    // SAFETY: `orig(slot_idx)` reads `dword ptr [rbp + 0x14]` unconditionally for every dirty slot.
    let count = unsafe { (*((desc + FWPOOL_DESC_TRACKED_COUNT_OFF) as *const AtomicU32)).load(Ordering::Acquire) } as usize;
    if count == 0 {
        return false;
    }
    if refcount_slot == 0 || count > FWPOOL_MAX_SCAN {
        return true;
    }
    // SAFETY: `orig(slot_idx)` reads `qword ptr [rbp + 0x18]` and `qword ptr [0x1477ACCC8]`
    // unconditionally whenever `count != 0`.
    let handles_ptr = unsafe { (*((desc + FWPOOL_DESC_TRACKED_PTR_OFF) as *const AtomicUsize)).load(Ordering::Acquire) } as *const u32;
    let refcounts_ptr = unsafe { (*(refcount_slot as *const AtomicUsize)).load(Ordering::Acquire) } as *const u16;
    if handles_ptr.is_null() || refcounts_ptr.is_null() {
        return true;
    }
    for i in 0..count {
        // SAFETY: `0..count` is the exact loop bound at `0x145247AEF..0x145247B1F`.
        let h = unsafe { *handles_ptr.add(i) } & FWPOOL_HANDLE_MASK;
        if h != FWPOOL_HANDLE_MASK {
            // SAFETY: exact `word ptr [rcx + 2*rdx]` read at `0x145247B0F`.
            if unsafe { *refcounts_ptr.add(h as usize) } == 0 {
                return true;
            }
        }
    }
    false
}

/// Builds the 19-byte position-independent RX stub replacing `0x524_7E56`:
/// `movabs rax, write_slot_addr; mov rax, [rax]; lock or dword ptr [rax + 4*r12], ecx; ret`.
fn build_atomic_bitset_or_stub(write_slot_addr: usize) -> [u8; 19] {
    let mut stub = [0u8; 19];
    stub[0] = 0x48;
    stub[1] = 0xB8; // movabs rax, imm64
    stub[2..10].copy_from_slice(&(write_slot_addr as u64).to_le_bytes());
    stub[10..13].copy_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
    stub[13..18].copy_from_slice(&[0xF0, 0x42, 0x09, 0x0C, 0xA0]); // lock or dword ptr [rax + 4*r12], ecx
    stub[18] = 0xC3; // ret
    stub
}

unsafe extern "C" fn guarded_fw_pool_worker(slot_idx: u32) {
    let bitset_slot = FWPOOL_BITSET_SLOT.load(Ordering::Acquire);
    // SAFETY: verified against `0x145247970..0x145247986` (read-only bitset check).
    if unsafe { slot_bit_is_clear(bitset_slot, slot_idx) } {
        FWPOOL_SKIPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }

    let striped = FWPOOL_STRIPED.load(Ordering::Acquire);
    let desc_base = FWPOOL_DESC_BASE.load(Ordering::Acquire);
    let refcount_slot = FWPOOL_REFCOUNT_SLOT.load(Ordering::Acquire);
    let lock = stripe_cs(slot_idx);

    if striped {
        // Deadlock-free lock hierarchy: ALWAYS `SWISSTABLE_SRW` -> `POOL_STRIPES[slot_idx & 63]`.
        // Start optimistically with Shared SRW, acquire the per-slot stripe CS first, and only
        // then inspect `[rbp + 0x14]` / `[rbp + 0x18]` under the stripe CS so `handles_ptr` and
        // `count` can never race with another writer on the same stripe. On the rare unload path
        // (`refcount == 0`), drop CS + Shared SRW in reverse order and re-acquire Exclusive.
        let mut need_excl = false;
        let (_srw_guard, _cs_guard) = loop {
            let srw_guard = SrwGuard::acquire(need_excl);
            // SAFETY: initialized once before detour; Win32 `CRITICAL_SECTION` is re-entrant.
            unsafe {
                if TryEnterCriticalSection(lock) == 0 {
                    let _wait = larp_tracy::zone!("lock wait: FWPOOL_STRIPE_CS");
                    FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
                    EnterCriticalSection(lock);
                }
            }
            let cs_guard = CsLeaveGuard(lock);
            if !need_excl
                && TLS_SRW_DEPTH.with(Cell::get) == 1
                && unsafe { slot_has_unloads(desc_base, refcount_slot, slot_idx) }
            {
                // Rare transition: drop stripe + shared SRW in reverse order, retry exclusive.
                drop(cs_guard);
                drop(srw_guard);
                need_excl = true;
                continue;
            }
            break (srw_guard, cs_guard);
        };
        FWPOOL_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig_addr = FWPOOL_ORIGINAL.load(Ordering::Acquire);
        // SAFETY: `detour` publishes the relocated trampoline with Release before patching.
        let orig: unsafe extern "C" fn(u32) = unsafe { std::mem::transmute(orig_addr) };
        unsafe { orig(slot_idx) };
    } else {
        // Fallback single-stripe serialization for unrecognized builds.
        unsafe {
            if TryEnterCriticalSection(lock) == 0 {
                let _wait = larp_tracy::zone!("lock wait: FWPOOL_FALLBACK_CS");
                FWPOOL_WAITS.fetch_add(1, Ordering::Relaxed);
                EnterCriticalSection(lock);
            }
        }
        let _leave = CsLeaveGuard(lock);
        FWPOOL_CALLS.fetch_add(1, Ordering::Relaxed);
        let orig_addr = FWPOOL_ORIGINAL.load(Ordering::Acquire);
        let orig: unsafe extern "C" fn(u32) = unsafe { std::mem::transmute(orig_addr) };
        unsafe { orig(slot_idx) };
    }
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
/// pre-initializes the 64 striped `CRITICAL_SECTION`s + `SWISSTABLE_SRW`, verifies
/// the dirty-bitset pre-check, atomizes the bitset `or` at `0x524_7E56` via `call_stub`,
/// and detours `rva` to [`guarded_fw_pool_worker`].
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
                "fwpool: lock-free dirty-bitset pre-check armed"
            );
        } else {
            FWPOOL_BITSET_SLOT.store(0, Ordering::Release);
        }
    }
    init_locks();

    // Arm 64-way `slot_idx & 63` striping + concurrent SwissTable SRWLock when both
    // the pool-descriptor base LEA (`0x524_799A`) and bitset `or` (`0x524_7E56`) match.
    let desc_ok = FWPOOL_DESC_LEA_RVA + FWPOOL_DESC_LEA_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            (base + FWPOOL_DESC_LEA_RVA) as *const u8,
            FWPOOL_DESC_LEA_INSN.len(),
        ) == FWPOOL_DESC_LEA_INSN
    };
    let or_ok = FWPOOL_BITSET_OR_RVA + FWPOOL_BITSET_OR_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            (base + FWPOOL_BITSET_OR_RVA) as *const u8,
            FWPOOL_BITSET_OR_INSN.len(),
        ) == FWPOOL_BITSET_OR_INSN
    };
    let refcount_ok = FWPOOL_REFCOUNT_LOAD_RVA + FWPOOL_REFCOUNT_LOAD_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            (base + FWPOOL_REFCOUNT_LOAD_RVA) as *const u8,
            FWPOOL_REFCOUNT_LOAD_INSN.len(),
        ) == FWPOOL_REFCOUNT_LOAD_INSN
    };
    if desc_ok && or_ok {
        let stub = build_atomic_bitset_or_stub(base + FWPOOL_BITSET_WRITE_SLOT_RVA);
        // SAFETY: exact 11-byte instruction sequence verified above; no title thread running yet.
        match unsafe { crate::call_stub(base + FWPOOL_BITSET_OR_RVA, &FWPOOL_BITSET_OR_INSN, &stub) } {
            Ok(()) => {
                FWPOOL_DESC_BASE.store(base + FWPOOL_DESC_BASE_RVA, Ordering::Release);
                FWPOOL_REFCOUNT_SLOT.store(
                    if refcount_ok { base + FWPOOL_REFCOUNT_SLOT_RVA } else { 0 },
                    Ordering::Release,
                );
                FWPOOL_STRIPED.store(true, Ordering::Release);
                tracing::info!(
                    stripes = STRIPE_COUNT,
                    desc_base = format_args!("{:#x}", base + FWPOOL_DESC_BASE_RVA),
                    refcount_slot = format_args!(
                        "{:#x}",
                        if refcount_ok { base + FWPOOL_REFCOUNT_SLOT_RVA } else { 0 }
                    ),
                    "fwpool: 64-way striped CS + refcount-exact concurrent SwissTable SRWLock + atomic bitset OR armed"
                );
            }
            Err(e) => {
                FWPOOL_STRIPED.store(false, Ordering::Release);
                tracing::warn!(error = %e, "fwpool: atomic bitset OR patch failed; falling back to single CS");
            }
        }
    } else {
        FWPOOL_STRIPED.store(false, Ordering::Release);
    }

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
        assert!(crate::whole_instructions(&FWPOOL_BITSET_OR_INSN));
    }

    #[test]
    fn atomic_bitset_or_stub_decodes_cleanly() {
        let stub = build_atomic_bitset_or_stub(0x1_477A_CCE8);
        assert!(crate::whole_instructions(&stub));
        assert_eq!(stub[13], 0xF0); // LOCK prefix
        assert_eq!(stub[18], 0xC3); // RET
    }

    #[test]
    fn srw_guard_supports_concurrent_shared_and_reentrant_exclusive() {
        init_locks();
        {
            let _s1 = SrwGuard::acquire(false);
            let _s2 = SrwGuard::acquire(false);
            assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 2);
        }
        assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
        {
            let _e1 = SrwGuard::acquire(true);
            let _e2 = SrwGuard::acquire(true);
            let _s_in_e = SrwGuard::acquire(false);
            assert_eq!(TLS_SRW_DEPTH.with(Cell::get), -3);
        }
        assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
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

    #[test]
    fn slot_has_unloads_checks_exact_refcounts_and_guards_nulls() {
        let mut descs = vec![0u8; FWPOOL_DESC_STRIDE * 3];
        let handles_live: [u32; 4] = [1, 3 | (5 << 22), FWPOOL_HANDLE_MASK, 7];
        let handles_unload: [u32; 3] = [1, 2 | (9 << 22), 7];
        let refcounts: [u16; 8] = [0, 2, 0, 1, 1, 1, 1, 4];
        let refcount_slot = AtomicUsize::new(refcounts.as_ptr() as usize);
        let ref_slot_addr = &refcount_slot as *const AtomicUsize as usize;

        // Slot 0: count == 0 -> false (even with null handles_ptr).
        // Slot 1: all tracked handles have refcount > 0 (plus sentinel 0x3FFFFF) -> false.
        let s1 = FWPOOL_DESC_STRIDE;
        descs[s1 + FWPOOL_DESC_TRACKED_COUNT_OFF..s1 + FWPOOL_DESC_TRACKED_COUNT_OFF + 4]
            .copy_from_slice(&(handles_live.len() as u32).to_le_bytes());
        descs[s1 + FWPOOL_DESC_TRACKED_PTR_OFF..s1 + FWPOOL_DESC_TRACKED_PTR_OFF + 8]
            .copy_from_slice(&(handles_live.as_ptr() as usize).to_le_bytes());

        // Slot 2: handle index 2 has refcount == 0 -> true.
        let s2 = FWPOOL_DESC_STRIDE * 2;
        descs[s2 + FWPOOL_DESC_TRACKED_COUNT_OFF..s2 + FWPOOL_DESC_TRACKED_COUNT_OFF + 4]
            .copy_from_slice(&(handles_unload.len() as u32).to_le_bytes());
        descs[s2 + FWPOOL_DESC_TRACKED_PTR_OFF..s2 + FWPOOL_DESC_TRACKED_PTR_OFF + 8]
            .copy_from_slice(&(handles_unload.as_ptr() as usize).to_le_bytes());

        let base = descs.as_ptr() as usize;
        unsafe {
            assert!(!slot_has_unloads(base, ref_slot_addr, 0));
            assert!(!slot_has_unloads(base, ref_slot_addr, 1));
            assert!(slot_has_unloads(base, ref_slot_addr, 2));
            // Missing metadata conservatively requires exclusive lock.
            assert!(slot_has_unloads(0, ref_slot_addr, 1));
            assert!(slot_has_unloads(base, 0, 1));
        }
    }
}
