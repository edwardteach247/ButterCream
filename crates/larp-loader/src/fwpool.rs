//! Windows striped `CRITICAL_SECTION` + adaptive-spin distributed RWLock detour
//! on `title+0x5247960` (`unsafe extern "C" fn(slot_idx: u32)`), replacing the
//! single global `FWPOOL_CS` bottleneck and Win32 `SRWLOCK` kernel-park convoy
//! (`1.32 s` / `24,909` waits in Wave A `infgpu`) with:
//! 1. Lock-free dirty-slot bitset pre-check (`FWPOOL_BITSET_SLOT_RVA`, `RVA 0x077A_CCD8`)
//!    plus lock-free zero-work pre-check (`load_count == 0 && tracked_count == 0`).
//! 2. Atomic `lock or` patch on the shared bitset word write at `FWPOOL_BITSET_OR_RVA` (`RVA 0x0524_7E56`)
//!    (`or dword ptr [rax + 4*r12], ecx` on `FWPOOL_BITSET_WRITE_SLOT_RVA`), making disjoint
//!    `slot_idx` workers 100% race-free even within the same 32-slot word!
//! 3. 256 cache-line-aligned per-pool `CRITICAL_SECTION` stripes (`slot_idx & 255`)
//!    protecting each `0x58`-byte pool descriptor (`FWPOOL_DESC_BASE_RVA`, `RVA 0x076D_5CD0`),
//!    giving 8 concurrent 32-slot chunks (`8 * 32 = 256`) 100% disjoint stripes.
//! 4. Adaptive-spin + two-epoch `WaitOnAddress` distributed per-thread RWLock
//!    protecting the global SwissTable (`FWPOOL_SWISSTABLE_RVA`, `RVA 0x077A_E160`)
//!    and `g_archetypeManager` cross-bucket unload tables:
//!    - Uncontended concurrent reads (`*(pool_desc + 0x14) == 0` or no zero-ref
//!      handles) stamp only the calling thread's own 64-byte-padded
//!      `PaddedReaderSlot` (`SeqCst` Dekker check against `WRITER.active`) —
//!      zero cross-core cache-line writes and zero `ntdll` calls on the hot path.
//!      (A plain seqlock is unsound here because `orig(slot_idx)` is an opaque,
//!      side-effecting guest function that mutates `pool_desc` and the global
//!      bitset while probing SwissTable slots zeroed by Loop 2 at `0x5247B36`
//!      and freed/rehashed by `0x9DCAC0`/`0x26764E0`, so speculative retry
//!      could dereference null/freed pointers or duplicate side effects.)
//!    - Non-blocking pre-probe (`TryEnterCriticalSection`) inspects
//!      `slot_has_unloads` before taking the global RWLock so unloading slots
//!      request Exclusive directly (eliminating the `Shared -> drop -> Exclusive`
//!      double-wait convoy) and non-unloading slots complete in one wait-free step.
//!    - Contended readers and exclusive writers adaptively spin (`1..=256` pauses)
//!      before parking via `WaitOnAddress` on separate reader/writer epochs,
//!      eliminating Win32 `SRWLOCK`'s zero-spin kernel-park and sleeping-reader
//!      convoy. Overflow beyond 128 simultaneous threads uses an atomic overflow
//!      reader counter with `WaitOnAddress` writer drain.
//!    - Contended upgrade and stripe waits use exponential `spin_loop` backoff
//!      (`1..=64`) + `WaitOnAddress` instead of bare `SwitchToThread()` loops.
//!
//! Kill-switch: `LARP_NO_FWPOOL_GUARD=1` (or `VICTORY_NO_FWPOOL_GUARD=1`).

use std::cell::{Cell, UnsafeCell};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Once, OnceLock};

use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress, LoadLibraryA};
use windows_sys::Win32::System::Threading::{
    CRITICAL_SECTION, EnterCriticalSection, InitializeCriticalSectionAndSpinCount,
    LeaveCriticalSection, SwitchToThread, TryEnterCriticalSection,
};

use larp_titledb::rvadb::recomp::fwpool::{
    FWPOOL_BITSET_OR_RVA, FWPOOL_BITSET_WRITE_SLOT_RVA, FWPOOL_DESC_BASE_RVA, FWPOOL_DESC_LEA_RVA,
    FWPOOL_REFCOUNT_LOAD_RVA, FWPOOL_REFCOUNT_SLOT_RVA, FWPOOL_RVA as DB_FWPOOL_RVA,
};
use larp_titledb::rvadb::resolve_rva;

pub const NO_FWPOOL_GUARD_ENV: &str = "LARP_NO_FWPOOL_GUARD";
pub const FWPOOL_RVA: usize = DB_FWPOOL_RVA;
pub const FWPOOL_PROLOGUE: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x48,
];
/// Verified 7-byte instruction at `FWPOOL_BITSET_LOAD_RVA` (`RVA 0x0524_7970`, `target + 16`):
/// `mov rax, qword ptr [rip + 0x0256_5361]` -> loads read-only dirty-slot bitset pointer
/// from `FWPOOL_BITSET_SLOT_RVA` (`RVA 0x077A_CCD8`). When bit `slot_idx` is 0, `FWPOOL_RVA`
/// immediately returns without touching any state, so checking this bit lock-free avoids >95%
/// of lock acquisitions.
const FWPOOL_BITSET_LOAD_INSN: [u8; 7] = [0x48, 0x8B, 0x05, 0x61, 0x53, 0x56, 0x02];
const FWPOOL_BITSET_RIP_DISP: usize = 0x0256_5361;

/// Verified `lea rdx, [rip + 0x0248_E32F]` at `FWPOOL_DESC_LEA_RVA` (`RVA 0x0524_799A`):
/// pool descriptor base `FWPOOL_DESC_BASE_RVA` (`RVA 0x076D_5CD0`, `0x58` bytes per `slot_idx`,
/// `rbp = pool_base + slot_idx*0x58 + 8`). `[rbp + 0x14]` (`+0x1C`) is the tracked-handle
/// count and `[rbp + 0x18]` (`+0x20`) is the `*const u32` tracked-handle array; Loop 2
/// (`RVA 0x0524_7B26`) ONLY enters the SwissTable unload/null-store path when some handle
/// `(h & 0x3FFFFF) != 0x3FFFFF` has `refcount_array[h & 0x3FFFFF] == 0`
/// (`mov rcx, [rip + 0x0256_51B9]` at `FWPOOL_REFCOUNT_LOAD_RVA`, pointing to
/// `FWPOOL_REFCOUNT_SLOT_RVA`, `RVA 0x077A_CCC8`).
const FWPOOL_DESC_LEA_INSN: [u8; 7] = [0x48, 0x8D, 0x15, 0x2F, 0xE3, 0x48, 0x02];
const FWPOOL_DESC_STRIDE: usize = 0x58;
const FWPOOL_DESC_TRACKED_COUNT_OFF: usize = 0x08 + 0x14; // `rbp + 0x14`
const FWPOOL_DESC_TRACKED_PTR_OFF: usize = 0x08 + 0x18; // `rbp + 0x18`
const FWPOOL_DESC_LOAD_COUNT_OFF: usize = 0x08 + 0x38; // `rbp + 0x38`
/// Verified `mov edi, dword ptr [rbp + 0x38]` at `FWPOOL_DESC_LEA_RVA + 0x17`
/// (`RVA 0x0524_79B1`) and `cmp dword ptr [rbp + 0x14], 0` at
/// `FWPOOL_DESC_LEA_RVA + 0x135` (`RVA 0x0524_7ACF`): when BOTH counts are `0`,
/// `orig(slot_idx)` skips Loop 1 and Loop 2, writes `0` back to `[rbp + 0x38]`,
/// and returns immediately with zero side effects.
const FWPOOL_LOAD_COUNT_REL: usize = 0x17;
const FWPOOL_LOAD_COUNT_INSN: [u8; 3] = [0x8B, 0x7D, 0x38];
const FWPOOL_TRACKED_CMP_REL: usize = 0x135;
const FWPOOL_TRACKED_CMP_INSN: [u8; 4] = [0x83, 0x7D, 0x14, 0x00];
const FWPOOL_REFCOUNT_LOAD_INSN: [u8; 7] = [0x48, 0x8B, 0x0D, 0xB9, 0x51, 0x56, 0x02];
const FWPOOL_HANDLE_MASK: u32 = 0x3F_FFFF;
const FWPOOL_MAX_SCAN: usize = 4096;

/// Verified 11-byte sequence at `FWPOOL_BITSET_OR_RVA` (`RVA 0x0524_7E56`):
/// `mov rax, qword ptr [rip + 0x0256_4E8B]` (`FWPOOL_BITSET_WRITE_SLOT_RVA`, `RVA 0x077A_CCE8`)
/// `or dword ptr [rax + 4*r12], ecx` (non-atomic bitset word RMW!)
/// Replaced via `call_stub` with an atomic `lock or dword ptr [rax + 4*r12], ecx`
/// so all 256 `slot_idx & 255` stripes run 100% concurrently with zero bitset races.
const FWPOOL_BITSET_OR_INSN: [u8; 11] = [
    0x48, 0x8B, 0x05, 0x8B, 0x4E, 0x56, 0x02, // mov rax, [rip + 0x02564E8B]
    0x42, 0x09, 0x0C, 0xA0, // or dword ptr [rax + 4*r12], ecx
];

const STRIPE_COUNT: usize = 256;
const STRIPE_MASK: usize = STRIPE_COUNT - 1;
const READER_SLOT_COUNT: usize = 128;
const SLOT_UNCLAIMED: u16 = u16::MAX;
const SLOT_OVERFLOW: u16 = u16::MAX - 1;
const READ_MODE_NONE: u8 = 0;
const READ_MODE_FAST: u8 = 1;
const READ_MODE_OVERFLOW: u8 = 2;
const OVERFLOW_PARKED_BIT: u32 = 1u32 << 31;
const OVERFLOW_COUNT_MASK: u32 = !OVERFLOW_PARKED_BIT;
const MAX_BACKOFF_PAUSES: u32 = 64;
const MAX_LOCK_SPIN_PAUSES: u32 = 256;
const WAIT_TIMEOUT_MS: u32 = 1;

struct SynchApi {
    wait: Option<unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32>,
    wake_single: Option<unsafe extern "system" fn(*const c_void)>,
    wake_all: Option<unsafe extern "system" fn(*const c_void)>,
}

fn synch_api() -> &'static SynchApi {
    static API: OnceLock<SynchApi> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: standard Windows API-set DLL resolution; fails closed to `SwitchToThread`.
        unsafe {
            let dll = c"api-ms-win-core-synch-l1-2-0.dll".as_ptr().cast::<u8>();
            let mut h = GetModuleHandleA(dll);
            if h.is_null() {
                h = LoadLibraryA(dll);
            }
            if h.is_null() {
                return SynchApi { wait: None, wake_single: None, wake_all: None };
            }
            let wait = GetProcAddress(h, c"WaitOnAddress".as_ptr().cast::<u8>()).map(|f| {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32,
                >(f)
            });
            let wake_single = GetProcAddress(h, c"WakeByAddressSingle".as_ptr().cast::<u8>()).map(|f| {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(*const c_void),
                >(f)
            });
            let wake_all = GetProcAddress(h, c"WakeByAddressAll".as_ptr().cast::<u8>()).map(|f| {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(*const c_void),
                >(f)
            });
            SynchApi { wait, wake_single, wake_all }
        }
    })
}

#[inline]
fn wait_on_address_u32(atom: &AtomicU32, expected: u32, timeout_ms: u32) {
    if let Some(wait_fn) = synch_api().wait {
        // SAFETY: `atom` and `expected` are aligned 4-byte values live for the call.
        unsafe {
            let _ = wait_fn(
                (atom as *const AtomicU32).cast::<c_void>(),
                (&expected as *const u32).cast::<c_void>(),
                std::mem::size_of::<u32>(),
                timeout_ms,
            );
        }
    } else {
        // SAFETY: fallback yield when `WaitOnAddress` is unavailable.
        unsafe { SwitchToThread() };
    }
}

#[inline]
fn wake_single_u32(atom: &AtomicU32) {
    if let Some(wake_fn) = synch_api().wake_single {
        // SAFETY: `atom` is a valid live `AtomicU32`.
        unsafe { wake_fn((atom as *const AtomicU32).cast::<c_void>()) };
    }
}

#[inline]
fn wake_all_u32(atom: &AtomicU32) {
    if let Some(wake_fn) = synch_api().wake_all {
        // SAFETY: `atom` is a valid live `AtomicU32`.
        unsafe { wake_fn((atom as *const AtomicU32).cast::<c_void>()) };
    }
}

#[inline(always)]
fn spin_pauses(count: u32) {
    for _ in 0..count {
        core::hint::spin_loop();
    }
}

#[cold]
#[inline(never)]
fn wait_while_nonzero_u32(atom: &AtomicU32) {
    let mut pauses = 1u32;
    loop {
        let val = atom.load(Ordering::Acquire);
        if val == 0 {
            return;
        }
        if pauses <= MAX_BACKOFF_PAUSES {
            spin_pauses(pauses);
            pauses <<= 1;
        } else {
            wait_on_address_u32(atom, val, WAIT_TIMEOUT_MS);
        }
    }
}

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

#[repr(C, align(64))]
struct PaddedCriticalSection {
    cs: UnsafeCell<CRITICAL_SECTION>,
    /// Incremented when releasing or starting an upgrade while `waiters > 0`.
    epoch: AtomicU32,
    /// Threads currently waiting in `WaitOnAddress` on `epoch`.
    waiters: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<PaddedCriticalSection>() == 64);

// SAFETY: `CRITICAL_SECTION` is explicitly designed for concurrent access from
// any thread once initialized in-place at a fixed static address.
unsafe impl Send for PaddedCriticalSection {}
unsafe impl Sync for PaddedCriticalSection {}

#[repr(C, align(64))]
struct PaddedReaderSlot {
    /// `0` = idle, `1` = active fast-path reader, `2` = writer parked on this slot.
    active: AtomicU32,
    claimed: AtomicBool,
}

const _: () = assert!(std::mem::size_of::<PaddedReaderSlot>() == 64);

#[repr(C, align(64))]
struct WriterControl {
    /// `0` = free, `1` = exclusive writer active (draining readers or executing).
    active: AtomicU32,
    /// Count of re-entrant threads currently upgrading `Shared -> Exclusive` while
    /// holding an outer stripe `CRITICAL_SECTION`.
    upgrade_waiters: AtomicU32,
    /// Overflow shared readers when all `128` `READER_SLOTS` are claimed:
    /// low 31 bits = active reader count, bit 31 (`OVERFLOW_PARKED_BIT`) = writer parked.
    overflow_readers: AtomicU32,
    _pad: u32,
    /// Upper bound (exclusive) of claimed `READER_SLOTS` indices (`0..=READER_SLOT_COUNT`).
    high_water: AtomicUsize,
    /// Monotonic count incremented on every exclusive writer release so the
    /// non-blocking pre-probe detects concurrent Loop 2 mutations without locking.
    release_seq: AtomicU64,
}

const _: () = assert!(std::mem::size_of::<WriterControl>() == 64);

#[repr(C, align(64))]
struct WaitQueues {
    /// Exclusive writers parked in `WaitOnAddress` on `writer_epoch`.
    writer_waiters: AtomicU32,
    /// Incremented by `release_exclusive` when waking a waiting writer.
    writer_epoch: AtomicU32,
    /// Shared readers parked in `WaitOnAddress` on `reader_epoch`.
    reader_waiters: AtomicU32,
    /// Incremented by `release_exclusive` when waking waiting readers.
    reader_epoch: AtomicU32,
}

const _: () = assert!(std::mem::size_of::<WaitQueues>() == 64);

const fn zero_cs() -> PaddedCriticalSection {
    // SAFETY: zero-initialized in `.bss`; initialized once via `FWPOOL_LOCKS_INIT`
    // before first use, never moved.
    PaddedCriticalSection {
        cs: UnsafeCell::new(unsafe { std::mem::zeroed() }),
        epoch: AtomicU32::new(0),
        waiters: AtomicU32::new(0),
    }
}

const fn zero_reader_slot() -> PaddedReaderSlot {
    PaddedReaderSlot {
        active: AtomicU32::new(0),
        claimed: AtomicBool::new(false),
    }
}

static POOL_STRIPES: [PaddedCriticalSection; STRIPE_COUNT] = [const { zero_cs() }; STRIPE_COUNT];
static READER_SLOTS: [PaddedReaderSlot; READER_SLOT_COUNT] =
    [const { zero_reader_slot() }; READER_SLOT_COUNT];
static WRITER: WriterControl = WriterControl {
    active: AtomicU32::new(0),
    upgrade_waiters: AtomicU32::new(0),
    overflow_readers: AtomicU32::new(0),
    _pad: 0,
    high_water: AtomicUsize::new(0),
    release_seq: AtomicU64::new(0),
};
static WAITS: WaitQueues = WaitQueues {
    writer_waiters: AtomicU32::new(0),
    writer_epoch: AtomicU32::new(0),
    reader_waiters: AtomicU32::new(0),
    reader_epoch: AtomicU32::new(0),
};
static FWPOOL_LOCKS_INIT: Once = Once::new();
static FWPOOL_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's global pointer to the `u32` dirty-slot bitset (`FWPOOL_BITSET_SLOT_RVA`, `RVA 0x077A_CCD8`).
static FWPOOL_BITSET_SLOT: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's pool descriptor array (`FWPOOL_DESC_BASE_RVA`, `RVA 0x076D_5CD0`).
static FWPOOL_DESC_BASE: AtomicUsize = AtomicUsize::new(0);
/// Address of the title's global pointer to the `u16` handle refcount array (`FWPOOL_REFCOUNT_SLOT_RVA`, `RVA 0x077A_CCC8`).
static FWPOOL_REFCOUNT_SLOT: AtomicUsize = AtomicUsize::new(0);
/// True once `0x524_79B1` (`mov edi, [rbp+0x38]`) and `0x524_7ACF` (`cmp [rbp+0x14], 0`)
/// are verified, unlocking the lock-free zero-work dirty-slot pre-check.
static FWPOOL_LOAD_COUNT_OK: AtomicBool = AtomicBool::new(false);
/// True once `0x524_7E56` has been atomized (`lock or`) and `0x524_799A` verified,
/// unlocking 256-way `slot_idx & 255` striping + concurrent SwissTable shared reads.
static FWPOOL_STRIPED: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "diagnostics")]
#[repr(align(64))]
struct PaddedAtomicU64(AtomicU64);

#[cfg(feature = "diagnostics")]
static FWPOOL_CALLS: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
#[cfg(feature = "diagnostics")]
static FWPOOL_WAITS: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
#[cfg(feature = "diagnostics")]
static FWPOOL_SKIPPED: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));
#[cfg(feature = "diagnostics")]
static FWPOOL_EXCL_CALLS: PaddedAtomicU64 = PaddedAtomicU64(AtomicU64::new(0));

#[inline(always)]
fn inc_calls() {
    #[cfg(feature = "diagnostics")]
    FWPOOL_CALLS.0.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
fn inc_waits() {
    #[cfg(feature = "diagnostics")]
    FWPOOL_WAITS.0.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
fn inc_skipped() {
    #[cfg(feature = "diagnostics")]
    FWPOOL_SKIPPED.0.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
fn inc_excl_calls() {
    #[cfg(feature = "diagnostics")]
    FWPOOL_EXCL_CALLS.0.fetch_add(1, Ordering::Relaxed);
}

struct SlotReleaser(Cell<u16>);

impl Drop for SlotReleaser {
    fn drop(&mut self) {
        let idx = self.0.get() as usize;
        if idx < READER_SLOT_COUNT {
            let slot = &READER_SLOTS[idx];
            if slot.active.swap(0, Ordering::SeqCst) == 2 {
                wake_single_u32(&slot.active);
            }
            slot.claimed.store(false, Ordering::Release);
            let _ = TLS_READER_SLOT.try_with(|c| c.set(SLOT_UNCLAIMED));
        }
    }
}

thread_local! {
    /// Per-thread RWLock re-entrancy tracker (`0` = none, `>0` = shared depth,
    /// `<0` = exclusive depth).
    static TLS_SRW_DEPTH: Cell<i32> = const { Cell::new(0) };
    /// Claimed `READER_SLOTS` index, `SLOT_UNCLAIMED`, or `SLOT_OVERFLOW`.
    static TLS_READER_SLOT: Cell<u16> = const { Cell::new(SLOT_UNCLAIMED) };
    /// How this thread's outermost shared hold is tracked:
    /// `READ_MODE_NONE` (0), `READ_MODE_FAST` (1), or `READ_MODE_OVERFLOW` (2).
    static TLS_READ_MODE: Cell<u8> = const { Cell::new(READ_MODE_NONE) };
    /// Releases the claimed slot on thread exit; touched only once on the cold claim path.
    static TLS_SLOT_RELEASER: SlotReleaser = SlotReleaser(Cell::new(SLOT_UNCLAIMED));
}

#[cold]
#[inline(never)]
fn claim_reader_slot() -> u16 {
    for (i, slot) in READER_SLOTS.iter().enumerate() {
        if !slot.claimed.load(Ordering::Relaxed)
            && slot
                .claimed
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            // Publish `high_water >= i + 1` before this slot can ever store `active = 1`
            // so any concurrent writer either scans this slot or was already visible in `WRITER.active`.
            WRITER.high_water.fetch_max(i + 1, Ordering::SeqCst);
            let idx = i as u16;
            if TLS_SLOT_RELEASER.try_with(|r| r.0.set(idx)).is_err() {
                slot.claimed.store(false, Ordering::Release);
                return SLOT_OVERFLOW;
            }
            TLS_READER_SLOT.with(|c| c.set(idx));
            return idx;
        }
    }
    TLS_READER_SLOT.with(|c| c.set(SLOT_OVERFLOW));
    SLOT_OVERFLOW
}

/// Non-blocking distributed shared acquisition (`SeqCst` Dekker check against
/// `WRITER.active`). Returns `READ_MODE_FAST` (1), `READ_MODE_OVERFLOW` (2),
/// or `READ_MODE_NONE` (0) when an exclusive writer is active.
#[inline(always)]
fn try_acquire_shared_unlocked() -> u8 {
    if WRITER.active.load(Ordering::Acquire) != 0 {
        return READ_MODE_NONE;
    }
    let mut idx = TLS_READER_SLOT.with(Cell::get);
    if idx >= READER_SLOT_COUNT as u16 {
        if idx == SLOT_UNCLAIMED {
            idx = claim_reader_slot();
        }
        if idx >= READER_SLOT_COUNT as u16 {
            return if try_acquire_overflow_read() {
                READ_MODE_OVERFLOW
            } else {
                READ_MODE_NONE
            };
        }
    }
    let slot = &READER_SLOTS[idx as usize];
    let prev = slot.active.swap(1, Ordering::SeqCst);
    debug_assert_eq!(prev, 0, "fwpool: fast reader slot already active on same thread");
    if WRITER.active.load(Ordering::SeqCst) != 0 {
        if slot.active.swap(0, Ordering::SeqCst) == 2 {
            wake_single_u32(&slot.active);
        }
        return READ_MODE_NONE;
    }
    READ_MODE_FAST
}

#[cold]
#[inline(never)]
fn try_acquire_overflow_read() -> bool {
    WRITER.overflow_readers.fetch_add(1, Ordering::SeqCst);
    if WRITER.active.load(Ordering::SeqCst) != 0 {
        release_overflow_read();
        return false;
    }
    true
}

#[inline(always)]
fn release_fast_read() {
    let idx = TLS_READER_SLOT.with(Cell::get) as usize;
    debug_assert!(idx < READER_SLOT_COUNT, "fwpool: release_fast_read without slot");
    let slot = &READER_SLOTS[idx];
    if slot.active.swap(0, Ordering::SeqCst) == 2 {
        wake_single_u32(&slot.active);
    }
}

#[cold]
#[inline(never)]
fn release_overflow_read() {
    let mut cur = WRITER.overflow_readers.load(Ordering::Relaxed);
    loop {
        let count = cur & OVERFLOW_COUNT_MASK;
        debug_assert!(count > 0, "fwpool: overflow reader count underflow");
        let next_count = count - 1;
        let parked = (cur & OVERFLOW_PARKED_BIT) != 0;
        let next = if next_count == 0 {
            0
        } else {
            next_count | (cur & OVERFLOW_PARKED_BIT)
        };
        match WRITER.overflow_readers.compare_exchange_weak(
            cur,
            next,
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                if next_count == 0 && parked {
                    wake_all_u32(&WRITER.overflow_readers);
                }
                return;
            }
            Err(actual) => cur = actual,
        }
    }
}

#[inline(always)]
fn release_current_shared() {
    match TLS_READ_MODE.with(|c| c.replace(READ_MODE_NONE)) {
        READ_MODE_FAST => release_fast_read(),
        READ_MODE_OVERFLOW => release_overflow_read(),
        _ => debug_assert!(false, "fwpool: release_current_shared without active read mode"),
    }
}

struct ReaderWaiterGuard;

impl ReaderWaiterGuard {
    #[inline]
    fn enter() -> Self {
        WAITS.reader_waiters.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for ReaderWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        WAITS.reader_waiters.fetch_sub(1, Ordering::Release);
    }
}

struct WriterWaiterGuard;

impl WriterWaiterGuard {
    #[inline]
    fn enter() -> Self {
        WAITS.writer_waiters.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for WriterWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        WAITS.writer_waiters.fetch_sub(1, Ordering::Release);
    }
}

#[cold]
#[inline(never)]
fn acquire_shared_slow() -> u8 {
    let _wait = larp_tracy::zone!("lock wait: FWPOOL_SRW_SHARED");
    inc_waits();
    let mut pauses = 1u32;
    while pauses <= MAX_LOCK_SPIN_PAUSES {
        if WRITER.active.load(Ordering::Relaxed) == 0 {
            let mode = try_acquire_shared_unlocked();
            if mode != READ_MODE_NONE {
                return mode;
            }
        }
        spin_pauses(pauses);
        pauses <<= 1;
    }
    let _waiter = ReaderWaiterGuard::enter();
    loop {
        let mode = try_acquire_shared_unlocked();
        if mode != READ_MODE_NONE {
            return mode;
        }
        let ep = WAITS.reader_epoch.load(Ordering::SeqCst);
        if WRITER.active.load(Ordering::SeqCst) == 0 {
            continue;
        }
        wait_on_address_u32(&WAITS.reader_epoch, ep, WAIT_TIMEOUT_MS);
    }
}

#[cold]
#[inline(never)]
fn wake_all_stripe_waiters() {
    for stripe in &POOL_STRIPES {
        if stripe.waiters.load(Ordering::SeqCst) != 0 {
            stripe.epoch.fetch_add(1, Ordering::Release);
            wake_all_u32(&stripe.epoch);
        }
    }
}

#[cold]
#[inline(never)]
fn drain_all_readers() {
    let n = WRITER.high_water.load(Ordering::SeqCst).min(READER_SLOT_COUNT);
    for slot in &READER_SLOTS[..n] {
        if slot.active.load(Ordering::SeqCst) == 0 {
            continue;
        }
        let mut pauses = 1u32;
        loop {
            let state = slot.active.load(Ordering::SeqCst);
            if state == 0 {
                break;
            }
            if pauses <= MAX_BACKOFF_PAUSES {
                spin_pauses(pauses);
                pauses <<= 1;
            } else if state == 2
                || slot
                    .active
                    .compare_exchange(1, 2, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                wait_on_address_u32(&slot.active, 2, WAIT_TIMEOUT_MS);
            }
        }
    }
    if (WRITER.overflow_readers.load(Ordering::SeqCst) & OVERFLOW_COUNT_MASK) != 0 {
        drain_overflow_readers();
    }
}

#[cold]
#[inline(never)]
fn drain_overflow_readers() {
    let mut pauses = 1u32;
    loop {
        let cur = WRITER.overflow_readers.load(Ordering::SeqCst);
        let count = cur & OVERFLOW_COUNT_MASK;
        if count == 0 {
            if (cur & OVERFLOW_PARKED_BIT) != 0 {
                let _ = WRITER.overflow_readers.compare_exchange(
                    cur,
                    0,
                    Ordering::SeqCst,
                    Ordering::Relaxed,
                );
            }
            return;
        }
        if pauses <= MAX_BACKOFF_PAUSES {
            spin_pauses(pauses);
            pauses <<= 1;
        } else {
            let marked = cur | OVERFLOW_PARKED_BIT;
            if (cur & OVERFLOW_PARKED_BIT) != 0
                || WRITER
                    .overflow_readers
                    .compare_exchange(cur, marked, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                wait_on_address_u32(&WRITER.overflow_readers, marked, WAIT_TIMEOUT_MS);
            }
        }
    }
}

#[inline(always)]
fn release_exclusive() {
    WRITER.release_seq.fetch_add(1, Ordering::Release);
    WRITER.active.store(0, Ordering::SeqCst);
    if WAITS.writer_waiters.load(Ordering::SeqCst) != 0 {
        WAITS.writer_epoch.fetch_add(1, Ordering::SeqCst);
        wake_single_u32(&WAITS.writer_epoch);
    } else if WAITS.reader_waiters.load(Ordering::SeqCst) != 0 {
        WAITS.reader_epoch.fetch_add(1, Ordering::SeqCst);
        wake_all_u32(&WAITS.reader_epoch);
    }
}

#[cold]
#[inline(never)]
fn enter_exclusive_from_unlocked(is_upgrade: bool) {
    if WRITER
        .active
        .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
        .is_err()
    {
        let _wait = if is_upgrade {
            larp_tracy::zone!("lock wait: FWPOOL_SRW_UPGRADE")
        } else {
            larp_tracy::zone!("lock wait: FWPOOL_SRW_EXCL")
        };
        inc_waits();
        let mut pauses = 1u32;
        let mut acquired = false;
        while pauses <= MAX_LOCK_SPIN_PAUSES {
            if WRITER.active.load(Ordering::Relaxed) == 0
                && WRITER
                    .active
                    .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                acquired = true;
                break;
            }
            spin_pauses(pauses);
            pauses <<= 1;
        }
        if !acquired {
            let _waiter = WriterWaiterGuard::enter();
            loop {
                if WRITER.active.load(Ordering::Relaxed) == 0
                    && WRITER
                        .active
                        .compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed)
                        .is_ok()
                {
                    break;
                }
                let ep = WAITS.writer_epoch.load(Ordering::SeqCst);
                if WRITER.active.load(Ordering::SeqCst) == 0 {
                    continue;
                }
                wait_on_address_u32(&WAITS.writer_epoch, ep, WAIT_TIMEOUT_MS);
            }
            // `_waiter` drops immediately on winning `WRITER.active` before draining readers.
        }
    }
    drain_all_readers();
}

fn init_locks() {
    FWPOOL_LOCKS_INIT.call_once(|| {
        // SAFETY: static addresses live for process lifetime; initialized once before detour.
        unsafe {
            for stripe in &POOL_STRIPES {
                InitializeCriticalSectionAndSpinCount(stripe.cs.get(), 4000);
            }
        }
    });
}

/// Returns the stripe entry for `slot_idx`.
/// `init_locks()` runs once in [`install`] before the detour is placed.
#[inline(always)]
fn stripe_entry(slot_idx: u32, striped: bool) -> &'static PaddedCriticalSection {
    debug_assert!(FWPOOL_LOCKS_INIT.is_completed(), "fwpool: locks not initialized before use");
    let idx = if striped {
        (slot_idx as usize) & STRIPE_MASK
    } else {
        0
    };
    &POOL_STRIPES[idx]
}

struct StripeWaiterGuard(&'static PaddedCriticalSection);

impl StripeWaiterGuard {
    #[inline]
    fn enter(stripe: &'static PaddedCriticalSection) -> Self {
        stripe.waiters.fetch_add(1, Ordering::SeqCst);
        Self(stripe)
    }
}

impl Drop for StripeWaiterGuard {
    #[inline]
    fn drop(&mut self) {
        self.0.waiters.fetch_sub(1, Ordering::Release);
    }
}

struct CsLeaveGuard(&'static PaddedCriticalSection);

impl Drop for CsLeaveGuard {
    #[inline(always)]
    fn drop(&mut self) {
        // SAFETY: matches acquisition on current thread.
        unsafe { LeaveCriticalSection(self.0.cs.get()) };
        if self.0.waiters.load(Ordering::SeqCst) != 0 {
            self.0.epoch.fetch_add(1, Ordering::Release);
            wake_all_u32(&self.0.epoch);
        }
    }
}

/// Zero-sized RAII guard tracking distributed RWLock ownership in `TLS_SRW_DEPTH`
/// so an inner frame can upgrade `Shared -> Exclusive` (`+d -> -d`) and the
/// outermost drop automatically releases the exclusive writer state.
struct SrwGuard;

impl SrwGuard {
    /// Non-blocking shared acquisition from `TLS_SRW_DEPTH == 0` (used by the
    /// `acquire_striped_locks` pre-probe so it never blocks while holding a stripe CS).
    #[inline(always)]
    fn try_acquire_shared_fast() -> Option<Self> {
        debug_assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
        let mode = try_acquire_shared_unlocked();
        if mode != READ_MODE_NONE {
            TLS_READ_MODE.with(|c| c.set(mode));
            TLS_SRW_DEPTH.with(|c| c.set(1));
            Some(Self)
        } else {
            None
        }
    }

    #[inline(always)]
    fn acquire(exclusive: bool) -> Self {
        let prev = TLS_SRW_DEPTH.with(Cell::get);
        if exclusive {
            if prev < 0 {
                TLS_SRW_DEPTH.with(|c| c.set(prev - 1));
                return Self;
            }
            if prev > 0 {
                Self::upgrade_shared_to_exclusive();
                TLS_SRW_DEPTH.with(|c| c.set(-prev - 1));
                return Self;
            }
            enter_exclusive_from_unlocked(false);
            TLS_READ_MODE.with(|c| c.set(READ_MODE_NONE));
            TLS_SRW_DEPTH.with(|c| c.set(-1));
            inc_excl_calls();
            Self
        } else {
            if prev != 0 {
                let next = if prev > 0 { prev + 1 } else { prev - 1 };
                TLS_SRW_DEPTH.with(|c| c.set(next));
                return Self;
            }
            let mode = try_acquire_shared_unlocked();
            let mode = if mode != READ_MODE_NONE {
                mode
            } else {
                acquire_shared_slow()
            };
            TLS_READ_MODE.with(|c| c.set(mode));
            TLS_SRW_DEPTH.with(|c| c.set(1));
            Self
        }
    }

    /// Upgrades the current thread's single `Shared` acquisition to `Exclusive`,
    /// flipping `TLS_SRW_DEPTH` from `+d` to `-d` so the lock stays `Exclusive`
    /// until the outermost [`SrwGuard`] drops.
    #[cold]
    #[inline(never)]
    fn upgrade_shared_to_exclusive() {
        let cur = TLS_SRW_DEPTH.with(Cell::get);
        debug_assert!(cur > 0, "fwpool: upgrade_shared_to_exclusive without shared hold");
        WRITER.upgrade_waiters.fetch_add(1, Ordering::SeqCst);
        wake_all_stripe_waiters();
        release_current_shared();
        enter_exclusive_from_unlocked(true);
        if WRITER.upgrade_waiters.fetch_sub(1, Ordering::AcqRel) == 1 {
            wake_all_u32(&WRITER.upgrade_waiters);
        }
        TLS_SRW_DEPTH.with(|c| c.set(-cur));
        inc_excl_calls();
    }

    /// Temporarily yields a re-entrant `Shared` hold (`depth > 1`) when blocked on
    /// a stripe CS while another thread is upgrading `Shared -> Exclusive`.
    #[cold]
    #[inline(never)]
    fn yield_shared_for_upgrade() {
        let saved = TLS_SRW_DEPTH.with(Cell::get);
        debug_assert!(saved > 1);
        TLS_SRW_DEPTH.with(|c| c.set(0));
        release_current_shared();
        wait_while_nonzero_u32(&WRITER.upgrade_waiters);
        let guard = Self::acquire(false);
        std::mem::forget(guard);
        TLS_SRW_DEPTH.with(|c| c.set(saved));
    }
}

impl Drop for SrwGuard {
    #[inline(always)]
    fn drop(&mut self) {
        let cur = TLS_SRW_DEPTH.with(Cell::get);
        if cur > 1 {
            TLS_SRW_DEPTH.with(|c| c.set(cur - 1));
        } else if cur == 1 {
            TLS_SRW_DEPTH.with(|c| c.set(0));
            release_current_shared();
        } else if cur < -1 {
            TLS_SRW_DEPTH.with(|c| c.set(cur + 1));
        } else if cur == -1 {
            TLS_SRW_DEPTH.with(|c| c.set(0));
            release_exclusive();
        }
    }
}

/// Returns `(locked_calls, contended_waits)` observed by `guarded_fw_pool_worker`.
/// Returns `(0, 0)` when built without the `diagnostics` feature.
pub fn stats() -> (u64, u64) {
    #[cfg(feature = "diagnostics")]
    {
        (
            FWPOOL_CALLS.0.load(Ordering::Relaxed),
            FWPOOL_WAITS.0.load(Ordering::Relaxed),
        )
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        (0, 0)
    }
}

/// Returns the number of empty-slot calls returned lock-free via the dirty bitset fast-path.
/// Returns `0` when built without the `diagnostics` feature.
pub fn skipped_empty_calls() -> u64 {
    #[cfg(feature = "diagnostics")]
    {
        FWPOOL_SKIPPED.0.load(Ordering::Relaxed)
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        0
    }
}

/// Lock-free read-only pre-check matching `RVA 0x0524_7970..0x0524_7986`: returns `true`
/// when bit `slot_idx` in `*(bitset_slot)` is definitively 0, meaning `orig(slot_idx)`
/// would return immediately with zero side effects.
#[inline(always)]
unsafe fn slot_bit_is_clear(bitset_slot: usize, slot_idx: u32) -> bool {
    if bitset_slot == 0 {
        return false;
    }
    // SAFETY: `bitset_slot` points to the verified title global `*(FWPOOL_BITSET_SLOT_RVA)`.
    let bitset_ptr = unsafe { (*(bitset_slot as *const AtomicUsize)).load(Ordering::Acquire) };
    if bitset_ptr == 0 {
        return false;
    }
    let word_idx = (slot_idx >> 5) as usize;
    let bit_mask = 1u32 << (slot_idx & 31);
    // SAFETY: `orig(slot_idx)` itself unconditionally reads `dword ptr [rax + (slot_idx>>5)*4]`
    // as its very first memory access after loading `rax = [FWPOOL_BITSET_SLOT_RVA]`.
    let word = unsafe { (&*(bitset_ptr as *const AtomicU32).add(word_idx)).load(Ordering::Acquire) };
    (word & bit_mask) == 0
}

/// Lock-free pre-check matching `RVA 0x0524_79B1` (`mov edi, [rbp + 0x38]`) and
/// `RVA 0x0524_7ACF` (`cmp dword ptr [rbp + 0x14], 0`): when BOTH `load_count`
/// and `tracked_count` are `0`, `orig(slot_idx)` skips Loop 1 and Loop 2, writes
/// `0` back to `[rbp + 0x38]`, and returns immediately with zero side effects.
#[inline(always)]
unsafe fn slot_is_zero_work(desc_base: usize, slot_idx: u32) -> bool {
    if desc_base == 0 {
        return false;
    }
    let desc = desc_base + (slot_idx as usize) * FWPOOL_DESC_STRIDE;
    let load_atom = (desc + FWPOOL_DESC_LOAD_COUNT_OFF) as *const AtomicU32;
    let tracked_atom = (desc + FWPOOL_DESC_TRACKED_COUNT_OFF) as *const AtomicU32;
    // SAFETY: `orig(slot_idx)` unconditionally reads both aligned `u32` fields
    // for every dirty slot.
    unsafe {
        (*load_atom).load(Ordering::Acquire) == 0 && (*tracked_atom).load(Ordering::Acquire) == 0
    }
}

/// Checks whether any tracked handle in `[rbp + 0x18][0..count]` has `refcount == 0`
/// (matching `RVA 0x0524_7ACF..0x0524_7B26`), which is the ONLY condition under which
/// `FWPOOL_RVA` enters `RVA 0x0524_7B26` and zeroes an entry's value pointer in the
/// shared SwissTable (`FWPOOL_SWISSTABLE_RVA`, `RVA 0x077A_E160`).
#[inline(always)]
unsafe fn slot_has_unloads(desc_base: usize, refcount_slot: usize, slot_idx: u32) -> bool {
    if desc_base == 0 {
        return true;
    }
    let desc = desc_base + (slot_idx as usize) * FWPOOL_DESC_STRIDE;
    let count_atom = (desc + FWPOOL_DESC_TRACKED_COUNT_OFF) as *const AtomicU32;
    // SAFETY: `orig(slot_idx)` reads `dword ptr [rbp + 0x14]` unconditionally for every dirty slot.
    let count = unsafe { (*count_atom).load(Ordering::Acquire) } as usize;
    if count == 0 {
        return false;
    }
    if refcount_slot == 0 || count > FWPOOL_MAX_SCAN {
        return true;
    }
    let handles_atom = (desc + FWPOOL_DESC_TRACKED_PTR_OFF) as *const AtomicUsize;
    let refcounts_atom = refcount_slot as *const AtomicUsize;
    // SAFETY: `orig(slot_idx)` reads `qword ptr [rbp + 0x18]` and `qword ptr [FWPOOL_REFCOUNT_SLOT_RVA]`
    // unconditionally whenever `count != 0`.
    let handles_addr = unsafe { (*handles_atom).load(Ordering::Acquire) };
    let refcounts_addr = unsafe { (*refcounts_atom).load(Ordering::Acquire) };
    if handles_addr == 0
        || refcounts_addr == 0
        || !handles_addr.is_multiple_of(align_of::<AtomicU32>())
        || !refcounts_addr.is_multiple_of(align_of::<AtomicU16>())
    {
        return true;
    }
    let handles_ptr = handles_addr as *const AtomicU32;
    let refcounts_ptr = refcounts_addr as *const AtomicU16;
    for i in 0..count {
        // SAFETY: `0..count` is the exact loop bound at `RVA 0x0524_7AEF..0x0524_7B1F`;
        // atomic `Acquire` avoids UB against concurrent updates.
        let h = unsafe { (*handles_ptr.add(i)).load(Ordering::Acquire) } & FWPOOL_HANDLE_MASK;
        if h != FWPOOL_HANDLE_MASK {
            // SAFETY: exact `word ptr [rcx + 2*rdx]` read at `RVA 0x0524_7B0F`.
            if unsafe { (*refcounts_ptr.add(h as usize)).load(Ordering::Acquire) } == 0 {
                return true;
            }
        }
    }
    // Re-validate descriptor metadata after scanning so a concurrent swap/resize
    // between `count` and the scan conservatively escalates to `Exclusive`.
    // SAFETY: same verified descriptor and global refcount-slot addresses as above.
    let (count_after, handles_after, refcounts_after) = unsafe {
        (
            (*count_atom).load(Ordering::Acquire) as usize,
            (*handles_atom).load(Ordering::Acquire),
            (*refcounts_atom).load(Ordering::Acquire),
        )
    };
    count_after != count || handles_after != handles_addr || refcounts_after != refcounts_addr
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

/// RAII guard preserving reverse-order unlock: `_cs` (stripe) always drops
/// before `_srw` (global SwissTable RWLock).
struct StripedLockGuard {
    _cs: CsLeaveGuard,
    _srw: SrwGuard,
}

/// Acquires the distributed SwissTable RWLock + `POOL_STRIPES[slot_idx & 255]`
/// for `slot_idx`. Returns `None` if `bitset_slot` became clear once the stripe
/// CS is acquired.
///
/// Lock hierarchy: `RWLock` -> `POOL_STRIPES[slot_idx & 255]`.
/// Top-level callers (`TLS_SRW_DEPTH == 0`) first run a non-blocking
/// `TryEnterCriticalSection` pre-probe so unloading slots request `Exclusive`
/// directly on the first acquisition (eliminating the `Shared -> drop -> Excl`
/// double-wait convoy) and non-unloading slots complete in one wait-free step.
/// Re-entrant `Shared` holds (`depth > 1`) upgrade `Shared -> Exclusive` in
/// place while `WRITER.upgrade_waiters` causes contended outer callers waiting
/// on `TryEnterCriticalSection` to yield Shared and avoid deadlock.
#[inline(always)]
unsafe fn acquire_striped_locks(
    slot_idx: u32,
    stripe: &'static PaddedCriticalSection,
    bitset_slot: usize,
    desc_base: usize,
    refcount_slot: usize,
) -> Option<StripedLockGuard> {
    let lock = stripe.cs.get();
    let mut need_excl = false;
    if TLS_SRW_DEPTH.with(Cell::get) == 0 && WRITER.upgrade_waiters.load(Ordering::Acquire) == 0 {
        // SAFETY: `lock` initialized once before detour; non-blocking `TryEnter`
        // never waits, so probing before acquiring the global RWLock cannot deadlock.
        if unsafe { TryEnterCriticalSection(lock) } != 0 {
            let cs_guard = CsLeaveGuard(stripe);
            if unsafe { slot_bit_is_clear(bitset_slot, slot_idx) } {
                inc_skipped();
                return None;
            }
            let seq_before = WRITER.release_seq.load(Ordering::Acquire);
            let has_unloads = unsafe { slot_has_unloads(desc_base, refcount_slot, slot_idx) };
            if !has_unloads
                && let Some(srw_guard) = SrwGuard::try_acquire_shared_fast()
            {
                if WRITER.release_seq.load(Ordering::Acquire) == seq_before
                    || !unsafe { slot_has_unloads(desc_base, refcount_slot, slot_idx) }
                {
                    return Some(StripedLockGuard {
                        _cs: cs_guard,
                        _srw: srw_guard,
                    });
                }
                drop(cs_guard);
                drop(srw_guard);
                need_excl = true;
            } else {
                // Drop `cs_guard` before any blocking lock wait to preserve strict
                // `RWLock -> stripe CS` hierarchy.
                drop(cs_guard);
                need_excl = has_unloads;
            }
        }
    }
    'acquire: loop {
        if TLS_SRW_DEPTH.with(Cell::get) == 0 && WRITER.upgrade_waiters.load(Ordering::Acquire) != 0 {
            wait_while_nonzero_u32(&WRITER.upgrade_waiters);
        }
        let srw_guard = SrwGuard::acquire(need_excl);
        let depth_after = TLS_SRW_DEPTH.with(Cell::get);
        // SAFETY: initialized once before detour; Win32 `CRITICAL_SECTION` is re-entrant.
        if unsafe { TryEnterCriticalSection(lock) } == 0 {
            let _wait = larp_tracy::zone!("lock wait: FWPOOL_STRIPE_CS");
            inc_waits();
            let mut pauses = 1u32;
            let mut waiter_guard: Option<StripeWaiterGuard> = None;
            while unsafe { TryEnterCriticalSection(lock) } == 0 {
                if WRITER.upgrade_waiters.load(Ordering::SeqCst) != 0 {
                    if depth_after.abs() == 1 {
                        drop(waiter_guard.take());
                        drop(srw_guard);
                        // Top of `'acquire` sleeps on `WRITER.upgrade_waiters` via `WaitOnAddress`.
                        continue 'acquire;
                    } else if depth_after > 1 {
                        drop(waiter_guard.take());
                        SrwGuard::yield_shared_for_upgrade();
                        pauses = 1;
                        continue;
                    }
                }
                if pauses <= MAX_BACKOFF_PAUSES {
                    spin_pauses(pauses);
                    pauses <<= 1;
                } else {
                    if waiter_guard.is_none() {
                        waiter_guard = Some(StripeWaiterGuard::enter(stripe));
                        continue;
                    }
                    let ep = stripe.epoch.load(Ordering::SeqCst);
                    if unsafe { TryEnterCriticalSection(lock) } != 0 {
                        break;
                    }
                    if WRITER.upgrade_waiters.load(Ordering::SeqCst) != 0 {
                        continue;
                    }
                    wait_on_address_u32(&stripe.epoch, ep, WAIT_TIMEOUT_MS);
                }
            }
        }
        let cs_guard = CsLeaveGuard(stripe);
        if unsafe { slot_bit_is_clear(bitset_slot, slot_idx) } {
            inc_skipped();
            return None;
        }
        let cur = TLS_SRW_DEPTH.with(Cell::get);
        if cur > 0 && unsafe { slot_has_unloads(desc_base, refcount_slot, slot_idx) } {
            if cur == 1 {
                // Rare transition: drop stripe + shared hold in reverse order, retry exclusive.
                drop(cs_guard);
                drop(srw_guard);
                need_excl = true;
                continue 'acquire;
            }
            // Re-entrant call while holding Shared: upgrade to Exclusive so
            // Loop 2 deletions cannot run under Shared (kept Exclusive until outermost drop).
            SrwGuard::upgrade_shared_to_exclusive();
        }
        return Some(StripedLockGuard {
            _cs: cs_guard,
            _srw: srw_guard,
        });
    }
}

unsafe extern "C" fn guarded_fw_pool_worker(slot_idx: u32) {
    let bitset_slot = FWPOOL_BITSET_SLOT.load(Ordering::Acquire);
    // SAFETY: verified against `RVA 0x0524_7970..0x0524_7986` (read-only bitset check).
    if unsafe { slot_bit_is_clear(bitset_slot, slot_idx) } {
        inc_skipped();
        return;
    }

    let striped = FWPOOL_STRIPED.load(Ordering::Acquire);
    let stripe = stripe_entry(slot_idx, striped);

    if striped {
        let desc_base = FWPOOL_DESC_BASE.load(Ordering::Acquire);
        if FWPOOL_LOAD_COUNT_OK.load(Ordering::Acquire)
            && unsafe { slot_is_zero_work(desc_base, slot_idx) }
        {
            inc_skipped();
            return;
        }
        let refcount_slot = FWPOOL_REFCOUNT_SLOT.load(Ordering::Acquire);
        let Some(_guards) =
            (unsafe { acquire_striped_locks(slot_idx, stripe, bitset_slot, desc_base, refcount_slot) })
        else {
            return;
        };
        inc_calls();
        let orig_addr = FWPOOL_ORIGINAL.load(Ordering::Acquire);
        // SAFETY: `detour` publishes the relocated trampoline with Release before patching.
        let orig: unsafe extern "C" fn(u32) = unsafe { std::mem::transmute(orig_addr) };
        unsafe { orig(slot_idx) };
    } else {
        // Fallback single-stripe serialization for unrecognized builds.
        let lock = stripe.cs.get();
        unsafe {
            if TryEnterCriticalSection(lock) == 0 {
                let _wait = larp_tracy::zone!("lock wait: FWPOOL_FALLBACK_CS");
                inc_waits();
                EnterCriticalSection(lock);
            }
        }
        let _leave = CsLeaveGuard(stripe);
        inc_calls();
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
    let target = resolve_rva(base, rva);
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
            std::slice::from_raw_parts(
                resolve_rva(base, load_at) as *const u8,
                FWPOOL_BITSET_LOAD_INSN.len(),
            )
        };
        if load_bytes == FWPOOL_BITSET_LOAD_INSN {
            let slot_addr =
                resolve_rva(base, load_at + FWPOOL_BITSET_LOAD_INSN.len() + FWPOOL_BITSET_RIP_DISP);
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

    // Arm 256-way `slot_idx & 255` striping + adaptive distributed SwissTable RWLock
    // when both the pool-descriptor base LEA (`0x524_799A`) and bitset `or` (`0x524_7E56`) match.
    let desc_ok = FWPOOL_DESC_LEA_RVA + FWPOOL_DESC_LEA_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            resolve_rva(base, FWPOOL_DESC_LEA_RVA) as *const u8,
            FWPOOL_DESC_LEA_INSN.len(),
        ) == FWPOOL_DESC_LEA_INSN
    };
    let or_ok = FWPOOL_BITSET_OR_RVA + FWPOOL_BITSET_OR_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            resolve_rva(base, FWPOOL_BITSET_OR_RVA) as *const u8,
            FWPOOL_BITSET_OR_INSN.len(),
        ) == FWPOOL_BITSET_OR_INSN
    };
    let refcount_ok = FWPOOL_REFCOUNT_LOAD_RVA + FWPOOL_REFCOUNT_LOAD_INSN.len() <= image_size && unsafe {
        std::slice::from_raw_parts(
            resolve_rva(base, FWPOOL_REFCOUNT_LOAD_RVA) as *const u8,
            FWPOOL_REFCOUNT_LOAD_INSN.len(),
        ) == FWPOOL_REFCOUNT_LOAD_INSN
    };
    let load_count_rva = FWPOOL_DESC_LEA_RVA + FWPOOL_LOAD_COUNT_REL;
    let tracked_cmp_rva = FWPOOL_DESC_LEA_RVA + FWPOOL_TRACKED_CMP_REL;
    let zero_work_ok = desc_ok
        && load_count_rva + FWPOOL_LOAD_COUNT_INSN.len() <= image_size
        && tracked_cmp_rva + FWPOOL_TRACKED_CMP_INSN.len() <= image_size
        && unsafe {
            std::slice::from_raw_parts(
                resolve_rva(base, load_count_rva) as *const u8,
                FWPOOL_LOAD_COUNT_INSN.len(),
            ) == FWPOOL_LOAD_COUNT_INSN
                && std::slice::from_raw_parts(
                    resolve_rva(base, tracked_cmp_rva) as *const u8,
                    FWPOOL_TRACKED_CMP_INSN.len(),
                ) == FWPOOL_TRACKED_CMP_INSN
        };
    if desc_ok && or_ok {
        let stub = build_atomic_bitset_or_stub(resolve_rva(base, FWPOOL_BITSET_WRITE_SLOT_RVA));
        // SAFETY: exact 11-byte instruction sequence verified above; no title thread running yet.
        match unsafe {
            crate::call_stub(
                resolve_rva(base, FWPOOL_BITSET_OR_RVA),
                &FWPOOL_BITSET_OR_INSN,
                &stub,
            )
        } {
            Ok(()) => {
                let desc_base_addr = resolve_rva(base, FWPOOL_DESC_BASE_RVA);
                let refcount_slot_addr = if refcount_ok {
                    resolve_rva(base, FWPOOL_REFCOUNT_SLOT_RVA)
                } else {
                    0
                };
                FWPOOL_DESC_BASE.store(desc_base_addr, Ordering::Release);
                FWPOOL_REFCOUNT_SLOT.store(refcount_slot_addr, Ordering::Release);
                FWPOOL_LOAD_COUNT_OK.store(zero_work_ok, Ordering::Release);
                FWPOOL_STRIPED.store(true, Ordering::Release);
                tracing::info!(
                    stripes = STRIPE_COUNT,
                    zero_work_ok,
                    desc_base = format_args!("{desc_base_addr:#x}"),
                    refcount_slot = format_args!("{refcount_slot_addr:#x}"),
                    "fwpool: 256-way striped CS + adaptive distributed SwissTable RWLock + atomic bitset OR armed"
                );
            }
            Err(e) => {
                FWPOOL_LOAD_COUNT_OK.store(false, Ordering::Release);
                FWPOOL_STRIPED.store(false, Ordering::Release);
                tracing::warn!(error = %e, "fwpool: atomic bitset OR patch failed; falling back to single CS");
            }
        }
    } else {
        FWPOOL_LOAD_COUNT_OK.store(false, Ordering::Release);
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
        let stub =
            build_atomic_bitset_or_stub(larp_titledb::rvadb::retail_va(FWPOOL_BITSET_WRITE_SLOT_RVA));
        assert!(crate::whole_instructions(&stub));
        assert_eq!(stub[13], 0xF0); // LOCK prefix
        assert_eq!(stub[18], 0xC3); // RET
    }

    use std::sync::Mutex;

    /// Serializes tests that acquire the process-global `SWISSTABLE_SRW` so a
    /// sibling exclusive waiter cannot block a barriered peer on Win32's
    /// writer-preferring `SRWLOCK`.
    static TEST_SRW_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn srw_guard_supports_concurrent_shared_and_reentrant_exclusive() {
        let _serial = TEST_SRW_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn reentrant_shared_to_exclusive_upgrade_avoids_deadlock() {
        use std::sync::{Arc, Barrier};

        let _serial = TEST_SRW_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init_locks();
        let slot_idx = 17u32;
        let stripe = stripe_entry(slot_idx, true);
        let mut descs = vec![0u8; FWPOOL_DESC_STRIDE * (slot_idx as usize + 1)];
        let handles_unload: [u32; 1] = [0];
        let refcounts: [u16; 1] = [0];
        let refcount_slot = AtomicUsize::new(refcounts.as_ptr() as usize);
        let desc_base = descs.as_ptr() as usize;
        let ref_slot_addr = &refcount_slot as *const AtomicUsize as usize;

        // Outer call: count == 0 -> acquires Shared + stripe CS.
        let outer = unsafe { acquire_striped_locks(slot_idx, stripe, 0, desc_base, ref_slot_addr) }
            .expect("outer acquire");
        assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 1);

        // Concurrent peer acquires Shared and blocks on the same stripe CS.
        let ready = Arc::new(Barrier::new(2));
        let in_exclusive = Arc::new(AtomicBool::new(false));
        let b2 = Arc::clone(&ready);
        let ex2 = Arc::clone(&in_exclusive);
        let handle = std::thread::spawn(move || {
            b2.wait();
            // Must yield Shared while main thread upgrades rather than deadlocking on `stripe`.
            let _g = unsafe { acquire_striped_locks(slot_idx, stripe, 0, 0, 0) }
                .expect("peer acquire");
            assert!(!ex2.load(Ordering::Acquire), "peer entered while main held Exclusive");
        });

        // Let peer enter `acquire_striped_locks` and park in `WaitOnAddress` on `stripe`, then upgrade.
        ready.wait();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let off = (slot_idx as usize) * FWPOOL_DESC_STRIDE;
        descs[off + FWPOOL_DESC_TRACKED_COUNT_OFF..off + FWPOOL_DESC_TRACKED_COUNT_OFF + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        descs[off + FWPOOL_DESC_TRACKED_PTR_OFF..off + FWPOOL_DESC_TRACKED_PTR_OFF + 8]
            .copy_from_slice(&(handles_unload.as_ptr() as usize).to_le_bytes());

        {
            let _inner = unsafe { acquire_striped_locks(slot_idx, stripe, 0, desc_base, ref_slot_addr) }
                .expect("re-entrant upgrade");
            assert_eq!(TLS_SRW_DEPTH.with(Cell::get), -2);
            in_exclusive.store(true, Ordering::Release);
            std::thread::yield_now();
            in_exclusive.store(false, Ordering::Release);
        }
        // Remains Exclusive until outermost guard drops.
        assert_eq!(TLS_SRW_DEPTH.with(Cell::get), -1);
        drop(outer);
        assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
        handle.join().unwrap();
    }

    #[test]
    fn distributed_rw_excludes_writers_and_reclaims_slots() {
        use std::sync::{Arc, Barrier};

        let _serial = TEST_SRW_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init_locks();
        assert_eq!(std::mem::size_of::<PaddedCriticalSection>(), 64);
        assert_eq!(std::mem::size_of::<PaddedReaderSlot>(), 64);
        assert_eq!(std::mem::size_of::<WriterControl>(), 64);

        const THREADS: usize = 8;
        const ITERS: usize = 1500;
        let barrier = Arc::new(Barrier::new(THREADS));
        let active_readers = Arc::new(AtomicU32::new(0));
        let active_writers = Arc::new(AtomicU32::new(0));
        let pair_a = Arc::new(AtomicU32::new(0));
        let pair_b = Arc::new(AtomicU32::new(0));

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let (b, r, w, a, pb) = (
                Arc::clone(&barrier),
                Arc::clone(&active_readers),
                Arc::clone(&active_writers),
                Arc::clone(&pair_a),
                Arc::clone(&pair_b),
            );
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..ITERS {
                    if tid < 2 && (i & 31) == 0 {
                        let _g = SrwGuard::acquire(true);
                        assert_eq!(w.fetch_add(1, Ordering::AcqRel), 0, "concurrent writer");
                        assert_eq!(r.load(Ordering::Acquire), 0, "reader during exclusive");
                        let next = a.load(Ordering::Relaxed) + 1;
                        a.store(next, Ordering::Relaxed);
                        if (i & 127) == 0 {
                            std::thread::yield_now();
                        }
                        pb.store(next, Ordering::Relaxed);
                        w.fetch_sub(1, Ordering::Release);
                    } else if tid == 2 && (i & 63) == 0 {
                        // Re-entrant shared -> exclusive upgrade path.
                        let _s = SrwGuard::acquire(false);
                        assert_eq!(w.load(Ordering::Acquire), 0);
                        let _u = SrwGuard::acquire(true);
                        assert_eq!(w.fetch_add(1, Ordering::AcqRel), 0, "concurrent writer on upgrade");
                        assert_eq!(r.load(Ordering::Acquire), 0, "reader during upgrade");
                        let next = a.load(Ordering::Relaxed) + 1;
                        a.store(next, Ordering::Relaxed);
                        pb.store(next, Ordering::Relaxed);
                        w.fetch_sub(1, Ordering::Release);
                    } else {
                        let _g = SrwGuard::acquire(false);
                        r.fetch_add(1, Ordering::AcqRel);
                        assert_eq!(w.load(Ordering::Acquire), 0, "writer during shared read");
                        assert_eq!(a.load(Ordering::Relaxed), pb.load(Ordering::Relaxed), "torn read");
                        r.fetch_sub(1, Ordering::Release);
                    }
                }
                assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(WRITER.active.load(Ordering::Acquire), 0);
        assert_eq!(WRITER.upgrade_waiters.load(Ordering::Acquire), 0);
        assert_eq!(pair_a.load(Ordering::Acquire), pair_b.load(Ordering::Acquire));

        // Verify overflow fallback to `WRITER.overflow_readers` when every slot is occupied,
        // including writer drain & `WaitOnAddress` wakeup across overflow readers.
        let mut locked_indices = Vec::new();
        for (i, slot) in READER_SLOTS.iter().enumerate() {
            if slot.claimed.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                locked_indices.push(i);
            }
        }
        let ov_entered = Arc::new(Barrier::new(2));
        let ov_entered_2 = Arc::clone(&ov_entered);
        let ov_reader = std::thread::spawn(move || {
            let _g = SrwGuard::acquire(false);
            assert_eq!(
                TLS_READ_MODE.with(Cell::get),
                READ_MODE_OVERFLOW,
                "overflow thread must use atomic overflow reader fallback"
            );
            assert_eq!(TLS_READER_SLOT.with(Cell::get), SLOT_OVERFLOW);
            ov_entered_2.wait();
            std::thread::sleep(std::time::Duration::from_millis(2));
        });
        ov_entered.wait();
        {
            // Writer must drain the active overflow reader cleanly before returning.
            let _w = SrwGuard::acquire(true);
            assert_eq!(
                WRITER.overflow_readers.load(Ordering::Acquire) & OVERFLOW_COUNT_MASK,
                0
            );
        }
        ov_reader.join().unwrap();
        for i in locked_indices {
            READER_SLOTS[i].claimed.store(false, Ordering::Release);
        }

        // Verify slot reclamation across exited threads (no permanent exhaustion).
        let before_claimed = READER_SLOTS.iter().filter(|s| s.claimed.load(Ordering::Acquire)).count();
        for _ in 0..8 {
            std::thread::spawn(|| {
                let _g = SrwGuard::acquire(false);
                assert_eq!(TLS_READ_MODE.with(Cell::get), READ_MODE_FAST);
            })
            .join()
            .unwrap();
        }
        let after_claimed = READER_SLOTS.iter().filter(|s| s.claimed.load(Ordering::Acquire)).count();
        assert_eq!(before_claimed, after_claimed, "exited threads must release their reader slots");
        assert_eq!(WAITS.writer_waiters.load(Ordering::Acquire), 0);
        assert_eq!(WAITS.reader_waiters.load(Ordering::Acquire), 0);
    }

    #[test]
    fn zero_work_precheck_and_direct_excl_preprobe_behave_accurately() {
        let _serial = TEST_SRW_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init_locks();
        assert_eq!(STRIPE_COUNT, 256);
        assert_eq!(std::mem::size_of::<WaitQueues>(), 64);

        let mut descs = vec![0u8; FWPOOL_DESC_STRIDE * 4];
        let handles_unload: [u32; 1] = [0];
        let refcounts: [u16; 1] = [0];
        let refcount_slot = AtomicUsize::new(refcounts.as_ptr() as usize);
        let ref_slot_addr = &refcount_slot as *const AtomicUsize as usize;

        // Slot 0: load_count == 0 && tracked_count == 0 -> zero work.
        // Slot 1: load_count == 3, tracked_count == 0 -> has work (Loop 1 only, Shared).
        let s1 = FWPOOL_DESC_STRIDE;
        descs[s1 + FWPOOL_DESC_LOAD_COUNT_OFF..s1 + FWPOOL_DESC_LOAD_COUNT_OFF + 4]
            .copy_from_slice(&3u32.to_le_bytes());

        // Slot 2: load_count == 0, tracked_count == 1 with refcount == 0 -> has work (Loop 2, Exclusive).
        let s2 = FWPOOL_DESC_STRIDE * 2;
        descs[s2 + FWPOOL_DESC_TRACKED_COUNT_OFF..s2 + FWPOOL_DESC_TRACKED_COUNT_OFF + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        descs[s2 + FWPOOL_DESC_TRACKED_PTR_OFF..s2 + FWPOOL_DESC_TRACKED_PTR_OFF + 8]
            .copy_from_slice(&(handles_unload.as_ptr() as usize).to_le_bytes());

        let base = descs.as_ptr() as usize;
        unsafe {
            assert!(slot_is_zero_work(base, 0));
            assert!(!slot_is_zero_work(base, 1));
            assert!(!slot_is_zero_work(base, 2));
            assert!(!slot_is_zero_work(0, 0));

            // Pre-probe on slot 1 takes fast Shared in 1 shot.
            {
                let _g = acquire_striped_locks(1, stripe_entry(1, true), 0, base, ref_slot_addr)
                    .expect("slot 1 shared");
                assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 1);
                assert_eq!(TLS_READ_MODE.with(Cell::get), READ_MODE_FAST);
            }
            assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);

            // Pre-probe on slot 2 goes directly to Exclusive (depth == -1) without double-waiting!
            {
                let _g = acquire_striped_locks(2, stripe_entry(2, true), 0, base, ref_slot_addr)
                    .expect("slot 2 exclusive");
                assert_eq!(TLS_SRW_DEPTH.with(Cell::get), -1);
                assert_eq!(TLS_READ_MODE.with(Cell::get), READ_MODE_NONE);
            }
            assert_eq!(TLS_SRW_DEPTH.with(Cell::get), 0);
        }
    }

    #[test]
    fn wait_on_address_rwlock_wakes_queued_writers_and_readers_under_heavy_hold() {
        use std::sync::{Arc, Barrier};

        let _serial = TEST_SRW_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        init_locks();

        // Hold Exclusive long enough to force both readers and sibling writers past
        // adaptive spin into `WaitOnAddress` parking, verifying zero lost wakeups.
        let started = Arc::new(Barrier::new(5));
        let done = Arc::new(AtomicU32::new(0));
        let main_excl = SrwGuard::acquire(true);

        let mut handles = Vec::new();
        for i in 0..4 {
            let b = Arc::clone(&started);
            let d = Arc::clone(&done);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let _g = SrwGuard::acquire(i < 2);
                d.fetch_add(1, Ordering::AcqRel);
            }));
        }
        started.wait();
        std::thread::sleep(std::time::Duration::from_millis(3));
        drop(main_excl);

        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(done.load(Ordering::Acquire), 4);
        assert_eq!(WRITER.active.load(Ordering::Acquire), 0);
        assert_eq!(WAITS.writer_waiters.load(Ordering::Acquire), 0);
        assert_eq!(WAITS.reader_waiters.load(Ordering::Acquire), 0);
    }

    #[test]
    fn wait_while_nonzero_wakes_on_zero() {
        use std::sync::Arc;
        let flag = Arc::new(AtomicU32::new(1));
        let f2 = Arc::clone(&flag);
        let t = std::thread::spawn(move || {
            wait_while_nonzero_u32(&f2);
        });
        std::thread::sleep(std::time::Duration::from_millis(1));
        flag.store(0, Ordering::Release);
        wake_all_u32(&flag);
        t.join().unwrap();
    }
}
