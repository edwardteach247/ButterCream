//! Clean-room Rust surgical recompilation of RAGE's hottest core concurrency
//! and lock-free primitives (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_CriticalSectionLock` (`+0x4b40`, 201 B — #2 hottest self across the
//!   entire binary, 14,586 call sites): replaces the out-of-line `tls::redirect`
//!   thunk call and out-of-line `PAUSE; RET` call (`+0x4f4b620`) with a direct
//!   inline TLS read + TTAS (test-and-test-and-set) spin loop + inline `PAUSE`,
//!   eliminating cache-line RFO storms under contention.
//! - `vic_MpmcPriorityPop` (`+0x4d9d9f0`, 88 B — #8 hottest self): inlines both
//!   the empty-check (`+0x4d9da50`) and the bounded 2048-slot Vyukov MPMC
//!   dequeue (`+0x4d9da60`) into a single flat loop.
//! - `vic_MarkStreamingBit` (`+0x4d9ed60`, 53 B — #19 hottest self) and
//!   `vic_MarkStreamingBitRaw` (`+0x4d9edf0`, 93 B): flattens a 4-deep call
//!   chain (`+0x4d9eda0` → `+0x4d9edb0` → `+0x4d9ede0` → `+0x4d9edf0`) into a
//!   single leaf function and adds a read-before-`LOCK OR` check so already-set
//!   streaming residency bits cause zero cross-core atomic RFOs.

use std::sync::atomic::{
    AtomicI64, AtomicU32, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

use super::{FunctionTarget, RecompStatus, STATS};

use larp_titledb::rvadb::recomp::sync as rvadb;

// ---------------------------------------------------------------------------
// Image offsets & verified prologue signatures (game_scarlett_master.exe 1.0.2.1).

pub const CRIT_SECTION_LOCK_RVA: usize = rvadb::CRIT_SECTION_LOCK_RVA;
pub const CRIT_SECTION_UNLOCK_RVA: usize = rvadb::CRIT_SECTION_UNLOCK_RVA;
pub const MPMC_PRIORITY_POP_RVA: usize = rvadb::MPMC_PRIORITY_POP_RVA;
pub const MPMC_PRIORITY_PUSH_RVA: usize = rvadb::MPMC_PRIORITY_PUSH_RVA;
pub const MPMC_DRAIN_QUEUE_RVA: usize = rvadb::MPMC_DRAIN_QUEUE_RVA;
pub const MARK_STREAMING_BIT_RVA: usize = rvadb::MARK_STREAMING_BIT_RVA;
pub const MARK_STREAMING_RAW_RVA: usize = rvadb::MARK_STREAMING_RAW_RVA;
pub const RWLOCK_ACQ_READ_RVA: usize = rvadb::RWLOCK_ACQ_READ_RVA;
pub const RWLOCK_ACQ_WRITE_RVA: usize = rvadb::RWLOCK_ACQ_WRITE_RVA;
pub const RWLOCK_REL_READ_RVA: usize = rvadb::RWLOCK_REL_READ_RVA;
pub const RWLOCK_REL_WRITE_RVA: usize = rvadb::RWLOCK_REL_WRITE_RVA;
pub const RWLOCK_REL_SHARED_DIRECT_RVA: usize = rvadb::RWLOCK_REL_SHARED_DIRECT_RVA;
pub const WAIT_GFX_FLUSH_RVA: usize = rvadb::WAIT_GFX_FLUSH_RVA;

use rvadb::{
    CRIT_SECTION_WAIT_RVA, CRIT_SECTION_WAKE_RVA, GFX_FLUSH_EVENT_TABLE_RVA,
    GFX_FLUSH_WAIT_OBJ_RVA, INIT_TLS_TID_RVA, MPMC_DRAIN_ITEM_RVA, MURMUR3_PTR_CS_RVA,
    RWLOCK_GET_TID_RVA, STREAMING_MGR_PTR_RVA, WAIT_EVENT_ACQ_SLOW_RVA, WAIT_EVENT_REL_SLOW_RVA,
};

const TLS_TID_OFFSET: usize = 0x1454;
const TLS_RWLOCK_TID_OFFSET: usize = 0x1438;
const TLS_RWLOCK_INIT_OFFSET: usize = 0x1440;
const TLS_GFX_THREAD_IDX_OFFSET: usize = 0x1294;
const UNLOCKED_STATE: u64 = 0xffff_ffff_0000_0000;

/// First 18 bytes of `+0x4b40` (stops right before `mov rax, gs:[0x58]` at
/// `+0x4b52` so verification passes identically both before and after
/// `victory_loader::tls::redirect`).
pub(crate) const CRIT_SECTION_LOCK_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28,
    0x8b, 0x69, 0x1c, 0x48, 0x8b, 0x19,
];

pub(crate) const CRIT_SECTION_UNLOCK_PROLOGUE: &[u8] = &[
    0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00,
    0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x44, 0x8d, 0x48, 0xff, 0x48, 0x89,
];

pub(crate) const MPMC_PRIORITY_POP_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x63, 0x79, 0x18, 0x48,
    0x85, 0xff, 0x78, 0x44, 0x48, 0x69, 0xdf, 0x08, 0x60, 0x00, 0x00, 0x48,
];

pub(crate) const MPMC_PRIORITY_PUSH_PROLOGUE: &[u8] = &[
    0x0f, 0xb6, 0x42, 0x0c, 0x48, 0x69, 0xc0, 0x08, 0x60, 0x00, 0x00, 0x48,
    0x01, 0xc1, 0xe9, 0x0d, 0x00, 0x00, 0x00, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
];

pub(crate) const MPMC_DRAIN_QUEUE_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0xc6, 0x41, 0x11, 0x01, 0x48, 0x89, 0xce,
    0x8b, 0x41, 0x2c, 0x8b, 0x49, 0x30, 0xeb, 0x12, 0x66, 0x66, 0x66, 0x2e,
];

pub(crate) const MARK_STREAMING_BIT_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x89, 0xd6, 0x89, 0xcf, 0xe8,
    0x30, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x54, 0x24, 0x2c, 0x89, 0xf9, 0x41,
];

pub(crate) const MARK_STREAMING_RAW_PROLOGUE: &[u8] = &[
    0x81, 0xe2, 0xff, 0xff, 0xff, 0x0f, 0x81, 0xfa, 0xff, 0xff, 0xff, 0x0f,
    0x74, 0x3c, 0x89, 0xd0, 0x48, 0x69, 0xc0, 0xcd, 0x49, 0x49, 0x10, 0x49,
];

/// Stops right before `mov rax, gs:[0x58]` so verification passes both before
/// and after `victory_loader::tls::redirect`.
pub(crate) const RWLOCK_ACQ_READ_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec,
    0x28, 0x48, 0x8b, 0x59, 0x18,
];

pub(crate) const RWLOCK_ACQ_WRITE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48,
    0x83, 0xec, 0x30, 0x48, 0x8b, 0x79, 0x18,
];

pub(crate) const RWLOCK_REL_READ_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28,
    0x48, 0x8b, 0x79, 0x18,
];

pub(crate) const RWLOCK_REL_WRITE_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28,
    0x8b, 0x39, 0x48, 0x89, 0xce, 0x89, 0xf9, 0x89, 0xf8, 0x81, 0xe1, 0xff,
];

pub(crate) const RWLOCK_REL_SHARED_DIRECT_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28,
    0xbf, 0xff, 0xff, 0xff,
];

/// First 13 bytes of `D3D12_WaitGfxFlushSyncSignal` (`+0x0037a50`), stopping cleanly
/// BEFORE `+0x0037a5d` (`tag_index`) which `subrender.rs` patches for 8-10 workers (Wave C.3).
pub(crate) const WAIT_GFX_FLUSH_PROLOGUE: &[u8] = &[
    0x56, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x00,
];

// ---------------------------------------------------------------------------
// Global runtime state (written once at install before any title thread runs).

/// Non-zero misaligned 48-bit sentinel packed into `SYNC_FAST_PACKED` so
/// `recomp_critical_section_lock` and `unlock` check `lock as usize == murmur_addr`
/// in a single branch without a separate `!lock.is_null()` test.
const MURMUR3_CS_UNINIT: usize = 1;
const SYNC_FAST_ADDR_MASK: u64 = (1u64 << 48) - 1;
const SYNC_FAST_TLS_SHIFT: u32 = 48;

/// Single 64-bit atomic packing `(direct_tls_offset << 48) | murmur3_cs_addr`
/// (`direct_tls_offset` is a Win64 TEB `TlsSlots` offset `< 0x2000`; `murmur3_cs_addr`
/// is a canonical 48-bit user-mode VA). Packing both fields into ONE atomic
/// prevents LLVM global-SROA from splitting `murmur3_cs_addr` (`.data`) and
/// `direct_tls_offset` (`.bss`) 46 MiB apart across two cache lines & DTLB pages.
static SYNC_FAST_PACKED: AtomicU64 = AtomicU64::new(MURMUR3_CS_UNINIT as u64);

#[cfg(test)]
#[inline]
fn pack_sync_fast(murmur_addr: usize, tls_off: usize) -> u64 {
    let addr = (murmur_addr as u64) & SYNC_FAST_ADDR_MASK;
    let off = if tls_off <= u16::MAX as usize { tls_off as u64 } else { 0 };
    (off << SYNC_FAST_TLS_SHIFT) | addr
}

#[inline]
#[cfg(any(windows, test))]
fn sync_fast_set_murmur_addr(addr: usize) {
    debug_assert!((addr as u64) <= SYNC_FAST_ADDR_MASK);
    let masked = (addr as u64) & SYNC_FAST_ADDR_MASK;
    let _ = SYNC_FAST_PACKED.fetch_update(Release, Relaxed, |cur| {
        Some((cur & !SYNC_FAST_ADDR_MASK) | masked)
    });
}

#[inline]
#[cfg(any(target_arch = "x86_64", test))]
fn sync_fast_set_tls_offset(off: usize) {
    let hi = if off <= u16::MAX as usize { (off as u64) << SYNC_FAST_TLS_SHIFT } else { 0 };
    let _ = SYNC_FAST_PACKED.fetch_update(Release, Relaxed, |cur| {
        Some((cur & SYNC_FAST_ADDR_MASK) | hi)
    });
}

/// Read-mostly globals packed into one isolated 64-byte cache line with zero
/// false sharing against mutable atomics.
#[repr(C, align(64))]
struct SyncHotGlobals {
    image_base: AtomicUsize,
    streaming_mgr_slot: AtomicUsize,
    init_tls_tid_addr: AtomicUsize,
    crit_section_wait_addr: AtomicUsize,
    title_tls_index: AtomicUsize,
}

static SYNC_HOT: SyncHotGlobals = SyncHotGlobals {
    image_base: AtomicUsize::new(0),
    streaming_mgr_slot: AtomicUsize::new(0),
    init_tls_tid_addr: AtomicUsize::new(0),
    crit_section_wait_addr: AtomicUsize::new(0),
    title_tls_index: AtomicUsize::new(0),
};

/// Relocated `wait_semaphores` table address & full non-consecutive index-byte->thread_idx
/// LUT populated from `subrender::wait_semaphores_info()` (supports up to 15 recording workers
/// across disjoint index blocks like `[21..=25, 40..=44]` with zero multi-row table collisions).
static WAIT_SEM_TABLE_ADDR: AtomicUsize = AtomicUsize::new(0);
static WAIT_SEM_INDEX_LUT: [std::sync::atomic::AtomicU8; 128] = {
    let mut arr = [const { std::sync::atomic::AtomicU8::new(0) }; 128];
    let mut i = 0usize;
    while i < 128 {
        arr[i] = std::sync::atomic::AtomicU8::new(i as u8);
        i += 1;
    }
    arr
};

/// Distributed 128-slot per-thread reader-slot RWLock upgrading `MURMUR3_PTR_CS`
/// (`MURMUR3_PTR_CS_RVA`, `RVA 0x098C_1878`, verified 10/10 xrefs go exclusively through
/// `recomp_critical_section_lock`/`unlock`): pure read-only probes in
/// `recomp_murmur3_locked_lookup_ptr` stamp only the calling thread's own
/// 64-byte-padded [`MurmurReaderSlot`] (`SeqCst` Dekker check against
/// `MURMUR3_WRITER.active`) — zero `SRWLOCK`, zero `Once::call_once`, and zero
/// cross-core RFOs on the hot read path (`V4-E3`). Rare writers acquire the
/// `WaitOnAddress`-backed 3-state writer futex, publish `active = 1` (`SeqCst`),
/// and drain active reader slots (plus the overflow counter beyond 128 live
/// threads) with exponential `spin_loop` backoff (`1..=64`) + `WaitOnAddress`.

#[cfg(windows)]
const MURMUR3_READER_SLOTS: usize = 128;
#[cfg(windows)]
const MURMUR3_SLOT_UNCLAIMED: u16 = u16::MAX;
#[cfg(windows)]
const MURMUR3_SLOT_OVERFLOW: u16 = u16::MAX - 1;
#[cfg(windows)]
const MURMUR3_MAX_BACKOFF_PAUSES: u32 = 64;
#[cfg(windows)]
const MURMUR3_WAIT_TIMEOUT_MS: u32 = 1;

#[cfg(windows)]
#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const core::ffi::c_void,
        compare_address: *const core::ffi::c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressSingle(address: *const core::ffi::c_void);
    fn WakeByAddressAll(address: *const core::ffi::c_void);
}

#[cfg(windows)]
#[repr(C, align(64))]
struct MurmurReaderSlot {
    /// `0` = idle, `1` = active reader, `2` = writer parked in `WaitOnAddress` on this slot.
    active: AtomicU32,
    /// `true` while owned by a live thread's TLS slot releaser.
    claimed: std::sync::atomic::AtomicBool,
}

#[cfg(windows)]
const _: () = assert!(std::mem::size_of::<MurmurReaderSlot>() == 64);

#[cfg(windows)]
const fn empty_murmur3_slot() -> MurmurReaderSlot {
    MurmurReaderSlot {
        active: AtomicU32::new(0),
        claimed: std::sync::atomic::AtomicBool::new(false),
    }
}

#[cfg(windows)]
#[repr(C, align(64))]
struct MurmurWriterControl {
    /// 3-state exclusive writer futex: `0` = unlocked, `1` = locked, `2` = locked with waiters.
    lock: AtomicU32,
    /// `1` while an exclusive writer is draining or holding the lock; `0` otherwise.
    active: AtomicU32,
    /// Exclusive upper bound of ever-claimed `MURMUR3_SLOTS` indices (`0..=128`).
    high_water: AtomicUsize,
    /// Currently claimed reader slot count (`0..=128`).
    claimed_count: AtomicU32,
    /// Active readers using the overflow counter when all 128 slots are occupied.
    overflow_readers: AtomicU32,
    /// Readers currently parked in `WaitOnAddress` waiting on `active` to clear.
    waiters: AtomicU32,
}

#[cfg(windows)]
const _: () = assert!(std::mem::size_of::<MurmurWriterControl>() == 64);

#[cfg(windows)]
static MURMUR3_SLOTS: [MurmurReaderSlot; MURMUR3_READER_SLOTS] =
    [const { empty_murmur3_slot() }; MURMUR3_READER_SLOTS];

#[cfg(windows)]
static MURMUR3_WRITER: MurmurWriterControl = MurmurWriterControl {
    lock: AtomicU32::new(0),
    active: AtomicU32::new(0),
    high_water: AtomicUsize::new(0),
    claimed_count: AtomicU32::new(0),
    overflow_readers: AtomicU32::new(0),
    waiters: AtomicU32::new(0),
};

#[cfg(windows)]
struct MurmurSlotReleaser(std::cell::Cell<u16>);

#[cfg(windows)]
impl Drop for MurmurSlotReleaser {
    fn drop(&mut self) {
        let idx = self.0.get() as usize;
        if idx < MURMUR3_READER_SLOTS {
            let slot = &MURMUR3_SLOTS[idx];
            if slot.active.swap(0, std::sync::atomic::Ordering::SeqCst) == 2 {
                murmur3_wake_slot_cold(&slot.active);
            }
            MURMUR3_WRITER.claimed_count.fetch_sub(1, Release);
            slot.claimed.store(false, Release);
            let _ = TLS_MURMUR3_SLOT.try_with(|c| c.set(MURMUR3_SLOT_UNCLAIMED));
        }
    }
}

#[cfg(windows)]
thread_local! {
    /// `0` = not held, `>0` = shared depth, `<0` = exclusive depth (re-entrant safety,
    /// including shared -> exclusive upgrade where `+d` transitions to `-d - 1`).
    static TLS_MURMUR3_DEPTH: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    /// Claimed `MURMUR3_SLOTS` index, `MURMUR3_SLOT_UNCLAIMED`, or `MURMUR3_SLOT_OVERFLOW`.
    static TLS_MURMUR3_SLOT: std::cell::Cell<u16> = const { std::cell::Cell::new(MURMUR3_SLOT_UNCLAIMED) };
    /// `true` while the thread's outermost shared hold is recorded in `MURMUR3_SLOTS`.
    static TLS_MURMUR3_FAST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Releases the claimed slot on thread exit; touched only on the cold claim path.
    static TLS_MURMUR3_RELEASER: MurmurSlotReleaser = MurmurSlotReleaser(std::cell::Cell::new(MURMUR3_SLOT_UNCLAIMED));
}

#[cfg(windows)]
#[inline]
fn murmur3_wait_on_address(atom: &AtomicU32, expected: u32, timeout_ms: u32) {
    // SAFETY: `atom` and `expected` are aligned 4-byte values live for the duration of the call.
    unsafe {
        let _ = WaitOnAddress(
            (atom as *const AtomicU32).cast::<core::ffi::c_void>(),
            (&expected as *const u32).cast::<core::ffi::c_void>(),
            std::mem::size_of::<u32>(),
            timeout_ms,
        );
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_wake_slot_cold(atom: &AtomicU32) {
    // SAFETY: `atom` is a live static `AtomicU32`.
    unsafe { WakeByAddressSingle((atom as *const AtomicU32).cast::<core::ffi::c_void>()) };
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_wake_all_cold(atom: &AtomicU32) {
    // SAFETY: `atom` is a live static `AtomicU32`.
    unsafe { WakeByAddressAll((atom as *const AtomicU32).cast::<core::ffi::c_void>()) };
}

#[cfg(windows)]
#[inline(always)]
fn murmur3_spin_pauses(count: u32) {
    for _ in 0..count {
        core::hint::spin_loop();
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_claim_slot() -> u16 {
    use std::sync::atomic::Ordering::SeqCst;
    for (i, slot) in MURMUR3_SLOTS.iter().enumerate() {
        if !slot.claimed.load(Relaxed)
            && slot.claimed.compare_exchange(false, true, AcqRel, Relaxed).is_ok()
        {
            MURMUR3_WRITER.claimed_count.fetch_add(1, Relaxed);
            // Publish `high_water >= i + 1` before this slot can ever be stamped `active = 1`
            // so every concurrent writer either drains this slot or published `active = 1` first.
            MURMUR3_WRITER.high_water.fetch_max(i + 1, SeqCst);
            let idx = i as u16;
            if TLS_MURMUR3_RELEASER.try_with(|r| r.0.set(idx)).is_err() {
                MURMUR3_WRITER.claimed_count.fetch_sub(1, Release);
                slot.claimed.store(false, Release);
                return MURMUR3_SLOT_OVERFLOW;
            }
            let _ = TLS_MURMUR3_SLOT.try_with(|c| c.set(idx));
            return idx;
        }
    }
    let _ = TLS_MURMUR3_SLOT.try_with(|c| c.set(MURMUR3_SLOT_OVERFLOW));
    MURMUR3_SLOT_OVERFLOW
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_abort_fast_read_cold(slot: &MurmurReaderSlot) {
    if slot.active.swap(0, std::sync::atomic::Ordering::SeqCst) == 2 {
        murmur3_wake_slot_cold(&slot.active);
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_release_overflow_cold() {
    use std::sync::atomic::Ordering::SeqCst;
    if MURMUR3_WRITER.overflow_readers.fetch_sub(1, SeqCst) == 1
        && MURMUR3_WRITER.active.load(SeqCst) != 0
    {
        murmur3_wake_all_cold(&MURMUR3_WRITER.overflow_readers);
    }
}

#[cfg(windows)]
#[inline(always)]
fn murmur3_try_acquire_fast_read() -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    let idx = TLS_MURMUR3_SLOT.with(std::cell::Cell::get);
    if idx >= MURMUR3_READER_SLOTS as u16 {
        return false;
    }
    if MURMUR3_WRITER.active.load(Acquire) != 0 {
        return false;
    }
    let slot = &MURMUR3_SLOTS[idx as usize];
    // Dekker step 1: publish `slot.active = 1` on this thread's private 64B cache line.
    let prev = slot.active.swap(1, SeqCst);
    debug_assert_eq!(prev, 0, "murmur3: fast reader slot already active on same thread");
    // Dekker step 2: confirm no writer became active before our slot write became visible.
    if MURMUR3_WRITER.active.load(SeqCst) != 0 {
        murmur3_abort_fast_read_cold(slot);
        return false;
    }
    true
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_read_lock_slow() {
    use std::sync::atomic::Ordering::SeqCst;
    loop {
        let mut pauses = 1u32;
        while MURMUR3_WRITER.active.load(Acquire) != 0 {
            if pauses <= MURMUR3_MAX_BACKOFF_PAUSES {
                murmur3_spin_pauses(pauses);
                pauses <<= 1;
            } else {
                MURMUR3_WRITER.waiters.fetch_add(1, SeqCst);
                if MURMUR3_WRITER.active.load(SeqCst) != 0 {
                    murmur3_wait_on_address(&MURMUR3_WRITER.active, 1, MURMUR3_WAIT_TIMEOUT_MS);
                }
                MURMUR3_WRITER.waiters.fetch_sub(1, Release);
            }
        }

        let mut idx = TLS_MURMUR3_SLOT.try_with(std::cell::Cell::get).unwrap_or(MURMUR3_SLOT_OVERFLOW);
        if idx == MURMUR3_SLOT_UNCLAIMED
            || (idx == MURMUR3_SLOT_OVERFLOW
                && MURMUR3_WRITER.claimed_count.load(Relaxed) < MURMUR3_READER_SLOTS as u32)
        {
            idx = murmur3_claim_slot();
        }

        if (idx as usize) < MURMUR3_READER_SLOTS {
            let slot = &MURMUR3_SLOTS[idx as usize];
            let prev = slot.active.swap(1, SeqCst);
            debug_assert_eq!(prev, 0, "murmur3: fast reader slot already active on slow path");
            if MURMUR3_WRITER.active.load(SeqCst) == 0 {
                let _ = TLS_MURMUR3_FAST.try_with(|c| c.set(true));
                let _ = TLS_MURMUR3_DEPTH.try_with(|c| c.set(1));
                return;
            }
            murmur3_abort_fast_read_cold(slot);
        } else {
            MURMUR3_WRITER.overflow_readers.fetch_add(1, SeqCst);
            if MURMUR3_WRITER.active.load(SeqCst) == 0 {
                let _ = TLS_MURMUR3_FAST.try_with(|c| c.set(false));
                let _ = TLS_MURMUR3_DEPTH.try_with(|c| c.set(1));
                return;
            }
            murmur3_release_overflow_cold();
        }
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_writer_mutex_lock() {
    let lock = &MURMUR3_WRITER.lock;
    if lock.compare_exchange(0, 1, Acquire, Relaxed).is_ok() {
        return;
    }
    let mut pauses = 1u32;
    loop {
        let state = lock.load(Relaxed);
        if state == 0 {
            if lock.compare_exchange_weak(0, 2, Acquire, Relaxed).is_ok() {
                return;
            }
            continue;
        }
        if pauses <= MURMUR3_MAX_BACKOFF_PAUSES {
            murmur3_spin_pauses(pauses);
            pauses <<= 1;
            continue;
        }
        if state == 2 || lock.compare_exchange(1, 2, Acquire, Relaxed).is_ok() {
            murmur3_wait_on_address(lock, 2, MURMUR3_WAIT_TIMEOUT_MS);
        }
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_writer_mutex_unlock() {
    let lock = &MURMUR3_WRITER.lock;
    if lock.swap(0, Release) == 2 {
        murmur3_wake_slot_cold(lock);
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_enter_exclusive_cold() {
    use std::sync::atomic::Ordering::SeqCst;
    murmur3_writer_mutex_lock();
    // Dekker step 1 (writer): block new readers before scanning `high_water` and all slots.
    MURMUR3_WRITER.active.store(1, SeqCst);
    let n = MURMUR3_WRITER.high_water.load(SeqCst).min(MURMUR3_READER_SLOTS);
    for slot in &MURMUR3_SLOTS[..n] {
        if slot.active.load(SeqCst) == 0 {
            continue;
        }
        let mut pauses = 1u32;
        loop {
            let state = slot.active.load(SeqCst);
            if state == 0 {
                break;
            }
            if pauses <= MURMUR3_MAX_BACKOFF_PAUSES {
                murmur3_spin_pauses(pauses);
                pauses <<= 1;
            } else if state == 2
                || slot.active.compare_exchange(1, 2, SeqCst, SeqCst).is_ok()
            {
                murmur3_wait_on_address(&slot.active, 2, MURMUR3_WAIT_TIMEOUT_MS);
            }
        }
    }
    let mut pauses = 1u32;
    loop {
        let count = MURMUR3_WRITER.overflow_readers.load(SeqCst);
        if count == 0 {
            break;
        }
        if pauses <= MURMUR3_MAX_BACKOFF_PAUSES {
            murmur3_spin_pauses(pauses);
            pauses <<= 1;
        } else {
            murmur3_wait_on_address(&MURMUR3_WRITER.overflow_readers, count, MURMUR3_WAIT_TIMEOUT_MS);
        }
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
fn murmur3_release_exclusive_cold() {
    use std::sync::atomic::Ordering::SeqCst;
    MURMUR3_WRITER.active.store(0, SeqCst);
    if MURMUR3_WRITER.waiters.load(SeqCst) != 0 {
        murmur3_wake_all_cold(&MURMUR3_WRITER.active);
    }
    murmur3_writer_mutex_unlock();
}

#[cfg(windows)]
#[inline(always)]
pub(crate) fn murmur3_srw_active() -> bool {
    (SYNC_FAST_PACKED.load(Relaxed) & SYNC_FAST_ADDR_MASK) != MURMUR3_CS_UNINIT as u64
}

#[cfg(windows)]
#[inline(always)]
pub(crate) fn murmur3_read_lock() {
    let cur = TLS_MURMUR3_DEPTH.with(std::cell::Cell::get);
    if cur != 0 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(if cur > 0 { cur + 1 } else { cur - 1 }));
        return;
    }
    if murmur3_try_acquire_fast_read() {
        TLS_MURMUR3_FAST.with(|c| c.set(true));
        TLS_MURMUR3_DEPTH.with(|c| c.set(1));
        return;
    }
    murmur3_read_lock_slow();
}

#[cfg(windows)]
#[inline(always)]
pub(crate) fn murmur3_read_unlock() {
    let cur = TLS_MURMUR3_DEPTH.with(std::cell::Cell::get);
    if cur > 1 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(cur - 1));
    } else if cur == 1 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(0));
        if TLS_MURMUR3_FAST.with(std::cell::Cell::get) {
            let idx = TLS_MURMUR3_SLOT.with(std::cell::Cell::get) as usize;
            debug_assert!(idx < MURMUR3_READER_SLOTS, "murmur3: fast read unlock without slot");
            let slot = &MURMUR3_SLOTS[idx];
            if slot.active.swap(0, std::sync::atomic::Ordering::SeqCst) == 2 {
                murmur3_wake_slot_cold(&slot.active);
            }
        } else {
            murmur3_release_overflow_cold();
        }
    } else if cur < -1 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(cur + 1));
    } else if cur == -1 {
        // Outermost shared hold was upgraded to exclusive by a nested `murmur3_write_lock_cold`.
        TLS_MURMUR3_DEPTH.with(|c| c.set(0));
        murmur3_release_exclusive_cold();
    }
}

#[cfg(windows)]
#[cold]
#[inline(never)]
extern "C" fn murmur3_write_lock_cold() {
    let cur = TLS_MURMUR3_DEPTH.with(std::cell::Cell::get);
    if cur < 0 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(cur - 1));
        return;
    }
    if cur > 0 {
        // Safe re-entrant shared -> exclusive upgrade: drop our single shared hold
        // before acquiring the writer mutex and draining slots (prevents deadlock).
        if TLS_MURMUR3_FAST.with(|c| c.replace(false)) {
            let idx = TLS_MURMUR3_SLOT.with(std::cell::Cell::get) as usize;
            if idx < MURMUR3_READER_SLOTS {
                let slot = &MURMUR3_SLOTS[idx];
                if slot.active.swap(0, std::sync::atomic::Ordering::SeqCst) == 2 {
                    murmur3_wake_slot_cold(&slot.active);
                }
            }
        } else {
            murmur3_release_overflow_cold();
        }
        murmur3_enter_exclusive_cold();
        TLS_MURMUR3_DEPTH.with(|c| c.set(-cur - 1));
        return;
    }
    murmur3_enter_exclusive_cold();
    TLS_MURMUR3_FAST.with(|c| c.set(false));
    TLS_MURMUR3_DEPTH.with(|c| c.set(-1));
}

#[cfg(windows)]
#[cold]
#[inline(never)]
extern "C" fn murmur3_write_unlock_cold() {
    let cur = TLS_MURMUR3_DEPTH.with(std::cell::Cell::get);
    if cur < -1 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(cur + 1));
    } else if cur == -1 {
        TLS_MURMUR3_DEPTH.with(|c| c.set(0));
        murmur3_release_exclusive_cold();
    }
}

// ---------------------------------------------------------------------------
// 1. `vic_CriticalSectionLock` (`+0x4b40`).

type InitTlsTidFn = unsafe extern "win64" fn() -> u32;
type CritSectionWaitFn = unsafe extern "win64" fn(*mut u8, u32, u64) -> u8;

#[cold]
#[inline(never)]
unsafe extern "C" fn current_title_tls_block_fallback() -> *mut u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(off) = larp_loader::direct_tls_block_offset() {
            sync_fast_set_tls_offset(off);
        }
        let block = unsafe { larp_loader::current_title_tls_block() };
        if block != 0 {
            return block as *mut u8;
        }
    }
    let tls_array: *const *mut u8;
    // SAFETY: Windows x64 TEB `gs:[0x58]` always holds `ThreadLocalStoragePointer`.
    unsafe {
        core::arch::asm!(
            "mov {}, gs:[0x58]",
            out(reg) tls_array,
            options(nostack, pure, readonly),
        );
        *tls_array.add(SYNC_HOT.title_tls_index.load(Relaxed))
    }
}

/// Non-calling fast probe of the direct TEB `TlsSlots` entry. Returns `null`
/// if `LARP_TLS_DIRECT` is inactive or this thread's slot is not yet populated,
/// letting `extern "win64"` leaf entry points tail-call a cold handler.
#[inline(always)]
pub(crate) unsafe fn current_title_tls_block_fast() -> *mut u8 {
    #[cfg(target_arch = "x86_64")]
    {
        let off = (SYNC_FAST_PACKED.load(Relaxed) >> SYNC_FAST_TLS_SHIFT) as usize;
        if off != 0 {
            let block: usize;
            // SAFETY: `off` came from `larp_loader::direct_tls_block_offset()`
            // (`TEB->TlsSlots[0..64]`, exclusively owned by `larp-loader`).
            unsafe {
                core::arch::asm!(
                    "mov {out}, gs:[{off}]",
                    off = in(reg) off,
                    out = out(reg) block,
                    options(nostack, readonly, preserves_flags),
                );
            }
            return block as *mut u8;
        }
    }
    core::ptr::null_mut()
}

#[inline(always)]
pub(crate) unsafe fn current_title_tls_block() -> *mut u8 {
    // Fast path: single local-atomic + `gs:[offset]` read without cross-crate
    // GOT indirection or potentially-unwinding fallback code inline.
    let block = unsafe { current_title_tls_block_fast() };
    if !block.is_null() {
        return block;
    }
    unsafe { current_title_tls_block_fallback() }
}

#[cold]
#[inline(never)]
unsafe fn init_tid_cold(tid_slot: *mut u32, init_tid: InitTlsTidFn) -> u32 {
    let tid = unsafe { init_tid() };
    unsafe { tid_slot.write(tid) };
    tid
}

const DEFAULT_CS_SPIN_CAP: u32 = 48;
const CS_SPIN_CAP_UNINIT: u64 = u64::MAX;
static CS_SPIN_CAP: AtomicU64 = AtomicU64::new(CS_SPIN_CAP_UNINIT);

fn parse_cs_spin_cap(raw: Option<&str>) -> u32 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_CS_SPIN_CAP;
    };
    if s.eq_ignore_ascii_case("none")
        || s.eq_ignore_ascii_case("uncapped")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("max")
    {
        return u32::MAX;
    }
    s.parse::<u32>().unwrap_or(DEFAULT_CS_SPIN_CAP)
}

#[cold]
#[inline(never)]
fn init_cs_spin_cap_cold() -> u32 {
    let cap = parse_cs_spin_cap(std::env::var("LARP_RECOMP_CS_SPIN_CAP").ok().as_deref());
    if CS_SPIN_CAP.swap(u64::from(cap), Relaxed) == CS_SPIN_CAP_UNINIT {
        tracing::info!(
            cap,
            uncapped = (cap == u32::MAX),
            "surgical recomp [sync]: critical-section spin cap (LARP_RECOMP_CS_SPIN_CAP)"
        );
    }
    cap
}

#[inline(always)]
fn cs_spin_cap() -> u32 {
    let cached = CS_SPIN_CAP.load(Relaxed);
    if cached != CS_SPIN_CAP_UNINIT {
        return cached as u32;
    }
    init_cs_spin_cap_cold()
}

#[inline(always)]
unsafe fn critical_section_lock_contended_impl(
    lock: *mut u8,
    state_atomic: &AtomicU64,
    mut state: u64,
    tid: u32,
    desired: u64,
    slow_wait: CritSectionWaitFn,
) {
    // SAFETY: caller ensures `lock` is valid for the title.
    let raw_budget = unsafe { (lock.add(0x1c) as *const u32).read() };
    let mut spin_budget = raw_budget.min(cs_spin_cap());

    // TTAS spin loop with unrolled stepped PAUSE backoff (1 -> 2 -> 4 -> 8 -> 16 pauses):
    // reduces coherency-bus pressure and SMT pipeline stall while capping console
    // spin budgets (1000-4000) so preempted owners on PC do not burn CPU cycles.
    if spin_budget != 0 {
        let mut backoff = 1u32;
        loop {
            if state == UNLOCKED_STATE
                && state_atomic
                    .compare_exchange_weak(UNLOCKED_STATE, desired, Acquire, Relaxed)
                    .is_ok()
            {
                unsafe { (lock.add(0x10) as *mut u32).write(1) };
                return;
            }
            let step = backoff.min(spin_budget);
            match step {
                1 => {
                    core::hint::spin_loop();
                }
                2 => {
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                }
                4 => {
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                }
                8 => {
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                    core::hint::spin_loop();
                }
                _ => {
                    for _ in 0..step {
                        core::hint::spin_loop();
                    }
                }
            }
            spin_budget -= step;
            if spin_budget == 0 {
                break;
            }
            backoff = (backoff << 1).min(16);
            state = state_atomic.load(Relaxed);
        }
        state = state_atomic.load(Relaxed);
        #[cfg(windows)]
        if state != UNLOCKED_STATE {
            // SAFETY: yield once to let a preempted lock owner run before OS wait.
            unsafe {
                windows_sys::Win32::System::Threading::SwitchToThread();
            }
            state = state_atomic.load(Relaxed);
        }
    }

    // Contended fallback: CAS when unlocked, otherwise yield to the title's wait helper.
    loop {
        if state == UNLOCKED_STATE {
            match state_atomic.compare_exchange(UNLOCKED_STATE, desired, Acquire, Relaxed) {
                Ok(_) => {
                    unsafe { (lock.add(0x10) as *mut u32).write(1) };
                    return;
                }
                Err(actual) => {
                    state = actual;
                    continue;
                }
            }
        }
        if unsafe { slow_wait(lock, tid, state) } != 0 {
            return;
        }
        state = state_atomic.load(Relaxed);
    }
}

#[cfg(test)]
#[cold]
#[inline(never)]
unsafe fn critical_section_lock_contended(
    lock: *mut u8,
    state_atomic: &AtomicU64,
    state: u64,
    tid: u32,
    desired: u64,
    slow_wait: CritSectionWaitFn,
) {
    unsafe { critical_section_lock_contended_impl(lock, state_atomic, state, tid, desired, slow_wait) };
}

/// Core TTAS recursive mutex lock shared by the live entry point and unit tests.
///
/// Matches `FUN_140004b40` bit-for-bit on layout and semantics:
/// - `[lock + 0x00]`: `AtomicU64` (`owner_tid << 32 | waiters_or_owned`; unlocked = `0xffff_ffff_0000_0000`)
/// - `[lock + 0x10]`: `u32` recursion depth
/// - `[lock + 0x1c]`: `u32` spin budget
#[cfg(test)]
#[inline(always)]
unsafe fn critical_section_lock_inner(
    lock: *mut u8,
    tid_slot: *mut u32,
    init_tid: InitTlsTidFn,
    slow_wait: CritSectionWaitFn,
) {
    let state_atomic = unsafe { &*(lock as *const AtomicU64) };
    let mut tid = unsafe { tid_slot.read() };
    if tid == u32::MAX {
        tid = unsafe { init_tid_cold(tid_slot, init_tid) };
    }

    // Direct CAS on the 94.2% uncontended fast path avoids the `RdBlkS -> RdBlkM`
    // two-step coherency upgrade on migrating locks; `Err(actual)` immediately
    // handles reentrant ownership (4.2%) before entering the TTAS contended path.
    let desired = (u64::from(tid) << 32) | 1;
    match state_atomic.compare_exchange(UNLOCKED_STATE, desired, Acquire, Relaxed) {
        Ok(_) => {
            unsafe { (lock.add(0x10) as *mut u32).write(1) };
        }
        Err(actual) if (actual >> 32) as u32 == tid => {
            let depth = unsafe { lock.add(0x10) as *mut u32 };
            unsafe { depth.write(depth.read().wrapping_add(1)) };
        }
        Err(actual) => {
            unsafe { critical_section_lock_contended(lock, state_atomic, actual, tid, desired, slow_wait) };
        }
    }
}

/// 3-argument cold contended entry (fits entirely in Win64 `rcx/rdx/r8` so
/// `recomp_critical_section_lock` can tail-call it with zero stack frame).
#[cold]
#[inline(never)]
unsafe extern "C" fn recomp_critical_section_contended_cold(lock: *mut u8, state: u64, tid: u32) {
    let state_atomic = unsafe { &*(lock as *const AtomicU64) };
    let desired = (u64::from(tid) << 32) | 1;
    let slow_wait: CritSectionWaitFn =
        unsafe { std::mem::transmute(SYNC_HOT.crit_section_wait_addr.load(Relaxed)) };
    unsafe { critical_section_lock_contended_impl(lock, state_atomic, state, tid, desired, slow_wait) };
}

/// 2-argument cold lazy-TID init + lock completion so `recomp_critical_section_lock`
/// remains a zero-stack-frame tail-calling leaf on the 98.4% uncontended/reentrant paths.
#[cold]
#[inline(never)]
unsafe extern "C" fn recomp_critical_section_init_and_lock_cold(lock: *mut u8, tid_slot: *mut u32) {
    let init_tid: InitTlsTidFn = unsafe { std::mem::transmute(SYNC_HOT.init_tls_tid_addr.load(Relaxed)) };
    let tid = unsafe { init_tid_cold(tid_slot, init_tid) };
    let desired = (u64::from(tid) << 32) | 1;
    let state_atomic = unsafe { &*(lock as *const AtomicU64) };
    match state_atomic.compare_exchange(UNLOCKED_STATE, desired, Acquire, Relaxed) {
        Ok(_) => unsafe { (lock.add(0x10) as *mut u32).write(1) },
        Err(actual) if (actual >> 32) as u32 == tid => unsafe {
            let depth = lock.add(0x10) as *mut u32;
            depth.write(depth.read().wrapping_add(1));
        },
        Err(actual) => unsafe { recomp_critical_section_contended_cold(lock, actual, tid) },
    }
}

/// 1-argument cold TLS-fallback + lock completion so `recomp_critical_section_lock`
/// makes zero non-tail calls on its hot path and stays a zero-stack-frame leaf.
#[cold]
#[inline(never)]
unsafe extern "C" fn recomp_critical_section_tls_fallback_cold(lock: *mut u8) {
    unsafe {
        let tls = current_title_tls_block_fallback();
        let tid_slot = tls.add(TLS_TID_OFFSET) as *mut u32;
        let tid = tid_slot.read();
        if tid == u32::MAX {
            recomp_critical_section_init_and_lock_cold(lock, tid_slot);
            return;
        }
        let desired = (u64::from(tid) << 32) | 1;
        let state_atomic = &*(lock as *const AtomicU64);
        match state_atomic.compare_exchange(UNLOCKED_STATE, desired, Acquire, Relaxed) {
            Ok(_) => {
                (lock.add(0x10) as *mut u32).write(1);
            }
            Err(actual) if (actual >> 32) as u32 == tid => {
                let depth = lock.add(0x10) as *mut u32;
                depth.write(depth.read().wrapping_add(1));
            }
            Err(actual) => {
                recomp_critical_section_contended_cold(lock, actual, tid);
            }
        }
    }
}

pub extern "win64" fn recomp_critical_section_lock(lock: *mut u8) {
    // Single 64-bit load yields both `murmur3_cs_addr` (low 48 bits) and
    // `direct_tls_offset` (high 16 bits) from one cache line / one DTLB entry.
    let fast_packed = SYNC_FAST_PACKED.load(Relaxed);
    #[cfg(windows)]
    if lock as usize == (fast_packed & SYNC_FAST_ADDR_MASK) as usize {
        murmur3_write_lock_cold();
        return;
    }
    // SAFETY: globals initialized once at install before any title thread runs.
    unsafe {
        // Issue `PREFETCHW` (`0F 0D /1` — architectural NOP on CPUs without `prfchw`,
        // exclusive `RdBlkM` RFO + DTLB walk start on Zen 4 / Intel Broadwell+) so the
        // lock's cache-line acquisition overlaps the TEB -> TLS -> TID dependency chain
        // before `LOCK CMPXCHG` executes.
        #[cfg(target_arch = "x86_64")]
        core::arch::asm!(
            "prefetchw [{p}]",
            p = in(reg) lock,
            options(nostack, readonly, preserves_flags),
        );
        let tls = {
            #[cfg(target_arch = "x86_64")]
            {
                let off = (fast_packed >> SYNC_FAST_TLS_SHIFT) as usize;
                if off != 0 {
                    let block: usize;
                    core::arch::asm!(
                        "mov {out}, gs:[{off}]",
                        off = in(reg) off,
                        out = out(reg) block,
                        options(nostack, readonly, preserves_flags),
                    );
                    block as *mut u8
                } else {
                    core::ptr::null_mut()
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = fast_packed;
                core::ptr::null_mut()
            }
        };
        if tls.is_null() {
            recomp_critical_section_tls_fallback_cold(lock);
            return;
        }
        let tid_slot = tls.add(TLS_TID_OFFSET) as *mut u32;
        let tid = tid_slot.read();
        if tid == u32::MAX {
            recomp_critical_section_init_and_lock_cold(lock, tid_slot);
            return;
        }
        let desired = (u64::from(tid) << 32) | 1;
        let state_atomic = &*(lock as *const AtomicU64);
        match state_atomic.compare_exchange(UNLOCKED_STATE, desired, Acquire, Relaxed) {
            Ok(_) => {
                (lock.add(0x10) as *mut u32).write(1);
            }
            Err(actual) if (actual >> 32) as u32 == tid => {
                let depth = lock.add(0x10) as *mut u32;
                depth.write(depth.read().wrapping_add(1));
            }
            Err(actual) => {
                recomp_critical_section_contended_cold(lock, actual, tid);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. `vic_MpmcPriorityPop` (`+0x4d9d9f0`, inlining `+0x4d9da50` & `+0x4d9da60`).

const MPMC_RING_STRIDE: usize = 0x6008;
const MPMC_RING_MASK: u32 = 0x7ff; // 2048 slots
const MPMC_RING_CAP: u32 = 0x800;
const MPMC_MAX_BACKOFF: u32 = 16;

#[inline(always)]
fn mpmc_spin_backoff(backoff: &mut u32) {
    for _ in 0..*backoff {
        core::hint::spin_loop();
    }
    *backoff = (*backoff << 1).min(MPMC_MAX_BACKOFF);
}

/// Out-of-line Vyukov bounded MPMC dequeue (`+0x4d9da60`), invoked only when
/// `recomp_mpmc_priority_pop` observes `head != tail` and `seq >= tail + 1`
/// (loaded with `Acquire` ordering).
///
/// Layout of each ring (`0x6008` bytes):
/// - `[ring + 0x00]`: `AtomicU32` enqueue head
/// - `[ring + 0x04]`: `AtomicU32` dequeue tail
/// - `[ring + 0x08..0x2008]`: `[AtomicU32; 2048]` per-slot sequence numbers
/// - `[ring + 0x2008..0x6008]`: `[u64; 2048]` per-slot payloads
#[inline(never)]
unsafe fn mpmc_dequeue_nonempty(ring: *mut u8, mut tail: u32, mut seq: u32) -> usize {
    // SAFETY: `ring` points to a valid `0x6008`-byte Vyukov priority ring, and
    // `seq` was loaded with `Acquire` from `ring + 0x08 + (tail & MASK) * 4`.
    unsafe {
        let tail_atomic = &*(ring.add(0x04) as *const AtomicU32);
        let mut slot_idx = (tail & MPMC_RING_MASK) as usize;
        let mut seq_atomic = &*(ring.add(0x08 + slot_idx * 4) as *const AtomicU32);
        let mut backoff = 1u32;
        loop {
            let diff = seq.wrapping_sub(tail.wrapping_add(1)) as i32;
            if diff == 0 {
                #[cfg(target_arch = "x86_64")]
                std::arch::x86_64::_mm_prefetch(
                    ring.add(0x2008 + slot_idx * 8).cast(),
                    std::arch::x86_64::_MM_HINT_T0,
                );
                match tail_atomic.compare_exchange_weak(
                    tail,
                    tail.wrapping_add(1),
                    Relaxed,
                    Relaxed,
                ) {
                    Ok(_) => {
                        let val = (ring.add(0x2008 + slot_idx * 8) as *const usize).read();
                        seq_atomic.store(tail.wrapping_add(MPMC_RING_CAP), Release);
                        return val;
                    }
                    Err(_) => {
                        // Back off and reload `tail` before re-reading `seq` so
                        // contending consumers stop hammering the shared 64B line.
                        mpmc_spin_backoff(&mut backoff);
                        tail = tail_atomic.load(Relaxed);
                    }
                }
            } else if diff > 0 {
                // Another consumer advanced `tail`; back off, reload, and retry.
                mpmc_spin_backoff(&mut backoff);
                tail = tail_atomic.load(Relaxed);
            } else {
                // Queue is empty (`diff < 0`); try next lower priority.
                return 0;
            }
            slot_idx = (tail & MPMC_RING_MASK) as usize;
            seq_atomic = &*(ring.add(0x08 + slot_idx * 4) as *const AtomicU32);
            seq = seq_atomic.load(Acquire);
        }
    }
}

/// Returns `(1u32 << shift)` when `ht` encodes `head != tail`, else `0`
/// (branchless `cmp; setne; shl` on x86-64).
#[inline(always)]
fn mpmc_nonempty_bit(ht: u64, shift: u32) -> u32 {
    u32::from((ht as u32) != ((ht >> 32) as u32)) << shift
}

/// Fast-checks `seq` with `Acquire` before calling the out-of-line dequeue
/// helper, skipping false positives when a producer has reserved `head` but
/// not yet published `seq = tail + 1`. Records `saw_unpublished` instead of
/// stalling inside `PAUSE` so lower-priority ready rings execute immediately.
#[inline(always)]
unsafe fn mpmc_try_pop_ring(ring: *mut u8, tail: u32, saw_unpublished: &mut bool) -> usize {
    // SAFETY: `ring` points to a valid `0x6008`-byte Vyukov priority ring and
    // `tail` was loaded from `[ring + 0x04]`.
    unsafe {
        let slot_idx = (tail & MPMC_RING_MASK) as usize;
        let seq = (&*(ring.add(0x08 + slot_idx * 4) as *const AtomicU32)).load(Acquire);
        let diff = seq.wrapping_sub(tail.wrapping_add(1)) as i32;
        if diff >= 0 {
            mpmc_dequeue_nonempty(ring, tail, seq)
        } else {
            *saw_unpublished = true;
            0
        }
    }
}

/// Out-of-line high-to-low consumer over a 4-ring candidate bitmask so the hot
/// empty-scan loop in [`recomp_mpmc_priority_pop`] keeps minimal register
/// pressure and zero stack spills.
#[inline(never)]
unsafe fn mpmc_pop_chunk_nonempty(
    top_ring: *mut u8,
    tails: &[u32; 4],
    mut mask: u32,
    saw_unpublished: &mut bool,
) -> usize {
    // SAFETY: caller guarantees every set bit `b` in `mask` (strictly within
    // `0..=3`) corresponds to an in-bounds ring at
    // `top_ring - (3 - b) * MPMC_RING_STRIDE` with observed `tail = tails[b]`.
    unsafe {
        while mask != 0 {
            let bit = 31 - mask.leading_zeros();
            mask ^= 1u32 << bit;
            let idx = (bit as usize) & 3;
            let ring = top_ring.sub((3 - idx) * MPMC_RING_STRIDE);
            let val = mpmc_try_pop_ring(ring, tails[idx], saw_unpublished);
            if val != 0 {
                return val;
            }
        }
        0
    }
}

/// Lock-free multi-priority Vyukov MPMC queue popper (`+0x4d9d9f0`).
///
/// Safety note on shadow bitmasks: `MPMC_PRIORITY_PUSH_PROLOGUE` (`+0x4da41a0`)
/// tail-jumps directly to the unhooked single-ring enqueue at `+0x4da41c0`, and
/// `recomp_mpmc_priority_push` receives `(queue, item)` with an unclamped `u8`
/// priority rather than `pool`. Because unhooked title callers may enqueue
/// straight into `base + prio * 0x6008`, skipping rings via a push-hook bitmask
/// would risk lost wakeups / dropped jobs.
///
/// Instead, this scans descending 4-ring chunks with zero per-ring branches so
/// OoO execution issues all 4 `head`/`tail` loads in parallel (4x MLP, one
/// branch per 4 rings) while keeping strict priority-ordered early exit and
/// deferring `spin_loop()` until returning `0`.
///
/// Layout of `pool` (`*const u8`):
/// - `[pool + 0x08]`: `*mut u8` base pointer to array of priority rings
/// - `[pool + 0x18]`: `i32` highest priority index (inclusive; `< 0` means none)
pub extern "win64" fn recomp_mpmc_priority_pop(pool: *const u8) -> usize {
    // SAFETY: `pool` is a valid RAGE priority queue array passed by the title.
    unsafe {
        let top_prio = (pool.add(0x18) as *const i32).read();
        if top_prio < 0 {
            return 0;
        }
        let base = (pool.add(0x08) as *const *mut u8).read();
        let mut rem = (top_prio as usize) + 1;
        let mut ring = base.add((top_prio as usize) * MPMC_RING_STRIDE);
        let mut saw_unpublished = false;

        while rem >= 4 {
            let r0 = ring;
            let r1 = r0.sub(MPMC_RING_STRIDE);
            let r2 = r1.sub(MPMC_RING_STRIDE);
            let r3 = r2.sub(MPMC_RING_STRIDE);
            // Single 64-bit load of adjacent `head` (+0x00) and `tail` (+0x04)
            // for 4 rings back-to-back with no intermediate conditional branches.
            let ht0 = (&*(r0 as *const AtomicU64)).load(Relaxed);
            let ht1 = (&*(r1 as *const AtomicU64)).load(Relaxed);
            let ht2 = (&*(r2 as *const AtomicU64)).load(Relaxed);
            let ht3 = (&*(r3 as *const AtomicU64)).load(Relaxed);
            let mask = mpmc_nonempty_bit(ht0, 3)
                | mpmc_nonempty_bit(ht1, 2)
                | mpmc_nonempty_bit(ht2, 1)
                | mpmc_nonempty_bit(ht3, 0);
            if mask != 0 {
                let tails = [
                    (ht3 >> 32) as u32,
                    (ht2 >> 32) as u32,
                    (ht1 >> 32) as u32,
                    (ht0 >> 32) as u32,
                ];
                let val = mpmc_pop_chunk_nonempty(r0, &tails, mask, &mut saw_unpublished);
                if val != 0 {
                    return val;
                }
            }
            if rem == 4 {
                if saw_unpublished {
                    core::hint::spin_loop();
                }
                return 0;
            }
            rem -= 4;
            ring = r3.sub(MPMC_RING_STRIDE);
        }

        let val = match rem {
            1 => {
                let ht0 = (&*(ring as *const AtomicU64)).load(Relaxed);
                let tail0 = (ht0 >> 32) as u32;
                if (ht0 as u32) != tail0 {
                    mpmc_try_pop_ring(ring, tail0, &mut saw_unpublished)
                } else {
                    0
                }
            }
            2 => {
                let r0 = ring;
                let r1 = r0.sub(MPMC_RING_STRIDE);
                let ht0 = (&*(r0 as *const AtomicU64)).load(Relaxed);
                let ht1 = (&*(r1 as *const AtomicU64)).load(Relaxed);
                let mask = mpmc_nonempty_bit(ht0, 3) | mpmc_nonempty_bit(ht1, 2);
                if mask != 0 {
                    let tails = [0, 0, (ht1 >> 32) as u32, (ht0 >> 32) as u32];
                    mpmc_pop_chunk_nonempty(r0, &tails, mask, &mut saw_unpublished)
                } else {
                    0
                }
            }
            3 => {
                let r0 = ring;
                let r1 = r0.sub(MPMC_RING_STRIDE);
                let r2 = r1.sub(MPMC_RING_STRIDE);
                let ht0 = (&*(r0 as *const AtomicU64)).load(Relaxed);
                let ht1 = (&*(r1 as *const AtomicU64)).load(Relaxed);
                let ht2 = (&*(r2 as *const AtomicU64)).load(Relaxed);
                let mask = mpmc_nonempty_bit(ht0, 3)
                    | mpmc_nonempty_bit(ht1, 2)
                    | mpmc_nonempty_bit(ht2, 1);
                if mask != 0 {
                    let tails = [
                        0,
                        (ht2 >> 32) as u32,
                        (ht1 >> 32) as u32,
                        (ht0 >> 32) as u32,
                    ];
                    mpmc_pop_chunk_nonempty(r0, &tails, mask, &mut saw_unpublished)
                } else {
                    0
                }
            }
            _ => 0,
        };
        if val != 0 {
            return val;
        }
        if saw_unpublished {
            core::hint::spin_loop();
        }
        0
    }
}

// ---------------------------------------------------------------------------
// 3. `vic_MarkStreamingBit` (`+0x4d9ed60`) & `vic_MarkStreamingBitRaw` (`+0x4d9edf0`).

#[cold]
#[inline(never)]
unsafe extern "C" fn mark_streaming_sentinel_cold(mgr: *const u8) {
    unsafe {
        let base = (mgr.add(0x7678) as *const *const u8).read();
        let slot = &*(base.add(0x10_4948) as *const AtomicU32);
        if (slot.load(Relaxed) & 0x4000) == 0 {
            slot.fetch_or(0x4000, Relaxed);
        }
    }
}

#[inline(always)]
unsafe fn mark_streaming_bit_raw_inner(mgr: *const u8, id: u32) {
    let idx = id & 0x0fff_ffff;
    // SAFETY: `mgr` points to the title's initialized streaming residency table.
    unsafe {
        if idx == 0x0fff_ffff {
            mark_streaming_sentinel_cold(mgr);
            return;
        }

        // Exact magic-multiply division by 503 (`0x1f7`): `2^37 / 503 = 0x104949cd`.
        let prod = (idx as u64).wrapping_mul(0x1049_49cd);
        let q = (prod >> 37) as u32;
        let word_idx = (prod >> 42) as usize;
        let rem = idx.wrapping_sub(q.wrapping_mul(503)) as usize;
        let bit_mask = 1u32 << (q & 31);

        let table_ptr = (mgr.add(rem * 160 + 0x58) as *const *const AtomicU32).read();
        let slot = &*table_ptr.add(word_idx);
        // Test-before-LOCK OR: avoids exclusive cache-line RFOs when already marked.
        if (slot.load(Relaxed) & bit_mask) == 0 {
            slot.fetch_or(bit_mask, Relaxed);
        }
    }
}

/// Reads the live `[mgr + rem * 160 + 0x58]` bitset pointer on every call.
/// Retail 1.0.2.1 `strStreamingInfoManager` (`+0x764b240`) has NO generation
/// counter: `+0x2596a10` explicitly frees and reallocates all 503 pointers in
/// place (and `+0x2595da0` frees `mgr` on shutdown), so an unhooked 503-pointer
/// mirror is not provably sound across re-init/teardown.
pub extern "win64" fn recomp_mark_streaming_bit(base_id: u32, packed: u32) {
    // SAFETY: `SYNC_HOT.streaming_mgr_slot` points to `[resolve_rva(image_base, STREAMING_MGR_PTR_RVA)]`.
    unsafe {
        let mgr_slot = SYNC_HOT.streaming_mgr_slot.load(Relaxed) as *const *const u8;
        let mgr = mgr_slot.read();
        let low = packed & 0x003f_ffff;
        let delta = if low == 0x003f_ffff { u32::MAX } else { low };
        let id = delta.wrapping_add(base_id);
        mark_streaming_bit_raw_inner(mgr, id);
    }
}

pub extern "win64" fn recomp_mark_streaming_bit_raw(mgr: *const u8, id: u32) {
    unsafe { mark_streaming_bit_raw_inner(mgr, id) };
}

// ---------------------------------------------------------------------------
// 4. `vic_MpmcDrainQueue` (`+0x4d9d900` — #12 hottest self).

type DrainItemFn = unsafe extern "win64" fn(*mut u8);

/// Drains a lock-free Vyukov MPMC queue (`+0x4d9d900`), replacing the title's
/// implicit-`LOCK` `XCHG [mem], reg` sequence release with a plain `Release`
/// store (`MOV` on x86-64) and hoisting ring metadata outside the loop.
#[inline(always)]
unsafe fn mpmc_drain_queue_inner(q: *mut u8, handle_item: DrainItemFn) {
    // SAFETY: offsets verified against `+0x4d9d900` disassembly.
    unsafe {
        *q.add(0x11) = 1;
        let tail_atomic = &*(q.add(0x2c) as *const AtomicU32);
        let head_atomic = &*(q.add(0x30) as *const AtomicU32);

        if tail_atomic.load(Relaxed) == head_atomic.load(Relaxed) {
            return;
        }

        let cap = (q.add(0x28) as *const u32).read();
        let mask = cap.wrapping_sub(1);
        let seq_base = *(q.add(0x38) as *const *const AtomicU32);
        let val_base = *(q.add(0x40) as *const *const *mut u8);

        while tail_atomic.load(Relaxed) != head_atomic.load(Relaxed) {
            loop {
                let tail = tail_atomic.load(Relaxed);
                let slot = (tail & mask) as usize;
                let seq_atomic = &*seq_base.add(slot);
                let seq = seq_atomic.load(Acquire);
                let next = tail.wrapping_add(1);
                if seq == next {
                    if tail_atomic
                        .compare_exchange_weak(tail, next, Relaxed, Relaxed)
                        .is_ok()
                    {
                        let item = *val_base.add(slot);
                        // Plain Release store (`MOV`) replaces `XCHG [mem], reg` (`LOCK` barrier).
                        seq_atomic.store(tail.wrapping_add(cap), Release);
                        if (*item.add(0x1c6)).wrapping_sub(1) <= 2 {
                            handle_item(item);
                        }
                        break;
                    }
                } else if next > seq {
                    break;
                }
            }
        }
    }
}

pub extern "win64" fn recomp_mpmc_drain_queue(q: *mut u8) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    // SAFETY: `SYNC_HOT.image_base` is initialized once before detours are installed.
    unsafe {
        let handle_item: DrainItemFn = std::mem::transmute(base + MPMC_DRAIN_ITEM_RVA);
        mpmc_drain_queue_inner(q, handle_item);
    }
}

// ---------------------------------------------------------------------------
// 5. `SYNC_UnlockCriticalSection` (`+0x4d9dab0`, 15,073 xrefs).

type CritSectionWakeFn = unsafe extern "win64" fn(*mut u8);

#[cold]
#[inline(never)]
unsafe extern "C" fn critical_section_wake_cold(lock: *mut u8) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    let wake: CritSectionWakeFn = unsafe { std::mem::transmute(base + CRIT_SECTION_WAKE_RVA) };
    unsafe { wake(lock) };
}

#[cold]
#[inline(never)]
unsafe extern "C" fn critical_section_unlock_zero_low_and_wake_cold(lock: *mut u8, mut state: u64) {
    // SAFETY: caller owns `lock` and observed `(state as u32) == 0`.
    let state_atomic = unsafe { &*(lock as *const AtomicU64) };
    let prev = loop {
        let desired = UNLOCKED_STATE | u64::from((state as u32).wrapping_sub(1));
        match state_atomic.compare_exchange_weak(state, desired, Release, Relaxed) {
            Ok(_) => break state,
            Err(actual) => {
                state = actual;
                core::hint::spin_loop();
            }
        }
    };
    if (prev as u32) & 0xffff_fffe != 0 {
        unsafe { critical_section_wake_cold(lock) };
    }
}

/// Single wait-free `LOCK XADD` delta for unlocking `[lock + 0x00]` when `(state as u32) != 0`.
///
/// While the caller holds the lock, upper 32 bits (`owner`) are constant and waiters only
/// increment lower 32 bits (`low >= 1`, so `low - 1` never borrows).
/// `0xffff_fffe_ffff_ffff - (state & 0xffff_ffff_0000_0000)` equals
/// `((0xffff_ffff - owner) << 32) - 1`, atomically setting high 32 bits to
/// `0xffff_ffff` and decrementing `low` by 1.
#[inline(always)]
fn critical_section_unlock_xadd_delta(state: u64) -> u64 {
    (u64::from(!(state >> 32) as u32) << 32).wrapping_sub(1)
}

/// Core wait-free `LOCK XADD` unlock logic used by unit tests without invoking the
/// title's wake helper. Returns `true` when waiters remain.
#[cfg(test)]
#[inline(always)]
unsafe fn critical_section_unlock_core(lock: *mut u8) -> bool {
    // SAFETY: caller owns `lock` (`[lock + 0x00]` high 32 bits = owner TID, low 32 bits >= 1).
    unsafe {
        let depth_ptr = lock.add(0x10) as *mut u32;
        let next_depth = depth_ptr.read().wrapping_sub(1);
        depth_ptr.write(next_depth);
        if next_depth != 0 {
            return false;
        }
        let state_atomic = &*(lock as *const AtomicU64);
        let mut state = state_atomic.load(Relaxed);
        let prev = if (state as u32) != 0 {
            state_atomic.fetch_add(critical_section_unlock_xadd_delta(state), Release)
        } else {
            loop {
                let desired = UNLOCKED_STATE | u64::from((state as u32).wrapping_sub(1));
                match state_atomic.compare_exchange_weak(state, desired, Release, Relaxed) {
                    Ok(_) => break state,
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        };
        (prev as u32) & 0xffff_fffe != 0
    }
}

pub extern "win64" fn recomp_critical_section_unlock(lock: *mut u8) {
    #[cfg(windows)]
    if lock as usize == (SYNC_FAST_PACKED.load(Relaxed) & SYNC_FAST_ADDR_MASK) as usize {
        murmur3_write_unlock_cold();
        return;
    }
    // SAFETY: mirrors `+0x4d9dab0` bit-for-bit via a single wait-free `LOCK XADD`
    // reading `owner` from `[lock + 0x00]` (same cache line as `depth` at `+0x10`,
    // avoiding extra TEB TLS loads and CAS retries). Every cold path is a tail-called
    // `extern "C"` helper so the hot path stays a zero-stack-frame leaf with no SEH.
    unsafe {
        let depth_ptr = lock.add(0x10) as *mut u32;
        let next_depth = depth_ptr.read().wrapping_sub(1);
        depth_ptr.write(next_depth);
        if next_depth != 0 {
            return;
        }
        let state_atomic = &*(lock as *const AtomicU64);
        let state = state_atomic.load(Relaxed);
        if (state as u32) == 0 {
            critical_section_unlock_zero_low_and_wake_cold(lock, state);
            return;
        }
        let prev = state_atomic.fetch_add(critical_section_unlock_xadd_delta(state), Release);
        if (prev as u32) & 0xffff_fffe != 0 {
            critical_section_wake_cold(lock);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. `SYNC_PushMpmcPriorityQueue` (`+0x4da41a0`).

pub extern "win64" fn recomp_mpmc_priority_push(queue: *mut u8, item: *mut u8) {
    // SAFETY: mirrors `+0x4da41a0` bit-for-bit with bounded `spin_loop()` backoff.
    unsafe {
        let prio = item.add(0x0c).read() as usize;
        let ring = queue.add(prio * 0x6008);
        let tail_atomic = &*(ring as *const AtomicU32);
        let mut pos = tail_atomic.load(Relaxed);
        let mut backoff = 1u32;
        loop {
            let slot = (pos & 0x7ff) as usize;
            let seq_slot = &*(ring.add(0x08 + slot * 4) as *const AtomicU32);
            if seq_slot.load(Acquire) != pos {
                mpmc_spin_backoff(&mut backoff);
                pos = tail_atomic.load(Relaxed);
                continue;
            }
            let next = pos.wrapping_add(1);
            match tail_atomic.compare_exchange_weak(pos, next, Relaxed, Relaxed) {
                Ok(_) => {
                    (ring.add(0x2008 + slot * 8) as *mut *mut u8).write(item);
                    seq_slot.store(next, Release);
                    return;
                }
                Err(_) => {
                    mpmc_spin_backoff(&mut backoff);
                    pos = tail_atomic.load(Relaxed);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. RWLock acquire/release family (`+0x00716e0`, `+0x00fd6e0`, `+0x02c59f0`, `+0x0465670`).

type GetRwTidFn = unsafe extern "win64" fn() -> u64;
type WaitEventSlowFn = unsafe extern "win64" fn(*mut u8, u32, *mut i64) -> u8;

#[inline(always)]
unsafe fn rwlock_thread_id(base: usize) -> u64 {
    // SAFETY: collapses 3-4 redundant `gs:[0x58]` TLS redirect calls into 1 inline read.
    unsafe {
        let tls = current_title_tls_block();
        let init_flag = tls.add(TLS_RWLOCK_INIT_OFFSET);
        let tid_slot = tls.add(TLS_RWLOCK_TID_OFFSET) as *mut u64;
        if init_flag.read() != 1 {
            init_flag.write(1);
            let get_tid: GetRwTidFn = std::mem::transmute(base + RWLOCK_GET_TID_RVA);
            let id = get_tid();
            tid_slot.write(id);
            id
        } else {
            tid_slot.read()
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn rwlock_sem_acquire(sem: *mut u8, base: usize) {
    // SAFETY: mirrors the exact spin + `WAIT_EVENT_ACQ_SLOW_RVA` semaphore wait.
    unsafe {
        let sem_atomic = &*(sem as *const AtomicI64);
        // Cap guest spin-before-sleep to 48 iterations (preventing 16.7M uncapped
        // spin storms on contented RAGE rwlocks while preserving short-hold fast path).
        let mut spins = (((sem_atomic.load(Relaxed) as u64 as u32) >> 7) & 0x00ff_ffff).min(48);
        let mut cur = sem_atomic.load(Relaxed);
        while spins != 0 {
            if cur >= 0x1_0000_0000i64 {
                match sem_atomic.compare_exchange_weak(cur, cur.wrapping_sub(0x1_0000_0000), Acquire, Relaxed) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                }
            } else {
                core::hint::spin_loop();
                cur = sem_atomic.load(Relaxed);
            }
            spins -= 1;
        }
        let slow: WaitEventSlowFn = std::mem::transmute(base + WAIT_EVENT_ACQ_SLOW_RVA);
        let mut state = sem_atomic.load(Relaxed);
        loop {
            if state < 0x1_0000_0000i64 {
                if slow(sem, 1, &mut state) != 0 {
                    return;
                }
            } else {
                match sem_atomic.compare_exchange_weak(state, state.wrapping_sub(0x1_0000_0000), Acquire, Relaxed) {
                    Ok(_) => return,
                    Err(actual) => state = actual,
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn rwlock_sem_release(sem: *mut u8, count: u32, base: usize) {
    // SAFETY: mirrors the exact semaphore release + `WAIT_EVENT_REL_SLOW_RVA` wake.
    unsafe {
        let sem_atomic = &*(sem as *const AtomicI64);
        let add = i64::from(count) << 32;
        let slow: WaitEventSlowFn = std::mem::transmute(base + WAIT_EVENT_REL_SLOW_RVA);
        let mut state = sem_atomic.load(Relaxed);
        loop {
            if state < 0 {
                if slow(sem, count, &mut state) != 0 {
                    return;
                }
            } else {
                match sem_atomic.compare_exchange_weak(state, state.wrapping_add(add), Release, Relaxed) {
                    Ok(_) => return,
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn rwlock_wake_waiters(lock: *mut u8, state_atomic: &AtomicU32, mut cur: u32, base: usize) {
    // SAFETY: mirrors `+0x02c5a51..+0x02c5b4c` and `+0x0465693..+0x0465787`.
    unsafe {
        if (cur & 0x00ff_0000) != 0 {
            while (cur & 0x00ff_0000) != 0 {
                match state_atomic.compare_exchange_weak(cur, cur.wrapping_sub(0x1_0000), AcqRel, Relaxed) {
                    Ok(_) => {
                        rwlock_sem_release(lock.add(0x10), 1, base);
                        return;
                    }
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
            return;
        }
        if (cur & 0xff00) != 0 {
            let mut old = state_atomic.load(Relaxed);
            loop {
                match state_atomic.compare_exchange_weak(old, old & 0xffff_00ff, AcqRel, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => {
                        old = actual;
                        core::hint::spin_loop();
                    }
                }
            }
            let readers = (old >> 8) & 0xff;
            if readers != 0 {
                rwlock_sem_release(lock.add(0x08), readers, base);
            }
        }
    }
}

pub extern "win64" fn recomp_rwlock_acquire_read(lock: *mut u8) {
    // SAFETY: verified against `+0x00716e0`. Fast path checks `state` first so 99.9% of
    // uncontended read acquisitions skip `[lock + 0x18]` and TLS `rwlock_thread_id`.
    unsafe {
        let state_atomic = &*(lock as *const AtomicU32);
        let mut state = state_atomic.load(Relaxed);
        if (state & 0x0100_0000) != 0 {
            let base = SYNC_HOT.image_base.load(Relaxed);
            if rwlock_thread_id(base) == (lock.add(0x18) as *const u64).read() {
                return;
            }
        }
        let mut base_cached = 0usize;
        loop {
            if (state & 0x01ff_0000) == 0 {
                match state_atomic.compare_exchange_weak(state, state.wrapping_add(1), Acquire, Relaxed) {
                    Ok(_) => return,
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            } else {
                if base_cached == 0 {
                    base_cached = SYNC_HOT.image_base.load(Relaxed);
                    if (state & 0x0100_0000) != 0
                        && rwlock_thread_id(base_cached) == (lock.add(0x18) as *const u64).read()
                    {
                        return;
                    }
                }
                match state_atomic.compare_exchange_weak(state, state.wrapping_add(0x100), Acquire, Relaxed) {
                    Ok(_) => {
                        rwlock_sem_acquire(lock.add(0x08), base_cached);
                        state = state_atomic.load(Relaxed);
                    }
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
    }
}

pub extern "win64" fn recomp_rwlock_acquire_write(lock: *mut u8) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    // SAFETY: verified against `+0x00fd6e0`.
    unsafe {
        let tid = rwlock_thread_id(base);
        if (lock.add(0x18) as *const u64).read() == tid {
            let depth = lock.add(0x20);
            depth.write(depth.read().wrapping_add(1));
            return;
        }
        let state_atomic = &*(lock as *const AtomicU32);
        let mut state = state_atomic.load(Relaxed);
        loop {
            if (state & 0x0100_00ff) == 0 {
                match state_atomic.compare_exchange_weak(state, state | 0x0100_0000, Acquire, Relaxed) {
                    Ok(_) => {
                        lock.add(0x20).write(1);
                        (lock.add(0x18) as *mut u64).write(tid);
                        return;
                    }
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            } else {
                match state_atomic.compare_exchange_weak(state, state.wrapping_add(0x1_0000), Acquire, Relaxed) {
                    Ok(_) => {
                        rwlock_sem_acquire(lock.add(0x10), base);
                        state = state_atomic.load(Relaxed);
                    }
                    Err(actual) => {
                        state = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn rwlock_wake_waiters_cold(lock: *mut u8, state_atomic: &AtomicU32, cur: u32) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    unsafe { rwlock_wake_waiters(lock, state_atomic, cur, base) };
}

pub extern "win64" fn recomp_rwlock_unlock_read(lock: *mut u8) {
    // SAFETY: verified against `+0x02c59f0`. Fast path skips `[lock + 0x18]` + TLS TID
    // whenever no writer owns the lock (99.9% of read unlocks).
    unsafe {
        let state_atomic = &*(lock as *const AtomicU32);
        if (state_atomic.load(Relaxed) & 0x0100_0000) != 0 {
            let base = SYNC_HOT.image_base.load(Relaxed);
            if rwlock_thread_id(base) == (lock.add(0x18) as *const u64).read() {
                return;
            }
        }
        let cur = state_atomic.fetch_sub(1, Release).wrapping_sub(1);
        if (cur & 0xff) != 0 {
            return;
        }
        if (cur & 0x00ff_ff00) != 0 {
            rwlock_wake_waiters_cold(lock, state_atomic, cur);
        }
    }
}

pub extern "win64" fn recomp_rwlock_unlock_write(lock: *mut u8) {
    // SAFETY: verified against `+0x0465670`.
    unsafe {
        let state_atomic = &*(lock as *const AtomicU32);
        let cur = state_atomic.fetch_and(0xfeff_ffff, Release) & 0xfeff_ffff;
        if (cur & 0x00ff_ff00) != 0 {
            rwlock_wake_waiters_cold(lock, state_atomic, cur);
        }
    }
}

// ---------------------------------------------------------------------------
// 8. `D3D12_WaitGfxFlushSyncSignal` (`+0x0037a50`, 808 xrefs).

type FlushWaitObjFn = unsafe extern "win64" fn(*mut u8, u32);

pub extern "win64" fn recomp_wait_gfx_flush_sync(sync_ptr: *mut u32, mode: u8, flag: u8) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    // SAFETY: verified against `+0x0037a50` + `subrender::tag_stub` (`+0x0037a5d`).
    unsafe {
        let tls = current_title_tls_block();
        let raw_idx = tls.add(TLS_GFX_THREAD_IDX_OFFSET).read() as usize;
        let thread_idx = if raw_idx < WAIT_SEM_INDEX_LUT.len() {
            u32::from(WAIT_SEM_INDEX_LUT[raw_idx].load(Relaxed))
        } else {
            raw_idx as u32
        };
        let signal_bit = (thread_idx << 28).wrapping_add(0x1000_0000);
        let word = &*(sync_ptr as *const AtomicU32);
        let mut cur = word.load(Relaxed);
        if mode != 0 {
            let target = (cur >> 8) & 0xff;
            let mask = (u32::from(flag) << 25) | 0xff;
            loop {
                if target < (cur & mask) {
                    return;
                }
                match word.compare_exchange_weak(cur, cur | signal_bit, AcqRel, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        } else {
            loop {
                if (cur & (1 << 25)) != 0 {
                    return;
                }
                match word.compare_exchange_weak(cur, cur | signal_bit, AcqRel, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
        }
        let table_addr = WAIT_SEM_TABLE_ADDR.load(Relaxed);
        let table = (if table_addr != 0 { table_addr } else { base + GFX_FLUSH_EVENT_TABLE_RVA })
            as *const *mut u8;
        let event = table.add(thread_idx as usize).read();
        let wait_obj: FlushWaitObjFn = std::mem::transmute(base + GFX_FLUSH_WAIT_OBJ_RVA);
        wait_obj(event, 1);
    }
}

// ---------------------------------------------------------------------------
// Installation & introspection.

#[cold]
#[inline(never)]
unsafe fn rwlock_release_shared_wake_cold(rw: *mut u8, state_atom: &AtomicU32, mut cur: u32) {
    let base = SYNC_HOT.image_base.load(Relaxed);
    unsafe {
        if (cur & 0x00ff_0000) != 0 {
            while (cur & 0x00ff_0000) != 0 {
                match state_atom.compare_exchange_weak(
                    cur,
                    cur.wrapping_sub(0x0001_0000),
                    AcqRel,
                    Relaxed,
                ) {
                    Ok(_) => {
                        rwlock_sem_release(rw.add(0x10), 1, base);
                        return;
                    }
                    Err(actual) => {
                        cur = actual;
                        core::hint::spin_loop();
                    }
                }
            }
            return;
        }
        if (cur & 0x0000_ff00) != 0 {
            let mut s = state_atom.load(Relaxed);
            loop {
                match state_atom.compare_exchange_weak(s, s & 0xffff_00ff, AcqRel, Relaxed) {
                    Ok(_) => break,
                    Err(actual) => {
                        s = actual;
                        core::hint::spin_loop();
                    }
                }
            }
            let n_readers = (s >> 8) & 0xff;
            if n_readers != 0 {
                rwlock_sem_release(rw.add(0x08), n_readers, base);
            }
        }
    }
}

/// Replacement for `SYNC_ReleaseSharedRwLockDirect` (`+0x0323580`, 842 xrefs):
/// zero-stack leaf on the uncontended path (`cur & 0xff != 0` or no waiters),
/// outlining semaphore wakeups into [`rwlock_release_shared_wake_cold`].
pub extern "win64" fn recomp_rwlock_release_shared_direct(rw: *mut u8) {
    // SAFETY: verified instruction-by-instruction against `+0x0323580`.
    unsafe {
        let state_atom = &*(rw as *const AtomicU32);
        let cur = state_atom.fetch_sub(1, AcqRel).wrapping_sub(1);
        if (cur & 0xff) != 0 || (cur & 0x00ff_ff00) == 0 {
            return;
        }
        rwlock_release_shared_wake_cold(rw, state_atom, cur);
    }
}

/// Initializes image-base globals used by cross-module callers (e.g. `lookup`,
/// `core_rt`, `stream_gc`) even when `VICTORY_RECOMP_SYNC=0`.
#[cfg(windows)]
pub(crate) fn init_base(base: usize) {
    SYNC_HOT.image_base.store(base, Relaxed);
    SYNC_HOT.init_tls_tid_addr.store(base + INIT_TLS_TID_RVA, Relaxed);
    SYNC_HOT.crit_section_wait_addr.store(base + CRIT_SECTION_WAIT_RVA, Relaxed);
    SYNC_HOT.streaming_mgr_slot.store(base + STREAMING_MGR_PTR_RVA, Relaxed);
    SYNC_HOT.title_tls_index.store(larp_loader::title_tls_index().unwrap_or(0) as usize, Relaxed);
    #[cfg(target_arch = "x86_64")]
    sync_fast_set_tls_offset(larp_loader::direct_tls_block_offset().unwrap_or(0));
    let _ = cs_spin_cap();
}

#[cfg(windows)]
pub(crate) unsafe fn apply(
    base: usize,
    size: usize,
    pool: &mut super::DetourPool,
    wait_semaphores_info: Option<(usize, &'static [u8])>,
) -> usize {
    init_base(base);
    // Reset identity LUT then populate any added recording-worker index bytes.
    for (i, slot) in WAIT_SEM_INDEX_LUT.iter().enumerate() {
        slot.store(i as u8, Relaxed);
    }
    if let Some((table_addr, added)) = wait_semaphores_info {
        WAIT_SEM_TABLE_ADDR.store(table_addr, Relaxed);
        for (offset, &index_byte) in added.iter().enumerate() {
            let idx = usize::from(index_byte);
            if idx < WAIT_SEM_INDEX_LUT.len() {
                WAIT_SEM_INDEX_LUT[idx].store((5 + offset) as u8, Relaxed);
            }
        }
    } else {
        WAIT_SEM_TABLE_ADDR.store(base + GFX_FLUSH_EVENT_TABLE_RVA, Relaxed);
    }

    let targets = [
        FunctionTarget {
            name: "vic_CriticalSectionLock",
            offset: CRIT_SECTION_LOCK_RVA,
            prologue: CRIT_SECTION_LOCK_PROLOGUE,
            replacement: recomp_critical_section_lock as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_UnlockCriticalSection",
            offset: CRIT_SECTION_UNLOCK_RVA,
            prologue: CRIT_SECTION_UNLOCK_PROLOGUE,
            replacement: recomp_critical_section_unlock as *const () as usize,
        },
        FunctionTarget {
            name: "vic_MpmcPriorityPop",
            offset: MPMC_PRIORITY_POP_RVA,
            prologue: MPMC_PRIORITY_POP_PROLOGUE,
            replacement: recomp_mpmc_priority_pop as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_PushMpmcPriorityQueue",
            offset: MPMC_PRIORITY_PUSH_RVA,
            prologue: MPMC_PRIORITY_PUSH_PROLOGUE,
            replacement: recomp_mpmc_priority_push as *const () as usize,
        },
        FunctionTarget {
            name: "vic_MpmcDrainQueue",
            offset: MPMC_DRAIN_QUEUE_RVA,
            prologue: MPMC_DRAIN_QUEUE_PROLOGUE,
            replacement: recomp_mpmc_drain_queue as *const () as usize,
        },
        FunctionTarget {
            name: "vic_MarkStreamingBit",
            offset: MARK_STREAMING_BIT_RVA,
            prologue: MARK_STREAMING_BIT_PROLOGUE,
            replacement: recomp_mark_streaming_bit as *const () as usize,
        },
        FunctionTarget {
            name: "vic_MarkStreamingBitRaw",
            offset: MARK_STREAMING_RAW_RVA,
            prologue: MARK_STREAMING_RAW_PROLOGUE,
            replacement: recomp_mark_streaming_bit_raw as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_AcquireRwLockRead",
            offset: RWLOCK_ACQ_READ_RVA,
            prologue: RWLOCK_ACQ_READ_PROLOGUE,
            replacement: recomp_rwlock_acquire_read as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_AcquireRwLockWrite",
            offset: RWLOCK_ACQ_WRITE_RVA,
            prologue: RWLOCK_ACQ_WRITE_PROLOGUE,
            replacement: recomp_rwlock_acquire_write as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_UnlockRwLockRead",
            offset: RWLOCK_REL_READ_RVA,
            prologue: RWLOCK_REL_READ_PROLOGUE,
            replacement: recomp_rwlock_unlock_read as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_UnlockRwLockWrite",
            offset: RWLOCK_REL_WRITE_RVA,
            prologue: RWLOCK_REL_WRITE_PROLOGUE,
            replacement: recomp_rwlock_unlock_write as *const () as usize,
        },
        FunctionTarget {
            name: "SYNC_ReleaseSharedRwLockDirect",
            offset: RWLOCK_REL_SHARED_DIRECT_RVA,
            prologue: RWLOCK_REL_SHARED_DIRECT_PROLOGUE,
            replacement: recomp_rwlock_release_shared_direct as *const () as usize,
        },
        // Wave C.3: Now coexists cleanly with 8-10 worker `subrender.rs` via
        // `wait_semaphores_info` (`WAIT_SEM_TABLE_ADDR` + `WAIT_SEM_FIRST_ADDED`)
        // and 13-byte prologue stopping before `+0x3_7A5D` (`tag_index`).
        FunctionTarget {
            name: "D3D12_WaitGfxFlushSyncSignal",
            offset: WAIT_GFX_FLUSH_RVA,
            prologue: WAIT_GFX_FLUSH_PROLOGUE,
            replacement: recomp_wait_gfx_flush_sync as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    let mut cs_lock_ok = false;
    let mut cs_unlock_ok = false;
    for t in &targets {
        if let Some(reason) = super::detour_skip_reason(t.offset) {
            match reason {
                super::DetourSkipReason::ViperCompat => tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [sync]: deferred for VIper compatibility (VIPER_OFF=1 or LARP_VIPER_COMPAT=0 restores)"
                ),
                super::DetourSkipReason::ColdCrossModule => tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [sync]: retired cold cross-module detour (default OFF; LARP_RECOMP_COLD_LOCKS=1 restores)"
                ),
            }
            continue;
        }
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                if t.offset == CRIT_SECTION_LOCK_RVA {
                    cs_lock_ok = true;
                } else if t.offset == CRIT_SECTION_UNLOCK_RVA {
                    cs_unlock_ok = true;
                }
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [sync]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [sync]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [sync]: detour install failed"
                );
            }
        }
    }
    if cs_lock_ok && cs_unlock_ok {
        sync_fast_set_murmur_addr(base + MURMUR3_PTR_CS_RVA);
        tracing::info!(
            cs = format_args!("{:#x}", base + MURMUR3_PTR_CS_RVA),
            slots = MURMUR3_READER_SLOTS,
            "surgical recomp [sync]: MURMUR3_PTR_CS upgraded to distributed reader-slot RWLock"
        );
    }
    let _ = &STATS;
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    static INIT_CALLS: AtomicU32 = AtomicU32::new(0);
    static WAIT_CALLS: AtomicU32 = AtomicU32::new(0);

    unsafe extern "win64" fn fake_init_tid() -> u32 {
        INIT_CALLS.fetch_add(1, Relaxed);
        0x42
    }

    unsafe extern "win64" fn fake_slow_wait(lock: *mut u8, tid: u32, _state: u64) -> u8 {
        WAIT_CALLS.fetch_add(1, Relaxed);
        // Simulate acquiring the lock inside the OS wait helper.
        unsafe {
            (&*(lock as *const AtomicU64)).store(((tid as u64) << 32) | 1, Release);
            (lock.add(0x10) as *mut u32).write(1);
        }
        1
    }

    #[test]
    fn critical_section_lock_covers_lazy_tid_reentrant_ttas_and_slow_wait() {
        INIT_CALLS.store(0, Relaxed);
        WAIT_CALLS.store(0, Relaxed);

        let mut lock_words = [0u64; 5];
        let lock = lock_words.as_mut_ptr() as *mut u8;
        let mut tid_slot: u32 = u32::MAX;
        unsafe {
            (lock as *mut u64).write(UNLOCKED_STATE);
            (lock.add(0x1c) as *mut u32).write(4);

            // First acquire: initializes lazy TID and acquires via TTAS CAS.
            critical_section_lock_inner(lock, &mut tid_slot, fake_init_tid, fake_slow_wait);
            assert_eq!(tid_slot, 0x42);
            assert_eq!(INIT_CALLS.load(Relaxed), 1);
            assert_eq!(WAIT_CALLS.load(Relaxed), 0);
            assert_eq!((lock as *const u64).read(), (0x42u64 << 32) | 1);
            assert_eq!((lock.add(0x10) as *const u32).read(), 1);

            // Reentrant acquire: increments recursion depth without CAS or wait.
            critical_section_lock_inner(lock, &mut tid_slot, fake_init_tid, fake_slow_wait);
            assert_eq!((lock.add(0x10) as *const u32).read(), 2);
            assert_eq!(WAIT_CALLS.load(Relaxed), 0);

            // Held by another thread (TID 0x99): exhausts spin budget and calls slow_wait.
            (lock as *mut u64).write((0x99u64 << 32) | 1);
            (lock.add(0x10) as *mut u32).write(1);
            critical_section_lock_inner(lock, &mut tid_slot, fake_init_tid, fake_slow_wait);
            assert_eq!(WAIT_CALLS.load(Relaxed), 1);
            assert_eq!((lock as *const u64).read(), (0x42u64 << 32) | 1);
            assert_eq!((lock.add(0x10) as *const u32).read(), 1);
        }
    }

    #[test]
    fn mpmc_priority_pop_pops_highest_nonempty_priority_and_updates_seq() {
        let mut rings = vec![0u64; 2 * MPMC_RING_STRIDE / 8];
        // Ring 0 has one ready item at slot 0: head=1, tail=0, seq[0]=1, val[0]=0x1234_5678.
        // Ring 1 is empty: head=5, tail=5.
        unsafe {
            let r0 = rings.as_mut_ptr().cast::<u8>();
            (r0 as *mut u32).write(1); // head
            (r0.add(0x04) as *mut u32).write(0); // tail
            (r0.add(0x08) as *mut u32).write(1); // seq[0] = tail + 1
            (r0.add(0x2008) as *mut usize).write(0x1234_5678);

            let r1 = r0.add(MPMC_RING_STRIDE);
            (r1 as *mut u32).write(5);
            (r1.add(0x04) as *mut u32).write(5);

            let mut pool_words = [0u64; 4];
            let pool = pool_words.as_mut_ptr() as *mut u8;
            (pool.add(0x08) as *mut *mut u8).write(r0);
            (pool.add(0x18) as *mut i32).write(1);

            let got = recomp_mpmc_priority_pop(pool);
            assert_eq!(got, 0x1234_5678);
            assert_eq!((r0.add(0x04) as *const u32).read(), 1);
            assert_eq!((r0.add(0x08) as *const u32).read(), MPMC_RING_CAP);

            // Second pop finds both rings empty.
            assert_eq!(recomp_mpmc_priority_pop(pool), 0);
        }
    }

    #[test]
    fn mark_streaming_bit_matches_magic_mod_503_and_sentinel() {
        let mut mgr = vec![0u8; 0x10_0000];
        let mut bitset = vec![0u32; 4096];
        let mut sentinel_buf = vec![0u8; 0x10_5000];

        // Pick idx = 503 * 37 + 19 = 18630 -> q = 37, rem = 19, word = 1, bit = 5.
        let idx: u32 = 503 * 37 + 19;
        unsafe {
            (mgr.as_mut_ptr().add(19 * 160 + 0x58) as *mut *mut u32).write(bitset.as_mut_ptr());
            (mgr.as_mut_ptr().add(0x7678) as *mut *mut u8).write(sentinel_buf.as_mut_ptr());

            mark_streaming_bit_raw_inner(mgr.as_ptr(), idx);
            assert_eq!(bitset[1], 1u32 << 5);

            // Calling again hits the read-only fast path and keeps bit set.
            mark_streaming_bit_raw_inner(mgr.as_ptr(), idx);
            assert_eq!(bitset[1], 1u32 << 5);

            // Sentinel id 0x0fff_ffff sets bit 0x4000 at [sentinel_buf + 0x10_4948].
            mark_streaming_bit_raw_inner(mgr.as_ptr(), 0xffff_ffff);
            assert_eq!((sentinel_buf.as_ptr().add(0x10_4948) as *const u32).read(), 0x4000);
        }
    }

    static DRAINED: AtomicU32 = AtomicU32::new(0);
    unsafe extern "win64" fn count_drained(_item: *mut u8) {
        DRAINED.fetch_add(1, Relaxed);
    }

    #[test]
    fn critical_section_unlock_xadd_matches_cas_semantics() {
        let mut lock_words = [0u64; 5];
        let lock = lock_words.as_mut_ptr() as *mut u8;
        for owner in [0u32, 1, 0x42, 0x1234_5678, 0xffff_fffe] {
            for low in [1u32, 2, 3, 17, 100] {
                unsafe {
                    (lock as *mut u64).write((u64::from(owner) << 32) | u64::from(low));
                    (lock.add(0x10) as *mut u32).write(1);
                    let wake = critical_section_unlock_core(lock);
                    assert_eq!(wake, (low & 0xffff_fffe) != 0, "owner={owner:#x} low={low}");
                    assert_eq!(
                        (lock as *const u64).read(),
                        UNLOCKED_STATE | u64::from(low - 1),
                        "owner={owner:#x} low={low}"
                    );
                    assert_eq!((lock.add(0x10) as *const u32).read(), 0);
                }
            }
        }
        // Recursive depth > 1 must only decrement depth and leave state untouched.
        unsafe {
            let initial = (0x55u64 << 32) | 3;
            (lock as *mut u64).write(initial);
            (lock.add(0x10) as *mut u32).write(2);
            assert!(!critical_section_unlock_core(lock));
            assert_eq!((lock as *const u64).read(), initial);
            assert_eq!((lock.add(0x10) as *const u32).read(), 1);
            // Zero-low fallback transitions to UNLOCKED_STATE | 0xffff_ffff (`prev` low == 0 -> no wake).
            (lock as *mut u64).write(0x77u64 << 32);
            (lock.add(0x10) as *mut u32).write(1);
            assert!(!critical_section_unlock_core(lock));
            assert_eq!((lock as *const u64).read(), UNLOCKED_STATE | 0xffff_ffff);
            // Live entry point: recursive decrement and uncontended unlock without invoking wake.
            (lock as *mut u64).write((0x55u64 << 32) | 1);
            (lock.add(0x10) as *mut u32).write(2);
            recomp_critical_section_unlock(lock);
            assert_eq!((lock as *const u64).read(), (0x55u64 << 32) | 1);
            assert_eq!((lock.add(0x10) as *const u32).read(), 1);
            recomp_critical_section_unlock(lock);
            assert_eq!((lock as *const u64).read(), UNLOCKED_STATE);
            assert_eq!((lock.add(0x10) as *const u32).read(), 0);
        }
    }

    #[test]
    fn mpmc_drain_queue_drains_items_and_filters_state_1_to_3() {
        DRAINED.store(0, Relaxed);
        let mut item0 = vec![0u8; 0x200];
        let mut item1 = vec![0u8; 0x200];
        item0[0x1c6] = 2; // within 1..=3 -> calls handler
        item1[0x1c6] = 0; // outside 1..=3 -> skipped

        let mut seqs = [1u32, 2u32, 0u32, 0u32];
        let vals = [item0.as_mut_ptr(), item1.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut()];
        let mut q_words = [0u64; 10];
        let q = q_words.as_mut_ptr() as *mut u8;
        unsafe {
            (q.add(0x28) as *mut u32).write(4); // cap
            (q.add(0x2c) as *mut u32).write(0); // tail
            (q.add(0x30) as *mut u32).write(2); // head
            (q.add(0x38) as *mut *mut u32).write(seqs.as_mut_ptr());
            (q.add(0x40) as *mut *const *mut u8).write(vals.as_ptr());

            mpmc_drain_queue_inner(q, count_drained);

            assert_eq!(*q.add(0x11), 1);
            assert_eq!((q.add(0x2c) as *const u32).read(), 2);
            assert_eq!(seqs[0], 4);
            assert_eq!(seqs[1], 5);
            assert_eq!(DRAINED.load(Relaxed), 1);
        }
    }

    #[test]
    fn critical_section_spin_cap_parses_default_zero_numeric_and_uncapped() {
        assert_eq!(parse_cs_spin_cap(None), DEFAULT_CS_SPIN_CAP);
        assert_eq!(parse_cs_spin_cap(Some("")), DEFAULT_CS_SPIN_CAP);
        assert_eq!(parse_cs_spin_cap(Some("   ")), DEFAULT_CS_SPIN_CAP);
        assert_eq!(parse_cs_spin_cap(Some("invalid")), DEFAULT_CS_SPIN_CAP);
        assert_eq!(parse_cs_spin_cap(Some("-1")), DEFAULT_CS_SPIN_CAP);
        assert_eq!(parse_cs_spin_cap(Some("0")), 0);
        assert_eq!(parse_cs_spin_cap(Some(" 64 ")), 64);
        assert_eq!(parse_cs_spin_cap(Some("4294967295")), u32::MAX);
        assert_eq!(parse_cs_spin_cap(Some("none")), u32::MAX);
        assert_eq!(parse_cs_spin_cap(Some("NONE")), u32::MAX);
        assert_eq!(parse_cs_spin_cap(Some("uncapped")), u32::MAX);
        assert_eq!(parse_cs_spin_cap(Some("off")), u32::MAX);
        assert_eq!(parse_cs_spin_cap(Some("max")), u32::MAX);

        assert_eq!(4000u32.min(parse_cs_spin_cap(None)), 48);
        assert_eq!(16u32.min(parse_cs_spin_cap(None)), 16);
        assert_eq!(4000u32.min(parse_cs_spin_cap(Some("none"))), 4000);
        assert_eq!(4000u32.min(parse_cs_spin_cap(Some("0"))), 0);

        let expected =
            parse_cs_spin_cap(std::env::var("LARP_RECOMP_CS_SPIN_CAP").ok().as_deref());
        assert_eq!(cs_spin_cap(), expected);
        assert_eq!(cs_spin_cap(), expected);
    }

    #[test]
    fn mpmc_priority_pop_falls_through_unpublished_higher_ring_and_negative_top() {
        let mut rings = vec![0u64; 2 * MPMC_RING_STRIDE / 8];
        unsafe {
            let r0 = rings.as_mut_ptr().cast::<u8>();
            (r0 as *mut u32).write(1);
            (r0.add(0x04) as *mut u32).write(0);
            (r0.add(0x08) as *mut u32).write(1);
            (r0.add(0x2008) as *mut usize).write(0xdead_beef);

            // Ring 1 has head != tail (1 != 0) but seq[0] == 0 (producer not yet published).
            let r1 = r0.add(MPMC_RING_STRIDE);
            (r1 as *mut u32).write(1);
            (r1.add(0x04) as *mut u32).write(0);
            (r1.add(0x08) as *mut u32).write(0);

            let mut pool_words = [0u64; 4];
            let pool = pool_words.as_mut_ptr() as *mut u8;
            (pool.add(0x08) as *mut *mut u8).write(r0);
            (pool.add(0x18) as *mut i32).write(1);

            assert_eq!(recomp_mpmc_priority_pop(pool), 0xdead_beef);

            (pool.add(0x18) as *mut i32).write(-1);
            assert_eq!(recomp_mpmc_priority_pop(pool), 0);
        }
    }

    #[test]
    fn mpmc_priority_queue_orders_priorities_handles_wrap_and_contention() {
        use std::sync::{Arc, Barrier};

        const PRIOS: usize = 3;
        let mut rings = vec![0u64; PRIOS * MPMC_RING_STRIDE / 8];
        let mut pool_words = [0u64; 4];
        unsafe {
            let r0 = rings.as_mut_ptr().cast::<u8>();
            for p in 0..PRIOS {
                let r = r0.add(p * MPMC_RING_STRIDE);
                for i in 0..MPMC_RING_CAP {
                    (r.add(0x08 + (i as usize) * 4) as *mut u32).write(i);
                }
            }
            let pool = pool_words.as_mut_ptr().cast::<u8>();
            (pool.add(0x08) as *mut *mut u8).write(r0);
            (pool.add(0x18) as *mut i32).write((PRIOS - 1) as i32);

            // 1. Strict priority order + FIFO within each priority ring.
            let mut items = [[0u8; 16]; 5];
            let prios = [0u8, 2, 1, 2, 0];
            for (item, &prio) in items.iter_mut().zip(prios.iter()) {
                item[0x0c] = prio;
                recomp_mpmc_priority_push(r0, item.as_mut_ptr());
            }
            let expected = [
                items.as_ptr().add(1) as usize,
                items.as_ptr().add(3) as usize,
                items.as_ptr().add(2) as usize,
                items.as_ptr() as usize,
                items.as_ptr().add(4) as usize,
            ];
            for want in expected {
                assert_eq!(recomp_mpmc_priority_pop(pool), want);
            }
            assert_eq!(recomp_mpmc_priority_pop(pool), 0);

            // 2. Wrap-around at tail = u32::MAX (unpublished false-positive
            //    fallthrough on ring 2 and published dequeue on ring 1).
            let r1 = r0.add(MPMC_RING_STRIDE);
            let r2 = r0.add(2 * MPMC_RING_STRIDE);
            let last_slot = MPMC_RING_MASK as usize;
            (r2 as *mut u32).write(0);
            (r2.add(0x04) as *mut u32).write(u32::MAX);
            (r2.add(0x08 + last_slot * 4) as *mut u32).write(u32::MAX);

            (r1 as *mut u32).write(0);
            (r1.add(0x04) as *mut u32).write(u32::MAX);
            (r1.add(0x08 + last_slot * 4) as *mut u32).write(0);
            (r1.add(0x2008 + last_slot * 8) as *mut usize).write(0xcafe_babe);

            assert_eq!(recomp_mpmc_priority_pop(pool), 0xcafe_babe);
            assert_eq!((r1.add(0x04) as *const u32).read(), 0);
            assert_eq!(
                (r1.add(0x08 + last_slot * 4) as *const u32).read(),
                u32::MAX.wrapping_add(MPMC_RING_CAP)
            );
            // Reset all rings to a clean empty state for the contention test
            // (part 1 advanced head/tail/seq on slots 0..=1 across all prios).
            for p in 0..PRIOS {
                let r = r0.add(p * MPMC_RING_STRIDE);
                (r as *mut u32).write(0);
                (r.add(0x04) as *mut u32).write(0);
                for i in 0..MPMC_RING_CAP {
                    (r.add(0x08 + (i as usize) * 4) as *mut u32).write(i);
                }
            }

            // 3. Multi-threaded push/pop contention across all priorities.
            const PRODUCERS: usize = 4;
            const CONSUMERS: usize = 4;
            const PER_PRODUCER: usize = 1000;
            const TOTAL: usize = PRODUCERS * PER_PRODUCER;
            let mut stress_items = vec![[0u8; 16]; TOTAL];
            for (idx, item) in stress_items.iter_mut().enumerate() {
                let id_bytes = (idx as u32).to_le_bytes();
                item[0..4].copy_from_slice(&id_bytes);
                item[0x0c] = (idx % PRIOS) as u8;
            }
            let seen: Arc<Vec<AtomicU32>> =
                Arc::new((0..TOTAL).map(|_| AtomicU32::new(0)).collect());
            let popped = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(Barrier::new(PRODUCERS + CONSUMERS));
            let queue_addr = r0 as usize;
            let pool_addr = pool as usize;
            let items_addr = stress_items.as_mut_ptr() as usize;

            let mut handles = Vec::with_capacity(PRODUCERS + CONSUMERS);
            for pid in 0..PRODUCERS {
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    let q = queue_addr as *mut u8;
                    let base_item = items_addr as *mut [u8; 16];
                    for j in 0..PER_PRODUCER {
                        let idx = pid * PER_PRODUCER + j;
                        let item = base_item.add(idx).cast::<u8>();
                        recomp_mpmc_priority_push(q, item);
                    }
                }));
            }
            for _ in 0..CONSUMERS {
                let (b, seen, popped) =
                    (Arc::clone(&barrier), Arc::clone(&seen), Arc::clone(&popped));
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    let p = pool_addr as *const u8;
                    while popped.load(Acquire) < TOTAL {
                        let ptr = recomp_mpmc_priority_pop(p);
                        if ptr != 0 {
                            let id = (ptr as *const u32).read_unaligned() as usize;
                            assert!(id < TOTAL, "out-of-range item id {id}");
                            assert_eq!(
                                seen[id].fetch_add(1, Relaxed),
                                0,
                                "duplicate pop for item {id}"
                            );
                            popped.fetch_add(1, Release);
                        } else {
                            core::hint::spin_loop();
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(popped.load(Acquire), TOTAL);
            assert!(seen.iter().all(|c| c.load(Acquire) == 1));
            for p in 0..PRIOS {
                let r = r0.add(p * MPMC_RING_STRIDE);
                assert_eq!(
                    (r as *const u32).read(),
                    (r.add(0x04) as *const u32).read(),
                    "ring {p} not empty after draining"
                );
            }
        }
    }

    #[test]
    fn mpmc_priority_pop_chunk_boundaries_and_cross_chunk_fallthrough() {
        for prios in 1..=9usize {
            let mut rings = vec![0u64; prios * MPMC_RING_STRIDE / 8];
            let mut pool_words = [0u64; 4];
            let mut items = vec![[0u8; 16]; prios];
            unsafe {
                let r0 = rings.as_mut_ptr().cast::<u8>();
                for p in 0..prios {
                    let r = r0.add(p * MPMC_RING_STRIDE);
                    for i in 0..MPMC_RING_CAP {
                        (r.add(0x08 + (i as usize) * 4) as *mut u32).write(i);
                    }
                }
                let pool = pool_words.as_mut_ptr().cast::<u8>();
                (pool.add(0x08) as *mut *mut u8).write(r0);
                (pool.add(0x18) as *mut i32).write((prios - 1) as i32);

                // Empty scan across every chunk remainder (1, 2, 3, 4, 5..9).
                assert_eq!(recomp_mpmc_priority_pop(pool), 0, "prios={prios}");

                // Push one item into every priority ring in ascending order and
                // verify strict descending dequeue order across chunk seams.
                for (p, item) in items.iter_mut().enumerate() {
                    item[0x0c] = p as u8;
                    recomp_mpmc_priority_push(r0, item.as_mut_ptr());
                }
                for p in (0..prios).rev() {
                    let want = items.as_ptr().add(p) as usize;
                    assert_eq!(
                        recomp_mpmc_priority_pop(pool),
                        want,
                        "prios={prios} expected prio={p}"
                    );
                }
                assert_eq!(recomp_mpmc_priority_pop(pool), 0, "prios={prios}");

                // Mark the highest ring unpublished (head=1, tail=0, seq=0) and
                // verify fallthrough across chunks reaches priority 0.
                if prios >= 2 {
                    let top = r0.add((prios - 1) * MPMC_RING_STRIDE);
                    (top as *mut u32).write(1);
                    (top.add(0x04) as *mut u32).write(0);
                    (top.add(0x08) as *mut u32).write(0);
                    // Also mark a middle ring unpublished when >= 5 rings exist
                    // so fallthrough exercises both chunked and remainder paths.
                    if prios >= 5 {
                        let mid = r0.add((prios - 4) * MPMC_RING_STRIDE);
                        (mid as *mut u32).write(1);
                        (mid.add(0x04) as *mut u32).write(0);
                        (mid.add(0x08) as *mut u32).write(0);
                    }
                    items[0][0x0c] = 0;
                    recomp_mpmc_priority_push(r0, items[0].as_mut_ptr());
                    assert_eq!(
                        recomp_mpmc_priority_pop(pool),
                        items.as_ptr() as usize,
                        "prios={prios} cross-chunk fallthrough"
                    );
                    assert_eq!(recomp_mpmc_priority_pop(pool), 0, "prios={prios}");
                }
            }
        }

        // Direct test of `mpmc_pop_chunk_nonempty` bit order and `saw_unpublished`.
        let mut rings = vec![0u64; 4 * MPMC_RING_STRIDE / 8];
        unsafe {
            let base = rings.as_mut_ptr().cast::<u8>();
            let r3 = base.add(3 * MPMC_RING_STRIDE);
            let r2 = base.add(2 * MPMC_RING_STRIDE);
            let r0 = base;
            // Bit 3 (r3): unpublished -> sets saw_unpublished and falls through.
            (r3 as *mut u32).write(1);
            (r3.add(0x04) as *mut u32).write(0);
            (r3.add(0x08) as *mut u32).write(0);
            // Bit 2 (r2): published 0x2222.
            (r2 as *mut u32).write(1);
            (r2.add(0x04) as *mut u32).write(0);
            (r2.add(0x08) as *mut u32).write(1);
            (r2.add(0x2008) as *mut usize).write(0x2222);
            // Bit 0 (r0): published 0x0001.
            (r0 as *mut u32).write(1);
            (r0.add(0x04) as *mut u32).write(0);
            (r0.add(0x08) as *mut u32).write(1);
            (r0.add(0x2008) as *mut usize).write(0x0001);

            let tails = [0u32; 4];
            let mut saw_unpub = false;
            let mask = 0b1101u32;
            assert_eq!(mpmc_pop_chunk_nonempty(r3, &tails, mask, &mut saw_unpub), 0x2222);
            assert!(saw_unpub);
            saw_unpub = false;
            assert_eq!(mpmc_pop_chunk_nonempty(r3, &tails, 0b0001u32, &mut saw_unpub), 0x0001);
            assert!(!saw_unpub);
        }
    }

    #[test]
    fn mpmc_priority_queue_cross_chunk_contention_loses_zero_items() {
        use std::sync::{Arc, Barrier};

        const PRIOS: usize = 8; // 2 full 4-ring descending chunks.
        const PRODUCERS: usize = 4;
        const CONSUMERS: usize = 4;
        const PER_PRODUCER: usize = 1000;
        const TOTAL: usize = PRODUCERS * PER_PRODUCER;

        let mut rings = vec![0u64; PRIOS * MPMC_RING_STRIDE / 8];
        let mut pool_words = [0u64; 4];
        let mut stress_items = vec![[0u8; 16]; TOTAL];
        for (idx, item) in stress_items.iter_mut().enumerate() {
            item[0..4].copy_from_slice(&(idx as u32).to_le_bytes());
            item[0x0c] = (idx % PRIOS) as u8;
        }

        let r0 = rings.as_mut_ptr().cast::<u8>();
        let pool = pool_words.as_mut_ptr().cast::<u8>();
        unsafe {
            for p in 0..PRIOS {
                let r = r0.add(p * MPMC_RING_STRIDE);
                for i in 0..MPMC_RING_CAP {
                    (r.add(0x08 + (i as usize) * 4) as *mut u32).write(i);
                }
            }
            (pool.add(0x08) as *mut *mut u8).write(r0);
            (pool.add(0x18) as *mut i32).write((PRIOS - 1) as i32);
        }

        let seen: Arc<Vec<AtomicU32>> =
            Arc::new((0..TOTAL).map(|_| AtomicU32::new(0)).collect());
        let popped = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(PRODUCERS + CONSUMERS));
        let queue_addr = r0 as usize;
        let pool_addr = pool as usize;
        let items_addr = stress_items.as_mut_ptr() as usize;

        let mut handles = Vec::with_capacity(PRODUCERS + CONSUMERS);
        for pid in 0..PRODUCERS {
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let q = queue_addr as *mut u8;
                let base_item = items_addr as *mut [u8; 16];
                for j in 0..PER_PRODUCER {
                    let idx = pid * PER_PRODUCER + j;
                    let item = unsafe { base_item.add(idx).cast::<u8>() };
                    recomp_mpmc_priority_push(q, item);
                }
            }));
        }
        for _ in 0..CONSUMERS {
            let (b, seen, popped) =
                (Arc::clone(&barrier), Arc::clone(&seen), Arc::clone(&popped));
            handles.push(std::thread::spawn(move || {
                b.wait();
                let p = pool_addr as *const u8;
                while popped.load(Acquire) < TOTAL {
                    let ptr = recomp_mpmc_priority_pop(p);
                    if ptr != 0 {
                        let id = unsafe { (ptr as *const u32).read_unaligned() } as usize;
                        assert!(id < TOTAL, "out-of-range item id {id}");
                        assert_eq!(
                            seen[id].fetch_add(1, Relaxed),
                            0,
                            "duplicate pop for item {id}"
                        );
                        popped.fetch_add(1, Release);
                    } else {
                        core::hint::spin_loop();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(popped.load(Acquire), TOTAL);
        assert!(seen.iter().all(|c| c.load(Acquire) == 1));
        unsafe {
            for p in 0..PRIOS {
                let r = r0.add(p * MPMC_RING_STRIDE);
                assert_eq!(
                    (r as *const u32).read(),
                    (r.add(0x04) as *const u32).read(),
                    "ring {p} not empty after cross-chunk drain"
                );
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn murmur3_distributed_rwlock_stress_reentrancy_overflow_and_reclaim() {
        use std::sync::{Arc, Barrier};

        // 1. Prove concurrent readers actually enter simultaneously.
        const CONCURRENT_READERS: usize = 4;
        let rb = Arc::new(Barrier::new(CONCURRENT_READERS));
        let in_read = Arc::new(AtomicU32::new(0));
        let mut rhandles = Vec::with_capacity(CONCURRENT_READERS);
        for _ in 0..CONCURRENT_READERS {
            let (b, ir) = (Arc::clone(&rb), Arc::clone(&in_read));
            rhandles.push(std::thread::spawn(move || {
                murmur3_read_lock();
                ir.fetch_add(1, AcqRel);
                b.wait();
                assert_eq!(ir.load(Acquire), CONCURRENT_READERS as u32);
                assert!(TLS_MURMUR3_FAST.with(std::cell::Cell::get));
                b.wait();
                murmur3_read_unlock();
            }));
        }
        for h in rhandles {
            h.join().unwrap();
        }

        // 2. Multi-threaded mutual exclusion + re-entrancy + concurrent shared->exclusive upgrade.
        const THREADS: usize = 8;
        const ITERS: usize = 2000;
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
                        murmur3_write_lock_cold();
                        // Nested write + nested read inside exclusive.
                        murmur3_write_lock_cold();
                        murmur3_read_lock();
                        assert_eq!(w.fetch_add(1, AcqRel), 0, "concurrent writer");
                        assert_eq!(r.load(Acquire), 0, "reader active during exclusive");
                        let next = a.load(Relaxed) + 1;
                        a.store(next, Relaxed);
                        if (i & 127) == 0 {
                            std::thread::yield_now();
                        }
                        pb.store(next, Relaxed);
                        w.fetch_sub(1, Release);
                        murmur3_read_unlock();
                        murmur3_write_unlock_cold();
                        murmur3_write_unlock_cold();
                    } else if (tid == 2 || tid == 3) && (i & 63) == 0 {
                        // Two threads concurrently exercising re-entrant shared -> exclusive upgrade.
                        murmur3_read_lock();
                        murmur3_read_lock();
                        assert_eq!(w.load(Acquire), 0);
                        murmur3_write_lock_cold();
                        murmur3_read_lock();
                        assert_eq!(w.fetch_add(1, AcqRel), 0, "concurrent writer on upgrade");
                        assert_eq!(r.load(Acquire), 0, "reader active during upgrade");
                        let next = a.load(Relaxed) + 1;
                        a.store(next, Relaxed);
                        pb.store(next, Relaxed);
                        w.fetch_sub(1, Release);
                        murmur3_read_unlock();
                        murmur3_write_unlock_cold();
                        assert_eq!(TLS_MURMUR3_DEPTH.with(std::cell::Cell::get), -2);
                        murmur3_read_unlock();
                        assert_eq!(TLS_MURMUR3_DEPTH.with(std::cell::Cell::get), -1);
                        murmur3_read_unlock();
                    } else {
                        murmur3_read_lock();
                        murmur3_read_lock();
                        r.fetch_add(1, AcqRel);
                        assert_eq!(w.load(Acquire), 0, "writer active during shared read");
                        assert_eq!(a.load(Relaxed), pb.load(Relaxed), "torn read");
                        r.fetch_sub(1, AcqRel);
                        murmur3_read_unlock();
                        murmur3_read_unlock();
                    }
                }
                assert_eq!(TLS_MURMUR3_DEPTH.with(std::cell::Cell::get), 0);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(MURMUR3_WRITER.lock.load(Acquire), 0);
        assert_eq!(MURMUR3_WRITER.active.load(Acquire), 0);
        assert_eq!(MURMUR3_WRITER.overflow_readers.load(Acquire), 0);
        assert_eq!(MURMUR3_WRITER.waiters.load(Acquire), 0);
        assert_eq!(pair_a.load(Acquire), pair_b.load(Acquire));

        // 3. Overflow fallback when all 128 slots are claimed + writer drain on overflow reader.
        let mut locked = Vec::new();
        for (i, slot) in MURMUR3_SLOTS.iter().enumerate() {
            if slot.claimed.compare_exchange(false, true, AcqRel, Relaxed).is_ok() {
                MURMUR3_WRITER.claimed_count.fetch_add(1, Relaxed);
                locked.push(i);
            }
        }
        let entered = Arc::new(Barrier::new(2));
        let writer_done = Arc::new(AtomicU32::new(0));
        let (e2, wd2) = (Arc::clone(&entered), Arc::clone(&writer_done));
        let overflow_t = std::thread::spawn(move || {
            murmur3_read_lock();
            assert!(!TLS_MURMUR3_FAST.with(std::cell::Cell::get));
            assert_eq!(TLS_MURMUR3_SLOT.with(std::cell::Cell::get), MURMUR3_SLOT_OVERFLOW);
            assert_eq!(MURMUR3_WRITER.overflow_readers.load(Acquire), 1);
            e2.wait();
            std::thread::sleep(std::time::Duration::from_millis(2));
            assert_eq!(wd2.load(Acquire), 0, "writer must drain overflow reader before entering");
            murmur3_read_unlock();
        });
        entered.wait();
        murmur3_write_lock_cold();
        writer_done.store(1, Release);
        murmur3_write_unlock_cold();
        overflow_t.join().unwrap();
        assert_eq!(MURMUR3_WRITER.overflow_readers.load(Acquire), 0);
        for i in locked {
            MURMUR3_WRITER.claimed_count.fetch_sub(1, Release);
            MURMUR3_SLOTS[i].claimed.store(false, Release);
        }

        // 4. Slot reclamation across exited threads (no slot leaks).
        let before = MURMUR3_SLOTS.iter().filter(|s| s.claimed.load(Acquire)).count();
        for _ in 0..12 {
            std::thread::spawn(|| {
                murmur3_read_lock();
                assert!(TLS_MURMUR3_FAST.with(std::cell::Cell::get));
                murmur3_read_unlock();
            })
            .join()
            .unwrap();
        }
        let after = MURMUR3_SLOTS.iter().filter(|s| s.claimed.load(Acquire)).count();
        assert_eq!(before, after, "exited threads must release their reader slots");
        assert_eq!(MURMUR3_WRITER.claimed_count.load(Acquire) as usize, after);
        assert!(MURMUR3_SLOTS.iter().all(|s| s.active.load(Acquire) == 0));
    }

    #[test]
    fn sync_fast_packed_preserves_murmur_addr_and_tls_offset_in_single_u64() {
        let p = pack_sync_fast(0x0000_7ff7_1234_5678, 0x1520);
        assert_eq!((p & SYNC_FAST_ADDR_MASK) as usize, 0x0000_7ff7_1234_5678);
        assert_eq!((p >> SYNC_FAST_TLS_SHIFT) as usize, 0x1520);

        // Sentinel is odd and never collides with aligned addresses or null.
        let uninit = pack_sync_fast(MURMUR3_CS_UNINIT, 0);
        assert_eq!((uninit & SYNC_FAST_ADDR_MASK) as usize, 1);
        assert_eq!((uninit >> SYNC_FAST_TLS_SHIFT) as usize, 0);

        // Overflowing TLS offset falls back to 0 cleanly without corrupting addr.
        let murmur_va = larp_titledb::rvadb::retail_va(MURMUR3_PTR_CS_RVA);
        let over = pack_sync_fast(murmur_va, 0x1_0000);
        assert_eq!((over & SYNC_FAST_ADDR_MASK) as usize, murmur_va);
        assert_eq!((over >> SYNC_FAST_TLS_SHIFT) as usize, 0);
    }
}
