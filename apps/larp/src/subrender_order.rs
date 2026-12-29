// Contains work from Larp-Lite (oplite/Larp-Lite), GPL-3.0-or-later.

//! The order in which the recording threads take a row's recording tasks:
//! the longest first.
//!
//! What the code is (build 1.0.2.1, read in IDA):
//! - The render thread walks the frame's draw lists in `sub_1443C38A0`. A
//!   list whose kind may run on a worker (87 of the 91 kinds,
//!   `sub_14355B800`) becomes a task (`sub_1455CC030`, 48 bytes in
//!   `unk_149C3BE60`) and is put into a ring of 128 task pointers
//!   (`qword_149C3BA30`, put index `dword_149C3BE48`, take index
//!   `dword_149C3BE4C`, count `dword_149C3BE50`, all under the lock
//!   `qword_149C3BE30`, `sub_144E9B640` and `sub_144E9B630`; both indices are
//!   stepped before use and wrap at 128). A list of one of the other four
//!   kinds is recorded by the render thread itself, after it has waited for
//!   every task queued so far, one after the other in the order they were
//!   made (`sub_1455ACF10` and a wait for the task's event): that order is
//!   the order of submission, and it does not depend on which task a worker
//!   ran first.
//! - The recording threads (`sub_1443C4140`, as many as `subrender.rs`
//!   gives the title) take tasks from the ring in the order they were put
//!   there and run each with `sub_1443C4370`: the list's own function
//!   `*(list + 8)` with `*(list + 16)` and the `u32` at `list + 24`. A thread
//!   that takes a null leaves the row.
//!
//! - A task may take only so many command chunks (`sub_1400049B0`, the word
//!   at `task + 40`: its share, the chunks taken, those taken from the
//!   reserve). The shares `sub_1407D1550` deals out at a row's begin belong
//!   to the lowest tasks not yet done, one for each rank below the rank
//!   bound (`sub_1455CC030`, `sub_144DEB5A0`, `sub_144DEB640`; `subrender.rs`
//!   raises the bound with the threads): the ones the threads run when they
//!   take the tasks as queued. Any other task takes from the reserve
//!   (`dword_149C3D7EC`), and with the reserve empty it waits until the
//!   render thread waits for it.
//!
//! A row lasts until its last task ends: a long task that waits in the ring
//! behind shorter ones ends later than the threads could. So the tasks still
//! in the ring are put in the order of how long their list took in the rows
//! before (by the list's function and its `u32`), longest first, whenever a
//! task is made and whenever the render thread begins to wait for one. The
//! same tasks, on the same threads, handed over in the same order. The
//! threads then run tasks that hold no share while the lowest wait in the
//! ring with theirs, and an empty reserve would stop every thread for good;
//! so the reserve is set beyond what a row can take. What a row may hold is
//! then bounded by the pool alone, as it is whenever the reserve lasts: a
//! task that finds no free chunk waits for one of an earlier frame to come
//! back (`sub_1400049B0`, its last loop).
//!
//! - Before a thread closes its task's list it hands the list of its second
//!   context on by the task's number in the row (`sub_144FB3AB0`, called at
//!   `title+0x43C45F7`, to `sub_14010E170` with the number at `task + 44`): into
//!   one of 64 places (`qword_1475E7088`, set anew for every row by
//!   `sub_1455ACD00`), the place of the number modulo 64. A place takes a
//!   number only once the number 64 below it has been handed on and
//!   consumed, which happens in the order of the numbers (`sub_145378C70`
//!   waits for that, on the thread); a list whose turn has not come is left
//!   in its place and the thread goes on.
//!
//! So a task numbered 64 or more above a task that is not done holds its
//! thread, and every thread held that way while the lower task still lies in
//! the ring would wait for good. The order therefore takes a task only while
//! it is fewer than 60 numbers above the lowest one left in the ring: every
//! task 60 or more below it was taken before it.
//!
//! The code is checked on the image as the build has it ([`check`], before
//! `subrender.rs` changes the rank bounds inside the task maker); the calls
//! are hooked after that ([`install`]): they are calls `subrender.rs` leaves
//! alone, and the words read here are not among the arrays it moves.

mod ready;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

/// Fixed-point calibrated `rdtsc` -> microseconds multiplier:
/// `dt_us = ((dt_tsc as u128 * TSC_TO_US_MULT) >> 32) as u32`.
/// Calibrated once via `Instant::now()` / QPC at install so hot subrender
/// worker task timing (`running` -> `ran`) uses ~7 ns user-space `_rdtsc()`
/// with zero `QueryPerformanceCounter` calls!
static TSC_TO_US_MULT: AtomicU64 = AtomicU64::new(0);

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn rdtsc_now() -> u64 {
    // SAFETY: x86-64 invariant TSC read (supported on all x86-64 Windows CPUs).
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn rdtsc_now() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// Calibrates the invariant-TSC-to-microseconds multiplier once (takes ~2 ms).
pub(crate) fn calibrate_tsc() -> u64 {
    let cached = TSC_TO_US_MULT.load(Relaxed);
    if cached != 0 {
        return cached;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let t0 = Instant::now();
        let c0 = rdtsc_now();
        // Spin briefly (~2 ms) for sub-0.5% calibration accuracy without sleeping.
        while t0.elapsed().as_micros() < 2_000 {
            core::hint::spin_loop();
        }
        let elapsed_ns = t0.elapsed().as_nanos().max(1);
        let dt_tsc = rdtsc_now().saturating_sub(c0).max(1) as u128;
        // us = dt_tsc * (elapsed_ns / 1000) / dt_tsc_cal
        // mult = (elapsed_ns << 32) / (1000 * dt_tsc)
        let mult = ((elapsed_ns << 32) / (1_000u128 * dt_tsc)).clamp(1, u64::MAX as u128) as u64;
        TSC_TO_US_MULT.store(mult, Relaxed);
        mult
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mult = 1u64 << 32;
        TSC_TO_US_MULT.store(mult, Relaxed);
        mult
    }
}

/// Converts a raw `_rdtsc()` delta into microseconds using the cached fixed-point scale.
#[inline(always)]
pub(crate) fn tsc_delta_us(dt_tsc: u64) -> u32 {
    let mult = TSC_TO_US_MULT.load(Relaxed);
    if mult == 0 {
        return 0;
    }
    let us = (u128::from(dt_tsc).wrapping_mul(u128::from(mult))) >> 32;
    us.min(u128::from(u32::MAX)) as u32
}

const PREFERRED: usize = 0x1_4000_0000;

/// The call that makes a task (`sub_1455CC030`), in the render thread's row.
const MADE_CALL: usize = 0x043c_3c67;
const MADE: usize = 0x055c_c030;
/// The call at which the render thread begins to wait for a task
/// (`sub_1455ACF10`).
const AWAITED_CALL: usize = 0x043c_3d4f;
const AWAITED: usize = 0x055a_cf10;
/// The call with which a thread runs a task (`sub_1443C4370`).
const RUN_CALL: usize = 0x043c_430f;
const RUN: usize = 0x043c_4370;
/// The first call of a row (`sub_1407D1550`).
const ROW_CALL: usize = 0x043c_3a45;
const ROW: usize = 0x007d_1550;

/// The ring of task pointers and its words.
const RING: usize = 0x09c3_ba30;
const RING_LEN: usize = 128;
const RING_LOCK: usize = 0x09c3_be30;
const TAKEN: usize = 0x09c3_be4c;
const COUNT: usize = 0x09c3_be50;
const LOCK: usize = 0x04e9_b640;
const UNLOCK: usize = 0x04e9_b630;
/// The row's tasks (48 bytes each, in the order they were made).
const TASKS: usize = 0x09c3_be60;
const TASK: usize = 48;
/// How far above the lowest task left in the ring a task taken may be
/// numbered: less than the 64 places the lists are handed on through.
const REACH: usize = 60;
/// The reserve of command chunks (`u32`), and what it is set to at a row's
/// begin: more than a row can take.
const RESERVE: usize = 0x09c3_d7ec;
const MOST_RESERVE: u32 = 1 << 20;

/// Code the order relies on, each piece whole, as the build has it: where it
/// is, its length and FNV-1a 64 of its bytes (the game's code itself is not
/// kept here). The task maker, the lock and the unlock, the render thread's
/// put into the ring and a thread's take from it.
const CODE: [(usize, usize, u64); 5] = [
    (MADE, 0x87, 0x1762_5ee7_9484_4518),
    (LOCK, 0x13, 0x3b56_e310_f333_2e03),
    (UNLOCK, 0x0b, 0x25c7_4894_0aad_666f),
    (0x043c_3c77, 0x56, 0x2bb4_349d_788b_c6f9),
    (0x043c_42a9, 0x38, 0x4ed9_06d0_ed4b_735f),
];

/// Expected 5-byte `call rel32` encoding for `site -> target` (`larp_loader::call_site`).
const ROW_CALL_OLD: [u8; 5] = [0xE8, 0x06, 0xDB, 0x40, 0xFC];
const RUN_CALL_OLD: [u8; 5] = [0xE8, 0x5C, 0x00, 0x00, 0x00];

/// The calls verified in [`check`]: `(site_rva, target_rva)`.
const CHECKED_CALLS: [(usize, usize); 4] = [
    (ROW_CALL, ROW),
    (RUN_CALL, RUN),
    (MADE_CALL, MADE),
    (AWAITED_CALL, AWAITED),
];

/// Before-only calls hooked with [`callhook::redirect_call_int`].
const BEFORE_CALLS: [(usize, usize, callhook::Before); 2] = [
    (MADE_CALL, MADE, made as callhook::Before),
    (AWAITED_CALL, AWAITED, awaited as callhook::Before),
];

/// Whether [`check`] found the code as the build has it.
static CHECKED: AtomicBool = AtomicBool::new(false);
/// Whether the 256-slot lock-free task ring (`V3-2.3`) replaced `RING` + `RING_LOCK`.
static LF_RING_ACTIVE: AtomicBool = AtomicBool::new(false);
/// The title's image.
static BASE: AtomicUsize = AtomicUsize::new(0);

/// Returns `true` when the 256-slot lock-free work-stealing ring replaced RAGE's
/// `RING_LOCK` push/pop blocks (`subrender_lpt` skips hooking `0x43c42ac`).
#[inline(always)]
pub(crate) fn lf_ring_active() -> bool {
    LF_RING_ACTIVE.load(Relaxed)
}

fn lf_ring_enabled() -> bool {
    !matches!(
        std::env::var("LARP_LF_RING").ok().as_deref().map(str::trim),
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO")
    )
}

/// 256-slot lock-free ABA-free bitmasked LPT work-stealing task ring (`V3-2.3`).
///
/// Replaces RAGE's 128-slot `RING` (`0x09C3_BA30`) + `RING_LOCK` (`0x09C3_BE30`)
/// completely:
/// - **Wait-free push:** Single producer (render thread) writes `task` + `meta`
///   into `slots[i]`, publishes `seq` from even to odd (`Release`), sets
///   `occ_mask[i >> 6]`, and wakes a parked consumer only when `pop_waiters != 0`.
/// - **Lock-free LPT pop:** Recording workers scan only set bits in the 4
///   cache-line-padded `occ_mask` words (~15 ns), snapshot `(task, meta)` under
///   `slots[i].seq` to prevent snapshot tears, select the heaviest ready task
///   within `REACH = 60` of `min_num` using an uninitialized stack buffer, claim
///   it with a single `slots[i].seq.compare_exchange(seq, seq + 1)`, and then
///   clear `occ_mask` bit `i` (strictly releasing slot `i` back to the producer
///   with zero 64-bit ABA or reuse races).
/// - **Null sentinels (`task == 0`):** Counted separately in `null_sentinels`
///   and only dispensed once all real tasks (`occ_mask == [0; 4]`) have been
///   claimed (re-checked after reading `null_sentinels`), guaranteeing every real
///   task runs before workers exit the row.
const LF_RING_CAP: usize = 256;
const LF_SPIN_LIMIT: u32 = 32;
const LF_YIELD_LIMIT: u32 = 64;
const LF_WAIT_TIMEOUT_MS: u32 = 5;
const LF_LIGHT_PREPOP_WAIT_MS: u32 = 15;
const LF_LIGHT_PREPOP_WAIT_US: u32 = LF_LIGHT_PREPOP_WAIT_MS * 1000;

#[repr(align(64))]
struct AlignedAtomicU32(AtomicU32);

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

#[repr(C, align(32))]
struct LfSlot {
    /// Even = unoccupied/being written/claimed; odd = live and claimable.
    /// Consumers claim via `CAS(seq, seq + 1)` so `task` and `meta` are never torn.
    seq: AtomicU64,
    task: AtomicU64,
    meta: AtomicU64,
}

impl LfSlot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            task: AtomicU64::new(0),
            meta: AtomicU64::new(0),
        }
    }
}

#[inline]
fn wait_on_u32(addr: &AtomicU32, expected: u32, timeout_ms: u32) {
    // SAFETY: `addr` and `expected` are aligned 4-byte integers live for the call.
    unsafe {
        let _ = windows_sys::Win32::System::Threading::WaitOnAddress(
            (addr as *const AtomicU32).cast::<std::ffi::c_void>(),
            (&expected as *const u32).cast::<std::ffi::c_void>(),
            size_of::<u32>(),
            timeout_ms,
        );
    }
}

#[inline(always)]
fn yield_thread() {
    // SAFETY: standard Win32 scheduler yield.
    unsafe {
        let _ = windows_sys::Win32::System::Threading::SwitchToThread();
    }
}

struct LfTaskRing {
    occ_mask: [AlignedAtomicU64; 4],
    write_cursor: AlignedAtomicU32,
    null_sentinels: AlignedAtomicU32,
    pop_waiters: AlignedAtomicU32,
    pop_epoch: AlignedAtomicU32,
    push_waiters: AlignedAtomicU32,
    push_epoch: AlignedAtomicU32,
    /// `true` while one recorder slot is pinned to strict title order (lowest
    /// task number in the ring), preventing command-page exhaustion deadlock
    /// when all other recorders run higher-ranked tasks (`80-vcrr 00e5f18`).
    strict_owner: AlignedAtomicU8,
    slots: [LfSlot; LF_RING_CAP],
}

impl LfTaskRing {
    const fn new() -> Self {
        Self {
            occ_mask: [const { AlignedAtomicU64(AtomicU64::new(0)) }; 4],
            write_cursor: AlignedAtomicU32(AtomicU32::new(0)),
            null_sentinels: AlignedAtomicU32(AtomicU32::new(0)),
            pop_waiters: AlignedAtomicU32(AtomicU32::new(0)),
            pop_epoch: AlignedAtomicU32(AtomicU32::new(0)),
            push_waiters: AlignedAtomicU32(AtomicU32::new(0)),
            push_epoch: AlignedAtomicU32(AtomicU32::new(0)),
            strict_owner: AlignedAtomicU8(AtomicU8::new(0)),
            slots: [const { LfSlot::new() }; LF_RING_CAP],
        }
    }

    #[inline(always)]
    fn release_strict_owner(&self) {
        self.strict_owner.0.store(0, Ordering::Release);
    }

    #[inline(always)]
    fn any_occupied(&self) -> bool {
        (self.occ_mask[0].0.load(Ordering::Acquire)
            | self.occ_mask[1].0.load(Ordering::Acquire)
            | self.occ_mask[2].0.load(Ordering::Acquire)
            | self.occ_mask[3].0.load(Ordering::Acquire))
            != 0
    }

    #[inline(always)]
    fn all_occupied(&self) -> bool {
        (self.occ_mask[0].0.load(Ordering::Acquire)
            & self.occ_mask[1].0.load(Ordering::Acquire)
            & self.occ_mask[2].0.load(Ordering::Acquire)
            & self.occ_mask[3].0.load(Ordering::Acquire))
            == u64::MAX
    }

    #[inline(always)]
    fn wake_consumer_one(&self) {
        // Paired with `SeqCst` publication before this call and `SeqCst` `pop_waiters` bump.
        if self.pop_waiters.0.load(Ordering::SeqCst) != 0 {
            self.pop_epoch.0.fetch_add(1, Ordering::Release);
            // SAFETY: `pop_epoch` is a valid live `AtomicU32` address.
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressSingle(
                    (&raw const self.pop_epoch.0).cast::<std::ffi::c_void>(),
                );
            }
        }
    }

    #[inline(always)]
    fn wake_consumers_all(&self) {
        // Paired with `SeqCst` `P15_LIGHT_FENCE`/`LIGHT_SYNC` updates and `SeqCst` `pop_waiters` bump.
        if self.pop_waiters.0.load(Ordering::SeqCst) != 0 {
            self.pop_epoch.0.fetch_add(1, Ordering::Release);
            // SAFETY: `pop_epoch` is a valid live `AtomicU32` address.
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressAll(
                    (&raw const self.pop_epoch.0).cast::<std::ffi::c_void>(),
                );
            }
        }
    }

    #[inline(always)]
    fn wake_producer(&self) {
        // Paired with `SeqCst` `occ_mask.fetch_and` before this call and `SeqCst` `push_waiters` bump.
        if self.push_waiters.0.load(Ordering::SeqCst) != 0 {
            self.push_epoch.0.fetch_add(1, Ordering::Release);
            // SAFETY: `push_epoch` is a valid live `AtomicU32` address.
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressAll(
                    (&raw const self.push_epoch.0).cast::<std::ffi::c_void>(),
                );
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn wait_for_work(&self) {
        let epoch = self.pop_epoch.0.load(Ordering::Acquire);
        self.pop_waiters.0.fetch_add(1, Ordering::SeqCst);
        if !self.any_occupied() && self.null_sentinels.0.load(Ordering::Acquire) == 0 {
            wait_on_u32(&self.pop_epoch.0, epoch, LF_WAIT_TIMEOUT_MS);
        }
        self.pop_waiters.0.fetch_sub(1, Ordering::Relaxed);
    }

    /// Returns `true` when it parked on `WaitOnAddress`, or `false` when state
    /// changed before sleeping.
    #[cold]
    #[inline(never)]
    fn wait_for_light_or_work<L>(
        &self,
        prev_masks: [u64; 4],
        slot: usize,
        expected_seq: u64,
        task: u64,
        timeout_ms: u32,
        is_light_wait: &mut L,
    ) -> bool
    where
        L: FnMut(u64) -> bool,
    {
        let epoch = self.pop_epoch.0.load(Ordering::Acquire);
        self.pop_waiters.0.fetch_add(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let cur_masks = [
            self.occ_mask[0].0.load(Ordering::Acquire),
            self.occ_mask[1].0.load(Ordering::Acquire),
            self.occ_mask[2].0.load(Ordering::Acquire),
            self.occ_mask[3].0.load(Ordering::Acquire),
        ];
        // Do NOT treat `null_sentinels != 0` as changed here: end-of-row sentinels
        // stay queued until `occ_mask == 0`, so checking them caused all idle workers
        // waiting on P15/A1 to busy-spin hammering `pop_waiters` (16.2% CPU in uProf!).
        let changed = cur_masks != prev_masks
            || self.slots[slot].seq.load(Ordering::Acquire) != expected_seq
            || !is_light_wait(task);
        if !changed {
            wait_on_u32(&self.pop_epoch.0, epoch, timeout_ms);
        } else {
            std::hint::spin_loop();
        }
        self.pop_waiters.0.fetch_sub(1, Ordering::Relaxed);
        !changed
    }

    #[cold]
    #[inline(never)]
    fn wait_while_full(&self) {
        let epoch = self.push_epoch.0.load(Ordering::Acquire);
        self.push_waiters.0.fetch_add(1, Ordering::SeqCst);
        if self.all_occupied() {
            wait_on_u32(&self.push_epoch.0, epoch, LF_WAIT_TIMEOUT_MS);
        }
        self.push_waiters.0.fetch_sub(1, Ordering::Relaxed);
    }

    #[inline]
    fn push(&self, task: u64, weight: u32, number: u32) {
        if task == 0 {
            self.null_sentinels.0.fetch_add(1, Ordering::SeqCst);
            self.wake_consumer_one();
            return;
        }
        // Find an unoccupied slot (bit == 0 means no consumer owns or is reclaiming it).
        let mut full_spins = 0u32;
        let slot = loop {
            let start = self.write_cursor.0.load(Relaxed) as usize & (LF_RING_CAP - 1);
            let word_idx = start >> 6;
            let bit = 1u64 << (start & 63);
            if (self.occ_mask[word_idx].0.load(Ordering::Acquire) & bit) == 0 {
                break start;
            }
            // Fallback linear probe if cursor wrapped onto a still-occupied slot.
            let mut found = None;
            for off in 1..LF_RING_CAP {
                let s = (start + off) & (LF_RING_CAP - 1);
                if (self.occ_mask[s >> 6].0.load(Ordering::Acquire) & (1u64 << (s & 63))) == 0 {
                    found = Some(s);
                    break;
                }
            }
            if let Some(s) = found {
                break s;
            }
            if full_spins < LF_SPIN_LIMIT {
                std::hint::spin_loop();
                full_spins += 1;
            } else if full_spins < LF_YIELD_LIMIT {
                yield_thread();
                full_spins += 1;
            } else {
                self.wait_while_full();
                full_spins = 0;
            }
        };
        self.write_cursor.0.store(slot.wrapping_add(1) as u32, Relaxed);
        let entry = &self.slots[slot];
        let cur_seq = entry.seq.load(Relaxed);
        debug_assert_eq!(cur_seq & 1, 0, "lf_ring: reclaimed slot must have even sequence");
        let packed_meta = (u64::from(weight) << 32) | u64::from(number);
        entry.task.store(task, Relaxed);
        entry.meta.store(packed_meta, Relaxed);
        entry.seq.store(cur_seq.wrapping_add(1), Ordering::Release);
        self.occ_mask[slot >> 6].0.fetch_or(1u64 << (slot & 63), Ordering::SeqCst);
        self.wake_consumer_one();
    }

    #[cfg(test)]
    #[inline]
    fn pop_with<F>(&self, reach: u32, is_ready: F) -> u64
    where
        F: FnMut(u64) -> bool,
    {
        let (task, strict) =
            self.pop_with_light_wait(reach, is_ready, |_| false, |_| false, false);
        if strict {
            self.release_strict_owner();
        }
        task
    }

    #[inline]
    fn pop_with_light_wait<F, L, P>(
        &self,
        reach: u32,
        mut is_ready: F,
        mut is_light_wait: L,
        mut is_p15: P,
        pin_strict_slot: bool,
    ) -> (u64, bool)
    where
        F: FnMut(u64) -> bool,
        L: FnMut(u64) -> bool,
        P: FnMut(u64) -> bool,
    {
        #[derive(Clone, Copy)]
        struct Cand {
            slot: u8,
            seq: u64,
            task: u64,
            num: u32,
            weight: u32,
        }
        let mut cands = [const { std::mem::MaybeUninit::<Cand>::uninit() }; LF_RING_CAP];
        let mut idle_spins = 0u32;
        let mut inflight_spins = 0u32;
        let mut light_wait_start_tsc: Option<u64> = None;
        'outer: loop {
            let m0 = self.occ_mask[0].0.load(Ordering::Acquire);
            let m1 = self.occ_mask[1].0.load(Ordering::Acquire);
            let m2 = self.occ_mask[2].0.load(Ordering::Acquire);
            let m3 = self.occ_mask[3].0.load(Ordering::Acquire);
            if (m0 | m1 | m2 | m3) == 0 {
                let mut ns = self.null_sentinels.0.load(Ordering::Acquire);
                while ns > 0 {
                    // Re-check `occ_mask` after seeing `ns > 0` so a task pushed immediately
                    // before the sentinel is never bypassed by an early sentinel return.
                    if self.any_occupied() {
                        continue 'outer;
                    }
                    match self.null_sentinels.0.compare_exchange_weak(
                        ns,
                        ns - 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return (0, false),
                        Err(actual) => ns = actual,
                    }
                }
                if idle_spins < LF_SPIN_LIMIT {
                    std::hint::spin_loop();
                    idle_spins += 1;
                } else if idle_spins < LF_YIELD_LIMIT {
                    yield_thread();
                    idle_spins += 1;
                } else {
                    self.wait_for_work();
                    idle_spins = 0;
                }
                continue;
            }
            idle_spins = 0;

            let masks = [m0, m1, m2, m3];
            let mut n = 0usize;
            let mut min_num = u32::MAX;
            for (wi, &word_init) in masks.iter().enumerate() {
                let mut w = word_init;
                let base_slot = wi << 6;
                while w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    w &= w - 1;
                    let slot = base_slot + tz;
                    let entry = &self.slots[slot];
                    let s1 = entry.seq.load(Ordering::Acquire);
                    if (s1 & 1) == 0 {
                        // Already claimed by another consumer whose occ_mask clear is in flight.
                        continue;
                    }
                    let task = entry.task.load(Relaxed);
                    let md = entry.meta.load(Relaxed);
                    std::sync::atomic::fence(Ordering::Acquire);
                    if entry.seq.load(Relaxed) != s1 {
                        // Slot was claimed (and possibly reused) mid-snapshot; skip torn pair.
                        continue;
                    }
                    let num = md as u32;
                    let weight = (md >> 32) as u32;
                    if num < min_num {
                        min_num = num;
                    }
                    cands[n].write(Cand {
                        slot: slot as u8,
                        seq: s1,
                        task,
                        num,
                        weight,
                    });
                    n += 1;
                }
            }

            if n == 0 {
                if inflight_spins < LF_SPIN_LIMIT {
                    std::hint::spin_loop();
                    inflight_spins += 1;
                } else {
                    yield_thread();
                }
                continue;
            }
            inflight_spins = 0;

            // SAFETY: `cands[0..n]` were all initialized above, and `n <= LF_RING_CAP`.
            let active = unsafe { std::slice::from_raw_parts(cands.as_ptr().cast::<Cand>(), n) };
            let beside_on = crate::subrender::beside::is_active();
            let min_async_num = if beside_on {
                active
                    .iter()
                    .filter(|c| crate::subrender::beside::task_needs_context(c.task))
                    .map(|c| c.num)
                    .min()
                    .unwrap_or(u32::MAX)
            } else {
                u32::MAX
            };
            let strict_free = pin_strict_slot && self.strict_owner.0.load(Ordering::Acquire) == 0;
            let mut best_ready_idx: Option<usize> = None;
            let mut best_ready_w: u32 = 0;
            let mut best_ready_num: u32 = u32::MAX;
            let mut lowest_ready_idx: Option<usize> = None;
            let mut lowest_ready_num: u32 = u32::MAX;
            let mut lowest_non_light_idx: Option<usize> = None;
            let mut lowest_non_light_num: u32 = u32::MAX;
            let mut lowest_runnable_idx: Option<usize> = None;
            let mut lowest_runnable_num: u32 = u32::MAX;
            let mut lowest_fallback_idx: Option<usize> = None;
            let mut lowest_fallback_num: u32 = u32::MAX;

            for (idx, c) in active.iter().enumerate() {
                let needs_ctx = beside_on && crate::subrender::beside::task_needs_context(c.task);
                let is_first_async = needs_ctx && c.num == min_async_num;
                let ctx_ok = !needs_ctx || crate::subrender::beside::can_try_acquire(true, is_first_async);
                if !ctx_ok {
                    // Never pick an async task when no context is available (prevents
                    // running with `async_ctx == 0` or starving non-async tasks).
                    continue;
                }
                if c.num < lowest_fallback_num {
                    lowest_fallback_num = c.num;
                    lowest_fallback_idx = Some(idx);
                }
                if c.num.saturating_sub(min_num) >= reach {
                    continue;
                }
                if c.num < lowest_runnable_num {
                    lowest_runnable_num = c.num;
                    lowest_runnable_idx = Some(idx);
                }
                if is_ready(c.task) {
                    if c.num < lowest_ready_num {
                        lowest_ready_num = c.num;
                        lowest_ready_idx = Some(idx);
                    }
                    let better = match best_ready_idx {
                        None => true,
                        Some(_) => c.weight > best_ready_w || (c.weight == best_ready_w && c.num < best_ready_num),
                    };
                    if better {
                        best_ready_idx = Some(idx);
                        best_ready_w = c.weight;
                        best_ready_num = c.num;
                    }
                } else if !is_light_wait(c.task) && c.num < lowest_non_light_num {
                    lowest_non_light_num = c.num;
                    lowest_non_light_idx = Some(idx);
                }
            }

            // When no recorder holds the strict-order slot, pin it to the lowest
            // ready task in title order (`80-vcrr 00e5f18`) so command-page shares
            // always make forward progress even if all other workers stall on
            // higher-ranked out-of-order tasks.
            let preferred_ready_idx = if strict_free { lowest_ready_idx } else { best_ready_idx };
            let chosen_idx = if let Some(idx) = preferred_ready_idx {
                idx
            } else if let Some(idx) = lowest_non_light_idx {
                idx
            } else if let Some(idx) = lowest_runnable_idx {
                let p15_beyond_reach = active
                    .iter()
                    .any(|c| c.num.saturating_sub(min_num) >= reach && is_p15(c.task));
                if !p15_beyond_reach {
                    if TSC_TO_US_MULT.load(Relaxed) == 0 {
                        calibrate_tsc();
                    }
                    let now_tsc = rdtsc_now();
                    let start_tsc = *light_wait_start_tsc.get_or_insert(now_tsc);
                    let elapsed_us = tsc_delta_us(now_tsc.saturating_sub(start_tsc));
                    if elapsed_us < LF_LIGHT_PREPOP_WAIT_US {
                        let rem_us = LF_LIGHT_PREPOP_WAIT_US - elapsed_us;
                        let rem_ms = rem_us
                            .div_ceil(1000)
                            .clamp(1, LF_WAIT_TIMEOUT_MS);
                        let c = active[idx];
                        self.wait_for_light_or_work(
                            masks,
                            c.slot as usize,
                            c.seq,
                            c.task,
                            rem_ms,
                            &mut is_light_wait,
                        );
                        continue 'outer;
                    }
                }
                idx
            } else if let Some(idx) = lowest_fallback_idx {
                idx
            } else {
                // Only async tasks remain in the ring and all spare contexts are lent:
                // wait on `return_epoch` (`WaitOnAddress`) until a worker frees one.
                crate::subrender::beside::wait_for_context(5);
                continue 'outer;
            };
            let chosen = active[chosen_idx];
            let lease = if beside_on && crate::subrender::beside::task_needs_context(chosen.task) {
                let Some(l) = crate::subrender::beside::try_acquire(chosen.num == min_async_num) else {
                    // Another worker grabbed the last spare context; re-scan cleanly.
                    continue 'outer;
                };
                Some(l)
            } else {
                None
            };
            let slot = chosen.slot as usize;
            if self.slots[slot]
                .seq
                .compare_exchange(chosen.seq, chosen.seq.wrapping_add(1), Ordering::AcqRel, Relaxed)
                .is_ok()
            {
                let acquired_strict = strict_free
                    && chosen.num == min_num
                    && self
                        .strict_owner
                        .0
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                        .is_ok();
                if let Some(l) = lease {
                    crate::subrender::beside::stash_lease(l);
                }
                self.occ_mask[slot >> 6].0.fetch_and(!(1u64 << (slot & 63)), Ordering::SeqCst);
                self.wake_producer();
                return (chosen.task, acquired_strict);
            }
            // Contended steal on that exact slot: drop `lease` (returns context + wakes) and retry.
            drop(lease);
            // Contended steal on that exact slot: loop immediately and pick next best.
        }
    }
}

static LF_RING: LfTaskRing = LfTaskRing::new();

/// Per-row registration EMA & suffix critical-path tracker (`80-vcrr 00e5f18`).
///
/// Tracks smoothed render-thread registration time per task ordinal (`REG_EMA_US`),
/// precomputes the suffix sum once per row in `row_wrapper` (`SUFFIX_REG_US`), and
/// ranks queued tasks by `own_ema + suffix_reg_ema` while `LF_RING` strictly pins
/// one recorder slot to title order (`min_num`). Zero locks on the hot path.
const MAX_ROW_TASKS: usize = LF_RING_CAP;
const MAX_REG_SAMPLE_US: u32 = 5_000;

static REG_EMA_US: [AtomicU32; MAX_ROW_TASKS] = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
static SUFFIX_REG_US: [AtomicU32; MAX_ROW_TASKS] = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
static ROW_TASKS: AtomicU32 = AtomicU32::new(0);
static ROW_GEN: AtomicU32 = AtomicU32::new(0);
static LAST_AWAIT_KEY: AtomicU64 = AtomicU64::new(u64::MAX);
static LAST_AWAIT_TSC: AtomicU64 = AtomicU64::new(0);
static TASK_END_GEN: [AtomicU32; MAX_ROW_TASKS] = [const { AtomicU32::new(u32::MAX) }; MAX_ROW_TASKS];
static TASK_END_TSC: [AtomicU64; MAX_ROW_TASKS] = [const { AtomicU64::new(0) }; MAX_ROW_TASKS];
static REG_SAMPLES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static OWNS_STRICT_TOKEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct StrictTokenGuard;

impl Drop for StrictTokenGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if OWNS_STRICT_TOKEN.with(|c| c.replace(false)) {
            LF_RING.release_strict_owner();
        }
    }
}

#[inline(always)]
const fn critical_path_weight(own_ema_us: u32, suffix_reg_us: u32) -> u32 {
    own_ema_us.saturating_add(suffix_reg_us)
}

#[inline(always)]
fn suffix_reg_us(number: u32) -> u32 {
    let idx = number as usize;
    if idx < MAX_ROW_TASKS {
        SUFFIX_REG_US[idx].load(Relaxed)
    } else {
        0
    }
}

#[inline]
fn rebuild_suffix_reg(
    reg_ema: &[AtomicU32; MAX_ROW_TASKS],
    suffix: &[AtomicU32; MAX_ROW_TASKS],
    task_count: usize,
) {
    let n = task_count.min(MAX_ROW_TASKS);
    let mut sum = 0u32;
    for i in (0..n).rev() {
        sum = sum.saturating_add(reg_ema[i].load(Relaxed));
        suffix[i].store(sum, Relaxed);
    }
    for i in n..MAX_ROW_TASKS {
        suffix[i].store(0, Relaxed);
    }
}

#[inline]
fn update_ema_eighth(slot: &AtomicU32, sample_us: u32) {
    let clamped = sample_us.min(MAX_REG_SAMPLE_US);
    let old = slot.load(Relaxed);
    let next = if old == 0 {
        clamped
    } else {
        ((u64::from(old) * 7 + u64::from(clamped)) / 8) as u32
    };
    slot.store(next, Relaxed);
}

#[inline]
fn note_task_exec_end(number: usize, row_gen: u32, end_tsc: u64) {
    if number < MAX_ROW_TASKS {
        TASK_END_TSC[number].store(end_tsc, Relaxed);
        TASK_END_GEN[number].store(row_gen, Ordering::Release);
    }
}

#[inline]
fn note_task_awaited(number: usize, now_tsc: u64) {
    if number >= MAX_ROW_TASKS {
        return;
    }
    let row_gen = ROW_GEN.load(Relaxed);
    let prev_key = LAST_AWAIT_KEY.swap((u64::from(row_gen) << 32) | (number as u64), Relaxed);
    let prev_await_tsc = LAST_AWAIT_TSC.swap(now_tsc, Relaxed);
    if prev_key == u64::MAX {
        return;
    }
    let prev_gen = (prev_key >> 32) as u32;
    let prev_num = prev_key as usize;
    if prev_gen != row_gen || prev_num >= MAX_ROW_TASKS || number != prev_num + 1 {
        return;
    }
    let end_tsc = if TASK_END_GEN[prev_num].load(Ordering::Acquire) == row_gen {
        TASK_END_TSC[prev_num].load(Relaxed)
    } else {
        0
    };
    let start_tsc = prev_await_tsc.max(end_tsc);
    if now_tsc > start_tsc {
        let reg_us = tsc_delta_us(now_tsc - start_tsc);
        update_ema_eighth(&REG_EMA_US[prev_num], reg_us);
        if REG_SAMPLES.fetch_add(1, Relaxed) == 0 {
            tracing::info!(
                task = prev_num,
                reg_us,
                "subrender_order: suffix registration EMA active (own_ema + suffix_reg_ema, 1 pinned strict-order slot)"
            );
        }
    }
}

/// Wakes workers parked in [`LfTaskRing::pop_with_light_wait`] after a
/// `P15_LIGHT_FENCE` or `LIGHT_SYNC` transition.
#[inline]
pub(crate) fn wake_lf_ring_waiters() {
    LF_RING.wake_consumers_all();
}

/// Lock-free task push entry called directly from patched guest sites:
/// - `0x043C_3150` (shutdown null sentinel, `task == 0`)
/// - `0x043C_3B3E` (end-of-row null sentinel, `task == 0`)
/// - `0x043C_3C74` (active row task, `task == %r14`)
extern "system" fn lf_ring_push_hook(task: u64) {
    if task == 0 {
        LF_RING.push(0, 0, 0);
        return;
    }
    let base = BASE.load(Relaxed);
    let number = ((task as usize).wrapping_sub(base + TASKS) / TASK) as u32;
    if (number as usize) < MAX_ROW_TASKS {
        ROW_TASKS.fetch_max(number + 1, Relaxed);
    }
    // SAFETY: `task` is a live task pointer just built by `sub_1455CC030`.
    let key = unsafe { key_of(base, task) };
    let measured = took(key);
    let own_ema = if measured > 0 {
        measured
    } else {
        unsafe { crate::subrender_lpt::eval_task(task).1 }
    };
    let rank = critical_path_weight(own_ema, suffix_reg_us(number));
    let bias = unsafe { crate::subrender_lpt::task_priority_bias(task) };
    LF_RING.push(task, rank.saturating_add(bias), number);
}

/// Lock-free ready-aware LPT task pop called from patched worker loop `0x043C_42A9`.
extern "system" fn lf_ring_pop_hook() -> u64 {
    if OWNS_STRICT_TOKEN.with(|c| c.replace(false)) {
        LF_RING.release_strict_owner();
    }
    let base = BASE.load(Relaxed);
    let (task, acquired_strict) = LF_RING.pop_with_light_wait(
        REACH as u32,
        |task| unsafe {
            crate::subrender_lpt::is_task_ready(task) && ready::phase90_ready(base, task)
        },
        |task| unsafe { crate::subrender_lpt::is_lighting_wait_task(task) },
        |task| unsafe { crate::subrender_lpt::is_phase15_task(task) },
        true,
    );
    if acquired_strict {
        OWNS_STRICT_TOKEN.with(|c| c.set(true));
    }
    task
}

/// Returns `true` when `LARP_RECORD_READY` owns `0x043C_42AC` on the `RING_LOCK` path.
#[inline]
pub(crate) fn ready_owns_take_call() -> bool {
    ready::owns_take_call()
}

/// Logs `LARP_RECORD_READY` exit summary when checking is enabled.
pub fn at_exit() {
    ready::at_exit();
}

/// Patches a contiguous guest code block `[at .. at + len)` with `patch` followed
/// by `0x90` NOP padding, verifying `expected_prefix` before modifying executable memory.
unsafe fn patch_ring_block(at: usize, len: usize, expected_prefix: &[u8], patch: &[u8]) -> Result<(), &'static str> {
    use std::ffi::c_void;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::PAGE_EXECUTE_READWRITE;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if patch.len() > len || expected_prefix.len() > len {
        return Err("patch length exceeds window");
    }
    // SAFETY: verified code range inside mapped title `.text`.
    let live = unsafe { std::slice::from_raw_parts(at as *const u8, expected_prefix.len()) };
    if live != expected_prefix {
        return Err("expected prefix mismatch");
    }
    let mut old = 0u32;
    if !unsafe { larp_loader::protect_for_patch(at, len, PAGE_EXECUTE_READWRITE, &mut old) } {
        return Err("VirtualProtect(RWX) failed");
    }
    unsafe {
        let dst = std::slice::from_raw_parts_mut(at as *mut u8, len);
        dst[..patch.len()].copy_from_slice(patch);
        for b in &mut dst[patch.len()..] {
            *b = 0x90;
        }
        larp_loader::restore_after_patch(at, len, old);
        FlushInstructionCache(GetCurrentProcess(), at as *const c_void, len);
    }
    Ok(())
}

/// Installs the 256-slot lock-free task ring across all 4 runtime push/pop sites.
/// Verified byte-for-byte against build 1.0.2.1 before modifying any site.
unsafe fn install_lf_ring(base: usize) -> bool {
    // Verify all 4 sites BEFORE patching any of them (atomic all-or-nothing install).
    const S1_RVA: usize = 0x043C_3150;
    const S1_LEN: usize = 0x54; // 0x3150..0x31A4
    const S1_PRE: [u8; 5] = [0xE8, 0xEB, 0x84, 0xAD, 0x00];

    const S2_RVA: usize = 0x043C_3B3E;
    const S2_LEN: usize = 0x5D; // 0x3B3E..0x3B9B
    const S2_PRE: [u8; 8] = [0x48, 0x89, 0xD9, 0xE8, 0xFA, 0x7A, 0xAD, 0x00];

    const S3_RVA: usize = 0x043C_3C74;
    const S3_LEN: usize = 0x59; // 0x3C74..0x3CCD
    const S3_PRE: [u8; 8] = [0x48, 0x89, 0xD9, 0xE8, 0xC4, 0x79, 0xAD, 0x00];

    const S4_RVA: usize = 0x043C_42A9;
    const S4_LEN: usize = 0x38; // 0x42A9..0x42E1
    const S4_PRE: [u8; 8] = [0x48, 0x89, 0xD9, 0xE8, 0x8F, 0x73, 0xAD, 0x00];

    let checks = [
        (S1_RVA, &S1_PRE[..]),
        (S2_RVA, &S2_PRE[..]),
        (S3_RVA, &S3_PRE[..]),
        (S4_RVA, &S4_PRE[..]),
    ];
    for &(rva, pre) in &checks {
        if bytes(base, rva, pre.len()) != pre {
            tracing::warn!(rva = format_args!("{rva:#x}"), "lf_ring: byte prefix mismatch, keeping RING_LOCK fallback");
            return false;
        }
    }

    let push_addr = (lf_ring_push_hook as *const () as usize as u64).to_le_bytes();
    let pop_addr = (lf_ring_pop_hook as *const () as usize as u64).to_le_bytes();

    // Site 1: xor ecx, ecx; mov rax, push_hook; call rax; jmp +rel8 (to 0x31A4)
    let mut p1 = Vec::with_capacity(16);
    p1.extend_from_slice(&[0x31, 0xC9, 0x48, 0xB8]);
    p1.extend_from_slice(&push_addr);
    p1.extend_from_slice(&[0xFF, 0xD0]);
    let rel1 = (S1_LEN - (p1.len() + 2)) as u8;
    p1.extend_from_slice(&[0xEB, rel1]);

    // Site 2: xor ecx, ecx; mov rax, push_hook; call rax; jmp +rel8 (to 0x3B9B)
    let mut p2 = Vec::with_capacity(16);
    p2.extend_from_slice(&[0x31, 0xC9, 0x48, 0xB8]);
    p2.extend_from_slice(&push_addr);
    p2.extend_from_slice(&[0xFF, 0xD0]);
    let rel2 = (S2_LEN - (p2.len() + 2)) as u8;
    p2.extend_from_slice(&[0xEB, rel2]);

    // Site 3: mov rcx, r14; mov rax, push_hook; call rax; jmp +rel8 (to 0x3CCD)
    let mut p3 = Vec::with_capacity(17);
    p3.extend_from_slice(&[0x4C, 0x89, 0xF1, 0x48, 0xB8]);
    p3.extend_from_slice(&push_addr);
    p3.extend_from_slice(&[0xFF, 0xD0]);
    let rel3 = (S3_LEN - (p3.len() + 2)) as u8;
    p3.extend_from_slice(&[0xEB, rel3]);

    // Site 4: mov rax, pop_hook; call rax; mov r14, rax; jmp +rel8 (to 0x42E1)
    let mut p4 = Vec::with_capacity(17);
    p4.extend_from_slice(&[0x48, 0xB8]);
    p4.extend_from_slice(&pop_addr);
    p4.extend_from_slice(&[0xFF, 0xD0, 0x49, 0x89, 0xC6]);
    let rel4 = (S4_LEN - (p4.len() + 2)) as u8;
    p4.extend_from_slice(&[0xEB, rel4]);

    unsafe {
        if let Err(e) = patch_ring_block(base + S1_RVA, S1_LEN, &S1_PRE, &p1) {
            tracing::warn!("lf_ring: site 1 patch failed: {e}");
            return false;
        }
        if let Err(e) = patch_ring_block(base + S2_RVA, S2_LEN, &S2_PRE, &p2) {
            tracing::warn!("lf_ring: site 2 patch failed: {e}");
            return false;
        }
        if let Err(e) = patch_ring_block(base + S3_RVA, S3_LEN, &S3_PRE, &p3) {
            tracing::warn!("lf_ring: site 3 patch failed: {e}");
            return false;
        }
        if let Err(e) = patch_ring_block(base + S4_RVA, S4_LEN, &S4_PRE, &p4) {
            tracing::warn!("lf_ring: site 4 patch failed: {e}");
            return false;
        }
    }
    LF_RING_ACTIVE.store(true, Ordering::Release);
    tracing::info!(
        cap = LF_RING_CAP,
        reach = REACH,
        "subrender_order: installed 256-slot lock-free LPT work-stealing ring (RING_LOCK eliminated, LARP_LF_RING=0 disables)"
    );
    true
}
/// Cache-line-isolated packed ring state bitmask (replaces 3 separate atomics):
/// - bit 0 (`FLAG_DIRTY_PUSH`): ring had a new task pushed since last `order_locked`.
/// - bit 1 (`FLAG_HAD_UNREADY`): last `order_locked` saw an unready (`dep_sem` unmet) task.
/// - bit 2 (`FLAG_HAD_REACH_CLIP`): last `order_locked` had `(max_num - min_num) >= REACH`.
#[repr(align(64))]
struct AlignedAtomicU8(AtomicU8);

const FLAG_DIRTY_PUSH: u8 = 1 << 0;
const FLAG_HAD_UNREADY: u8 = 1 << 1;
const FLAG_HAD_REACH_CLIP: u8 = 1 << 2;

static RING_FLAGS: AlignedAtomicU8 = AlignedAtomicU8(AtomicU8::new(FLAG_DIRTY_PUSH | FLAG_HAD_UNREADY));

/// Fast lock-free check for `subrender_lpt::lpt_worker_lock_and_pick`: when
/// `true`, `order_locked` already placed the heaviest ready task in reach at
/// the head of the ring and no unready or newly-pushed tasks exist.
#[inline(always)]
pub(crate) fn ring_is_clean_sorted() -> bool {
    RING_FLAGS.0.load(Relaxed) == 0
}

/// How long each list took, by its key: microseconds, smoothed over the rows.
/// Sized to 2048 slots (<10% load factor) so linear probing averages ~1.05 steps
/// instead of ~5.0 under `RING_LOCK`.
const KEY_TABLE_LEN: usize = 2048;
static KEYS: [AtomicU64; KEY_TABLE_LEN] = [const { AtomicU64::new(0) }; KEY_TABLE_LEN];
static MICROS: [AtomicU32; KEY_TABLE_LEN] = [const { AtomicU32::new(0) }; KEY_TABLE_LEN];

/// Where `key` is kept, taking a free place for it if it has none (`take`).
#[inline]
fn place(key: u64, take: bool) -> Option<usize> {
    let mut i = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 53) as usize;
    for _ in 0..KEY_TABLE_LEN {
        let cur = KEYS[i].load(Relaxed);
        if cur == key {
            return Some(i);
        }
        if cur == 0 {
            if !take {
                return None;
            }
            match KEYS[i].compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => return Some(i),
                Err(k) if k == key => return Some(i),
                Err(_) => {}
            }
        }
        i = (i + 1) & (KEY_TABLE_LEN - 1);
    }
    None
}

/// How long the list of `key` took in the rows before, 0 if it is not known.
fn took(key: u64) -> u32 {
    place(key, false).map_or(0, |i| MICROS[i].load(Relaxed))
}

/// The list of `key` took `micros` this time.
fn learn(key: u64, micros: u32) {
    if let Some(i) = place(key, true) {
        let old = MICROS[i].load(Relaxed);
        let new = if old == 0 { micros } else { ((u64::from(old) * 3 + u64::from(micros)) / 4) as u32 };
        MICROS[i].store(new.max(1), Relaxed);
    }
}

/// Compact 16-byte task descriptor used on the hot `order_locked` stack path.
#[repr(C)]
#[derive(Clone, Copy)]
struct RingTask {
    task: u64,
    took: u32,
    number: u32,
}

/// General O(N log N) reach-constrained ordering for `n <= RING_LEN (128)`.
/// Kept out-of-line so its stack arrays never trigger `__chkstk` on the fast path.
#[cold]
#[inline(never)]
fn in_reach_general(ring: &[RingTask], reach: usize, out: &mut [std::mem::MaybeUninit<RingTask>; RING_LEN]) -> bool {
    let n = ring.len();
    let mut by_num = [0u8; RING_LEN];
    for (i, slot) in by_num.iter_mut().enumerate().take(n) {
        *slot = i as u8;
    }
    by_num[..n].sort_unstable_by_key(|&idx| (ring[idx as usize].number, idx));

    let mut alive: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let mut low_pos = 0usize;
    let mut hi_pos = 0usize;

    // Max-heap keys pack `(took << 32) | (u32::MAX - orig_idx)` so equal `took`
    // breaks ties toward the smallest `orig_idx` (identical to `.rev().max_by_key()`).
    let mut heap = [0u64; RING_LEN];
    let mut heap_len = 0usize;

    let mut changed = false;
    for step in 0..n {
        while low_pos < n && (alive & (1u128 << by_num[low_pos])) == 0 {
            low_pos += 1;
        }
        let limit = (ring[by_num[low_pos] as usize].number as usize).saturating_add(reach);
        while hi_pos < n {
            let idx = by_num[hi_pos] as usize;
            if (ring[idx].number as usize) >= limit {
                break;
            }
            hi_pos += 1;
            let key = (u64::from(ring[idx].took) << 32) | u64::from(u32::MAX - idx as u32);
            let mut cur = heap_len;
            heap[cur] = key;
            heap_len += 1;
            while cur > 0 {
                let parent = (cur - 1) >> 1;
                if heap[parent] >= heap[cur] {
                    break;
                }
                heap.swap(parent, cur);
                cur = parent;
            }
        }
        debug_assert!(heap_len > 0);
        let top = heap[0];
        heap_len -= 1;
        if heap_len > 0 {
            heap[0] = heap[heap_len];
            let mut cur = 0usize;
            loop {
                let left = (cur << 1) + 1;
                if left >= heap_len {
                    break;
                }
                let right = left + 1;
                let best = if right < heap_len && heap[right] > heap[left] { right } else { left };
                if heap[cur] >= heap[best] {
                    break;
                }
                heap.swap(cur, best);
                cur = best;
            }
        }
        let orig_idx = (u32::MAX - top as u32) as usize;
        alive &= !(1u128 << orig_idx);
        let chosen = ring[orig_idx];
        out[step].write(chosen);
        if chosen.task != ring[step].task {
            changed = true;
        }
    }
    changed
}

/// Cold ring writeback helper for the reach-constrained general path.
///
/// # Safety
/// `ring` is the title's ring buffer under `RING_LOCK`, `places[..n]` are valid
/// indices `< RING_LEN`, and `tasks[..n]` are initialized.
#[cold]
#[inline(never)]
unsafe fn order_general_writeback(
    tasks: &[RingTask],
    places: &[u8],
    ring: *mut u64,
) {
    let mut ordered = [const { std::mem::MaybeUninit::<RingTask>::uninit() }; RING_LEN];
    if in_reach_general(tasks, REACH, &mut ordered) {
        for i in 0..tasks.len() {
            // SAFETY: `in_reach_general` initialized `ordered[0..tasks.len()]` and `places[i] < RING_LEN`.
            unsafe { ring.add(places[i] as usize).write(ordered[i].assume_init_ref().task) };
        }
    }
}

#[cfg(test)]
fn in_reach(ring: &[(u32, u64, usize)], reach: usize) -> Vec<(u32, u64, usize)> {
    let n = ring.len();
    if n <= 1 {
        return ring.to_vec();
    }
    let mut tasks: Vec<RingTask> = ring
        .iter()
        .map(|&(took, task, number)| RingTask {
            task,
            took,
            number: number as u32,
        })
        .collect();
    let min_num = tasks.iter().map(|t| t.number as usize).min().unwrap_or(0);
    let max_num = tasks.iter().map(|t| t.number as usize).max().unwrap_or(0);
    if max_num.saturating_sub(min_num) < reach {
        for i in 1..n {
            let cur = tasks[i];
            let mut j = i;
            while j > 0 && tasks[j - 1].took < cur.took {
                tasks[j] = tasks[j - 1];
                j -= 1;
            }
            tasks[j] = cur;
        }
        return tasks.into_iter().map(|t| (t.took, t.task, t.number as usize)).collect();
    }
    let mut out = [const { std::mem::MaybeUninit::<RingTask>::uninit() }; RING_LEN];
    let changed = in_reach_general(&tasks, reach, &mut out);
    if !changed {
        ring.to_vec()
    } else {
        (0..n)
            .map(|i| {
                // SAFETY: `in_reach_general` initialized `out[0..n]`.
                let t = unsafe { out[i].assume_init() };
                (t.took, t.task, t.number as usize)
            })
            .collect()
    }
}

/// # Safety
/// `at` is readable memory of the title's holding a `T`.
unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's promise.
    unsafe { (at as *const T).read_unaligned() }
}

/// The key of a task's list: its function (from the image's start) and its
/// `u32`.
///
/// # Safety
/// `task` is a task of the title's whose list lives (one in the ring, or one
/// a thread runs).
unsafe fn key_of(base: usize, task: u64) -> u64 {
    // SAFETY: the task's first word is its list; the list's function and
    // number as the thread reads them.
    let (run, number) = unsafe {
        let list: u64 = read(task as usize);
        (read::<u64>(list as usize + 8), read::<u32>(list as usize + 24))
    };
    1 << 63 | (run.wrapping_sub(base as u64) & 0x7fff_ffff) << 32 | u64::from(number)
}

/// Puts the tasks still in the ring in order, the longest first, under the
/// ring's lock. Kept as a tiny leaf wrapper so the common `count <= 1` path
/// never touches stack space or calls `__chkstk`.
///
/// # Safety
/// On the render thread, in its row, holding no lock of the ring.
#[inline]
unsafe fn order() {
    let base = BASE.load(Relaxed);
    // Lock-free early exit: only the render thread pushes to the ring while
    // workers pop from it, so `count <= 1` can never rise to >= 2 concurrently.
    // SAFETY: `base + COUNT` is the title's ring counter word.
    if unsafe { read::<u32>(base + COUNT) } <= 1 {
        return;
    }
    // SAFETY: caller's promise.
    unsafe { order_locked(base) };
}

#[inline(never)]
unsafe fn order_locked(base: usize) {
    type Locking = unsafe extern "system" fn(usize) -> u64;
    // SAFETY: the title's lock and unlock, as its own code calls them with
    // the ring's lock.
    let (lock, unlock) = unsafe { (std::mem::transmute::<usize, Locking>(base + LOCK), std::mem::transmute::<usize, Locking>(base + UNLOCK)) };
    // SAFETY: as above.
    unsafe { lock(base + RING_LOCK) };
    // SAFETY: the ring's words and entries, under its lock; every task in it
    // lives until the render thread has waited for it.
    unsafe {
        let count = (read::<u32>(base + COUNT) as usize).min(RING_LEN);
        if count > 1 {
            let ring = (base + RING) as *mut u64;
            let taken = read::<u32>(base + TAKEN) as usize;
            let mut places = [const { std::mem::MaybeUninit::<u8>::uninit() }; RING_LEN];
            let mut tasks = [const { std::mem::MaybeUninit::<RingTask>::uninit() }; RING_LEN];
            let mut n = 0usize;
            let mut min_num = u32::MAX;
            let mut max_num = 0u32;
            let mut non_increasing = true;
            let mut prev_took = u32::MAX;
            let mut had_unready = false;
            for k in 1..=count {
                let at = (taken + k) & (RING_LEN - 1);
                let task = ring.add(at).read();
                if task != 0 {
                    places[n].write(at as u8);
                    let number = ((task as usize).wrapping_sub(base + TASKS) / TASK) as u32;
                    let measured = took(key_of(base, task));
                    let own_w = if measured > 0 {
                        if crate::subrender_lpt::is_task_ready(task) {
                            measured
                        } else {
                            had_unready = true;
                            0
                        }
                    } else {
                        let (ready, seed_us) = crate::subrender_lpt::eval_task(task);
                        if ready {
                            seed_us
                        } else {
                            had_unready = true;
                            0
                        }
                    };
                    let t = if own_w > 0 {
                        critical_path_weight(own_w, suffix_reg_us(number))
                    } else {
                        0
                    };
                    if number < min_num {
                        min_num = number;
                    }
                    if number > max_num {
                        max_num = number;
                    }
                    if t > prev_took {
                        non_increasing = false;
                    }
                    prev_took = t;
                    tasks[n].write(RingTask { task, took: t, number });
                    n += 1;
                }
            }
            let reach_clipped = n > 1 && (max_num.saturating_sub(min_num) as usize) >= REACH;
            if n > 1 {
                // SAFETY: `places[0..n]` and `tasks[0..n]` were all initialized above.
                let places = std::slice::from_raw_parts(places.as_ptr().cast::<u8>(), n);
                let tasks = std::slice::from_raw_parts_mut(tasks.as_mut_ptr().cast::<RingTask>(), n);
                if !reach_clipped {
                    if !non_increasing {
                        for i in 1..n {
                            let cur = tasks[i];
                            let mut j = i;
                            while j > 0 && tasks[j - 1].took < cur.took {
                                tasks[j] = tasks[j - 1];
                                j -= 1;
                            }
                            tasks[j] = cur;
                        }
                        for i in 0..n {
                            ring.add(places[i] as usize).write(tasks[i].task);
                        }
                    }
                } else {
                    order_general_writeback(tasks, places, ring);
                }
            }
            let flags = (u8::from(had_unready) * FLAG_HAD_UNREADY)
                | (u8::from(reach_clipped) * FLAG_HAD_REACH_CLIP);
            RING_FLAGS.0.store(flags, Relaxed);
        } else {
            RING_FLAGS.0.store(0, Relaxed);
        }
    }
    // SAFETY: as above.
    unsafe { unlock(base + RING_LOCK) };
}

/// (Before a task is made.) The tasks made before it are put in order; then
/// marks `FLAG_DIRTY_PUSH` because `sub_1455CC030` immediately appends one task.
unsafe extern "C" fn made(_regs: *mut Regs) {
    // SAFETY: the render thread's row, before it takes the ring's lock for
    // the new task.
    if !LF_RING_ACTIVE.load(Relaxed) {
        unsafe { order() };
        if (RING_FLAGS.0.load(Relaxed) & FLAG_DIRTY_PUSH) == 0 {
            RING_FLAGS.0.fetch_or(FLAG_DIRTY_PUSH, Relaxed);
        }
    }
    ready::made();
}

/// (Before the render thread waits for a task.) Times per-task registration
/// intervals for `SUFFIX_REG_US` (`80-vcrr 00e5f18`), and skips `RING_LOCK`
/// completely when `LF_RING` is active or the ring is already clean-sorted.
unsafe extern "C" fn awaited(regs: *mut Regs) {
    let base = BASE.load(Relaxed);
    let task_ptr = unsafe { (*regs).rcx } as usize;
    if let Some(off) = task_ptr.checked_sub(base + TASKS) {
        let number = off / TASK;
        if number < MAX_ROW_TASKS {
            note_task_awaited(number, rdtsc_now());
            ready::awaited(number);
        }
    }
    if LF_RING_ACTIVE.load(Relaxed) || ring_is_clean_sorted() {
        return;
    }
    // SAFETY: the render thread's row, between its waits.
    unsafe { order() };
}

/// Direct Win64 call-site wrapper for `RUN_CALL` (`title+0x43C430F -> title+0x43C4370`):
/// keeps balanced `CALL`/`RET` (zero Zen 4 RSB poisoning) and holds per-call
/// timing/priority state on the stack instead of rewriting `regs.ret`.
///
/// Verified ABI (`title+0x43C4370..title+0x43C4683`): `(rcx = task, rdx = gctx, r8 = async_ctx)`
/// with no `r9`/`xmm0..xmm5`/stack args; returns `u64` to preserve `rax`.
unsafe extern "win64" fn run_wrapper(task: u64, gctx: u64, async_ctx: u64) -> u64 {
    let _strict_guard = StrictTokenGuard;
    let base = BASE.load(Relaxed);
    let row_gen = ROW_GEN.load(Relaxed);
    // SAFETY: the task the thread took from the ring.
    let key = unsafe { key_of(base, task) };
    let number = (task as usize).wrapping_sub(base + TASKS) / TASK;
    crate::subrender_lpt::on_exec_enter(task as usize);
    // SAFETY: live task pointer.
    let was = unsafe {
        ready::begins(task, number);
        ready::raise(task)
    };
    let _ = ready::waited();
    let began_tsc = rdtsc_now();
    // SAFETY: verified target `sub_1443C4370` with matching 3-GPR Win64 ABI.
    let orig: unsafe extern "win64" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + RUN) };
    // SAFETY: `exec_with_lease` pairs any pre-acquired async context or signals `nothing(number)`.
    let ret = unsafe {
        crate::subrender::beside::exec_with_lease(base, task, gctx, async_ctx, |t, g, a| {
            orig(t, g, a)
        })
    };
    let end_tsc = rdtsc_now();
    note_task_exec_end(number, row_gen, end_tsc);
    ready::ended(number);
    ready::lower(was);
    let raw_us = tsc_delta_us(end_tsc.saturating_sub(began_tsc));
    let dt_us = raw_us.saturating_sub(ready::waited());
    let work_us = crate::subrender_lpt::on_exec_exit(u64::from(dt_us));
    learn(key, work_us);
    ret
}

/// Direct Win64 call-site wrapper for `ROW_CALL` (`title+0x43C3A45 -> title+0x07D1550`):
/// keeps balanced `CALL`/`RET` (zero Zen 4 RSB poisoning) instead of rewriting
/// `regs.ret`.
///
/// Verified ABI (`title+0x07D1550..title+0x07D1723`): `(ecx, edx)` with no `r8`/`r9`/
/// `xmm0..xmm5`/stack args; returns `u64` to preserve `rax`.
unsafe extern "win64" fn row_wrapper(a1: u64, a2: u64) -> u64 {
    ready::row();
    let prev_tasks = ROW_TASKS.swap(0, Relaxed) as usize;
    rebuild_suffix_reg(&REG_EMA_US, &SUFFIX_REG_US, prev_tasks);
    ROW_GEN.fetch_add(1, Relaxed);
    LAST_AWAIT_KEY.store(u64::MAX, Relaxed);
    let base = BASE.load(Relaxed);
    // SAFETY: verified target `sub_1407D1550` with matching 2-GPR Win64 ABI.
    let orig: unsafe extern "win64" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + ROW) };
    let ret = unsafe { orig(a1, a2) };
    // SAFETY: the title's reserve word, which its own code changes with
    // interlocked steps.
    unsafe { &*((base + RESERVE) as *const AtomicU32) }.store(MOST_RESERVE, Relaxed);
    RING_FLAGS.0.store(0, Relaxed);
    crate::subrender_lpt::on_row_begin();
    ret
}

fn bytes(base: usize, rva: usize, n: usize) -> &'static [u8] {
    // SAFETY: inside the mapped image (the code is in its .text).
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, n) }
}

/// FNV-1a, 64 bits.
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// Checks the code the order relies on and the calls it hooks, on the image
/// at `base` as the build has it: before `subrender.rs` changes it.
pub fn check(base: usize) {
    let code_ok = CODE.iter().all(|&(rva, len, fnv)| fnv1a64(bytes(base, rva, len)) == fnv);
    let calls_ok = CHECKED_CALLS
        .iter()
        .all(|&(site, target)| callhook::is_call_to(bytes(base, site, 5), base + site, base + target));
    if !code_ok || !calls_ok {
        tracing::warn!(
            code_ok,
            calls_ok,
            "the title's row of recording tasks (title+0x43c38a0) differs from build 1.0.2.1: its threads take the tasks as queued"
        );
        return;
    }
    CHECKED.store(true, Relaxed);
}

/// Hooks the row's calls (see the module), if [`check`] found the code as
/// the build has it. Returns `true` when `RUN_CALL` (`0x43c430f`) was hooked.
///
/// # Safety
/// `base` is the title's mapped image, and no title code runs yet.
pub unsafe fn install(base: usize) -> bool {
    if !CHECKED.load(Relaxed) {
        return false;
    }
    if std::env::var("LARP_RECORD_ORDER").is_ok_and(|v| v.trim() == "0") {
        tracing::info!("recording tasks as queued (LARP_RECORD_ORDER=0)");
        return false;
    }
    tracing::info!("recording tasks longest first (LARP_RECORD_ORDER=0 turns it off)");
    let _ = calibrate_tsc();
    BASE.store(base, Relaxed);
    let lf_active = lf_ring_enabled() && unsafe { install_lf_ring(base) };
    // SAFETY: the caller's promise; installs `LARP_RECORD_READY` / `WAITS_APART` / `BOOST`.
    unsafe { ready::install(base, lf_active) };
    if crate::subrender::beside::is_active() && !lf_active && ready::checking() {
        tracing::warn!(
            "subrender_beside: LARP_LF_RING=0 with LARP_RECORD_READY active bypasses pre-acquire; defensive exec_with_lease blocking will guard async contexts"
        );
    }
    // Hook `ROW_CALL` first (without it no row's reserve is raised), then `RUN_CALL`,
    // via direct Win64 `call_site` wrappers (balanced CALL/RET, zero RSB poisoning).
    // SAFETY: verified 5-byte `call rel32` sites on build 1.0.2.1; no title thread runs yet.
    if let Err(e) = unsafe { larp_loader::call_site(base + ROW_CALL, &ROW_CALL_OLD, row_wrapper as *const () as usize) } {
        tracing::warn!(
            error = %e,
            at = format_args!("{:#x}", PREFERRED + ROW_CALL),
            "a call of the title's row of recording tasks not hooked: its threads take the tasks as queued"
        );
        return false;
    }
    // SAFETY: verified 5-byte `call rel32` site on build 1.0.2.1; no title thread runs yet.
    if let Err(e) = unsafe { larp_loader::call_site(base + RUN_CALL, &RUN_CALL_OLD, run_wrapper as *const () as usize) } {
        tracing::warn!(
            error = %e,
            at = format_args!("{:#x}", PREFERRED + RUN_CALL),
            "a call of the title's row of recording tasks not hooked: its threads take the tasks as queued"
        );
        return false;
    }
    let hook_made = !lf_active || ready::checking();
    for (site, target, before) in BEFORE_CALLS {
        // Always hook `AWAITED_CALL` (even when `LF_RING` is active) so `REG_EMA_US`
        // collects live render-thread registration timings for `own_ema + suffix_reg_ema`.
        if site == MADE_CALL && !hook_made {
            continue;
        }
        // SAFETY: `MADE` and `AWAITED` are verified integer-ABI function calls;
        // thin `redirect_call_int` skips YMM spills and does not mutate return addresses.
        if let Err(e) = unsafe { callhook::redirect_call_int(base + site, base + target, before) } {
            tracing::warn!(
                error = %e,
                at = format_args!("{:#x}", PREFERRED + site),
                "a call of the title's row of recording tasks not hooked: its threads take the tasks as queued"
            );
            return true;
        }
    }
    tracing::info!(
        lf_ring = lf_active,
        suffix_order = true,
        strict_slot = lf_active,
        "the title's recording threads take a row's recording tasks by own_ema + suffix_reg_ema (1 strict-order slot)"
    );
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_is_taken_far_above_the_lowest_left() {
        // Ten tasks, the later the longer, a reach of four numbers.
        let ring: Vec<(u32, u64, usize)> = (0..10).map(|n| (100 * n as u32, 1000 + n as u64, n)).collect();
        let order: Vec<usize> = in_reach(&ring, 4).iter().map(|t| t.2).collect();
        assert_eq!(order, [3, 2, 1, 0, 7, 6, 5, 4, 9, 8]);
        for (at, &n) in order.iter().enumerate() {
            // Every task four or more below it was taken before it.
            assert!((0..10).filter(|&m| m + 4 <= n).all(|m| order[..at].contains(&m)));
        }
        // With all in reach: the longest first.
        let order: Vec<usize> = in_reach(&ring, 48).iter().map(|t| t.2).collect();
        assert_eq!(order, [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]);
    }

    #[test]
    fn a_list_is_known_once_it_ran() {
        let key = 1 << 63 | 0x0123_4567 << 32 | 7;
        assert_eq!(took(key), 0);
        learn(key, 800);
        assert_eq!(took(key), 800);
        learn(key, 400);
        assert_eq!(took(key), 700);
        assert_eq!(took(key ^ 1), 0);
    }

    #[test]
    fn blocked_consumer_weight_never_exceeds_producer_after_wait_strip() {
        // Producer took 4000 us; consumer did 1200 us work after 6000 us sync wait (raw 7200 us).
        let producer_us = 4_000u32;
        let consumer_work_us = crate::subrender_lpt::strip_sync_wait_us(7_200, 6_000).0 as u32;
        assert_eq!(consumer_work_us, 1_200);
        assert!(consumer_work_us < producer_us);
        assert_eq!(crate::subrender_lpt::strip_sync_wait_us(500, 9_000).0, 1);
        assert_eq!(crate::subrender_lpt::strip_sync_wait_us(0, 100).0, 1);

        let key = 1 << 63 | 0x0777_0001 << 32 | 9;
        learn(key, consumer_work_us);
        assert_eq!(took(key), 1_200);
        learn(key, crate::subrender_lpt::strip_sync_wait_us(500, 9_000).0 as u32);
        assert_eq!(took(key), 900);
    }

    #[test]
    fn fnv1a64_matches_the_published_vectors() {
        assert_eq!(fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
    }

    #[test]
    fn rdtsc_calibration_tracks_real_elapsed_microseconds() {
        let mult = calibrate_tsc();
        assert!(mult > 0);
        let t0 = Instant::now();
        let c0 = rdtsc_now();
        while t0.elapsed().as_millis() < 10 {
            core::hint::spin_loop();
        }
        let real_us = t0.elapsed().as_micros() as u32;
        let tsc_us = tsc_delta_us(rdtsc_now().saturating_sub(c0));
        // Allow wide tolerance for OS scheduling jitter while proving scale accuracy.
        assert!(
            tsc_us >= real_us / 2 && tsc_us <= real_us * 2 + 2_000,
            "tsc_us={tsc_us} vs real_us={real_us}"
        );
    }

    #[test]
    fn packed_ring_flags_transitions() {
        RING_FLAGS.0.store(0, Relaxed);
        assert!(ring_is_clean_sorted());
        RING_FLAGS.0.fetch_or(FLAG_DIRTY_PUSH, Relaxed);
        assert!(!ring_is_clean_sorted());
        RING_FLAGS.0.store(FLAG_HAD_UNREADY, Relaxed);
        assert!(!ring_is_clean_sorted());
        RING_FLAGS.0.store(FLAG_HAD_REACH_CLIP, Relaxed);
        assert!(!ring_is_clean_sorted());
        RING_FLAGS.0.store(0, Relaxed);
        assert!(ring_is_clean_sorted());
    }

    #[test]
    fn lf_ring_respects_lpt_reach_and_null_sentinels_under_contention() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        // 1. Single-threaded ordering + reach test.
        let ring = LfTaskRing::new();
        for n in 0..10u32 {
            ring.push(0x1000 + u64::from(n) * 48, 100 * n, n);
        }
        ring.push(0, 0, 0);
        let mut order = Vec::new();
        loop {
            let t = ring.pop_with(4, |_| true);
            if t == 0 {
                break;
            }
            order.push(((t - 0x1000) / 48) as u32);
        }
        assert_eq!(order, [3, 2, 1, 0, 7, 6, 5, 4, 9, 8]);

        // 2. Concurrent 8-worker MPMC/SPMC stress across 4 rows (200 tasks each).
        let ring = Arc::new(LfTaskRing::new());
        for _row in 0..4 {
            let total = 200usize;
            let seen: Arc<Vec<AtomicUsize>> =
                Arc::new((0..total).map(|_| AtomicUsize::new(0)).collect());
            let mut handles = Vec::new();
            for _ in 0..8 {
                let r = ring.clone();
                let s = seen.clone();
                handles.push(std::thread::spawn(move || {
                    let mut popped = 0usize;
                    loop {
                        let t = r.pop_with(60, |_| true);
                        if t == 0 {
                            break;
                        }
                        let idx = ((t - 0x2000) / 48) as usize;
                        s[idx].fetch_add(1, Ordering::Relaxed);
                        popped += 1;
                    }
                    popped
                }));
            }
            for n in 0..total {
                ring.push(0x2000 + (n as u64) * 48, ((n * 37) % 5000) as u32, n as u32);
            }
            for _ in 0..8 {
                ring.push(0, 0, 0);
            }
            let sum: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
            assert_eq!(sum, total);
            for (i, c) in seen.iter().enumerate() {
                assert_eq!(c.load(Ordering::Relaxed), 1, "task {i} seen count mismatch");
            }
        }
    }

    #[test]
    fn lf_ring_pads_occ_mask_wakes_parked_worker_and_handles_backpressure() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicUsize;

        assert_eq!(size_of::<AlignedAtomicU64>(), 64);
        assert_eq!(size_of::<LfSlot>(), 32);

        // Parked single worker must wake and drain a task followed immediately by a sentinel.
        let ring = Arc::new(LfTaskRing::new());
        let r = Arc::clone(&ring);
        let worker = std::thread::spawn(move || {
            let first = r.pop_with(60, |_| true);
            let end = r.pop_with(60, |_| true);
            (first, end)
        });
        while ring.pop_waiters.0.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        ring.push(0x4000, 50, 0);
        ring.push(0, 0, 0);
        assert_eq!(worker.join().unwrap(), (0x4000, 0));

        // Full-ring backpressure (> 256 tasks) across 4 concurrent consumers.
        let total = LF_RING_CAP * 4;
        let seen: Arc<Vec<AtomicUsize>> = Arc::new((0..total).map(|_| AtomicUsize::new(0)).collect());
        let mut workers = Vec::new();
        for _ in 0..4 {
            let r = Arc::clone(&ring);
            let s = Arc::clone(&seen);
            workers.push(std::thread::spawn(move || {
                loop {
                    let t = r.pop_with(60, |_| true);
                    if t == 0 {
                        break;
                    }
                    let idx = ((t - 0x10_000) / 48) as usize;
                    s[idx].fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        for n in 0..total {
            ring.push(0x10_000 + (n as u64) * 48, ((n * 17) % 1000) as u32, n as u32);
        }
        for _ in 0..4 {
            ring.push(0, 0, 0);
        }
        for w in workers {
            w.join().unwrap();
        }
        for (i, c) in seen.iter().enumerate() {
            assert_eq!(c.load(Ordering::Relaxed), 1, "backpressure task {i} seen mismatch");
        }
    }

    #[test]
    fn lf_ring_defers_light_wait_tasks_until_ready_and_avoids_deadlock() {
        use std::sync::Arc;

        // 1. Ready non-lighting task wins over heavier waiting lighting task.
        let ring = LfTaskRing::new();
        ring.push(0x1000, 9_000, 0); // waiting lighting task
        ring.push(0x1030, 100, 1); // ready non-lighting task
        let (first, _) = ring.pop_with_light_wait(
            60,
            |t| t == 0x1030,
            |t| t == 0x1000,
            |_| false,
            false,
        );
        assert_eq!(first, 0x1030);
        // Drain remaining task cleanly via ready=true.
        assert_eq!(ring.pop_with(60, |_| true), 0x1000);

        // 2. Only waiting lighting task remains: parks cleanly, wakes on signal.
        let ring = Arc::new(LfTaskRing::new());
        let blocked = Arc::new(AtomicBool::new(true));
        let done = Arc::new(AtomicBool::new(false));
        ring.push(0x2000, 5_000, 0);
        let r = Arc::clone(&ring);
        let b = Arc::clone(&blocked);
        let d = Arc::clone(&done);
        let worker = std::thread::spawn(move || {
            let (t, _) = r.pop_with_light_wait(
                60,
                |task| task == 0x2000 && !b.load(Ordering::Acquire),
                |task| task == 0x2000 && b.load(Ordering::Acquire),
                |_| false,
                false,
            );
            d.store(true, Ordering::Release);
            t
        });
        let spin_start = Instant::now();
        while ring.pop_waiters.0.load(Ordering::Acquire) == 0
            && !done.load(Ordering::Acquire)
            && spin_start.elapsed() < std::time::Duration::from_millis(200)
        {
            std::thread::yield_now();
        }
        assert!(
            !done.load(Ordering::Acquire),
            "worker must defer waiting lighting task instead of popping early"
        );
        blocked.store(false, Ordering::SeqCst);
        ring.wake_consumers_all();
        assert_eq!(worker.join().unwrap(), 0x2000);

        // 3. Deadlock-freedom: never-signaling lighting task falls back after bounded wait.
        let ring = LfTaskRing::new();
        ring.push(0x3000, 5_000, 0);
        let (fallback, _) =
            ring.pop_with_light_wait(60, |_| false, |t| t == 0x3000, |_| false, false);
        assert_eq!(fallback, 0x3000);

        // 4. Deadlock-freedom: P15 beyond REACH bypasses waiting immediately.
        let ring = LfTaskRing::new();
        ring.push(0x4000, 5_000, 0);
        ring.push(0x4030, 8_000, 10);
        let (immediate, _) = ring.pop_with_light_wait(
            4,
            |_| false,
            |t| t == 0x4000,
            |t| t == 0x4030,
            false,
        );
        assert_eq!(immediate, 0x4000);
        assert_eq!(ring.pop_with(60, |_| true), 0x4030);

        // 5. End-of-row null sentinel queued alongside a waiting lighting task must NOT
        //    force `wait_for_light_or_work` into a busy-spin: it must still park on
        //    WaitOnAddress instead of returning early with `changed == true`.
        let ring = LfTaskRing::new();
        ring.push(0x5000, 5_000, 0);
        ring.push(0, 0, 0);
        let masks = [
            ring.occ_mask[0].0.load(Ordering::Acquire),
            ring.occ_mask[1].0.load(Ordering::Acquire),
            ring.occ_mask[2].0.load(Ordering::Acquire),
            ring.occ_mask[3].0.load(Ordering::Acquire),
        ];
        let slot = masks[0].trailing_zeros() as usize;
        let expected_seq = ring.slots[slot].seq.load(Ordering::Acquire);
        let parked = ring.wait_for_light_or_work(
            masks,
            slot,
            expected_seq,
            0x5000,
            1,
            &mut |_| true,
        );
        assert!(parked, "must park on WaitOnAddress even when null_sentinels > 0");
        assert_eq!(ring.pop_with(60, |_| true), 0x5000);
        assert_eq!(ring.pop_with(60, |_| true), 0);
    }

    #[test]
    fn suffix_reg_ema_ranks_short_middle_task_ahead_of_longer_late_task() {
        let reg_ema = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
        let suffix = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
        // Four tasks: registrations take [100, 4600, 200, 100] us -> suffix [5000, 4900, 300, 100].
        reg_ema[0].store(100, Relaxed);
        reg_ema[1].store(4_600, Relaxed);
        reg_ema[2].store(200, Relaxed);
        reg_ema[3].store(100, Relaxed);
        rebuild_suffix_reg(&reg_ema, &suffix, 4);
        assert_eq!(suffix[0].load(Relaxed), 5_000);
        assert_eq!(suffix[1].load(Relaxed), 4_900);
        assert_eq!(suffix[2].load(Relaxed), 300);
        assert_eq!(suffix[3].load(Relaxed), 100);
        assert_eq!(suffix[4].load(Relaxed), 0);

        let own = [200u32, 1_000, 4_000, 9_000];
        let ring = LfTaskRing::new();
        for n in 0..4u32 {
            let rank = critical_path_weight(own[n as usize], suffix[n as usize].load(Relaxed));
            ring.push(0x8000 + u64::from(n) * 48, rank, n);
        }
        // Ranks: [5200, 5900, 4300, 9100] -> order [3, 1, 0, 2]:
        // task 1 (own=1000, suffix=4900) and task 0 (own=200, suffix=5000) beat task 2 (own=4000, suffix=300).
        let mut order = Vec::new();
        for _ in 0..4 {
            let t = ring.pop_with(60, |_| true);
            order.push(((t - 0x8000) / 48) as u32);
        }
        assert_eq!(order, [3, 1, 0, 2]);

        // EMA update: first sample seeds, subsequent samples apply 1/8 smoothing, clamped to 5000 us.
        let ema = AtomicU32::new(0);
        update_ema_eighth(&ema, 800);
        assert_eq!(ema.load(Relaxed), 800);
        update_ema_eighth(&ema, 1_600);
        assert_eq!(ema.load(Relaxed), 900);
        update_ema_eighth(&ema, 99_999);
        assert_eq!(ema.load(Relaxed), ((900 * 7 + MAX_REG_SAMPLE_US) / 8));

        // Zero registrations degrade cleanly to pure own_ema with title-order ties.
        let zero_reg = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
        let zero_suf = [const { AtomicU32::new(0) }; MAX_ROW_TASKS];
        rebuild_suffix_reg(&zero_reg, &zero_suf, 5);
        let ring = LfTaskRing::new();
        let own_tie = [10u32, 0, 700, 0, 700];
        for n in 0..5u32 {
            ring.push(
                0x9000 + u64::from(n) * 48,
                critical_path_weight(own_tie[n as usize], zero_suf[n as usize].load(Relaxed)),
                n,
            );
        }
        let tie_order: Vec<u32> = (0..5)
            .map(|_| ((ring.pop_with(60, |_| true) - 0x9000) / 48) as u32)
            .collect();
        assert_eq!(tie_order, [2, 4, 0, 1, 3]);
    }

    #[test]
    fn strict_order_slot_prevents_command_page_exhaustion_deadlock() {
        use std::sync::{Arc, atomic::AtomicU32};

        let ring = Arc::new(LfTaskRing::new());
        // Tasks 0, 1, 2 are short (100 us); tasks 3, 4, 5 are heavy (9000 us).
        for n in 0..6u32 {
            let w = if n < 3 { 100 } else { 9_000 };
            ring.push(0xA000 + u64::from(n) * 48, w, n);
        }
        // First pop claims strict-order slot -> MUST take task 0 despite task 3..5 weighing 9000.
        let (t0, s0) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t0 - 0xA000) / 48, 0);
        assert!(s0);

        // While strict slot holds task 0, other workers take heaviest tasks (3, 4, 5) out of order.
        let (t3, s3) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t3 - 0xA000) / 48, 3);
        assert!(!s3);
        let (t4, s4) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t4 - 0xA000) / 48, 4);
        assert!(!s4);

        // Once task 0 finishes and releases strict_owner, next pop MUST take task 1 (not task 5).
        ring.release_strict_owner();
        let (t1, s1) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t1 - 0xA000) / 48, 1);
        assert!(s1);
        ring.release_strict_owner();
        let (t2, s2) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t2 - 0xA000) / 48, 2);
        assert!(s2);
        ring.release_strict_owner();
        let (t5, s5) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t5 - 0xA000) / 48, 5);
        assert!(s5);
        ring.release_strict_owner();

        // Simulate command-page exhaustion: workers running out-of-order tasks block
        // until the strict-order cursor finishes every task numbered strictly below theirs.
        let ring = Arc::new(LfTaskRing::new());
        let strict_done = Arc::new(AtomicU32::new(0));
        let total = 24u32;
        for n in 0..total {
            // Later tasks are artificially heavier so non-strict workers always jump ahead.
            ring.push(0xB000 + u64::from(n) * 48, (n + 1) * 1_000, n);
        }
        for _ in 0..4 {
            ring.push(0, 0, 0);
        }
        let mut workers = Vec::new();
        for _ in 0..4 {
            let r = Arc::clone(&ring);
            let done = Arc::clone(&strict_done);
            workers.push(std::thread::spawn(move || {
                loop {
                    let (t, is_strict) =
                        r.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
                    if t == 0 {
                        break;
                    }
                    let num = ((t - 0xB000) / 48) as u32;
                    if is_strict {
                        // Strict task holds a command-page share: always completes immediately.
                        while done.load(Ordering::Acquire) < num {
                            std::thread::yield_now();
                        }
                        done.store(num + 1, Ordering::Release);
                        r.release_strict_owner();
                    } else {
                        // Out-of-order task simulates page exhaustion: blocks until strict cursor catches up.
                        let deadline = Instant::now() + std::time::Duration::from_secs(2);
                        while done.load(Ordering::Acquire) < num {
                            assert!(
                                Instant::now() < deadline,
                                "deadlock: out-of-order task {num} stalled at done={}",
                                done.load(Ordering::Acquire)
                            );
                            std::thread::yield_now();
                        }
                        done.fetch_max(num + 1, Ordering::Release);
                    }
                }
            }));
        }
        for w in workers {
            w.join().unwrap();
        }
        assert_eq!(strict_done.load(Ordering::Acquire), total);
    }

    #[test]
    fn strict_owner_not_claimed_when_min_num_is_unready() {
        let ring = LfTaskRing::new();
        ring.push(0xC000, 100, 0); // unready dependency head
        ring.push(0xC030, 5_000, 1); // ready task
        let (t1, s1) = ring.pop_with_light_wait(
            60,
            |t| t == 0xC030,
            |_| false,
            |_| false,
            true,
        );
        assert_eq!((t1 - 0xC000) / 48, 1);
        assert!(!s1, "must not mark strict_owner when chosen task > min_num");
        assert_eq!(ring.strict_owner.0.load(Ordering::Acquire), 0);

        // Once task 0 becomes ready, the next pop immediately claims strict_owner for task 0.
        let (t0, s0) = ring.pop_with_light_wait(60, |_| true, |_| false, |_| false, true);
        assert_eq!((t0 - 0xC000) / 48, 0);
        assert!(s0);
        ring.release_strict_owner();
    }
}
