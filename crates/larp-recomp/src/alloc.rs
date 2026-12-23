//! Clean-room Rust surgical recompilation of RAGE's lock-free LCM-aligned
//! double-ended bump allocator and relative alignment helpers
//! (`game_scarlett_master.exe` 1.0.2.1):
//!
//! - `vic_AllocLcmBump` (`+0x31e30`, 684 B — #5 hottest self across the entire
//!   binary): the title executes Euclid's GCD loop with hardware 64-bit `DIV`,
//!   an `IMUL` + `DIV` for `LCM`, an out-of-line `swap`, and an out-of-line
//!   relative-alignment helper containing 1–2 more hardware 64-bit `DIV`
//!   instructions on every single allocation. For power-of-two alignments
//!   (almost every call), `lcm(a, b) = a.max(b)` and relative alignment reduces
//!   to 2–3 bitmask instructions with zero `DIV`s, falling back to exact
//!   general arithmetic for non-power-of-two alignments.
//! - `vic_AlignDownRel` (`+0x55b0c00`, 16 B) & `vic_AlignUpRel` (`+0x55b0890`,
//!   45 B): same power-of-two bitmask fast path for all other callers in the
//!   binary.

use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};

use super::{FunctionTarget, RecompStatus};

pub const ALLOC_LCM_BUMP_RVA: usize = 0x03_1e30;
pub const ALIGN_DOWN_REL_RVA: usize = 0x55b_0c00;
pub const ALIGN_UP_REL_RVA: usize = 0x55b_0890;
pub const FLUSH_CPU_CACHE_CLWB_RVA: usize = 0x4e4_b670;
pub const FLUSH_VIDEO_PLANES_CLWB_RVA: usize = 0x532_f140;
pub const FILL_BUFFER_NT_0XFF_RVA: usize = 0x4f1_81e0;
pub const ZERO_BUFFER_1024_NT_RVA: usize = 0x4d9_f6c0;
pub const SET_TLS_ALLOCATOR_RVA: usize = 0x4fd_9d80;
pub const PUSH_SCOPED_TLS_ALLOC_RVA: usize = 0x4fd_9dd0;
pub const ALLOC_ENGINE_ALIGNED_RVA: usize = 0x000_3a10;
pub const FREE_ENGINE_BLOCK_DIRECT_RVA: usize = 0x000_3ab0;
pub const PUSH_SCOPED_MEM_TYPE_HEAP_RVA: usize = 0x4fc_9930;
pub const PUSH_DEFAULT_HEAP_TLS_SCOPE_RVA: usize = 0x4ec_6720;
pub const POP_DEFAULT_HEAP_TLS_SCOPE_RVA: usize = 0x4ec_6670;

const TYPE_ALIGN_TABLE_RVA: usize = 0x620_85c0;
const POOL_SUB_BASE_RVA: usize = 0x77a_e1d0;
const POOL_BIAS_RVA: usize = 0x77a_e2a0;
const POOL_BASE_RVA: usize = 0x77a_e310;
const POOL_STATE_RVA: usize = 0x77a_e340;
const OOM_LOCK_RVA: usize = 0x77a_e4a8;
const OOM_GUARD_RVA: usize = 0x77a_e4c8;
const INIT_GUARD_ENTER_RVA: usize = 0x55d_b8cc;
const INIT_GUARD_LEAVE_RVA: usize = 0x55d_b934;
const TLS_INIT_HELPER_RVA: usize = 0x55d_b994;
const DEFAULT_HEAP_TABLE_RVA: usize = 0x0aad_45b0;
const ENGINE_ALLOC_DISPATCH_RVA: usize = 0x4fa_c3c0;
const ENGINE_FREE_DISPATCH_RVA: usize = 0x009_3420;
const STATIC_POOL0_BASE_RVA: usize = 0x09e1_dac0;
const STATIC_POOL_LEN_RVA: usize = 0x09e1_dac8;
const STATIC_POOL1_BASE_RVA: usize = 0x09e1_dad0;
const ALLOC_LIST_ITER_BEGIN_RVA: usize = 0x005_a140;
const ALLOC_LIST_ITER_END_RVA: usize = 0x005_a120;
const TLS_ALLOCATOR_OFFSET: usize = 0x13a8;
const TLS_HEAP_SCOPE_STACK_OFFSET: usize = 0x480;
const TLS_HEAP_SCOPE_DEPTH_OFFSET: usize = 0x500;
const TLS_HEAP_SCOPE_COUNT_OFFSET: usize = 0x874;

pub(crate) const ALLOC_LCM_BUMP_PROLOGUE: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
    0x48, 0x83, 0xec, 0x38, 0x89, 0xd5, 0x44, 0x89, 0xc0, 0x48, 0x8d, 0x15,
];

pub(crate) const ALIGN_DOWN_REL_PROLOGUE: &[u8] = &[
    0x48, 0x8d, 0x04, 0x0a, 0x31, 0xd2, 0x49, 0xf7, 0xf0, 0x48, 0x29, 0xd1,
    0x48, 0x89, 0xc8, 0xc3,
];

pub(crate) const ALIGN_UP_REL_PROLOGUE: &[u8] = &[
    0x49, 0x89, 0xd1, 0x31, 0xd2, 0x49, 0x01, 0xc9, 0x4c, 0x89, 0xc8, 0x49,
    0xf7, 0xf0, 0x48, 0x85, 0xd2, 0x75, 0x04, 0x48, 0x89, 0xc8, 0xc3, 0x4b,
];

#[allow(dead_code)]
pub(crate) const FLUSH_CPU_CACHE_CLWB_PROLOGUE: &[u8] = &[
    0x48, 0x8d, 0x44, 0x0a, 0xff, 0x48, 0x83, 0xe1, 0xc0, 0x0f, 0x1f, 0x80,
    0x00, 0x00, 0x00, 0x00, 0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40,
];

#[allow(dead_code)]
pub(crate) const FLUSH_VIDEO_PLANES_CLWB_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x80, 0xb9, 0x98, 0x01, 0x00,
    0x00, 0x00, 0x0f, 0x85, 0xf5, 0x00, 0x00, 0x00, 0x8a, 0x81, 0xc4, 0x01,
];

pub(crate) const FILL_BUFFER_NT_0XFF_PROLOGUE: &[u8] = &[
    0x83, 0xfa, 0x10, 0x0f, 0x82, 0x83, 0x00, 0x00, 0x00, 0xc1, 0xea, 0x04,
    0xf6, 0xc1, 0x1f, 0x74, 0x0e, 0xc5, 0xf9, 0x76, 0xc0, 0xff, 0xca, 0xc5,
];

pub(crate) const ZERO_BUFFER_1024_NT_PROLOGUE: &[u8] = &[
    0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xfc, 0x2b, 0x01, 0xc5, 0xfc, 0x2b, 0x41,
    0x20, 0xc5, 0xfc, 0x2b, 0x41, 0x40, 0xc5, 0xfc, 0x2b, 0x41, 0x60, 0xc5,
];

/// Stops right before `mov rdx, gs:[0x58]` so verification passes both before
/// and after `victory_loader::tls::redirect`.
pub(crate) const SET_TLS_ALLOCATOR_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x05, 0xa1, 0xed, 0xe2, 0x01,
];

pub(crate) const PUSH_SCOPED_TLS_ALLOC_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xc8, 0x8b, 0x0d,
    0x4c, 0xed, 0xe2, 0x01,
];

static IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

#[cold]
#[inline(never)]
fn lcm_u64_slow(a: u64, b: u64) -> u64 {
    let (mut x, mut y) = if a >= b { (a, b) } else { (b, a) };
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    a.wrapping_mul(b) / x
}

#[cfg(test)]
#[inline(always)]
pub(crate) fn lcm_u64(a: u64, b: u64) -> u64 {
    if a.is_power_of_two() && b.is_power_of_two() {
        return a.max(b);
    }
    lcm_u64_slow(a, b)
}

#[cold]
#[inline(never)]
fn align_down_rel_slow(offset: u64, sum: u64, align: u64) -> u64 {
    offset.wrapping_sub(sum % align)
}

#[inline(always)]
pub(crate) fn align_down_rel_inner(offset: u64, base_off: u64, align: u64) -> u64 {
    let sum = base_off.wrapping_add(offset);
    if align.is_power_of_two() {
        offset.wrapping_sub(sum & align.wrapping_sub(1))
    } else {
        align_down_rel_slow(offset, sum, align)
    }
}

#[cold]
#[inline(never)]
fn align_up_rel_slow(offset: u64, sum: u64, align: u64) -> u64 {
    let rem = sum % align;
    if rem == 0 {
        offset
    } else {
        let am1 = align.wrapping_sub(1);
        let adj_sum = sum.wrapping_add(am1);
        offset.wrapping_add(am1).wrapping_sub(adj_sum % align)
    }
}

#[inline(always)]
pub(crate) fn align_up_rel_inner(offset: u64, base_off: u64, align: u64) -> u64 {
    let sum = base_off.wrapping_add(offset);
    if align.is_power_of_two() {
        // Branchless: `(-sum) & (align - 1)` is `0` when aligned and `align - (sum & mask)` otherwise.
        offset.wrapping_add(sum.wrapping_neg() & align.wrapping_sub(1))
    } else {
        align_up_rel_slow(offset, sum, align)
    }
}

pub extern "win64" fn recomp_align_down_rel(offset: u64, base_off: u64, align: u64) -> u64 {
    align_down_rel_inner(offset, base_off, align)
}

pub extern "win64" fn recomp_align_up_rel(offset: u64, base_off: u64, align: u64) -> u64 {
    align_up_rel_inner(offset, base_off, align)
}

type GuardFn = unsafe extern "win64" fn(*mut u8);
type LockFn = unsafe extern "win64" fn(*mut u8);

#[cold]
#[inline(never)]
unsafe fn oom_trap(base: usize) -> ! {
    // SAFETY: mirrors the exact static-init + lock + `int3` OOM path of `+0x31e30`.
    unsafe {
        let guard = (base + OOM_GUARD_RVA) as *mut i32;
        let tls = super::sync::current_title_tls_block();
        let tls_epoch = (tls.add(4) as *const i32).read();
        if guard.read() > tls_epoch {
            let enter: GuardFn = std::mem::transmute(base + INIT_GUARD_ENTER_RVA);
            enter(guard.cast());
            if guard.read() == -1 {
                let lock = (base + OOM_LOCK_RVA) as *mut u8;
                (lock.add(0x08) as *mut u64).write(0x7f);
                (lock as *mut u64).write(0xffff_ffff_0000_0000);
                (lock.add(0x10) as *mut u32).write(0);
                (lock.add(0x1c) as *mut u32).write(0x3e8);
                let leave: GuardFn = std::mem::transmute(base + INIT_GUARD_LEAVE_RVA);
                leave(guard.cast());
            }
        }
        let lock_fn: LockFn = std::mem::transmute(base + super::sync::CRIT_SECTION_LOCK_RVA);
        lock_fn((base + OOM_LOCK_RVA) as *mut u8);
        core::arch::asm!("int3", options(noreturn));
    }
}

#[cold]
#[inline(never)]
unsafe fn alloc_lcm_bump_general(
    size: u32,
    from_top: u8,
    lcm: u64,
    base_off: u64,
    pool_base: u64,
    state_atomic: &AtomicU64,
) -> Option<u64> {
    let mut state = state_atomic.load(Relaxed);
    if from_top != 0 {
        loop {
            let lo = state as i32;
            let hi = (state >> 32) as u32;
            let cand = (hi.wrapping_sub(size) & 0xffff_ff80) as u64;
            let aligned = align_down_rel_inner(cand, base_off, lcm);
            if lo > (aligned as i32) {
                return None;
            }
            let new_state = ((lo as i64) as u64) | (aligned << 32);
            match state_atomic.compare_exchange_weak(state, new_state, Acquire, Relaxed) {
                Ok(_) => return Some((aligned as u32 as u64).wrapping_add(pool_base)),
                Err(actual) => {
                    state = actual;
                    core::hint::spin_loop();
                }
            }
        }
    } else {
        loop {
            let lo = state as u32 as u64;
            let hi = (state >> 32) as i32;
            let aligned = align_up_rel_inner(lo, base_off, lcm);
            let next_lo = (aligned as u32).wrapping_add(size) as i32;
            if next_lo > hi {
                return None;
            }
            let new_state = (state & 0xffff_ffff_0000_0000) | ((next_lo as i64) as u64);
            match state_atomic.compare_exchange_weak(state, new_state, Acquire, Relaxed) {
                Ok(_) => return Some((aligned as u32 as u64).wrapping_add(pool_base)),
                Err(actual) => {
                    state = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }
}

/// Core lock-free double-ended LCM-aligned bump allocator matching `+0x31e30`.
#[inline(always)]
unsafe fn alloc_lcm_bump_core(
    size: u32,
    from_top: u8,
    align1: u64,
    align2: u64,
    base_off: u64,
    pool_base: u64,
    state_atomic: &AtomicU64,
) -> Option<u64> {
    if !align1.is_power_of_two() || !align2.is_power_of_two() {
        // `0u64.is_power_of_two()` is `false`, so checking here adds zero
        // branches to the power-of-two hot path. `(0, 0)` would divide by
        // zero in `lcm_u64_slow`, and a single `0` would yield `lcm == 0`
        // and divide by zero in `align_*_rel_inner`. Match the TLS fast path.
        if align1 == 0 || align2 == 0 {
            return None;
        }
        let lcm = lcm_u64_slow(align1, align2);
        return unsafe { alloc_lcm_bump_general(size, from_top, lcm, base_off, pool_base, state_atomic) };
    }
    // Power-of-two fast path: hoist `mask = max(align1, align2) - 1` out of the CAS loop
    // and use branchless alignment arithmetic with `spin_loop()` on CAS contention.
    let mask = align1.max(align2).wrapping_sub(1);
    let mut state = state_atomic.load(Relaxed);

    if from_top != 0 {
        loop {
            let lo = state as i32;
            let hi = (state >> 32) as u32;
            let cand = (hi.wrapping_sub(size) & 0xffff_ff80) as u64;
            let aligned = cand.wrapping_sub(base_off.wrapping_add(cand) & mask);
            if lo > (aligned as i32) {
                return None;
            }
            let new_state = ((lo as i64) as u64) | (aligned << 32);
            match state_atomic.compare_exchange_weak(state, new_state, Acquire, Relaxed) {
                Ok(_) => return Some((aligned as u32 as u64).wrapping_add(pool_base)),
                Err(actual) => {
                    state = actual;
                    core::hint::spin_loop();
                }
            }
        }
    } else {
        loop {
            let lo = state as u32 as u64;
            let hi = (state >> 32) as i32;
            let aligned = lo.wrapping_add(base_off.wrapping_add(lo).wrapping_neg() & mask);
            let next_lo = (aligned as u32).wrapping_add(size) as i32;
            if next_lo > hi {
                return None;
            }
            let new_state = (state & 0xffff_ffff_0000_0000) | ((next_lo as i64) as u64);
            match state_atomic.compare_exchange_weak(state, new_state, Acquire, Relaxed) {
                Ok(_) => return Some((aligned as u32 as u64).wrapping_add(pool_base)),
                Err(actual) => {
                    state = actual;
                    core::hint::spin_loop();
                }
            }
        }
    }
}

/// Per-thread 16 KiB bump slab cache for `recomp_alloc_lcm_bump` (`V3-2.8`):
/// eliminates cross-core CAS cache-line ping-pong (`0.289 IPC -> >3.0 IPC`) for
/// small bottom-up power-of-two allocations (`size <= 2048`, `from_top == 0`).
///
/// Reset-safety invariant:
/// - `LCM_RESET_EPOCH` is a seqlock-style monotonic counter incremented before
///   (odd = reset in progress) and after (even = stable) every call to
///   `recomp_advance_lcm_pools` (`0x1426784B0`, the sole runtime reset site for
///   `POOL_STATE[0..6]` verified across all 95.25 MiB of `.text`).
/// - Because pools rotate across 2–3 ring buffers (`pool_base` repeats every 2–3
///   frames!), tagging every TLS slab with `epoch` makes cross-frame buffer
///   aliasing mathematically impossible!
/// - Only enabled once `recomp_advance_lcm_pools` is hooked (`LCM_TLS_SLABS_ARMED`).
const TLS_SLAB_POOLS: usize = 8;
const TLS_SLAB_BYTES: u32 = 16 * 1024;
const TLS_SLAB_MAX_ALLOC: u32 = 2048;
const TLS_SLAB_MIN_POOL_BYTES: u32 = 256 * 1024;
/// Bit 63 stays set until `arm_lcm_tls_slabs()` clears it (`Release`), merging
/// the armed gate and monotonic reset-epoch parity into one cache-line-isolated
/// `AtomicU64` load on the hot path.
const EPOCH_UNARMED: u64 = 1u64 << 63;

#[repr(align(64))]
struct AlignedAtomicU64(AtomicU64);

static LCM_RESET_EPOCH: AlignedAtomicU64 = AlignedAtomicU64(AtomicU64::new(EPOCH_UNARMED));

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct TlsBumpSlab {
    epoch: u64,
    pool_base: u64,
    sub_base: u64,
    cur: u32,
    end: u32,
}

const _: () = assert!(std::mem::size_of::<TlsBumpSlab>() == 32);

impl TlsBumpSlab {
    const EMPTY: Self = Self { epoch: u64::MAX, pool_base: 0, sub_base: 0, cur: 0, end: 0 };
}

#[repr(C, align(64))]
struct AlignedTlsSlabs([TlsBumpSlab; TLS_SLAB_POOLS]);

thread_local! {
    static LCM_TLS_SLABS: std::cell::UnsafeCell<AlignedTlsSlabs> =
        const { std::cell::UnsafeCell::new(AlignedTlsSlabs([TlsBumpSlab::EMPTY; TLS_SLAB_POOLS])) };
}

/// Arms the per-thread 16 KiB bump slab cache once `heap_events::flipping`
/// (`0x1426784B0` `frameheap_flip`, the sole runtime reset site for `POOL_STATE[0..6]`)
/// is installed and bracketing every flip with `on_frameheap_flip_begin/end`.
pub fn arm_lcm_tls_slabs() {
    LCM_RESET_EPOCH.0.fetch_and(!EPOCH_UNARMED, std::sync::atomic::Ordering::Release);
    tracing::info!(
        slab_kib = TLS_SLAB_BYTES / 1024,
        max_alloc = TLS_SLAB_MAX_ALLOC,
        "surgical recomp [alloc]: 16 KiB per-thread LCM bump slabs armed (V3-2.8)"
    );
}

/// Called immediately BEFORE `frameheap_flip` (`0x1426784B0`) rotates the 6 LCM pools.
/// `AcqRel` orders subsequent flip writes after publishing the odd in-progress epoch.
#[inline]
pub fn on_frameheap_flip_begin() {
    LCM_RESET_EPOCH.0.fetch_add(1, AcqRel);
}

/// Called immediately AFTER `frameheap_flip` (`0x1426784B0`) finishes rotating the 6 LCM pools.
/// `AcqRel` publishes all rotated `POOL_BASE`/`POOL_STATE` updates to workers loading
/// `LCM_RESET_EPOCH` with `Acquire`.
#[inline]
pub fn on_frameheap_flip_end() {
    LCM_RESET_EPOCH.0.fetch_add(1, AcqRel);
}

/// Cold 16 KiB TLS slab refill path (~1 in 100-250 small allocations), outlined so
/// `recomp_alloc_lcm_bump` never inlines `alloc_lcm_bump_core` or touches shared
/// `state_atomic` on the hot bump-hit path.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn alloc_lcm_bump_refill_slab_cold(
    slab: &mut TlsBumpSlab,
    epoch: u64,
    size: u32,
    align: u64,
    base_off: u64,
    pool_base: u64,
    sub_base: u64,
    state_atomic: &AtomicU64,
) -> Option<u64> {
    // Only touch shared `state_atomic` on slab miss/exhaustion to verify headroom
    // (`>= 256 KiB` total pool bound and at least one 16 KiB slab remaining).
    let live_state = state_atomic.load(Relaxed);
    let live_lo = live_state as u32;
    let live_hi = (live_state >> 32) as u32;
    if live_hi < TLS_SLAB_MIN_POOL_BYTES || live_hi.saturating_sub(live_lo) < TLS_SLAB_BYTES {
        return None;
    }
    // Carve a fresh 16 KiB slab from the global pool via ONE atomic CAS.
    let slab_align = align.max(64);
    if let Some(chunk_ptr) = unsafe {
        alloc_lcm_bump_core(TLS_SLAB_BYTES, 0, slab_align, slab_align, base_off, pool_base, state_atomic)
    } {
        let chunk_off = chunk_ptr.wrapping_sub(pool_base) as u32;
        if let Some(chunk_end) = chunk_off.checked_add(TLS_SLAB_BYTES)
            && LCM_RESET_EPOCH.0.load(Acquire) == epoch
        {
            slab.epoch = epoch;
            slab.pool_base = pool_base;
            slab.sub_base = sub_base;
            slab.cur = chunk_off.wrapping_add(size);
            slab.end = chunk_end;
        }
        return Some(chunk_ptr);
    }
    // Pool nearly full: fall back to exact-size allocation so we never false-OOM.
    None
}

/// Fast-path allocation from the current thread's 16 KiB bump slab.
///
/// Caller must have already verified `epoch` is armed and even
/// (`(epoch & (EPOCH_UNARMED | 1)) == 0`, loaded with `Acquire`) **before** reading
/// `pool_base` and `sub_base`. Within a single even epoch `state_atomic`'s bottom cursor
/// only moves monotonically upward and the carved `[chunk_off, slab.end)` slice is
/// exclusively owned by this thread until `frameheap_flip` advances `LCM_RESET_EPOCH`,
/// so fast-path hits never load the shared `state_atomic` cache line.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn alloc_lcm_bump_tls_fast(
    idx: usize,
    epoch: u64,
    size: u32,
    align1: u64,
    align2: u64,
    base_off: u64,
    pool_base: u64,
    sub_base: u64,
    state_atomic: &AtomicU64,
) -> Option<u64> {
    debug_assert_eq!(epoch & 1, 0);
    let non_pow2 = (align1 & align1.wrapping_sub(1)) | (align2 & align2.wrapping_sub(1));
    let align = align1.max(align2);
    if idx >= TLS_SLAB_POOLS
        || size > TLS_SLAB_MAX_ALLOC
        || non_pow2 != 0
        || align1 == 0
        || align2 == 0
        || align > (TLS_SLAB_BYTES as u64 / 4)
    {
        return None;
    }
    let mask = (align - 1) as u32;
    let base_off32 = base_off as u32;
    // SAFETY: `LCM_TLS_SLABS` is `const`-initialized with no destructor and never
    // escapes or recurses inside `alloc_lcm_bump_tls_fast`.
    let slab = unsafe { &mut (*LCM_TLS_SLABS.with(std::cell::UnsafeCell::get)).0[idx] };
    // Every stored even-epoch slab has `slab.end >= TLS_SLAB_BYTES > 0` (`EMPTY` has odd `u64::MAX`).
    if ((slab.epoch ^ epoch) | (slab.pool_base ^ pool_base) | (slab.sub_base ^ sub_base)) == 0 {
        let cur = u64::from(slab.cur);
        let bump = u64::from(base_off32.wrapping_add(slab.cur).wrapping_neg() & mask);
        let aligned = cur + bump;
        let next = aligned + u64::from(size);
        if next <= u64::from(slab.end) {
            slab.cur = next as u32;
            return Some(pool_base.wrapping_add(aligned));
        }
    }
    unsafe {
        alloc_lcm_bump_refill_slab_cold(slab, epoch, size, align, base_off, pool_base, sub_base, state_atomic)
    }
}

/// Outlined fallback for top-down, large (`> 2 KiB`), non-power-of-two, unarmed,
/// mid-flip, or nearly-full pool allocations so `recomp_alloc_lcm_bump` stays a
/// compact leaf on TLS slab hits.
#[cold]
#[inline(never)]
unsafe fn alloc_lcm_bump_slow_cold(
    base: usize,
    sz: u32,
    from_top: u8,
    type_idx: u32,
    align2: u64,
    idx: usize,
) -> u64 {
    unsafe {
        let align1 = *((base + TYPE_ALIGN_TABLE_RVA) as *const u64).add(type_idx as usize);
        let bias = *((base + POOL_BIAS_RVA) as *const u32).add(idx) as u64;
        let pool_base = *((base + POOL_BASE_RVA) as *const u64).add(idx);
        let sub_base = *((base + POOL_SUB_BASE_RVA) as *const u64).add(idx * 3);
        let base_off = bias.wrapping_add(pool_base).wrapping_sub(sub_base);
        let state_atomic = &*((base + POOL_STATE_RVA) as *const AtomicU64).add(idx);
        match alloc_lcm_bump_core(sz, from_top, align1, align2, base_off, pool_base, state_atomic) {
            Some(ptr) => ptr,
            None => oom_trap(base),
        }
    }
}

pub extern "win64" fn recomp_alloc_lcm_bump(
    size: u64,
    from_top: u8,
    type_idx: u32,
    align2: u64,
    pool_idx: u32,
) -> u64 {
    let base = IMAGE_BASE.load(Relaxed);
    let idx = pool_idx as usize;
    let sz = size as u32;
    // SAFETY: table/pool addresses verified against `+0x31e30` disassembly.
    unsafe {
        if from_top == 0 && idx < TLS_SLAB_POOLS && sz <= TLS_SLAB_MAX_ALLOC {
            // Single `Acquire` load checks both armed bit and even epoch parity BEFORE
            // reading `pool_base`/`sub_base` so any observed flip happens-before those reads.
            let epoch = LCM_RESET_EPOCH.0.load(Acquire);
            if (epoch & (EPOCH_UNARMED | 1)) == 0 {
                let align1 = *((base + TYPE_ALIGN_TABLE_RVA) as *const u64).add(type_idx as usize);
                let bias = *((base + POOL_BIAS_RVA) as *const u32).add(idx) as u64;
                let pool_base = *((base + POOL_BASE_RVA) as *const u64).add(idx);
                let sub_base = *((base + POOL_SUB_BASE_RVA) as *const u64).add(idx * 3);
                let base_off = bias.wrapping_add(pool_base).wrapping_sub(sub_base);
                let state_atomic = &*((base + POOL_STATE_RVA) as *const AtomicU64).add(idx);
                if let Some(ptr) = alloc_lcm_bump_tls_fast(
                    idx,
                    epoch,
                    sz,
                    align1,
                    align2,
                    base_off,
                    pool_base,
                    sub_base,
                    state_atomic,
                ) {
                    return ptr;
                }
            }
        }
        alloc_lcm_bump_slow_cold(base, sz, from_top, type_idx, align2, idx)
    }
}

/// Replacement for `MEM_FlushCpuCacheRangeClwb` (`+0x4e4b670`, 33 xrefs):
/// pure Xbox UMA `CLWB` loop that evicts CPU-written GPU buffers (4 LCM pools,
/// GPU culling params, indirect mesh draw batches) from L1/L2 right before
/// `victory-gpu` copies them on PC. Coherent PC RAM + D3D12 barriers make it a
/// no-op.
pub extern "win64" fn recomp_flush_cpu_cache_clwb(_ptr: *const u8, _len: usize) {}

/// Replacement for `GFX_FlushVideoDecoderPlanesClwb` (`+0x532f140`, 2 xrefs):
/// pure Xbox UMA `CLWB` loops over decoded video planes -> no-op on PC.
pub extern "win64" fn recomp_flush_video_planes_clwb(_decoder: *const u8) {}

/// Replacement for `GFX_FillBufferNonTemporal0xFF` (`+0x4f181e0`): replaces
/// cache-evicting `VMOVNTDQ` stores + `SFENCE` with cached `write_bytes` over
/// the exact `floor(len / 16) * 16` byte range.
pub extern "win64" fn recomp_fill_buffer_nt_0xff(dst: *mut u8, len: u32) {
    let bytes = (len as usize) & !15usize;
    if bytes != 0 {
        // SAFETY: verified against `+0x4f181e0` (`len < 16` -> return; else `len & !15` bytes).
        unsafe { std::ptr::write_bytes(dst, 0xff, bytes) };
    }
}

/// Replacement for `AUDIO_ZeroBuffer1024NonTemporal` (`+0x4d9f6c0`, 13 xrefs):
/// replaces 32 cache-evicting `VMOVNTPS` stores + `SFENCE` with cached zeroing.
pub extern "win64" fn recomp_zero_buffer_1024_nt(dst: *mut u8) {
    // SAFETY: verified against `+0x4d9f6c0` (writes 32 * 32 = 1024 bytes).
    unsafe { std::ptr::write_bytes(dst, 0, 1024) };
}

type TlsInitHelperFn = unsafe extern "win64" fn();

#[inline(always)]
unsafe fn title_tls_allocator_slot(base: usize) -> *mut usize {
    // SAFETY: `victory_loader::tls::redirect` sets the title's `_tls_index` to
    // 0 and rewrites `mov reg, gs:[0x58]` to yield `&tls_array[image_tls_index()]`,
    // so both `[tls_array[_tls_index] + 8]` and `[tls_array[0] + 0x13a8]`
    // access the title's own TLS block (`current_title_tls_block()`).
    unsafe {
        let tls = super::sync::current_title_tls_block();
        if tls.add(8).read() == 0 {
            let init_fn: TlsInitHelperFn = std::mem::transmute(base + TLS_INIT_HELPER_RVA);
            init_fn();
        }
        tls.add(TLS_ALLOCATOR_OFFSET) as *mut usize
    }
}

/// Replacement for `MEM_SetTlsAllocator` (`+0x4fd9d80`, 2,268 xrefs).
pub extern "win64" fn recomp_set_tls_allocator(alloc: usize) {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4fd9d80`.
    unsafe {
        title_tls_allocator_slot(base).write(alloc);
    }
}

/// Replacement for `MEM_PushScopedTlsAllocator` (`+0x4fd9dd0`, 1,066 xrefs).
pub extern "win64" fn recomp_push_scoped_tls_allocator(out_prev: *mut usize, new_alloc: usize) -> *mut usize {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified against `+0x4fd9dd0` (returns `out_prev` in `RAX`).
    unsafe {
        let slot = title_tls_allocator_slot(base);
        out_prev.write(slot.read());
        slot.write(new_alloc);
        out_prev
    }
}

pub(crate) const ALLOC_ENGINE_ALIGNED_PROLOGUE: &[u8] = &[
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd6,
    0x8b, 0x05, 0x0a, 0x51,
];

pub(crate) const FREE_ENGINE_BLOCK_DIRECT_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x85, 0xc9, 0x0f, 0x84,
    0x35, 0x01, 0x00, 0x00,
];

/// Stops at 13 bytes right before `mov r8, gs:[0x58]` so `tls::same_code`
/// matches both before and after `victory_loader::tls::redirect`.
pub(crate) const PUSH_SCOPED_MEM_TYPE_HEAP_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x8b, 0x05, 0xef, 0xf1, 0xe3,
    0x01,
];

pub(crate) const PUSH_DEFAULT_HEAP_TLS_SCOPE_PROLOGUE: &[u8] = &[
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0xe8, 0x13, 0x01, 0x00,
    0x00, 0x8b, 0x05, 0xf9,
];

/// Includes the complete 9-byte `mov rax, gs:[0x58]` at bytes 5..14 so
/// `tls::same_code` accepts it both before and after `tls::redirect`.
pub(crate) const POP_DEFAULT_HEAP_TLS_SCOPE_PROLOGUE: &[u8] = &[
    0x56, 0x48, 0x83, 0xec, 0x20, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x58, 0x00,
    0x00, 0x00, 0x48, 0x8b,
];

type EngineAllocDispatchFn = unsafe extern "win64" fn(usize, usize, usize) -> usize;
type EngineFreeDispatchFn = unsafe extern "win64" fn(usize, usize);
type AllocOwnsBlockFn = unsafe extern "win64" fn(usize, usize) -> u8;
type AllocIterFn = unsafe extern "win64" fn(*mut [usize; 2]);

/// Replacement for `MEM_AllocEngineAligned` (`+0x0003a10`, 1,895 xrefs).
pub extern "win64" fn recomp_alloc_engine_aligned(size: usize, align: usize) -> usize {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0003a10`.
    unsafe {
        let slot = title_tls_allocator_slot(base);
        let mut alloc = slot.read();
        if alloc == 0 {
            alloc = ((base + DEFAULT_HEAP_TABLE_RVA) as *const usize).read();
            slot.write(alloc);
        }
        let dispatch: EngineAllocDispatchFn = std::mem::transmute(base + ENGINE_ALLOC_DISPATCH_RVA);
        dispatch(alloc, size, align)
    }
}

/// Replacement for `MEM_FreeEngineBlockDirect` (`+0x0003ab0`, 1,813 xrefs).
pub extern "win64" fn recomp_free_engine_block_direct(ptr: usize) {
    if ptr == 0 {
        return;
    }
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x0003ab0`.
    unsafe {
        let slot = title_tls_allocator_slot(base);
        let mut alloc = slot.read();
        if alloc == 0 {
            alloc = ((base + DEFAULT_HEAP_TABLE_RVA) as *const usize).read();
            slot.write(alloc);
        }
        let vtable = (alloc as *const *const usize).read();
        let owns: AllocOwnsBlockFn = std::mem::transmute(vtable.add(0xc8 / 8).read());
        let free_fn: EngineFreeDispatchFn = std::mem::transmute(base + ENGINE_FREE_DISPATCH_RVA);
        if owns(alloc, ptr) != 0 {
            free_fn(alloc, ptr);
            return;
        }
        let s0 = ((base + STATIC_POOL0_BASE_RVA) as *const usize).read();
        let len = ((base + STATIC_POOL_LEN_RVA) as *const usize).read();
        if ptr >= s0 && ptr < s0.wrapping_add(len) {
            return;
        }
        let s1 = ((base + STATIC_POOL1_BASE_RVA) as *const usize).read();
        if ptr >= s1 && ptr < s1.wrapping_add(len) {
            return;
        }
        let iter_begin: AllocIterFn = std::mem::transmute(base + ALLOC_LIST_ITER_BEGIN_RVA);
        let iter_end: AllocIterFn = std::mem::transmute(base + ALLOC_LIST_ITER_END_RVA);
        let mut iter = [0usize; 2];
        iter_begin(&mut iter);
        while iter[0] != 0 {
            let cur = iter[0];
            let vt = (cur as *const *const usize).read();
            let cur_owns: AllocOwnsBlockFn = std::mem::transmute(vt.add(0xc8 / 8).read());
            if cur_owns(cur, ptr) != 0 {
                iter_end(&mut iter);
                free_fn(cur, ptr);
                return;
            }
            if cur == iter[1] {
                iter[0] = 0;
                break;
            }
            iter[0] = ((cur + 8) as *const usize).read();
        }
        iter_end(&mut iter);
        #[cfg(target_arch = "x86_64")]
        std::arch::asm!("int3", options(nostack, nomem));
    }
}

/// Replacement for `MEM_PushScopedMemTypeHeap` (`+0x4fc9930`, 1,204 xrefs).
pub extern "win64" fn recomp_push_scoped_mem_type_heap(out_prev: *mut usize, mem_type: u32) -> *mut usize {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4fc9930` + `+0x4fc99c0`.
    unsafe {
        let slot = title_tls_allocator_slot(base);
        out_prev.write(slot.read());
        let heap = ((base + DEFAULT_HEAP_TABLE_RVA + 8 + ((mem_type as u8) as usize) * 8) as *const usize).read();
        slot.write(heap);
        out_prev
    }
}

/// Replacement for `MEM_PushDefaultHeapTlsScope` (`+0x4ec6720`, 814 xrefs).
pub extern "win64" fn recomp_push_default_heap_tls_scope() {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4ec6720` + `+0x4ec6840` + `+0x4fc99c0`.
    unsafe {
        let tls = super::sync::current_title_tls_block();
        let cnt = tls.add(TLS_HEAP_SCOPE_COUNT_OFFSET) as *mut u32;
        cnt.write(cnt.read().wrapping_add(1));
        if tls.add(8).read() == 0 {
            let init_fn: TlsInitHelperFn = std::mem::transmute(base + TLS_INIT_HELPER_RVA);
            init_fn();
        }
        let slot = tls.add(TLS_ALLOCATOR_OFFSET) as *mut usize;
        let mut prev = slot.read();
        if prev == 0 {
            prev = ((base + DEFAULT_HEAP_TABLE_RVA) as *const usize).read();
            slot.write(prev);
        }
        let default_heap = ((base + DEFAULT_HEAP_TABLE_RVA + 8) as *const usize).read();
        slot.write(default_heap);
        let depth_ptr = tls.add(TLS_HEAP_SCOPE_DEPTH_OFFSET) as *mut u32;
        let depth = depth_ptr.read();
        (tls.add(TLS_HEAP_SCOPE_STACK_OFFSET) as *mut usize).add(depth as usize).write(prev);
        depth_ptr.write(depth.wrapping_add(1));
    }
}

/// Replacement for `MEM_PopDefaultHeapTlsScope` (`+0x4ec6670`, 809 xrefs).
pub extern "win64" fn recomp_pop_default_heap_tls_scope() {
    let base = IMAGE_BASE.load(Relaxed);
    // SAFETY: verified instruction-by-instruction against `+0x4ec6670` + `+0x4ec66d0`.
    unsafe {
        let tls = super::sync::current_title_tls_block();
        let depth_ptr = tls.add(TLS_HEAP_SCOPE_DEPTH_OFFSET) as *mut u32;
        let depth = depth_ptr.read().wrapping_sub(1);
        depth_ptr.write(depth);
        let saved = (tls.add(TLS_HEAP_SCOPE_STACK_OFFSET) as *const usize).add(depth as usize).read();
        if tls.add(8).read() == 0 {
            let init_fn: TlsInitHelperFn = std::mem::transmute(base + TLS_INIT_HELPER_RVA);
            init_fn();
        }
        (tls.add(TLS_ALLOCATOR_OFFSET) as *mut usize).write(saved);
        let cnt = tls.add(TLS_HEAP_SCOPE_COUNT_OFFSET) as *mut u32;
        cnt.write(cnt.read().wrapping_sub(1));
    }
}

/// Initializes image-base global so cross-module callers (e.g. `stream_gc`)
/// work even when `VICTORY_RECOMP_ALLOC=0`.
#[cfg(windows)]
pub(crate) fn init_base(base: usize) {
    IMAGE_BASE.store(base, Relaxed);
}

#[cfg(windows)]
pub(crate) unsafe fn apply(base: usize, size: usize, pool: &mut super::DetourPool) -> usize {
    init_base(base);

    let targets = [
        FunctionTarget {
            name: "vic_AllocLcmBump",
            offset: ALLOC_LCM_BUMP_RVA,
            prologue: ALLOC_LCM_BUMP_PROLOGUE,
            replacement: recomp_alloc_lcm_bump as *const () as usize,
        },
        FunctionTarget {
            name: "vic_AlignDownRel",
            offset: ALIGN_DOWN_REL_RVA,
            prologue: ALIGN_DOWN_REL_PROLOGUE,
            replacement: recomp_align_down_rel as *const () as usize,
        },
        FunctionTarget {
            name: "vic_AlignUpRel",
            offset: ALIGN_UP_REL_RVA,
            prologue: ALIGN_UP_REL_PROLOGUE,
            replacement: recomp_align_up_rel as *const () as usize,
        },
        // NOTE: `MEM_FlushCpuCacheRangeClwb` (`+0x4e4b670`) and
        // `GFX_FlushVideoDecoderPlanesClwb` (`+0x532f140`) are already detoured
        // (and CLWB-elided) in `apps/larp/src/heap_events.rs` and `hooks.rs`.
        FunctionTarget {
            name: "GFX_FillBufferNonTemporal0xFF",
            offset: FILL_BUFFER_NT_0XFF_RVA,
            prologue: FILL_BUFFER_NT_0XFF_PROLOGUE,
            replacement: recomp_fill_buffer_nt_0xff as *const () as usize,
        },
        FunctionTarget {
            name: "AUDIO_ZeroBuffer1024NonTemporal",
            offset: ZERO_BUFFER_1024_NT_RVA,
            prologue: ZERO_BUFFER_1024_NT_PROLOGUE,
            replacement: recomp_zero_buffer_1024_nt as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_SetTlsAllocator",
            offset: SET_TLS_ALLOCATOR_RVA,
            prologue: SET_TLS_ALLOCATOR_PROLOGUE,
            replacement: recomp_set_tls_allocator as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_PushScopedTlsAllocator",
            offset: PUSH_SCOPED_TLS_ALLOC_RVA,
            prologue: PUSH_SCOPED_TLS_ALLOC_PROLOGUE,
            replacement: recomp_push_scoped_tls_allocator as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_AllocEngineAligned",
            offset: ALLOC_ENGINE_ALIGNED_RVA,
            prologue: ALLOC_ENGINE_ALIGNED_PROLOGUE,
            replacement: recomp_alloc_engine_aligned as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_FreeEngineBlockDirect",
            offset: FREE_ENGINE_BLOCK_DIRECT_RVA,
            prologue: FREE_ENGINE_BLOCK_DIRECT_PROLOGUE,
            replacement: recomp_free_engine_block_direct as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_PushScopedMemTypeHeap",
            offset: PUSH_SCOPED_MEM_TYPE_HEAP_RVA,
            prologue: PUSH_SCOPED_MEM_TYPE_HEAP_PROLOGUE,
            replacement: recomp_push_scoped_mem_type_heap as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_PushDefaultHeapTlsScope",
            offset: PUSH_DEFAULT_HEAP_TLS_SCOPE_RVA,
            prologue: PUSH_DEFAULT_HEAP_TLS_SCOPE_PROLOGUE,
            replacement: recomp_push_default_heap_tls_scope as *const () as usize,
        },
        FunctionTarget {
            name: "MEM_PopDefaultHeapTlsScope",
            offset: POP_DEFAULT_HEAP_TLS_SCOPE_RVA,
            prologue: POP_DEFAULT_HEAP_TLS_SCOPE_PROLOGUE,
            replacement: recomp_pop_default_heap_tls_scope as *const () as usize,
        },
    ];

    let mut replaced = 0usize;
    for t in &targets {
        let status = unsafe { super::install_detour(base, size, pool, t) };
        match status {
            RecompStatus::Done => {
                replaced += 1;
                tracing::info!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [alloc]: replaced"
                );
            }
            RecompStatus::Differs => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    "surgical recomp [alloc]: prologue differs, skipped"
                );
            }
            RecompStatus::Failed(why) => {
                tracing::warn!(
                    func = t.name,
                    offset = format_args!("{:#x}", t.offset),
                    why,
                    "surgical recomp [alloc]: detour install failed"
                );
            }
        }
    }
    replaced
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lcm_and_relative_align_match_reference_for_pow2_and_non_pow2() {
        for a in [1u64, 4, 16, 64, 128, 256, 3, 12, 24] {
            for b in [1u64, 8, 16, 64, 256, 5, 12, 18] {
                let got = lcm_u64(a, b);
                // Reference Euclid GCD
                let (mut x, mut y) = (a, b);
                while y != 0 {
                    let r = x % y;
                    x = y;
                    y = r;
                }
                assert_eq!(got, (a * b) / x, "lcm({a}, {b})");
            }
        }

        for align in [1u64, 16, 64, 128, 256, 12, 48] {
            for base_off in [0u64, 7, 16, 64, 100] {
                for off in [0u64, 1, 15, 16, 63, 64, 127, 255, 300] {
                    // Compare bit-for-bit against exact original asm formulas.
                    let sum = base_off.wrapping_add(off);
                    let ref_down = off.wrapping_sub(sum % align);
                    let down = align_down_rel_inner(off, base_off, align);
                    assert_eq!(down, ref_down, "down({off}, {base_off}, {align})");

                    let ref_up = if sum % align == 0 {
                        off
                    } else {
                        let am1 = align - 1;
                        off.wrapping_add(am1).wrapping_sub(sum.wrapping_add(am1) % align)
                    };
                    let up = align_up_rel_inner(off, base_off, align);
                    assert_eq!(up, ref_up, "up({off}, {base_off}, {align})");
                }
            }
        }
    }

    #[test]
    fn zero_alignment_is_rejected_not_a_division_by_zero() {
        let state = AtomicU64::new(0x1000u64 << 32);
        let pool_base = 0x1_0000_0000u64;
        for (align1, align2) in [(0u64, 16u64), (16, 0), (0, 0), (3, 0), (0, 3)] {
            assert_eq!(
                unsafe { alloc_lcm_bump_core(0x30, 0, align1, align2, 0, pool_base, &state) },
                None,
                "align1={align1} align2={align2} (bottom)"
            );
            assert_eq!(
                unsafe { alloc_lcm_bump_core(0x30, 1, align1, align2, 0, pool_base, &state) },
                None,
                "align1={align1} align2={align2} (top)"
            );
        }
        // State untouched by rejected calls.
        assert_eq!(state.load(Relaxed), 0x1000u64 << 32);
    }

    #[test]
    fn double_ended_bump_alloc_matches_top_and_bottom_semantics() {
        let state = AtomicU64::new(0x1000u64 << 32);
        let pool_base = 0x1_0000_0000u64;

        // Bottom allocation: size=0x30, align1=16, align2=64 -> lcm=64 -> offset 0, lo becomes 0x30.
        let p0 = unsafe { alloc_lcm_bump_core(0x30, 0, 16, 64, 0, pool_base, &state) };
        assert_eq!(p0, Some(pool_base));
        assert_eq!(state.load(Relaxed) as u32, 0x30);

        // Next bottom allocation: size=0x10, align1=64, align2=32 -> aligns 0x30 up to 0x40, lo becomes 0x50.
        let p1 = unsafe { alloc_lcm_bump_core(0x10, 0, 64, 32, 0, pool_base, &state) };
        assert_eq!(p1, Some(pool_base + 0x40));
        assert_eq!(state.load(Relaxed) as u32, 0x50);

        // Top allocation: size=0x90, align1=128, align2=256 -> (0x1000 - 0x90) & !0x7f = 0xf00, aligned down to 256 = 0xf00.
        let p2 = unsafe { alloc_lcm_bump_core(0x90, 1, 128, 256, 0, pool_base, &state) };
        assert_eq!(p2, Some(pool_base + 0xf00));
        assert_eq!((state.load(Relaxed) >> 32) as u32, 0xf00);

        // Overflow returns None.
        let oom = unsafe { alloc_lcm_bump_core(0x1000, 0, 16, 16, 0, pool_base, &state) };
        assert_eq!(oom, None);
    }

    #[test]
    fn cached_fill_0xff_and_zero_1024_match_exact_byte_counts() {
        let mut buf = [0x55u8; 64];
        recomp_fill_buffer_nt_0xff(buf.as_mut_ptr(), 15);
        assert!(buf.iter().all(|&b| b == 0x55), "len < 16 must leave buffer untouched");
        recomp_fill_buffer_nt_0xff(buf.as_mut_ptr(), 47);
        assert!(buf[..32].iter().all(|&b| b == 0xff));
        assert!(buf[32..].iter().all(|&b| b == 0x55));

        let mut audio = [0xaau8; 1040];
        recomp_zero_buffer_1024_nt(audio.as_mut_ptr());
        assert!(audio[..1024].iter().all(|&b| b == 0));
        assert!(audio[1024..].iter().all(|&b| b == 0xaa));
    }

    #[test]
    fn tls_slab_fast_path_skips_state_load_and_invalidates_on_flip() {
        let pool_base = 0x2_0000_0000u64;
        let sub_base = 0x2_0000_0000u64;
        let state = AtomicU64::new(u64::from(512 * 1024u32) << 32);
        let epoch0 = LCM_RESET_EPOCH.0.load(Acquire);
        assert_eq!(epoch0 & 1, 0);

        // First call carves one 16 KiB slab.
        let p0 = unsafe { alloc_lcm_bump_tls_fast(7, epoch0, 0x40, 16, 16, 0, pool_base, sub_base, &state) };
        assert_eq!(p0, Some(pool_base));
        assert_eq!(state.load(Relaxed) as u32, TLS_SLAB_BYTES);

        // Reset `state` without advancing `LCM_RESET_EPOCH` to prove hits skip `state_atomic`.
        state.store(0, Relaxed);
        let p1 = unsafe { alloc_lcm_bump_tls_fast(7, epoch0, 0x20, 32, 16, 0, pool_base, sub_base, &state) };
        assert_eq!(p1, Some(pool_base + 0x40));

        // Non-power-of-two / oversized / out-of-range alignments cleanly return `None`.
        assert_eq!(unsafe { alloc_lcm_bump_tls_fast(7, epoch0, 0x20, 24, 16, 0, pool_base, sub_base, &state) }, None);
        assert_eq!(unsafe { alloc_lcm_bump_tls_fast(7, epoch0, TLS_SLAB_MAX_ALLOC + 1, 16, 16, 0, pool_base, sub_base, &state) }, None);
        assert_eq!(unsafe { alloc_lcm_bump_tls_fast(TLS_SLAB_POOLS, epoch0, 0x20, 16, 16, 0, pool_base, sub_base, &state) }, None);

        // Flip begin publishes odd epoch; flip end publishes a new even epoch.
        on_frameheap_flip_begin();
        assert_eq!(LCM_RESET_EPOCH.0.load(Acquire), epoch0 + 1);
        state.store(u64::from(512 * 1024u32) << 32, Relaxed);
        on_frameheap_flip_end();
        let epoch1 = LCM_RESET_EPOCH.0.load(Acquire);
        assert_eq!(epoch1, epoch0 + 2);

        // Even with identical `pool_base`/`sub_base`, the new epoch invalidates the old slab.
        let p2 = unsafe { alloc_lcm_bump_tls_fast(7, epoch1, 0x40, 16, 16, 0, pool_base, sub_base, &state) };
        assert_eq!(p2, Some(pool_base));
        assert_eq!(state.load(Relaxed) as u32, TLS_SLAB_BYTES);

        // Arming clears bit 63 while preserving even parity.
        arm_lcm_tls_slabs();
        let armed = LCM_RESET_EPOCH.0.load(Acquire);
        assert_eq!(armed & (EPOCH_UNARMED | 1), 0);
    }
}
