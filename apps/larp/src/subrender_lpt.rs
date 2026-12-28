//! LarpCeption Waves 1–7 RAGE 9 subrender phase splitting, dynamic ready-aware
//! pop promotion, and critical-path priority boosting (`15-larpception`,
//! GPL-3.0-or-later), cleanly integrated with ButterCream's `subrender.rs` and
//! `subrender_order.rs` (`REACH = 60` + `MOST_RESERVE = 1<<20`).
//!
//! Features (all default ON on the byte-verified retail build):
//! - `LARP_LIGHTING_SPLIT` + `LARP_LIGHTING_SPLIT_3WAY` + `LARP_LIGHTING_SPLIT_4WAY`:
//!   Splits `phase=1` (`0x15b4aa0`/`0x15b4ab0`) into 4 parallel sub-phases
//!   (`A1`, `A2`, `B`, `C`) at verified RT-depth=0, crossing-branches=0 boundaries
//!   so RAGE 9 allocates adjacent GPU command lists in exact submission order.
//! - `LARP_P11_SPLIT`: Splits `phase=11` (`0x1258ad0`/`0x1258ae0`) at Marker `0x6d`.
//! - `LARP_RT_PHASE_BOOST` + `LARP_LIGHTING_BOOST`: Runs RT BVH (`phase=78`) and
//!   critical lighting parts at `TIME_CRITICAL` priority while deferring sync
//!   fallback heap sweeps (`set_defer_heap_pass(true)`).
//! - `LARP_LPT_DYNAMIC_POP`: Hooks worker pop-lock (`0x43c42ac`) to promote
//!   newly-ready heavy phases (`>= 3 ms` EMA, e.g. `phase=78` RT BVH) immediately
//!   while reserving `>= 2` workers for FIFO and enforcing `REACH = 60`.

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use larp_loader::larp_titledb::rvadb::{self, resolve_rva};

/// Dynamic Win32 `WaitOnAddress` / `WakeByAddressAll` loader (`api-ms-win-core-synch-l1-2-0.dll`)
/// so split-phase synchronization is 100% lock-free (no `Mutex` / `Condvar`).
struct SynchApi {
    wait: Option<unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32>,
    wake_all: Option<unsafe extern "system" fn(*const c_void)>,
}

fn synch_api() -> &'static SynchApi {
    static API: OnceLock<SynchApi> = OnceLock::new();
    API.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetModuleHandleA, GetProcAddress, LoadLibraryA,
        };
        // SAFETY: standard Windows API-set DLL resolution.
        unsafe {
            let dll = c"api-ms-win-core-synch-l1-2-0.dll".as_ptr().cast::<u8>();
            let mut h = GetModuleHandleA(dll);
            if h.is_null() {
                h = LoadLibraryA(dll);
            }
            if h.is_null() {
                return SynchApi { wait: None, wake_all: None };
            }
            let wait = GetProcAddress(h, c"WaitOnAddress".as_ptr().cast::<u8>()).map(|f| {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32,
                >(f)
            });
            let wake_all =
                GetProcAddress(h, c"WakeByAddressAll".as_ptr().cast::<u8>()).map(|f| {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        unsafe extern "system" fn(*const c_void),
                    >(f)
                });
            SynchApi { wait, wake_all }
        }
    })
}

#[inline]
fn wait_on_address_u64(addr: &AtomicU64, expected: u64, timeout_ms: u32) {
    if let Some(wait_fn) = synch_api().wait {
        // SAFETY: `addr` and `expected` are aligned 8-byte values live for the call.
        unsafe {
            let _ = wait_fn(
                (addr as *const AtomicU64).cast::<c_void>(),
                (&expected as *const u64).cast::<c_void>(),
                std::mem::size_of::<u64>(),
                timeout_ms,
            );
        }
    } else {
        // SAFETY: fallback yield when `WaitOnAddress` is unavailable.
        unsafe { windows_sys::Win32::System::Threading::SwitchToThread() };
    }
}

#[inline]
fn wake_all_u64(addr: &AtomicU64) {
    if let Some(wake_fn) = synch_api().wake_all {
        // SAFETY: `addr` is a valid live `AtomicU64` address.
        unsafe { wake_fn((addr as *const AtomicU64).cast::<c_void>()) };
    }
}

/// Lock-free epoch-stamped binary readiness gate backed by 64-PAUSE spin +
/// Win32 `WaitOnAddress` / `WakeByAddressAll` (zero `Mutex` / `Condvar`).
#[repr(align(64))]
struct ReadyGate {
    /// `(epoch << 1) | ready_bit`.
    state: AtomicU64,
    waiters: AtomicU32,
}

impl ReadyGate {
    const fn new_ready() -> Self {
        Self {
            state: AtomicU64::new(1),
            waiters: AtomicU32::new(0),
        }
    }

    #[inline]
    fn reset(&self, already_ready: bool) {
        let cur = self.state.load(Ordering::Relaxed);
        let next_epoch = (cur >> 1).wrapping_add(1);
        let next = (next_epoch << 1) | u64::from(already_ready);
        self.state.store(next, Ordering::Release);
        if already_ready && self.waiters.load(Ordering::Acquire) != 0 {
            wake_all_u64(&self.state);
        }
    }

    #[inline(always)]
    fn is_ready(&self) -> bool {
        (self.state.load(Ordering::Acquire) & 1) != 0
    }

    #[inline]
    fn signal(&self) {
        let prev = self.state.fetch_or(1, Ordering::AcqRel);
        if (prev & 1) == 0 && self.waiters.load(Ordering::Acquire) != 0 {
            wake_all_u64(&self.state);
        }
    }

    #[inline]
    fn wait_timed(&self) -> u64 {
        let mut cur = self.state.load(Ordering::Acquire);
        if (cur & 1) != 0 {
            return 0;
        }
        let start = light_prof_now_us();
        let my_epoch = cur >> 1;
        for _ in 0..64 {
            core::hint::spin_loop();
            cur = self.state.load(Ordering::Acquire);
            if (cur & 1) != 0 || (cur >> 1) != my_epoch {
                return light_prof_now_us().saturating_sub(start);
            }
        }
        self.waiters.fetch_add(1, Ordering::AcqRel);
        loop {
            cur = self.state.load(Ordering::Acquire);
            if (cur & 1) != 0 || (cur >> 1) != my_epoch {
                break;
            }
            wait_on_address_u64(&self.state, cur, 5);
        }
        self.waiters.fetch_sub(1, Ordering::Release);
        light_prof_now_us().saturating_sub(start)
    }

    #[cfg(test)]
    #[inline]
    fn wait(&self) {
        let _ = self.wait_timed();
    }
}

/// Lock-free 4-flag epoch-stamped barrier for 4-way Lighting split (`A1/A2/B/C`).
#[repr(align(64))]
struct LightSync {
    /// `(epoch << 8) | flags`.
    state: AtomicU64,
    waiters: AtomicU32,
}

const LIGHT_BIT_PAST_46: u64 = 1 << 0;
const LIGHT_BIT_PAST_47: u64 = 1 << 1;
const LIGHT_BIT_PART_A: u64 = 1 << 2;
const LIGHT_BIT_PART_B: u64 = 1 << 3;
/// Part A1 reached `0x015B_5120` right after its final `UnlockRT` (`0x015B_5117`),
/// releasing Part A2 when `LARP_LIGHTING_A1_SYNC` is active (`W12A-22a`, `54-opex 56fe0a7`).
const LIGHT_BIT_A1_READY: u64 = 1 << 4;
const LIGHT_BITS_ALL: u64 =
    LIGHT_BIT_PAST_46 | LIGHT_BIT_PAST_47 | LIGHT_BIT_PART_A | LIGHT_BIT_PART_B | LIGHT_BIT_A1_READY;

impl LightSync {
    const fn new_ready() -> Self {
        Self {
            state: AtomicU64::new(LIGHT_BITS_ALL),
            waiters: AtomicU32::new(0),
        }
    }

    #[inline]
    fn reset(&self, wait_for_a1: bool) -> u64 {
        let cur = self.state.load(Ordering::Relaxed);
        let next_epoch = (cur >> 8).wrapping_add(1);
        let initial_bits = if wait_for_a1 { 0 } else { LIGHT_BIT_A1_READY };
        self.state.store((next_epoch << 8) | initial_bits, Ordering::Release);
        next_epoch
    }

    #[inline(always)]
    fn epoch(&self) -> u64 {
        self.state.load(Ordering::Acquire) >> 8
    }

    #[inline(always)]
    fn has_bits(&self, bits: u64) -> bool {
        (self.state.load(Ordering::Acquire) & bits) == bits
    }

    #[inline]
    fn signal(&self, bits: u64) {
        let prev = self.state.fetch_or(bits, Ordering::SeqCst);
        if (prev & bits) != bits {
            if self.waiters.load(Ordering::Acquire) != 0 {
                wake_all_u64(&self.state);
            }
            crate::subrender_order::wake_lf_ring_waiters();
        }
    }

    #[inline]
    fn wait(&self, my_epoch: u64, req_bits: u64) {
        let mut cur = self.state.load(Ordering::Acquire);
        if (cur >> 8) != my_epoch || (cur & req_bits) == req_bits {
            return;
        }
        for _ in 0..64 {
            core::hint::spin_loop();
            cur = self.state.load(Ordering::Acquire);
            if (cur >> 8) != my_epoch || (cur & req_bits) == req_bits {
                return;
            }
        }
        self.waiters.fetch_add(1, Ordering::AcqRel);
        loop {
            cur = self.state.load(Ordering::Acquire);
            if (cur >> 8) != my_epoch || (cur & req_bits) == req_bits {
                break;
            }
            wait_on_address_u64(&self.state, cur, 5);
        }
        self.waiters.fetch_sub(1, Ordering::Release);
    }
}

const RING: usize = 0x09C3_BA30;
const RING_LEN: usize = 128;
const TAKEN: usize = 0x09C3_BE4C;
const COUNT: usize = 0x09C3_BE50;
const TASKS: usize = 0x09C3_BE60;
const TASK_SIZE: usize = 48;
/// Matches `subrender_order::REACH` (less than the 64-entry command handoff ring).
const REACH: u32 = 60;

static LPT_BASE: AtomicUsize = AtomicUsize::new(0);
static WORKER_COUNT: AtomicUsize = AtomicUsize::new(5);
static ORDER_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Non-wrapping 32-bit synthetic sentinel RVAs for Rust static split-phase
/// entries in `phases.log` (real guest RVAs stay `< 0x1000_0000`).
const PHASE_LOG_SENTINEL_PART_A2: usize = 0xF000_0001;
const PHASE_LOG_SENTINEL_PART_B: usize = 0xF000_0002;
const PHASE_LOG_SENTINEL_PART_C: usize = 0xF000_0003;
const PHASE_LOG_SENTINEL_P11_B: usize = 0xF000_0011;
const PHASE_LOG_SENTINEL_P67_B: usize = 0xF000_0067;
const PHASE_LOG_SENTINEL_P69_B: usize = 0xF000_0069;
const PHASE_LOG_SENTINEL_P70_B: usize = 0xF000_0070;
const PHASE_LOG_SENTINEL_P74_B: usize = 0xF000_0074;
const PHASE_LOG_SENTINEL_P76_B: usize = 0xF000_0076;
const PHASE_LOG_SENTINEL_P77_B: usize = 0xF000_0077;

#[inline(always)]
fn encode_phase_log_key(pid: u32, rva: usize) -> usize {
    ((pid as usize) << 40) | (rva & 0xFF_FFFF_FFFF)
}

/// Resolves a phase object's `phases.log` key: maps Rust static split-phase
/// entries to clean non-wrapping 32-bit sentinel RVAs (`0xF000_xxxx`) while
/// leaving real guest RVAs intact.
#[inline]
fn resolve_phase_log_key(phase: usize, base: usize, fn_ptr: usize, pid: u32) -> usize {
    let rva = if phase == (&raw const PART_A2_PHASE) as usize {
        PHASE_LOG_SENTINEL_PART_A2
    } else if phase == (&raw const PART_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_PART_B
    } else if phase == (&raw const PART_C_PHASE) as usize {
        PHASE_LOG_SENTINEL_PART_C
    } else if phase == (&raw const P11_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P11_B
    } else if phase == (&raw const P69_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P69_B
    } else if phase == (&raw const P76_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P76_B
    } else if phase == (&raw const P67_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P67_B
    } else if phase == (&raw const P70_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P70_B
    } else if phase == (&raw const P77_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P77_B
    } else if phase == (&raw const P74_B_PHASE) as usize {
        PHASE_LOG_SENTINEL_P74_B
    } else {
        fn_ptr.wrapping_sub(base)
    };
    encode_phase_log_key(pid, rva)
}

#[repr(C, align(64))]
struct RagePhase {
    dep_sem: usize,  // +0x00
    fn_ptr: usize,   // +0x08
    this_ptr: usize, // +0x10
    arg_u32: u32,    // +0x18
    phase_id: u32,   // +0x1C
    _pad: [u64; 4],  // +0x20..+0x40
}

static mut PART_A2_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};
static mut PART_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};
static mut PART_C_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 1,
    _pad: [0; 4],
};
static mut P11_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x0B,
    _pad: [0; 4],
};
/// Universal Draw-Bucket 2-way split Part B phases (`phase 69`, `phase 76`,
/// `phase 25`, `phase 24`) — all verified 100% per-thread setup/teardown and
/// clean `RenderDrawBucket` (`0x04FF_4760`) slicing.
static mut P69_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x45,
    _pad: [0; 4],
};
static mut P76_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x4C,
    _pad: [0; 4],
};
/// `V3-2.3` additional verified `RenderDrawBucket`-backed phases:
/// - `P67` (`g-buffer main opaque`, `0x00FD_2D80 -> 0x00FD_2D90`, Z-tested dynamic steal)
/// - `P70` (`g-buffer, lod`, `0x00DC_05C0 -> 0x00DC_05D0`, Z-tested dynamic steal)
/// - `P77` (`g-buffer, grass`, `0x00EC_9F30 -> 0x00EC_9F40`, Z-tested dynamic steal)
/// - `P74` (`g-buffer, decals`, `0x011C_E190 -> 0x011C_E1A0`, blend-ordered deterministic slice)
static mut P67_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x43,
    _pad: [0; 4],
};
static mut P70_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x46,
    _pad: [0; 4],
};
static mut P77_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x4D,
    _pad: [0; 4],
};
static mut P74_B_PHASE: RagePhase = RagePhase {
    dep_sem: 0,
    fn_ptr: 0,
    this_ptr: 0,
    arg_u32: 0,
    phase_id: 0x4A,
    _pad: [0; 4],
};

static SPLIT_INSTALLED: AtomicBool = AtomicBool::new(false);
static SPLIT_3WAY_INSTALLED: AtomicBool = AtomicBool::new(false);
static SPLIT_4WAY_INSTALLED: AtomicBool = AtomicBool::new(false);
static SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static SPLIT_3WAY_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static SPLIT_4WAY_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P11_SPLIT_INSTALLED: AtomicBool = AtomicBool::new(false);
static P11_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static BUCKET_SPLIT_INSTALLED: AtomicBool = AtomicBool::new(false);
static P69_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P76_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P67_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P70_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P77_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
static P74_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
/// Persistent per-phase split state across rows (NOT cleared in `on_run_phases_exit`)
/// so `ema_wants_split` applies real hysteresis (`on_us` / `on_us / 2`) and sums
/// `EMA_A + EMA_B` while split instead of oscillating after every row exit.
const EXT_BIT_P67: u8 = 1 << 1;
const EXT_BIT_P70: u8 = 1 << 2;
const EXT_BIT_P77: u8 = 1 << 3;
const EXT_BIT_P74: u8 = 1 << 4;
static EXT_PREV_SPLIT_MASK: AtomicU8 = AtomicU8::new(0);
static ROW_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Phase 15 (`0x0f`) updates the shared lighting texture pointer consumed by
/// Phase 1 (lighting) without engine synchronization (`NS3-3.1`/`NS3-3.3`).
const PHASE_ID_15: u32 = 15;
const PHASE15_FENCE_MAX_WAIT_MS: u32 = 50;

/// Lock-free generation-stamped ordering barrier preventing Phase 1 lighting
/// recording from overtaking Phase 15 within a parallel `run_phases` row.
/// Fast path when Phase 15 is absent or already complete is one `Acquire` load.
#[repr(align(64))]
struct Phase15LightFence {
    /// `(generation << 1) | ready_bit`.
    state: AtomicU64,
    armed: AtomicBool,
    pending: AtomicU32,
    waiters: AtomicU32,
    phase15_light_fences: AtomicU64,
    phase15_light_waits: AtomicU64,
    phase15_light_wait_us: AtomicU64,
}

impl Phase15LightFence {
    const fn new_ready() -> Self {
        Self {
            state: AtomicU64::new(1),
            armed: AtomicBool::new(false),
            pending: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            phase15_light_fences: AtomicU64::new(0),
            phase15_light_waits: AtomicU64::new(0),
            phase15_light_wait_us: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Acquire)
    }

    #[inline(always)]
    fn is_ready(&self) -> bool {
        (self.state.load(Ordering::Acquire) & 1) != 0
    }

    #[inline]
    fn arm_row(&self, p15_count: u32) {
        if p15_count == 0 {
            self.disarm_row();
            return;
        }
        self.pending.store(p15_count, Ordering::Release);
        let cur = self.state.load(Ordering::Relaxed);
        let next_gen = (cur >> 1).wrapping_add(1);
        self.state.store(next_gen << 1, Ordering::Release);
        self.armed.store(true, Ordering::Release);
    }

    #[inline]
    fn disarm_row(&self) {
        self.pending.store(0, Ordering::Release);
        self.armed.store(false, Ordering::Release);
        let prev = self.state.fetch_or(1, Ordering::SeqCst);
        if (prev & 1) == 0 {
            if self.waiters.load(Ordering::Acquire) != 0 {
                wake_all_u64(&self.state);
            }
            crate::subrender_order::wake_lf_ring_waiters();
        }
    }

    #[inline]
    fn signal_one_done(&self) {
        if !self.is_armed() {
            return;
        }
        loop {
            let cur = self.pending.load(Ordering::Acquire);
            if cur == 0 {
                return;
            }
            if self
                .pending
                .compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                if cur == 1 {
                    let prev = self.state.fetch_or(1, Ordering::SeqCst);
                    if (prev & 1) == 0 {
                        if self.waiters.load(Ordering::Acquire) != 0 {
                            wake_all_u64(&self.state);
                        }
                        crate::subrender_order::wake_lf_ring_waiters();
                    }
                }
                return;
            }
        }
    }

    #[inline]
    fn wait_bounded_timed(&self, max_wait_ms: u32) -> (bool, u64) {
        if !self.is_armed() {
            return (true, 0);
        }
        let fences = self.phase15_light_fences.fetch_add(1, Ordering::Relaxed) + 1;
        let mut cur = self.state.load(Ordering::Acquire);
        if (cur & 1) != 0 {
            if fences == 1 || fences % 600 == 0 {
                let waits = self.phase15_light_waits.load(Ordering::Relaxed);
                let wait_us = self.phase15_light_wait_us.load(Ordering::Relaxed);
                tracing::info!(
                    phase15_light_fences = fences,
                    phase15_light_waits = waits,
                    phase15_light_wait_us = wait_us,
                    p15_wait_ms_avg = format_args!("{:.3}", wait_us as f64 / fences.max(1) as f64 / 1000.0),
                    "subrender_lpt: phase 15 -> lighting fence active (zero-stall fast path)"
                );
            }
            return (true, 0);
        }
        let wait_start = light_prof_now_us();
        let waits = self.phase15_light_waits.fetch_add(1, Ordering::Relaxed) + 1;
        LPT_STAT_P15_WAITS.fetch_add(1, Ordering::Relaxed);
        let my_gen = cur >> 1;
        for _ in 0..64 {
            core::hint::spin_loop();
            cur = self.state.load(Ordering::Acquire);
            if (cur & 1) != 0 || (cur >> 1) != my_gen {
                let waited_us = light_prof_now_us().saturating_sub(wait_start);
                if waited_us > 0 {
                    self.phase15_light_wait_us.fetch_add(waited_us, Ordering::Relaxed);
                    LPT_STAT_P15_WAIT_US.fetch_add(waited_us, Ordering::Relaxed);
                }
                return (true, waited_us);
            }
        }
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_millis(u64::from(max_wait_ms));
        self.waiters.fetch_add(1, Ordering::AcqRel);
        let mut done = false;
        loop {
            cur = self.state.load(Ordering::Acquire);
            if (cur & 1) != 0 || (cur >> 1) != my_gen {
                done = true;
                break;
            }
            let now = std::time::Instant::now();
            if now >= deadline {
                break;
            }
            let rem_ms = deadline
                .saturating_duration_since(now)
                .as_millis()
                .clamp(1, 5) as u32;
            wait_on_address_u64(&self.state, cur, rem_ms);
        }
        self.waiters.fetch_sub(1, Ordering::Release);
        let waited_us = light_prof_now_us().saturating_sub(wait_start);
        if waited_us > 0 {
            self.phase15_light_wait_us.fetch_add(waited_us, Ordering::Relaxed);
            LPT_STAT_P15_WAIT_US.fetch_add(waited_us, Ordering::Relaxed);
        }
        if !done && (waits == 1 || waits.is_power_of_two()) {
            tracing::warn!(
                phase15_light_fences = fences,
                phase15_light_waits = waits,
                waited_us,
                max_wait_ms,
                "subrender_lpt: phase 15 -> lighting fence timed out (continuing to avoid deadlock)"
            );
        }
        (done, waited_us)
    }

    #[cfg(test)]
    #[inline]
    fn wait_bounded(&self, max_wait_ms: u32) -> bool {
        self.wait_bounded_timed(max_wait_ms).0
    }

    #[inline(always)]
    fn stats(&self) -> (u64, u64) {
        (
            self.phase15_light_fences.load(Ordering::Relaxed),
            self.phase15_light_waits.load(Ordering::Relaxed),
        )
    }
}

static P15_LIGHT_FENCE: Phase15LightFence = Phase15LightFence::new_ready();

/// Stage 0 counters `(phase15_light_fences, phase15_light_waits)`.
#[allow(dead_code)]
#[inline(always)]
pub(crate) fn phase15_light_fence_stats() -> (u64, u64) {
    P15_LIGHT_FENCE.stats()
}

/// Returns `true` when `phase` is Phase 1 lighting or one of its split sub-phases.
/// Uses strictly `rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA` (zero raw hex RVAs).
#[inline(always)]
unsafe fn is_lighting_phase_ptr(phase: usize, base: usize) -> bool {
    if phase == 0 {
        return false;
    }
    if phase == (&raw const PART_A2_PHASE) as usize
        || phase == (&raw const PART_B_PHASE) as usize
        || phase == (&raw const PART_C_PHASE) as usize
    {
        return true;
    }
    if base == 0 {
        return false;
    }
    let fn_ptr = unsafe { ((phase + 0x08) as *const usize).read() };
    fn_ptr == resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA)
}

/// Returns `true` when `light_kind` must wait on `P15_LIGHT_FENCE` in `on_exec_enter`.
/// - `1` (`A1` / 2-3-way `A`) and `4` (unsplit single lighting) always own the P15 fence.
/// - `5` (`A2`) waits transitively behind `LIGHT_BIT_A1_READY` in `on_light_at_3f` when
///   4-way A1 sync is enabled; otherwise it fences on P15 directly.
/// - `2` (`B`) unconditionally waits on `LIGHT_BIT_PART_A` in `on_light_at_3f` before any
///   binds or body execution.
/// - `3` (`C`) binds SRVs/CBVs and runs `0x15b63ab..0x63b4` before `light_wait_part_c()`,
///   so it skips fencing/counting once P15 is already ready (normal pre-pop path) while
///   remaining fenced on early-pop fallbacks (`LF_RING=0`, timeout, or `3way_sync=none`).
#[inline(always)]
fn light_needs_p15_fence(
    light_kind: u8,
    is_4way: bool,
    a1_sync: bool,
    p15_ready: bool,
) -> bool {
    match light_kind {
        1 | 4 => true,
        5 => !(is_4way && a1_sync),
        2 => false,
        3 => !p15_ready,
        _ => false,
    }
}

/// Shared readiness predicate for `P15_LIGHT_FENCE` and `LIGHT_SYNC` ordering gates.
///
/// # Safety
/// `phase` is a live `RagePhase` pointer in the current parallel batch.
#[inline]
unsafe fn is_lighting_phase_blocked_by_sync(phase: usize, base: usize) -> bool {
    if !P15_LIGHT_FENCE.is_ready() && unsafe { is_lighting_phase_ptr(phase, base) } {
        return true;
    }
    if phase == (&raw const PART_A2_PHASE) as usize {
        return SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire)
            && lighting_a1_sync_enabled()
            && !LIGHT_SYNC.has_bits(LIGHT_BIT_A1_READY);
    }
    if phase == (&raw const PART_B_PHASE) as usize {
        return SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire)
            && !part_b_ready_bits(&LIGHT_SYNC);
    }
    if phase == (&raw const PART_C_PHASE) as usize {
        if SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
            let req = three_way_req_bits(lighting_3way_sync());
            return req != 0 && !LIGHT_SYNC.has_bits(req);
        }
        return false;
    }
    false
}

/// Scans a `run_phases` ring for enabled Phase 15 tasks alongside any Phase 1
/// lighting task; returns the number of Phase 15 tasks to fence on (`0` when
/// Phase 15 is absent, disabled by `flags[15] == 0x8000_0000`, or no lighting
/// task is present in this row).
unsafe fn count_phase15_for_lighting_row(list: usize, base: usize) -> u32 {
    if list == 0 || base == 0 {
        return 0;
    }
    unsafe {
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + (PHASE_ID_15 as usize) * 4) as *const u32) == 0x8000_0000 {
            return 0;
        }
        let entries = (list + 0x50) as *const usize;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count = *((list + 0x458) as *const u32) as usize;
        if count == 0 || count > RING_LEN {
            return 0;
        }
        let mut p15_count = 0u32;
        let mut has_light = false;
        for j in 0..count {
            let phase = entries.add((read_idx + 1 + j) % RING_LEN).read();
            if phase == 0 {
                continue;
            }
            let pid = ((phase + 0x1C) as *const u32).read();
            if pid == PHASE_ID_15 {
                p15_count = p15_count.saturating_add(1);
            } else if !has_light && is_lighting_phase_ptr(phase, base) {
                has_light = true;
            }
        }
        if has_light { p15_count } else { 0 }
    }
}

static P11_GATE: ReadyGate = ReadyGate::new_ready();
static P69_GATE: ReadyGate = ReadyGate::new_ready();
static P76_GATE: ReadyGate = ReadyGate::new_ready();
static P67_GATE: ReadyGate = ReadyGate::new_ready();
static P70_GATE: ReadyGate = ReadyGate::new_ready();
static P77_GATE: ReadyGate = ReadyGate::new_ready();
static P74_GATE: ReadyGate = ReadyGate::new_ready();
static LIGHT_SYNC: LightSync = LightSync::new_ready();

/// Per-call-ordinal `AtomicI32` chunk-stealing cursors for the 8 Z-tested /
/// order-independent bucket-split phases (`p69`, `p76`, `p25`, `p24`, `p26`,
/// `p67`, `p70`, `p77`), up to 24 `RenderDrawBucket` calls per phase (`V3-2.3`).
/// Each group is 64-byte aligned (128 B stride) so concurrent adjacent phases
/// never false-share a cache line on `fetch_add`.
const STEAL_GROUPS: usize = 8;
const STEAL_MAX_CALLS: usize = 24;
#[repr(align(64))]
struct StealGroup([AtomicI32; STEAL_MAX_CALLS]);
static BUCKET_STEAL_CURSORS: [StealGroup; STEAL_GROUPS] =
    [const { StealGroup([const { AtomicI32::new(0) }; STEAL_MAX_CALLS]) }; STEAL_GROUPS];

static ORIG_FREE_PHASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_MARKER_369A50: AtomicUsize = AtomicUsize::new(0);
static ORIG_RENDER_DRAW_BUCKET: AtomicUsize = AtomicUsize::new(0);
static TITLE_TLS_INDEX: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
static LIGHT_MARKER_TARGET: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
static LIGHT_5120_TARGET: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
static LIGHT_63B4_TARGET: AtomicUsize = AtomicUsize::new(0);

/// 512-slot collision-free `(pid, fn_rva)` EMA duration table (microseconds).
const EMA_LIGHT_A: usize = 500;
const EMA_LIGHT_A2: usize = 501;
const EMA_LIGHT_B: usize = 502;
const EMA_LIGHT_C: usize = 503;
const EMA_P11_A: usize = 504;
const EMA_P11_B: usize = 505;
const EMA_P69_A: usize = 506;
const EMA_P69_B: usize = 507;
const EMA_P76_A: usize = 508;
const EMA_P76_B: usize = 509;
const EMA_P67_A: usize = 495;
const EMA_P67_B: usize = 494;
const EMA_P70_A: usize = 493;
const EMA_P70_B: usize = 492;
const EMA_P77_A: usize = 491;
const EMA_P77_B: usize = 490;
const EMA_P74_A: usize = 489;
const EMA_P74_B: usize = 488;
static LPT_EMA_US: [AtomicU32; 512] = [const { AtomicU32::new(0) }; 512];

static LPT_WAVE_POPS: AtomicU32 = AtomicU32::new(0);
static ACTIVE_DYN_HOISTED: AtomicU32 = AtomicU32::new(0);
static DYN_HOIST_COUNT: AtomicU64 = AtomicU64::new(0);
static DYN_UNREADY_SKIP: AtomicU64 = AtomicU64::new(0);

static LIGHT_PROF_FRAMES: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_A_US: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_A2_US: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_B_US: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_C_US: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_B_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LIGHT_PROF_C_WAIT_US: AtomicU64 = AtomicU64::new(0);
static P11_PROF_FRAMES: AtomicU64 = AtomicU64::new(0);
static P11_PROF_A_US: AtomicU64 = AtomicU64::new(0);
static P11_PROF_B_US: AtomicU64 = AtomicU64::new(0);

/// Always-on cold-path telemetry (incremented only on actual wait/strip paths;
/// zero atomics on unblocked ready fast paths) logged every 240 lighting frames.
static LPT_WAIT_STAT_FRAMES: AtomicU64 = AtomicU64::new(0);
static LPT_WAIT_STRIPPED_US: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_P15_WAITS: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_P15_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_P11_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_A2_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_B_WAIT_US: AtomicU64 = AtomicU64::new(0);
static LPT_STAT_C_WAIT_US: AtomicU64 = AtomicU64::new(0);

static PART_A2_CALLS: AtomicU64 = AtomicU64::new(0);
static PART_B_CALLS: AtomicU64 = AtomicU64::new(0);
static PART_C_CALLS: AtomicU64 = AtomicU64::new(0);
static P11_B_CALLS: AtomicU64 = AtomicU64::new(0);
static P69_B_CALLS: AtomicU64 = AtomicU64::new(0);
static P76_B_CALLS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
struct ExecFrame {
    light_kind: u8,
    p11_kind: u8,
    /// 0 = none, 1/2 = P69 A/B, 3/4 = P76 A/B, 5/6 = P25 A/B, 7/8 = P24 A/B
    bucket_kind: u8,
    is_phase15: bool,
    rt_boost: bool,
    is_4way: bool,
    ema_slot: Option<usize>,
    prev_prio: Option<i32>,
    enter_blocked_us: u64,
    phase_log_start_us: u64,
    phase_log_key: usize,
}

thread_local! {
    /// 0 = normal/unsplit, 1 = Part A / A1, 2 = Part B, 3 = Part C, 4 = Part A2 (4-way)
    static TLS_LIGHT_ROLE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    static TLS_LIGHT_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// 0 = normal/unsplit, 1 = P11 Part A (0x58..0x6c), 2 = P11 Part B (0x6d..0x6f)
    static TLS_P11_ROLE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Packed bucket split mode (`0` = off):
    /// - bit 7 (`0x80`) set: dynamic `AtomicI32` chunk stealing (`(part << 4) | group`),
    /// - bit 7 clear, non-zero: deterministic sequential slice (`(parts << 4) | part`).
    static TLS_BUCKET_SPLIT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    /// Per-phase `RenderDrawBucket` call ordinal for matching Part A / Part B steal cursors.
    static TLS_BUCKET_ORDINAL: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static TLS_DYN_HOISTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Lock-free per-thread accumulator for in-body sync waits (`LIGHT_SYNC`
    /// `A1/A2/B/C`), drained on `on_exec_exit` and stripped from LPT durations.
    static TLS_SYNC_BLOCKED_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TLS_EXEC_FRAME: std::cell::Cell<Option<ExecFrame>> = const { std::cell::Cell::new(None) };
    /// One-time per-worker thread priority elevation flag (replaces 10x/frame
    /// `GetThreadPriority` + `SetThreadPriority` kernel syscalls!).
    static TLS_WORKER_PRIO_INIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn env_default_on(var: &str) -> bool {
    !matches!(
        std::env::var(var).ok().as_deref().map(str::trim),
        Some("0" | "false" | "off" | "no" | "FALSE" | "OFF" | "NO")
    )
}

fn lpt_dynamic_pop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_default_on("LARP_LPT_DYNAMIC_POP");
        tracing::info!("perf: dynamic ready-aware subrender pop + collision-free EMA (LARP_LPT_DYNAMIC_POP) on={on}");
        on
    })
}

fn lighting_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_LIGHTING_BOOST"))
}

fn lighting_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_LIGHTING_SPLIT"))
}

fn lighting_split_3way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| lighting_split_enabled() && env_default_on("LARP_LIGHTING_SPLIT_3WAY"))
}

fn lighting_split_4way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| lighting_split_3way_enabled() && env_default_on("LARP_LIGHTING_SPLIT_4WAY"))
}

/// Orders 4-way Lighting Part A1's final `UnlockRT` (`0x015B_5117`) strictly
/// before Part A2 binds G-buffers (`54-opex 56fe0a7` `#3666`, default ON; `0` disables).
fn lighting_a1_sync_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_LIGHTING_A1_SYNC"))
}

fn rt_phase_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_default_on("LARP_RT_PHASE_BOOST");
        tracing::info!("perf: critical-path priority boost + heap-pass deferral for RT phase=78 (LARP_RT_PHASE_BOOST) on={on}");
        on
    })
}

fn p11_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_P11_SPLIT"))
}

fn p69_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_P69_SPLIT"))
}

fn p76_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_P76_SPLIT"))
}

fn bucket_steal_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_BUCKET_STEAL"))
}

fn extended_bucket_splits_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_default_on("LARP_EXTENDED_BUCKET_SPLITS"))
}

fn parity_phase_id() -> u32 {
    static PID: OnceLock<u32> = OnceLock::new();
    *PID.get_or_init(|| {
        std::env::var("LARP_PARITY_PHASE")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ThreeWaySync {
    None,
    Past46,
    Past47,
    Full,
}

fn parse_three_way_sync(val: Option<&str>) -> ThreeWaySync {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "0" | "off") => ThreeWaySync::None,
        Some("past46" | "46") => ThreeWaySync::Past46,
        Some("past47" | "47") => ThreeWaySync::Past47,
        Some("full" | "all") => ThreeWaySync::Full,
        // Before Marker 0x47, Part A (A2 in 4-way) calls 0x16c8250 at 0x15b57e3
        // writing 0x8769dc0/0x8769dc4/0x8769d2c and reading 0x8d422a0/0x8d422b0
        // before Part C writes them. Waiting for Past46 preserves that order
        // while still letting Part C overlap the rest of Part A and Part B.
        _ => ThreeWaySync::Past46,
    }
}

fn lighting_3way_sync() -> ThreeWaySync {
    static MODE: OnceLock<ThreeWaySync> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_three_way_sync(std::env::var("LARP_LIGHTING_3WAY_SYNC").ok().as_deref())
    })
}

fn three_way_req_bits(mode: ThreeWaySync) -> u64 {
    match mode {
        ThreeWaySync::None => 0,
        ThreeWaySync::Past46 => LIGHT_BIT_PAST_46,
        ThreeWaySync::Past47 => LIGHT_BIT_PAST_47,
        ThreeWaySync::Full => LIGHT_BIT_PART_A | LIGHT_BIT_PART_B,
    }
}

fn lighting_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_LIGHTING_PROF").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

#[inline]
fn light_prof_now_us() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

#[inline(always)]
unsafe fn read_tls_base() -> usize {
    // Fast path: single `gs:[offset]` direct TEB read via `larp_loader::current_title_tls_block()`.
    let direct = unsafe { larp_loader::current_title_tls_block() };
    if direct != 0 {
        return direct;
    }
    let idx = TITLE_TLS_INDEX.load(Ordering::Relaxed);
    let table: *const usize;
    // SAFETY: Windows x86-64 TEB `ThreadLocalStoragePointer` at `gs:[0x58]`.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) table, options(nostack, readonly, preserves_flags));
        *table.add(idx)
    }
}

#[inline]
fn lpt_ema_update(slot: usize, dt_us: u32) {
    let clamped = dt_us.min(50_000);
    let cell = &LPT_EMA_US[slot & 0x1FF];
    let old = cell.load(Ordering::Relaxed);
    let next = if old == 0 {
        clamped
    } else {
        ((u64::from(old) * 7 + u64::from(clamped)) >> 3) as u32
    };
    cell.store(next, Ordering::Relaxed);
}

#[inline]
fn lpt_ema_slot(phase: usize, base: usize, fn_ptr: usize, pid: u32) -> usize {
    if phase == (&raw const PART_A2_PHASE) as usize {
        EMA_LIGHT_A2
    } else if phase == (&raw const PART_B_PHASE) as usize {
        EMA_LIGHT_B
    } else if phase == (&raw const PART_C_PHASE) as usize {
        EMA_LIGHT_C
    } else if phase == (&raw const P11_B_PHASE) as usize {
        EMA_P11_B
    } else if phase == (&raw const P69_B_PHASE) as usize {
        EMA_P69_B
    } else if phase == (&raw const P76_B_PHASE) as usize {
        EMA_P76_B
    } else if phase == (&raw const P67_B_PHASE) as usize {
        EMA_P67_B
    } else if phase == (&raw const P70_B_PHASE) as usize {
        EMA_P70_B
    } else if phase == (&raw const P77_B_PHASE) as usize {
        EMA_P77_B
    } else if phase == (&raw const P74_B_PHASE) as usize {
        EMA_P74_B
    } else {
        let fn_rva = fn_ptr.wrapping_sub(base);
        if fn_rva == 0x015B_4AA0 && SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_LIGHT_A
        } else if fn_rva == 0x0125_8AD0 && P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_P11_A
        } else if fn_rva == 0x00DC_0120 && P69_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_P69_A
        } else if fn_rva == 0x00F0_8D20 && P76_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Relaxed) {
            EMA_P76_A
        } else if fn_rva == 0x00FD_2D80 && pid == 0x43 {
            EMA_P67_A
        } else if fn_rva == 0x00DC_05C0 && pid == 0x46 {
            EMA_P70_A
        } else if fn_rva == 0x00EC_9F30 && pid == 0x4D {
            EMA_P77_A
        } else if fn_rva == 0x011C_E190 && pid == 0x4A {
            EMA_P74_A
        } else {
            let h = ((pid as usize).wrapping_mul(0x9E37_79B9) ^ (fn_rva >> 4).wrapping_mul(0x85EB_CA6B)) >> 4;
            h % 487
        }
    }
}

/// Empirical open-world CPU weights (units of ~0.1 ms, frame-0 seed before EMA populates).
#[inline]
fn lpt_phase_weight(pid: u32, fn_rva: usize) -> u16 {
    match fn_rva {
        0x015B_4AA0 => 230,
        0x0125_8AD0 => 100,
        0x00F0_8D20 => 95,
        0x0111_C540 => match pid {
            25 => 92,
            24 => 62,
            _ => 37,
        },
        0x0093_CD10 => 79,
        0x00DC_0120 => 59,
        0x00FD_2D80 => 57,
        0x0047_DF60 => if pid == 84 { 55 } else { 25 },
        0x004A_DB60 => 41,
        0x0135_3D40 => 36,
        0x00D3_AC60 => 34,
        0x00C0_2530 => 30,
        0x0130_4DD0 => 28,
        0x011C_E190 => 25,
        0x0107_CBB0 => 24,
        0x0115_44B0 => 22,
        0x0122_D9C0 => 20,
        0x00D0_1B10 => 19,
        0x0065_7280 => 14,
        _ => 0,
    }
}

#[inline]
unsafe fn lpt_eval_phase(phase: usize, base: usize) -> (bool, u32) {
    // SAFETY: `phase` is a live `RagePhase` in the current parallel batch.
    unsafe {
        if phase == 0 {
            return (true, 0);
        }
        let dep_sem = (phase as *const usize).read();
        let ready = if dep_sem == 0 {
            true
        } else {
            (*(dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) < 0
        };
        if !ready {
            return (false, 0);
        }
        if is_lighting_phase_blocked_by_sync(phase, base)
            || (phase == (&raw const P11_B_PHASE) as usize && !P11_GATE.is_ready())
            || (phase == (&raw const P69_B_PHASE) as usize && !P69_GATE.is_ready())
            || (phase == (&raw const P76_B_PHASE) as usize && !P76_GATE.is_ready())
            || (phase == (&raw const P67_B_PHASE) as usize && !P67_GATE.is_ready())
            || (phase == (&raw const P70_B_PHASE) as usize && !P70_GATE.is_ready())
            || (phase == (&raw const P77_B_PHASE) as usize && !P77_GATE.is_ready())
            || (phase == (&raw const P74_B_PHASE) as usize && !P74_GATE.is_ready())
        {
            return (false, 0);
        }
        let fn_ptr = ((phase + 0x08) as *const usize).read();
        let pid = ((phase + 0x1C) as *const u32).read();
        let slot = lpt_ema_slot(phase, base, fn_ptr, pid);
        let ema = LPT_EMA_US[slot].load(Ordering::Relaxed);
        let w = if ema > 0 {
            ema
        } else if phase == (&raw const PART_A2_PHASE) as usize {
            6_000
        } else if phase == (&raw const PART_B_PHASE) as usize {
            if SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 7_500 } else { 22_500 }
        } else if phase == (&raw const PART_C_PHASE) as usize {
            5_500
        } else if phase == (&raw const P11_B_PHASE) as usize {
            5_200
        } else if phase == (&raw const P69_B_PHASE) as usize {
            1_400
        } else if phase == (&raw const P76_B_PHASE) as usize {
            1_350
        } else if phase == (&raw const P67_B_PHASE) as usize {
            1_600
        } else if phase == (&raw const P70_B_PHASE) as usize {
            700
        } else if phase == (&raw const P77_B_PHASE) as usize {
            750
        } else if phase == (&raw const P74_B_PHASE) as usize {
            1_000
        } else {
            let fn_rva = fn_ptr.wrapping_sub(base);
            if fn_rva == 0x015B_4AA0 && SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                5_000
            } else if fn_rva == 0x015B_4AA0 && SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                11_000
            } else if fn_rva == 0x0125_8AD0 && P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                4_800
            } else if fn_rva == 0x00DC_0120 && P69_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                1_400
            } else if fn_rva == 0x00F0_8D20 && P76_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                1_350
            } else if fn_rva == 0x00FD_2D80 && pid == 0x43 && P67_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                1_600
            } else if fn_rva == 0x00DC_05C0 && pid == 0x46 && P70_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                700
            } else if fn_rva == 0x00EC_9F30 && pid == 0x4D && P77_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                750
            } else if fn_rva == 0x011C_E190 && pid == 0x4A && P74_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                1_000
            } else {
                u32::from(lpt_phase_weight(pid, fn_rva)) * 100
            }
        };
        (true, w)
    }
}

/// Fast readiness-only check for `subrender_order::order_locked` when `took(key)`
/// already has a measured duration (skips `lpt_ema_slot` hashing + `LPT_EMA_US` load).
///
/// # Safety
/// `task` is a live task pointer in `[base + TASKS ..]`.
#[inline]
pub(crate) unsafe fn is_task_ready(task: u64) -> bool {
    if task == 0 {
        return true;
    }
    // SAFETY: `[task]` is the phase pointer of this live ring task.
    unsafe {
        let phase = (task as usize as *const usize).read();
        if phase == 0 {
            return true;
        }
        let dep_sem = (phase as *const usize).read();
        if dep_sem != 0 && (*(dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) >= 0 {
            return false;
        }
        if is_lighting_phase_blocked_by_sync(phase, LPT_BASE.load(Ordering::Relaxed))
            || (phase == (&raw const P11_B_PHASE) as usize && !P11_GATE.is_ready())
            || (phase == (&raw const P69_B_PHASE) as usize && !P69_GATE.is_ready())
            || (phase == (&raw const P76_B_PHASE) as usize && !P76_GATE.is_ready())
            || (phase == (&raw const P67_B_PHASE) as usize && !P67_GATE.is_ready())
            || (phase == (&raw const P70_B_PHASE) as usize && !P70_GATE.is_ready())
            || (phase == (&raw const P77_B_PHASE) as usize && !P77_GATE.is_ready())
            || (phase == (&raw const P74_B_PHASE) as usize && !P74_GATE.is_ready())
        {
            return false;
        }
        true
    }
}

/// Returns `true` when `task`'s engine `dep_sem` is satisfied and it is blocked
/// specifically by `P15_LIGHT_FENCE` or `LIGHT_SYNC`, allowing `LfTaskRing` to
/// leave idle workers free instead of popping waiting lighting tasks early.
///
/// # Safety
/// `task` is a live task pointer in `[base + TASKS ..]`.
#[inline]
pub(crate) unsafe fn is_lighting_wait_task(task: u64) -> bool {
    if task == 0 {
        return false;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return false;
    }
    // SAFETY: `[task]` is the phase pointer of this live ring task.
    unsafe {
        let phase = (task as usize as *const usize).read();
        if phase == 0 {
            return false;
        }
        let dep_sem = (phase as *const usize).read();
        if dep_sem != 0
            && (*(dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) >= 0
        {
            return false;
        }
        is_lighting_phase_blocked_by_sync(phase, base)
    }
}

/// Returns `true` when `task` is a Phase 15 task fencing Phase 1 lighting.
///
/// # Safety
/// `task` is a live task pointer in `[base + TASKS ..]`.
#[inline]
pub(crate) unsafe fn is_phase15_task(task: u64) -> bool {
    if task == 0 {
        return false;
    }
    // SAFETY: `[task]` is the phase pointer of this live ring task.
    unsafe {
        let phase = (task as usize as *const usize).read();
        if phase == 0 {
            return false;
        }
        ((phase + 0x1C) as *const u32).read() == PHASE_ID_15
    }
}

/// Priority bias (microseconds) ensuring prerequisite `Part A` split phases
/// (`lighting A1/A2`, `p11 A`, and `RenderDrawBucket` Part A phases) ALWAYS
/// dispatch strictly before their dependent `Part B` phases (`V3-2.3`).
///
/// # Safety
/// `task` is a live task pointer in `[base + TASKS ..]`.
#[inline]
pub(crate) unsafe fn task_priority_bias(task: u64) -> u32 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    if base == 0 || task == 0 {
        return 0;
    }
    unsafe {
        let phase = (task as usize as *const usize).read();
        if phase == 0 {
            return 0;
        }
        if phase == (&raw const PART_A2_PHASE) as usize {
            return 3_000;
        }
        let pid = ((phase + 0x1C) as *const u32).read();
        if pid == PHASE_ID_15 && P15_LIGHT_FENCE.is_armed() && !P15_LIGHT_FENCE.is_ready() {
            return 4_500;
        }
        let fn_ptr = ((phase + 0x08) as *const usize).read();
        let fn_rva = fn_ptr.wrapping_sub(base);
        match fn_rva {
            0x015B_4AA0 => 4_000, // phase 1 lighting Part A1
            0x0125_8AD0 => 2_000, // phase 11 water Part A
            0x0093_CD10 => 2_500, // phase 78 RT BVH critical path
            0x00DC_0120 | 0x00F0_8D20 | 0x0111_C540 | 0x00FD_2D80 | 0x00DC_05C0
            | 0x00EC_9F30 | 0x011C_E190 => 500,
            _ => 0,
        }
    }
}

/// Called by `subrender_order::order_locked` to check if a queued task's
/// `dep_sem` is currently satisfied and to fetch its seed/EMA weight (us).
///
/// # Safety
/// `task` is a live task pointer in `[base + TASKS ..]`.
#[inline]
pub(crate) unsafe fn eval_task(task: u64) -> (bool, u32) {
    let base = LPT_BASE.load(Ordering::Relaxed);
    if base == 0 || task == 0 {
        return (true, 0);
    }
    // SAFETY: `[task]` is the phase pointer of this live ring task.
    let phase = unsafe { (task as usize as *const usize).read() };
    unsafe { lpt_eval_phase(phase, base) }
}

/// Called at the start of each parallel row (`subrender_order::dealt` & `run_phases`).
pub(crate) fn on_row_begin() {
    crate::rage_opt::bump_frame_epoch();
    LPT_WAVE_POPS.store(0, Ordering::Release);
    ACTIVE_DYN_HOISTED.store(0, Ordering::Release);
}

fn light_sync_reset(wait_for_a1: bool) -> u64 {
    LIGHT_SYNC.reset(wait_for_a1)
}

fn light_signal_a1() {
    LIGHT_SYNC.signal(LIGHT_BIT_A1_READY);
}

/// Subtracts accumulated sync-wait microseconds from elapsed task duration,
/// returning `(work_us, stripped_us)` clamped so `work_us >= 1` and
/// `stripped_us <= raw_us` (prevents blocked consumers from inflating LPT
/// weights above producers or underflowing below 1 us).
#[inline(always)]
pub(crate) fn strip_sync_wait_us(raw_us: u64, blocked_us: u64) -> (u64, u64) {
    let work_us = raw_us.saturating_sub(blocked_us).max(1);
    let stripped_us = raw_us.saturating_sub(work_us);
    (work_us, stripped_us)
}

#[inline(always)]
fn record_sync_wait_us(elapsed: u64) {
    if elapsed > 0 {
        TLS_SYNC_BLOCKED_US.with(|wait| wait.set(wait.get().saturating_add(elapsed)));
    }
}

fn light_wait_a1() {
    if LIGHT_SYNC.has_bits(LIGHT_BIT_A1_READY) {
        return;
    }
    let start = light_prof_now_us();
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    LIGHT_SYNC.wait(my_epoch, LIGHT_BIT_A1_READY);
    let elapsed = light_prof_now_us().saturating_sub(start);
    record_sync_wait_us(elapsed);
    if elapsed > 0 {
        LPT_STAT_A2_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
}

fn light_signal_past_46() {
    LIGHT_SYNC.signal(LIGHT_BIT_PAST_46);
}

fn light_signal_past_47() {
    LIGHT_SYNC.signal(LIGHT_BIT_PAST_46 | LIGHT_BIT_PAST_47);
}

fn light_signal_part_a_done() {
    LIGHT_SYNC.signal(LIGHT_BIT_PAST_46 | LIGHT_BIT_PAST_47 | LIGHT_BIT_PART_A);
}

fn light_signal_part_b_done() {
    LIGHT_SYNC.signal(LIGHT_BIT_PART_B);
}

fn part_b_ready_bits(sync: &LightSync) -> bool {
    // Part B's entry (`on_light_at_3f` binds and `0x015B_5C3C..0x015B_6207`, before `49b`)
    // races with `Part A` (`0x015B_4AA0..0x015B_5C66`), causing 1-frame specular sky-reflection
    // drops when Part B begins at `Past46` or `Past47` (verified on RDNA2: waiting for
    // `LIGHT_BIT_PART_A` at entry eliminates the drop while keeping A1/A2/C overlapped).
    sync.has_bits(LIGHT_BIT_PART_A)
}

fn light_wait_part_a() {
    if part_b_ready_bits(&LIGHT_SYNC) {
        return;
    }
    let start = light_prof_now_us();
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    LIGHT_SYNC.wait(my_epoch, LIGHT_BIT_PART_A);
    let elapsed = light_prof_now_us().saturating_sub(start);
    record_sync_wait_us(elapsed);
    if elapsed > 0 {
        LPT_STAT_B_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
    if lighting_prof_enabled() {
        LIGHT_PROF_B_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
}

fn light_wait_part_c() {
    let req_bits = three_way_req_bits(lighting_3way_sync());
    if req_bits == 0 || LIGHT_SYNC.has_bits(req_bits) {
        return;
    }
    let start = light_prof_now_us();
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    LIGHT_SYNC.wait(my_epoch, req_bits);
    let elapsed = light_prof_now_us().saturating_sub(start);
    record_sync_wait_us(elapsed);
    if elapsed > 0 {
        LPT_STAT_C_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
    if lighting_prof_enabled() {
        LIGHT_PROF_C_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
}

fn light_wait_at_4e(role: u8) {
    if role != 2 || LIGHT_SYNC.has_bits(LIGHT_BIT_PART_A) {
        return;
    }
    let start = light_prof_now_us();
    let my_epoch = TLS_LIGHT_EPOCH.with(|c| c.get());
    LIGHT_SYNC.wait(my_epoch, LIGHT_BIT_PART_A);
    let elapsed = light_prof_now_us().saturating_sub(start);
    record_sync_wait_us(elapsed);
    if elapsed > 0 {
        LPT_STAT_B_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
    if lighting_prof_enabled() {
        LIGHT_PROF_B_WAIT_US.fetch_add(elapsed, Ordering::Relaxed);
    }
}

fn p11_sync_reset(already_ready: bool) {
    P11_GATE.reset(already_ready);
}

fn p11_signal_ready() {
    P11_GATE.signal();
}

fn p11_wait_ready() -> u64 {
    let waited = P11_GATE.wait_timed();
    if waited > 0 {
        LPT_STAT_P11_WAIT_US.fetch_add(waited, Ordering::Relaxed);
    }
    waited
}

/// Computes the disjoint half-open item slice `(start, len)` for `part` of `parts`
/// across `count` draw items in a `RenderDrawBucket`. Tiny buckets (`count < parts`)
/// run exclusively on `part == 0` so Part B skips redundant state setup.
#[inline(always)]
fn compute_bucket_slice(count: i32, part: i32, parts: i32) -> (i32, i32) {
    if count <= 0 || parts <= 1 {
        return if part == 0 { (0, count.max(0)) } else { (0, 0) };
    }
    if count < parts {
        return if part == 0 { (0, count) } else { (0, 0) };
    }
    let start = (count * part) / parts;
    let end = (count * (part + 1)) / parts;
    (start, (end - start).max(0))
}

#[repr(C, align(16))]
struct BucketHeader {
    bytes: [u8; 48],
}

/// Detour on `RenderDrawBucket` (`rvadb::apps::SUBRENDER_RENDER_DRAW_BUCKET_FN_RVA`, 8 integer args).
/// - `TLS_BUCKET_SPLIT == 0`: non-split phase, forwards immediately (1 TLS load).
/// - `TLS_BUCKET_SPLIT & 0x80 != 0` (`V3-2.3` dynamic work-stealing): Z-tested /
///   order-independent split phases (`p69`, `p76`, `p25`, `p24`, `p26`, `p67`,
///   `p70`, `p77`) pull adaptive chunks (`24..=64` items) atomically via
///   `BUCKET_STEAL_CURSORS[group * 24 + call_ordinal]`, eliminating static 50/50
///   load skew! Tiny buckets (`count < 48`) run directly on Part A to avoid extra
///   setup overhead.
/// - `TLS_BUCKET_SPLIT & 0x80 == 0` (non-zero): blend-ordered split phases (`p74`
///   decals, or when `LARP_BUCKET_STEAL=0`) use deterministic sequential slicing
///   (`[0..N/2)` on Part A, `[N/2..N)` on Part B) preserving exact draw order.
#[inline(always)]
fn steal_chunk_size(count: i32) -> i32 {
    (count / 8).clamp(24, 64)
}

extern "system" fn render_draw_bucket_hook(
    bucket: usize,
    a2: u32,
    a3: u32,
    a4: u32,
    a5: u32,
    a6: u32,
    draw_state: usize,
    a8: u32,
) -> u64 {
    let orig: extern "system" fn(usize, u32, u32, u32, u32, u32, usize, u32) -> u64 =
        unsafe { std::mem::transmute(ORIG_RENDER_DRAW_BUCKET.load(Ordering::Relaxed)) };
    let split = TLS_BUCKET_SPLIT.with(|c| c.get());
    if split == 0 || bucket == 0 {
        return orig(bucket, a2, a3, a4, a5, a6, draw_state, a8);
    }
    // SAFETY: `bucket` is a live 48-byte RAGE draw bucket (`+0x24 = i32 count`,
    // `+0x28 = *const [u8; 32] items`); retail RVA `0x139BB0` reads only those two fields.
    unsafe {
        let count = *((bucket + 0x24) as *const i32);
        let items = *((bucket + 0x28) as *const usize);
        if (split & 0x80) != 0 {
            let group = (split & 0x0F) as usize;
            let part = ((split >> 4) & 0x01) as i32;
            let ord = TLS_BUCKET_ORDINAL.with(|c| {
                let v = c.get();
                c.set(v.wrapping_add(1));
                v
            });
            if count <= 0 || items == 0 || count < 48 || group >= STEAL_GROUPS || ord >= STEAL_MAX_CALLS {
                return if part == 0 {
                    orig(bucket, a2, a3, a4, a5, a6, draw_state, a8)
                } else {
                    0
                };
            }
            let cursor = &BUCKET_STEAL_CURSORS[group].0[ord];
            let chunk = steal_chunk_size(count);
            let mut last_ret = 0u64;
            loop {
                let start = cursor.fetch_add(chunk, Ordering::Relaxed);
                if start >= count {
                    break;
                }
                let sub_count = (count - start).min(chunk);
                let mut sub = (bucket as *const BucketHeader).read();
                *(&raw mut sub.bytes[0x24] as *mut i32) = sub_count;
                *(&raw mut sub.bytes[0x28] as *mut usize) = items + (start as usize) * 32;
                last_ret = orig((&raw const sub) as usize, a2, a3, a4, a5, a6, draw_state, a8);
            }
            return last_ret;
        }
        let part = i32::from(split & 0x0F);
        let parts = i32::from((split >> 4) & 0x0F);
        if count <= 0 || items == 0 {
            return if part == 0 {
                orig(bucket, a2, a3, a4, a5, a6, draw_state, a8)
            } else {
                0
            };
        }
        let (start, sub_count) = compute_bucket_slice(count, part, parts);
        if sub_count <= 0 {
            return 0;
        }
        let mut sub = (bucket as *const BucketHeader).read();
        *(&raw mut sub.bytes[0x24] as *mut i32) = sub_count;
        *(&raw mut sub.bytes[0x28] as *mut usize) = items + (start as usize) * 32;
        orig((&raw const sub) as usize, a2, a3, a4, a5, a6, draw_state, a8)
    }
}

static P78_PROF_FRAMES: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUCKETS_TOTAL: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUCKETS_ACTIVE: AtomicU64 = AtomicU64::new(0);
static P78_PROF_ITEMS_634C: AtomicU64 = AtomicU64::new(0);
static P78_PROF_3261FD0_US: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUCKET_US: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static P78_PROF_BUILD_A_US: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUILD_B_US: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUILD_A_CALLS: AtomicU64 = AtomicU64::new(0);
static P78_PROF_BUILD_B_CALLS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn p78_profile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_P78_PROFILE").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes" | "TRUE" | "ON" | "YES")
        )
    })
}

pub(crate) fn record_p78_3261fd0_profile(bidx: usize, dt_us: u32) {
    if !p78_profile_enabled() {
        return;
    }
    P78_PROF_BUCKETS_ACTIVE.fetch_add(1, Ordering::Relaxed);
    P78_PROF_3261FD0_US.fetch_add(u64::from(dt_us), Ordering::Relaxed);
    P78_PROF_BUCKET_US[bidx.min(3)].fetch_add(u64::from(dt_us), Ordering::Relaxed);
}

extern "system" fn p78_prof_3261fd0(bucket: usize) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    let arr_base = resolve_rva(base, rvadb::apps::SUBRENDER_P78_BUCKET_ARRAY_RVA);
    let bidx = if bucket >= arr_base {
        ((bucket - arr_base) / 0x460).min(3)
    } else {
        3
    };
    let (n0, n1, pre_d918, pre_dc54, pre_647a, pre_647c, pre_647e, pre_d894, pre_634c) = unsafe {
        (
            ((bucket + 0x9c) as *const u32).read(),
            ((bucket + 0xac) as *const u32).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_D918_RVA) as *const u16).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_DC54_RVA) as *const u32).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647A_RVA) as *const u16).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647C_RVA) as *const u16).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647E_RVA) as *const u16).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_D894_RVA) as *const u32).read(),
            (resolve_rva(base, rvadb::apps::SUBRENDER_P78_ITEMS_634C_RVA) as *const u32).read(),
        )
    };
    let t0 = crate::subrender_order::rdtsc_now();
    let f: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P78_BUCKET_FN_RVA)) };
    let r = f(bucket);
    let dt = crate::subrender_order::tsc_delta_us(crate::subrender_order::rdtsc_now().wrapping_sub(t0));
    P78_PROF_BUCKETS_ACTIVE.fetch_add(1, Ordering::Relaxed);
    P78_PROF_3261FD0_US.fetch_add(u64::from(dt), Ordering::Relaxed);
    P78_PROF_BUCKET_US[bidx].fetch_add(u64::from(dt), Ordering::Relaxed);
    if bidx == 0 {
        static B0_CALLS: AtomicU64 = AtomicU64::new(0);
        let c = B0_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if c % 120 == 0 {
            let (out_inst, post_d918, post_dc54, post_647a, post_647c, post_647e, post_d894, post_634c) = unsafe {
                (
                    ((bucket + 0x24) as *const u32).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_D918_RVA) as *const u16).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_DC54_RVA) as *const u32).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647A_RVA) as *const u16).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647C_RVA) as *const u16).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_647E_RVA) as *const u16).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_STAT_D894_RVA) as *const u32).read(),
                    (resolve_rva(base, rvadb::apps::SUBRENDER_P78_ITEMS_634C_RVA) as *const u32).read(),
                )
            };
            tracing::info!(
                c,
                dt_us = dt,
                n0,
                n1,
                out_inst,
                d_d918 = post_d918.wrapping_sub(pre_d918),
                d_dc54 = post_dc54.wrapping_sub(pre_dc54),
                d_647a = post_647a.wrapping_sub(pre_647a),
                d_647c = post_647c.wrapping_sub(pre_647c),
                d_647e = post_647e.wrapping_sub(pre_647e),
                d_d894 = post_d894.wrapping_sub(pre_d894),
                d_634c = post_634c.wrapping_sub(pre_634c),
                "p78 b0 anatomy (LARP_P78_PROFILE=1)"
            );
        }
    }
    r
}

fn log_p78_breakdown_if_due(frames: u64) {
    if !frames.is_multiple_of(240) {
        return;
    }
    let n = frames as f64;
    let build_b_sub = {
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            crate::p78_parallel::build_b_prof_summary(n)
        }
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        {
            None::<String>
        }
    };
    tracing::info!(
        frames,
        buckets_total = format_args!("{:.1}", P78_PROF_BUCKETS_TOTAL.load(Ordering::Relaxed) as f64 / n),
        buckets_active = format_args!("{:.1}", P78_PROF_BUCKETS_ACTIVE.load(Ordering::Relaxed) as f64 / n),
        items_634c = format_args!("{:.1}", P78_PROF_ITEMS_634C.load(Ordering::Relaxed) as f64 / n),
        fn_3261fd0_ms = format_args!("{:.2}", P78_PROF_3261FD0_US.load(Ordering::Relaxed) as f64 / n / 1000.0),
        b0_ms = format_args!("{:.2}", P78_PROF_BUCKET_US[0].load(Ordering::Relaxed) as f64 / n / 1000.0),
        b1_ms = format_args!("{:.2}", P78_PROF_BUCKET_US[1].load(Ordering::Relaxed) as f64 / n / 1000.0),
        b2_ms = format_args!("{:.2}", P78_PROF_BUCKET_US[2].load(Ordering::Relaxed) as f64 / n / 1000.0),
        build_a_ms = format_args!("{:.2}", P78_PROF_BUILD_A_US.load(Ordering::Relaxed) as f64 / n / 1000.0),
        build_b_ms = format_args!("{:.2}", P78_PROF_BUILD_B_US.load(Ordering::Relaxed) as f64 / n / 1000.0),
        build_a_calls = P78_PROF_BUILD_A_CALLS.load(Ordering::Relaxed),
        build_b_calls = P78_PROF_BUILD_B_CALLS.load(Ordering::Relaxed),
        build_b_sub = build_b_sub.as_deref().unwrap_or("off"),
        "p78 breakdown (LARP_P78_PROFILE=1)"
    );
}

#[inline]
fn run_build_b_profiled(base: usize, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize) -> u64 {
    #[cfg(all(windows, target_arch = "x86_64"))]
    crate::p78_parallel::build_b_prof_begin();
    let f: extern "system" fn(usize, usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P78_BUILD_FN_RVA)) };
    let r = f(a1, a2, a3, a4, a5);
    #[cfg(all(windows, target_arch = "x86_64"))]
    crate::p78_parallel::build_b_prof_end();
    r
}

extern "system" fn p78_hook_build_a(a1: usize, a2: usize, a3: usize, a4: usize, a5: usize) -> u64 {
    #[cfg(feature = "tracy")]
    let _zone = larp_tracy::zone!("p78: build_a (BLAS/dyn)");
    let prof = p78_profile_enabled();
    let t0 = if prof { crate::subrender_order::rdtsc_now() } else { 0 };
    let base = LPT_BASE.load(Ordering::Relaxed);
    let r = run_build_b_profiled(base, a1, a2, a3, a4, a5);
    if prof {
        let dt = crate::subrender_order::tsc_delta_us(crate::subrender_order::rdtsc_now().wrapping_sub(t0));
        P78_PROF_BUILD_A_US.fetch_add(u64::from(dt), Ordering::Relaxed);
        P78_PROF_BUILD_A_CALLS.fetch_add(1, Ordering::Relaxed);
        let nb = unsafe { (resolve_rva(base, rvadb::apps::SUBRENDER_P78_BUCKETS_TOTAL_RVA) as *const u32).read() };
        let ni = unsafe { (resolve_rva(base, rvadb::apps::SUBRENDER_P78_ITEMS_634C_RVA) as *const u32).read() };
        P78_PROF_BUCKETS_TOTAL.fetch_add(u64::from(nb), Ordering::Relaxed);
        P78_PROF_ITEMS_634C.fetch_add(u64::from(ni), Ordering::Relaxed);
        let frames = P78_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        log_p78_breakdown_if_due(frames);
    }
    r
}

extern "system" fn p78_hook_build_b(a1: usize, a2: usize, a3: usize, a4: usize, a5: usize) -> u64 {
    #[cfg(feature = "tracy")]
    let _zone = larp_tracy::zone!("p78: build_b (TLAS)");
    let prof = p78_profile_enabled();
    let t0 = if prof { crate::subrender_order::rdtsc_now() } else { 0 };
    let base = LPT_BASE.load(Ordering::Relaxed);
    let r = run_build_b_profiled(base, a1, a2, a3, a4, a5);
    if prof {
        let dt = crate::subrender_order::tsc_delta_us(crate::subrender_order::rdtsc_now().wrapping_sub(t0));
        P78_PROF_BUILD_B_US.fetch_add(u64::from(dt), Ordering::Relaxed);
        P78_PROF_BUILD_B_CALLS.fetch_add(1, Ordering::Relaxed);
        let nb = unsafe { (resolve_rva(base, rvadb::apps::SUBRENDER_P78_BUCKETS_TOTAL_RVA) as *const u32).read() };
        let ni = unsafe { (resolve_rva(base, rvadb::apps::SUBRENDER_P78_ITEMS_634C_RVA) as *const u32).read() };
        P78_PROF_BUCKETS_TOTAL.fetch_add(u64::from(nb), Ordering::Relaxed);
        P78_PROF_ITEMS_634C.fetch_add(u64::from(ni), Ordering::Relaxed);
        let frames = P78_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        log_p78_breakdown_if_due(frames);
    }
    r
}

#[inline(never)]
extern "system" fn p69_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    P69_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail phase 69 (`g-buffer, batch lod`) body (`SUBRENDER_P69_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P69_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p76_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    P76_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail phase 76 (`g-buffer, trees`) body (`SUBRENDER_P76_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P76_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p67_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail g-buffer main opaque (`pid=67`) body (`SUBRENDER_P67_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P67_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p70_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail g-buffer lod (`pid=70`) body (`SUBRENDER_P70_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P70_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p77_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    let _skip = larp_hle::legacy::enter_skip_phase_draws(77);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail g-buffer grass (`pid=77`) body (`SUBRENDER_P77_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P77_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p74_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail g-buffer decals (`pid=74`) body (`SUBRENDER_P74_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P74_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn lighting_part_a2_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_A2_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: retail lighting phase body (`SUBRENDER_LIGHTING_BODY_RVA`).
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn lighting_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn lighting_part_c_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_C_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

#[inline(never)]
extern "system" fn p11_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    P11_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    let body: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_P11_BODY_RVA)) };
    body(this_ptr, arg_u32)
}

extern "system" fn safe_free_phase(mgr: usize, phase: usize) -> u64 {
    if phase == (&raw const PART_A2_PHASE) as usize
        || phase == (&raw const PART_B_PHASE) as usize
        || phase == (&raw const PART_C_PHASE) as usize
        || phase == (&raw const P11_B_PHASE) as usize
        || phase == (&raw const P69_B_PHASE) as usize
        || phase == (&raw const P76_B_PHASE) as usize
        || phase == (&raw const P67_B_PHASE) as usize
        || phase == (&raw const P70_B_PHASE) as usize
        || phase == (&raw const P77_B_PHASE) as usize
        || phase == (&raw const P74_B_PHASE) as usize
    {
        // SAFETY: matches `0x4ea5b43: mov qword ptr [rax + 0x10e8], 0`.
        unsafe {
            let tls = read_tls_base();
            *((tls + 0x10E8) as *mut usize) = 0;
        }
        return 0;
    }
    let orig: extern "system" fn(usize, usize) -> u64 =
        unsafe { std::mem::transmute(ORIG_FREE_PHASE.load(Ordering::Acquire)) };
    orig(mgr, phase)
}

fn inject_lighting_split(list: usize, base: usize) -> (bool, bool, bool) {
    if list == 0 || !lighting_split_enabled() {
        return (false, false, false);
    }
    let want_3way = SPLIT_3WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_3way_enabled();
    let want_4way = want_3way && SPLIT_4WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_4way_enabled();
    let max_added = if want_4way { 3usize } else if want_3way { 2usize } else { 1usize };
    // SAFETY: single Render thread at entry of `run_phases(list)` before pops begin.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + max_added > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return (false, false, false);
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 4) as *const u32) == 0x8000_0000 {
            return (false, false, false);
        }

        let target_fn = resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA);
        let part_a2_addr = (&raw mut PART_A2_PHASE) as usize;
        let part_b_addr = (&raw mut PART_B_PHASE) as usize;
        let part_c_addr = (&raw mut PART_C_PHASE) as usize;
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == part_a2_addr || phase == part_b_addr || phase == part_c_addr {
                continue;
            }
            let dep_sem = (phase as *const usize).read();
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if dep_sem == 0 && fn_ptr == target_fn && phase_id == 1 {
                found_j = Some(j);
                break;
            }
        }
        let Some(lj) = found_j else {
            return (false, false, false);
        };

        let src_phase = entries.add((read_idx + 1 + lj) % 128).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();

        let a2_dil = if want_4way {
            lighting_dil_snapshot(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_STATE_PTR_RVA) as *const *const u8,
            )
        } else {
            None
        };
        let want_4way = a2_dil.is_some();
        let add_n = if want_4way { 3usize } else if want_3way { 2usize } else { 1usize };
        if let Some(dil) = a2_dil {
            PART_A2_DIL.store(dil, Ordering::Release);
            PART_A2_PHASE.dep_sem = 0;
            PART_A2_PHASE.fn_ptr = lighting_part_a2_entry as *const () as usize;
            PART_A2_PHASE.this_ptr = src_this;
            PART_A2_PHASE.arg_u32 = src_arg;
            PART_A2_PHASE.phase_id = 1;
        }
        PART_B_PHASE.dep_sem = 0;
        PART_B_PHASE.fn_ptr = lighting_part_b_entry as *const () as usize;
        PART_B_PHASE.this_ptr = src_this;
        PART_B_PHASE.arg_u32 = src_arg;
        PART_B_PHASE.phase_id = 1;
        if want_3way {
            PART_C_PHASE.dep_sem = 0;
            PART_C_PHASE.fn_ptr = lighting_part_c_entry as *const () as usize;
            PART_C_PHASE.this_ptr = src_this;
            PART_C_PHASE.arg_u32 = src_arg;
            PART_C_PHASE.phase_id = 1;
        }

        for j in (lj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + add_n) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        if want_4way {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_a2_addr);
            entries.add((read_idx + 1 + lj + 2) % 128).write(part_b_addr);
            entries.add((read_idx + 1 + lj + 3) % 128).write(part_c_addr);
        } else {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_b_addr);
            if want_3way {
                entries.add((read_idx + 1 + lj + 2) % 128).write(part_c_addr);
            }
        }
        write_ptr.write(((write_idx + add_n) % 128) as u32);
        count_ptr.write((count + add_n) as u32);
        light_sync_reset(want_4way && lighting_a1_sync_enabled());
        (true, want_3way, want_4way)
    }
}

fn inject_p11_split(list: usize, base: usize) -> bool {
    if list == 0 || !p11_split_enabled() {
        return false;
    }
    // SAFETY: single Render thread at entry of `run_phases(list)`.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + 1 > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return false;
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 0x0B * 4) as *const u32) == 0x8000_0000 {
            return false;
        }

        let target_fn = resolve_rva(base, rvadb::apps::SUBRENDER_P11_ENTRY_RVA);
        let p11_b_addr = (&raw mut P11_B_PHASE) as usize;
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == p11_b_addr {
                continue;
            }
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if fn_ptr == target_fn && phase_id == 0x0B {
                found_j = Some(j);
                break;
            }
        }
        let Some(pj) = found_j else {
            return false;
        };

        let src_phase = entries.add((read_idx + 1 + pj) % 128).read();
        let src_dep_sem = (src_phase as *const usize).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();
        let already_ready = if src_dep_sem == 0 {
            true
        } else {
            (*(src_dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) < 0
        };

        P11_B_PHASE.dep_sem = 0;
        P11_B_PHASE.fn_ptr = p11_part_b_entry as *const () as usize;
        P11_B_PHASE.this_ptr = src_this;
        P11_B_PHASE.arg_u32 = src_arg;
        P11_B_PHASE.phase_id = 0x0B;

        for j in (pj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + 1) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        entries.add((read_idx + 1 + pj + 1) % 128).write(p11_b_addr);
        write_ptr.write(((write_idx + 1) % 128) as u32);
        count_ptr.write((count + 1) as u32);
        p11_sync_reset(already_ready);
        true
    }
}

/// Generic 2-way injector for `RenderDrawBucket`-backed phases (`phase 69`,
/// `phase 76`, `phase 25`, `phase 24`). Inserts `part_b_phase` immediately after
/// the target phase in the row's ring so GPU command-list submission order stays
/// `[Part A, Part B]`.
fn inject_bucket_split(
    list: usize,
    base: usize,
    target_rva: usize,
    target_pid: u32,
    part_b_phase: *mut RagePhase,
    part_b_entry: usize,
    gate: &ReadyGate,
) -> bool {
    if list == 0 {
        return false;
    }
    // SAFETY: single Render thread at entry of `run_phases(list)` before pops begin.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + 1 > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return false;
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + (target_pid as usize) * 4) as *const u32) == 0x8000_0000 {
            return false;
        }

        let target_fn = base + target_rva;
        let part_b_addr = part_b_phase as usize;
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == part_b_addr {
                continue;
            }
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if fn_ptr == target_fn && phase_id == target_pid {
                found_j = Some(j);
                break;
            }
        }
        let Some(pj) = found_j else {
            return false;
        };

        let src_phase = entries.add((read_idx + 1 + pj) % 128).read();
        let src_dep_sem = (src_phase as *const usize).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();
        let already_ready = if src_dep_sem == 0 {
            true
        } else {
            (*(src_dep_sem as *const std::sync::atomic::AtomicI32)).load(Ordering::Acquire) < 0
        };

        (*part_b_phase).dep_sem = 0;
        (*part_b_phase).fn_ptr = part_b_entry;
        (*part_b_phase).this_ptr = src_this;
        (*part_b_phase).arg_u32 = src_arg;
        (*part_b_phase).phase_id = target_pid;

        for j in (pj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + 1) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        entries.add((read_idx + 1 + pj + 1) % 128).write(part_b_addr);
        write_ptr.write(((write_idx + 1) % 128) as u32);
        count_ptr.write((count + 1) as u32);
        gate.reset(already_ready);
        true
    }
}

#[inline]
fn ema_wants_split_vals(row_num: u64, a: u32, b: u32, was_split: bool, on_us: u32) -> bool {
    if row_num < 12 {
        return true;
    }
    let total = if was_split { a.saturating_add(b) } else { a };
    if was_split {
        total >= (on_us / 2)
    } else {
        total >= on_us
    }
}

#[inline]
fn ema_wants_split(row_num: u64, slot_a: usize, slot_b: usize, was_split: bool, on_us: u32) -> bool {
    ema_wants_split_vals(
        row_num,
        LPT_EMA_US[slot_a].load(Ordering::Relaxed),
        LPT_EMA_US[slot_b].load(Ordering::Relaxed),
        was_split,
        on_us,
    )
}

/// Updates the persistent split-state bit for an extended bucket-split phase
/// and preserves `EMA_A + EMA_B` continuity across transitions.
///
/// - `is_split == true` is invoked single-threaded in `on_run_phases_enter` when
///   `inject_bucket_split` succeeds (no race with Part B even when `already_ready`).
/// - `is_split == false` is invoked in `on_exec_enter` only when the phase
///   actually runs unsplit, so secondary rows omitting it never clobber hysteresis.
#[inline]
fn transition_ext_split(
    prev_mask: &AtomicU8,
    bit: u8,
    slot_a: &AtomicU32,
    slot_b: &AtomicU32,
    is_split: bool,
) {
    if is_split {
        if (prev_mask.fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
            let total = slot_a.load(Ordering::Relaxed);
            let half = total / 2;
            slot_a.store(half, Ordering::Relaxed);
            slot_b.store(total - half, Ordering::Relaxed);
        }
    } else if (prev_mask.fetch_and(!bit, Ordering::AcqRel) & bit) != 0 {
        let a = slot_a.load(Ordering::Relaxed);
        let b = slot_b.swap(0, Ordering::Relaxed);
        slot_a.store(a.saturating_add(b), Ordering::Relaxed);
    }
}

// Retail 1.0.2.1 `V4-E3` bucket-split audit of phases 15/14/65/17 (`0x0f/0x0e/0x41/0x11`):
// None of the four safely matches `inject_bucket_split` (do NOT force-split):
// - phase 15 (`0x0f`, wrapper `+0x004A_DB60`, body `+0x004A_DB70`, 0x27e B): 0 direct
//   `RenderDrawBucket` calls; delegates to `+0x017B_D7F0` (22.3 KiB, 171 callees, reaching
//   `RenderDrawBucket` only at depth 3 via `+0x032B_A140`) and performs non-atomic R/W of
//   shared global `byte [RVA 0x765A1C1]`.
// - phase 14 (`0x0e`, wrapper `+0x0130_4DD0`, body `+0x0130_4DE0`, 0xb19 B): composite
//   multi-stage pass (markers `0x70/0x7a/0x7c/0x7e`) interleaving 1 direct + indirect
//   `RenderDrawBucket` calls (`+0x0060_F880`, `+0x0060_ECF0 -> +0x0060_F260` [3x]) with
//   non-bucket passes and RT transitions (`+0x0262_3540`, `+0x0262_4310`, `+0x025D_0870`,
//   `+0x00A2_7D60`, `+0x025E_FCF0`, `+0x039F_1830`); needs a marker/inner-pass split.
// - phase 65 (`0x41`, wrapper `+0x0135_3D40`, body `+0x0135_3D50`, 0xc9e B): 3 direct
//   `RenderDrawBucket` calls, but unconditionally calls `grcContext::Clear` (`+0x050A_5E80`
//   at `+0x0135_3E53`, wiping Part A's depth/stencil), writes non-TLS `.bss` RVA `0x8527B50`
//   (12 direct RIP writes) + 2 immediate draws, and runs trailing pass `+0x0356_5230`.
// - phase 17 (`0x11`, wrapper `+0x00A8_DD00`, body `+0x00A8_DD10`, 0xc2 B): 0
//   `RenderDrawBucket` calls; dispatches non-bucket passes via `+0x00A8_DDE0` and
//   `+0x0292_73E0 -> +0x00D9_ECA0` (writes globals RVA `0x76B4500` / RVA `0x76B4591`).
pub(crate) fn on_run_phases_enter(list: usize) {
    on_row_begin();
    let row_num = ROW_COUNTER.fetch_add(1, Ordering::Relaxed);
    // Reset dynamic bucket work-stealing cursors once per row (<60 ns, 1 KiB).
    for group in &BUCKET_STEAL_CURSORS {
        for c in &group.0 {
            c.store(0, Ordering::Relaxed);
        }
    }
    let ext_prev = EXT_PREV_SPLIT_MASK.load(Ordering::Acquire);
    let base = LPT_BASE.load(Ordering::Acquire);
    let (split, split_3way, split_4way) = if base != 0 && SPLIT_INSTALLED.load(Ordering::Acquire) {
        inject_lighting_split(list, base)
    } else {
        (false, false, false)
    };
    let p11_split = if base != 0 && P11_SPLIT_INSTALLED.load(Ordering::Acquire) {
        inject_p11_split(list, base)
    } else {
        false
    };
    let bucket_ready = base != 0 && BUCKET_SPLIT_INSTALLED.load(Ordering::Acquire);
    let p69_split = if bucket_ready && p69_split_enabled() {
        inject_bucket_split(
            list,
            base,
            0x00DC_0120,
            0x45,
            &raw mut P69_B_PHASE,
            p69_part_b_entry as *const () as usize,
            &P69_GATE,
        )
    } else {
        false
    };
    let p76_split = if bucket_ready && p76_split_enabled() {
        inject_bucket_split(
            list,
            base,
            0x00F0_8D20,
            0x4C,
            &raw mut P76_B_PHASE,
            p76_part_b_entry as *const () as usize,
            &P76_GATE,
        )
    } else {
        false
    };
    let ext = bucket_ready && extended_bucket_splits_enabled();
    let p67_split = if ext
        && ema_wants_split(row_num, EMA_P67_A, EMA_P67_B, (ext_prev & EXT_BIT_P67) != 0, 800)
    {
        inject_bucket_split(
            list,
            base,
            0x00FD_2D80,
            0x43,
            &raw mut P67_B_PHASE,
            p67_part_b_entry as *const () as usize,
            &P67_GATE,
        )
    } else {
        false
    };
    let p74_split = if ext
        && ema_wants_split(row_num, EMA_P74_A, EMA_P74_B, (ext_prev & EXT_BIT_P74) != 0, 1_000)
    {
        inject_bucket_split(
            list,
            base,
            0x011C_E190,
            0x4A,
            &raw mut P74_B_PHASE,
            p74_part_b_entry as *const () as usize,
            &P74_GATE,
        )
    } else {
        false
    };
    let p70_split = if ext
        && ema_wants_split(row_num, EMA_P70_A, EMA_P70_B, (ext_prev & EXT_BIT_P70) != 0, 800)
    {
        inject_bucket_split(
            list,
            base,
            0x00DC_05C0,
            0x46,
            &raw mut P70_B_PHASE,
            p70_part_b_entry as *const () as usize,
            &P70_GATE,
        )
    } else {
        false
    };
    let p77_split = if ext
        && ema_wants_split(row_num, EMA_P77_A, EMA_P77_B, (ext_prev & EXT_BIT_P77) != 0, 800)
    {
        inject_bucket_split(
            list,
            base,
            0x00EC_9F30,
            0x4D,
            &raw mut P77_B_PHASE,
            p77_part_b_entry as *const () as usize,
            &P77_GATE,
        )
    } else {
        false
    };
    for (active, bit, slot_a, slot_b) in [
        (p67_split, EXT_BIT_P67, EMA_P67_A, EMA_P67_B),
        (p70_split, EXT_BIT_P70, EMA_P70_A, EMA_P70_B),
        (p77_split, EXT_BIT_P77, EMA_P77_A, EMA_P77_B),
        (p74_split, EXT_BIT_P74, EMA_P74_A, EMA_P74_B),
    ] {
        if active {
            transition_ext_split(&EXT_PREV_SPLIT_MASK, bit, &LPT_EMA_US[slot_a], &LPT_EMA_US[slot_b], true);
        }
    }
    SPLIT_ACTIVE_THIS_FRAME.store(split, Ordering::Release);
    SPLIT_3WAY_ACTIVE_THIS_FRAME.store(split_3way, Ordering::Release);
    SPLIT_4WAY_ACTIVE_THIS_FRAME.store(split_4way, Ordering::Release);
    P11_SPLIT_ACTIVE_THIS_FRAME.store(p11_split, Ordering::Release);
    P69_SPLIT_ACTIVE_THIS_FRAME.store(p69_split, Ordering::Release);
    P76_SPLIT_ACTIVE_THIS_FRAME.store(p76_split, Ordering::Release);
    P67_SPLIT_ACTIVE_THIS_FRAME.store(p67_split, Ordering::Release);
    P70_SPLIT_ACTIVE_THIS_FRAME.store(p70_split, Ordering::Release);
    P77_SPLIT_ACTIVE_THIS_FRAME.store(p77_split, Ordering::Release);
    P74_SPLIT_ACTIVE_THIS_FRAME.store(p74_split, Ordering::Release);
    let p15_count = unsafe { count_phase15_for_lighting_row(list, base) };
    P15_LIGHT_FENCE.arm_row(p15_count);
    larp_core::phase::run_phases_enter();
}

pub(crate) fn on_run_phases_exit() {
    P15_LIGHT_FENCE.disarm_row();
    SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    SPLIT_3WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    SPLIT_4WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P11_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P69_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P76_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P67_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P70_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P77_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P74_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    larp_core::phase::parity_finish_frame();
    larp_core::phase::run_phases_exit();
}

#[inline]
unsafe fn bind_static_cbv(base: usize, gctx: usize, id_rva: usize, cbv_rva: usize) {
    unsafe {
        let id = *((base + id_rva) as *const u16) as u32;
        if id == 0 {
            return;
        }
        let slot = (id >> 2) as usize;
        let cbv = (base + cbv_rva) as u64;
        let cell = (gctx + 0x5540 + slot * 8) as *mut u64;
        if cell.read() != cbv {
            cell.write(cbv);
            let dirty = (gctx + 0x20) as *mut u64;
            dirty.write(dirty.read() | (0x1000u64 << (id & 3)));
            let notify: extern "system" fn(usize, u32, u32) =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_NOTIFY_CBV_RVA));
            notify(gctx, id, 0);
            *((gctx + 0x70C0 + slot * 2) as *mut u16) = 0;
        }
    }
}

struct ByteCheck {
    name: &'static str,
    rva: usize,
    expected: &'static [u8],
}

/// Retail `1.0.2.1` (`0x15b5117` final `UnlockRT` before `0x15b5120`, plus
/// `0x15b4dd8..0x15b4e09` Part A2 `dil` predicate load and all three `test dil, dil`
/// uses replicated in `on_light_at_3f`; `01-vodka 6fe66ca`, `54-opex 56fe0a7` `#3666`).
const LIGHT_4WAY_TARGET_CHECKS: [ByteCheck; 6] = [
    ByteCheck {
        name: "lighting A1 final UnlockRT",
        rva: 0x015B_5117,
        expected: &[0x49, 0x8B, 0x4D, 0x00, 0xE8, 0x90, 0x29, 0x9F, 0x03],
    },
    ByteCheck {
        name: "lighting dil load",
        rva: 0x015B_4DD8,
        expected: &[
            0x48, 0x8B, 0x05, 0x91, 0x77, 0xA2, 0x07,
            0x48, 0x83, 0xB8, 0x48, 0x02, 0x00, 0x00, 0x00,
            0x40, 0x0F, 0x95, 0xC7,
            0x83, 0x78, 0x08, 0x00,
            0x40, 0x0F, 0x95, 0xC6,
        ],
    },
    ByteCheck { name: "lighting and dil, sil", rva: 0x015B_4E09, expected: &[0x40, 0x20, 0xF7] },
    ByteCheck { name: "lighting test dil 1", rva: 0x015B_57E8, expected: &[0x40, 0x84, 0xFF] },
    ByteCheck { name: "lighting test dil 2", rva: 0x015B_5875, expected: &[0x40, 0x84, 0xFF] },
    ByteCheck { name: "lighting test dil 3", rva: 0x015B_59EA, expected: &[0x40, 0x84, 0xFF] },
];

/// Retail `EndRenderTargets` (`0x4addf0`): clears `byte [rcx + 0x1237c]` from 1 to 0,
/// replicated in `on_p11_at_6d`.
const P11_END_RT_CHECK: [ByteCheck; 1] = [ByteCheck {
    name: "p11 end_rt",
    rva: 0x004A_DDF0,
    expected: &[
        0x80, 0xB9, 0x7C, 0x23, 0x01, 0x00, 0x01, 0x75, 0x07, 0xC6, 0x81, 0x7C, 0x23, 0x01, 0x00,
        0x00, 0xC3,
    ],
}];

unsafe fn verify_byte_checks(base: usize, checks: &[ByteCheck]) -> Result<(), String> {
    for check in checks {
        // SAFETY: caller passes the mapped image base covering `check.rva..check.rva + len`.
        let actual = unsafe {
            std::slice::from_raw_parts((base + check.rva) as *const u8, check.expected.len())
        };
        if actual != check.expected {
            return Err(format!(
                "{} at +{:#x} mismatched retail bytes",
                check.name, check.rva
            ));
        }
    }
    Ok(())
}

// The render thread publishes one predicate for each injected A2 task
// before phase fan-out (`57-larp-more-better af6892c`, #125).
static PART_A2_DIL: AtomicBool = AtomicBool::new(false);

/// Snapshots retail 1.0.2.1's `0x15b4dd8` lighting-state predicate (`dil`) via
/// volatile reads before the lighting fan-out. Returns `None` if the pointer is
/// null so the caller falls back cleanly from 4-way to 3-way split.
///
/// # Safety
/// `state` points to the readable `0x08FD_C570` lighting-state pointer slot (or
/// a test fixture with the same layout).
unsafe fn lighting_dil_snapshot(state: *const *const u8) -> Option<bool> {
    // SAFETY: mapped title global (or aligned test fixture).
    let p = unsafe { state.read_volatile() };
    if p.is_null() {
        return None;
    }
    // SAFETY: title initializes this object before queuing lighting and keeps it
    // live until render phases drain; `+0x248` and `+0x008` are aligned fields.
    let (shadow_state, lights) = unsafe {
        (p.add(0x248).cast::<u64>().read_volatile(), p.add(8).cast::<u32>().read_volatile())
    };
    Some(shadow_state != 0 && lights != 0)
}

#[cfg(test)]
#[inline]
unsafe fn read_light_a2_dil(ptr_slot: *const usize) -> usize {
    // SAFETY: forwarded to `lighting_dil_snapshot` with identical pointer layout.
    usize::from(unsafe { lighting_dil_snapshot(ptr_slot.cast()) }.unwrap_or(false))
}

/// Matches retail `0x4addf0` (`EndRenderTargets`): clears `gctx + 0x1237c`
/// from 1 to 0 when active so P11 Part A does not leak an open render-target
/// state flag on its worker context when jumping to epilog at Marker `0x6d`.
#[inline]
unsafe fn clear_p11_rt_active_flag(gctx: usize) {
    if gctx == 0 {
        return;
    }
    // SAFETY: caller passes a live worker `gctx` (or test buffer >= `0x1237d`).
    unsafe {
        let flag = (gctx + 0x1237C) as *mut u8;
        if flag.read() == 1 {
            flag.write(0);
        }
    }
}

extern "C" fn on_light_at_3f(this_ptr: usize, out_rdi: *mut usize) -> usize {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role != 2 && role != 3 && role != 4 {
        return 0;
    }
    if role == 4 && lighting_a1_sync_enabled() {
        light_wait_a1();
    }
    if role == 2 {
        // Belt-and-suspenders guard for `LF_RING=0` / `RING_LOCK` / `RECORD_ORDER=0`;
        // instant `has_bits` fast-path on `LF_RING=1` since `is_task_ready` already gates Part B.
        light_wait_part_a();
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        *((tls + 0x973) as *mut u8) = 1;
        *((tls + 0x974) as *mut u32) = 0;
        if role != 4 {
            *((tls + 0x9A0) as *mut u32) = 0;
            *((tls + 0x9A4) as *mut u8) = 1;
            *((tls + 0x9A5) as *mut u8) = 0;
        }
        let bind_gbuffers: extern "system" fn(usize) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_GBUFFERS_RVA));
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        if role != 4 {
            let bind_depth_srv: extern "system" fn() =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_DEPTH_SRV_RVA));
            let bind_cbv_1: extern "system" fn() =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_CBV_1_RVA));
            let bind_cbv_2: extern "system" fn() =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_CBV_2_RVA));
            let bind_gi_cbv: extern "system" fn() =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_GI_CBV_RVA));
            bind_depth_srv();
            bind_cbv_1();
            bind_cbv_2();
            bind_gi_cbv();
            if role == 3 && gctx != 0 {
                rebind_deferred_mirror_cbvs(base, gctx);
            }
        }
        // Part A2 (`0x15b5120..0x15b59ea`) tests `dil` captured before phase
        // fan-out (`PART_A2_DIL`, published by `inject_lighting_split`) three
        // times before `0x15b59ed: mov rdi, rbx`. Part B and Part C sit after
        // `0x15b59ed` and expect `rdi == rbx` (`this_ptr`).
        let target_rdi = if role == 4 {
            usize::from(PART_A2_DIL.load(Ordering::Acquire))
        } else {
            this_ptr
        };
        out_rdi.write(target_rdi);
    }
    match role {
        4 => resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_PART_A2_RVA),
        3 => resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_PART_C_RESUME_RVA),
        _ => resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_PART_B_RESUME_RVA),
    }
}

extern "C" fn on_light_at_5120() -> usize {
    if !SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
        return 0;
    }
    if TLS_LIGHT_ROLE.with(|c| c.get()) == 1 {
        light_signal_a1();
        return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
    }
    0
}

extern "C" fn on_light_at_49() -> usize {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role != 1 && role != 4 {
        return 0;
    }
    light_signal_part_a_done();
    LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84
}

extern "C" fn on_p11_at_58(this_ptr: usize) -> usize {
    if TLS_P11_ROLE.with(|c| c.get()) != 2 {
        return 0;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        let worker_idx = *((tls + 0x1294) as *const u8) as usize;
        let vp_ptr = this_ptr + 0x7C0 + worker_idx * 0x730;
        let set_vp: extern "system" fn(usize) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_SET_VP_RVA));
        let bind_g0: extern "system" fn(u32) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_G0_RVA));
        let bind_gbuffers: extern "system" fn(usize) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_GBUFFERS_RVA));
        let bind_depth_srv: extern "system" fn() =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_DEPTH_SRV_RVA));
        let bind_cbv_1: extern "system" fn() =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_CBV_1_RVA));
        let bind_cbv_2: extern "system" fn() =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_CBV_2_RVA));
        let bind_gi_cbv: extern "system" fn() =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_GI_CBV_RVA));
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        set_vp(vp_ptr);
        bind_g0(0);
        bind_depth_srv();
        bind_cbv_1();
        bind_cbv_2();
        bind_gi_cbv();
    }
    resolve_rva(base, rvadb::apps::SUBRENDER_P11_PART_B_RESUME_RVA)
}

extern "C" fn on_p11_at_6d() -> usize {
    if TLS_P11_ROLE.with(|c| c.get()) == 1 {
        // SAFETY: P11 Part A runs on a subrender worker with live TLS and `gctx`.
        unsafe {
            let tls = read_tls_base();
            let gctx = *((tls + 0x12A8) as *const usize);
            clear_p11_rt_active_flag(gctx);
        }
        return LPT_BASE.load(Ordering::Relaxed) + 0x0125_9375;
    }
    0
}

extern "C" fn on_light_at_63b4() -> usize {
    if !SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
        return 0;
    }
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 2 {
        light_signal_part_b_done();
        return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
    }
    if role == 3 {
        light_wait_part_c();
    }
    0
}

extern "system" fn light_at_47(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 1 || role == 4 {
        light_signal_past_46();
    }
    let f: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

extern "system" fn light_at_48(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 1 || role == 4 {
        light_signal_past_47();
    }
    let f: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

#[repr(C, align(16))]
struct DeferredMirrorConstants<T>(T);

fn deferred_mirror_flags(value: u32) -> DeferredMirrorConstants<[u32; 4]> {
    DeferredMirrorConstants([value, 0, 0, 0])
}

fn deferred_mirror_blend(
    [s0, s1, s2, s3, s6]: [f32; 5],
    dt: f32,
    mut get_tau: impl FnMut() -> f32,
    expf: impl Fn(f32) -> f32,
) -> DeferredMirrorConstants<[f32; 12]> {
    let s4 = expf(-dt / get_tau());
    let s5 = expf(dt / (get_tau() * -0.5));
    DeferredMirrorConstants([s0, s1, s2, s3, s6, 0.0, 0.0, 0.0, s4, s5, 0.0, 0.0])
}

/// Restores deferred-mirror UAV + CBV bindings on Part B's graphics context
/// after `49b` (`0x3298510`), fixing black planar/interior mirrors under split
/// lighting (`57-larp-more-better af6892c`, #22).
unsafe fn rebind_deferred_mirror_state(base: usize) {
    // SAFETY: called on a subrender worker with live title TLS and `gctx`.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        if gctx == 0 {
            return;
        }
        let bind_uav: extern "system" fn(usize, u8) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_BIND_MIRROR_UAV_RVA));
        bind_uav(gctx, 0);
        rebind_deferred_mirror_cbvs(base, gctx);
    }
}

/// Re-uploads and binds the two deferred-mirror constant buffers for retail
/// `1.0.2.1` on split-lighting workers (Part B and Part C; `57-larp-more-better af6892c`).
unsafe fn rebind_deferred_mirror_cbvs(base: usize, gctx: usize) {
    // SAFETY: retail 1.0.2.1 RVAs and non-null `gctx` on the active worker thread.
    unsafe {
        let upload_cbv: extern "system" fn(usize, u32, *const u8, usize) -> usize =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_UPLOAD_CBV_RVA));
        let notify_cbv: extern "system" fn(usize, u32, usize) =
            std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_NOTIFY_CBV_RVA));
        let bind_cbv = |id: u16, data: *const u8, len: usize| {
            let dst = upload_cbv(gctx, u32::from(id), data, len);
            notify_cbv(gctx, u32::from(id), dst);
            *((gctx + 0x70C0 + usize::from(id >> 2) * 2) as *mut u16) = 0;
        };

        let id0 = *(resolve_rva(base, rvadb::apps::SUBRENDER_MIRROR_CBV_ID0_RVA) as *const u16);
        if id0 != 0 {
            let flags = deferred_mirror_flags(
                *(resolve_rva(base, rvadb::apps::SUBRENDER_MIRROR_FLAGS_GLOBAL_RVA) as *const u32),
            );
            bind_cbv(id0, flags.0.as_ptr().cast(), size_of_val(&flags));
        }

        let id2 = *(resolve_rva(base, rvadb::apps::SUBRENDER_MIRROR_CBV_ID2_RVA) as *const u16);
        if id2 != 0 {
            let get_weights: extern "system" fn() -> *const f32 =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_MIRROR_GET_WEIGHTS_RVA));
            let get_tau: extern "system" fn() -> f32 =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_MIRROR_GET_TAU_RVA));
            let title_expf: extern "system" fn(f32) -> f32 =
                std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_TITLE_EXPF_RVA));
            let weights = get_weights().cast::<[f32; 5]>();
            if !weights.is_null() {
                let dt = *(resolve_rva(base, rvadb::apps::SUBRENDER_FRAME_DT_RVA) as *const f32);
                let blend = deferred_mirror_blend(*weights, dt, || get_tau(), |x| title_expf(x));
                bind_cbv(id2, blend.0.as_ptr().cast(), size_of_val(&blend));
            }
        }
    }
}

extern "system" fn light_at_49b(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let part_b = TLS_LIGHT_ROLE.with(|cell| cell.get()) == 2;
    if part_b {
        light_wait_part_a();
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    let f: extern "system" fn(usize, usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_LIGHT_49B_FN_RVA)) };
    let result = f(a, b, c, d);
    if part_b {
        // SAFETY: Part B worker thread with live TLS and `gctx`.
        unsafe { rebind_deferred_mirror_state(base) };
    }
    result
}

extern "system" fn light_at_4e(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(|c| c.get());
    if role == 2 || role == 3 {
        light_wait_at_4e(role);
    }
    let f: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

extern "system" fn light_parity_marker(ctx: usize, marker_id: u32) -> u64 {
    larp_core::phase::parity_set_marker(marker_id as u8);
    let orig: extern "system" fn(usize, u32) -> u64 =
        unsafe { std::mem::transmute(ORIG_MARKER_369A50.load(Ordering::Acquire)) };
    orig(ctx, marker_id)
}

unsafe extern "C" {
    fn larp_light_at_3f();
    fn larp_light_at_5120();
    fn larp_light_at_49();
    fn larp_light_at_63b4();
    fn larp_p11_at_58();
    fn larp_p11_at_6d();
}

std::arch::global_asm!(
    "
    .globl larp_light_at_3f
larp_light_at_3f:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x78
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    mov rcx, rbx
    lea rdx, [rsp + 0x60]
    call {on_3f}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    mov r10, [rsp + 0x60]
    add rsp, 0x78
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 8
    mov rdi, r10
    jmp rax

    .globl larp_light_at_5120
larp_light_at_5120:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_5120}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {target_5120}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    mov [rsp], rax
    ret

    .globl larp_light_at_49
larp_light_at_49:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_49}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    mov [rsp], rax
    ret

    .globl larp_light_at_63b4
larp_light_at_63b4:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_63b4}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {target_63b4}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    mov [rsp], rax
    ret

    .globl larp_p11_at_58
larp_p11_at_58:
    push rcx
    push rdx
    sub rsp, 0x28
    mov rcx, rdi
    call {on_p11_58}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    mov [rsp], rax
    ret

    .globl larp_p11_at_6d
larp_p11_at_6d:
    push rcx
    push rdx
    sub rsp, 0x28
    call {on_p11_6d}
    test rax, rax
    jnz 1f
    add rsp, 0x28
    pop rdx
    pop rcx
    mov rax, [rip + {marker_target}]
    jmp rax
1:
    add rsp, 0x28
    pop rdx
    pop rcx
    mov [rsp], rax
    ret
    ",
    on_3f = sym on_light_at_3f,
    on_5120 = sym on_light_at_5120,
    on_49 = sym on_light_at_49,
    on_63b4 = sym on_light_at_63b4,
    on_p11_58 = sym on_p11_at_58,
    on_p11_6d = sym on_p11_at_6d,
    marker_target = sym LIGHT_MARKER_TARGET,
    target_5120 = sym LIGHT_5120_TARGET,
    target_63b4 = sym LIGHT_63B4_TARGET,
);

/// Replaces `0x43c42ac: call 0x4e9b640` (`lock(queue_mutex)` in worker pop loop).
/// Promotes newly-ready heavy phases (`>= 3 ms` EMA) while preserving >= 2 FIFO
/// workers AND enforcing `REACH = 60` so the 64-slot handoff ring never deadlocks.
/// When `LARP_GUEST_ASYNC_BESIDE` is active, also acquires spare secondary async
/// contexts before returning `queue_mutex` locked (unlocking + waiting on
/// `WaitOnAddress` if only async jobs remain and all contexts are busy).
extern "system" fn lpt_worker_lock_and_pick(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    let lock_fn: extern "system" fn(usize) -> usize =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_LOCK_QUEUE_RVA)) };
    let unlock_fn: extern "system" fn(usize) -> usize =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_UNLOCK_QUEUE_RVA)) };
    let beside_on = crate::subrender::beside::is_active();
    let dyn_pop = lpt_dynamic_pop_enabled();

    if beside_on && base != 0 {
        loop {
            let res = lock_fn(mutex);
            // SAFETY: we exclusively hold `queue_mutex` right before `0x43c42b1` pops `slot0`.
            unsafe {
                let count = ((base + COUNT) as *const u32).read_volatile() as usize;
                if count == 0 || count > 120 {
                    return res;
                }
                let read_idx = ((base + TAKEN) as *const u32).read_volatile() as usize;
                let ring = (base + RING) as *mut usize;
                let slot0 = (read_idx + 1) & (RING_LEN - 1);
                let head_ptr = ring.add(slot0).read();
                if head_ptr == 0 {
                    return res;
                }
                let task_num = |ptr: usize| -> u32 {
                    (ptr.wrapping_sub(base + TASKS) / TASK_SIZE) as u32
                };
                let mut ring_cache = [(0usize, 0u32); RING_LEN];
                let mut min_num = u32::MAX;
                let mut max_num = 0u32;
                let mut min_async_num = u32::MAX;
                let mut valid_len = 0usize;
                for j in 0..count {
                    let ptr = ring.add((read_idx + 1 + j) & (RING_LEN - 1)).read();
                    if ptr == 0 {
                        break;
                    }
                    let num = task_num(ptr);
                    min_num = min_num.min(num);
                    max_num = max_num.max(num);
                    if crate::subrender::beside::task_needs_context(ptr as u64) {
                        min_async_num = min_async_num.min(num);
                    }
                    ring_cache[valid_len] = (ptr, num);
                    valid_len += 1;
                }
                if valid_len == 0 {
                    return res;
                }
                let all_in_reach = max_num.saturating_sub(min_num) < REACH;
                let mut chosen_j: Option<usize> = None;
                let mut chosen_num = 0u32;
                let mut chosen_needs = false;
                if dyn_pop {
                    let workers = WORKER_COUNT.load(Ordering::Relaxed).max(5);
                    let pop_idx = LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
                    let max_hoisted = workers.saturating_sub(2).max(1) as u32;
                    let allow_lpt = (pop_idx as usize) >= workers
                        && ACTIVE_DYN_HOISTED.load(Ordering::Acquire) < max_hoisted;
                    const DYN_HEAVY_US: u32 = 1_500;
                    let mut best_w = 0u32;
                    let mut best_j: Option<usize> = None;
                    let mut low_run_j: Option<usize> = None;
                    let mut low_run_num = u32::MAX;
                    for (idx, &(ptr, num)) in ring_cache[..valid_len].iter().enumerate() {
                        let needs = crate::subrender::beside::task_needs_context(ptr as u64);
                        let ok_ctx = !needs
                            || crate::subrender::beside::can_try_acquire(true, num == min_async_num);
                        if !ok_ctx {
                            continue;
                        }
                        if num < low_run_num {
                            low_run_num = num;
                            low_run_j = Some(idx);
                        }
                        if allow_lpt && (all_in_reach || num.saturating_sub(min_num) < REACH) {
                            let phase = (ptr as *const usize).read();
                            let (ready, w) = lpt_eval_phase(phase, base);
                            if ready && w > best_w && w >= DYN_HEAVY_US {
                                best_w = w;
                                best_j = Some(idx);
                            }
                        }
                    }
                    if let Some(j) = best_j.or(low_run_j) {
                        chosen_j = Some(j);
                        chosen_num = ring_cache[j].1;
                        chosen_needs =
                            crate::subrender::beside::task_needs_context(ring_cache[j].0 as u64);
                        if best_j.is_some() && j > 0 {
                            ACTIVE_DYN_HOISTED.fetch_add(1, Ordering::AcqRel);
                            TLS_DYN_HOISTED.with(|c| c.set(true));
                            DYN_HOIST_COUNT.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else {
                    for (idx, &(ptr, num)) in ring_cache[..valid_len].iter().enumerate() {
                        let needs = crate::subrender::beside::task_needs_context(ptr as u64);
                        let ok_ctx = !needs
                            || crate::subrender::beside::can_try_acquire(true, num == min_async_num);
                        if ok_ctx {
                            chosen_j = Some(idx);
                            chosen_num = num;
                            chosen_needs = needs;
                            break;
                        }
                    }
                }
                let Some(pick_j) = chosen_j else {
                    // Only async tasks remain and no context is free: release mutex while waiting.
                    unlock_fn(mutex);
                    crate::subrender::beside::wait_for_context(5);
                    continue;
                };
                if chosen_needs {
                    let Some(lease) =
                        crate::subrender::beside::try_acquire(chosen_num == min_async_num)
                    else {
                        unlock_fn(mutex);
                        crate::subrender::beside::wait_for_context(5);
                        continue;
                    };
                    crate::subrender::beside::stash_lease(lease);
                }
                if pick_j > 0 {
                    let pick_ptr = ring.add((read_idx + 1 + pick_j) & (RING_LEN - 1)).read();
                    for k in (1..=pick_j).rev() {
                        let src = (read_idx + 1 + k - 1) & (RING_LEN - 1);
                        let dst = (read_idx + 1 + k) & (RING_LEN - 1);
                        ring.add(dst).write(ring.add(src).read());
                    }
                    ring.add(slot0).write(pick_ptr);
                }
                return res;
            }
        }
    }

    let res = lock_fn(mutex);

    if base == 0 || !dyn_pop {
        return res;
    }

    // SAFETY: we exclusively hold `queue_mutex` right before `0x43c42b1` pops `ring[(read_idx + 1) & 127]`.
    unsafe {
        let count = ((base + COUNT) as *const u32).read_volatile() as usize;
        if count <= 1 || count > 120 {
            return res;
        }
        let read_idx = ((base + TAKEN) as *const u32).read_volatile() as usize;
        let ring = (base + RING) as *mut usize;
        let slot0 = (read_idx + 1) & (RING_LEN - 1);
        let head_ptr = ring.add(slot0).read();
        if head_ptr == 0 {
            return res;
        }

        let workers = WORKER_COUNT.load(Ordering::Relaxed).max(5);
        let pop_idx = LPT_WAVE_POPS.fetch_add(1, Ordering::Relaxed);
        if (pop_idx as usize) < workers {
            return res;
        }
        let max_hoisted = workers.saturating_sub(2).max(1) as u32;
        if ACTIVE_DYN_HOISTED.load(Ordering::Acquire) >= max_hoisted {
            return res;
        }

        let head_phase = (head_ptr as *const usize).read();
        let (head_ready, head_w) = lpt_eval_phase(head_phase, base);
        const DYN_HEAVY_US: u32 = 1_500;
        // Stage 3.4 unified scheduler fast path: when `subrender_order` already
        // sorted ready tasks longest-first with no unready/reach-clipped/dirty tasks
        // OR the head task is already ready & heavy, return in O(1) under `queue_mutex`!
        if ORDER_ACTIVE.load(Ordering::Relaxed)
            && head_ready
            && (crate::subrender_order::ring_is_clean_sorted() || head_w >= DYN_HEAVY_US)
        {
            return res;
        }

        let task_num = |ptr: usize| -> u32 {
            (ptr.wrapping_sub(base + TASKS) / TASK_SIZE) as u32
        };
        let mut ring_cache = [(0usize, 0u32); RING_LEN];
        let mut min_num = task_num(head_ptr);
        let mut max_num = min_num;
        let mut valid_len = 0usize;
        for j in 1..count {
            let ptr = ring.add((read_idx + 1 + j) & (RING_LEN - 1)).read();
            if ptr == 0 {
                break;
            }
            let num = task_num(ptr);
            min_num = min_num.min(num);
            max_num = max_num.max(num);
            ring_cache[valid_len] = (ptr, num);
            valid_len += 1;
        }

        let all_in_reach = max_num.saturating_sub(min_num) < REACH;
        let mut best_j = 0usize;
        let mut best_w = 0u32;
        for (idx, &(ptr, num)) in ring_cache[..valid_len].iter().enumerate() {
            if !all_in_reach && num.saturating_sub(min_num) >= REACH {
                continue;
            }
            let phase = (ptr as *const usize).read();
            let (ready, w) = lpt_eval_phase(phase, base);
            if ready && w > best_w {
                best_w = w;
                best_j = idx + 1;
            }
        }

        let should_hoist = best_j > 0 && ((!head_ready) || (best_w >= DYN_HEAVY_US && best_w > head_w));
        if should_hoist {
            let best_ptr = ring.add((read_idx + 1 + best_j) & (RING_LEN - 1)).read();
            for k in (1..=best_j).rev() {
                let src = (read_idx + 1 + k - 1) & (RING_LEN - 1);
                let dst = (read_idx + 1 + k) & (RING_LEN - 1);
                ring.add(dst).write(ring.add(src).read());
            }
            ring.add(slot0).write(best_ptr);
            ACTIVE_DYN_HOISTED.fetch_add(1, Ordering::AcqRel);
            TLS_DYN_HOISTED.with(|c| c.set(true));
            if !head_ready {
                DYN_UNREADY_SKIP.fetch_add(1, Ordering::Relaxed);
            } else {
                DYN_HOIST_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    res
}

/// Called right before `subrender_exec_task(task, gctx, async_ctx)` runs.
pub(crate) fn on_exec_enter(task: usize) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;
    let base = LPT_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    // Stage 3.4: Elevate each subrender worker thread ONCE at first task entry
    // instead of issuing 10x/frame `GetThreadPriority` + `SetThreadPriority` syscalls!
    if !TLS_WORKER_PRIO_INIT.with(|c| c.get()) {
        TLS_WORKER_PRIO_INIT.with(|c| c.set(true));
        if lighting_boost_enabled() || rt_phase_boost_enabled() {
            // SAFETY: raising our own worker thread priority once.
            unsafe {
                let h = GetCurrentThread();
                let old = GetThreadPriority(h);
                if old != THREAD_PRIORITY_ERROR_RETURN && old < THREAD_PRIORITY_ABOVE_NORMAL {
                    SetThreadPriority(h, THREAD_PRIORITY_ABOVE_NORMAL);
                }
            }
        }
    }
    let mut light_kind: u8 = 0;
    let mut p11_kind: u8 = 0;
    let mut bucket_kind: u8 = 0;
    let mut is_phase15 = false;
    let mut is_rt_bvh = false;
    let mut ema_slot: Option<usize> = None;
    let phase_log_on = larp_core::phase::enabled();
    let phase_log_start_us = if phase_log_on { larp_core::phase::now_us() } else { 0 };
    let mut phase_log_key: usize = 0;
    if task != 0 {
        // SAFETY: `task` is a live record in `[base + TASKS ..]`; `[task]` is the phase object.
        unsafe {
            let phase = (task as *const usize).read();
            if phase != 0 {
                let fn_ptr = ((phase + 0x08) as *const usize).read();
                let pid = ((phase + 0x1C) as *const u32).read();
                is_phase15 = pid == PHASE_ID_15;
                ema_slot = Some(lpt_ema_slot(phase, base, fn_ptr, pid));
                if phase_log_on {
                    phase_log_key = resolve_phase_log_key(phase, base, fn_ptr, pid);
                }
                if phase == (&raw const PART_A2_PHASE) as usize {
                    light_kind = 5;
                } else if phase == (&raw const PART_B_PHASE) as usize {
                    light_kind = 2;
                } else if phase == (&raw const PART_C_PHASE) as usize {
                    light_kind = 3;
                } else if phase == (&raw const P11_B_PHASE) as usize {
                    p11_kind = 2;
                } else if phase == (&raw const P69_B_PHASE) as usize {
                    bucket_kind = 2;
                } else if phase == (&raw const P76_B_PHASE) as usize {
                    bucket_kind = 4;
                } else if phase == (&raw const P67_B_PHASE) as usize {
                    bucket_kind = 12;
                } else if phase == (&raw const P70_B_PHASE) as usize {
                    bucket_kind = 14;
                } else if phase == (&raw const P77_B_PHASE) as usize {
                    bucket_kind = 16;
                } else if phase == (&raw const P74_B_PHASE) as usize {
                    bucket_kind = 18;
                } else {
                    let fn_rva = fn_ptr.wrapping_sub(base);
                    if fn_rva == 0x015B_4AA0 {
                        light_kind = if SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 1 } else { 4 };
                    } else if fn_rva == 0x0125_8AD0 {
                        p11_kind = if P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) { 1 } else { 3 };
                    } else if fn_rva == 0x00DC_0120 && P69_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                        bucket_kind = 1;
                    } else if fn_rva == 0x00F0_8D20 && P76_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                        bucket_kind = 3;
                    } else if fn_rva == 0x00FD_2D80 && pid == 0x43 {
                        if P67_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                            bucket_kind = 11;
                        } else {
                            transition_ext_split(&EXT_PREV_SPLIT_MASK, EXT_BIT_P67, &LPT_EMA_US[EMA_P67_A], &LPT_EMA_US[EMA_P67_B], false);
                        }
                    } else if fn_rva == 0x00DC_05C0 && pid == 0x46 {
                        if P70_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                            bucket_kind = 13;
                        } else {
                            transition_ext_split(&EXT_PREV_SPLIT_MASK, EXT_BIT_P70, &LPT_EMA_US[EMA_P70_A], &LPT_EMA_US[EMA_P70_B], false);
                        }
                    } else if fn_rva == 0x00EC_9F30 && pid == 0x4D {
                        if P77_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                            bucket_kind = 15;
                        } else {
                            transition_ext_split(&EXT_PREV_SPLIT_MASK, EXT_BIT_P77, &LPT_EMA_US[EMA_P77_A], &LPT_EMA_US[EMA_P77_B], false);
                        }
                    } else if fn_rva == 0x011C_E190 && pid == 0x4A {
                        if P74_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire) {
                            bucket_kind = 17;
                        } else {
                            transition_ext_split(&EXT_PREV_SPLIT_MASK, EXT_BIT_P74, &LPT_EMA_US[EMA_P74_A], &LPT_EMA_US[EMA_P74_B], false);
                        }
                    } else if pid == 0x4E && fn_rva == 0x0093_CD10 {
                        is_rt_bvh = true;
                    }
                }
            }
        }
    }
    let is_lighting = light_kind != 0;
    let rt_boost = is_rt_bvh && rt_phase_boost_enabled();
    let is_4way = SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    let prev_prio: Option<i32> = None;
    let mut enter_blocked_us = 0u64;
    if is_lighting || rt_boost {
        larp_hle::set_defer_heap_pass(true);
    }

    if is_lighting {
        if light_needs_p15_fence(
            light_kind,
            is_4way,
            lighting_a1_sync_enabled(),
            P15_LIGHT_FENCE.is_ready(),
        ) {
            let (_, p15_wait_us) = P15_LIGHT_FENCE.wait_bounded_timed(PHASE15_FENCE_MAX_WAIT_MS);
            enter_blocked_us = enter_blocked_us.saturating_add(p15_wait_us);
        }
        let tls_role = match light_kind {
            1 => 1,
            2 => 2,
            3 => 3,
            5 => 4,
            _ => 0,
        };
        TLS_LIGHT_ROLE.with(|c| c.set(tls_role));
        TLS_LIGHT_EPOCH.with(|c| c.set(LIGHT_SYNC.epoch()));
        if parity_phase_id() == 1 {
            let (parity_role, parity_start_marker) = if is_4way {
                match light_kind {
                    5 => (2, 0x46),
                    2 => (3, 0x49),
                    3 => (4, 0x49),
                    _ => (1, 0x3E),
                }
            } else {
                match light_kind {
                    2 => (2, 0x49),
                    3 => (3, 0x49),
                    _ => (1, 0x3E),
                }
            };
            larp_core::phase::parity_set_role(parity_role, parity_start_marker);
        }
    } else if p11_kind != 0 {
        if p11_kind == 1 {
            p11_signal_ready();
        } else if p11_kind == 2 {
            enter_blocked_us = enter_blocked_us.saturating_add(p11_wait_ready());
        }
        let p11_role = if p11_kind == 1 || p11_kind == 2 { p11_kind } else { 0 };
        TLS_P11_ROLE.with(|c| c.set(p11_role));
        if parity_phase_id() == 11 {
            let (pr, pm) = if p11_kind == 2 { (2, 0x6D) } else { (1, 0x58) };
            larp_core::phase::parity_set_role(pr, pm);
        }
    } else if bucket_kind != 0 {
        TLS_BUCKET_ORDINAL.with(|c| c.set(0));
        let dyn_steal = bucket_steal_enabled();
        let mode = |group: u8, part: u8| -> u8 {
            if dyn_steal { 0x80 | (part << 4) | group } else { 0x20 | part }
        };
        match bucket_kind {
            1 => { P69_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(mode(0, 0))); }
            2 => { enter_blocked_us = enter_blocked_us.saturating_add(P69_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(mode(0, 1))); }
            3 => { P76_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(mode(1, 0))); }
            4 => { enter_blocked_us = enter_blocked_us.saturating_add(P76_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(mode(1, 1))); }
            11 => { P67_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(mode(5, 0))); }
            12 => { enter_blocked_us = enter_blocked_us.saturating_add(P67_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(mode(5, 1))); }
            13 => { P70_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(mode(6, 0))); }
            14 => { enter_blocked_us = enter_blocked_us.saturating_add(P70_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(mode(6, 1))); }
            15 => { P77_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(mode(7, 0))); }
            16 => { enter_blocked_us = enter_blocked_us.saturating_add(P77_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(mode(7, 1))); }
            // Blend-ordered decals (`p74`): strictly deterministic sequential 2-way slice!
            17 => { P74_GATE.signal(); TLS_BUCKET_SPLIT.with(|c| c.set(0x20)); }
            18 => { enter_blocked_us = enter_blocked_us.saturating_add(P74_GATE.wait_timed()); TLS_BUCKET_SPLIT.with(|c| c.set(0x21)); }
            _ => {}
        }
    }

    TLS_SYNC_BLOCKED_US.with(|wait| wait.set(0));
    TLS_EXEC_FRAME.with(|c| {
        c.set(Some(ExecFrame {
            light_kind,
            p11_kind,
            bucket_kind,
            is_phase15,
            rt_boost,
            is_4way,
            ema_slot,
            prev_prio,
            enter_blocked_us,
            phase_log_start_us,
            phase_log_key,
        }));
    });
}

/// Called right after `subrender_exec_task` returns, with elapsed microseconds `dt_us`.
/// Returns wait-stripped `work_us` (`>= 1`) for `subrender_order::learn()`.
pub(crate) fn on_exec_exit(dt_us: u64) -> u32 {
    on_exec_exit_inner(dt_us, false)
}

fn on_exec_exit_inner(dt_us: u64, include_enter_wait: bool) -> u32 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let Some(frame) = TLS_EXEC_FRAME.with(|c| c.take()) else {
        TLS_SYNC_BLOCKED_US.with(|wait| wait.set(0));
        return dt_us.min(u64::from(u32::MAX)) as u32;
    };
    if frame.is_phase15 {
        P15_LIGHT_FENCE.signal_one_done();
    }
    // Exclude sync wait from LPT's work-duration EMA and `subrender_order::MICROS`;
    // otherwise blocked Part A2/B/C consumers look heavier than producers and create a convoy.
    // `run_wrapper` timestamps after `on_exec_enter`, so it strips only in-body waits
    // (`include_enter_wait == false`), avoiding double subtraction.
    let exec_blocked = TLS_SYNC_BLOCKED_US.with(|wait| wait.replace(0));
    let blocked = if include_enter_wait {
        exec_blocked.saturating_add(frame.enter_blocked_us)
    } else {
        exec_blocked
    };
    let (work_us, stripped_us) = strip_sync_wait_us(dt_us, blocked);
    if stripped_us > 0 {
        LPT_WAIT_STRIPPED_US.fetch_add(stripped_us, Ordering::Relaxed);
    }
    if let Some(slot) = frame.ema_slot {
        lpt_ema_update(slot, work_us.min(u64::from(u32::MAX)) as u32);
    }
    if frame.phase_log_start_us != 0 && larp_core::phase::enabled() {
        // SAFETY: cheap current Win32 thread ID for Gantt attribution.
        let tid = u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        larp_core::phase::subrender_task(
            tid,
            frame.phase_log_start_us,
            larp_core::phase::now_us(),
            frame.phase_log_key,
        );
    }

    let is_lighting = frame.light_kind != 0;
    if is_lighting {
        if frame.light_kind == 1 && frame.is_4way {
            // Idempotent backup release in case Part A1 took an early return before `0x015B_5120`.
            light_signal_a1();
        } else if (frame.light_kind == 1 && !frame.is_4way) || frame.light_kind == 5 {
            light_signal_part_a_done();
        } else if frame.light_kind == 2 {
            light_signal_part_b_done();
        }
        TLS_LIGHT_ROLE.with(|c| c.set(0));
        if parity_phase_id() == 1 {
            larp_core::phase::parity_set_role(0, 0);
        }
        if frame.light_kind == 1 || frame.light_kind == 4 {
            let stat_fr = LPT_WAIT_STAT_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
            if stat_fr.is_multiple_of(240) {
                let stripped_avg = LPT_WAIT_STRIPPED_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                let p15_wait_avg = LPT_STAT_P15_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                let p15_waits = LPT_STAT_P15_WAITS.swap(0, Ordering::Relaxed);
                let p11_wait_avg = LPT_STAT_P11_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                let a2_wait_avg = LPT_STAT_A2_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                let b_wait_avg = LPT_STAT_B_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                let c_wait_avg = LPT_STAT_C_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 240.0;
                tracing::info!(
                    lpt_wait_stripped_us = format_args!("{stripped_avg:.1}"),
                    p15_wait_us = format_args!("{p15_wait_avg:.1}"),
                    p15_wait_ms = format_args!("{:.3}", p15_wait_avg / 1000.0),
                    p15_waits,
                    p11_wait_us = format_args!("{p11_wait_avg:.1}"),
                    a2_wait_us = format_args!("{a2_wait_avg:.1}"),
                    b_wait_us = format_args!("{b_wait_avg:.1}"),
                    c_wait_us = format_args!("{c_wait_avg:.1}"),
                    "subrender_lpt: sync-wait strip stats (240fr avg/lighting-frame)"
                );
            }
        }
        if lighting_prof_enabled() && dt_us >= 1000 {
            if frame.light_kind == 5 {
                LIGHT_PROF_A2_US.fetch_add(dt_us, Ordering::Relaxed);
            } else if frame.light_kind == 2 {
                LIGHT_PROF_B_US.fetch_add(dt_us, Ordering::Relaxed);
            } else if frame.light_kind == 3 {
                LIGHT_PROF_C_US.fetch_add(dt_us, Ordering::Relaxed);
            } else {
                LIGHT_PROF_A_US.fetch_add(dt_us, Ordering::Relaxed);
                let fr = LIGHT_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = LIGHT_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let a2_ms = LIGHT_PROF_A2_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = LIGHT_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let c_ms = LIGHT_PROF_C_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wb_ms = LIGHT_PROF_B_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let wc_ms = LIGHT_PROF_C_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!(
                        "LIGHTING_SPLIT_PROF (120fr): partA1={a_ms:.2}ms partA2={a2_ms:.2}ms partB={b_ms:.2}ms(wait={wb_ms:.2}ms) partC={c_ms:.2}ms(wait4e={wc_ms:.2}ms)"
                    );
                }
            }
        }
        if let Some(old) = frame.prev_prio {
            unsafe { SetThreadPriority(GetCurrentThread(), old) };
        }
        larp_hle::set_defer_heap_pass(false);
    } else if frame.rt_boost {
        if let Some(old) = frame.prev_prio {
            unsafe { SetThreadPriority(GetCurrentThread(), old) };
        }
        larp_hle::set_defer_heap_pass(false);
    } else if frame.p11_kind != 0 {
        if frame.p11_kind == 1 {
            p11_signal_ready();
        }
        TLS_P11_ROLE.with(|c| c.set(0));
        if parity_phase_id() == 11 {
            larp_core::phase::parity_set_role(0, 0);
        }
        if lighting_prof_enabled() && dt_us >= 500 {
            if frame.p11_kind == 2 {
                P11_PROF_B_US.fetch_add(dt_us, Ordering::Relaxed);
            } else {
                P11_PROF_A_US.fetch_add(dt_us, Ordering::Relaxed);
                let fr = P11_PROF_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
                if fr % 120 == 0 {
                    let a_ms = P11_PROF_A_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    let b_ms = P11_PROF_B_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
                    tracing::info!("P11_SPLIT_PROF (120fr): p11A={a_ms:.2}ms p11B={b_ms:.2}ms");
                }
            }
        }
    } else if frame.bucket_kind != 0 {
        TLS_BUCKET_SPLIT.with(|c| c.set(0));
        TLS_BUCKET_ORDINAL.with(|c| c.set(0));
        match frame.bucket_kind {
            1 => P69_GATE.signal(),
            3 => P76_GATE.signal(),
            11 => P67_GATE.signal(),
            13 => P70_GATE.signal(),
            15 => P77_GATE.signal(),
            17 => P74_GATE.signal(),
            _ => {}
        }
    }

    if TLS_DYN_HOISTED.with(|c| c.replace(false)) {
        let _ = ACTIVE_DYN_HOISTED.fetch_update(Ordering::AcqRel, Ordering::Acquire, |v| {
            Some(v.saturating_sub(1))
        });
    }
    work_us.min(u64::from(u32::MAX)) as u32
}

/// Fallback wrapper for `0x43c430f: call 0x43c4370` installed ONLY when
/// `subrender_order` is disabled (`LARP_RECORD_ORDER=0`).
extern "system" fn fallback_exec_task(task: usize, gctx: usize, async_ctx: usize) -> u64 {
    let base = LPT_BASE.load(Ordering::Relaxed);
    let t0 = crate::subrender_order::rdtsc_now();
    on_exec_enter(task);
    let exec: extern "system" fn(usize, usize, usize) -> u64 =
        unsafe { std::mem::transmute(resolve_rva(base, rvadb::apps::SUBRENDER_EXEC_TASK_FN_RVA)) };
    let res = unsafe {
        crate::subrender::beside::exec_with_lease(
            base,
            task as u64,
            gctx as u64,
            async_ctx as u64,
            |t, g, a| exec(t as usize, g as usize, a as usize),
        )
    };
    let dt_us = u64::from(crate::subrender_order::tsc_delta_us(
        crate::subrender_order::rdtsc_now().saturating_sub(t0),
    ));
    let _ = on_exec_exit_inner(dt_us, true);
    res
}

/// Installs dynamic ready-aware pop (`0x43c42ac`), 4-way lighting split,
/// `phase=11` split, and RT `phase=78` boost. Call AFTER `subrender::recording_threads`
/// and `subrender_order::install`.
pub fn install(blake3_hex: &str, base: usize, threads: usize, order_active: bool) {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        return;
    };
    if s.run_phases != 0x043C_38A0 {
        return;
    }
    larp_core::phase::parity_init();
    let _ = crate::subrender_order::calibrate_tsc();
    LPT_BASE.store(base, Ordering::Release);
    WORKER_COUNT.store(threads.clamp(5, 16), Ordering::Release);
    ORDER_ACTIVE.store(order_active, Ordering::Release);
    if let Some(tls_idx) = larp_loader::title_tls_index() {
        TITLE_TLS_INDEX.store(tls_idx as usize, Ordering::Release);
    }
    LIGHT_MARKER_TARGET.store(
        resolve_rva(base, rvadb::apps::SUBRENDER_LIGHT_MARKER_FN_RVA),
        Ordering::Release,
    );
    LIGHT_5120_TARGET.store(
        resolve_rva(base, rvadb::apps::SUBRENDER_BIND_DEPTH_SRV_RVA),
        Ordering::Release,
    );
    LIGHT_63B4_TARGET.store(
        resolve_rva(base, rvadb::apps::SUBRENDER_LIGHT_63B4_TARGET_RVA),
        Ordering::Release,
    );

    // Ensure `run_phases` detour is active even when worker expansion stayed at 5 threads.
    let run_phases_ready = crate::subrender::ensure_run_phases_detour(s, base);

    const POP_LOCK_OLD: [u8; 5] = [0xE8, 0x8F, 0x73, 0xAD, 0x00];
    const EXEC_OLD: [u8; 5] = [0xE8, 0x5C, 0x00, 0x00, 0x00];
    // SAFETY: exact 5-byte `call rel32` sites verified on retail 1.0.2.1 before title runs.
    unsafe {
        if (lpt_dynamic_pop_enabled() || crate::subrender::beside::is_active())
            && !crate::subrender_order::lf_ring_active()
            && !crate::subrender_order::ready_owns_take_call()
        {
            if let Err(e) = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_POP_LOCK_CALL_RVA),
                &POP_LOCK_OLD,
                lpt_worker_lock_and_pick as *const () as usize,
            ) {
                tracing::warn!("subrender LPT: worker pop-lock hook not placed: {e}");
            }
        }
        if !order_active {
            if let Err(e) = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_EXEC_TASK_CALL_RVA),
                &EXEC_OLD,
                fallback_exec_task as *const () as usize,
            ) {
                tracing::warn!("subrender LPT: fallback exec hook not placed: {e}");
            }
        }
        if larp_core::phase::parity_active() {
            if let Err(e) = larp_loader::detour_found(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHT_MARKER_FN_RVA),
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHT_MARKER_END_RVA),
                light_parity_marker as *const () as usize,
                &ORIG_MARKER_369A50,
            ) {
                tracing::warn!("lighting parity: marker hook not placed: {e}");
            } else {
                tracing::info!("lighting parity: marker hook installed (phase={})", parity_phase_id());
            }
        }

        let want_bucket_splits = p69_split_enabled()
            || p76_split_enabled()
            || extended_bucket_splits_enabled();
        let need_free_hook = (lighting_split_enabled() || p11_split_enabled() || want_bucket_splits) && run_phases_ready;
        let free_ok = if need_free_hook {
            larp_loader::detour_found(
                resolve_rva(base, rvadb::apps::SUBRENDER_FREE_PHASE_FN_RVA),
                resolve_rva(base, rvadb::apps::SUBRENDER_FREE_PHASE_END_RVA),
                safe_free_phase as *const () as usize,
                &ORIG_FREE_PHASE,
            )
        } else {
            Ok(())
        };

        if lighting_split_enabled() && run_phases_ready {
            const AT_3F_OLD: [u8; 5] = [0xE8, 0xDA, 0x4E, 0xDB, 0xFE];
            const AT_5120_OLD: [u8; 5] = [0xE8, 0x4B, 0x7A, 0xB1, 0x03];
            const AT_47_OLD: [u8; 5] = [0xE8, 0x9D, 0x41, 0xDB, 0xFE];
            const AT_48_OLD: [u8; 5] = [0xE8, 0x37, 0x3E, 0xDB, 0xFE];
            const AT_49_OLD: [u8; 5] = [0xE8, 0xE5, 0x3D, 0xDB, 0xFE];
            const AT_49B_OLD: [u8; 5] = [0xE8, 0x04, 0x23, 0xCE, 0x01];
            const AT_63B4_OLD: [u8; 5] = [0xE8, 0x27, 0xBF, 0xD1, 0x03];
            const AT_4E_OLD: [u8; 5] = [0xE8, 0x01, 0x36, 0xDB, 0xFE];

            let h1 = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_3F_RVA),
                &AT_3F_OLD,
                larp_light_at_3f as *const () as usize,
            );
            let h2 = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_47_RVA),
                &AT_47_OLD,
                light_at_47 as *const () as usize,
            );
            let h3 = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_49_RVA),
                &AT_49_OLD,
                larp_light_at_49 as *const () as usize,
            );
            let h4 = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_49B_RVA),
                &AT_49B_OLD,
                light_at_49b as *const () as usize,
            );
            let h5 = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_4E_RVA),
                &AT_4E_OLD,
                light_at_4e as *const () as usize,
            );
            match (&free_ok, h1, h2, h3, h4, h5) {
                (Ok(()), Ok(()), Ok(()), Ok(()), Ok(()), Ok(())) => {
                    SPLIT_INSTALLED.store(true, Ordering::Release);
                    let h6 = larp_loader::call_site(
                        resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_48_RVA),
                        &AT_48_OLD,
                        light_at_48 as *const () as usize,
                    );
                    let h7 = larp_loader::call_site(
                        resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_CALL_AT_63B4_RVA),
                        &AT_63B4_OLD,
                        larp_light_at_63b4 as *const () as usize,
                    );
                    if h6.is_ok() && h7.is_ok() {
                        SPLIT_3WAY_INSTALLED.store(true, Ordering::Release);
                        let h8 = if lighting_split_4way_enabled() {
                            verify_byte_checks(base, &LIGHT_4WAY_TARGET_CHECKS)
                                .map_err(|e| tracing::warn!("lighting 4-way byte check failed: {e}"))
                                .and_then(|()| {
                                    larp_loader::call_site(
                                        resolve_rva(base, rvadb::apps::SUBRENDER_LIGHTING_PART_A2_RVA),
                                        &AT_5120_OLD,
                                        larp_light_at_5120 as *const () as usize,
                                    )
                                    .map_err(|e| tracing::warn!("lighting 4-way call_site failed: {e}"))
                                })
                        } else {
                            Err(())
                        };
                        if h8.is_ok() {
                            SPLIT_4WAY_INSTALLED.store(true, Ordering::Release);
                        }
                        tracing::info!(
                            "lighting split: installed (3-way={} 4-way={} sync={:?}: A1=0x3e..0x15b511b, A2=0x15b5120..0x48, B=0x49..0x4b, C=0x15b63ab..0x53)",
                            lighting_split_3way_enabled(),
                            h8.is_ok(),
                            lighting_3way_sync()
                        );
                    } else {
                        tracing::warn!("lighting split: 3-way hooks failed ({h6:?}, {h7:?}); falling back to 2-way");
                    }
                }
                res => {
                    tracing::warn!("lighting split: hook failed, disabled: {res:?}");
                }
            }
        }

        if p11_split_enabled() && run_phases_ready {
            const P11_AT_58_OLD: [u8; 5] = [0xE8, 0xE9, 0x0E, 0x11, 0xFF];
            const P11_AT_6D_OLD: [u8; 5] = [0xE8, 0x91, 0x09, 0x11, 0xFF];
            let p_bytes = verify_byte_checks(base, &P11_END_RT_CHECK);
            let p1 = p_bytes.as_ref().map(|_| ()).map_err(|e| e.clone()).and_then(|()| {
                larp_loader::call_site(
                    resolve_rva(base, rvadb::apps::SUBRENDER_P11_CALL_AT_58_RVA),
                    &P11_AT_58_OLD,
                    larp_p11_at_58 as *const () as usize,
                )
                .map_err(|e| e.to_string())
            });
            let p2 = p_bytes.as_ref().map(|_| ()).map_err(|e| e.clone()).and_then(|()| {
                larp_loader::call_site(
                    resolve_rva(base, rvadb::apps::SUBRENDER_P11_CALL_AT_6D_RVA),
                    &P11_AT_6D_OLD,
                    larp_p11_at_6d as *const () as usize,
                )
                .map_err(|e| e.to_string())
            });
            match (&free_ok, p1, p2) {
                (Ok(()), Ok(()), Ok(())) => {
                    P11_SPLIT_INSTALLED.store(true, Ordering::Release);
                    tracing::info!("phase=11 split: installed (Part A=0x58..0x6c, Part B=0x6d..0x6f)");
                }
                res => {
                    tracing::warn!("phase=11 split: hook failed, disabled: {res:?}");
                }
            }
        }

        if want_bucket_splits && run_phases_ready {
            let b_ok = larp_loader::detour_found(
                resolve_rva(base, rvadb::apps::SUBRENDER_RENDER_DRAW_BUCKET_FN_RVA),
                resolve_rva(base, rvadb::apps::SUBRENDER_RENDER_DRAW_BUCKET_END_RVA),
                render_draw_bucket_hook as *const () as usize,
                &ORIG_RENDER_DRAW_BUCKET,
            );
            match (&free_ok, b_ok) {
                (Ok(()), Ok(())) => {
                    BUCKET_SPLIT_INSTALLED.store(true, Ordering::Release);
                    tracing::info!(
                        "bucket splits: installed via RenderDrawBucket (0x04ff4760) — steal={} ext(p67/70/77/74)={} p69={} p76={}",
                        bucket_steal_enabled(),
                        extended_bucket_splits_enabled(),
                        p69_split_enabled(),
                        p76_split_enabled()
                    );
                }
                res => {
                    tracing::warn!("bucket splits: RenderDrawBucket hook failed, disabled: {res:?}");
                }
            }
        }

        if cfg!(feature = "tracy") || p78_profile_enabled() {
            const P78_3261FD0_OLD: [u8; 5] = [0xE8, 0x15, 0x25, 0xB7, 0x01];
            const P78_BUILD_A_OLD: [u8; 5] = [0xE8, 0xD1, 0xEC, 0xB6, 0x01];
            const P78_BUILD_B_OLD: [u8; 5] = [0xE8, 0x90, 0xEB, 0xB6, 0x01];
            let p78_par = {
                #[cfg(all(windows, target_arch = "x86_64"))]
                {
                    crate::p78_parallel::enabled()
                }
                #[cfg(not(all(windows, target_arch = "x86_64")))]
                {
                    false
                }
            };
            if p78_profile_enabled() && !p78_par {
                let _ = larp_loader::call_site(
                    resolve_rva(base, rvadb::apps::SUBRENDER_P78_CALL_BUCKET_FN_RVA),
                    &P78_3261FD0_OLD,
                    p78_prof_3261fd0 as *const () as usize,
                );
            }
            let _ = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_P78_CALL_BUILD_A_RVA),
                &P78_BUILD_A_OLD,
                p78_hook_build_a as *const () as usize,
            );
            let _ = larp_loader::call_site(
                resolve_rva(base, rvadb::apps::SUBRENDER_P78_CALL_BUILD_B_RVA),
                &P78_BUILD_B_OLD,
                p78_hook_build_b as *const () as usize,
            );
        }
    }
    let _ = rt_phase_boost_enabled();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_slice_covers_every_item_exactly_once() {
        for count in [0i32, 1, 2, 3, 4, 5, 7, 16, 17, 100, 1001] {
            let mut covered = vec![0u32; count.max(0) as usize];
            for part in 0..2 {
                let (start, len) = compute_bucket_slice(count, part, 2);
                for i in start..(start + len) {
                    covered[i as usize] += 1;
                }
            }
            assert!(
                covered.iter().all(|&c| c == 1),
                "count={count} coverage mismatch: {covered:?}"
            );
        }
    }

    #[test]
    fn ready_gate_lock_free_wait_and_wake() {
        let gate = std::sync::Arc::new(ReadyGate::new_ready());
        gate.reset(false);
        assert!(!gate.is_ready());
        let g2 = gate.clone();
        let handle = std::thread::spawn(move || {
            g2.wait();
            assert!(g2.is_ready());
        });
        std::thread::sleep(std::time::Duration::from_millis(2));
        gate.signal();
        handle.join().unwrap();
        assert!(gate.is_ready());
    }

    #[test]
    fn light_sync_lock_free_progressive_flags() {
        let sync = std::sync::Arc::new(LightSync::new_ready());
        let epoch = sync.reset(false);
        assert!(sync.has_bits(LIGHT_BIT_A1_READY));
        let s1 = sync.clone();
        let s2 = sync.clone();
        let t1 = std::thread::spawn(move || s1.wait(epoch, LIGHT_BIT_PAST_46));
        let t2 = std::thread::spawn(move || s2.wait(epoch, LIGHT_BIT_PART_A | LIGHT_BIT_PART_B));
        std::thread::sleep(std::time::Duration::from_millis(2));
        sync.signal(LIGHT_BIT_PAST_46);
        t1.join().unwrap();
        sync.signal(LIGHT_BIT_PART_A);
        sync.signal(LIGHT_BIT_PART_B);
        t2.join().unwrap();
    }

    #[test]
    fn lighting_a1_handoff_checks_final_unlock() {
        let unlock = &LIGHT_4WAY_TARGET_CHECKS[0];
        assert_eq!(unlock.rva + unlock.expected.len(), 0x015B_5120);
        let rel = i32::from_le_bytes(unlock.expected[5..].try_into().unwrap());
        assert_eq!(0x015B_5120usize.wrapping_add_signed(rel as isize), 0x04FA_7AB0);
        let mut bytes = unlock.expected.to_vec();
        bytes[5] ^= 1;
        let check = ByteCheck { rva: 0, ..*unlock };
        // SAFETY: `bytes` has the exact checked instruction length.
        assert!(unsafe { verify_byte_checks(bytes.as_ptr() as usize, &[check]) }.is_err());
    }

    #[test]
    fn lighting_a1_handoff_resets_and_does_not_release_past46() {
        let sync = std::sync::Arc::new(LightSync::new_ready());
        let _ = sync.reset(false);
        assert!(sync.has_bits(LIGHT_BIT_A1_READY));
        let epoch = sync.reset(true);
        assert!(!sync.has_bits(LIGHT_BIT_A1_READY));
        let waiter_sync = sync.clone();
        let waiter = std::thread::spawn(move || {
            waiter_sync.wait(epoch, LIGHT_BIT_A1_READY);
            assert!(waiter_sync.has_bits(LIGHT_BIT_A1_READY));
        });
        std::thread::sleep(std::time::Duration::from_millis(2));
        sync.signal(LIGHT_BIT_A1_READY);
        sync.signal(LIGHT_BIT_A1_READY); // idempotent exit backup
        waiter.join().unwrap();
        assert!(!sync.has_bits(LIGHT_BIT_PAST_46));
        assert!(!sync.has_bits(LIGHT_BIT_PART_A));
    }

    #[test]
    fn part_b_requires_part_a_completion_not_past46_or_past47() {
        let sync = std::sync::Arc::new(LightSync::new_ready());
        let epoch = sync.reset(false);
        assert!(!part_b_ready_bits(&sync));
        sync.signal(LIGHT_BIT_PAST_46);
        assert!(!part_b_ready_bits(&sync), "Part B must not start at Past46");
        sync.signal(LIGHT_BIT_PAST_47);
        assert!(!part_b_ready_bits(&sync), "Part B must not start at Past47");
        let waiter_sync = sync.clone();
        let waiter = std::thread::spawn(move || {
            waiter_sync.wait(epoch, LIGHT_BIT_PART_A);
            assert!(part_b_ready_bits(&waiter_sync));
        });
        std::thread::sleep(std::time::Duration::from_millis(2));
        sync.signal(LIGHT_BIT_PART_A);
        waiter.join().unwrap();
        assert!(part_b_ready_bits(&sync));
    }

    #[test]
    fn dynamic_bucket_stealing_covers_every_item_exactly_once() {
        use std::sync::Arc;
        for count in [48i32, 49, 100, 333, 1001] {
            let cursor = Arc::new(AtomicI32::new(0));
            let covered: Arc<Vec<AtomicU32>> =
                Arc::new((0..count as usize).map(|_| AtomicU32::new(0)).collect());
            let chunk = steal_chunk_size(count);
            let mut handles = Vec::new();
            for _ in 0..2 {
                let c = cursor.clone();
                let cov = covered.clone();
                handles.push(std::thread::spawn(move || loop {
                    let start = c.fetch_add(chunk, Ordering::Relaxed);
                    if start >= count {
                        break;
                    }
                    let len = (count - start).min(chunk);
                    for i in start..(start + len) {
                        cov[i as usize].fetch_add(1, Ordering::Relaxed);
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            assert!(
                covered.iter().all(|x| x.load(Ordering::Relaxed) == 1),
                "dynamic steal mismatch for count={count}"
            );
        }
    }

    #[test]
    fn three_way_sync_defaults_to_past46_and_parses_overrides() {
        assert_eq!(parse_three_way_sync(None), ThreeWaySync::Past46);
        assert_eq!(parse_three_way_sync(Some("")), ThreeWaySync::Past46);
        assert_eq!(parse_three_way_sync(Some("unknown")), ThreeWaySync::Past46);
        assert_eq!(parse_three_way_sync(Some("none")), ThreeWaySync::None);
        assert_eq!(parse_three_way_sync(Some("0")), ThreeWaySync::None);
        assert_eq!(parse_three_way_sync(Some("off")), ThreeWaySync::None);
        assert_eq!(parse_three_way_sync(Some("past46")), ThreeWaySync::Past46);
        assert_eq!(parse_three_way_sync(Some("47")), ThreeWaySync::Past47);
        assert_eq!(parse_three_way_sync(Some("full")), ThreeWaySync::Full);
    }

    #[test]
    fn read_light_a2_dil_matches_retail_predicate() {
        let mut obj = [0u8; 0x260];
        let mut slot = 0usize;
        unsafe {
            assert_eq!(read_light_a2_dil(&slot), 0);
            slot = obj.as_mut_ptr() as usize;
            assert_eq!(read_light_a2_dil(&slot), 0);
            *((obj.as_mut_ptr().add(0x248)) as *mut u64) = 1;
            assert_eq!(read_light_a2_dil(&slot), 0);
            *((obj.as_mut_ptr().add(0x008)) as *mut u32) = 1;
            assert_eq!(read_light_a2_dil(&slot), 1);
            *((obj.as_mut_ptr().add(0x248)) as *mut u64) = 0;
            assert_eq!(read_light_a2_dil(&slot), 0);
        }
    }

    #[test]
    fn clear_p11_rt_active_flag_clears_only_one() {
        let mut gctx = vec![0u8; 0x12380];
        let base = gctx.as_mut_ptr() as usize;
        unsafe {
            clear_p11_rt_active_flag(0);
            gctx[0x1237C] = 1;
            clear_p11_rt_active_flag(base);
            assert_eq!(gctx[0x1237C], 0);
            gctx[0x1237C] = 2;
            clear_p11_rt_active_flag(base);
            assert_eq!(gctx[0x1237C], 2);
        }
    }

    #[test]
    fn steal_group_is_cacheline_aligned() {
        assert_eq!(std::mem::align_of::<StealGroup>(), 64);
        assert!(std::mem::size_of::<StealGroup>() >= STEAL_MAX_CALLS * 4);
        assert_eq!(std::mem::size_of::<StealGroup>() % 64, 0);
        let p0 = (&raw const BUCKET_STEAL_CURSORS[0]) as usize;
        let p1 = (&raw const BUCKET_STEAL_CURSORS[1]) as usize;
        assert_eq!(p0 % 64, 0);
        assert_eq!((p1 - p0) % 64, 0);
    }

    #[test]
    fn ext_split_hysteresis_and_ema_continuity() {
        let mask = AtomicU8::new(0);
        let a = AtomicU32::new(1000);
        let b = AtomicU32::new(250); // stale value from earlier split
        // Warmup rows always split.
        assert!(ema_wants_split_vals(0, 0, 0, false, 800));
        assert!(ema_wants_split_vals(11, 100, 0, false, 800));
        // Unsplit requires `a >= on_us` (ignores stale `b`).
        assert!(!ema_wants_split_vals(20, 750, 250, false, 800));
        assert!(ema_wants_split_vals(20, 800, 0, false, 800));
        // Transition unsplit -> split divides `a` cleanly across `a` and `b`.
        transition_ext_split(&mask, EXT_BIT_P67, &a, &b, true);
        assert_eq!(mask.load(Ordering::Relaxed), EXT_BIT_P67);
        assert_eq!((a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)), (500, 500));
        // While split, `a + b` must stay `>= on_us / 2` (no oscillation at 1000 us or 450 us).
        assert!(ema_wants_split_vals(21, 500, 500, true, 800));
        assert!(ema_wants_split_vals(22, 225, 225, true, 800));
        assert!(!ema_wants_split_vals(23, 199, 200, true, 800));
        // Re-entering split is idempotent.
        a.store(300, Ordering::Relaxed);
        b.store(320, Ordering::Relaxed);
        transition_ext_split(&mask, EXT_BIT_P67, &a, &b, true);
        assert_eq!((a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)), (300, 320));
        // Transition split -> unsplit merges `a + b` into `a` and clears `b`.
        transition_ext_split(&mask, EXT_BIT_P67, &a, &b, false);
        assert_eq!(mask.load(Ordering::Relaxed), 0);
        assert_eq!((a.load(Ordering::Relaxed), b.load(Ordering::Relaxed)), (620, 0));
        // Other phase bits stay isolated.
        transition_ext_split(&mask, EXT_BIT_P74, &a, &b, true);
        transition_ext_split(&mask, EXT_BIT_P67, &a, &b, false);
        assert_eq!(mask.load(Ordering::Relaxed), EXT_BIT_P74);
    }

    #[test]
    fn lighting_dil_snapshot_returns_none_on_null() {
        let null_state: *const u8 = std::ptr::null();
        // SAFETY: `null_state` is a valid aligned pointer holding null.
        assert_eq!(unsafe { lighting_dil_snapshot(&raw const null_state) }, None);
    }

    #[test]
    fn deferred_mirror_cbv_layout_and_blend() {
        let flags = deferred_mirror_flags(0x1234_5678);
        assert_eq!(size_of_val(&flags), 16);
        assert_eq!(flags.0.as_ptr().align_offset(16), 0);
        assert_eq!(flags.0, [0x1234_5678, 0, 0, 0]);

        let weights = [0.125, 0.25, 0.5, 1.0, 2.0];
        let mut taus = [4.0, 2.0].into_iter();
        let blend = deferred_mirror_blend(weights, 1.0, || taus.next().unwrap(), f32::exp);
        assert_eq!(taus.next(), None);
        assert_eq!(size_of_val(&blend), 48);
        assert_eq!(blend.0.as_ptr().align_offset(16), 0);
        assert_eq!(&blend.0[..5], &weights);
        assert_eq!(&blend.0[5..8], &[0.0; 3]);
        assert_eq!(blend.0[8], (-0.25_f32).exp());
        assert_eq!(blend.0[9], (-1.0_f32).exp());
        assert_eq!(&blend.0[10..], &[0.0; 2]);
    }

    #[test]
    fn phase15_light_fence_orders_light_after_phase15_with_zero_stall_when_done() {
        let fence = std::sync::Arc::new(Phase15LightFence::new_ready());
        // Unarmed row (Phase 15 absent): instant zero-stall pass.
        assert!(fence.wait_bounded(10));
        assert_eq!(fence.stats(), (0, 0));

        // Armed with 2 Phase 15 tasks: light must wait until BOTH finish.
        fence.arm_row(2);
        assert!(fence.is_armed());
        assert!(!fence.is_ready());
        let order = std::sync::Arc::new(AtomicU32::new(0));
        let f_light = fence.clone();
        let ord_light = order.clone();
        let light = std::thread::spawn(move || {
            assert!(f_light.wait_bounded(500));
            assert_eq!(
                ord_light.load(Ordering::Acquire),
                2,
                "light task must never overtake Phase 15"
            );
        });
        let wait_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while fence.waiters.load(Ordering::Acquire) == 0
            && std::time::Instant::now() < wait_deadline
        {
            std::thread::yield_now();
        }
        assert!(
            fence.waiters.load(Ordering::Acquire) > 0,
            "light thread must enter Phase15LightFence wait before Phase 15 signals"
        );
        order.store(1, Ordering::Release);
        fence.signal_one_done();
        assert!(!fence.is_ready(), "first of two Phase 15 tasks must not release light");
        std::thread::sleep(std::time::Duration::from_millis(2));
        order.store(2, Ordering::Release);
        fence.signal_one_done();
        light.join().unwrap();
        assert!(fence.is_ready());
        assert_eq!(fence.stats(), (1, 1));

        // Zero-stall fast path once Phase 15 is already complete.
        assert!(fence.wait_bounded(10));
        assert_eq!(fence.stats(), (2, 1));

        // Bounded timeout prevents deadlock if Phase 15 never signals.
        fence.arm_row(1);
        assert!(!fence.wait_bounded(10));
        assert_eq!(fence.stats(), (3, 2));
        fence.disarm_row();
        assert!(!fence.is_armed());
        assert!(fence.is_ready());
    }

    #[test]
    fn phase15_row_scan_arms_only_when_enabled_alongside_lighting() {
        let fake_img = 0x1_0000_0000usize;
        let light_fn = resolve_rva(fake_img, rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA);
        let mut p15 = RagePhase {
            dep_sem: 0,
            fn_ptr: fake_img.wrapping_add(0x1234),
            this_ptr: 0,
            arg_u32: 0,
            phase_id: PHASE_ID_15,
            _pad: [0; 4],
        };
        let mut light = RagePhase {
            dep_sem: 0,
            fn_ptr: light_fn,
            this_ptr: 0,
            arg_u32: 0,
            phase_id: 1,
            _pad: [0; 4],
        };
        let mut flags = [0u32; 32];
        let mut list = vec![0u8; 0x540];
        let put_usize = |buf: &mut [u8], off: usize, v: usize| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let p15_addr = (&raw mut p15) as usize;
        let light_addr = (&raw mut light) as usize;
        put_usize(&mut list, 0x530, flags.as_mut_ptr() as usize);
        put_u32(&mut list, 0x454, 0); // read_idx = 0
        put_u32(&mut list, 0x458, 2); // count = 2
        put_usize(&mut list, 0x50 + 8, light_addr);
        put_usize(&mut list, 0x50 + 16, p15_addr);

        assert_eq!(unsafe { count_phase15_for_lighting_row(list.as_ptr() as usize, fake_img) }, 1);
        // Disabled Phase 15 (`0x8000_0000`) must not arm the fence.
        flags[PHASE_ID_15 as usize] = 0x8000_0000;
        assert_eq!(unsafe { count_phase15_for_lighting_row(list.as_ptr() as usize, fake_img) }, 0);
        // Enabled Phase 15 without lighting must not arm the fence.
        flags[PHASE_ID_15 as usize] = 0;
        put_u32(&mut list, 0x458, 1);
        put_usize(&mut list, 0x50 + 8, p15_addr);
        assert_eq!(unsafe { count_phase15_for_lighting_row(list.as_ptr() as usize, fake_img) }, 0);
    }

    #[test]
    fn strip_sync_wait_us_subtracts_and_clamps_without_underflow() {
        assert_eq!(strip_sync_wait_us(0, 0), (1, 0));
        assert_eq!(strip_sync_wait_us(0, 500), (1, 0));
        assert_eq!(strip_sync_wait_us(500, 0), (500, 0));
        assert_eq!(strip_sync_wait_us(500, 200), (300, 200));
        assert_eq!(strip_sync_wait_us(500, 500), (1, 499));
        assert_eq!(strip_sync_wait_us(500, 9_999), (1, 499));

        TLS_SYNC_BLOCKED_US.with(|w| w.set(0));
        record_sync_wait_us(1_200);
        record_sync_wait_us(800);
        let drained = TLS_SYNC_BLOCKED_US.with(|w| w.replace(0));
        assert_eq!(drained, 2_000);
        assert_eq!(TLS_SYNC_BLOCKED_US.with(|w| w.get()), 0);
        assert_eq!(strip_sync_wait_us(1_500, drained), (1, 1_499));
    }

    #[test]
    fn phase_log_key_maps_split_phases_to_sentinels_and_keeps_guest_rvas() {
        let fake_guest_base = 0x0000_01FC_4000_0000usize;
        let fake_rust_fn = 0x0000_0000_01FC_1C90usize; // < base, would wrap without sentinel!
        let cases = [
            ((&raw const PART_A2_PHASE) as usize, 1u32, PHASE_LOG_SENTINEL_PART_A2),
            ((&raw const PART_B_PHASE) as usize, 1u32, PHASE_LOG_SENTINEL_PART_B),
            ((&raw const PART_C_PHASE) as usize, 1u32, PHASE_LOG_SENTINEL_PART_C),
            ((&raw const P11_B_PHASE) as usize, 0x0Bu32, PHASE_LOG_SENTINEL_P11_B),
            ((&raw const P67_B_PHASE) as usize, 0x43u32, PHASE_LOG_SENTINEL_P67_B),
            ((&raw const P69_B_PHASE) as usize, 0x45u32, PHASE_LOG_SENTINEL_P69_B),
            ((&raw const P70_B_PHASE) as usize, 0x46u32, PHASE_LOG_SENTINEL_P70_B),
            ((&raw const P74_B_PHASE) as usize, 0x4Au32, PHASE_LOG_SENTINEL_P74_B),
            ((&raw const P76_B_PHASE) as usize, 0x4Cu32, PHASE_LOG_SENTINEL_P76_B),
            ((&raw const P77_B_PHASE) as usize, 0x4Du32, PHASE_LOG_SENTINEL_P77_B),
        ];
        let mut seen = std::collections::HashSet::new();
        for (phase_addr, pid, sentinel) in cases {
            assert!((0xF000_0000..=0xF000_FFFF).contains(&sentinel));
            assert!(seen.insert(sentinel), "duplicate sentinel {sentinel:#x}");
            let key = resolve_phase_log_key(phase_addr, fake_guest_base, fake_rust_fn, pid);
            assert_eq!((key >> 40) & 0xFFFF, pid as usize);
            assert_eq!(key & 0xFF_FFFF_FFFF, sentinel);
        }
        // Real guest phase pointer keeps exact guest RVA.
        let guest_rva: usize = 0x015B_4AA0;
        let guest_fn = fake_guest_base.wrapping_add(guest_rva);
        let guest_key = resolve_phase_log_key(0xDEAD_BEEF, fake_guest_base, guest_fn, 1);
        assert_eq!(guest_key, (1usize << 40) | guest_rva);
    }

    #[test]
    fn light_needs_p15_fence_only_on_owner_or_unready_early_part_c() {
        for is_4way in [false, true] {
            for a1_sync in [false, true] {
                for p15_ready in [false, true] {
                    assert!(light_needs_p15_fence(1, is_4way, a1_sync, p15_ready));
                    assert!(light_needs_p15_fence(4, is_4way, a1_sync, p15_ready));
                    assert!(!light_needs_p15_fence(2, is_4way, a1_sync, p15_ready));
                    assert_eq!(
                        light_needs_p15_fence(5, is_4way, a1_sync, p15_ready),
                        !(is_4way && a1_sync),
                        "A2 fence mismatch for is_4way={is_4way} a1_sync={a1_sync} p15_ready={p15_ready}"
                    );
                    assert_eq!(
                        light_needs_p15_fence(3, is_4way, a1_sync, p15_ready),
                        !p15_ready,
                        "C fence mismatch for p15_ready={p15_ready}"
                    );
                    assert!(!light_needs_p15_fence(0, is_4way, a1_sync, p15_ready));
                }
            }
        }
    }

    #[test]
    fn is_lighting_phase_ptr_handles_zero_base_and_split_phases() {
        let fake_img = 0x1_0000_0000usize;
        let light_fn = resolve_rva(fake_img, rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA);
        let light_phase = RagePhase {
            dep_sem: 0,
            fn_ptr: light_fn,
            this_ptr: 0,
            arg_u32: 0,
            phase_id: 1,
            _pad: [0; 4],
        };
        let other_phase = RagePhase {
            dep_sem: 0,
            fn_ptr: rvadb::apps::SUBRENDER_LIGHTING_ENTRY_RVA,
            this_ptr: 0,
            arg_u32: 0,
            phase_id: 2,
            _pad: [0; 4],
        };
        unsafe {
            assert!(!is_lighting_phase_ptr(0, fake_img));
            assert!(is_lighting_phase_ptr((&raw const PART_A2_PHASE) as usize, 0));
            assert!(is_lighting_phase_ptr((&raw const PART_B_PHASE) as usize, 0));
            assert!(is_lighting_phase_ptr((&raw const PART_C_PHASE) as usize, 0));
            assert!(!is_lighting_phase_ptr((&raw const other_phase) as usize, 0));
            assert!(is_lighting_phase_ptr((&raw const light_phase) as usize, fake_img));
            assert!(!is_lighting_phase_ptr((&raw const other_phase) as usize, fake_img));
        }
    }
}
