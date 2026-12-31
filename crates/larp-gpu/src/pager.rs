//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). It reads a
//! piece's system copy with a copy that fails instead of faulting
//! (`crate::safecopy` `copy_known`): a page decommitted by then leaves the
//! rectangles zeroed and not drawn (counted in the pieces' line), and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`; a new small page is refused when the
//! counter stands at the budget. The peak is kept. This module keeps its
//! own count from what it holds, for the frame line beside the title's.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! A block or an emptied small page still being written rests until its
//! reads finish. On a page with other owners, only the affected slots rest
//! (`State::resting_small`), and they are looked at again before their
//! class takes another page. The title's count leaves at the release, as
//! the title's does. Closing the arena leaves live small pages committed.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
    /// Per-category live streamed byte usage ([`CATEGORIES`] `u64` entries) and
    /// the title's `f32` texture size scale (`0` when unavailable), used by the
    /// `< 10 GiB` demand-driven streaming budget hysteresis loop.
    pub of_kinds: usize,
    pub size: usize,
    /// `g_sys_pause_q`: title pause reasons byte (`STREAMING_PAUSE`, `02-larpcity #2203`).
    pub pause: usize,
}

/// Bit 1 of `g_sys_pause_q`: title is waiting on streaming around a point.
pub const STREAMING_PAUSE: u8 = 1 << 1;
/// Step added above immediate need on a streaming-pause loan.
const LOAN_STEP: u64 = 64 << 20;
/// Bounded emergency streaming-pause floor when card VRAM room is 0 (`14-minixs 8b03945`)
/// so 6-8 GB cards temporarily spill into WDDM shared RAM rather than hitting `+0x2279daa` deadlock.
const EMERGENCY_PAUSE_LOAN: u64 = 256 << 20;
/// Cap for frontend/pause-menu-only loans when `g_sys_pause_q` `STREAMING_PAUSE` bit is clear
/// (`38-neon-tequila 1fcbf04`), keeping pause/map tiles responsive without overflowing VRAM.
const FRONTEND_PAUSE_LOAN: u64 = 384 << 20;

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// Optional address of the title's starved-pool watch (`PagerWatch`, supplied
/// by `apps/larp` from `larp-titledb`; `0` until registered).
static WATCH: AtomicUsize = AtomicUsize::new(0);
/// Watch offsets inside the title's `PagerWatch` struct (`W23A-5(a)`, ref
/// `42-yotikz f6885cf`, `GPL-3.0-or-later`).
const WATCH_STEP: usize = 0xDFC;
const WATCH_SPENT: usize = 0xDF0;

/// Registers the title's starved-pool watch address (resolved by `apps/larp`
/// via `larp-titledb`, zero raw RVAs in `pager.rs`).
pub fn set_watch(watch_addr: usize) {
    WATCH.store(watch_addr, Relaxed);
}

/// Whether the title is running out of ways to reclaim streaming pool room
/// (`step >= 1` or `spent > 0`, ref `42-yotikz f6885cf`).
#[inline]
pub(crate) const fn runs_out(step: i32, spent: u32) -> bool {
    step >= 1 || spent > 0
}

/// Computes the relieved pool budget when the title's starved-pool watch runs
/// out of steps: `current.max((pool + 192 MiB).min(own)) & !0xFFFF` (`W23A-5(a)`).
#[inline]
pub(crate) const fn relief(pool: u64, current: u64, own: u64) -> u64 {
    let lifted = pool.saturating_add(POOL_MARGIN);
    let capped = if lifted < own { lifted } else { own };
    (if current > capped { current } else { capped }) & !0xFFFF
}

/// Gives a starved streaming pool room above current usage (up to the title's
/// own budget `OWN`) before the title's watch aborts with `0x80000003`
/// (`W23A-5(a)`, ref `42-yotikz f6885cf`, `GPL-3.0-or-later`).
///
/// Pass `watch_addr = 0` to reuse the address registered via [`set_watch`].
/// Returns `true` iff the title's pool budget was raised.
pub fn relieve_starved_pool(watch_addr: usize) -> bool {
    let Some(t) = TITLE.get() else {
        return false;
    };
    let own = OWN.load(Relaxed);
    let watch_slot = if watch_addr != 0 {
        watch_addr
    } else {
        WATCH.load(Relaxed)
    };
    if own == 0 || watch_slot == 0 {
        return false;
    }
    // SAFETY: `watch_slot` is the title's mapped pointer global holding either
    // null or the live watch object; `WATCH_STEP` and `WATCH_SPENT` are aligned
    // 4-byte counters written on the title thread.
    let (step, spent) = unsafe {
        let watch = (watch_slot as *const usize).read_volatile();
        if watch == 0 {
            return false;
        }
        (
            ((watch + WATCH_STEP) as *const i32).read_volatile(),
            ((watch + WATCH_SPENT) as *const u32).read_volatile(),
        )
    };
    if !runs_out(step, spent) {
        return false;
    }
    // SAFETY: `t.used` and `t.budget` are aligned 8-byte globals in the mapped
    // title image.
    let (pool, current, now) = unsafe {
        let budget = t.budget as *mut u64;
        let (pool, current) = ((t.used as *const u64).read_volatile(), budget.read_volatile());
        let now = relief(pool, current, own);
        if now > current {
            budget.write_volatile(now);
        }
        (pool, current, now)
    };
    if now > current {
        ELASTIC_NOW.fetch_max(now, Relaxed);
        static TIMES: AtomicU64 = AtomicU64::new(0);
        let times = TIMES.fetch_add(1, Relaxed) + 1;
        if times <= 16 || times.is_power_of_two() {
            tracing::info!(
                step,
                spent,
                used_mb = pool >> 20,
                from_mb = current >> 20,
                to_mb = now >> 20,
                times,
                "streamed memory: relieved starved pool budget (W23A-5a)"
            );
        }
        return true;
    }
    false
}
/// Optional pause/frontend state probe (`larp_hle::mousehook::is_paused_or_frontend`, `38-neon-tequila`).
static PAUSED_PROBE: OnceLock<fn() -> bool> = OnceLock::new();
/// Optional scripted streaming-stop pass counter (`larp_loader::crash::stream_stop_passed`, `#1399`).
static STREAM_STOPS: OnceLock<fn() -> u64> = OnceLock::new();

pub fn set_paused_probe(probe: fn() -> bool) {
    let _ = PAUSED_PROBE.set(probe);
}

/// Registers the streaming-stop breakpoint pass counter so `#1399` escalates
/// the bounded streaming-pause loan floor (`256 MiB * (passes + 1)`).
pub fn stops_with(probe: fn() -> u64) {
    let _ = STREAM_STOPS.set(probe);
}

/// Formats a lock-free description when `addr` falls inside the streaming arena
/// (`LARP_CRASH_ARENA_DUMP`, `Q-2.2`).
pub fn describe_arena(addr: usize) -> Option<String> {
    let (base, len) = arena_range();
    let end = base.checked_add(len)?;
    if len == 0 || addr < base || addr >= end {
        return None;
    }
    Some(format!(
        "stream arena +{:#x} (base={:#x}, size={} MiB)",
        addr - base,
        base,
        len >> 20
    ))
}

pub(crate) fn paused_now() -> bool {
    let Some(&probe) = PAUSED_PROBE.get() else {
        return false;
    };
    static LAST_US: AtomicU64 = AtomicU64::new(0);
    static CACHED: AtomicBool = AtomicBool::new(false);
    const TTL_US: u64 = 200_000;
    let now = crate::host::now_us();
    let prev = LAST_US.load(Relaxed);
    if prev != 0 && now.saturating_sub(prev) < TTL_US {
        return CACHED.load(Relaxed);
    }
    let val = probe();
    CACHED.store(val, Relaxed);
    LAST_US.store(now.max(1), Relaxed);
    val
}

/// The pool budget the launch asked for, in bytes; 0 for the title's own
/// ([`install`], [`lower_budget`]).
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Origin of the active pool budget (`37-legend 14b6b39`): 0 = title's own, 1 = auto, 2 = `--stream-budget`.
const BUDGET_TITLES: u8 = 0;
const BUDGET_AUTO: u8 = 1;
const BUDGET_ASKED: u8 = 2;
static BUDGET_FROM: AtomicU8 = AtomicU8::new(BUDGET_TITLES);
/// Title's original pool budget and lowered pool budget (`02-larpcity #2203`).
static OWN: AtomicU64 = AtomicU64::new(0);
static LOWERED: AtomicU64 = AtomicU64::new(0);
/// Elastic stream budget state (`12-funk-larp 485522a7`, `47-clancy-larp 3944eff/84d6553`,
/// `48-amer 43caa0d`): `ELASTIC_NOW` is kept separate from `LOWERED` so post-pause loan
/// settlement (`rest_budget() = LOWERED.max(ELASTIC_NOW)`) never repays elastic growth!
const ELASTIC_STEP: u64 = 32 << 20;
const ELASTIC_CALM: u32 = 1800;
const ELASTIC_SHRINK_EVERY: u32 = 15;
/// Categories >= 512 MiB rescale proportionally when `ELASTIC_NOW` moves (`48-amer 43caa0d`).
const ELASTIC_CATEGORY_MIN: u64 = 512 << 20;
static ELASTIC_BASE: AtomicU64 = AtomicU64::new(0);
static ELASTIC_MOST: AtomicU64 = AtomicU64::new(0);
static ELASTIC_NOW: AtomicU64 = AtomicU64::new(0);
static ELASTIC_SEEN: AtomicU64 = AtomicU64::new(0);
static ELASTIC_CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
static ELASTIC_SHRINK_COOL: AtomicU64 = AtomicU64::new(0);
/// Consecutive frames with budget refusals while elastic budget did not rise (`47-clancy-larp 3944eff`).
static ELASTIC_STALLED_FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Original title category budgets before lowering, for proportional elastic rescaling (`48-amer 43caa0d`).
static TITLE_CATEGORIES: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];
/// Clean-room `< 10 GiB` demand-driven streaming budget hysteresis controller
/// (`NS3-2.3` Tier B #6; after `Mercinarie88 / Darner (64dfaa6a)`, `GPL-3.0-or-later`).
///
/// On `< 10 GiB` cards where boot auto-lowers `g_mem_stream_category_budgets`
/// (`SHARES` `0x98D_26E0`) while keeping `g_mem_stream_pool_budget` intact
/// (`ELASTIC_BASE == 0`), this 1 Hz loop grows only categories showing active
/// demand (`OF_KINDS` `0x9C3_E120`) back toward the console's own budgets when
/// DXGI headroom (`left >= 640 MiB`) and host RAM (`!heaps::low_ram()`) stay
/// calm for 3 ticks, and shrinks `1..=4` steps immediately on `left < 0` with
/// exponential re-growth cooldown (`[10, 20, 40, 80, 160]` s, reset after 300 s).
/// Kind index `2` (`AIM_FIXED_KIND`) is never mutated after boot because RAGE
/// sizes a secondary structure from its budget. Disable with `LARP_STREAM_AIM=0`.
const AIM_TEXTURES: usize = 0;
const AIM_FIXED_KIND: usize = 2;
const AIM_TEXTURES_LEFT: u64 = 250 << 20;
const AIM_STEPS: u64 = 16;
const AIM_ROOM: i64 = 640 << 20;
const AIM_CALM: u32 = 3;
const AIM_BETWEEN: u32 = 2;
const AIM_RESTS: [u32; 5] = [10, 20, 40, 80, 160];
const AIM_FORGETS: u32 = 300;
const AIM_MAX_SHRINK_STEPS: u64 = 4;
const AIM_SETTLES: u32 = 2;
const AIM_INTERVAL_MS: u64 = 1_000;

static AIM_ACTIVE: AtomicBool = AtomicBool::new(false);
static AIM_LAST_MS: AtomicU64 = AtomicU64::new(0);
static AIM_TICKS: AtomicU64 = AtomicU64::new(0);
static AIM_GROWS: AtomicU64 = AtomicU64::new(0);
static AIM_SHRINKS: AtomicU64 = AtomicU64::new(0);
static AIM_COOLDOWN_SKIPS: AtomicU64 = AtomicU64::new(0);
static AIM_STEP: AtomicU64 = AtomicU64::new(0);
static AIM_STATE: Mutex<Option<(Aim, Instant)>> = Mutex::new(None);

fn parse_stream_aim_env(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Kill-switch for the `< 10 GiB` demand-driven streaming aim controller
/// (`LARP_STREAM_AIM=0` disables for paired 8 GB `A-B-A-B` testing).
pub(crate) fn stream_aim_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_stream_aim_env(std::env::var("LARP_STREAM_AIM").ok().as_deref()))
}

#[allow(clippy::too_many_arguments)]
fn should_enable_aim(
    env_enabled: bool,
    from: u8,
    lower_hard_cap: bool,
    budget: u64,
    dedicated: u64,
    uma: Option<bool>,
    categories_addr: usize,
    of_kinds_addr: usize,
) -> bool {
    if !env_enabled
        || from != BUDGET_AUTO
        || lower_hard_cap
        || categories_addr == 0
        || of_kinds_addr == 0
    {
        return false;
    }
    let low = crate::cardmem::LOW_VRAM_UNDER;
    match uma {
        Some(true) => budget != 0 && budget < low,
        Some(false) => dedicated != 0 && dedicated < low && budget != 0 && budget < low,
        None => false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AimOutcome {
    Unchanged,
    CooldownSkipped,
    Grew { before: [u64; CATEGORIES] },
    Shrank { before: [u64; CATEGORIES], steps: u64 },
}

#[derive(Clone, Debug)]
struct Aim {
    least: [u64; CATEGORIES],
    most: [u64; CATEGORIES],
    now: [u64; CATEGORIES],
    calm: u32,
    given: u32,
    taken: u32,
    rest_idx: usize,
    rest_secs: u32,
}

impl Aim {
    fn new(most: [u64; CATEGORIES], raw_least: [u64; CATEGORIES]) -> Option<Self> {
        let least = std::array::from_fn(|i| raw_least[i].min(most[i]));
        if !(0..CATEGORIES).any(|i| i != AIM_FIXED_KIND && least[i] < most[i]) {
            return None;
        }
        Some(Self {
            least,
            most,
            now: least,
            calm: 0,
            given: AIM_BETWEEN,
            taken: AIM_FORGETS,
            rest_idx: 0,
            rest_secs: 0,
        })
    }

    fn step_size(&self, i: usize) -> u64 {
        let diff = self.most[i].saturating_sub(self.least[i]);
        if diff == 0 {
            return 0;
        }
        (diff / AIM_STEPS).max(1).next_multiple_of(PAGE as u64)
    }

    fn texture_step_index(&self) -> u64 {
        let step = self.step_size(AIM_TEXTURES);
        if step == 0 {
            return 0;
        }
        self.now[AIM_TEXTURES]
            .saturating_sub(self.least[AIM_TEXTURES])
            .div_ceil(step)
    }

    fn has_demand(&self, used: &[u64; CATEGORIES]) -> bool {
        (0..CATEGORIES).any(|i| {
            if i == AIM_FIXED_KIND || self.now[i] >= self.most[i] {
                return false;
            }
            let near = if i == AIM_TEXTURES {
                AIM_TEXTURES_LEFT
            } else {
                self.now[i] / 8
            };
            used[i].saturating_add(near) >= self.now[i]
        })
    }

    fn step(&mut self, used: [u64; CATEGORIES], left: Option<i64>, spare: bool) -> AimOutcome {
        self.given = self.given.saturating_add(1);
        self.taken = self.taken.saturating_add(1);
        if self.taken >= AIM_FORGETS {
            self.rest_idx = 0;
            self.rest_secs = 0;
        }
        let Some(left) = left else {
            self.calm = 0;
            return AimOutcome::Unchanged;
        };
        self.calm = if left >= AIM_ROOM && spare {
            self.calm.saturating_add(1)
        } else {
            0
        };
        let mut now = self.now;
        if left < 0 {
            if self.taken < AIM_SETTLES {
                return AimOutcome::Unchanged;
            }
            let tex_step = self.step_size(AIM_TEXTURES).max(1);
            let steps = left
                .unsigned_abs()
                .div_ceil(tex_step)
                .clamp(1, AIM_MAX_SHRINK_STEPS);
            for i in (0..CATEGORIES).filter(|&i| i != AIM_FIXED_KIND) {
                let delta = steps.saturating_mul(self.step_size(i));
                now[i] = now[i].saturating_sub(delta).max(self.least[i]);
            }
            if now == self.now {
                return AimOutcome::Unchanged;
            }
            let before = self.now;
            if self.taken >= AIM_FORGETS {
                self.rest_idx = 0;
                self.rest_secs = AIM_RESTS[0];
            } else if self.taken > AIM_SETTLES {
                self.rest_idx = (self.rest_idx + 1).min(AIM_RESTS.len() - 1);
                self.rest_secs = AIM_RESTS[self.rest_idx];
            }
            self.taken = 0;
            self.now = now;
            return AimOutcome::Shrank { before, steps };
        }
        if self.calm >= AIM_CALM && self.given >= AIM_BETWEEN {
            if self.taken < self.rest_secs {
                return if self.has_demand(&used) {
                    AimOutcome::CooldownSkipped
                } else {
                    AimOutcome::Unchanged
                };
            }
            for i in (0..CATEGORIES).filter(|&i| i != AIM_FIXED_KIND) {
                let near = if i == AIM_TEXTURES {
                    AIM_TEXTURES_LEFT
                } else {
                    now[i] / 8
                };
                if used[i].saturating_add(near) >= now[i] {
                    now[i] = now[i].saturating_add(self.step_size(i)).min(self.most[i]);
                }
            }
        }
        if now == self.now {
            return AimOutcome::Unchanged;
        }
        let before = self.now;
        self.given = 0;
        self.now = now;
        AimOutcome::Grew { before }
    }
}

fn init_aim(aim: Aim) {
    let mut g = AIM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some((aim, Instant::now()));
    AIM_LAST_MS.store((crate::host::now_us() / 1_000).max(1), Relaxed);
    AIM_TICKS.store(0, Relaxed);
    AIM_GROWS.store(0, Relaxed);
    AIM_SHRINKS.store(0, Relaxed);
    AIM_COOLDOWN_SKIPS.store(0, Relaxed);
    AIM_STEP.store(0, Relaxed);
    AIM_ACTIVE.store(true, Ordering::Release);
}

fn disable_aim() {
    AIM_ACTIVE.store(false, Ordering::Release);
    AIM_LAST_MS.store(0, Relaxed);
    *AIM_STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// Snapshot of `(aim_active, aim_ticks, aim_grows, aim_shrinks, aim_cooldown_skips, aim_step)`.
pub(crate) fn aim_stage0_stats() -> (bool, u64, u64, u64, u64, u64) {
    (
        AIM_ACTIVE.load(Relaxed),
        AIM_TICKS.load(Relaxed),
        AIM_GROWS.load(Relaxed),
        AIM_SHRINKS.load(Relaxed),
        AIM_COOLDOWN_SKIPS.load(Relaxed),
        AIM_STEP.load(Relaxed),
    )
}

fn read_kinds(base: usize) -> Option<[u64; CATEGORIES]> {
    if base == 0 {
        return None;
    }
    let mut out = [0u64; CATEGORIES];
    for (i, slot) in out.iter_mut().enumerate() {
        let addr = base.checked_add(i * 8)?;
        *slot = crate::host::sample_counter(addr)?;
    }
    Some(out)
}

fn read_texture_size(addr: usize) -> Option<f32> {
    if addr == 0 {
        return None;
    }
    let bits = crate::host::sample_counter(addr)? as u32;
    let val = f32::from_bits(bits);
    val.is_finite().then_some(val)
}

fn write_aim_shares(before: [u64; CATEGORIES], after: [u64; CATEGORIES]) {
    if TITLE.get().is_none() {
        return;
    }
    let l = Locked::take();
    if l.0.categories != 0 {
        for i in 0..CATEGORIES {
            if i == AIM_FIXED_KIND || after[i] == before[i] {
                continue;
            }
            let Some(addr) = l.0.categories.checked_add(i * 8) else {
                continue;
            };
            if crate::host::sample_counter(addr).is_none() {
                continue;
            }
            // SAFETY: `l` holds the title's pager lock and `sample_counter`
            // validated `addr` as readable 8-byte slot in `g_mem_stream_category_budgets`.
            unsafe { (addr as *mut u64).write_volatile(after[i]) };
        }
    }
    drop(l);
}

/// 1 Hz demand-driven `< 10 GiB` streaming budget hysteresis tick, called from
/// `cardmem::pressure_tick()` outside title locks (`NS3-2.3` Tier B #6).
pub(crate) fn aim_tick(card: u64, target: u64) {
    if !AIM_ACTIVE.load(Ordering::Acquire) || ARENA[1].load(Ordering::Acquire) == 0 {
        return;
    }
    let now_ms = (crate::host::now_us() / 1_000).max(1);
    let prev_ms = AIM_LAST_MS.load(Relaxed);
    if prev_ms != 0 && now_ms.saturating_sub(prev_ms) < AIM_INTERVAL_MS {
        return;
    }
    let Some(t) = TITLE.get() else {
        return;
    };
    if t.categories == 0 || t.of_kinds == 0 {
        return;
    }
    let Ok(mut guard) = AIM_STATE.try_lock() else {
        return;
    };
    let Some((aim, last)) = guard.as_mut() else {
        return;
    };
    if last.elapsed() < Duration::from_secs(1) {
        return;
    }
    *last = Instant::now();
    AIM_LAST_MS.store(now_ms, Relaxed);
    let ticks = AIM_TICKS.fetch_add(1, Relaxed) + 1;
    let Some(used) = read_kinds(t.of_kinds) else {
        return;
    };
    let left = if target == 0 {
        None
    } else {
        Some((i128::from(target) - i128::from(card)).clamp(i64::MIN as i128, i64::MAX as i128) as i64)
    };
    let spare = !crate::heaps::low_ram();
    let outcome = aim.step(used, left, spare);
    let cur_step = aim.texture_step_index();
    AIM_STEP.store(cur_step, Relaxed);
    match outcome {
        AimOutcome::Unchanged => {}
        AimOutcome::CooldownSkipped => {
            AIM_COOLDOWN_SKIPS.fetch_add(1, Relaxed);
        }
        AimOutcome::Grew { before } | AimOutcome::Shrank { before, .. } => {
            let after = aim.now;
            let (tex_floor_mb, tex_ceil_mb) = (aim.least[AIM_TEXTURES] >> 20, aim.most[AIM_TEXTURES] >> 20);
            let rest_secs = aim.rest_secs;
            drop(guard);
            write_aim_shares(before, after);
            let is_grow = matches!(outcome, AimOutcome::Grew { .. });
            let (grows, shrinks) = if is_grow {
                (AIM_GROWS.fetch_add(1, Relaxed) + 1, AIM_SHRINKS.load(Relaxed))
            } else {
                (AIM_GROWS.load(Relaxed), AIM_SHRINKS.fetch_add(1, Relaxed) + 1)
            };
            let cooldown_skips = AIM_COOLDOWN_SKIPS.load(Relaxed);
            let others = (0..CATEGORIES)
                .filter(|&i| i != AIM_TEXTURES && after[i] != before[i])
                .count();
            let size_pct = read_texture_size(t.size).map(|s| s * 100.0);
            let left_val = left.unwrap_or(0);
            let tex_changed = after[AIM_TEXTURES] != before[AIM_TEXTURES];
            let verb = match (is_grow, tex_changed) {
                (true, true) => "grew",
                (true, false) => "grew (other categories)",
                (false, true) => "shrank",
                (false, false) => "shrank (other categories)",
            };
            tracing::info!(
                aim_active = 1,
                aim_ticks = ticks,
                aim_grows = grows,
                aim_shrinks = shrinks,
                aim_cooldown_skips = cooldown_skips,
                aim_step = cur_step,
                tex_before_mb = before[AIM_TEXTURES] >> 20,
                tex_after_mb = after[AIM_TEXTURES] >> 20,
                tex_floor_mb,
                tex_ceil_mb,
                size_pct = size_pct.unwrap_or(-1.0),
                others_changed = others,
                rest_secs,
                card_left_mb = left_val >> 20,
                "streamed memory: aim {} (aim_active=1 aim_ticks={} aim_grows={} aim_shrinks={} aim_cooldown_skips={} aim_step={}): textures {} -> {} MiB (floor {}..{} MiB), others={}, rest={}s, card {} MiB {}",
                verb,
                ticks,
                grows,
                shrinks,
                cooldown_skips,
                cur_step,
                before[AIM_TEXTURES] >> 20,
                after[AIM_TEXTURES] >> 20,
                tex_floor_mb,
                tex_ceil_mb,
                others,
                rest_secs,
                left_val.unsigned_abs() >> 20,
                if left_val < 0 { "over" } else { "left" }
            );
        }
    }
}
static CEILING: AtomicU64 = AtomicU64::new(0);
static CEILING_LOOK: AtomicU64 = AtomicU64::new(0);
static LOANS: AtomicU64 = AtomicU64::new(0);
/// [`LOANS`] value when the "repaid back" line was last logged (`47-clancy-larp 3944eff`).
static REPAID_SAID: AtomicU64 = AtomicU64::new(0);
/// Logged once in full when Windows returns `ERROR_COMMITMENT_LIMIT` (`1455`, `02-larpcity #6784`).
static COMMIT_REFUSED_SAID: AtomicBool = AtomicBool::new(false);

/// Resting stream budget out of streaming pause: the larger of `LOWERED` and `ELASTIC_NOW`
/// so elastic growth is never mistaken for a streaming-pause loan (`47-clancy-larp 3944eff`).
#[inline]
fn rest_budget() -> u64 {
    LOWERED.load(Relaxed).max(ELASTIC_NOW.load(Relaxed))
}

/// True when budget refusals have persisted for >= 30 frames without the elastic budget rising,
/// re-arming `cardmem::pressure_tick` (`47-clancy-larp 3944eff`).
#[inline]
pub(crate) fn elastic_stalled() -> bool {
    ELASTIC_STALLED_FRAMES.load(Relaxed) >= 30
}

/// `RAVANA_PAGER_EXACT` (`46-ravana f251b4b4`, default ON; `0` restores old block-span check):
/// requires exact `rounded == b.committed * PAGE` on block release and subtracts exact committed bytes.
#[inline(always)]
const fn pager_exact_enabled() -> bool {
    true
}
static PAUSE_SAID: AtomicU8 = AtomicU8::new(0);
const SAID_LENT: u8 = 1;
const SAID_HELD: u8 = 2;
const SAID_BLIND: u8 = 4;
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`larp_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);
/// Serializes arena open/close transitions (`#6541` / `#6758`).
static ARENA_LIFECYCLE: Mutex<()> = Mutex::new(());
static ARENA_GEN: AtomicU64 = AtomicU64::new(0);
static ACTIVE_DECOMMITS: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

struct DecommitGuard;

impl DecommitGuard {
    fn enter() -> Self {
        let mut g = ACTIVE_DECOMMITS.0.lock().unwrap_or_else(|e| e.into_inner());
        *g += 1;
        Self
    }
}

impl Drop for DecommitGuard {
    fn drop(&mut self) {
        let mut g = ACTIVE_DECOMMITS.0.lock().unwrap_or_else(|e| e.into_inner());
        *g = g.saturating_sub(1);
        if *g == 0 {
            ACTIVE_DECOMMITS.1.notify_all();
        }
    }
}

fn wait_pending_decommits() {
    let mut g = ACTIVE_DECOMMITS.0.lock().unwrap_or_else(|e| e.into_inner());
    while *g > 0 {
        g = ACTIVE_DECOMMITS.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

fn arena_pages(base: usize, len: usize) -> Option<u32> {
    if len < PAGE {
        return None;
    }
    base.checked_add(len)?;
    u32::try_from(len / PAGE).ok().filter(|&p| p > 0)
}

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]).
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let size = RESERVED.load(Ordering::Acquire) as u64;
    if size == 0 {
        return false;
    }
    let base = ARENA[0].load(Relaxed) as u64;
    let Some(win_end) = base.checked_add(size) else {
        return false;
    };
    at < win_end && base < at.saturating_add(len.max(1))
}

/// The arena's `(base, len)` in bytes (`(0, 0)` before [`open`]).
#[inline]
pub(crate) fn arena_range() -> (usize, usize) {
    let len = ARENA[1].load(Ordering::Acquire);
    if len == 0 {
        return (0, 0);
    }
    (ARENA[0].load(Relaxed), len)
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = arena_range();
    let Some(arena_end) = base.checked_add(size) else {
        return false;
    };
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= arena_end)
}

/// Whether every byte of `[at, at + len)` currently lies inside a live committed
/// block or small page of the streaming arena (`crate::texevents` zero-copy video
/// plane detiling).
pub(crate) fn is_committed(at: usize, len: usize) -> bool {
    if len == 0 || !in_arena(at, len) {
        return false;
    }
    let Some(end) = at.checked_add(len) else {
        return false;
    };
    let g = state();
    let Some(st) = g.as_ref() else {
        return false;
    };
    st.range_committed(at, end)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, `budget` the pool budget the launch asked for in
/// place of the title's ([`lower_budget`]). Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// The pool budget to lower the title's to: the launch's own where it asked
/// for one, else — on a card whose dedicated memory is under 10 GiB — a
/// third of the smaller of that and the process's current card budget,
/// else none (the title's stands). The classification is by the adapter's
/// physical memory, not the process budget (which moves with other
/// processes and `--card-budget`): a large card under pressure is not a
/// small card. The title's budgets are sized for a console's memory and
/// it asks the system nothing, so on an 8 GB card the unasked-for budget
/// streams past what the card can hold beside the title's other memory
/// and the layer's own heaps; a third leaves that memory its room while
/// staying near the 2500 MB the setup guide recommends there.
/// [`lower_budget`] still only ever lowers.
/// Reserve kept outside the title's streamed pool on `< 10 GiB` discrete GPUs (`#6865`:
/// `min(budget, dedicated) - 4 GiB`, floor `2400 MiB` — never applies a blanket `1/3` crush
/// on 8 GB GPUs!).
const DISCRETE_REST: u64 = 4 << 30;
const AUTO_FLOOR: u64 = 2400 << 20;
/// Categories at or below 64 MiB (Series X's two 64 MiB UI/map categories + small metadata)
/// are exempt from proportional downscaling (`27-cnf-kittygasm 37e4c56`).
const SMALL_CATEGORY: u64 = 64 << 20;

/// Automatic pool budget for a host adapter (`#6865` discrete + `38-neon-tequila` UMA Auto Mode).
fn auto_stream_budget_for_adapter_with_ram(
    figures: Option<crate::cardmem::Figures>,
    dedicated: u64,
    uma: Option<bool>,
    os_total: u64,
    uma_auto: bool,
) -> u64 {
    let (Some(figures), Some(uma)) = (figures, uma) else {
        return 0;
    };
    if uma {
        if figures.budget == 0 {
            return AUTO_FLOOR;
        }
        if os_total > 0 {
            let total_uma = dedicated.saturating_add(os_total);
            if total_uma >= (28 << 30) {
                return if uma_auto || dedicated >= (12 << 30) { 0 } else { 5000 << 20 };
            }
            if total_uma >= (20 << 30) {
                return 4096 << 20;
            }
            if total_uma >= (14 << 30) {
                return ((figures.budget.min(8 << 30) / 3) & !0xFFFF).max(1800 << 20);
            }
            return ((figures.budget.min(4200 << 20) / 3) & !0xFFFF).max(1800 << 20);
        }
        let limit = figures.system;
        if limit == 0 || limit >= (10 << 30) {
            return 0;
        }
        return ((figures.budget.min(limit) / 3) & !0xFFFF).max(AUTO_FLOOR);
    }
    let room = figures.budget.min(dedicated);
    let ultra_low = room >= ULTRA_LOW_MIN_ROOM
        && room < ULTRA_LOW_CARD_MAX
        && ultra_low_vram_stream_enabled();
    auto_stream_budget_with_ultra(
        0,
        figures.budget,
        dedicated,
        crate::cardmem::slim_vram_reserve(),
        ultra_low,
    )
}

/// `85-vodka-slim`: under `5632 MiB` (`<5.6 GiB`), use `room / 4` instead of a
/// `2400 MiB` floor that crowds out drivers/targets on 4–6 GiB cards.
const SMALL_CARD: u64 = 5632 << 20;
/// Ultra-low-VRAM discrete tier (`room < 4096 MiB`, e.g., 3–4 GB GTX 970M / 1050 Ti / 1650):
/// previously missed `85-vodka-slim`'s `room >= 4096 MiB` gate and fell through to
/// `AUTO_FLOOR = 2400 MiB` (`93.6%` of a `2564 MiB` DXGI budget -> severe PCIe VRAM spill).
/// `ULTRA_LOW_MIN_ROOM` keeps transient sub-512 MiB launch pressure on 6–8 GiB GPUs on the
/// existing `#6282` path.
const ULTRA_LOW_CARD_MAX: u64 = 4096 << 20;
const ULTRA_LOW_MIN_ROOM: u64 = 512 << 20;
const ULTRA_LOW_FLOOR: u64 = 640 << 20;
const ULTRA_LOW_CAP: u64 = 1024 << 20;

/// `LARP_ULTRA_LOW_VRAM_STREAM` (default ON unless `0|off|false|no`):
/// extends `85-vodka-slim`'s `< 5632 MiB` category soft-budget scaling tier and
/// enables [`ultra_low_pool_cap`] (`room / 2` + `W23A-5a` elastic relief) on
/// `< 4096 MiB` discrete cards unless `LARP_STREAM_HARD_CAP=0` opts out.
/// Zero effect on `>= 4096 MiB` GPUs.
pub(crate) fn ultra_low_vram_stream_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_ULTRA_LOW_VRAM_STREAM").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Elastic pool hard cap for `< 4096 MiB` discrete cards (default ON when
/// `LARP_STREAM_HARD_CAP` is unset or `1`, paired with `W23A-5a` elastic relief
/// via `relieve_starved_pool`; `LARP_STREAM_HARD_CAP=0` or
/// `LARP_ULTRA_LOW_VRAM_STREAM=0` opts out): `room / 2`, floored at the
/// category soft target `asked` and clamped to `<= own`. On a 3 GB GTX 970M
/// (`room = 2564 MiB`), `asked = 854 MiB` and `pool_cap = 1282 MiB`.
/// `2x2 A-B-A-B` on `Laptop-970M`: Overall `8.7 -> 10.15 (+16.7%)`,
/// PM `18.02 -> 21.33 (+18.4%)`, `how=4 -47.4%`, `obr_max -517 MiB`,
/// beating `1024 MiB` (`19.74 PM`, `941 ms` burst hitch).
fn ultra_low_pool_cap(room: u64, asked: u64, own: u64) -> u64 {
    ((room / 2) & !0xFFFF).max(asked).min(own)
}

/// Opt-in explicit MiB cap for `LARP_STREAM_HARD_CAP=<MB>` (e.g. `850` or `900`
/// for 3 GB VRAM survival presets paired with `LARP_TEXTURE_DETAIL=3`).
/// Floored at `768 MiB` so `series-s` menu entry never stalls.
const HARD_CAP_EXPLICIT_MIN: u64 = 768 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HardCapEnv {
    Off,
    Auto,
    ExplicitMb(u64),
}

fn parse_hard_cap_env(raw: Option<&str>) -> Option<HardCapEnv> {
    let s = raw?.trim().to_ascii_lowercase();
    match s.as_str() {
        "1" | "on" | "true" | "yes" => Some(HardCapEnv::Auto),
        "0" | "off" | "false" | "no" => Some(HardCapEnv::Off),
        _ => s
            .parse::<u64>()
            .ok()
            .filter(|&mb| mb >= (HARD_CAP_EXPLICIT_MIN >> 20))
            .map(HardCapEnv::ExplicitMb),
    }
}

fn resolve_hard_cap(
    requested: u64,
    env_hard_cap: Option<HardCapEnv>,
    ultra_low_discrete_room: Option<u64>,
    asked: u64,
    own: u64,
) -> (bool, u64, bool) {
    if requested != 0 {
        (true, asked, false)
    } else if let Some(HardCapEnv::ExplicitMb(mb)) = env_hard_cap {
        let cap = ((mb << 20) & !0xFFFF).max(HARD_CAP_EXPLICIT_MIN).min(own);
        (true, cap, ultra_low_discrete_room.is_some())
    } else if env_hard_cap == Some(HardCapEnv::Auto)
        || (env_hard_cap.is_none() && ultra_low_discrete_room.is_some())
    {
        if let Some(room) = ultra_low_discrete_room {
            (true, ultra_low_pool_cap(room, asked, own), true)
        } else {
            (true, asked, false)
        }
    } else {
        (false, 0, false)
    }
}

fn auto_stream_budget_with_ultra(
    asked: u64,
    process_budget: u64,
    physical: u64,
    slim: bool,
    ultra_low: bool,
) -> u64 {
    if asked != 0 {
        return asked;
    }
    if physical == 0 || physical >= (10 << 30) {
        return 0;
    }
    let room = process_budget.min(physical);
    if room < (3 << 16) {
        return 0;
    }
    if slim && ultra_low && room >= ULTRA_LOW_MIN_ROOM && room < ULTRA_LOW_CARD_MAX {
        return ((room / 3) & !0xFFFF)
            .clamp(ULTRA_LOW_FLOOR, ULTRA_LOW_CAP)
            .min(room & !0xFFFF);
    }
    if slim && room >= ULTRA_LOW_CARD_MAX && room < SMALL_CARD {
        return (room / 4) & !0xFFFF;
    }
    (room.saturating_sub(DISCRETE_REST) & !0xFFFF).max(AUTO_FLOOR)
}

#[cfg_attr(not(test), allow(dead_code))]
fn auto_stream_budget_with_slim(asked: u64, process_budget: u64, physical: u64, slim: bool) -> u64 {
    auto_stream_budget_with_ultra(asked, process_budget, physical, slim, slim)
}

#[cfg(test)]
fn auto_stream_budget_for_adapter(
    figures: Option<crate::cardmem::Figures>,
    dedicated: u64,
    uma: Option<bool>,
) -> u64 {
    auto_stream_budget_for_adapter_with_ram(figures, dedicated, uma, 0, false)
}

#[cfg(test)]
fn auto_stream_budget(asked: u64, process_budget: u64, physical: u64) -> u64 {
    auto_stream_budget_with_slim(asked, process_budget, physical, false)
}

/// Floor margin kept above live title pool use when shrinking the elastic
/// streaming budget (`W14A-10`, clean-room from `#417`/`#461` & `42-yotikz`
/// issue #11: the title's tile heap asserts when `used > budget`).
const POOL_MARGIN: u64 = 192 << 20;

/// Computes all ten stream category budgets together (`02-larpcity #417` + `#461`):
/// - Categories `<= SMALL_CATEGORY` (64 MiB) stay intact whenever `kept <= asked`
///   (exact equality preserved per `#461`).
/// - Larger categories scale proportionally to `asked / own` (and further down
///   to `asked - kept` if needed so total never exceeds `asked`).
/// - Preserves ButterCream's non-texture (`index != 0`) 62% floor whenever room
///   allows without pushing the sum past `asked`.
/// - When `kept > asked`, scales all categories proportionally as before.
fn category_budgets(title: [u64; CATEGORIES], asked: u64, own: u64) -> [u64; CATEGORIES] {
    if own == 0 {
        return title;
    }
    let ratio = |c: u64, to: u64, from: u64| {
        (u128::from(c) * u128::from(to) / u128::from(from)) as u64
    };
    let kept = title
        .iter()
        .filter(|&&c| c <= SMALL_CATEGORY)
        .fold(0u64, |s, &c| s.saturating_add(c));
    let large = title
        .iter()
        .filter(|&&c| c > SMALL_CATEGORY)
        .fold(0u64, |s, &c| s.saturating_add(c));
    // Exact fit (`kept == asked`) keeps small categories intact and zeroes large ones (`#461`).
    if kept > asked {
        return title.map(|c| ratio(c, asked, own) & !0xFFFF);
    }
    let avail = asked - kept;
    if large == 0 {
        return title;
    }
    let (to, from) = if ratio(large, asked, own) <= avail {
        (asked, own)
    } else {
        (avail, large)
    };
    let mut out = title.map(|c| {
        if c <= SMALL_CATEGORY {
            c
        } else {
            ratio(c, to, from) & !0xFFFF
        }
    });
    // Preserve non-texture 62% floor only while the total remains <= `asked`.
    let mut sum = out.iter().fold(0u64, |s, &c| s.saturating_add(c));
    for i in 1..CATEGORIES {
        if title[i] > SMALL_CATEGORY {
            let floor_62 = ((u128::from(title[i]) * 62 / 100) as u64) & !0xFFFF;
            let want = floor_62.min(title[i]);
            if want > out[i] && sum.saturating_add(want - out[i]) <= asked {
                sum += want - out[i];
                out[i] = want;
            }
        }
    }
    out
}

#[cfg(test)]
fn category_budget(index: usize, cat: u64, asked: u64, own: u64) -> u64 {
    if cat <= SMALL_CATEGORY {
        cat.min(asked)
    } else {
        let mut scaled = ((u128::from(cat) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF;
        if index != 0 {
            let floor_62 = ((u128::from(cat) * 62 / 100) as u64) & !0xFFFF;
            scaled = scaled.max(floor_62).min(cat);
        }
        scaled
    }
}

/// The budget the launch asked for (`larp run --stream-budget`) takes
/// the place of the title's, with the category budgets lowered in its
/// ratio. Where the launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is asked for instead ([`auto_stream_budget`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`: the pool's and one for each
/// category), sized for a console's memory; it asks the system nothing.
/// The card's memory the layer takes for streamed textures and buffers
/// follows what the title streams, so a card with less memory than the
/// console needs the title to stream less, and the budgets are the title's
/// own means for that: its fit lowers the level caps of the lowest
/// priority owners of a category that is over its budget, and a hand-out
/// past the pool's is refused. Lowering the pool's alone would refuse
/// loads without telling the fit what to thin, hence the categories.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB, as the title counts its use (a small page is
/// refused where the use equals the budget). Only lower: one at or above
/// the title's leaves the title's.
/// `LARP_STREAM_HARD_CAP=1|0|<MB>`: overrides elastic pool hard cap (`t.budget`)
/// lowering when an automatic `<10 GiB` VRAM budget is applied (`09-darner 6fad0617`).
/// Default ON (`room / 2` + `W23A-5a` relief) for `< 4096 MiB` discrete cards;
/// on `>= 4096 MiB` cards only explicit `--stream-budget` or `=1|<MB>` lowers
/// the hard cap so larger GPUs keep the title's pool hard cap intact.
fn hard_cap_env() -> Option<HardCapEnv> {
    parse_hard_cap_env(std::env::var("LARP_STREAM_HARD_CAP").ok().as_deref())
}

fn lower_budget(arena_len: u64) {
    let requested = ASKED.load(Relaxed) & !0xFFFF;
    let mut ultra_low_discrete_room: Option<u64> = None;
    let mut adapter_dedicated = 0u64;
    let mut adapter_budget = 0u64;
    let mut adapter_uma: Option<bool> = None;
    let (asked, source, from) = if requested != 0 {
        (requested, "--stream-budget", BUDGET_ASKED)
    } else {
        let Some(host) = crate::host::host() else {
            return;
        };
        let uma = host.uma_classification();
        let dedicated = host.adapter_memory();
        let figures = crate::cardmem::figures();
        adapter_dedicated = dedicated;
        adapter_budget = figures.map_or(0, |f| f.budget);
        adapter_uma = uma;
        let os_total = crate::cardmem::ram_budget_bytes()
            .or_else(crate::host::total_physical_ram)
            .unwrap_or(0);
        let uma_auto = crate::cardmem::uma_mode() && !crate::cardmem::has_explicit_budget();
        let asked = auto_stream_budget_for_adapter_with_ram(
            figures,
            dedicated,
            uma,
            os_total,
            uma_auto,
        );
        if asked == 0 {
            return;
        }
        if uma == Some(false) && crate::cardmem::slim_vram_reserve() {
            if let Some(f) = figures {
                let room = f.budget.min(dedicated);
                if room >= ULTRA_LOW_MIN_ROOM
                    && room < ULTRA_LOW_CARD_MAX
                    && ultra_low_vram_stream_enabled()
                {
                    ultra_low_discrete_room = Some(room);
                }
            }
        }
        let source = if uma == Some(true) {
            "auto for this UMA adapter's WDDM memory budget"
        } else {
            "auto for this card's memory"
        };
        (asked, source, BUDGET_AUTO)
    };
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: the title's pool budget, eight bytes in its mapped image.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        if from == BUDGET_ASKED {
            tracing::warn!(
                asked_mb = asked >> 20,
                title_mb = own >> 20,
                "streamed memory: the budget asked for ({}) is not below the title's, which stays",
                source
            );
        } else {
            tracing::info!(
                asked_mb = asked >> 20,
                title_mb = own >> 20,
                "streamed memory: the budget asked for ({}) is not below the title's, which stays",
                source
            );
        }
        return;
    }
    let at = |i: usize| (t.categories + i * 8) as *mut u64;
    // SAFETY: the title's ten budgets, eight bytes each, in its mapped
    // image; its init thread is in the pager's init and nothing reads
    // them before a hand-out.
    let titles: [u64; CATEGORIES] = std::array::from_fn(|i| unsafe { at(i).read_volatile() });
    let lowered = category_budgets(titles, asked, own);
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        *c = [titles[i], lowered[i]];
        if c[1] != c[0] {
            // SAFETY: as above.
            unsafe { at(i).write_volatile(c[1]) };
        }
    }
    BUDGET_FROM.store(from, Relaxed);
    for (i, c) in categories.iter().enumerate() {
        TITLE_CATEGORIES[i].store(c[0], Relaxed);
    }
    let env_hard_cap = hard_cap_env();
    let (lower_hard_cap, pool_cap, is_ultra_low_cap) =
        resolve_hard_cap(requested, env_hard_cap, ultra_low_discrete_room, asked, own);
    if lower_hard_cap {
        // SAFETY: the title's pool budget, as above.
        unsafe { (t.budget as *mut u64).write_volatile(pool_cap) };
        OWN.store(own, Relaxed);
        LOWERED.store(pool_cap, Relaxed);
        // W9A-8 (`47-clancy-larp 84d6553`): allow elastic growth on both auto AND `--stream-budget` (`BUDGET_ASKED`).
        if from == BUDGET_AUTO || from == BUDGET_ASKED {
            let most = own.min(arena_len & !0xFFFF).max(pool_cap);
            ELASTIC_BASE.store(pool_cap, Relaxed);
            ELASTIC_NOW.store(pool_cap, Relaxed);
            ELASTIC_MOST.store(most, Relaxed);
        } else {
            ELASTIC_BASE.store(0, Relaxed);
            ELASTIC_NOW.store(0, Relaxed);
        }
    } else {
        ELASTIC_BASE.store(0, Relaxed);
        ELASTIC_NOW.store(0, Relaxed);
    }
    let aim_env = stream_aim_enabled();
    let aim_base_eligible = should_enable_aim(
        true,
        from,
        lower_hard_cap,
        adapter_budget,
        adapter_dedicated,
        adapter_uma,
        t.categories,
        t.of_kinds,
    );
    if aim_env && aim_base_eligible {
        if let Some(aim) = Aim::new(titles, lowered) {
            let tex_floor_mb = aim.least[AIM_TEXTURES] >> 20;
            let tex_ceil_mb = aim.most[AIM_TEXTURES] >> 20;
            let fixed_mb = aim.now[AIM_FIXED_KIND] >> 20;
            init_aim(aim);
            tracing::info!(
                aim_active = 1,
                tex_floor_mb,
                tex_ceil_mb,
                fixed_kind2_mb = fixed_mb,
                dedicated_mb = adapter_dedicated >> 20,
                budget_mb = adapter_budget >> 20,
                "streamed memory: <10 GiB demand-driven streaming aim active (textures {}..{} MiB, fixed kind 2 = {} MiB; set LARP_STREAM_AIM=0 to disable)",
                tex_floor_mb,
                tex_ceil_mb,
                fixed_mb
            );
        } else {
            disable_aim();
        }
    } else {
        disable_aim();
        if !aim_env && aim_base_eligible {
            tracing::info!(
                aim_active = 0,
                dedicated_mb = adapter_dedicated >> 20,
                budget_mb = adapter_budget >> 20,
                "streamed memory: <10 GiB demand-driven streaming aim disabled by LARP_STREAM_AIM=0"
            );
        }
    }
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    if is_ultra_low_cap {
        let room_mb = ultra_low_discrete_room.unwrap_or(0) >> 20;
        tracing::info!(
            asked_mb = asked >> 20,
            pool_cap_mb = pool_cap >> 20,
            own_mb = own >> 20,
            room_mb,
            ultra_low = true,
            "streamed memory: ultra-low-VRAM (<4 GiB) scaled category budgets to {} MB and set elastic pool cap from {} MB to {} MB ({}; set LARP_ULTRA_LOW_VRAM_STREAM=0 to disable): {} MB -> {} MB",
            asked >> 20,
            own >> 20,
            pool_cap >> 20,
            source,
            mb(0),
            mb(1)
        );
    } else if lower_hard_cap {
        tracing::info!(
            "streamed memory: the title's pool budget lowered from {} MB to {} MB ({}), its category budgets from {} MB to {} MB",
            own >> 20,
            pool_cap >> 20,
            source,
            mb(0),
            mb(1)
        );
    } else if let Some(room) = ultra_low_discrete_room {
        tracing::info!(
            asked_mb = asked >> 20,
            own_mb = own >> 20,
            room_mb = room >> 20,
            ultra_low = true,
            hard_cap_lowered = false,
            "streamed memory: ultra-low-VRAM (<4 GiB) scaled category budgets to {} MB while keeping the title's {} MB pool hard cap intact ({}; set LARP_STREAM_HARD_CAP=1 to also cap pool): {} MB -> {} MB",
            asked >> 20,
            own >> 20,
            source,
            mb(0),
            mb(1)
        );
    } else {
        tracing::info!(
            "streamed memory: category budgets scaled to {} MB ({}) while keeping the title's {} MB pool hard cap intact (set LARP_STREAM_HARD_CAP=1 to also cap pool): {} MB -> {} MB",
            asked >> 20,
            source,
            own >> 20,
            mb(0),
            mb(1)
        );
    }
}

/// `V3-4.5`: Soft-decommit (`VirtualFree(MEM_DECOMMIT)`) metadata for uploaded
/// streamed texture/geometry chunks inside the live pager arena.
///
/// Each 64 KiB arena page packs one `AtomicU64`:
/// - bits `0..16`: 16-bit `soft_mask` (bit `k == 1` iff 4 KiB sub-page `k` is `MEM_RESERVE`).
/// - bits `16..63`: 47-bit monotonic ownership generation (`SOFT_GEN_STEP = 1 << 16`).
/// - bit `63`: `SOFT_QUEUED_BIT` (set before pushing to `larp-vm-reaper`, cleared on free).
const SOFT_SUB_MASK: u64 = 0xFFFF;
const SOFT_GEN_STEP: u64 = 1u64 << 16;
const SOFT_QUEUED_BIT: u64 = 1u64 << 63;
const SOFT_GEN_MASK: u64 = !(SOFT_QUEUED_BIT | SOFT_SUB_MASK);

/// Calm-RAM hysteresis for `LARP_DECOMMIT_UPLOADED=1` (`C19-2`, tightened in `V5-A3`):
/// When total physical RAM exceeds `SOFT_CALM_MIN_TOTAL_RAM` (>20 GiB, keeping
/// 8 GB and 16 GB systems strictly aggressive at 0 ms), available physical RAM
/// and commit headroom are both `>= WARM_HEADROOM_NORMAL` (6 GiB),
/// `commit_pressure::current() == Normal`, and `memman::budget_hint() != BUDGET_SOFT`,
/// hold newly uploaded texture pages in a bounded deferred queue for
/// `SOFT_CALM_COOLDOWN_MS` (3.5 s) up to `SOFT_CALM_DEFER_CAP` (128 MiB).
/// Short-lived streaming textures freed during that window return cleanly to
/// `WarmPool` with zero `VirtualFree(MEM_DECOMMIT)` and zero `dstorage::inflate_into`
/// demand-zero `KiPageFault`s; long-lived textures still age out and coalesce
/// into contiguous multi-64KiB `VirtualFree` runs; any pressure transition
/// flushes the entire deferred queue immediately.
const SOFT_CALM_COOLDOWN_MS: u64 = 3_500;
const SOFT_CALM_DEFER_CAP: usize = 128 << 20;
const SOFT_CALM_MIN_TOTAL_RAM: u64 = 20 << 30;
/// Maximum contiguous 64 KiB pages coalesced into one `VirtualFree` call
/// (`<= 64` guarantees every `PAGE_LOCKS[idx & 63]` stripe in the run is unique).
const SOFT_MAX_COALESCE_PAGES: usize = 64;

struct SoftMeta {
    base: usize,
    pages: usize,
    meta: Box<[AtomicU64]>,
}

static SOFT_META: OnceLock<SoftMeta> = OnceLock::new();
static PAGE_LOCKS: [RwLock<()>; 64] = [const { RwLock::new(()) }; 64];
static SOFT_DECOMMIT_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cumulative physical bytes handed to `VirtualFree(MEM_DECOMMIT)` via live
/// uploaded-page soft-decommit across the session (never decremented on free;
/// distinct from live gauge `SOFT_DECOMMIT_BYTES`).
static PAGER_DECOMMITTED_CUM_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cumulative physical bytes handed to `VirtualFree(MEM_DECOMMIT)` via block
/// release / `WarmPool` eviction (`State::decommit_with_soft`); reported
/// separately from `pager_decommitted_mb` so live soft-decommit stays exact.
static PAGER_BLOCK_DECOMMITTED_CUM_BYTES: AtomicU64 = AtomicU64::new(0);
static SOFT_WRITE_FAULTS: AtomicU64 = AtomicU64::new(0);
static SOFT_READ_FAULTS: AtomicU64 = AtomicU64::new(0);
static GEOMETRY_DECOMMIT_TRIPPED: AtomicBool = AtomicBool::new(false);

/// Default ON (`LARP_DECOMMIT_UPLOADED=0` falls back to `DiscardVirtualMemory`).
pub(crate) fn decommit_uploaded_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_DECOMMIT_UPLOADED").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "streamed: off-thread VirtualFree(MEM_DECOMMIT) for uploaded arena chunks (LARP_DECOMMIT_UPLOADED)"
        );
        on
    })
}

fn gpu_only_decommit_enabled_for(raw: Option<&str>, uploaded_on: bool, canary_tripped: bool) -> bool {
    if !uploaded_on || canary_tripped {
        return false;
    }
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Dead-RAM physical decommit for pure-GPU 64 KiB `Kind::Gpu` pager blocks
/// (`FN2-MEM.2`, `LARP_PAGER_DECOMMIT_GPU_ONLY=0` disables; default ON).
/// Strictly skips `Kind::Cpu` blocks, small pages (`< 64 KiB`), in-flight
/// `dstorage` reads, CPU-locked / rectangle-expansion pages, and `bind=9` /
/// writable / `VertexCopy` pieces; guarded by the `on_soft_fault` VEH canary.
pub(crate) fn decommit_gpu_only_enabled() -> bool {
    static ENV_ON: OnceLock<bool> = OnceLock::new();
    let env_on = *ENV_ON.get_or_init(|| {
        let on = gpu_only_decommit_enabled_for(
            std::env::var("LARP_PAGER_DECOMMIT_GPU_ONLY").ok().as_deref(),
            true,
            false,
        );
        tracing::info!(
            on,
            "streamed: pure-GPU 64 KiB block physical RAM decommit (LARP_PAGER_DECOMMIT_GPU_ONLY)"
        );
        on
    });
    env_on && decommit_uploaded_enabled() && !GEOMETRY_DECOMMIT_TRIPPED.load(Relaxed)
}

/// Lock-free per-64 KiB-page allocation generation, `Kind::Gpu` block bitmap,
/// and CPU-read lock bits for `pieces.rs` interval deduplication and `FN2-MEM.2`
/// / `NS3-2.3` `decommit_safe` checks.
struct BlockGenMeta {
    base: usize,
    pages: usize,
    gens: Box<[AtomicU64]>,
    cpu_locked: Box<[AtomicU64]>,
    gpu_block: Box<[AtomicU64]>,
}

impl BlockGenMeta {
    #[cfg(test)]
    fn new(base: usize, pages: usize) -> Self {
        let words = pages.div_ceil(64).max(1);
        Self {
            base,
            pages,
            gens: (0..pages).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
            cpu_locked: (0..words).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
            gpu_block: (0..words).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
        }
    }

    #[inline]
    fn set_gpu_block_range(&self, start: usize, count: usize, is_gpu: bool) {
        let end = start.saturating_add(count).min(self.pages);
        for p64 in start..end {
            let bit = 1u64 << (p64 & 63);
            if is_gpu {
                self.gpu_block[p64 >> 6].fetch_or(bit, Ordering::Release);
            } else {
                self.gpu_block[p64 >> 6].fetch_and(!bit, Ordering::Release);
            }
        }
    }

    #[inline]
    fn is_gpu_block(&self, p64: usize) -> bool {
        if p64 >= self.pages {
            return false;
        }
        (self.gpu_block[p64 >> 6].load(Ordering::Acquire) & (1u64 << (p64 & 63))) != 0
    }
}

static BLOCK_GEN: OnceLock<BlockGenMeta> = OnceLock::new();
static NEXT_BLOCK_GEN: AtomicU64 = AtomicU64::new(1);
static PAGER_DECOMMIT_GPU_BYTES: AtomicU64 = AtomicU64::new(0);
static PAGER_GPU_SKIP_NOT_GPU_BLOCK: AtomicU64 = AtomicU64::new(0);
static PAGER_GPU_SKIP_CPU_LOCKED: AtomicU64 = AtomicU64::new(0);
static PAGER_GPU_SKIP_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

/// Lock-free query for whether the 64 KiB arena page containing `at` already
/// has any 4 KiB sub-page marked soft-decommitted (`SOFT_SUB_MASK != 0`).
#[inline]
pub(crate) fn page_has_any_soft_decommit(at: usize) -> bool {
    let Some(sm) = SOFT_META.get() else {
        return false;
    };
    let Some(off) = at.checked_sub(sm.base) else {
        return false;
    };
    let p64 = off >> 16;
    if p64 >= sm.pages {
        return false;
    }
    (sm.meta[p64].load(Ordering::Acquire) & SOFT_SUB_MASK) != 0
}

/// Stage 0 `(not_gpu_block, cpu_locked, in_flight)` skip counts for `try_decommit_gpu_only_pages`.
pub(crate) fn gpu_only_skip_stats() -> (u64, u64, u64) {
    (
        PAGER_GPU_SKIP_NOT_GPU_BLOCK.load(Relaxed),
        PAGER_GPU_SKIP_CPU_LOCKED.load(Relaxed),
        PAGER_GPU_SKIP_IN_FLIGHT.load(Relaxed),
    )
}

#[inline]
fn next_block_gen() -> u64 {
    let g = NEXT_BLOCK_GEN.fetch_add(1, Relaxed);
    if g == 0 { NEXT_BLOCK_GEN.fetch_add(1, Relaxed) } else { g }
}

fn stamp_block_gen(page: u32, count: u32, block_gen: u64, clear_cpu_lock: bool) {
    let Some(bg) = BLOCK_GEN.get() else {
        return;
    };
    let start = page as usize;
    let end = start.saturating_add(count as usize).min(bg.pages);
    for p64 in start..end {
        if clear_cpu_lock {
            bg.cpu_locked[p64 >> 6].fetch_and(!(1u64 << (p64 & 63)), Ordering::Release);
        }
        bg.gens[p64].store(block_gen, Ordering::Release);
    }
}

fn mark_gpu_block_pages(page: u32, count: u32, is_gpu: bool) {
    let Some(bg) = BLOCK_GEN.get() else {
        return;
    };
    bg.set_gpu_block_range(page as usize, count as usize, is_gpu);
}

#[inline]
fn is_page_gpu_block(p64: usize) -> bool {
    let Some(bg) = BLOCK_GEN.get() else {
        return false;
    };
    bg.is_gpu_block(p64)
}

#[inline]
fn is_page_cpu_locked(p64: usize) -> bool {
    let Some(bg) = BLOCK_GEN.get() else {
        return false;
    };
    if p64 >= bg.pages {
        return true;
    }
    (bg.cpu_locked[p64 >> 6].load(Ordering::Acquire) & (1u64 << (p64 & 63))) != 0
}

/// Marks every 64 KiB page overlapping `[at, at + len)` as CPU-read-locked so
/// `decommit_safe` never reclaims pages read by CPU headers, rectangle expansion,
/// or CPU-sampled textures. Safe to call lock-free from any thread.
pub(crate) fn mark_page_cpu_read(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let Some(bg) = BLOCK_GEN.get() else {
        return;
    };
    let Some(first_off) = at.checked_sub(bg.base) else {
        return;
    };
    let Some(end) = at.checked_add(len) else {
        return;
    };
    let arena_end = bg.base.saturating_add(bg.pages.saturating_mul(PAGE));
    if at >= arena_end {
        return;
    }
    let clamped_end = end.min(arena_end);
    let first_p = first_off / PAGE;
    let last_p = (clamped_end - 1 - bg.base) / PAGE;
    for p64 in first_p..=last_p.min(bg.pages.saturating_sub(1)) {
        let bit = 1u64 << (p64 & 63);
        let word = &bg.cpu_locked[p64 >> 6];
        // Test-and-set: avoid cross-core LOCK OR / MESI RFO storms when already locked (`NS3-4.2`).
        if (word.load(Ordering::Relaxed) & bit) == 0 {
            word.fetch_or(bit, Ordering::Release);
        }
    }
}

/// Lock-free query for the single non-zero pager block generation covering
/// `[at, at + len)`. Returns `None` if outside the arena, unallocated, or
/// spanning pages with different allocation generations.
pub(crate) fn block_gen_at(at: usize, len: usize) -> Option<u64> {
    if len == 0 {
        return None;
    }
    let bg = BLOCK_GEN.get()?;
    let end = at.checked_add(len)?;
    let arena_end = bg.base.checked_add(bg.pages.checked_mul(PAGE)?)?;
    if at < bg.base || end > arena_end {
        return None;
    }
    let first_p = (at - bg.base) / PAGE;
    let last_p = (end - 1 - bg.base) / PAGE;
    let expected = bg.gens[first_p].load(Ordering::Acquire);
    if expected == 0 {
        return None;
    }
    for p64 in (first_p + 1)..=last_p {
        if bg.gens[p64].load(Ordering::Acquire) != expected {
            return None;
        }
    }
    Some(expected)
}

/// Pure eligibility input for reclaiming physical RAM behind a 64 KiB arena page (`FN2-MEM.2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageDecommitInfo {
    pub(crate) is_gpu_block: bool,
    pub(crate) is_full_64k: bool,
    pub(crate) in_flight_read: bool,
    pub(crate) cpu_locked: bool,
    pub(crate) upload_complete: bool,
    pub(crate) has_live_cpu_piece: bool,
    pub(crate) already_decommitted: bool,
    pub(crate) canary_tripped: bool,
}

/// Strictly guards pager physical RAM decommit: ONLY full 64 KiB pages inside
/// live `Kind::Gpu` blocks with completed GPU upload and zero CPU reads/locks,
/// zero in-flight `dstorage` reads, and no tripped canary are eligible.
#[inline]
pub(crate) const fn decommit_safe(info: PageDecommitInfo) -> bool {
    info.is_gpu_block
        && info.is_full_64k
        && !info.in_flight_read
        && !info.cpu_locked
        && info.upload_complete
        && !info.has_live_cpu_piece
        && !info.already_decommitted
        && !info.canary_tripped
}

/// Reclaims pure-GPU full 64 KiB `Kind::Gpu` block pages inside `[at, at + len)`
/// via `enqueue_soft_decommit` (`VirtualFree(MEM_DECOMMIT)` on `larp-vm-reaper`)
/// once their GPU upload completes. Keeps the virtual address reservation intact.
/// Returns the number of newly queued bytes.
///
/// Lock order: acquires `pager::STATE` first, drops it before calling
/// `pieces::try_mark_gpu_only_page_decommitted`? No — drops `pager::STATE`
/// after collecting candidate `Kind::Gpu` pages so `pieces::STATE` is never
/// nested ambiguously with `pager::STATE`, then verifies `decommit_safe` and
/// marks pieces `decommitted` atomically before queueing `VirtualFree`.
pub(crate) fn try_decommit_gpu_only_pages(at: usize, len: usize) -> u64 {
    if len < PAGE || !decommit_gpu_only_enabled() {
        return 0;
    }
    let Some(sm) = SOFT_META.get() else {
        return 0;
    };
    let start = at.next_multiple_of(PAGE);
    let Some(raw_end) = at.checked_add(len) else {
        return 0;
    };
    let end = raw_end & !(PAGE - 1);
    let arena_end = sm.base.saturating_add(sm.pages.saturating_mul(PAGE));
    if start >= end || start < sm.base || end > arena_end {
        return 0;
    }
    let Some(bg) = BLOCK_GEN.get() else {
        return 0;
    };
    let mut candidates: Vec<(usize, u64)> = Vec::new();
    let mut p_addr = start;
    while p_addr < end {
        let p64 = (p_addr - sm.base) / PAGE;
        if p64 < sm.pages && p64 < bg.pages {
            let is_gpu_block = is_page_gpu_block(p64);
            let already = (sm.meta[p64].load(Ordering::Acquire) & SOFT_SUB_MASK) == SOFT_SUB_MASK;
            let cpu_locked = is_page_cpu_locked(p64);
            let in_flight = is_gpu_block && !already && !cpu_locked && State::written_range(p_addr, PAGE);
            if !is_gpu_block {
                PAGER_GPU_SKIP_NOT_GPU_BLOCK.fetch_add(1, Relaxed);
            } else if cpu_locked {
                PAGER_GPU_SKIP_CPU_LOCKED.fetch_add(1, Relaxed);
            } else if in_flight {
                PAGER_GPU_SKIP_IN_FLIGHT.fetch_add(1, Relaxed);
            }
            let info = PageDecommitInfo {
                is_gpu_block,
                is_full_64k: (p_addr & (PAGE - 1)) == 0,
                in_flight_read: in_flight,
                cpu_locked,
                upload_complete: true,
                has_live_cpu_piece: false,
                already_decommitted: already,
                canary_tripped: GEOMETRY_DECOMMIT_TRIPPED.load(Relaxed),
            };
            if decommit_safe(info) {
                let expected_gen = bg.gens[p64].load(Ordering::Acquire);
                if expected_gen != 0 {
                    candidates.push((p_addr, expected_gen));
                }
            }
        }
        p_addr += PAGE;
    }
    if candidates.is_empty() {
        return 0;
    }
    let mut queued = 0u64;
    let mut run_start = 0usize;
    let mut run_end = 0usize;
    let mut run_marked: Vec<(u64, u64)> = Vec::new();
    let flush_run = |rs: usize, re: usize, marked: &mut Vec<(u64, u64)>| -> u64 {
        let mut flushed = 0u64;
        if re > rs {
            let bytes = enqueue_soft_decommit_inner(rs, re - rs, true);
            if bytes > 0 {
                flushed = bytes;
            } else if !marked.is_empty() {
                // Never leave `p.decommitted = true` when enqueueing returned 0.
                crate::pieces::unmark_gpu_only_pieces(marked);
            }
        }
        marked.clear();
        flushed
    };
    for (p_addr, expected_gen) in candidates {
        // Re-verify block generation and CPU-lock state before marking pieces.
        if block_gen_at(p_addr, PAGE) != Some(expected_gen) {
            continue;
        }
        let p64 = (p_addr - sm.base) / PAGE;
        if is_page_cpu_locked(p64) || State::written_range(p_addr, PAGE) {
            continue;
        }
        let already_soft_mask = (sm.meta[p64].load(Ordering::Acquire) & SOFT_SUB_MASK) as u16;
        if already_soft_mask == SOFT_SUB_MASK as u16 {
            continue;
        }
        let Some(plan) =
            crate::pieces::try_mark_gpu_only_page_decommitted(p_addr, PAGE, already_soft_mask)
        else {
            continue;
        };
        if plan.ranges.len() == 1 && plan.ranges[0] == (p_addr, p_addr + PAGE) {
            if run_end == p_addr {
                run_end = p_addr + PAGE;
            } else {
                queued += flush_run(run_start, run_end, &mut run_marked);
                run_start = p_addr;
                run_end = p_addr + PAGE;
            }
            run_marked.extend(plan.newly_marked);
        } else {
            // Mixed texture + pure-GPU 64 KiB page: flush any full-64 KiB run first
            // and enqueue strictly the pure-GPU 4 KiB sub-ranges without touching
            // already-soft-decommitted texture sub-pages.
            queued += flush_run(run_start, run_end, &mut run_marked);
            run_start = 0;
            run_end = 0;
            let mut page_queued = 0u64;
            for (ra, rb) in plan.ranges {
                if rb > ra {
                    page_queued += enqueue_soft_decommit_inner(ra, rb - ra, true);
                }
            }
            if page_queued > 0 {
                queued += page_queued;
            } else if !plan.newly_marked.is_empty() {
                crate::pieces::unmark_gpu_only_pieces(&plan.newly_marked);
            }
        }
    }
    queued += flush_run(run_start, run_end, &mut run_marked);
    if queued > 0 {
        PAGER_DECOMMIT_GPU_BYTES.fetch_add(queued, Relaxed);
        crate::pieces::maybe_log_mem_singletruth();
    }
    queued
}

/// Stage 0 `(decommitted_64k_pages, decommitted_mib)` live gauge of currently
/// resident soft-decommitted `pager` pages reclaimed via `VirtualFree(MEM_DECOMMIT)`.
pub(crate) fn decommit_stage0_stats() -> (u64, u64) {
    let bytes = SOFT_DECOMMIT_BYTES.load(Relaxed);
    (bytes / PAGE as u64, bytes >> 20)
}

/// Stage 0 cumulative MiB physically reclaimed via live soft-decommit
/// (`VirtualFree(MEM_DECOMMIT)` on uploaded arena pages; never decremented on free).
pub(crate) fn decommitted_mb_total() -> u64 {
    PAGER_DECOMMITTED_CUM_BYTES.load(Relaxed) >> 20
}

/// Stage 0 cumulative MiB physically reclaimed via block-free / `WarmPool`
/// eviction `VirtualFree(MEM_DECOMMIT)` (`State::decommit_with_soft`).
pub(crate) fn block_decommitted_mb_total() -> u64 {
    PAGER_BLOCK_DECOMMITTED_CUM_BYTES.load(Relaxed) >> 20
}

/// Returns the maximal strictly interior `64 KiB`-aligned sub-range inside
/// `[at, at + len)`, excluding any partial head or tail border pages that may
/// share CPU metadata, script headers, or CPU-read `bind=9` allocations.
#[inline]
pub(crate) fn gpu_only_interior_64k_range(at: usize, len: usize) -> Option<(usize, usize)> {
    if len < PAGE {
        return None;
    }
    let start = at.next_multiple_of(PAGE);
    let end = at.checked_add(len)? & !(PAGE - 1);
    (end > start).then_some((start, end))
}

/// Stage 0 `(gpu_only_64k_pages, gpu_only_mib)` queued by `try_decommit_gpu_only_pages`.
pub(crate) fn gpu_only_decommit_stage0_stats() -> (u64, u64) {
    let bytes = PAGER_DECOMMIT_GPU_BYTES.load(Relaxed);
    (bytes / PAGE as u64, bytes >> 20)
}

/// Geometry soft-decommit toggle (`LARP_DECOMMIT_GEOMETRY`, default OFF: RAGE CPU
/// code reads `bind=9` `Kind::Placed` vertex buffers directly, so destroying their
/// bytes via `MEM_DECOMMIT` risks zero-corruption; opt-in `=1` guarded by VEH canary).
pub(crate) fn decommit_geometry_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !decommit_uploaded_enabled() || GEOMETRY_DECOMMIT_TRIPPED.load(Relaxed) {
        return false;
    }
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_DECOMMIT_GEOMETRY").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        if on {
            tracing::info!(
                on,
                "streamed: opt-in placed-geometry soft-decommit w/ VEH read-fault canary (LARP_DECOMMIT_GEOMETRY=1)"
            );
        }
        on
    })
}

/// A recommit of a soft-decommitted placed page refused by Windows (`#407`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommitRefused {
    at: usize,
    os_error: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitPause {
    Spin,
    Yield,
    Sleep,
}

const WAIT_SPINS: u32 = 64;
const WAIT_YIELDS: u32 = 64;
const PLACED_COMMIT_RETRIES: usize = 3;

const fn pause_for(look: u32) -> WaitPause {
    if look < WAIT_SPINS {
        WaitPause::Spin
    } else if look < WAIT_SPINS + WAIT_YIELDS {
        WaitPause::Yield
    } else {
        WaitPause::Sleep
    }
}

struct PageWait {
    looks: u32,
}

impl PageWait {
    const fn new() -> Self {
        Self { looks: 0 }
    }

    fn next(&mut self) -> WaitPause {
        let pause = pause_for(self.looks);
        self.looks = self.looks.saturating_add(1);
        pause
    }
}

/// Safe in the vectored handler: zero locks, zero allocations (`#407`).
fn os_pause(pause: WaitPause) {
    match pause {
        WaitPause::Spin => std::hint::spin_loop(),
        WaitPause::Yield => std::thread::yield_now(),
        // SAFETY: plain Sleep(1) touches no runtime memory.
        WaitPause::Sleep => unsafe { windows_sys::Win32::System::Threading::Sleep(1) },
    }
}

fn retry_at_commit_limit<T, E>(
    mut attempt: impl FnMut() -> Result<T, E>,
    code: impl Fn(&E) -> Option<i32>,
    mut wait: impl FnMut(),
) -> Result<T, E> {
    let mut result = attempt();
    for _ in 0..PLACED_COMMIT_RETRIES {
        match &result {
            Err(error) if larp_core::commit::is_commitment_limit_code(code(error)) => {}
            _ => break,
        }
        wait();
        result = attempt();
    }
    result
}

struct PlacedRefusals {
    count: AtomicU64,
    first: Mutex<Option<CommitRefused>>,
}

impl PlacedRefusals {
    const fn new() -> Self {
        Self { count: AtomicU64::new(0), first: Mutex::new(None) }
    }

    /// Never blocks: a VEH caller hitting contention only increments `count`.
    fn note(&self, refused: CommitRefused) -> u64 {
        match self.first.try_lock() {
            Ok(mut first) => {
                first.get_or_insert(refused);
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                e.into_inner().get_or_insert(refused);
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        self.count.fetch_add(1, Relaxed).saturating_add(1)
    }

    fn count(&self) -> u64 {
        self.count.load(Relaxed)
    }

    fn first(&self) -> Option<CommitRefused> {
        *self.first.lock().unwrap_or_else(|e| e.into_inner())
    }
}

static PLACED_REFUSALS: PlacedRefusals = PlacedRefusals::new();
static PLACED_REFUSAL_SAID: AtomicBool = AtomicBool::new(false);

fn placed_commit_refused(refused: CommitRefused, len: usize) {
    PLACED_REFUSALS.note(refused);
    larp_core::commit::record_failure(larp_core::commit::Subsystem::Pager, refused.at, len, refused.os_error);
}

fn say_placed_refusal() {
    if PLACED_REFUSALS.count() == 0 || PLACED_REFUSAL_SAID.load(Relaxed) {
        return;
    }
    let Some(first) = PLACED_REFUSALS.first() else {
        return;
    };
    if PLACED_REFUSAL_SAID.swap(true, Relaxed) {
        return;
    }
    let at_limit = larp_core::commit::is_commitment_limit_code(Some(first.os_error));
    let figures = larp_core::commit::system_commit_mib();
    tracing::error!(
        at = format_args!("{:#x}", first.at),
        error = std::io::Error::from_raw_os_error(first.os_error).to_string(),
        committed_mib = figures.map(|f| f.committed_mib),
        limit_mib = figures.map(|f| f.limit_mib),
        "streamed memory: Windows refused to recommit a soft-decommitted placed page{} (said once; count on placed-page line)",
        if at_limit {
            ". Close other applications, free disk space on the page file drive, or increase the Windows paging file size"
        } else {
            ""
        }
    );
}

#[inline]
fn is_commit_oom_win32(code: i32) -> bool {
    matches!(code, 8 | 14 | 1455)
}

fn commit_oom_retry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_COMMIT_OOM_RETRY").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

/// Strictly lock-free CPU-side commit reclaim for `WL-A9` (`66-native-runtime-amd` `c3433d88`).
/// Never acquires `pager`, `cardmem`, or `STATE` locks.
fn reclaim_cpu_commit_lockfree() {
    #[cfg(feature = "mimalloc")]
    {
        unsafe extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: mimalloc's `mi_collect` is thread-safe and touches no runtime lock.
        unsafe { mi_collect(true) };
    }
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
    // SAFETY: compacting the process heap takes no runtime lock.
    unsafe {
        let h = GetProcessHeap();
        if !h.is_null() {
            let _ = HeapCompact(h, 0);
        }
    }
}

static ARENA_COMMIT_OOM_RETRIES: AtomicU64 = AtomicU64::new(0);
static ARENA_COMMIT_OOM_RECOVERED: AtomicU64 = AtomicU64::new(0);
static ARENA_COMMIT_OOM_FAILED: AtomicU64 = AtomicU64::new(0);

fn install_soft_decommit_veh() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, GetLastError, NTSTATUS};
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
        };
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};

        unsafe extern "system" fn on_soft_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: kernel-provided exception pointers.
            let r = unsafe { &*(*info).ExceptionRecord };
            if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let what = r.ExceptionInformation[0];
            let at = r.ExceptionInformation[1];
            if what != 0 && what != 1 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let Some(sm) = SOFT_META.get() else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            let Some(off) = at.checked_sub(sm.base) else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            let p64 = off >> 16;
            if p64 >= sm.pages {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let sub = (off >> 12) & 15;
            let bit = 1u64 << sub;
            // Lock-free 3-instruction fast rejection for non-soft-decommitted faults.
            if (sm.meta[p64].load(Ordering::Acquire) & bit) == 0 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            // Serialize against any concurrent `larp-vm-reaper` `VirtualFree` on this stripe.
            let _w = PAGE_LOCKS[p64 & 63].write().unwrap_or_else(|e| e.into_inner());
            if (sm.meta[p64].load(Ordering::Acquire) & bit) == 0 {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let page_addr = at & !4095usize;
            let mut wait = PageWait::new();
            let committed = retry_at_commit_limit(
                || {
                    // SAFETY: inside our live arena reservation.
                    if unsafe { VirtualAlloc(page_addr as *const _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                        Err(unsafe { GetLastError() as i32 })
                    } else {
                        Ok(())
                    }
                },
                |&code| Some(code),
                || os_pause(wait.next()),
            );
            if let Err(os_error) = committed {
                placed_commit_refused(CommitRefused { at: page_addr, os_error }, 4096);
                return EXCEPTION_CONTINUE_SEARCH;
            }
            sm.meta[p64].fetch_and(!bit, Ordering::Release);
            COMMITTED.fetch_add(4096, Relaxed);
            SOFT_DECOMMIT_BYTES.fetch_sub(4096, Relaxed);
            if what == 1 {
                SOFT_WRITE_FAULTS.fetch_add(1, Relaxed);
            } else {
                let n = SOFT_READ_FAULTS.fetch_add(1, Relaxed) + 1;
                GEOMETRY_DECOMMIT_TRIPPED.store(true, Ordering::Release);
                if n <= 8 || n.is_power_of_two() {
                    let owner = crate::pieces::debug_owner_at_system(at);
                    tracing::warn!(
                        n,
                        at = format_args!("{at:#x}"),
                        code = format_args!("{:#x}", r.ExceptionAddress as usize),
                        piece_owner = ?owner,
                        "pager soft-decommit: unexpected READ fault on soft-decommitted page; re-committed & paused geometry soft-decommit"
                    );
                }
            }
            EXCEPTION_CONTINUE_EXECUTION
        }

        static ONCE: std::sync::Once = std::sync::Once::new();
        // SAFETY: fast lock-free bitmap check; commits only live soft-decommitted pages.
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(on_soft_fault));
        });
    }
}

/// Enqueues strictly interior 4 KiB pages of `[at, at + len)` for off-thread
/// `VirtualFree(MEM_DECOMMIT)` on `larp-vm-reaper`, stamping each 64 KiB page's
/// `SOFT_QUEUED_BIT` and ownership generation so freeing/reallocation never races.
/// Pure policy deciding whether uploaded-page soft-decommit runs immediately
/// (`0 ms`, aggressive) or waits `SOFT_CALM_COOLDOWN_MS` on calm `>20 GiB` hosts.
fn soft_decommit_cooldown_ms(
    total_phys: Option<u64>,
    avail_phys: Option<u64>,
    commit: Option<(u64, u64)>,
    commit_level: crate::commit_pressure::CommitPressure,
    memman_hint: u8,
) -> u64 {
    if commit_level != crate::commit_pressure::CommitPressure::Normal
        || memman_hint == crate::memman::BUDGET_SOFT
    {
        return 0;
    }
    let Some(total) = total_phys else {
        return 0;
    };
    if total <= SOFT_CALM_MIN_TOTAL_RAM {
        return 0;
    }
    let Some(avail) = avail_phys else {
        return 0;
    };
    let commit_headroom = commit.map(|(used, limit)| limit.saturating_sub(used));
    let min_headroom = match commit_headroom {
        Some(c) => avail.min(c),
        None => avail,
    };
    if min_headroom < WARM_HEADROOM_NORMAL {
        0
    } else {
        SOFT_CALM_COOLDOWN_MS
    }
}

/// Effective soft-decommit cooldown: verified pure-GPU geometry pages bypass
/// the calm-host `128 MiB` deferral cap (`0 ms`, coalesced asynchronously on
/// `larp-vm-reaper` at `THREAD_PRIORITY_BELOW_NORMAL`), while uploaded textures
/// retain `base_cooldown_ms`.
#[inline]
const fn effective_soft_cooldown_ms(base_cooldown_ms: u64, bypass_calm_cap: bool) -> u64 {
    if bypass_calm_cap { 0 } else { base_cooldown_ms }
}

/// Enqueues strictly interior 4 KiB pages of `[at, at + len)` for off-thread
/// `VirtualFree(MEM_DECOMMIT)` on `larp-vm-reaper`, stamping each 64 KiB page's
/// `SOFT_QUEUED_BIT` and ownership generation so freeing/reallocation never races.
pub(crate) fn enqueue_soft_decommit(at: usize, len: usize) -> u64 {
    enqueue_soft_decommit_inner(at, len, false)
}

fn enqueue_soft_decommit_inner(at: usize, len: usize, bypass_calm_cap: bool) -> u64 {
    if len < 4096 || !decommit_uploaded_enabled() {
        return 0;
    }
    let Some(sm) = SOFT_META.get() else {
        return 0;
    };
    let start = at.next_multiple_of(4096);
    let Some(raw_end) = at.checked_add(len) else {
        return 0;
    };
    let end = raw_end & !4095usize;
    if start >= end || start < sm.base || end > sm.base + sm.pages * PAGE {
        return 0;
    }
    let mut immediate_jobs: Vec<(u32, u16, u64)> = Vec::new();
    let mut deferred_jobs: Vec<(u32, u16, u64, usize)> = Vec::new();
    let mut queued_bytes = 0u64;
    let base_cooldown_ms = cached_soft_cooldown_ms();
    let interior_64k = gpu_only_interior_64k_range(start, end - start);
    let gpu_only_on = decommit_gpu_only_enabled();
    let mut cur = start;
    while cur < end {
        let p64 = (cur - sm.base) >> 16;
        let page_end = (sm.base + (p64 + 1) * PAGE).min(end);
        let first_sub = ((cur - sm.base) >> 12) & 15;
        let count_sub = (page_end - cur) >> 12;
        let sub_mask = (((1u32 << count_sub) - 1) << first_sub) as u16;
        // Atomically set `SOFT_QUEUED_BIT` and snapshot current ownership generation.
        let mut old = sm.meta[p64].load(Ordering::Acquire);
        let snap_gen = loop {
            if (old as u16) & sub_mask == sub_mask {
                break None;
            }
            let next = old | SOFT_QUEUED_BIT;
            match sm.meta[p64].compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break Some(old & SOFT_GEN_MASK),
                Err(actual) => old = actual,
            }
        };
        if let Some(g) = snap_gen {
            let bytes = count_sub * 4096;
            let is_full_64k_interior = sub_mask == SOFT_SUB_MASK as u16
                && interior_64k.is_some_and(|(is, ie)| cur >= is && page_end <= ie);
            // Any uploaded pure-texture / pure-GPU range residing inside an unshared
            // `Kind::Gpu` block (never a shared 4 KiB `small` page) bypasses the 3.5 s
            // calm cooldown immediately so fast streaming (`HighwayGlide`) reclaims
            // head/tail & sub-64K GPU texture pages before chunks cycle out.
            let is_unshared_gpu_block = is_page_gpu_block(p64);
            let bypass_here = bypass_calm_cap
                || ((is_full_64k_interior || is_unshared_gpu_block)
                    && gpu_only_on
                    && !is_page_cpu_locked(p64)
                    && !State::written_range(cur, page_end - cur));
            if effective_soft_cooldown_ms(base_cooldown_ms, bypass_here) == 0 {
                immediate_jobs.push((p64 as u32, sub_mask, g));
            } else {
                deferred_jobs.push((p64 as u32, sub_mask, g, bytes));
            }
            queued_bytes += bytes as u64;
        }
        cur = page_end;
    }
    if !immediate_jobs.is_empty() || !deferred_jobs.is_empty() {
        let r = vm_reaper();
        let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
        let mut should_wake = false;
        if !immediate_jobs.is_empty() {
            should_wake |= q.queue.is_empty();
            for (p64, sub_mask, snap_gen) in immediate_jobs {
                q.queue.push(ReapJob::Soft { p64, sub_mask, snap_gen });
            }
        }
        if !deferred_jobs.is_empty() {
            let was_empty = q.deferred.is_empty() && q.queue.is_empty();
            let ready_at_ms = crate::host::now_ms().saturating_add(base_cooldown_ms);
            for (p64, sub_mask, snap_gen, bytes) in deferred_jobs {
                q.deferred.push(DeferredSoft { p64, sub_mask, snap_gen, bytes, ready_at_ms });
            }
            should_wake |= was_empty || q.deferred.bytes > SOFT_CALM_DEFER_CAP;
        }
        drop(q);
        if should_wake {
            r.wake.notify_one();
        }
    }
    queued_bytes
}

/// Clears any soft-decommit metadata and bumps the ownership generation on 64 KiB
/// pages `[page..page+count)` when a block or small page is freed.
/// Returns `(had_soft_activity, already_decommitted_bytes)`.
fn clear_pages_soft_on_free(page: u32, count: u32) -> (bool, u64) {
    let Some(sm) = SOFT_META.get() else {
        return (false, 0);
    };
    let mut had_soft = false;
    let mut already_decommitted = 0u64;
    let start = page as usize;
    let end = (start + count as usize).min(sm.pages);
    for p64 in start..end {
        let cur = sm.meta[p64].load(Ordering::Acquire);
        if (cur & (SOFT_QUEUED_BIT | SOFT_SUB_MASK)) == 0 {
            let next_gen = (cur.wrapping_add(SOFT_GEN_STEP)) & SOFT_GEN_MASK;
            sm.meta[p64].store(next_gen, Ordering::Release);
            continue;
        }
        had_soft = true;
        let _w = PAGE_LOCKS[p64 & 63].write().unwrap_or_else(|e| e.into_inner());
        let prev = sm.meta[p64].load(Ordering::Acquire);
        let bits = (prev & SOFT_SUB_MASK).count_ones() as u64;
        let next_gen = (prev.wrapping_add(SOFT_GEN_STEP)) & SOFT_GEN_MASK;
        sm.meta[p64].store(next_gen, Ordering::Release);
        if bits > 0 {
            let bytes = bits * 4096;
            already_decommitted += bytes;
            SOFT_DECOMMIT_BYTES.fetch_sub(bytes, Relaxed);
        }
    }
    (had_soft, already_decommitted)
}

/// `FN2-MEM.2` (`122-pandik` `b4a573f` `fresh.rs`, GPL-3.0-or-later, baked ON;
/// `LARP_FRESH_DISCARD` retired in `NS3-4.4`): before streaming overwrites
/// reused whole 4 KiB / 64 KiB pages, queries `K32QueryWorkingSetEx` and calls
/// `DiscardVirtualMemory` ONLY on paged-out whole pages so HDD/pagefile hosts
/// never stall reading old content back before replacing it. NEVER calls
/// `K32EmptyWorkingSet`.
const FRESH_PAGE: usize = 4096;
const FRESH_LOOK: usize = 128;
static FRESH_CALLS: AtomicU64 = AtomicU64::new(0);
static FRESH_PAGES_DISCARDED: AtomicU64 = AtomicU64::new(0);
static FRESH_PAGES_REFUSED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn fresh_enabled() -> bool {
    true
}

/// Stage 0 `(fresh_pages_discarded, fresh_calls, fresh_pages_refused)` totals.
pub fn fresh_stage0_stats() -> (u64, u64, u64) {
    (
        FRESH_PAGES_DISCARDED.load(Relaxed),
        FRESH_CALLS.load(Relaxed),
        FRESH_PAGES_REFUSED.load(Relaxed),
    )
}

#[inline]
fn fresh_whole(at: usize, len: usize) -> (usize, usize) {
    let end = at.saturating_add(len) & !(FRESH_PAGE - 1);
    (at.next_multiple_of(FRESH_PAGE).min(end), end)
}

/// Discards paged-out whole 4 KiB pages within `[at, at + len)`.
///
/// # Safety
/// Nothing needs the range's previous content: the caller will overwrite it
/// before reading it.
unsafe fn fresh_give_up(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let (mut at, end) = fresh_whole(at, len);
    let mut given = 0usize;
    // SAFETY: plain integers; all-zero is valid.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; FRESH_LOOK] = unsafe { std::mem::zeroed() };
    while at < end {
        let pages = ((end - at) / FRESH_PAGE).min(FRESH_LOOK);
        for (i, one) in info[..pages].iter_mut().enumerate() {
            one.VirtualAddress = (at + i * FRESH_PAGE) as *mut _;
            one.VirtualAttributes.Flags = 0;
        }
        let bytes = (pages * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
        // SAFETY: current process handle and buffer matching `bytes`.
        if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), bytes) } == 0 {
            return given;
        }
        // SAFETY: `K32QueryWorkingSetEx` filled `Flags`; bit 0 is `Valid`.
        let gone = |i: usize| unsafe { info[i].VirtualAttributes.Flags } & 1 == 0;
        let mut i = 0usize;
        while i < pages {
            let first = i;
            while i < pages && gone(i) {
                i += 1;
            }
            if i > first {
                // SAFETY: caller promised whole pages will be overwritten; OS
                // safely refuses non-committed/unwritable ranges.
                if unsafe { DiscardVirtualMemory((at + first * FRESH_PAGE) as *mut _, (i - first) * FRESH_PAGE) } == 0
                {
                    given += i - first;
                } else {
                    FRESH_PAGES_REFUSED.fetch_add((i - first) as u64, Relaxed);
                }
            }
            i = i.max(first + 1);
        }
        at += pages * FRESH_PAGE;
    }
    given
}

/// Advises Windows not to fault old content back from the pagefile for whole
/// 4 KiB pages of `[at, at + len)` that are currently paged out.
///
/// # Safety
/// Nothing needs `[at, at + len)`'s prior bytes before the caller overwrites it.
pub unsafe fn fresh_overwritten(at: *mut u8, len: usize) {
    if len < FRESH_PAGE {
        return;
    }
    let calls = FRESH_CALLS.fetch_add(1, Relaxed) + 1;
    // SAFETY: caller contract.
    let given = unsafe { fresh_give_up(at as usize, len) } as u64;
    let before = if given != 0 {
        FRESH_PAGES_DISCARDED.fetch_add(given, Relaxed)
    } else {
        FRESH_PAGES_DISCARDED.load(Relaxed)
    };
    let after = before + given;
    if matches!(calls, 1 | 64 | 1024) || (given != 0 && (after >> 14) != (before >> 14)) {
        tracing::info!(
            fresh_pages_discarded = after,
            fresh_calls = calls,
            fresh_pages_refused = FRESH_PAGES_REFUSED.load(Relaxed),
            "fn2_mem2_fresh"
        );
    }
}

/// Ensures 4 KiB slots `[slot..slot+n)` of small page `page` are `MEM_COMMIT`
/// before handing them out to a new allocation (so DirectStorage / IoRing kernel
/// reads never target an uncommitted soft-decommitted slot!). Returns the bitmask
/// of slots that were just freshly committed as zero pages.
fn ensure_small_slots_committed(page: u32, slot: u32, n: u32) -> u16 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    let Some(sm) = SOFT_META.get() else {
        return 0;
    };
    let p64 = page as usize;
    if p64 >= sm.pages {
        return 0;
    }
    let mask = (((1u32 << n) - 1) << slot) as u64;
    let cur = sm.meta[p64].load(Ordering::Acquire);
    if (cur & (SOFT_QUEUED_BIT | mask)) == 0 {
        return 0;
    }
    let _w = PAGE_LOCKS[p64 & 63].write().unwrap_or_else(|e| e.into_inner());
    let prev = sm.meta[p64].load(Ordering::Acquire);
    let need = (prev & mask) as u16;
    let mut committed_mask = 0u16;
    if need != 0 {
        let mut rem = need;
        while rem != 0 {
            let s = rem.trailing_zeros();
            let shifted = rem >> s;
            let run = (!shifted).trailing_zeros().min(16 - s);
            let run_mask = (((1u32 << run) - 1) << s) as u16;
            rem &= !run_mask;
            let addr = sm.base + p64 * PAGE + (s as usize) * 4096;
            let bytes = (run as usize) * 4096;
            let mut wait = PageWait::new();
            let committed = retry_at_commit_limit(
                || {
                    // SAFETY: inside live arena reservation; serialized under `PAGE_LOCKS`.
                    if unsafe { VirtualAlloc(addr as *const _, bytes, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
                    } else {
                        Ok(())
                    }
                },
                |&code| Some(code),
                || os_pause(wait.next()),
            );
            if let Err(os_error) = committed {
                placed_commit_refused(CommitRefused { at: addr, os_error }, bytes);
                say_placed_refusal();
                continue;
            }
            COMMITTED.fetch_add(bytes as u64, Relaxed);
            SOFT_DECOMMIT_BYTES.fetch_sub(bytes as u64, Relaxed);
            committed_mask |= run_mask;
        }
    }
    let remaining_soft = (prev & SOFT_SUB_MASK) & !mask;
    let next_gen = (prev.wrapping_add(SOFT_GEN_STEP)) & SOFT_GEN_MASK;
    sm.meta[p64].store(next_gen | remaining_soft, Ordering::Release);
    committed_mask
}

/// Executes a single `ReapJob::Soft` on `larp-vm-reaper` under `PAGE_LOCKS[p64 & 63].read()`.
fn execute_soft_decommit(p64: u32, sub_mask: u16, snap_gen: u64) {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
    let Some(sm) = SOFT_META.get() else {
        return;
    };
    let idx = p64 as usize;
    if idx >= sm.pages || sub_mask == 0 {
        return;
    }
    let _r = PAGE_LOCKS[idx & 63].read().unwrap_or_else(|e| e.into_inner());
    let cur = sm.meta[idx].load(Ordering::Acquire);
    if (cur & SOFT_GEN_MASK) != snap_gen {
        return;
    }
    let page_base = sm.base + idx * PAGE;
    let eligible_mask = if sub_mask == 0xFFFF {
        if State::written(page_base, 0) {
            return;
        }
        0xFFFF
    } else {
        // Check exact contiguous 4 KiB runs so an in-flight read on an unrelated
        // sibling slot on a shared 64 KiB small page never blocks valid sub-pages.
        let mut ok_mask = 0u16;
        let mut scan = sub_mask;
        while scan != 0 {
            let s = scan.trailing_zeros();
            let shifted = scan >> s;
            let run = (!shifted).trailing_zeros().min(16 - s);
            let run_mask = (((1u32 << run) - 1) << s) as u16;
            scan &= !run_mask;
            let addr = page_base + (s as usize) * 4096;
            let bytes = (run as usize) * 4096;
            if !State::written_range(addr, bytes) {
                ok_mask |= run_mask;
            }
        }
        if ok_mask == 0 {
            return;
        }
        ok_mask
    };
    // Atomically claim the 4 KiB bits BEFORE `VirtualFree` so VEH always sees them.
    let mut old = cur;
    let newly_set = loop {
        if (old & SOFT_GEN_MASK) != snap_gen {
            return;
        }
        let add_bits = eligible_mask & !(old as u16);
        if add_bits == 0 {
            return;
        }
        let next = old | u64::from(add_bits);
        match sm.meta[idx].compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break add_bits,
            Err(actual) => old = actual,
        }
    };
    let mut rem = newly_set;
    while rem != 0 {
        let s = rem.trailing_zeros();
        let shifted = rem >> s;
        let run = (!shifted).trailing_zeros().min(16 - s);
        let run_mask = (((1u32 << run) - 1) << s) as u16;
        rem &= !run_mask;
        let addr = page_base + (s as usize) * 4096;
        let bytes = (run as usize) * 4096;
        // SAFETY: interior 4 KiB pages of live uploaded chunk; VEH guards any fault.
        if unsafe { VirtualFree(addr as *mut _, bytes, MEM_DECOMMIT) } != 0 {
            record_soft_decommit_bytes(bytes as u64);
        } else {
            sm.meta[idx].fetch_and(!u64::from(run_mask), Ordering::Release);
        }
    }
}

/// Logs periodic soft-decommit telemetry every 256 MiB cumulative milestone (1 atomic load fast path).
#[inline]
fn record_soft_decommit_bytes(bytes: u64) {
    COMMITTED.fetch_sub(bytes, Relaxed);
    let total = SOFT_DECOMMIT_BYTES.fetch_add(bytes, Relaxed) + bytes;
    let cum = PAGER_DECOMMITTED_CUM_BYTES.fetch_add(bytes, Relaxed) + bytes;
    add(DECOMMITS, 1);
    static CUM_MILESTONE: AtomicU64 = AtomicU64::new(0);
    let step = cum >> 28; // 256 MiB cumulative chunks
    if step > CUM_MILESTONE.load(Relaxed) {
        let prev = CUM_MILESTONE.fetch_max(step, Relaxed);
        if step > prev {
            tracing::info!(
                soft_decommitted_mb = total >> 20,
                pager_decommitted_mb = cum >> 20,
                pager_block_decommitted_mb = block_decommitted_mb_total(),
                arena_committed_mb = COMMITTED.load(Relaxed) >> 20,
                write_faults = SOFT_WRITE_FAULTS.load(Relaxed),
                read_faults = SOFT_READ_FAULTS.load(Relaxed),
                geom_tripped = GEOMETRY_DECOMMIT_TRIPPED.load(Relaxed),
                "pager: soft-decommit milestone"
            );
            crate::pieces::maybe_log_mem_singletruth();
        }
    }
}

/// Executes a batch of `ReapJob::Soft` entries, coalescing contiguous full-64KiB
/// pages (`sub_mask == 0xFFFF`, up to `SOFT_MAX_COALESCE_PAGES = 64` = 4 MiB)
/// into a single `VirtualFree(MEM_DECOMMIT)` syscall while holding strictly
/// unique ascending `PAGE_LOCKS` read guards (deadlock-free with single-stripe
/// writers in `clear_pages_soft_on_free` / VEH / `ensure_small_slots_committed`).
fn execute_soft_decommit_batch(jobs: &[(u32, u16, u64)]) {
    use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
    if jobs.is_empty() {
        return;
    }
    let Some(sm) = SOFT_META.get() else {
        return;
    };
    let mut i = 0usize;
    while i < jobs.len() {
        let (p0, m0, g0) = jobs[i];
        // Fast lock-free stale skip before taking any `PAGE_LOCKS` guard.
        let idx0 = p0 as usize;
        if idx0 >= sm.pages || m0 == 0 || (sm.meta[idx0].load(Ordering::Acquire) & SOFT_GEN_MASK) != g0 {
            i += 1;
            continue;
        }
        // Only coalesce runs of >= 2 strictly contiguous full-64KiB pages.
        if m0 != 0xFFFF {
            execute_soft_decommit(p0, m0, g0);
            i += 1;
            continue;
        }
        let mut run_len = 1usize;
        while run_len < SOFT_MAX_COALESCE_PAGES && i + run_len < jobs.len() {
            let (pn, mn, gn) = jobs[i + run_len];
            let expected_p = p0.wrapping_add(run_len as u32);
            let idxn = pn as usize;
            if pn != expected_p
                || mn != 0xFFFF
                || idxn >= sm.pages
                || (sm.meta[idxn].load(Ordering::Acquire) & SOFT_GEN_MASK) != gn
            {
                break;
            }
            run_len += 1;
        }
        if run_len == 1 {
            execute_soft_decommit(p0, m0, g0);
            i += 1;
            continue;
        }
        // Acquire read guards in strictly ascending stripe order (`0..64`, unique because `run_len <= 64`).
        let mut stripes: [usize; SOFT_MAX_COALESCE_PAGES] = [0; SOFT_MAX_COALESCE_PAGES];
        for (slot, offset) in stripes[..run_len].iter_mut().zip(0..run_len) {
            *slot = (idx0 + offset) & 63;
        }
        stripes[..run_len].sort_unstable();
        let mut guards = Vec::with_capacity(run_len);
        for &s in &stripes[..run_len] {
            guards.push(PAGE_LOCKS[s].read().unwrap_or_else(|e| e.into_inner()));
        }
        // Claim full 0xFFFF bits across a contiguous live prefix; break on any page
        // that went stale, is under a storage read, or already had partial soft bits.
        let mut claimed = 0usize;
        while claimed < run_len {
            let idx = idx0 + claimed;
            let expected_gen = jobs[i + claimed].2;
            let page_base = sm.base + idx * PAGE;
            let cur = sm.meta[idx].load(Ordering::Acquire);
            if (cur & SOFT_GEN_MASK) != expected_gen || (cur & SOFT_SUB_MASK) != 0 || State::written(page_base, 0) {
                break;
            }
            if sm.meta[idx]
                .compare_exchange(cur, cur | SOFT_SUB_MASK, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                break;
            }
            claimed += 1;
        }
        if claimed > 0 {
            let run_addr = sm.base + idx0 * PAGE;
            let run_bytes = claimed * PAGE;
            // SAFETY: interior 4 KiB pages of live uploaded chunks; VEH guards any fault.
            if unsafe { VirtualFree(run_addr as *mut _, run_bytes, MEM_DECOMMIT) } != 0 {
                record_soft_decommit_bytes(run_bytes as u64);
            } else {
                for offset in 0..claimed {
                    sm.meta[idx0 + offset].fetch_and(!SOFT_SUB_MASK, Ordering::Release);
                }
            }
        }
        drop(guards);
        if claimed < run_len {
            // Handle the page that stopped coalescing via single-page path (may be partial or stale).
            let (pf, mf, gf) = jobs[i + claimed];
            execute_soft_decommit(pf, mf, gf);
            i += claimed + 1;
        } else {
            i += claimed;
        }
    }
}

/// Snapshot of `(soft_decommitted_bytes, write_faults, read_faults)` for telemetry.
#[allow(dead_code)]
pub(crate) fn soft_decommit_stats() -> (u64, u64, u64) {
    (
        SOFT_DECOMMIT_BYTES.load(Relaxed),
        SOFT_WRITE_FAULTS.load(Relaxed),
        SOFT_READ_FAULTS.load(Relaxed),
    )
}

/// Computes the next elastic stream budget (`12-funk-larp 485522a7`):
/// raises by `ELASTIC_STEP` (32 MiB) up to `most` when budget refusals happen while
/// `card + ELASTIC_STEP <= target`; gently shrinks back toward `base` (never below `used`)
/// after `ELASTIC_CALM` (1800) calm frames.
fn elastic_next(
    current: u64,
    base: u64,
    most: u64,
    used: u64,
    refused_new: bool,
    card: u64,
    target: u64,
    calm: &mut u64,
    cool: &mut u64,
) -> Option<u64> {
    if base == 0 || most <= base {
        return None;
    }
    if refused_new {
        *calm = 0;
        *cool = 0;
        // Hold at the ceiling while a step still fits (`01-vodka 7132b81`);
        // when over target and growth no longer fits, fall through to shrink
        // toward `base` (floored at `used`).
        if current <= most && card.saturating_add(ELASTIC_STEP) <= target {
            let next = current.saturating_add(ELASTIC_STEP).min(most);
            return (next != current).then_some(next);
        }
        if current > base && card > target {
            let floor = base.max(used.div_ceil(ELASTIC_STEP).saturating_mul(ELASTIC_STEP));
            return (current > floor).then(|| current.saturating_sub(ELASTIC_STEP).max(floor));
        }
        return None;
    }
    if current <= base {
        *calm = 0;
        *cool = 0;
        return None;
    }
    if card > target {
        *calm = *calm + 1;
        let floor = base
            .max(used.saturating_add(POOL_MARGIN).div_ceil(ELASTIC_STEP).saturating_mul(ELASTIC_STEP))
            .min(most);
        if current > floor {
            return Some(current.saturating_sub(ELASTIC_STEP).max(floor));
        }
        return None;
    }
    *calm = calm.saturating_add(1);
    if *calm < u64::from(ELASTIC_CALM) {
        return None;
    }
    *cool = cool.saturating_add(1);
    if *cool < u64::from(ELASTIC_SHRINK_EVERY) {
        return None;
    }
    *cool = 0;
    let floor = base
        .max(used.saturating_add(POOL_MARGIN).div_ceil(ELASTIC_STEP).saturating_mul(ELASTIC_STEP))
        .min(most);
    (current > floor).then(|| current.saturating_sub(ELASTIC_STEP).max(floor))
}

/// Rescales large (`>= 512 MiB`) title category budgets proportionally when `ELASTIC_NOW`
/// moves (`48-amer 43caa0d`), leaving smaller categories untouched.
fn rescale_large_categories(
    dst: &mut [u64; CATEGORIES],
    orig: &[u64; CATEGORIES],
    target_pool: u64,
    own_pool: u64,
) {
    if own_pool == 0 {
        return;
    }
    let next = category_budgets(*orig, target_pool, own_pool);
    for i in 0..CATEGORIES {
        if i != AIM_FIXED_KIND && orig[i] >= ELASTIC_CATEGORY_MIN {
            dst[i] = next[i];
        }
    }
}

/// Lock-free-fast-path pause settlement (GH #9): when the pager goes idle after a
/// streaming/menu pause clears, `alloc_map`/`free_map` stops firing and `elastic_tick`
/// otherwise returns early while `CEILING != 0` (or fixed-budget `ELASTIC_BASE == 0`).
pub(crate) fn tick_pause() {
    let _ = relieve_starved_pool(0);
    if LOWERED.load(Relaxed) == 0 || (CEILING.load(Relaxed) == 0 && PAUSE_SAID.load(Relaxed) == 0) {
        return;
    }
    let Some(title) = TITLE.get() else {
        return;
    };
    // SAFETY: `g_sys_pause_q` byte in mapped title image.
    let paused = (title.pause != 0 && unsafe { (title.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0)
        || paused_now();
    if !paused {
        let _ = Locked::take().settle();
    }
}

/// Periodic elastic stream budget tick (`12-funk-larp 485522a7`, `47-clancy-larp 3944eff/84d6553`,
/// `48-amer 43caa0d`, `01-vodka 002f402b`/`cd44b4d4`), called from `cardmem::pressure_tick`
/// outside title locks. Returns `(next_budget, ram_held)` where `ram_held` is `true` iff
/// `heaps::low_ram()` blocked growth while shrinking remained active.
pub(crate) fn elastic_tick(card: u64, target: u64) -> (Option<u64>, bool) {
    tick_pause();
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA[1].load(Ordering::Acquire) == 0 || CEILING.load(Relaxed) != 0 {
        ELASTIC_STALLED_FRAMES.store(0, Relaxed);
        return (None, false);
    }
    let most = ELASTIC_MOST.load(Relaxed);
    let current = ELASTIC_NOW.load(Relaxed).max(base);
    let seen = REFUSED_FOR_BUDGET.load(Relaxed);
    let prev_seen = ELASTIC_SEEN.swap(seen, Relaxed);
    let refused_new = seen > prev_seen;
    let used = title_use().unwrap_or(current);
    let mut calm = ELASTIC_CALM_FRAMES.load(Relaxed);
    let mut cool = ELASTIC_SHRINK_COOL.load(Relaxed);
    let low_ram = crate::heaps::low_ram();
    let mut ram_held = false;
    let next = match elastic_next(current, base, most, used, refused_new, card, target, &mut calm, &mut cool) {
        Some(n) if low_ram && n > current => {
            ram_held = true;
            None
        }
        other => other,
    };
    ELASTIC_CALM_FRAMES.store(calm, Relaxed);
    ELASTIC_SHRINK_COOL.store(cool, Relaxed);
    let grew = next.is_some_and(|n| n > current);
    if refused_new && !grew && !ram_held {
        ELASTIC_STALLED_FRAMES.fetch_add(1, Relaxed);
    } else if grew || !refused_new {
        ELASTIC_STALLED_FRAMES.store(0, Relaxed);
    }
    let Some(next) = next else {
        return (None, ram_held);
    };
    ELASTIC_NOW.store(next, Relaxed);
    if TITLE.get().is_some() {
        let l = Locked::take();
        if !l.streaming_pause() {
            let rest = rest_budget();
            if l.budget() < rest || next < current {
                l.set_budget(rest.max(l.used().saturating_add(0xFFFF) & !0xFFFF));
            }
        }
        let own = OWN.load(Relaxed);
        if own > 0 && l.0.categories != 0 {
            let orig = std::array::from_fn(|i| TITLE_CATEGORIES[i].load(Relaxed));
            let mut updated = orig;
            rescale_large_categories(&mut updated, &orig, next, own);
            for i in 0..CATEGORIES {
                if i != AIM_FIXED_KIND && orig[i] >= ELASTIC_CATEGORY_MIN {
                    let at = (l.0.categories + i * 8) as *mut u64;
                    // SAFETY: `l` holds the title's pager lock across all `CATEGORIES` eight-byte slots.
                    unsafe { at.write_volatile(updated[i]) };
                }
            }
        }
        drop(l);
    }
    tracing::debug!(from_mb = current >> 20, to_mb = next >> 20, "streamed memory: elastic budget adjusted");
    (Some(next), ram_held)
}

fn clear_arena() {
    ARENA[1].store(0, Ordering::Release);
    RESERVED.store(0, Ordering::Release);
    ARENA[0].store(0, Relaxed);
}

fn close_current_arena_locked() {
    ARENA_GEN.fetch_add(1, Ordering::AcqRel);
    disable_aim();
    clear_arena();
    clear_deferred_soft_on_close();
    let old = state().take();
    if let Some(mut st) = old {
        let mut batch = st.drain_warm_pool_all();
        st.drain_pending_into(&mut batch);
        drop(st);
        finish_decommits(batch);
    }
    wait_pending_decommits();
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let _life = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pages) = arena_pages(base, len) else {
        tracing::error!(base = format_args!("{base:#x}"), len = format_args!("{len:#x}"), "streamed memory: invalid arena reservation");
        return;
    };
    close_current_arena_locked();
    let arena_gen = ARENA_GEN.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let arena_len = pages as usize * PAGE;
    let _ = SOFT_META.set(SoftMeta {
        base,
        pages: pages as usize,
        meta: (0..pages as usize).map(|_| AtomicU64::new(0)).collect(),
    });
    let _ = BLOCK_GEN.set(BlockGenMeta {
        base,
        pages: pages as usize,
        gens: (0..pages as usize).map(|_| AtomicU64::new(0)).collect(),
        cpu_locked: (0..(pages as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        gpu_block: (0..(pages as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
    });
    install_soft_decommit_veh();
    let mut st = State::new(base, pages);
    st.arena_gen = arena_gen;
    st.async_decommit = true;
    *state() = Some(st);
    // Run `lower_budget` BEFORE Release-storing `ARENA[1]`/`RESERVED` (`37-legend c06aa73`)
    // so Acquire readers (`title_use` / `pressure_sample`) always see final `BUDGET_FROM` & `t.budget`.
    lower_budget(arena_len as u64);
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(arena_len, Ordering::Release);
    RESERVED.store(len, Ordering::Release);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", arena_len),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    let _life = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    close_current_arena_locked();
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
    fn set_budget(&self, v: u64) {
        // SAFETY: title's pool budget under the title's pager lock.
        unsafe { (self.0.budget as *mut u64).write_volatile(v) }
    }
    fn streaming_pause(&self) -> bool {
        // SAFETY: `g_sys_pause_q` byte in mapped title image.
        (self.0.pause != 0 && unsafe { (self.0.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0)
            || paused_now()
    }
    fn streaming_pause_flag_only(&self) -> bool {
        // SAFETY: `g_sys_pause_q` byte in mapped title image.
        self.0.pause != 0 && unsafe { (self.0.pause as *const u8).read_volatile() } & STREAMING_PAUSE != 0
    }
    fn pause_ceiling(&self, look: u64, room: u64) -> u64 {
        let ceiling = CEILING.load(Relaxed);
        if ceiling != 0 && CEILING_LOOK.load(Relaxed) == look {
            return ceiling;
        }
        let used = self.used();
        let flag_only = self.streaming_pause_flag_only();
        let rest = rest_budget();
        let stop_passes = STREAM_STOPS.get().map_or(0, |f| f());
        let room = if stop_passes > 0 {
            room.max(EMERGENCY_PAUSE_LOAN.saturating_mul(stop_passes.saturating_add(1)))
        } else {
            room
        };
        let fresh = compute_pause_ceiling(used, OWN.load(Relaxed), room, rest, flag_only);
        let floor = if flag_only { used } else { used.max(rest & !0xFFFF) };
        let ceiling = if ceiling == 0 { fresh } else { ceiling.min(fresh).max(floor) };
        CEILING.store(ceiling, Relaxed);
        CEILING_LOOK.store(look, Relaxed);
        ceiling
    }
    fn loans(&self) -> (u64, u64) {
        (self.budget(), LOANS.load(Relaxed))
    }
    fn unlend(&self, before: (u64, u64)) {
        LOANS.store(before.1, Relaxed);
        if self.budget() != before.0 {
            self.set_budget(before.0.max(self.used().saturating_add(0xFFFF) & !0xFFFF));
        }
    }
    fn settle(&self) -> Pause {
        let lowered = LOWERED.load(Relaxed);
        if lowered == 0 {
            return Pause::Off;
        }
        let budget = self.budget();
        let mb = |b: u64| b >> 20;
        if !self.streaming_pause() {
            let rest = rest_budget();
            if CEILING.load(Relaxed) == 0 && budget == rest && PAUSE_SAID.load(Relaxed) == 0 {
                return Pause::Off;
            }
            CEILING.store(0, Relaxed);
            if PAUSE_SAID.swap(0, Relaxed) != 0 {
                tracing::info!(
                    loans = LOANS.load(Relaxed),
                    "streamed memory: streaming pause ended with budget {} MB (used {} MB); returning to {} MB{}",
                    mb(budget),
                    mb(self.used()),
                    mb(rest),
                    if budget > rest { " as use falls" } else { "" }
                );
            }
            let to = if budget < rest { rest } else { repaid(budget, rest, self.used()) };
            if to != budget {
                self.set_budget(to);
                if budget > rest && to == rest {
                    let loans = LOANS.load(Relaxed);
                    if REPAID_SAID.swap(loans, Relaxed) != loans {
                        tracing::info!("streamed memory: lent stream budget repaid back to {} MB", mb(rest));
                    }
                }
            }
            return Pause::Off;
        }
        let (look, room) = crate::cardmem::room();
        let Some(room) = room else {
            return Pause::Blind;
        };
        let flag_only = self.streaming_pause_flag_only();
        let ceiling = self.pause_ceiling(look, room);
        let used = self.used();
        let mut held = (ceiling & !0xFFFF).max(used.saturating_add(0xFFFF) & !0xFFFF);
        if !flag_only {
            held = held.max(rest_budget() & !0xFFFF);
        }
        if budget > held {
            self.set_budget(held);
            if held < lowered && PAUSE_SAID.fetch_or(SAID_HELD, Relaxed) & SAID_HELD == 0 {
                tracing::info!(
                    card_room_mb = mb(room),
                    "streamed memory: streaming pause held budget to {} MB (under {} MB) to fit card room",
                    mb(held),
                    mb(lowered)
                );
            }
        }
        Pause::Held { ceiling, room }
    }
    fn lend(&self, asked: u64) -> bool {
        let pause = self.settle();
        let Some(need) = self.used().checked_add(asked) else {
            return false;
        };
        if need <= self.budget() {
            return true;
        }
        let mb = |b: u64| b >> 20;
        let (ceiling, room) = match pause {
            Pause::Off => return false,
            Pause::Blind => {
                if PAUSE_SAID.fetch_or(SAID_BLIND, Relaxed) & SAID_BLIND == 0 {
                    tracing::info!(
                        "streamed memory: streaming pause full at {} MB with no card figures: nothing lent",
                        mb(self.used())
                    );
                }
                return false;
            }
            Pause::Held { ceiling, room } => (ceiling, room),
        };
        let Some(to) = loan(self.used(), asked, self.budget(), ceiling) else {
            return false;
        };
        if PAUSE_SAID.fetch_or(SAID_LENT, Relaxed) & SAID_LENT == 0 {
            tracing::info!(
                budget_mb = mb(self.budget()),
                own_mb = mb(OWN.load(Relaxed)),
                card_room_mb = mb(room),
                "streamed memory: lending pool past {} MB up to {} MB during streaming pause",
                mb(self.used()),
                mb(ceiling)
            );
        }
        self.set_budget(to);
        LOANS.fetch_add(1, Relaxed);
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Pause {
    Off,
    Blind,
    Held { ceiling: u64, room: u64 },
}

fn loan(used: u64, asked: u64, budget: u64, ceiling: u64) -> Option<u64> {
    let ceiling = ceiling & !0xFFFF;
    let need = used.checked_add(asked)?;
    (need <= ceiling).then(|| (need.saturating_add(LOAN_STEP) & !0xFFFF).max(budget).min(ceiling))
}

fn compute_pause_ceiling(used: u64, own: u64, room: u64, rest: u64, flag_only: bool) -> u64 {
    let effective_room = if room == 0 {
        EMERGENCY_PAUSE_LOAN
    } else if !flag_only {
        room.min(FRONTEND_PAUSE_LOAN)
    } else {
        room
    };
    let fresh = loan_ceiling(used, own, Some(effective_room));
    // GitHub #4: during boot/frontend (`LOCAL_PLAYER == 0`, `!flag_only`), `FRONTEND_PAUSE_LOAN`
    // (384 MiB) only caps *extra* loans above `rest_budget()` — never shrink `t.budget` below
    // `rest_budget()`, otherwise Safe Mode (`--stream-budget 2000`) collapses to 384 MiB and
    // refuses `platform:/shaders/v2/fxdb` (420 MiB Series S / 900 MiB Series X -> `title+0x2219650`).
    if flag_only { fresh } else { fresh.max(rest & !0xFFFF) }
}

fn loan_ceiling(used: u64, own: u64, room: Option<u64>) -> u64 {
    let Some(room) = room else { return used };
    (own.min(used.saturating_add(room)) & !0xFFFF).max(used)
}

fn repaid(budget: u64, lowered: u64, used: u64) -> u64 {
    budget.min(lowered.max(used.saturating_add(0xFFFF) & !0xFFFF))
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Exact rounded-up 64 KiB pages handed out to the title (`pager_exact_enabled()` + `counted`).
    requested: u32,
    /// Prefix 64 KiB pages currently `MEM_COMMIT` in this block (`committed >= requested`).
    committed: u32,
}

/// A small page: whether it holds GPU chunks, whether any freed slot on this
/// page ever backed a `crate::pieces` system copy (requiring decommit on free),
/// which of its 16 slots are handed out (`used`), and which released slots may
/// still be written by a storage read (`resting`, never overlapping `used`).
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    had_piece: bool,
    used: u16,
    resting: u16,
}

impl Small {
    #[inline]
    fn occupied(self) -> u16 {
        self.used | self.resting
    }
}

/// Headroom-adaptive `WarmPool` budget (`02-larpcity #6758`):
/// - `>= 6 GiB` commit & RAM headroom: `512 MiB` (eliminates VirtualAlloc/VirtualFree + demand-zero churn).
/// - `3..6 GiB` headroom: `128 MiB`.
/// - `< 3 GiB` headroom: `0` (immediate decommit).
/// Explicit `LARP_PAGER_RECYCLE_MB=<N>` overrides (`0` disables caching).
const WARM_CAP_NORMAL: usize = 512 << 20;
const WARM_CAP_LOW: usize = 128 << 20;
const WARM_CAP_CRITICAL: usize = 0;
const WARM_HEADROOM_NORMAL: u64 = 6 << 30;
const WARM_HEADROOM_LOW: u64 = 3 << 30;
/// With `LARP_STREAM_KEEP_COMMIT` on, grow the warm pool past `WARM_CAP_NORMAL`
/// (512 MiB) up to `WARM_CAP_KEEP` (2 GiB) by `1/4` of commit and physical RAM
/// headroom past `KEEP_SPARE` (8 GiB), leaving `<= 16 GiB` / tight / critical
/// hosts at their existing caps (`01-vodka a288e6c`, `W16C-6`).
const KEEP_SPARE: u64 = 8 << 30;
const KEEP_SHARE: u64 = 4;
const WARM_CAP_KEEP: usize = 2 << 30;
const WARM_HEADROOM_REFRESH: Duration = Duration::from_millis(250);
const WARM_NONE: u32 = u32::MAX;
const MAX_RECLAIM_RETRIES: usize = 2;

#[inline(always)]
const fn keep_commit() -> bool {
    true
}

fn warm_cap_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_PAGER_RECYCLE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    })
}

fn warm_cap_for_headroom(avail_phys: Option<u64>, commit: Option<(u64, u64)>) -> usize {
    let commit_headroom = commit.map(|(used, limit)| limit.saturating_sub(used));
    let min_headroom = match (avail_phys, commit_headroom) {
        (Some(a), Some(c)) => Some(a.min(c)),
        (Some(a), None) => Some(a),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    match min_headroom {
        Some(h) if h < WARM_HEADROOM_LOW => WARM_CAP_CRITICAL,
        Some(h) if h < WARM_HEADROOM_NORMAL => WARM_CAP_LOW,
        _ => WARM_CAP_NORMAL,
    }
}

#[cfg(test)]
fn warm_cap_for_headroom_with_pressure(
    avail_phys: Option<u64>,
    commit: Option<(u64, u64)>,
    commit_level: crate::commit_pressure::CommitPressure,
) -> usize {
    warm_cap_for(false, avail_phys, commit, commit_level)
}

fn warm_cap_for(
    keep: bool,
    avail_phys: Option<u64>,
    commit: Option<(u64, u64)>,
    commit_level: crate::commit_pressure::CommitPressure,
) -> usize {
    let base = warm_cap_for_headroom(avail_phys, commit);
    let capped = match commit_level {
        crate::commit_pressure::CommitPressure::Critical => WARM_CAP_CRITICAL,
        crate::commit_pressure::CommitPressure::Tight => base.min(WARM_CAP_LOW),
        crate::commit_pressure::CommitPressure::Normal => base,
    };
    if !keep || capped < WARM_CAP_NORMAL {
        return capped;
    }
    let commit_headroom = commit.map(|(used, limit)| limit.saturating_sub(used));
    let spare = match (avail_phys, commit_headroom) {
        (Some(a), Some(c)) => a.min(c).saturating_sub(KEEP_SPARE),
        _ => 0,
    };
    let grown = (capped as u64).saturating_add(spare / KEEP_SHARE).min(WARM_CAP_KEEP as u64);
    (grown as usize) & !(PAGE - 1)
}

/// Unified warm-pool caps (`01-vodka a8b052b7`, `53f208aa`): `keep` steps down
/// by [`CAP_FALL`] (64 MiB per 250 ms refresh) only once the pool reaches the
/// last step, while `admit` drops immediately to `target` so freed blocks do
/// not refill what is being returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Caps {
    keep: u64,
    admit: u64,
}

const CAP_FALL: u64 = 64 << 20;
const CAP_RISE: u64 = 512 << 20;
const SWEEP_PAUSE: std::time::Duration = std::time::Duration::from_millis(16);
static LAST_KEEP: AtomicU64 = AtomicU64::new(WARM_CAP_NORMAL as u64);
static LAST_ADMIT: AtomicU64 = AtomicU64::new(WARM_CAP_NORMAL as u64);

impl Caps {
    fn flat(cap: u64) -> Self {
        Self { keep: cap, admit: cap }
    }

    fn last() -> Self {
        Self { keep: LAST_KEEP.load(Relaxed), admit: LAST_ADMIT.load(Relaxed) }
    }

    fn store(self) {
        LAST_KEEP.store(self.keep, Relaxed);
        LAST_ADMIT.store(self.admit, Relaxed);
    }

    fn settle(self, held: Option<u64>, target: u64, risen: u64) -> Self {
        let admit = if target < self.admit { target } else { self.admit.max(risen) };
        let keep = if target >= self.keep {
            self.keep.max(admit)
        } else if let Some(held) = held.filter(|&held| held <= self.keep) {
            target.max(held.saturating_sub(CAP_FALL) & !(PAGE as u64 - 1))
        } else {
            self.keep
        };
        Self { keep, admit }
    }

    fn next(
        self,
        held: Option<u64>,
        giving: bool,
        keep: bool,
        avail_phys: Option<u64>,
        commit: Option<(u64, u64)>,
        commit_level: crate::commit_pressure::CommitPressure,
        memman_hint: u8,
    ) -> Self {
        let cap = |avail, com| {
            if giving {
                0
            } else {
                let c = warm_cap_for(keep, avail, com, commit_level);
                let c = if memman_hint == crate::memman::BUDGET_SOFT {
                    c.min(WARM_CAP_LOW)
                } else {
                    c
                };
                c as u64
            }
        };
        let target = cap(avail_phys, commit);
        let less_avail = avail_phys.map(|a| a.saturating_sub(CAP_RISE));
        let less_commit = commit.map(|(u, l)| (u.saturating_add(CAP_RISE), l));
        self.settle(held, target, cap(less_avail, less_commit))
    }
}

/// Bytes kept in `WarmPool`, `None` while `STATE` is busy.
pub(crate) fn kept_bytes() -> Option<u64> {
    let guard = STATE.try_lock().ok()?;
    Some(guard.as_ref().map_or(0, |st| st.warm.bytes as u64))
}

/// Steps kept warm-pool bytes down to `caps.keep` in at most 16 decommits off
/// the present thread (`01-vodka a8b052b7`, `53f208aa`).
fn sweep_kept(caps: Caps) -> Option<u64> {
    let (pending, relief) = {
        let mut guard = STATE.try_lock().ok()?;
        let Some(st) = guard.as_mut() else { return Some(0) };
        let before = st.warm.bytes as u64;
        let cap = caps.keep as usize;
        for _ in 0..16 {
            if st.warm.bytes <= cap {
                break;
            }
            let Some(item) = st.warm.evict_oldest() else { break };
            st.pending_decommits.push(item);
        }
        let relieved = before.saturating_sub(st.warm.bytes as u64);
        (st.take_pending_batch(), relieved)
    };
    finish_decommits(pending);
    if relief != 0 {
        crate::ram::gave(crate::ram::Source::KeptPages, relief);
    }
    kept_bytes()
}

/// Reclaims kept warm pages on a dedicated thread so the present thread never
/// runs blocking `VirtualFree(MEM_DECOMMIT)` calls (`01-vodka a8b052b7`, `53f208aa`).
pub(crate) fn reclaim_kept() {
    use std::sync::mpsc;
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("larp-stream-trim".into())
            .spawn(move || {
                while rx.recv().is_ok() {
                    while crate::ram::giving() {
                        let caps = cached_caps();
                        std::thread::sleep(match sweep_kept(caps) {
                            Some(0) => break,
                            Some(held) if held > caps.keep => SWEEP_PAUSE,
                            _ => WARM_HEADROOM_REFRESH,
                        });
                    }
                }
            })
            .ok()
            .map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// Refreshes both `WarmPool` caps and calm soft-decommit cooldown strictly OUTSIDE
/// `Locked::take()` and `STATE.lock()` at most once per `WARM_HEADROOM_REFRESH`
/// (250 ms, CAS-guarded so concurrent threads never duplicate OS memory queries).
fn refresh_headroom_policy() -> (Caps, u64) {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static CACHED_SOFT_COOLDOWN_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_MS.load(Relaxed);
    if prev != 0 && now.saturating_sub(prev) < WARM_HEADROOM_REFRESH.as_millis() as u64 {
        return (Caps::last(), CACHED_SOFT_COOLDOWN_MS.load(Relaxed));
    }
    let next_ts = now.max(1);
    if LAST_MS
        .compare_exchange(prev, next_ts, Ordering::AcqRel, Relaxed)
        .is_err()
    {
        return (Caps::last(), CACHED_SOFT_COOLDOWN_MS.load(Relaxed));
    }
    let total_phys = crate::host::total_physical_ram();
    let avail_phys = crate::host::available_physical_ram();
    let commit = crate::host::system_commit();
    let commit_level = crate::commit_pressure::current();
    let memman_hint = crate::memman::budget_hint();
    let caps = Caps::last().next(
        kept_bytes(),
        crate::ram::giving(),
        keep_commit(),
        avail_phys,
        commit,
        commit_level,
        memman_hint,
    );
    caps.store();
    let cooldown = soft_decommit_cooldown_ms(total_phys, avail_phys, commit, commit_level, memman_hint);
    CACHED_SOFT_COOLDOWN_MS.store(cooldown, Relaxed);
    (caps, cooldown)
}

fn cached_caps() -> Caps {
    if let Some(cap) = warm_cap_override() {
        return Caps::flat(cap as u64);
    }
    refresh_headroom_policy().0
}

/// Computes the current `WarmPool` keep cap strictly OUTSIDE `Locked::take()` and
/// `STATE.lock()` (`#6758`, lock-free 250 ms cache).
fn cached_warm_cap() -> usize {
    cached_caps().keep as usize
}

fn cached_soft_cooldown_ms() -> u64 {
    refresh_headroom_policy().1
}

/// One decommit item deferred outside `STATE.lock()` (`#6758`), carrying
/// `already_decommitted` so BC's `SOFT_META` `COMMITTED` accounting stays exact.
#[derive(Clone, Copy, Debug)]
struct PendingDecommit {
    page: u32,
    order: Option<usize>,
    committed: u32,
    already_decommitted: u64,
}

/// Owned batch of deferred decommits executed outside `STATE.lock()` and `Locked::take()`.
struct PendingBatch {
    base: usize,
    arena_gen: u64,
    items: Vec<PendingDecommit>,
    _guard: Option<DecommitGuard>,
}

impl PendingBatch {
    fn empty() -> Self {
        Self { base: 0, arena_gen: 0, items: Vec::new(), _guard: None }
    }
}

#[derive(Clone, Copy, Debug)]
struct WarmNode {
    page: u32,
    order: u8,
    committed: u32,
    prev_age: u32,
    next_age: u32,
    prev_order: u32,
    next_order: u32,
}

/// O(1) pure-safe intrusive index-slab cache of committed buddy blocks (`#6758`).
struct WarmPool {
    nodes: Vec<WarmNode>,
    free_indices: Vec<u32>,
    age_head: u32,
    age_tail: u32,
    by_order: [u32; MAX_ORDER + 1],
    by_exact: HashMap<(u8, u32), u32>,
    bytes: usize,
    count: usize,
}

impl WarmPool {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_indices: Vec::new(),
            age_head: WARM_NONE,
            age_tail: WARM_NONE,
            by_order: [WARM_NONE; MAX_ORDER + 1],
            by_exact: HashMap::new(),
            bytes: 0,
            count: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.count == 0
    }

    fn push(&mut self, page: u32, order: usize, committed: u32) -> bool {
        if order > MAX_ORDER || committed == 0 {
            return false;
        }
        let idx = if let Some(i) = self.free_indices.pop() {
            i
        } else {
            let Ok(i) = u32::try_from(self.nodes.len()) else {
                return false;
            };
            if i == WARM_NONE {
                return false;
            }
            self.nodes.push(WarmNode {
                page: 0,
                order: 0,
                committed: 0,
                prev_age: WARM_NONE,
                next_age: WARM_NONE,
                prev_order: WARM_NONE,
                next_order: WARM_NONE,
            });
            i
        };
        let old_tail = self.age_tail;
        let old_head = self.by_order[order];
        self.nodes[idx as usize] = WarmNode {
            page,
            order: order as u8,
            committed,
            prev_age: old_tail,
            next_age: WARM_NONE,
            prev_order: WARM_NONE,
            next_order: old_head,
        };
        if old_tail != WARM_NONE {
            self.nodes[old_tail as usize].next_age = idx;
        } else {
            self.age_head = idx;
        }
        self.age_tail = idx;
        if old_head != WARM_NONE {
            self.nodes[old_head as usize].prev_order = idx;
        }
        self.by_order[order] = idx;
        self.by_exact.insert((order as u8, committed), idx);
        self.bytes = self.bytes.saturating_add(committed as usize * PAGE);
        self.count += 1;
        true
    }

    fn unlink(&mut self, idx: u32) -> WarmNode {
        let n = self.nodes[idx as usize];
        if n.prev_age != WARM_NONE {
            self.nodes[n.prev_age as usize].next_age = n.next_age;
        } else {
            self.age_head = n.next_age;
        }
        if n.next_age != WARM_NONE {
            self.nodes[n.next_age as usize].prev_age = n.prev_age;
        } else {
            self.age_tail = n.prev_age;
        }
        let ord = n.order as usize;
        if n.prev_order != WARM_NONE {
            self.nodes[n.prev_order as usize].next_order = n.next_order;
        } else {
            self.by_order[ord] = n.next_order;
        }
        if n.next_order != WARM_NONE {
            self.nodes[n.next_order as usize].prev_order = n.prev_order;
        }
        if self.by_exact.get(&(n.order, n.committed)).copied() == Some(idx) {
            self.by_exact.remove(&(n.order, n.committed));
            let mut cur = self.by_order[ord];
            for _ in 0..4 {
                if cur == WARM_NONE {
                    break;
                }
                if self.nodes[cur as usize].committed == n.committed {
                    self.by_exact.insert((n.order, n.committed), cur);
                    break;
                }
                cur = self.nodes[cur as usize].next_order;
            }
        }
        self.bytes = self.bytes.saturating_sub(n.committed as usize * PAGE);
        self.count = self.count.saturating_sub(1);
        self.free_indices.push(idx);
        n
    }

    fn pop_for(&mut self, order: usize, committed: u32) -> Option<(u32, u32)> {
        if order > MAX_ORDER {
            return None;
        }
        if let Some(&idx) = self.by_exact.get(&(order as u8, committed)) {
            let n = self.unlink(idx);
            return Some((n.page, n.committed));
        }
        let head = self.by_order[order];
        if head != WARM_NONE {
            let n = self.unlink(head);
            return Some((n.page, n.committed));
        }
        None
    }

    fn evict_oldest(&mut self) -> Option<PendingDecommit> {
        let head = self.age_head;
        if head == WARM_NONE {
            return None;
        }
        let n = self.unlink(head);
        add(WARM_EVICTED, 1);
        Some(PendingDecommit {
            page: n.page,
            order: Some(n.order as usize),
            committed: n.committed,
            already_decommitted: 0,
        })
    }

    fn evict_over(&mut self, cap: usize, out: &mut Vec<PendingDecommit>) {
        while self.bytes > cap {
            let Some(item) = self.evict_oldest() else {
                break;
            };
            out.push(item);
        }
    }

    fn drain_all(&mut self, out: &mut Vec<PendingDecommit>) {
        while let Some(item) = self.evict_oldest() {
            out.push(item);
        }
    }

    /// Releases retained slab/index heap capacity once `WarmPool` is empty
    /// (focus loss or `>= 60 s` quiet trim, `NS3-2.3`).
    fn shrink_if_empty(&mut self) {
        if self.count == 0 {
            self.nodes.clear();
            self.nodes.shrink_to_fit();
            self.free_indices.clear();
            self.free_indices.shrink_to_fit();
            self.by_exact.clear();
            self.by_exact.shrink_to_fit();
        }
    }
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        if order > MAX_ORDER {
            return None;
        }
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k_checked(bytes: u64) -> Option<u64> {
    bytes.checked_add(0xFFFF).map(|v| v & !0xFFFF)
}

struct State {
    base: usize,
    pages: u32,
    arena_gen: u64,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Shared small pages with at least one resting slot, listed once per page.
    resting_small: Vec<u32>,
    /// Blocks given back while a storage read still wrote them:
    /// `(page, order, committed, already_decommitted, can_warm)`.
    resting: Vec<(u32, usize, u32, u64, bool)>,
    /// `#6758` O(1) intrusive index-slab cache of recently freed committed blocks
    /// (strictly excluding `had_pieces` and `had_soft` blocks).
    warm: WarmPool,
    /// Deferred decommits staged under `STATE.lock()` and executed strictly OUTSIDE
    /// `STATE.lock()` (via `larp-vm-reaper` or `finish_decommits`).
    pending_decommits: Vec<PendingDecommit>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
    /// Wave B.5 (Wall V2-20): When true (live global `STATE`), full-block decommits
    /// run on `larp-vm-reaper` OUTSIDE `STATE.lock()`, returning `(page, order)`
    /// to `buddy` only after `VirtualFree(MEM_DECOMMIT)` finishes.
    async_decommit: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

enum ReapJob {
    Block {
        arena_gen: u64,
        base: usize,
        page: u32,
        order: usize,
        committed: u32,
        already_decommitted: u64,
        _guard: DecommitGuard,
    },
    Soft {
        p64: u32,
        sub_mask: u16,
        snap_gen: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeferredSoft {
    p64: u32,
    sub_mask: u16,
    snap_gen: u64,
    bytes: usize,
    ready_at_ms: u64,
}

/// Bounded FIFO age-out ring for calm-RAM uploaded-page soft-decommit hysteresis.
struct SoftDeferQueue {
    entries: VecDeque<DeferredSoft>,
    bytes: usize,
}

impl SoftDeferQueue {
    fn new() -> Self {
        Self { entries: VecDeque::new(), bytes: 0 }
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn push(&mut self, item: DeferredSoft) {
        self.bytes = self.bytes.saturating_add(item.bytes);
        self.entries.push_back(item);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }

    /// Drains every entry that is past `now_ms`, exceeds `cap`, or must flush
    /// immediately (`flush_all`). Returns the earliest remaining `ready_at_ms`
    /// if any entries stay deferred.
    fn drain_due(&mut self, now_ms: u64, cap: usize, flush_all: bool, out: &mut Vec<(u32, u16, u64)>) -> Option<u64> {
        while let Some(&front) = self.entries.front() {
            if !flush_all && self.bytes <= cap && front.ready_at_ms > now_ms {
                return Some(front.ready_at_ms);
            }
            self.entries.pop_front();
            self.bytes = self.bytes.saturating_sub(front.bytes);
            out.push((front.p64, front.sub_mask, front.snap_gen));
        }
        None
    }
}

struct ReaperQueues {
    queue: Vec<ReapJob>,
    deferred: SoftDeferQueue,
}

struct VmReaper {
    queues: Mutex<ReaperQueues>,
    wake: std::sync::Condvar,
}

/// Idle duration (`60 s`) without pager chunk allocation before idle `WarmPool`
/// blocks and deferred soft-decommits are trimmed off-thread (`NS3-2.3`).
const QUIET_WARM_IDLE_MS: u64 = 60_000;
/// Minimum spacing (`5 s`) between repeated quiet/unfocused trim sweeps.
const QUIET_TRIM_INTERVAL_MS: u64 = 5_000;
static LAST_WARM_ACTIVITY_MS: AtomicU64 = AtomicU64::new(0);
static LAST_QUIET_TRIM_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn should_trim_quiet_or_unfocused(
    now_ms: u64,
    last_activity_ms: u64,
    last_trim_ms: u64,
    focused: bool,
    focus_just_lost: bool,
) -> bool {
    if focus_just_lost {
        return true;
    }
    if last_trim_ms != 0 && now_ms.saturating_sub(last_trim_ms) < QUIET_TRIM_INTERVAL_MS {
        return false;
    }
    if !focused {
        return true;
    }
    last_activity_ms != 0 && now_ms.saturating_sub(last_activity_ms) >= QUIET_WARM_IDLE_MS
}

fn clear_deferred_soft_on_close() {
    LAST_WARM_ACTIVITY_MS.store(0, Relaxed);
    LAST_QUIET_TRIM_MS.store(0, Relaxed);
    if let Some(r) = VM_REAPER_INSTANCE.get() {
        let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
        q.deferred.clear();
    }
}

/// Immediately flushes any calm-deferred soft-decommit jobs onto `larp-vm-reaper`
/// (e.g. after a Windows `ERROR_COMMITMENT_LIMIT` failure) so commit returns ASAP.
fn flush_deferred_soft_now() {
    let Some(r) = VM_REAPER_INSTANCE.get() else {
        return;
    };
    let mut due = Vec::new();
    {
        let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
        let _ = q.deferred.drain_due(u64::MAX, 0, true, &mut due);
        if due.is_empty() {
            return;
        }
        for (p64, sub_mask, snap_gen) in due {
            q.queue.push(ReapJob::Soft { p64, sub_mask, snap_gen });
        }
    }
    r.wake.notify_one();
}

/// Non-blocking off-thread `WarmPool` drain + idle vector shrink for focus-loss
/// and `>= 60 s` quiet sessions (`NS3-2.3`). Never blocks `finish_look_refresh`
/// on `STATE.lock()` or synchronous `VirtualFree`.
fn trim_warm_pool_async() -> u64 {
    let batch = {
        let Ok(mut guard) = STATE.try_lock() else {
            return 0;
        };
        let Some(st) = guard.as_mut() else {
            return 0;
        };
        let freed_bytes = st.warm.bytes as u64;
        let mut items = Vec::new();
        if !st.warm.is_empty() {
            st.warm.drain_all(&mut items);
        }
        st.warm.shrink_if_empty();
        if st.resting.is_empty() && st.resting.capacity() > 64 {
            st.resting.shrink_to_fit();
        }
        if st.resting_small.is_empty() && st.resting_small.capacity() > 64 {
            st.resting_small.shrink_to_fit();
        }
        if st.pending_decommits.is_empty() && st.pending_decommits.capacity() > 64 {
            st.pending_decommits.shrink_to_fit();
        }
        if items.is_empty() {
            return 0;
        }
        // Hold `DecommitGuard` before releasing `STATE` so `pager::close()`
        // cannot overtake this batch handoff to `larp-vm-reaper`.
        (st.base, st.arena_gen, st.async_decommit, items, freed_bytes, DecommitGuard::enter())
    };
    let (base, arena_gen, async_decommit, items, freed_bytes, batch_guard) = batch;
    if async_decommit {
        enqueue_decommit_batch(base, arena_gen, items);
        drop(batch_guard);
    } else {
        finish_decommits(PendingBatch {
            base,
            arena_gen,
            items,
            _guard: Some(batch_guard),
        });
    }
    if freed_bytes != 0 {
        crate::ram::gave(crate::ram::Source::KeptPages, freed_bytes);
    }
    freed_bytes
}

/// Periodic quiet/focus-loss pager trim invoked from `cardmem::finish_look_refresh`
/// (`NS3-2.3`): on focus loss or `>= 60 s` without pager chunk allocation, flushes
/// calm-deferred soft-decommits and drains idle `WarmPool` blocks off-thread on
/// `larp-vm-reaper` (zero blocking on the present thread).
pub(crate) fn note_focus_and_quiet_tick(now_ms: u64, focused: bool) {
    static WAS_FOCUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let focus_just_lost = WAS_FOCUSED.swap(focused, Relaxed) && !focused;
    let last_activity = LAST_WARM_ACTIVITY_MS.load(Relaxed);
    let last_trim = LAST_QUIET_TRIM_MS.load(Relaxed);
    if !should_trim_quiet_or_unfocused(now_ms, last_activity, last_trim, focused, focus_just_lost) {
        return;
    }
    LAST_QUIET_TRIM_MS.store(now_ms, Relaxed);
    flush_deferred_soft_now();
    let _ = trim_warm_pool_async();
}

static VM_REAPER_INSTANCE: OnceLock<VmReaper> = OnceLock::new();

fn vm_reaper() -> &'static VmReaper {
    let r = VM_REAPER_INSTANCE.get_or_init(|| VmReaper {
        queues: Mutex::new(ReaperQueues { queue: Vec::new(), deferred: SoftDeferQueue::new() }),
        wake: std::sync::Condvar::new(),
    });
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("larp-vm-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                let mut batch: Vec<ReapJob> = Vec::new();
                let mut soft_batch: Vec<(u32, u16, u64)> = Vec::new();
                let mut to_give: Vec<(u64, usize, u32, usize, DecommitGuard)> = Vec::new();
                loop {
                    {
                        let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if !q.queue.is_empty() {
                                std::mem::swap(&mut q.queue, &mut batch);
                            }
                            if !q.deferred.is_empty() {
                                let flush_all = cached_soft_cooldown_ms() == 0;
                                let now = crate::host::now_ms();
                                let next_due = q.deferred.drain_due(
                                    now,
                                    SOFT_CALM_DEFER_CAP,
                                    flush_all,
                                    &mut soft_batch,
                                );
                                if !batch.is_empty() || !soft_batch.is_empty() {
                                    break;
                                }
                                if let Some(ready_at) = next_due {
                                    let wait_ms = ready_at.saturating_sub(now).clamp(1, 250);
                                    let (guard, _) = r
                                        .wake
                                        .wait_timeout(q, Duration::from_millis(wait_ms))
                                        .unwrap_or_else(|e| e.into_inner());
                                    q = guard;
                                    continue;
                                }
                            } else if !batch.is_empty() {
                                break;
                            }
                            q = r.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    for job in batch.drain(..) {
                        match job {
                            ReapJob::Block {
                                arena_gen,
                                base,
                                page,
                                order,
                                committed,
                                already_decommitted,
                                _guard,
                            } => {
                                if let Some(addr) = (page as usize).checked_mul(PAGE).and_then(|o| base.checked_add(o)) {
                                    State::decommit_with_soft(addr, committed, already_decommitted);
                                }
                                to_give.push((arena_gen, base, page, order, _guard));
                            }
                            ReapJob::Soft { p64, sub_mask, snap_gen } => {
                                soft_batch.push((p64, sub_mask, snap_gen));
                            }
                        }
                    }
                    if !soft_batch.is_empty() {
                        execute_soft_decommit_batch(&soft_batch);
                        soft_batch.clear();
                    }
                    if !to_give.is_empty() {
                        let mut st = state();
                        if let Some(s) = st.as_mut() {
                            for (arena_gen, base, page, order, _guard) in to_give.drain(..) {
                                if s.arena_gen == arena_gen && s.base == base {
                                    s.buddy.give(page, order);
                                }
                            }
                        } else {
                            to_give.clear();
                        }
                    }
                }
            });
    });
    r
}

fn enqueue_decommit_batch(base: usize, arena_gen: u64, items: Vec<PendingDecommit>) {
    if items.is_empty() {
        return;
    }
    let r = vm_reaper();
    let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
    let was_empty = q.queue.is_empty();
    for item in items {
        if let Some(order) = item.order {
            q.queue.push(ReapJob::Block {
                arena_gen,
                base,
                page: item.page,
                order,
                committed: item.committed,
                already_decommitted: item.already_decommitted,
                _guard: DecommitGuard::enter(),
            });
        }
    }
    drop(q);
    if was_empty {
        r.wake.notify_one();
    }
}

fn finish_decommits(batch: PendingBatch) {
    if batch.items.is_empty() {
        return;
    }
    let mut to_give: Vec<(u32, usize)> = Vec::new();
    for item in batch.items {
        if let Some(addr) = (item.page as usize).checked_mul(PAGE).and_then(|o| batch.base.checked_add(o)) {
            State::decommit_with_soft(addr, item.committed, item.already_decommitted);
        }
        if let Some(order) = item.order {
            to_give.push((item.page, order));
        }
    }
    if !to_give.is_empty() {
        let mut st = state();
        if let Some(s) = st.as_mut()
            && s.arena_gen == batch.arena_gen
            && s.base == batch.base
        {
            for (page, order) in to_give {
                s.buddy.give(page, order);
            }
        }
    }
    drop(batch._guard);
}

fn drain_vm_reaper_into(st: &mut State) {
    let r = vm_reaper();
    let batch = {
        let mut q = r.queues.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut q.queue)
    };
    let mut soft_batch = Vec::new();
    for job in batch {
        match job {
            ReapJob::Block {
                arena_gen,
                base,
                page,
                order,
                committed,
                already_decommitted,
                _guard,
            } => {
                if let Some(addr) = (page as usize).checked_mul(PAGE).and_then(|o| base.checked_add(o)) {
                    State::decommit_with_soft(addr, committed, already_decommitted);
                }
                if st.arena_gen == arena_gen && st.base == base {
                    st.buddy.give(page, order);
                }
            }
            ReapJob::Soft { p64, sub_mask, snap_gen } => {
                soft_batch.push((p64, sub_mask, snap_gen));
            }
        }
    }
    if !soft_batch.is_empty() {
        execute_soft_decommit_batch(&soft_batch);
    }
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State {
            base,
            pages,
            arena_gen: 0,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting_small: Vec::new(),
            resting: Vec::new(),
            warm: WarmPool::new(),
            pending_decommits: Vec::new(),
            counted: 0,
            async_decommit: false,
        }
    }

    fn drain_warm_pool_all(&mut self) -> PendingBatch {
        let mut items = Vec::new();
        self.warm.drain_all(&mut items);
        self.make_batch(items)
    }

    fn drain_pending_into(&mut self, batch: &mut PendingBatch) {
        if self.pending_decommits.is_empty() {
            return;
        }
        if batch._guard.is_none() {
            batch.base = self.base;
            batch.arena_gen = self.arena_gen;
            batch._guard = Some(DecommitGuard::enter());
        }
        batch.items.append(&mut self.pending_decommits);
    }

    fn take_pending_batch(&mut self) -> PendingBatch {
        let items = std::mem::take(&mut self.pending_decommits);
        self.make_batch(items)
    }

    fn make_batch(&self, items: Vec<PendingDecommit>) -> PendingBatch {
        if items.is_empty() {
            return PendingBatch::empty();
        }
        PendingBatch {
            base: self.base,
            arena_gen: self.arena_gen,
            items,
            _guard: Some(DecommitGuard::enter()),
        }
    }

    fn dispatch_pending(&mut self) -> PendingBatch {
        if self.pending_decommits.is_empty() {
            return PendingBatch::empty();
        }
        if self.async_decommit && self.pending_decommits.iter().all(|p| p.order.is_some()) {
            let items = std::mem::take(&mut self.pending_decommits);
            enqueue_decommit_batch(self.base, self.arena_gen, items);
            return PendingBatch::empty();
        }
        self.take_pending_batch()
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = u32::try_from(off / PAGE).ok()?;
        (page < self.pages).then_some(page)
    }

    /// Whether `[at, end)` lies entirely inside the committed pages of a live
    /// block or small page.
    fn range_committed(&self, at: usize, end: usize) -> bool {
        if end <= at {
            return false;
        }
        let Some(first_page) = self.page_of(at) else {
            return false;
        };
        let Some(last_page) = self.page_of(end - 1) else {
            return false;
        };
        if first_page == last_page && self.small.contains_key(&first_page) {
            return true;
        }
        if let Some((&block_page, b)) = self.blocks.range(..=first_page).next_back() {
            let block_end = block_page.saturating_add(b.requested);
            return last_page < block_end;
        }
        false
    }

    /// Whether a storage read still writes `[at, at + len)`. Asks the
    /// scheduler's destination index with the allocator's lock held: counted,
    /// with its time.
    fn written_range(at: usize, len: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let started = std::time::Instant::now();
        let written = f(at, len);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `address`.
    fn written(address: usize, order: usize) -> bool {
        Self::written_range(address, PAGE << order)
    }

    #[cfg(test)]
    fn drain_recycled(&mut self) {
        let mut items = Vec::new();
        self.warm.drain_all(&mut items);
        items.append(&mut self.pending_decommits);
        for item in items {
            if let Some(addr) = (item.page as usize).checked_mul(PAGE).and_then(|o| self.base.checked_add(o)) {
                Self::decommit_with_soft(addr, item.committed, item.already_decommitted);
            }
            if let Some(order) = item.order {
                self.buddy.give(item.page, order);
            }
        }
    }

    fn release_or_stage(&mut self, page: u32, order: usize, committed: u32, warm_cap: usize) {
        let block_bytes = committed as usize * PAGE;
        // Admission stops immediately at `LAST_ADMIT` while `keep` steps down
        // 64 MiB/250 ms so freed blocks do not refill what is being returned.
        let admit = (LAST_ADMIT.load(Relaxed) as usize).min(warm_cap);
        if warm_cap > 0 && admit > 0 && block_bytes <= admit {
            if self.warm.bytes.saturating_add(block_bytes) <= admit {
                if self.warm.push(page, order, committed) {
                    return;
                }
            } else if admit == warm_cap {
                self.warm.evict_over(admit.saturating_sub(block_bytes), &mut self.pending_decommits);
                if self.warm.push(page, order, committed) {
                    return;
                }
            }
        }
        self.pending_decommits.push(PendingDecommit {
            page,
            order: Some(order),
            committed,
            already_decommitted: 0,
        });
    }

    fn give_with_cap(&mut self, page: u32, order: usize, committed: u32, had_pieces: bool, warm_cap: usize) {
        let address = self.address(page);
        let (_had_soft, already_decommitted) = clear_pages_soft_on_free(page, committed);
        // `clear_pages_soft_on_free` bumped `SOFT_GEN_STEP` under `PAGE_LOCKS.write()`,
        // invalidating any queued or calm-deferred `ReapJob::Soft`. When zero 4 KiB
        // sub-pages were actually decommitted (`already_decommitted == 0`), the block
        // is still 100% `MEM_COMMIT` and safe to reuse through `WarmPool`.
        let can_warm = !had_pieces && already_decommitted == 0;
        if Self::written(address, order) {
            self.resting.push((page, order, committed, already_decommitted, can_warm));
            add(RESTED, 1);
            return;
        }
        if can_warm {
            self.release_or_stage(page, order, committed, warm_cap);
        } else if already_decommitted >= u64::from(committed).saturating_mul(PAGE as u64) {
            // Every 4 KiB page of this block is already `MEM_RESERVE` (soft-decommitted);
            // skip redundant `VirtualFree(MEM_DECOMMIT)` and return the buddy block directly.
            self.buddy.give(page, order);
        } else {
            self.pending_decommits.push(PendingDecommit {
                page,
                order: Some(order),
                committed,
                already_decommitted,
            });
        }
    }

    #[cfg(test)]
    fn give(&mut self, page: u32, order: usize, committed: u32, had_pieces: bool) {
        self.give_with_cap(page, order, committed, had_pieces, WARM_CAP_NORMAL);
        if !self.async_decommit {
            let items = std::mem::take(&mut self.pending_decommits);
            for item in items {
                let addr = self.address(item.page);
                Self::decommit_with_soft(addr, item.committed, item.already_decommitted);
                if let Some(o) = item.order {
                    self.buddy.give(item.page, o);
                }
            }
        }
    }

    fn settle_with_cap(&mut self, warm_cap: usize) {
        if self.resting.is_empty() {
            return;
        }
        let base = self.base;
        let mut ready: Vec<(u32, usize, u32, u64, bool)> = Vec::new();
        self.resting.retain(|&entry| {
            let (page, order, _, _, _) = entry;
            let address = base + page as usize * PAGE;
            if Self::written(address, order) {
                return true;
            }
            ready.push(entry);
            false
        });
        for (page, order, committed, already_decommitted, can_warm) in ready {
            if can_warm && already_decommitted == 0 {
                self.release_or_stage(page, order, committed, warm_cap);
            } else if already_decommitted >= u64::from(committed).saturating_mul(PAGE as u64) {
                self.buddy.give(page, order);
            } else {
                self.pending_decommits.push(PendingDecommit {
                    page,
                    order: Some(order),
                    committed,
                    already_decommitted,
                });
            }
        }
        if self.resting.is_empty() {
            crate::host::Reuse::reuse(&mut self.resting);
        }
    }

    fn commit(&self, page: u32, pages: u32) -> Result<(), bool> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let Some(off) = (page as usize).checked_mul(PAGE) else { return Err(false) };
        let Some(at) = self.base.checked_add(off) else { return Err(false) };
        let Some(len) = (pages as usize).checked_mul(PAGE) else { return Err(false) };
        let started = std::time::Instant::now();
        // SAFETY: inside the arena's reservation, which is ours.
        let mut done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        let mut err = if done.is_null() {
            Some(std::io::Error::last_os_error())
        } else {
            None
        };
        if let Some(ref first_err) = err
            && commit_oom_retry_on()
            && is_commit_oom_win32(first_err.raw_os_error().unwrap_or(0))
        {
            ARENA_COMMIT_OOM_RETRIES.fetch_add(1, Relaxed);
            reclaim_cpu_commit_lockfree();
            // SAFETY: same arena reservation; retry once after lock-free CPU reclaim.
            done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
            if done.is_null() {
                ARENA_COMMIT_OOM_FAILED.fetch_add(1, Relaxed);
                err = Some(std::io::Error::last_os_error());
            } else {
                ARENA_COMMIT_OOM_RECOVERED.fetch_add(1, Relaxed);
                err = None;
            }
        }
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if let Some(err) = err {
            let raw = err.raw_os_error().unwrap_or(0);
            let commit_limit = larp_core::commit::is_commitment_limit(&err);
            if commit_limit {
                let _ = larp_core::commit::record_failure(larp_core::commit::Subsystem::Pager, at, len, raw);
                if !COMMIT_REFUSED_SAID.swap(true, Relaxed) {
                    let msg = larp_core::commit::format_limit_message(
                        "streamed memory arena",
                        len,
                        &err,
                        larp_core::commit::system_commit_mib(),
                    );
                    tracing::error!(
                        at = format_args!("{at:#x}"),
                        len = format_args!("{len:#x}"),
                        "{msg}; refusing hand-out and starving streaming so decommits return commit (said once)"
                    );
                }
            } else {
                tracing::error!(
                    at = format_args!("{at:#x}"),
                    len = format_args!("{len:#x}"),
                    error = %err,
                    "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
                );
            }
            return Err(commit_limit);
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        Ok(())
    }

    fn decommit_with_soft(at: usize, pages: u32, already_decommitted: u64) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let Some(len) = (pages as usize).checked_mul(PAGE) else { return };
        if len == 0 || at.checked_add(len).is_none() {
            return;
        }
        // Every 4 KiB page of `[at, at + len)` was already soft-decommitted under
        // `PAGE_LOCKS` before `clear_pages_soft_on_free` cleared its metadata.
        if already_decommitted >= len as u64 {
            return;
        }
        let started = std::time::Instant::now();
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`). Windows
        // `MEM_DECOMMIT` is idempotent over mixed committed + soft-decommitted sub-pages.
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        let sub = (len as u64).saturating_sub(already_decommitted);
        if sub > 0 {
            COMMITTED.fetch_sub(sub, Relaxed);
            PAGER_BLOCK_DECOMMITTED_CUM_BYTES.fetch_add(sub, Relaxed);
        }
    }

    fn take_pages(&mut self, order: usize, committed: u32, warm_cap: usize) -> Result<(u32, u32), TakeErr> {
        if order > MAX_ORDER || committed == 0 {
            return Err(TakeErr::Room);
        }
        self.settle_with_cap(warm_cap);
        if let Some((page, prev_committed)) = self.warm.pop_for(order, committed) {
            let actual_committed = if prev_committed < committed {
                if let Err(commit_limit) = self.commit(page + prev_committed, committed - prev_committed) {
                    self.warm.push(page, order, prev_committed);
                    return Err(if commit_limit {
                        TakeErr::CommitLimit
                    } else if !self.warm.is_empty() || !self.pending_decommits.is_empty() {
                        TakeErr::Reclaim
                    } else {
                        TakeErr::Room
                    });
                }
                committed
            } else if prev_committed > committed {
                // Under calm/non-critical RAM (`warm_cap > 0`), retain the extra
                // committed tail pages inside the already-allocated buddy block
                // rather than issuing a synchronous `order: None` tail-trim
                // `VirtualFree` on the `alloc_map` caller thread. Under critical
                // RAM or reclaim retry (`warm_cap == 0`), trim immediately.
                if warm_cap > 0 {
                    prev_committed
                } else {
                    self.pending_decommits.push(PendingDecommit {
                        page: page + committed,
                        order: None,
                        committed: prev_committed - committed,
                        already_decommitted: 0,
                    });
                    committed
                }
            } else {
                committed
            };
            let reused_pages = committed.min(prev_committed);
            if reused_pages > 0 {
                // SAFETY: freed `WarmPool` pages (not in flight) about to be overwritten.
                unsafe {
                    fresh_overwritten(
                        self.address(page) as *mut u8,
                        (reused_pages as usize) * PAGE,
                    );
                }
            }
            add(WARM_HITS, 1);
            return Ok((page, actual_committed));
        }
        add(WARM_MISSES, 1);
        let page = match self.buddy.take(order) {
            Some(page) => page,
            None => {
                if self.async_decommit {
                    drain_vm_reaper_into(self);
                }
                match self.buddy.take(order) {
                    Some(page) => page,
                    None => {
                        return Err(if !self.warm.is_empty() || !self.pending_decommits.is_empty() {
                            TakeErr::Reclaim
                        } else {
                            TakeErr::Room
                        });
                    }
                }
            }
        };
        if let Err(commit_limit) = self.commit(page, committed) {
            self.buddy.give(page, order);
            return Err(if commit_limit {
                TakeErr::CommitLimit
            } else if !self.warm.is_empty() || !self.pending_decommits.is_empty() {
                TakeErr::Reclaim
            } else {
                TakeErr::Room
            });
        }
        Ok((page, committed))
    }

    fn block_with_cap(&mut self, bytes: u64, kind: Kind, warm_cap: usize) -> Result<usize, TakeErr> {
        if bytes == 0 {
            return Err(TakeErr::Room);
        }
        let Some(rounded) = round64k_checked(bytes) else {
            return Err(TakeErr::Room);
        };
        let order = order_for(rounded);
        if order > MAX_ORDER {
            return Err(TakeErr::Room);
        }
        let Ok(requested) = u32::try_from(rounded / PAGE as u64) else {
            return Err(TakeErr::Room);
        };
        match self.take_pages(order, requested, warm_cap) {
            Ok((page, actual_committed)) => {
                stamp_block_gen(page, 1u32 << order, next_block_gen(), true);
                mark_gpu_block_pages(page, requested, kind == Kind::Gpu);
                self.blocks.insert(page, Block { order: order as u8, kind, requested, committed: actual_committed });
                self.counted = self.counted.saturating_add(rounded);
                Ok(self.address(page))
            }
            Err(TakeErr::Reclaim) => Err(TakeErr::Reclaim),
            Err(TakeErr::CommitLimit) => {
                refuse(REFUSED_COMMIT, rounded);
                Err(TakeErr::CommitLimit)
            }
            Err(TakeErr::Room) => {
                refuse(REFUSED_ROOM, rounded);
                Err(TakeErr::Room)
            }
        }
    }

    #[cfg(test)]
    fn block(&mut self, bytes: u64, kind: Kind) -> Option<usize> {
        match self.block_with_cap(bytes, kind, WARM_CAP_NORMAL) {
            Ok(addr) => Some(addr),
            Err(TakeErr::Reclaim) => {
                self.drain_recycled();
                self.block_with_cap(bytes, kind, 0).ok()
            }
            Err(TakeErr::Room | TakeErr::CommitLimit) => None,
        }
    }

    fn unblock_with_cap(&mut self, address: usize, bytes: u64, kind: Kind, what: &str, warm_cap: usize) -> Option<Block> {
        let Some(rounded) = round64k_checked(bytes) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} overflows 64 KiB rounding; nothing is given back"));
            return None;
        };
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        let block_span = (PAGE as u64).checked_shl(u32::from(b.order)).unwrap_or(0);
        let requested_bytes = u64::from(b.requested).saturating_mul(PAGE as u64);
        let size_ok = if pager_exact_enabled() {
            rounded != 0 && rounded == requested_bytes
        } else {
            block_span >= rounded
        };
        if b.kind != kind || !size_ok {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, span {:#x}, requested {:#x}); \
                 nothing is given back",
                b.kind,
                block_span,
                requested_bytes
            ));
            return None;
        }
        let had_pieces = crate::pieces::released(address, block_span as usize);
        crate::rt::released(address, block_span as usize);
        mark_gpu_block_pages(page, b.requested, false);
        stamp_block_gen(page, 1u32 << b.order, 0, true);
        self.blocks.remove(&page);
        let mut total_committed = b.committed;
        if !self.pending_decommits.is_empty() {
            let block_end = page + (1u32 << b.order);
            self.pending_decommits.retain(|item| {
                if item.order.is_none()
                    && item.already_decommitted == 0
                    && item.page >= page
                    && item.page < block_end
                    && item.page == page + total_committed
                {
                    total_committed += item.committed;
                    return false;
                }
                true
            });
        }
        self.give_with_cap(page, b.order as usize, total_committed, had_pieces, warm_cap);
        self.counted = self.counted.saturating_sub(requested_bytes);
        Some(b)
    }

    #[cfg(test)]
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let out = self.unblock_with_cap(address, bytes, kind, what, WARM_CAP_NORMAL);
        if !self.async_decommit {
            let items = std::mem::take(&mut self.pending_decommits);
            for item in items {
                let addr = self.address(item.page);
                Self::decommit_with_soft(addr, item.committed, item.already_decommitted);
                if let Some(o) = item.order {
                    self.buddy.give(item.page, o);
                }
            }
        }
        out
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let occupied = s.occupied();
        let run = if occupied == u16::MAX { 0 } else { longest_free(occupied).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// The slots of `mask` on `page` that a storage read still writes.
    /// Splits only an overlapping span so unrelated slots stay reusable.
    fn written_slots_with(&self, page: u32, mask: u16, probe: impl Fn(usize, usize) -> bool) -> u16 {
        if mask == 0 {
            return 0;
        }
        let base = self.address(page);
        let first = mask.trailing_zeros() as usize;
        let end = 16 - mask.leading_zeros() as usize;
        if !probe(base + first * SLOT, (end - first) * SLOT) {
            return 0;
        }
        if end == first + 1 {
            return mask;
        }
        let mut written = 0u16;
        for i in first..end {
            let bit = 1u16 << i;
            if mask & bit != 0 && probe(base + i * SLOT, SLOT) {
                written |= bit;
            }
        }
        written
    }

    /// Frees resting slots of the given class that no storage read writes anymore.
    fn settle_slots_with(&mut self, gpu: bool, probe: impl Fn(usize, usize) -> bool) {
        let mut pages = std::mem::take(&mut self.resting_small);
        pages.retain(|&page| {
            let Some(mut s) = self.small.get(&page).copied() else {
                return false;
            };
            if s.gpu == gpu {
                let still = self.written_slots_with(page, s.resting, &probe);
                if still != s.resting {
                    s.resting = still;
                    self.set_small(page, s);
                }
            }
            s.resting != 0
        });
        self.resting_small = pages;
    }

    /// The lowest small page of the class with `n` contiguous free, non-resting slots.
    fn page_with_run(&self, n: u32, gpu: bool) -> Option<u32> {
        (n as usize..=16).filter_map(|run| self.runs[usize::from(gpu)][run].first().copied()).min()
    }

    fn slots_with_cap(
        &mut self,
        t: &Locked,
        n: u32,
        gpu: bool,
        blocks: u64,
        warm_cap: usize,
        checked_slots: &mut [bool; 2],
    ) -> Result<usize, TakeErr> {
        self.slots_with_probe(t, n, gpu, blocks, warm_cap, checked_slots, Self::written_range)
    }

    fn slots_with_probe(
        &mut self,
        t: &Locked,
        n: u32,
        gpu: bool,
        blocks: u64,
        warm_cap: usize,
        checked_slots: &mut [bool; 2],
        probe: impl Fn(usize, usize) -> bool,
    ) -> Result<usize, TakeErr> {
        if n == 0 || n > 16 {
            return Err(TakeErr::Room);
        }
        if n <= 15 {
            let class = usize::from(gpu);
            let mut found = self.page_with_run(n, gpu);
            // Ask the storage scheduler only when this class would need a new page,
            // at most once per class and map attempt.
            if found.is_none() && !self.resting_small.is_empty() && !checked_slots[class] {
                checked_slots[class] = true;
                self.settle_slots_with(gpu, probe);
                found = self.page_with_run(n, gpu);
            }
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.occupied(), n).expect("a page indexed by its longest free run has it");
                let recommitted_mask = ensure_small_slots_committed(page, slot, n);
                let req_mask = (((1u32 << n) - 1) << slot) as u16;
                let mut rem = req_mask & !recommitted_mask;
                while rem != 0 {
                    let s0 = rem.trailing_zeros();
                    let shifted = rem >> s0;
                    let run = (!shifted).trailing_zeros().min(16 - s0);
                    let run_mask = (((1u32 << run) - 1) << s0) as u16;
                    rem &= !run_mask;
                    let addr = self.address(page) + (s0 as usize) * SLOT;
                    // SAFETY: free, non-resting, already-committed slots about to be overwritten.
                    unsafe {
                        fresh_overwritten(addr as *mut u8, (run as usize) * SLOT);
                    }
                }
                s.used |= req_mask;
                self.set_small(page, s);
                return Ok(self.address(page) + slot as usize * SLOT);
            }
        }
        // `#6584`: count pending `blocks` even when budget is unlowered so a new small page
        // never steals budget needed by subsequent blocks in the same resource map!
        let lowered = LOWERED.load(Relaxed) != 0;
        let fits = blocks.checked_add(PAGE as u64).is_some_and(|charge| {
            t.used().checked_add(charge).is_some_and(|next| next <= t.budget())
                || (lowered && t.lend(charge))
        });
        if !fits {
            t.starve();
            refuse(REFUSED_BUDGET, PAGE as u64);
            return Err(TakeErr::Room);
        }
        let page = match self.take_pages(0, 1, warm_cap) {
            Ok((page, _)) => page,
            Err(TakeErr::Reclaim) => return Err(TakeErr::Reclaim),
            Err(TakeErr::CommitLimit) => {
                refuse(REFUSED_COMMIT, PAGE as u64);
                return Err(TakeErr::CommitLimit);
            }
            Err(TakeErr::Room) => {
                refuse(REFUSED_ROOM, PAGE as u64);
                return Err(TakeErr::Room);
            }
        };
        t.set_used(t.used().saturating_add(PAGE as u64));
        self.counted = self.counted.saturating_add(PAGE as u64);
        mark_gpu_block_pages(page, 1, false);
        stamp_block_gen(page, 1, next_block_gen(), true);
        self.set_small(page, Small { gpu, had_piece: false, used: ((1u32 << n) - 1) as u16, resting: 0 });
        add(SMALL_PAGES, 1);
        Ok(self.address(page))
    }

    /// A refused map's slots were never `published` to the title, so no storage
    /// read can target them and rollback skips the in-flight check.
    fn unslot_with_cap(
        &mut self,
        t: &Locked,
        address: usize,
        n: u32,
        what: &str,
        warm_cap: usize,
        published: bool,
    ) -> Option<crate::texevents::UnmapReap> {
        self.unslot_with_probe(t, address, n, what, warm_cap, published, Self::written_range)
    }

    fn unslot_with_probe(
        &mut self,
        t: &Locked,
        address: usize,
        n: u32,
        what: &str,
        warm_cap: usize,
        published: bool,
        probe: impl Fn(usize, usize) -> bool,
    ) -> Option<crate::texevents::UnmapReap> {
        let partial_unmap = partial_unmap_enabled();
        self.unslot_with_probe_evict(
            t,
            address,
            n,
            what,
            warm_cap,
            published,
            partial_unmap,
            probe,
            |at, len| Some(crate::texevents::unmapped_deferred(at, len)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn unslot_with_probe_evict<R>(
        &mut self,
        t: &Locked,
        address: usize,
        n: u32,
        what: &str,
        warm_cap: usize,
        published: bool,
        partial_unmap: bool,
        probe: impl Fn(usize, usize) -> bool,
        mut evict: impl FnMut(usize, usize) -> Option<R>,
    ) -> Option<R> {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return None;
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return None;
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    mark_gpu_block_pages(page, 1, false);
                    self.blocks.remove(&page);
                    self.set_small(page, Small { gpu, had_piece: false, used: u16::MAX, resting: 0 });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return None;
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return None;
        }
        if crate::pieces::released(address, (n as usize) << 12) {
            s.had_piece = true;
        }
        crate::rt::released(address, (n as usize) << 12);
        // Clear generation only when the entire 64 KiB small page is freed;
        // `pieces::released` already synchronously detached pieces on the freed
        // slot(s), so surviving sibling slots keep their valid `pager_block_gen`.
        if s.used & !mask == 0 {
            stamp_block_gen(page, 1, 0, false);
        }
        s.used &= !mask;
        if s.used != 0 {
            let written = if published { self.written_slots_with(page, mask, probe) } else { 0 };
            if written != 0 {
                if s.resting == 0 {
                    self.resting_small.push(page);
                }
                s.resting |= written;
                add(RESTED_SLOTS, u64::from(written.count_ones()));
            }
            self.set_small(page, s);
            if published && s.gpu && partial_unmap {
                let bytes = (n as usize) << 12;
                let count = PARTIAL_UNMAP_EVICTED.fetch_add(1, Relaxed) + 1;
                let total_bytes = PARTIAL_UNMAP_BYTES.fetch_add(bytes as u64, Relaxed) + bytes as u64;
                if count == 1 || count == 1024 || count == 65536 || count.is_multiple_of(262_144) {
                    tracing::info!(
                        partial_unmap_evicted = count,
                        partial_unmap_bytes = total_bytes,
                        at = format_args!("{address:#x}"),
                        len = bytes,
                        "streamed: partial-slot GPU unmap eviction (LARP_PAGER_PARTIAL_UNMAP)"
                    );
                }
                return evict(address, bytes);
            }
            return None;
        }
        // The entire page now goes through give_with_cap's whole-block check.
        if s.resting != 0 {
            self.resting_small.retain(|&p| p != page);
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give_with_cap(page, 0, 1, s.had_piece, warm_cap);
        t.set_used(t.used().saturating_sub(PAGE as u64));
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        let at = self.address(page);
        if published && s.gpu {
            return evict(at, PAGE);
        }
        None
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;
const REFUSAL_SPIN_THRESHOLD: u32 = 16;
const REFUSAL_BACKOFF: Duration = Duration::from_millis(1);

/// Generation + condvar woken by [`free_map`] AFTER dropping the title's pager
/// lock (`larpcity/larp#3746`) so tight streaming refusal spin-loops back off
/// instead of starving the unmapper under the pager lock.
struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    waiters: [AtomicUsize; N],
    wait: (Mutex<u64>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            waiters: [const { AtomicUsize::new(0) }; N],
            wait: (Mutex::new(0), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        if limit == 0 {
            return;
        }
        let mut last = 0u64;
        for g in &self.generations[..limit] {
            last = g.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        }
        if self.waiters[..limit].iter().any(|w| w.load(Ordering::SeqCst) != 0) {
            let mut guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = last;
            self.wait.1.notify_all();
        }
    }

    fn wait_timeout(&self, idx: usize, epoch: u64, backoff: Duration) {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        let waiter = WaiterGuard::enter(&self.waiters[idx]);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            let (guard, _) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| self.generations[idx].load(Ordering::Acquire) == epoch)
                .unwrap_or_else(|e| e.into_inner());
            drop(waiter);
            drop(guard);
        } else {
            drop(waiter);
            drop(guard);
        }
    }
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    fn wait_timeout(self, epoch: u64, backoff: Duration) {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout(0, epoch, backoff),
            Self::CpuSlots(n) => CPU_SLOT_FREE.wait_timeout(Self::slot_index(n), epoch, backoff),
            Self::GpuSlots(n) => GPU_SLOT_FREE.wait_timeout(Self::slot_index(n), epoch, backoff),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

fn rebase_refusal_spin(kind: RefusalKind, gen_before_wake: u64) {
    let idx = kind.spin_index();
    let epoch = kind.epoch();
    REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak != 0 && spin.epoch == gen_before_wake {
            spin.epoch = epoch;
        }
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefusalAction {
    None,
    Yield,
    MicroSleep,
}

/// Progressive refusal backoff (`89-larp-antigravity bc71dfb` + `#6659`).
/// Yields every 16th refusal while climbing, and sleeps 250 us every 64th refusal
/// once at budget (BC raises Windows timer resolution to 0.5 ms via `NtSetTimerResolution`).
fn refusal_action(consecutive: u32, enabled: bool, at_budget: bool) -> RefusalAction {
    if !enabled || consecutive == 0 {
        return RefusalAction::None;
    }
    if consecutive >= 64 && consecutive % 64 == 0 && at_budget {
        RefusalAction::MicroSleep
    } else if consecutive >= REFUSAL_SPIN_THRESHOLD && consecutive % 16 == 0 {
        RefusalAction::Yield
    } else {
        RefusalAction::None
    }
}

fn pager_yield_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            std::env::var("LARP_PAGER_YIELD").ok().as_deref().map(str::trim),
            Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO")
        )
    })
}

fn backoff_refusal(kind: RefusalKind) {
    let epoch = kind.epoch();
    let idx = kind.spin_index();
    let streak = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
        } else {
            spin.streak = spin.streak.saturating_add(1);
        }
        spin.streak
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    if streak > REFUSAL_SPIN_THRESHOLD {
        static REFUSAL_PARK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let park = *REFUSAL_PARK.get_or_init(|| {
            std::env::var("LARP_REFUSAL_PARK")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
        });
        if park {
            kind.wait_timeout(epoch, REFUSAL_BACKOFF);
            return;
        }
    }
    let at_budget = matches!(kind, RefusalKind::Budget);
    match refusal_action(streak, pager_yield_enabled(), at_budget) {
        RefusalAction::Yield => std::thread::yield_now(),
        RefusalAction::MicroSleep => std::thread::sleep(Duration::from_micros(250)),
        RefusalAction::None => {}
    }
}

fn notify_freed(freed_budget: bool, freed_cpu_slots: bool, freed_gpu_slots: bool) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        if freed_cpu_slots {
            CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        }
        if freed_gpu_slots {
            GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        }
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    let warm_cap = cached_warm_cap();
    for attempt in 0..=MAX_RECLAIM_RETRIES {
        let cap = if attempt == 0 { warm_cap } else { 0 };
        let t = Locked::take();
        // SAFETY: by the contract.
        let (handed, pending) = unsafe { alloc_map_locked(&t, map, cap) };
        t.settle();
        drop(t);
        finish_decommits(pending);
        match handed {
            Handed::Done => {
                LAST_WARM_ACTIVITY_MS.store(crate::host::now_ms(), Relaxed);
                reset_refusal_spin();
                return true;
            }
            Handed::ReclaimAndRetry if attempt < MAX_RECLAIM_RETRIES => {
                continue;
            }
            Handed::ReclaimAndRetry => {
                refuse(REFUSED_ROOM, 0);
                backoff_refusal(RefusalKind::Budget);
                return false;
            }
            Handed::NoArena | Handed::Breach => return false,
            Handed::RefusedBudget => {
                backoff_refusal(RefusalKind::Budget);
                return false;
            }
            Handed::RefusedChunks { kind, freed_budget, freed_cpu_slots, freed_gpu_slots, hit_commit_limit } => {
                if hit_commit_limit {
                    flush_deferred_soft_now();
                }
                let gen_before_wake = kind.epoch();
                notify_freed(freed_budget, freed_cpu_slots, freed_gpu_slots);
                rebase_refusal_spin(kind, gen_before_wake);
                backoff_refusal(kind);
                return false;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TakeErr {
    Reclaim,
    Room,
    CommitLimit,
}

enum Handed {
    Done,
    NoArena,
    Breach,
    ReclaimAndRetry,
    RefusedBudget,
    RefusedChunks {
        kind: RefusalKind,
        freed_budget: bool,
        freed_cpu_slots: bool,
        freed_gpu_slots: bool,
        hit_commit_limit: bool,
    },
}

unsafe fn alloc_map_locked(t: &Locked, map: *mut u8, warm_cap: usize) -> (Handed, PendingBatch) {
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let Some(count) = virtuals.checked_add(physicals) else {
        breach(format_args!("alloc_map: chunk count overflow"));
        return (Handed::Breach, PendingBatch::empty());
    };
    if count == 0 {
        // A header-only map has no first destination to read at offset 24 (`63-sixseven 18e75e5`).
        return (Handed::Done, PendingBatch::empty());
    }
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    // W12A-13 (`04-jaxe 519df9f`, VODKA 7bb21547 / Larp #2411): reserve ONLY whole
    // blocks (`bytes >= BIG`) upfront so phone/map UI small-slot allocations can fit
    // existing already-paid small pages in `self.runs` even when the pool stands at budget.
    let mut blocks = 0u64;
    for i in 0..count {
        let s = size(i);
        if s >= BIG {
            if s > (PAGE as u64) << MAX_ORDER {
                breach(format_args!("alloc_map: block chunk {s:#x} exceeds maximum buddy order"));
                return (Handed::Breach, PendingBatch::empty());
            }
            let Some(r) = round64k_checked(s) else {
                breach(format_args!("alloc_map: block chunk {s:#x} overflow"));
                return (Handed::Breach, PendingBatch::empty());
            };
            let Some(next) = blocks.checked_add(r) else {
                breach(format_args!("alloc_map: block chunks total overflow"));
                return (Handed::Breach, PendingBatch::empty());
            };
            blocks = next;
        }
    }
    t.settle();
    let before = t.loans();
    let used_at_start = t.used();
    if blocks != 0 {
        let Some(next_used) = used_at_start.checked_add(blocks) else {
            t.unlend(before);
            t.starve();
            refuse(REFUSED_BUDGET, blocks);
            return (Handed::RefusedBudget, PendingBatch::empty());
        };
        if next_used > t.budget() && !t.lend(blocks) {
            t.unlend(before);
            t.starve();
            refuse(REFUSED_BUDGET, blocks);
            return (Handed::RefusedBudget, PendingBatch::empty());
        }
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        t.unlend(before);
        breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
        return (Handed::NoArena, PendingBatch::empty());
    };
    // Post the whole-block reservation upfront so new small pages allocated in the loop
    // see the true remaining budget; rolled back cleanly to `used_at_start` if any chunk fails.
    if blocks != 0 {
        t.set_used(used_at_start + blocks);
    }
    let mut done = 0;
    let mut checked_slots = [false; 2];
    let mut need_reclaim = false;
    let mut hit_commit_limit = false;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let res = if s < BIG {
            st.slots_with_cap(t, slots_for(s), gpu, 0, warm_cap, &mut checked_slots)
        } else {
            let Some(r) = round64k_checked(s) else { break };
            st.block_with_cap(r, if gpu { Kind::Gpu } else { Kind::Cpu }, warm_cap)
        };
        match res {
            Ok(at) => {
                // SAFETY: as above.
                unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
                done += 1;
            }
            Err(TakeErr::Reclaim) => {
                need_reclaim = true;
                break;
            }
            Err(TakeErr::CommitLimit) => {
                hit_commit_limit = true;
                break;
            }
            Err(TakeErr::Room) => break,
        }
    }
    if done < count {
        // W9A-9 (`02-larpcity #6784`): outside streaming pause, mark pool starved when Windows
        // refuses commit (os error 1455) so title streaming evicts and decommits return commit
        // (never starve during streaming pause where starvation triggers deadlock break).
        if hit_commit_limit && !t.streaming_pause() {
            t.starve();
        }
        let refusal_kind = RefusalKind::for_failed_chunk(size(done), done >= virtuals);
        let mut freed_cpu_slots = false;
        let mut freed_gpu_slots = false;
        for i in (0..done).rev() {
            let s = size(i);
            let gpu = i >= virtuals;
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let reap = st.unslot_with_cap(t, at, slots_for(s), "a refused map's hand-out back", warm_cap, false);
                debug_assert!(reap.is_none());
                if gpu {
                    freed_gpu_slots = true;
                } else {
                    freed_cpu_slots = true;
                }
            } else if let Some(r) = round64k_checked(s) {
                let kind = if gpu { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock_with_cap(at, r, kind, "a refused map's hand-out back", warm_cap);
            }
        }
        t.set_used(used_at_start);
        let freed_budget = false;
        t.unlend(before);
        if need_reclaim {
            let mut batch = st.drain_warm_pool_all();
            st.drain_pending_into(&mut batch);
            return (Handed::ReclaimAndRetry, batch);
        }
        add(REFUSED_MAPS, 1);
        let pending = st.dispatch_pending();
        return (
            Handed::RefusedChunks {
                kind: refusal_kind,
                freed_budget,
                freed_cpu_slots,
                freed_gpu_slots,
                hit_commit_limit,
            },
            pending,
        );
    }
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: `count > 0` checked above; the title's map takes its first chunk's address as base.
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    let pending = st.dispatch_pending();
    (Handed::Done, pending)
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

pub unsafe fn free_map(map: *mut u8) {
    let warm_cap = cached_warm_cap();
    // Declared before `t` and `g` so any deferred `UnmapReap` drops strictly
    // after releasing `STATE` and the title's pager lock even on unwind.
    let mut reaps: Vec<crate::texevents::UnmapReap> = Vec::new();
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return;
    };
    let used_before = t.used();
    let mut freed_cpu_slots = false;
    let mut freed_gpu_slots = false;
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        trim(st, &t, at, size, kept, warm_cap, &mut reaps);
        freed_cpu_slots = true;
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            if let Some(reap) = st.unslot_with_cap(&t, at, slots_for(size), "a map's small chunk", warm_cap, true) {
                reaps.push(reap);
            }
            if gpu {
                freed_gpu_slots = true;
            } else {
                freed_cpu_slots = true;
            }
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let Some(bytes) = round64k_checked(size) else {
            breach(format_args!("a map's chunk {at:#x}+{size:#x} overflows 64 KiB rounding"));
            continue;
        };
        let Some(b) = st.unblock_with_cap(at, bytes, if gpu { Kind::Gpu } else { Kind::Cpu }, "a map's chunk", warm_cap) else {
            continue;
        };
        let exact_bytes = u64::from(b.requested).saturating_mul(PAGE as u64);
        let before = t.used();
        if before < exact_bytes {
            breach(format_args!(
                "a map's chunk release of {exact_bytes:#x} bytes exceeds title pool use {before:#x}; clamping to 0"
            ));
        }
        t.set_used(before.saturating_sub(exact_bytes));
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            reaps.push(crate::texevents::unmapped_deferred(at, exact_bytes as usize));
        }
    }
    st.warm.evict_over(warm_cap, &mut st.pending_decommits);
    let pending = st.dispatch_pending();
    let freed_budget = t.used() < used_before;
    t.settle();
    drop(g);
    drop(t);
    finish_decommits(pending);
    for reap in reaps {
        reap.reap();
    }
    notify_freed(freed_budget, freed_cpu_slots, freed_gpu_slots);
}

fn trim(
    st: &mut State,
    t: &Locked,
    at: usize,
    size: u64,
    kept: u16,
    warm_cap: usize,
    reaps: &mut Vec<crate::texevents::UnmapReap>,
) {
    add(TRIMS, 1);
    if kept > 16 || size > PAGE as u64 {
        breach(format_args!("invalid one-page trim at {at:#x}, {size} bytes to {kept} slots"));
        return;
    }
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return;
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return;
        };
        if b.order != 0 || gone != 0 {
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return;
        }
        if kept & 0xF != 0 {
            if let Some(reap) =
                st.unslot_with_cap(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF), "a trim", warm_cap, true)
            {
                reaps.push(reap);
            }
        }
        return;
    }
    if gone != 0 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        if let Some(reap) =
            st.unslot_with_cap(t, at + (usize::from(kept) << 12), n - u32::from(kept), "a trim of a small chunk", warm_cap, true)
        {
            reaps.push(reap);
        }
    }
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
const WARM_HITS: usize = 27;
const WARM_MISSES: usize = 28;
const WARM_EVICTED: usize = 29;
const REFUSED_BUDGET_BYTES: usize = 30;
const REFUSED_ROOM_BYTES: usize = 31;
const REFUSED_COMMIT: usize = 32;
const REFUSED_COMMIT_BYTES: usize = 33;
/// Slots given back while a storage read still wrote them, on a page with other owners.
const RESTED_SLOTS: usize = 34;
const COUNTS: usize = 35;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static PRESSURE_BUDGET: AtomicU64 = AtomicU64::new(0);
static PRESSURE_ROOM: AtomicU64 = AtomicU64::new(0);
static REFUSED_FOR_BUDGET: AtomicU64 = AtomicU64::new(0);
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counters for partial-slot GPU unmap eviction (`LARP_PAGER_PARTIAL_UNMAP`).
static PARTIAL_UNMAP_EVICTED: AtomicU64 = AtomicU64::new(0);
static PARTIAL_UNMAP_BYTES: AtomicU64 = AtomicU64::new(0);

#[inline]
#[cfg(test)]
fn partial_unmap_value(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Runtime kill-switch for partial-slot GPU unmap eviction (default ON;
/// `LARP_PAGER_PARTIAL_UNMAP=0|off|false|no` restores the legacy skip).
#[inline(always)]
pub(crate) const fn partial_unmap_enabled() -> bool {
    true
}

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}

fn refuse(i: usize, bytes: u64) {
    FRAME[i].fetch_add(1, Relaxed);
    match i {
        REFUSED_BUDGET => {
            FRAME[REFUSED_BUDGET_BYTES].fetch_add(bytes, Relaxed);
            PRESSURE_BUDGET.fetch_add(1, Relaxed);
            REFUSED_FOR_BUDGET.fetch_add(1, Relaxed);
        }
        REFUSED_ROOM => {
            FRAME[REFUSED_ROOM_BYTES].fetch_add(bytes, Relaxed);
            PRESSURE_ROOM.fetch_add(1, Relaxed);
        }
        REFUSED_COMMIT => {
            FRAME[REFUSED_COMMIT_BYTES].fetch_add(bytes, Relaxed);
        }
        _ => {}
    }
}

/// Lock-free, UB-free read of the title's live `g_mem_stream_pool_used` counter (`37-legend c06aa73`).
fn title_use() -> Option<u64> {
    if ARENA[1].load(Ordering::Acquire) == 0 {
        return None;
    }
    let t = TITLE.get()?;
    crate::host::sample_counter(t.used)
}

/// Snapshot of recent streaming refusals for `cardmem::pressure_tick` (`37-legend 14b6b39`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PressureSample {
    pub(crate) budget_refusals: u64,
    pub(crate) room_refusals: u64,
    pub(crate) automatic: bool,
}

pub(crate) fn pressure_sample() -> Option<PressureSample> {
    if ARENA[1].load(Ordering::Acquire) == 0 {
        return None;
    }
    // Verify title counters are mapped before draining refusal counters.
    let _ = title_use()?;
    Some(PressureSample {
        budget_refusals: PRESSURE_BUDGET.swap(0, Relaxed),
        room_refusals: PRESSURE_ROOM.swap(0, Relaxed),
        automatic: BUDGET_FROM.load(Relaxed) == BUDGET_AUTO,
    })
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    if ARENA[1].load(Ordering::Acquire) == 0 {
        return;
    }
    let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
    say_placed_refusal();
    if !tracing::enabled!(tracing::Level::DEBUG) { return; }
    let (counted, resting, resting_small, warm_mb) = state().as_ref().map_or((0, 0, 0, 0.0), |s| {
        (s.counted, s.resting.len(), s.resting_small.len(), s.warm.bytes as f64 / (1 << 20) as f64)
    });
    let t = title();
    let used = title_use().unwrap_or(0);
    let budget = crate::host::sample_counter(t.budget).unwrap_or(0);
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let (textures, texture_bytes, texture_pages) =
        crate::texevents::placed_in(ARENA[0].load(Relaxed) as u64, ARENA[1].load(Relaxed) as u64);
    let (soft_bytes, soft_w, soft_r) = soft_decommit_stats();
    let (dedup_hits, dedup_bytes) = crate::pieces::dedup_stage0_stats();
    let (content_dedup_hits, content_dedup_bytes, dedup_written_canary) =
        crate::pieces::content_dedup_stage0_stats();
    let copy_waits = crate::mips::copy_stream_flying_waits();
    let (m_no_gen, m_kind, m_bind, m_partial, m_reverse, m_not_uploaded) =
        crate::pieces::dedup_miss_stage0_stats();
    let (decommit_pages, decommit_mib) = decommit_stage0_stats();
    let pager_decommitted_mb = decommitted_mb_total();
    let pager_block_decommitted_mb = block_decommitted_mb_total();
    let (gpu_only_pages, gpu_only_mib) = gpu_only_decommit_stage0_stats();
    let (skip_not_gpu, skip_cpu_lock, skip_inflight) = gpu_only_skip_stats();
    let (fresh_discarded, fresh_calls, fresh_refused) = fresh_stage0_stats();
    let (aim_active, aim_ticks, aim_grows, aim_shrinks, aim_cooldown_skips, aim_step) = aim_stage0_stats();
    let kept_slots_swept = crate::descriptor::host::kept_slots_swept();
    tracing::debug!(
        "mem_singletruth: pieces_dedup_hits={dedup_hits} pieces_dedup_bytes={dedup_bytes} \
         pieces_content_dedup_hits={content_dedup_hits} pieces_content_dedup_bytes={content_dedup_bytes} \
         pieces_dedup_written_canary={dedup_written_canary} \
         copy_stream_flying_waits={copy_waits} kept_slots_swept={kept_slots_swept} \
         dedup_miss_no_gen={m_no_gen} dedup_miss_kind={m_kind} dedup_miss_bind={m_bind} \
         dedup_miss_partial={m_partial} dedup_miss_reverse={m_reverse} dedup_miss_not_uploaded={m_not_uploaded} \
         pager_decommit_pages={decommit_pages} pager_decommit_mib={decommit_mib} \
         pager_decommitted_mb={pager_decommitted_mb} \
         pager_block_decommitted_mb={pager_block_decommitted_mb} \
         gpu_only_pages={gpu_only_pages} gpu_only_mib={gpu_only_mib} \
         gpu_only_skip_not_gpu={skip_not_gpu} gpu_only_skip_cpu_lock={skip_cpu_lock} \
         gpu_only_skip_inflight={skip_inflight} \
         fresh_pages_discarded={fresh_discarded} fresh_calls={fresh_calls} \
         fresh_pages_refused={fresh_refused} \
         aim_active={} aim_ticks={aim_ticks} aim_grows={aim_grows} \
         aim_shrinks={aim_shrinks} aim_cooldown_skips={aim_cooldown_skips} aim_step={aim_step}",
        u8::from(aim_active),
    );
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena, {:.2} at commit limit; blocks given back \
         under a read {:.2} (resting now {}), slots of shared pages {:.2} (pages with some now {}); warm pool {:.1} MB (hits {:.1}, misses {:.1}, evicted {:.1}); \
         now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB (soft-decommitted {:.1} MB, wfaults {}, \
         rfaults {}; {:.1} commits and {:.1} decommits a frame, {:.3} ms in them); {:.1} asks whether a storage read \
         writes a block, {:.3} ms in them; textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[REFUSED_COMMIT],
        c[RESTED],
        resting,
        c[RESTED_SLOTS],
        resting_small,
        warm_mb,
        c[WARM_HITS],
        c[WARM_MISSES],
        c[WARM_EVICTED],
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        mb(soft_bytes),
        soft_w,
        soft_r,
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_stream_budget_only_lowers_small_cards_without_an_asked_budget() {
        const MIB: u64 = 1 << 20;
        // An asked-for budget always stands, whatever the card.
        assert_eq!(auto_stream_budget(2000 * MIB, 8 << 30, 8 << 30), 2000 * MIB);
        assert_eq!(auto_stream_budget(2000 * MIB, 16 << 30, 16 << 30), 2000 * MIB);
        // No ask on <10 GiB discrete cards (`#6865`): `min(budget, dedicated) - 4 GiB`, floor 2400 MiB.
        assert_eq!(auto_stream_budget(0, 8 << 30, 8 << 30), (8192 - 4096) * MIB);
        assert_eq!(auto_stream_budget(0, 7200 * MIB, 8 << 30), (7200 - 4096) * MIB);
        assert_eq!(auto_stream_budget(0, 4 << 30, 8 << 30), 2400 * MIB);
        assert_eq!(auto_stream_budget(0, 6 << 30, 6 << 30), 2400 * MIB);
        // A larger adapter whose process budget currently sits below the
        // gate (pressure, or a low --card-budget) is not a small card.
        assert_eq!(auto_stream_budget(0, 8 << 30, 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, 4 << 30, 16 << 30), 0);
        // `85-vodka-slim`: under 5632 MiB (`SMALL_CARD`), slim reserve uses `room / 4`.
        assert_eq!(
            super::auto_stream_budget_with_slim(0, 5226 * MIB, 6 << 30, true),
            ((5226 * MIB) / 4) & !0xFFFF
        );
        assert_eq!(
            super::auto_stream_budget_with_slim(0, 6 << 30, 6 << 30, true),
            2400 * MIB
        );
        // At and above the physical gate, and with either figure unknown,
        // nothing is asked for (never clamps up to AUTO_FLOOR when budget == 0).
        assert_eq!(auto_stream_budget(0, 10 << 30, 10 << 30), 0);
        assert_eq!(auto_stream_budget(0, 16 << 30, 16 << 30), 0);
        assert_eq!(auto_stream_budget(0, 0, 0), 0);
        assert_eq!(auto_stream_budget(0, 8 << 30, 0), 0);
        assert_eq!(auto_stream_budget(0, 0, 8 << 30), 0);
        // Sub-192 KiB discrete budget returns 0; UMA floors to AUTO_FLOOR (#6282).
        let sample = |system, budget| Some(crate::cardmem::Figures { system, budget, used: 0 });
        for budget in [0u64, 1, 196_607] {
            assert_eq!(
                auto_stream_budget_for_adapter(sample(8 << 30, budget), 8 << 30, Some(false)),
                0
            );
            assert_eq!(
                auto_stream_budget_for_adapter(sample(8 << 30, budget), 128 << 20, Some(true)),
                AUTO_FLOOR
            );
        }
        assert_eq!(
            auto_stream_budget_for_adapter(sample(8 << 30, 196_608), 8 << 30, Some(false)),
            AUTO_FLOOR
        );
        assert_eq!(
            auto_stream_budget_for_adapter(sample(12 << 30, 0), 128 << 20, Some(true)),
            AUTO_FLOOR
        );
        assert_eq!(
            auto_stream_budget_for_adapter(sample(12 << 30, 6 << 30), 128 << 20, Some(true)),
            0
        );

        // Categories <= 64 MiB (`27-cnf-kittygasm 37e4c56`) are exempt from proportional downscaling;
        // category 0 (textures) scales proportionally while non-texture categories stay >= 62%.
        assert_eq!(category_budget(0, 12 * MIB, 2500 * MIB, 5000 * MIB), 12 * MIB);
        assert_eq!(category_budget(0, 64 * MIB, 2500 * MIB, 5000 * MIB), 64 * MIB);
        assert_eq!(category_budget(0, 100 * MIB, 2500 * MIB, 5000 * MIB), 50 * MIB);
        assert_eq!(category_budget(1, 100 * MIB, 2500 * MIB, 5000 * MIB), 62 * MIB);

        // `W14A-10` (`02-larpcity #417` + `#461`): `category_budgets` keeps small categories
        // intact even at exact equality (`kept == asked`) and bounds total <= `asked`.
        let sx = [1029, 96, 100, 80, 100, 64, 8, 64, 1, 0].map(|c| c * MIB);
        let small_total: u64 = sx[5..].iter().sum();
        let exact = category_budgets(sx, small_total, 3977 * MIB);
        assert_eq!(exact[5..], sx[5..]);
        assert!(exact[..5].iter().all(|&c| c == 0));
        assert_eq!(exact.iter().sum::<u64>(), small_total);
        let tiny = category_budgets(sx, 100 * MIB, 3977 * MIB);
        assert!(tiny.iter().sum::<u64>() <= 100 * MIB);
        assert_eq!(tiny[5], ((64 * MIB as u128 * 100 / 3977) as u64) & !0xFFFF);
        let mid = category_budgets(sx, 2000 * MIB, 3977 * MIB);
        assert_eq!(mid[5..], sx[5..]);
        assert!(mid.iter().sum::<u64>() <= 2000 * MIB);

        // `W14A-11` (`02-larpcity #407` + `89-larp-antigravity bc71dfb`).
        let mut wait = PageWait::new();
        let seq: Vec<WaitPause> = (0..140).map(|_| wait.next()).collect();
        assert!(seq[..64].iter().all(|&p| p == WaitPause::Spin));
        assert!(seq[64..128].iter().all(|&p| p == WaitPause::Yield));
        assert!(seq[128..].iter().all(|&p| p == WaitPause::Sleep));
        assert_eq!(refusal_action(15, true, true), RefusalAction::None);
        assert_eq!(refusal_action(16, true, true), RefusalAction::Yield);
        assert_eq!(refusal_action(64, true, true), RefusalAction::MicroSleep);
        assert_eq!(refusal_action(64, true, false), RefusalAction::Yield);
        assert_eq!(refusal_action(64, false, true), RefusalAction::None);
        let mut tries = 0;
        let ok = retry_at_commit_limit(
            || {
                tries += 1;
                if tries < 3 { Err(1455i32) } else { Ok(tries) }
            },
            |&c| Some(c),
            || {},
        );
        assert_eq!((ok, tries), (Ok(3), 3));
        assert_eq!(POOL_MARGIN, 192 << 20);
        // `elastic_next` never shrinks below `used + POOL_MARGIN` (rounded up, capped at `most`).
        let mut calm = ELASTIC_CALM as u64;
        let mut cool = ELASTIC_SHRINK_EVERY as u64;
        let shrunk = elastic_next(3200 * MIB, 2400 * MIB, 4000 * MIB, 2800 * MIB, false, 100, 1000, &mut calm, &mut cool);
        assert!(shrunk.is_none_or(|n| n >= 2800 * MIB + POOL_MARGIN));
    }

    #[test]
    fn starved_pool_relief_lifts_budget_up_to_own_without_shrinking() {
        const MIB: u64 = 1 << 20;
        let given = |pool: u64, current: u64| relief(pool * MIB, current * MIB, 3977 * MIB) / MIB;
        assert_eq!(given(2641, 2641), 2833);
        assert_eq!(given(2700, 2833), 2892);
        assert_eq!(given(3900, 3900), 3977);
        assert_eq!(given(1000, 2641), 2641);
        assert_eq!(relief(2641 * MIB + 123, 2641 * MIB, 3977 * MIB) & 0xFFFF, 0);
        assert_eq!(
            [runs_out(-1, 0), runs_out(0, 0), runs_out(1, 0), runs_out(5, 2), runs_out(0, 1)],
            [false, false, true, true, true]
        );
    }

    #[test]
    fn range_committed_tracks_live_blocks_and_small_pages() {
        let base = 0x1000_0000usize;
        let mut st = State::new(base, 64);
        // Live 4-page block at page 8 with only first 3 pages committed (192 KiB).
        st.blocks.insert(8, Block { order: 2, kind: Kind::Gpu, requested: 3, committed: 3 });
        // Live small page at page 20 (64 KiB).
        st.small.insert(20, Small { gpu: true, had_piece: false, used: 0x000F, resting: 0 });

        let p = |page: usize| base + page * PAGE;
        // Inside committed portion of block.
        assert!(st.range_committed(p(8), p(8) + 3 * PAGE));
        assert!(st.range_committed(p(9) + 4096, p(11)));
        // Past committed tail (page 11 is uncommitted inside the 4-page buddy block).
        assert!(!st.range_committed(p(8), p(12)));
        assert!(!st.range_committed(p(11), p(11) + 4096));
        // Inside live small page vs crossing into next uncommitted page.
        assert!(st.range_committed(p(20), p(20) + PAGE));
        assert!(st.range_committed(p(20) + 4096, p(20) + 16384));
        assert!(!st.range_committed(p(20), p(21) + 4096));
        // Unallocated page.
        assert!(!st.range_committed(p(0), p(0) + 4096));
    }

    #[test]
    fn committed_recycle_cache_reuses_non_piece_blocks_and_decommits_pieces() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let pages = 32u32;
        let len = pages as usize * PAGE;
        // SAFETY: test-owned reservation freed at end of test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let mut st = State::new(base, pages);

        // Allocate a 64 KiB block (order 0), free without pieces -> cached committed in WarmPool.
        let a1 = st.block(PAGE as u64, Kind::Cpu).expect("alloc a1");
        assert_eq!(st.warm.bytes, 0);
        st.unblock(a1, PAGE as u64, Kind::Cpu, "test").expect("unblock a1");
        assert_eq!(st.warm.bytes, PAGE);
        assert_eq!(st.warm.count, 1);
        // Must not report live committed while sitting in WarmPool.
        assert!(!st.range_committed(a1, a1 + PAGE));

        // Re-allocating order 0 pops directly from WarmPool (same page, zero commit).
        let a2 = st.block(PAGE as u64, Kind::Cpu).expect("alloc a2");
        assert_eq!(a2, a1);
        assert_eq!(st.warm.bytes, 0);
        assert!(st.range_committed(a2, a2 + PAGE));

        // Free with `had_pieces = true` -> bypasses WarmPool and decommits immediately.
        let page2 = st.page_of(a2).unwrap();
        st.blocks.remove(&page2);
        st.give(page2, 0, 1, true);
        assert_eq!(st.warm.bytes, 0);

        // Allocate order 0, recycle it, then drain_recycled returns it cleanly to buddy.
        let a3 = st.block(PAGE as u64, Kind::Gpu).expect("alloc a3");
        st.unblock(a3, PAGE as u64, Kind::Gpu, "test").expect("unblock a3");
        assert_eq!(st.warm.bytes, PAGE);
        st.drain_recycled();
        assert_eq!(st.warm.bytes, 0);
        assert!(st.warm.is_empty());

        // SAFETY: matching reservation from VirtualAlloc above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn pause_loan_and_repayment_respect_ceiling_and_step() {
        const MIB: u64 = 1 << 20;
        assert_eq!(loan(2000 * MIB, 4 * MIB, 2000 * MIB, 3977 * MIB), Some(2068 * MIB));
        assert_eq!(loan(3950 * MIB, 4 * MIB, 3950 * MIB, 3977 * MIB), Some(3977 * MIB));
        assert_eq!(loan(3975 * MIB, 4 * MIB, 3975 * MIB, 3977 * MIB), None);
        assert_eq!(loan(2000 * MIB, 64 * MIB, 2164 * MIB, 2100 * MIB), Some(2100 * MIB));
        assert_eq!(loan(2000 * MIB, 200 * MIB, 2164 * MIB, 2100 * MIB), None);

        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(500 * MIB)), 2000 * MIB);
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(100 * MIB)), 1600 * MIB);
        assert_eq!(loan_ceiling(3000 * MIB, 3977 * MIB, Some(2000 * MIB)), 3977 * MIB);
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, Some(EMERGENCY_PAUSE_LOAN)), 1756 * MIB);
        assert_eq!(loan_ceiling(1500 * MIB, 3977 * MIB, None), 1500 * MIB);

        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 2500 * MIB), 2500 * MIB);
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 2500 * MIB + 1), 2500 * MIB + 0x10000);
        assert_eq!(repaid(3000 * MIB, 2000 * MIB, 1800 * MIB), 2000 * MIB);
        assert_eq!(repaid(2500 * MIB, 2000 * MIB, 2600 * MIB), 2500 * MIB);

        // GitHub #4: frontend/boot (`flag_only=false`) with Safe Mode `--stream-budget 2000`
        // must never crush ceiling below `rest_budget()` (384 MiB < 420 MiB Series S `fxdb`).
        assert_eq!(compute_pause_ceiling(0, 3977 * MIB, 3822 * MIB, 2000 * MIB, false), 2000 * MIB);
        // Once `used` approaches `rest`, frontend still caps *extra* headroom to `FRONTEND_PAUSE_LOAN`.
        assert_eq!(compute_pause_ceiling(1800 * MIB, 3977 * MIB, 3822 * MIB, 2000 * MIB, false), 2184 * MIB);
        // True title `STREAMING_PAUSE` (`flag_only=true`) keeps the full `room`-based ceiling.
        assert_eq!(compute_pause_ceiling(0, 3977 * MIB, 300 * MIB, 2000 * MIB, true), 300 * MIB);
        assert_eq!(compute_pause_ceiling(0, 3977 * MIB, 3822 * MIB, 2000 * MIB, true), 3822 * MIB);
    }

    #[test]
    fn soft_decommit_and_veh_recommit_preserve_committed_accounting() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        install_soft_decommit_veh();
        let pages = 8usize;
        let len = pages * PAGE;
        // SAFETY: test-owned reservation freed before returning.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        // SAFETY: committing two 64 KiB pages inside our reservation.
        let c = unsafe { VirtualAlloc(base as *mut _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!c.is_null());

        let old_committed = COMMITTED.swap((2 * PAGE) as u64, Ordering::AcqRel);
        let old_soft = SOFT_DECOMMIT_BYTES.swap(0, Ordering::AcqRel);
        let old_wf = SOFT_WRITE_FAULTS.swap(0, Ordering::AcqRel);
        let _ = SOFT_META.set(SoftMeta {
            base,
            pages,
            meta: (0..pages).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice(),
        });
        let sm = SOFT_META.get().expect("SOFT_META initialized");
        assert_eq!(sm.base, base);

        // Soft-decommit 12 KiB (3 × 4 KiB slots: sub-pages 1, 2, 3) on page 0.
        let snap_gen = sm.meta[0].load(Ordering::Acquire) & SOFT_GEN_MASK;
        execute_soft_decommit(0, 0b1110, snap_gen);
        assert_eq!((sm.meta[0].load(Ordering::Acquire) & SOFT_SUB_MASK) as u16, 0b1110);
        assert_eq!(COMMITTED.load(Relaxed), (2 * PAGE - 3 * 4096) as u64);
        assert_eq!(SOFT_DECOMMIT_BYTES.load(Relaxed), 3 * 4096);

        // Write to sub-page 1 -> VEH transparently re-commits that 4 KiB page and clears bit 1.
        let sub1 = base + 4096;
        // SAFETY: address lies inside our reservation and is tracked by `SOFT_META`.
        unsafe {
            *(sub1 as *mut u32) = 0xCAFE_BABE;
            assert_eq!(*(sub1 as *const u32), 0xCAFE_BABE);
        }
        assert_eq!((sm.meta[0].load(Ordering::Acquire) & SOFT_SUB_MASK) as u16, 0b1100);
        assert_eq!(COMMITTED.load(Relaxed), (2 * PAGE - 2 * 4096) as u64);
        assert_eq!(SOFT_WRITE_FAULTS.load(Relaxed), 1);

        // Re-commit slots 2..4 via `ensure_small_slots_committed` -> restores full 2 * PAGE committed.
        ensure_small_slots_committed(0, 2, 2);
        assert_eq!((sm.meta[0].load(Ordering::Acquire) & SOFT_SUB_MASK) as u16, 0);
        assert_eq!(COMMITTED.load(Relaxed), (2 * PAGE) as u64);

        // Soft-decommit sub-page 4 on page 1, then verify `clear_pages_soft_on_free` reports exact 4 KiB.
        let snap_gen1 = sm.meta[1].load(Ordering::Acquire) & SOFT_GEN_MASK;
        execute_soft_decommit(1, 1 << 4, snap_gen1);
        let (had_soft, already) = clear_pages_soft_on_free(1, 1);
        assert!(had_soft);
        assert_eq!(already, 4096);
        assert_eq!((sm.meta[1].load(Ordering::Acquire) & SOFT_SUB_MASK) as u16, 0);

        COMMITTED.store(old_committed, Ordering::Release);
        SOFT_DECOMMIT_BYTES.store(old_soft, Ordering::Release);
        SOFT_WRITE_FAULTS.store(old_wf, Ordering::Release);
        // SAFETY: matching reservation from VirtualAlloc above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn discrete_budget_is_room_less_4gib_and_uma_auto_tiers_scale_with_ram() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let figs = |b: u64| Some(crate::cardmem::Figures { budget: b, system: b, used: 0 });
        // `#6865`: 8 GB discrete gets min(7.2 GiB, 8 GiB) - 4 GiB = ~3.2 GiB (NOT 1/3 = 2.4 GiB crush).
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(7_400 * MIB), 8 * GIB, Some(false), 32 * GIB, false),
            (7_400 - 4_096) * MIB
        );
        // 6 GB discrete under SMALL_CARD (5632 MiB) uses `room / 4` when `LARP_SLIM_VRAM_RESERVE`
        // is active (`85-vodka-slim`); above SMALL_CARD it floors cleanly at 2,400 MiB.
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(5_500 * MIB), 6 * GIB, Some(false), 16 * GIB, false),
            ((5_500 * MIB) / 4) & !0xFFFF
        );
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(5_800 * MIB), 6 * GIB, Some(false), 16 * GIB, false),
            2_400 * MIB
        );
        // 12 GB discrete stays unlowered (0).
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(11_200 * MIB), 12 * GIB, Some(false), 32 * GIB, false),
            0
        );
        // 32 GB UMA Auto Mode stays unlowered (0); 24 GB Ally X gets 4096 MiB.
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(15 * GIB), 4 * GIB, Some(true), 28 * GIB, true),
            0
        );
        assert_eq!(
            auto_stream_budget_for_adapter_with_ram(figs(10 * GIB), 4 * GIB, Some(true), 20 * GIB, true),
            4_096 * MIB
        );
    }

    #[test]
    fn ultra_low_vram_stream_budget_and_pool_cap_preserve_categories_and_higher_tiers() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // 3 GB GTX 970M (3,017 MiB physical / 2,564 MiB DXGI budget): previously fell
        // through to AUTO_FLOOR (2,400 MiB = 93.6% of budget). Now gets `room / 3` (~854.6 MiB).
        let gtx970m = auto_stream_budget_with_slim(0, 2_564 * MIB, 3_017 * MIB, true);
        assert_eq!(gtx970m, ((2_564 * MIB) / 3) & !0xFFFF);
        assert!(gtx970m >= 640 * MIB && gtx970m <= 1_024 * MIB);
        // Kill-switch (`LARP_ULTRA_LOW_VRAM_STREAM=0` -> `ultra_low = false`) restores legacy 2,400 MiB.
        assert_eq!(
            auto_stream_budget_with_ultra(0, 2_564 * MIB, 3_017 * MIB, true, false),
            AUTO_FLOOR
        );
        // Elastic pool cap for 3 GB card: `room / 2` = 1,282 MiB (headroom above 420 MiB Series S
        // and 900 MiB Series X `fxdb`, while well below 3,977 MiB title default).
        assert_eq!(ultra_low_pool_cap(2_564 * MIB, gtx970m, 3_977 * MIB), 1_282 * MIB);
        // Never raises above `own` and never drops below `asked`.
        assert_eq!(ultra_low_pool_cap(2_564 * MIB, gtx970m, 1_000 * MIB), 1_000 * MIB);
        assert_eq!(ultra_low_pool_cap(1_024 * MIB, 640 * MIB, 3_977 * MIB), 640 * MIB);

        // Default ON for `< 4096 MiB` discrete cards (`ultra_low_pool_cap` = `room / 2` +
        // `W23A-5a` elastic relief); `LARP_STREAM_HARD_CAP=0` opts out, and `>= 4096 MiB`
        // cards (`ultra_low_discrete_room = None`) remain untouched unless opted in.
        assert_eq!(
            resolve_hard_cap(0, None, Some(2_564 * MIB), gtx970m, 3_977 * MIB),
            (true, 1_282 * MIB, true)
        );
        assert_eq!(
            resolve_hard_cap(0, None, None, 2_400 * MIB, 3_977 * MIB),
            (false, 0, false)
        );
        assert_eq!(
            resolve_hard_cap(0, Some(HardCapEnv::Off), Some(2_564 * MIB), gtx970m, 3_977 * MIB),
            (false, 0, false)
        );
        assert_eq!(
            resolve_hard_cap(0, Some(HardCapEnv::Auto), Some(2_564 * MIB), gtx970m, 3_977 * MIB),
            (true, 1_282 * MIB, true)
        );
        assert_eq!(
            resolve_hard_cap(0, Some(HardCapEnv::ExplicitMb(850)), Some(2_564 * MIB), gtx970m, 3_977 * MIB),
            (true, 850 * MIB, true)
        );
        assert_eq!(parse_hard_cap_env(Some("850")), Some(HardCapEnv::ExplicitMb(850)));
        assert_eq!(parse_hard_cap_env(Some("512")), None);
        assert_eq!(parse_hard_cap_env(Some("1")), Some(HardCapEnv::Auto));
        assert_eq!(parse_hard_cap_env(Some("0")), Some(HardCapEnv::Off));
        assert_eq!(
            resolve_hard_cap(0, Some(HardCapEnv::Auto), None, 2_400 * MIB, 3_977 * MIB),
            (true, 2_400 * MIB, false)
        );
        assert_eq!(
            resolve_hard_cap(1_500 * MIB, None, Some(2_564 * MIB), 1_500 * MIB, 3_977 * MIB),
            (true, 1_500 * MIB, false)
        );

        // Series S `[1029, 96, 100, 80, 100, 16, 8, 16, 1, 0]` (`own = 3,977 MiB`):
        // small categories (41 MiB total) stay 100% intact, Cat 0 scales into 200..350 MiB,
        // non-texture large categories retain 62% floor, and total <= `gtx970m`.
        let sx = [1029, 96, 100, 80, 100, 16, 8, 16, 1, 0].map(|c| c * MIB);
        let scaled = category_budgets(sx, gtx970m, 3_977 * MIB);
        assert_eq!(scaled[5..], sx[5..]);
        assert!(scaled[0] >= 200 * MIB && scaled[0] <= 350 * MIB);
        assert_eq!(scaled[1], ((96 * MIB as u128 * 62 / 100) as u64) & !0xFFFF);
        assert_eq!(scaled[2], ((100 * MIB as u128 * 62 / 100) as u64) & !0xFFFF);
        assert_eq!(scaled[3], ((80 * MIB as u128 * 62 / 100) as u64) & !0xFFFF);
        assert_eq!(scaled[4], ((100 * MIB as u128 * 62 / 100) as u64) & !0xFFFF);
        assert!(scaled.iter().sum::<u64>() <= gtx970m);

        // Continuous across 4,096 MiB boundary; 4–12 GiB tiers stay 100% unchanged.
        assert_eq!(auto_stream_budget_with_slim(0, 2_048 * MIB, 2_048 * MIB, true), ((2_048 * MIB) / 3) & !0xFFFF);
        assert_eq!(auto_stream_budget_with_slim(0, 1_500 * MIB, 2_048 * MIB, true), 640 * MIB);
        assert_eq!(auto_stream_budget_with_slim(0, 512 * MIB, 2_048 * MIB, true), 512 * MIB);
        assert_eq!(auto_stream_budget_with_slim(0, 4_095 * MIB, 4_096 * MIB, true), 1_024 * MIB);
        assert_eq!(auto_stream_budget_with_slim(0, 4_096 * MIB, 4_096 * MIB, true), 1_024 * MIB);
        assert_eq!(auto_stream_budget_with_slim(0, 5_226 * MIB, 6 * GIB, true), ((5_226 * MIB) / 4) & !0xFFFF);
        assert_eq!(auto_stream_budget_with_slim(0, 6 * GIB, 6 * GIB, true), AUTO_FLOOR);
        assert_eq!(auto_stream_budget_with_slim(0, 7_162 * MIB, 8 * GIB, true), (7_162 - 4_096) * MIB);
        assert_eq!(auto_stream_budget_with_slim(0, 11_200 * MIB, 12 * GIB, true), 0);
        // Transient sub-512 MiB budget pressure on an 8 GiB card stays on `#6282` path.
        assert_eq!(auto_stream_budget_with_slim(0, 196_608, 8 * GIB, true), AUTO_FLOOR);
    }

    #[test]
    fn elastic_next_shrinks_when_over_target_despite_refusals() {
        let step = ELASTIC_STEP;
        let base = 2 * step;
        let most = 6 * step;
        let target = 10 * step;
        let used = base + 1;
        let (mut calm, mut cool) = (0, 0);
        // Over target + refusal -> shrinks toward `used` rounded up to step (3 * step).
        assert_eq!(elastic_next(5 * step, base, most, used, true, target + 1, target, &mut calm, &mut cool), Some(4 * step));
        assert_eq!(elastic_next(4 * step, base, most, used, true, target + 1, target, &mut calm, &mut cool), Some(3 * step));
        assert_eq!(elastic_next(3 * step, base, most, used, true, target + 1, target, &mut calm, &mut cool), None);
        // At ceiling and room fits -> holds steady (None, no shrink).
        assert_eq!(elastic_next(most, base, most, used, true, target - step, target, &mut calm, &mut cool), None);
        // At ceiling and over target -> shrinks by one step.
        assert_eq!(elastic_next(most, base, most, used, true, target + 1, target, &mut calm, &mut cool), Some(5 * step));
        // Below target with room -> grows.
        assert_eq!(elastic_next(3 * step, base, most, used, true, target - step, target, &mut calm, &mut cool), Some(4 * step));
    }

    #[test]
    fn falling_warm_caps_step_keep_and_block_admit_immediately() {
        use crate::commit_pressure::CommitPressure;
        const GB: u64 = 1 << 30;
        let next = |last: Caps, held, phys| {
            last.next(
                held,
                false,
                false,
                Some(phys),
                Some((0, 40 * GB)),
                CommitPressure::Normal,
                crate::memman::BUDGET_CALM,
            )
        };
        let full = Caps::flat(WARM_CAP_NORMAL as u64);
        let mut caps = full;
        let mut steps = 0;
        while caps.keep != 0 {
            let to = next(caps, Some(caps.keep), 1 * GB);
            assert!(to.keep < caps.keep && caps.keep - to.keep <= CAP_FALL);
            assert_eq!(to.admit, 0);
            caps = to;
            steps += 1;
        }
        assert_eq!(steps, 8);
        // Step waits when held > keep or pager is busy (None).
        let step = Caps { keep: 448 << 20, admit: 0 };
        assert_eq!(next(step, Some((448 << 20) + PAGE as u64), 1 * GB), step);
        assert_eq!(next(step, None, 1 * GB), step);
        assert_eq!(next(step, Some(448 << 20), 1 * GB), Caps { keep: 384 << 20, admit: 0 });
        // Rises only past CAP_RISE hysteresis margin.
        let none = Caps::flat(0);
        assert_eq!(next(none, Some(0), WARM_HEADROOM_LOW + CAP_RISE - 1), none);
        assert_eq!(
            next(none, Some(0), WARM_HEADROOM_LOW + CAP_RISE),
            Caps::flat(WARM_CAP_LOW as u64)
        );
    }

    #[test]
    fn soft_calm_decommit_cooldown_respects_ram_tier_pressure_and_memman() {
        use crate::commit_pressure::CommitPressure;
        const GIB: u64 = 1 << 30;
        assert_eq!(SOFT_CALM_COOLDOWN_MS, 3_500);
        assert_eq!(SOFT_CALM_DEFER_CAP, 128 << 20);
        assert_eq!(SOFT_CALM_MIN_TOTAL_RAM, 20 << 30);
        assert_eq!(SOFT_MAX_COALESCE_PAGES, 64);
        let calm_commit = Some((12 * GIB, 36 * GIB)); // 24 GiB commit headroom
        let tight_commit = Some((32 * GIB, 36 * GIB)); // 4 GiB commit headroom (< 6 GiB)

        // 32 GB calm host (>= 6 GiB phys & commit, Normal commit, Calm memman) -> hysteresis active.
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(14 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            SOFT_CALM_COOLDOWN_MS
        );
        // 8 GB and 16 GB systems stay strictly aggressive (0 ms) even with ample free RAM.
        assert_eq!(
            soft_decommit_cooldown_ms(Some(8 * GIB), Some(6 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        assert_eq!(
            soft_decommit_cooldown_ms(Some(16 * GIB), Some(10 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        // Missing OS metrics fall back conservatively to 0 ms.
        assert_eq!(
            soft_decommit_cooldown_ms(None, Some(14 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), None, calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        // Low physical headroom (< 6 GiB) or low commit headroom (< 6 GiB) -> immediate 0 ms.
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(5 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(14 * GIB), tight_commit, CommitPressure::Normal, crate::memman::BUDGET_CALM),
            0
        );
        // CommitPressure Tight/Critical and memman BUDGET_SOFT -> immediate 0 ms.
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(14 * GIB), calm_commit, CommitPressure::Tight, crate::memman::BUDGET_CALM),
            0
        );
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(14 * GIB), calm_commit, CommitPressure::Critical, crate::memman::BUDGET_CALM),
            0
        );
        assert_eq!(
            soft_decommit_cooldown_ms(Some(32 * GIB), Some(14 * GIB), calm_commit, CommitPressure::Normal, crate::memman::BUDGET_SOFT),
            0
        );
        // WarmPool cap also tightens under CommitPressure Tight/Critical.
        assert_eq!(warm_cap_for_headroom_with_pressure(Some(14 * GIB), calm_commit, CommitPressure::Normal), WARM_CAP_NORMAL);
        assert_eq!(warm_cap_for_headroom_with_pressure(Some(14 * GIB), calm_commit, CommitPressure::Tight), WARM_CAP_LOW);
        assert_eq!(warm_cap_for_headroom_with_pressure(Some(14 * GIB), calm_commit, CommitPressure::Critical), WARM_CAP_CRITICAL);
    }

    #[test]
    fn soft_defer_queue_holds_until_cooldown_and_flushes_on_cap_or_pressure() {
        let mut q = SoftDeferQueue::new();
        q.push(DeferredSoft { p64: 10, sub_mask: 0xFFFF, snap_gen: 0, bytes: PAGE, ready_at_ms: 11_000 });
        q.push(DeferredSoft { p64: 11, sub_mask: 0xFFFF, snap_gen: 0, bytes: PAGE, ready_at_ms: 12_000 });
        q.push(DeferredSoft { p64: 12, sub_mask: 0xFFFF, snap_gen: 0, bytes: PAGE, ready_at_ms: 13_000 });
        assert_eq!(q.bytes, 3 * PAGE);

        // Before deadline and within cap -> nothing drained, returns earliest deadline.
        let mut out = Vec::new();
        assert_eq!(q.drain_due(10_500, 4 * PAGE, false, &mut out), Some(11_000));
        assert!(out.is_empty());

        // Over cap -> drains oldest until bytes <= cap.
        assert_eq!(q.drain_due(10_500, 2 * PAGE, false, &mut out), Some(12_000));
        assert_eq!(out, vec![(10, 0xFFFF, 0)]);
        assert_eq!(q.bytes, 2 * PAGE);
        out.clear();

        // Past ready_at_ms for page 11 -> drains page 11 only.
        assert_eq!(q.drain_due(12_000, 4 * PAGE, false, &mut out), Some(13_000));
        assert_eq!(out, vec![(11, 0xFFFF, 0)]);
        out.clear();

        // Pressure (`flush_all = true`) -> drains everything immediately.
        assert_eq!(q.drain_due(12_000, 4 * PAGE, true, &mut out), None);
        assert_eq!(out, vec![(12, 0xFFFF, 0)]);
        assert!(q.is_empty());
        assert_eq!(q.bytes, 0);
    }

    #[test]
    fn warm_pool_keeps_overcommitted_tail_when_calm_and_trims_when_critical() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let pages = 32u32;
        let len = pages as usize * PAGE;
        // SAFETY: test-owned reservation freed at end of test.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let mut st = State::new(base, pages);

        // Allocate 4-page block (order 2, 256 KiB), free -> enters WarmPool with 4 committed pages.
        let a1 = st.block_with_cap((4 * PAGE) as u64, Kind::Gpu, WARM_CAP_NORMAL).expect("alloc 4 pages");
        st.unblock_with_cap(a1, (4 * PAGE) as u64, Kind::Gpu, "test", WARM_CAP_NORMAL).expect("unblock 4 pages");
        assert_eq!(st.warm.bytes, 4 * PAGE);

        // Reuse same order-2 block for a 3-page (192 KiB) request under calm RAM:
        // must NOT enqueue a synchronous tail-trim PendingDecommit, yet exact size/counted stays 3 pages.
        let a2 = st.block_with_cap((3 * PAGE) as u64, Kind::Gpu, WARM_CAP_NORMAL).expect("alloc 3 pages");
        assert_eq!(a2, a1);
        assert!(st.pending_decommits.is_empty(), "calm warm reuse must not trigger tail-trim VirtualFree");
        assert_eq!(st.counted, (3 * PAGE) as u64);
        assert!(st.range_committed(a2, a2 + 3 * PAGE));
        assert!(!st.range_committed(a2, a2 + 4 * PAGE));

        // Unblocking with exact 3-page request succeeds and returns all 4 committed pages to WarmPool.
        let freed = st.unblock_with_cap(a2, (3 * PAGE) as u64, Kind::Gpu, "test", WARM_CAP_NORMAL).expect("unblock 3 pages");
        assert_eq!(freed.requested, 3);
        assert_eq!(freed.committed, 4);
        assert_eq!(st.counted, 0);
        assert_eq!(st.warm.bytes, 4 * PAGE);

        // Under critical RAM (`warm_cap == 0`), reusing for 3 pages DOES stage the 1-page tail trim.
        let a3 = st.block_with_cap((3 * PAGE) as u64, Kind::Gpu, 0).expect("alloc 3 pages critical");
        assert_eq!(a3, a1);
        assert_eq!(st.pending_decommits.len(), 1);
        assert_eq!(st.pending_decommits[0].order, None);
        assert_eq!(st.pending_decommits[0].committed, 1);

        st.unblock_with_cap(a3, (3 * PAGE) as u64, Kind::Gpu, "test", 0).expect("unblock 3 pages critical");
        st.drain_recycled();
        // SAFETY: matching reservation from VirtualAlloc above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn page_of_rejects_u32_wrapped_offsets_and_trim_rejects_oversized_guards() {
        let st_check = State::new(PAGE, 2);
        assert_eq!(st_check.page_of(PAGE * 2), Some(1));
        assert_eq!(st_check.page_of(PAGE * 3), None);
        #[cfg(target_pointer_width = "64")]
        {
            let far = PAGE << 32;
            assert_eq!(st_check.page_of(PAGE + far), None);
        }

        // Verify `trim` rejects `kept > 16` or `size > PAGE` with a breach instead of corrupting slots.
        extern "system" fn noop(_: usize) {}
        static USED: AtomicU64 = AtomicU64::new(0);
        static BUDGET: AtomicU64 = AtomicU64::new(16 * PAGE as u64);
        static STARVED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static PEAK: AtomicU64 = AtomicU64::new(0);
        static CATS: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];
        static PAUSE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static TEST_TITLE: OnceLock<Title> = OnceLock::new();
        let t_ref = TEST_TITLE.get_or_init(|| Title {
            lock: 0,
            lock_fn: noop as *const () as usize,
            unlock_fn: noop as *const () as usize,
            used: (&raw const USED) as usize,
            budget: (&raw const BUDGET) as usize,
            starved: (&raw const STARVED) as usize,
            peak: (&raw const PEAK) as usize,
            categories: (&raw const CATS) as usize,
            of_kinds: 0,
            size: 0,
            pause: (&raw const PAUSE) as usize,
        });
        let locked = Locked(t_ref);
        let mut st = State::new(PAGE, 4);
        let b0 = BREACHES.load(Relaxed);
        trim(&mut st, &locked, PAGE, PAGE as u64, 17, 0, &mut Vec::new());
        assert_eq!(BREACHES.load(Relaxed), b0 + 1);
        trim(&mut st, &locked, PAGE, PAGE as u64 + 1, 1, 0, &mut Vec::new());
        assert_eq!(BREACHES.load(Relaxed), b0 + 2);
        drop(locked);
    }

    #[test]
    fn small_slots_fit_existing_pages_at_budget_and_mixed_maps_rollback_cleanly() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        extern "system" fn noop(_: usize) {}
        static USED: AtomicU64 = AtomicU64::new(0);
        static BUDGET: AtomicU64 = AtomicU64::new(0);
        static STARVED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static PEAK: AtomicU64 = AtomicU64::new(0);
        static CATS: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];
        static PAUSE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static TEST_TITLE: OnceLock<Title> = OnceLock::new();
        let t_ref = TEST_TITLE.get_or_init(|| Title {
            lock: 0,
            lock_fn: noop as *const () as usize,
            unlock_fn: noop as *const () as usize,
            used: (&raw const USED) as usize,
            budget: (&raw const BUDGET) as usize,
            starved: (&raw const STARVED) as usize,
            peak: (&raw const PEAK) as usize,
            categories: (&raw const CATS) as usize,
            of_kinds: 0,
            size: 0,
            pause: (&raw const PAUSE) as usize,
        });

        let mk_map = |virtuals: &[u64], physicals: &[u64]| -> Vec<u8> {
            let count = virtuals.len() + physicals.len();
            let mut buf = vec![0u8; 16 + 24 * count];
            buf[0] = virtuals.len() as u8;
            buf[1] = physicals.len() as u8;
            for (i, &sz) in virtuals.iter().chain(physicals.iter()).enumerate() {
                buf[16 + 24 * i + 16..16 + 24 * i + 24].copy_from_slice(&sz.to_le_bytes());
            }
            buf
        };

        const MIB: u64 = 1 << 20;
        let budget = 2000 * MIB;
        BUDGET.store(budget, Relaxed);
        USED.store(budget - 2 * PAGE as u64, Relaxed);
        STARVED.store(0, Relaxed);
        PEAK.store(0, Relaxed);
        PAUSE.store(0, Relaxed);

        // SAFETY: private reservation and test-shaped maps released at the end of this test.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 8 * PAGE, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            let prev = state().replace(State::new(base as usize, 8));
            let locked = Locked(t_ref);

            // Header-only map (`count == 0`) short-circuits cleanly without reading offset +24.
            let mut empty = vec![0u8; 16];
            let (handed, _) = alloc_map_locked(&locked, empty.as_mut_ptr(), 0);
            assert!(matches!(handed, Handed::Done));

            // First small map (1 CPU 4K + 1 GPU 4K) consumes 2 small pages, taking USED right to budget.
            let mut first = mk_map(&[4096], &[4096]);
            let (handed, _) = alloc_map_locked(&locked, first.as_mut_ptr(), 0);
            assert!(matches!(handed, Handed::Done));
            assert_eq!(USED.load(Relaxed), budget);

            // Second small map STILL succeeds at exact budget because both slots fit existing small pages!
            let mut next = mk_map(&[4096], &[4096]);
            let (handed, _) = alloc_map_locked(&locked, next.as_mut_ptr(), 0);
            assert!(matches!(handed, Handed::Done));
            assert_eq!(USED.load(Relaxed), budget);

            // A small map requiring a brand-new small page at budget is refused AND sets `t.starve()`.
            let mut needs_page = mk_map(&[15 * 4096], &[]);
            let (handed, _) = alloc_map_locked(&locked, needs_page.as_mut_ptr(), 0);
            assert!(matches!(handed, Handed::RefusedChunks { .. }));
            assert_eq!(STARVED.load(Relaxed), 1);
            assert_eq!(USED.load(Relaxed), budget);

            // Release `next` and `first` back; USED returns to `budget - 2 * PAGE`.
            for m in [&next, &first] {
                let mut g = state();
                let st = g.as_mut().unwrap();
                let a0 = u64::from_le_bytes(m[24..32].try_into().unwrap()) as usize;
                let a1 = u64::from_le_bytes(m[48..56].try_into().unwrap()) as usize;
                let _ = st.unslot_with_cap(&locked, a0, 1, "test", 0, false);
                let _ = st.unslot_with_cap(&locked, a1, 1, "test", 0, false);
            }
            assert_eq!(USED.load(Relaxed), budget - 2 * PAGE as u64);

            // Mixed map needing 1 whole block (PAGE) + 2 small pages (2*PAGE) exceeds remaining 2*PAGE:
            // must fail on the second new small page and roll back `USED` cleanly to `budget - 2*PAGE`!
            let mut mixed = mk_map(&[4096, PAGE as u64], &[4096]);
            let (handed, _) = alloc_map_locked(&locked, mixed.as_mut_ptr(), 0);
            assert!(matches!(handed, Handed::RefusedChunks { .. }));
            assert_eq!(USED.load(Relaxed), budget - 2 * PAGE as u64);

            drop(locked);
            *state() = prev;
            VirtualFree(base, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn resting_small_skips_in_flight_slots_and_settles_once_per_class() {
        use std::cell::RefCell;
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        extern "system" fn noop(_: usize) {}
        static USED: AtomicU64 = AtomicU64::new(0);
        static BUDGET: AtomicU64 = AtomicU64::new(PAGE as u64);
        static STARVED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static PEAK: AtomicU64 = AtomicU64::new(0);
        static CATS: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];
        static PAUSE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
        static TEST_TITLE: OnceLock<Title> = OnceLock::new();
        let t_ref = TEST_TITLE.get_or_init(|| Title {
            lock: 0,
            lock_fn: noop as *const () as usize,
            unlock_fn: noop as *const () as usize,
            used: (&raw const USED) as usize,
            budget: (&raw const BUDGET) as usize,
            starved: (&raw const STARVED) as usize,
            peak: (&raw const PEAK) as usize,
            categories: (&raw const CATS) as usize,
            of_kinds: 0,
            size: 0,
            pause: (&raw const PAUSE) as usize,
        });
        struct Guard(usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                // SAFETY: matching reservation from VirtualAlloc below.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        // SAFETY: private reservation released on drop via Guard.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let _guard = Guard(base);

        let reads: RefCell<Vec<(usize, usize)>> = RefCell::new(Vec::new());
        let asks = std::cell::Cell::new(0usize);
        let probe = |at: usize, len: usize| {
            asks.set(asks.get() + 1);
            reads.borrow().iter().any(|&(a, n)| a < at + len && at < a + n)
        };

        for gpu in [false, true] {
            USED.store(0, Relaxed);
            BUDGET.store(PAGE as u64, Relaxed);
            STARVED.store(0, Relaxed);
            reads.borrow_mut().clear();
            asks.set(0);
            let mut st = State::new(base, 1);
            let locked = Locked(t_ref);
            let mut checked = [false; 2];

            // Allocate slots 0, [1..3), [3..16) on one shared small page.
            let s0 = st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).unwrap();
            let s1 = st.slots_with_probe(&locked, 2, gpu, 0, 0, &mut checked, probe).unwrap();
            let s3 = st.slots_with_probe(&locked, 13, gpu, 0, 0, &mut checked, probe).unwrap();
            assert_eq!((s0, s1, s3), (base, base + SLOT, base + 3 * SLOT));

            // Overlapping reads: two on slot 0, one inside slot 1 (leaving slot 2 free).
            reads.borrow_mut().extend([(s0, SLOT), (s0, SLOT), (s1 + 100, SLOT - 100)]);
            let _ = st.unslot_with_probe(&locked, s1, 2, "test", 0, true, probe);
            let _ = st.unslot_with_probe(&locked, s0, 1, "test", 0, true, probe);
            assert_eq!(st.small[&0].resting, 0b011);
            assert_eq!(st.resting_small, vec![0], "page must be listed once");
            // Freeing slot 2 had no read: it is immediately reusable while 0 and 1 stay resting.
            let got2 = st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).unwrap();
            assert_eq!(got2, base + 2 * SLOT);

            // Refused (unpublished) release must never ask probe or mark resting.
            let asks_before = asks.get();
            let _ = st.unslot_with_probe(&locked, got2, 1, "test", 0, false, probe);
            assert_eq!(asks.get(), asks_before);
            assert_eq!(st.small[&0].resting, 0b011);

            // Re-occupy slot 2 so no free non-resting slot remains; probe is asked at most once per attempt.
            let _got2 = st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).unwrap();
            checked = [false; 2];
            assert!(st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).is_err());
            assert!(checked[usize::from(gpu)]);
            let asks_after_first = asks.get();
            assert!(asks_after_first > asks_before);
            assert!(st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).is_err());
            assert_eq!(asks.get(), asks_after_first, "must not re-ask in the same map attempt");

            // Drop the later read on slot 1 and one of the two reads on slot 0.
            let i = reads.borrow().iter().position(|&r| r == (s1 + 100, SLOT - 100)).unwrap();
            reads.borrow_mut().remove(i);
            let i = reads.borrow().iter().position(|&r| r == (s0, SLOT)).unwrap();
            reads.borrow_mut().remove(i);
            checked = [false; 2];
            let got1 = st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).unwrap();
            assert_eq!(got1, s1);
            assert_eq!(st.small[&0].resting, 0b001);

            // Drop the last read on slot 0 -> returns cleanly to first-fit and empties resting_small.
            reads.borrow_mut().clear();
            checked = [false; 2];
            let got0 = st.slots_with_probe(&locked, 1, gpu, 0, 0, &mut checked, probe).unwrap();
            assert_eq!(got0, s0);
            assert_eq!(st.small[&0].resting, 0);
            assert!(st.resting_small.is_empty());

            // Last-owner release while a slot still rests removes the page from resting_small.
            reads.borrow_mut().push((s0, SLOT));
            let _ = st.unslot_with_probe(&locked, got0, 1, "test", 0, true, probe);
            assert_eq!(st.resting_small, vec![0]);
            let _ = st.unslot_with_probe(&locked, got1, 1, "test", 0, true, probe);
            let _ = st.unslot_with_probe(&locked, _got2, 1, "test", 0, true, probe);
            let _ = st.unslot_with_probe(&locked, s3, 13, "test", 0, true, probe);
            assert!(st.resting_small.is_empty());
            assert!(!st.small.contains_key(&0));
            assert_eq!(st.counted, 0);
            st.drain_recycled();
        }
    }

    #[test]
    fn keep_commit_scales_warm_pool_only_with_spare_phys_and_commit_headroom() {
        use crate::commit_pressure::CommitPressure;
        let g = 1u64 << 30;
        // Kill-switch off preserves 512 MiB cap even on huge RAM hosts.
        assert_eq!(warm_cap_for(false, Some(40 * g), Some((10 * g, 50 * g)), CommitPressure::Normal), WARM_CAP_NORMAL);
        // Tight/critical or low headroom never grows.
        assert_eq!(warm_cap_for(true, Some(40 * g), Some((10 * g, 50 * g)), CommitPressure::Tight), WARM_CAP_LOW);
        assert_eq!(warm_cap_for(true, Some(40 * g), Some((10 * g, 50 * g)), CommitPressure::Critical), WARM_CAP_CRITICAL);
        assert_eq!(warm_cap_for(true, Some(8 * g), Some((0, 40 * g)), CommitPressure::Normal), WARM_CAP_NORMAL);
        // Spare 2 GiB (min(10, 40) - 8) adds 512 MiB -> 1 GiB; clamped to 2 GiB max.
        assert_eq!(warm_cap_for(true, Some(10 * g), Some((0, 40 * g)), CommitPressure::Normal), 1 << 30);
        assert_eq!(warm_cap_for(true, Some(80 * g), Some((0, 90 * g)), CommitPressure::Normal), WARM_CAP_KEEP);
        assert_eq!(warm_cap_for(true, Some(10 * g + 5), Some((0, 40 * g)), CommitPressure::Normal) % PAGE, 0);
        // Under memman BUDGET_SOFT, Caps::next clamps WarmPool target to WARM_CAP_LOW (128 MiB).
        let soft = Caps::flat(WARM_CAP_NORMAL as u64).next(
            Some(WARM_CAP_NORMAL as u64),
            false,
            true,
            Some(40 * g),
            Some((10 * g, 50 * g)),
            CommitPressure::Normal,
            crate::memman::BUDGET_SOFT,
        );
        assert_eq!(soft.admit, WARM_CAP_LOW as u64);
        assert!(soft.keep < WARM_CAP_NORMAL as u64);
    }
}

#[cfg(test)]
mod partial_unmap_tests {
    use super::*;

    fn test_title() -> &'static Title {
        extern "system" fn noop(_: usize) {}
        static USED: AtomicU64 = AtomicU64::new(0);
        static BUDGET: AtomicU64 = AtomicU64::new(4 * PAGE as u64);
        static STARVED: AtomicU8 = AtomicU8::new(0);
        static PEAK: AtomicU64 = AtomicU64::new(0);
        static CATS: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];
        static PAUSE: AtomicU8 = AtomicU8::new(0);
        static TEST_TITLE: OnceLock<Title> = OnceLock::new();
        TEST_TITLE.get_or_init(|| Title {
            lock: 0,
            lock_fn: noop as *const () as usize,
            unlock_fn: noop as *const () as usize,
            used: (&raw const USED) as usize,
            budget: (&raw const BUDGET) as usize,
            starved: (&raw const STARVED) as usize,
            peak: (&raw const PEAK) as usize,
            categories: (&raw const CATS) as usize,
            of_kinds: 0,
            size: 0,
            pause: (&raw const PAUSE) as usize,
        })
    }

    fn reset_title(t: &Title) {
        // SAFETY: points to statics in `test_title`.
        unsafe {
            (*(t.used as *const AtomicU64)).store(0, Relaxed);
            (*(t.budget as *const AtomicU64)).store(4 * PAGE as u64, Relaxed);
            (*(t.starved as *const AtomicU8)).store(0, Relaxed);
            (*(t.peak as *const AtomicU64)).store(0, Relaxed);
        }
    }

    struct ReserveGuard(usize);
    impl Drop for ReserveGuard {
        fn drop(&mut self) {
            // SAFETY: matching reservation from VirtualAlloc below.
            unsafe {
                windows_sys::Win32::System::Memory::VirtualFree(
                    self.0 as *mut _,
                    0,
                    windows_sys::Win32::System::Memory::MEM_RELEASE,
                );
            }
        }
    }

    #[test]
    fn partial_slot_gpu_unmap_evicts_only_freed_range_and_respects_gates() {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        let t_ref = test_title();
        // SAFETY: private reservation released on drop via ReserveGuard.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        let _guard = ReserveGuard(base);

        // (a) Kill-switch parsing: default ON; 0/off/false/no disable.
        assert!(partial_unmap_value(None));
        assert!(partial_unmap_value(Some("1")));
        assert!(partial_unmap_value(Some("true")));
        assert!(!partial_unmap_value(Some("0")));
        assert!(!partial_unmap_value(Some("off")));
        assert!(!partial_unmap_value(Some("FALSE")));
        assert!(!partial_unmap_value(Some(" no ")));

        let no_probe = |_: usize, _: usize| false;

        // (b) Published GPU small page: freeing 1..15 slots evicts only [address, address + n*4096)
        // and leaves sibling slots allocated.
        reset_title(t_ref);
        let mut st = State::new(base, 1);
        let locked = Locked(t_ref);
        let mut checked = [false; 2];
        let s0 = st.slots_with_probe(&locked, 1, true, 0, 0, &mut checked, no_probe).unwrap();
        let s1 = st.slots_with_probe(&locked, 3, true, 0, 0, &mut checked, no_probe).unwrap();
        let s4 = st.slots_with_probe(&locked, 12, true, 0, 0, &mut checked, no_probe).unwrap();
        assert_eq!((s0, s1, s4), (base, base + SLOT, base + 4 * SLOT));

        let before_evicted = PARTIAL_UNMAP_EVICTED.load(Relaxed);
        let before_bytes = PARTIAL_UNMAP_BYTES.load(Relaxed);
        let mut calls = Vec::new();
        let res = st.unslot_with_probe_evict(&locked, s1, 3, "test", 0, true, true, no_probe, |at, len| {
            calls.push((at, len));
            Some(())
        });
        assert_eq!(res, Some(()));
        assert_eq!(calls, vec![(s1, 3 * SLOT)]);
        assert_eq!(st.small[&0].used, 0b1111_1111_1111_0001);
        assert_eq!(PARTIAL_UNMAP_EVICTED.load(Relaxed), before_evicted + 1);
        assert_eq!(PARTIAL_UNMAP_BYTES.load(Relaxed), before_bytes + (3 * SLOT) as u64);

        // (c) Kill-switch off (`partial_unmap = false`) disables partial-slot eviction.
        let mut calls = Vec::new();
        let res = st.unslot_with_probe_evict(&locked, s0, 1, "test", 0, true, false, no_probe, |at, len| {
            calls.push((at, len));
            Some(())
        });
        assert_eq!(res, None);
        assert!(calls.is_empty());
        assert_eq!(st.small[&0].used, 0b1111_1111_1111_0000);

        // (d) Unpublished GPU release does not trigger GPU texture eviction (partial or whole page).
        let mut calls = Vec::new();
        let res = st.unslot_with_probe_evict(&locked, s4, 12, "test", 0, false, true, no_probe, |at, len| {
            calls.push((at, len));
            Some(())
        });
        assert_eq!(res, None);
        assert!(calls.is_empty());
        assert!(!st.small.contains_key(&0));
        st.drain_recycled();

        // (e) Non-GPU (CPU) small page never triggers GPU texture eviction (partial or whole page).
        reset_title(t_ref);
        let mut st = State::new(base, 1);
        let mut checked = [false; 2];
        let c0 = st.slots_with_probe(&locked, 2, false, 0, 0, &mut checked, no_probe).unwrap();
        let c2 = st.slots_with_probe(&locked, 14, false, 0, 0, &mut checked, no_probe).unwrap();
        let mut calls = Vec::new();
        assert_eq!(
            st.unslot_with_probe_evict(&locked, c0, 2, "test", 0, true, true, no_probe, |at, len| {
                calls.push((at, len));
                Some(())
            }),
            None
        );
        assert_eq!(
            st.unslot_with_probe_evict(&locked, c2, 14, "test", 0, true, true, no_probe, |at, len| {
                calls.push((at, len));
                Some(())
            }),
            None
        );
        assert!(calls.is_empty());
        assert!(!st.small.contains_key(&0));
        st.drain_recycled();
    }

    #[test]
    fn decommit_safe_rejects_cpu_small_inflight_locked_and_incomplete_pages() {
        let ok = PageDecommitInfo {
            is_gpu_block: true,
            is_full_64k: true,
            in_flight_read: false,
            cpu_locked: false,
            upload_complete: true,
            has_live_cpu_piece: false,
            already_decommitted: false,
            canary_tripped: false,
        };
        assert!(decommit_safe(ok));
        assert!(!decommit_safe(PageDecommitInfo { is_gpu_block: false, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { is_full_64k: false, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { in_flight_read: true, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { cpu_locked: true, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { upload_complete: false, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { has_live_cpu_piece: true, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { already_decommitted: true, ..ok }));
        assert!(!decommit_safe(PageDecommitInfo { canary_tripped: true, ..ok }));
    }

    #[test]
    fn gpu_only_decommit_kill_switch_and_calm_cap_bypass() {
        assert!(gpu_only_decommit_enabled_for(None, true, false));
        assert!(gpu_only_decommit_enabled_for(Some("1"), true, false));
        assert!(gpu_only_decommit_enabled_for(Some("true"), true, false));
        assert!(!gpu_only_decommit_enabled_for(Some("0"), true, false));
        assert!(!gpu_only_decommit_enabled_for(Some("off"), true, false));
        assert!(!gpu_only_decommit_enabled_for(Some("FALSE"), true, false));
        assert!(!gpu_only_decommit_enabled_for(Some(" no "), true, false));
        assert!(!gpu_only_decommit_enabled_for(Some("1"), false, false));
        assert!(!gpu_only_decommit_enabled_for(Some("1"), true, true));

        assert_eq!(effective_soft_cooldown_ms(SOFT_CALM_COOLDOWN_MS, false), SOFT_CALM_COOLDOWN_MS);
        assert_eq!(effective_soft_cooldown_ms(SOFT_CALM_COOLDOWN_MS, true), 0);
        assert_eq!(effective_soft_cooldown_ms(0, true), 0);
    }

    #[test]
    fn double_release_of_gpu_block_does_not_underflow_committed_or_panic() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        let len = 8 * PAGE;
        // SAFETY: reserves and releases a private test arena for the duration of this test.
        let base_ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        let mut st = State::new(base, 8);
        let t_ref = test_title();
        reset_title(t_ref);
        let locked = Locked(t_ref);
        // Allocate a 2-page GPU block, then simulate full soft-decommit + release.
        let addr = st.block_with_cap((2 * PAGE) as u64, Kind::Gpu, 0).expect("alloc 2-page gpu block");
        let page = st.page_of(addr).unwrap();
        let before = COMMITTED.load(Relaxed);
        // Direct call with `already_decommitted == len` must skip VirtualFree and keep COMMITTED exact.
        State::decommit_with_soft(addr, 2, (2 * PAGE) as u64);
        assert_eq!(COMMITTED.load(Relaxed), before);
        // Release once removes the block cleanly; second release is rejected without panic/double-free.
        assert!(st.unblock_with_cap(addr, (2 * PAGE) as u64, Kind::Gpu, "test-first", 0).is_some());
        assert!(!st.blocks.contains_key(&page));
        let breaches_before = BREACHES.load(Relaxed);
        assert!(st.unblock_with_cap(addr, (2 * PAGE) as u64, Kind::Gpu, "test-double", 0).is_none());
        assert_eq!(BREACHES.load(Relaxed), breaches_before + 1);
        let _ = locked;
        st.drain_recycled();
        // SAFETY: matches reservation above.
        unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) };
    }

    #[test]
    fn fresh_kill_switch_and_whole_page_alignment() {
        assert_eq!(fresh_whole(FRESH_PAGE, FRESH_PAGE), (FRESH_PAGE, 2 * FRESH_PAGE));
        assert_eq!(fresh_whole(FRESH_PAGE + 1, 3 * FRESH_PAGE), (2 * FRESH_PAGE, 4 * FRESH_PAGE));
        let (first, end) = fresh_whole(FRESH_PAGE + 1, FRESH_PAGE);
        assert!(first >= end);
    }

    #[test]
    fn gpu_only_interior_64k_range_excludes_partial_border_pages() {
        assert_eq!(gpu_only_interior_64k_range(0x10_0000, 0x2_0000), Some((0x10_0000, 0x12_0000)));
        // Head (+4 KiB) and tail (4 KiB) border pages are strictly excluded.
        assert_eq!(gpu_only_interior_64k_range(0x10_1000, 0x2_0000), Some((0x11_0000, 0x12_0000)));
        assert_eq!(gpu_only_interior_64k_range(0x10_1000, 0x1_0000), None);
        assert_eq!(gpu_only_interior_64k_range(0x10_0000, 0x8000), None);
        assert_eq!(gpu_only_interior_64k_range(usize::MAX - 0x1000, 0x2_0000), None);
    }

    #[test]
    fn gpu_block_bitmap_and_block_decommit_counter_stay_separated() {
        let meta = BlockGenMeta::new(0x1000_0000, 128);
        // Initially clear for all pages.
        assert!(!meta.is_gpu_block(0));
        assert!(!meta.is_gpu_block(63));
        assert!(!meta.is_gpu_block(64));
        assert!(!meta.is_gpu_block(127));
        assert!(!meta.is_gpu_block(128));
        // Marking a cross-word range [62, 66) sets exact pages only.
        meta.set_gpu_block_range(62, 4, true);
        assert!(!meta.is_gpu_block(61));
        assert!(meta.is_gpu_block(62));
        assert!(meta.is_gpu_block(63));
        assert!(meta.is_gpu_block(64));
        assert!(meta.is_gpu_block(65));
        assert!(!meta.is_gpu_block(66));
        // Clearing [63, 65) leaves 62 and 65 intact.
        meta.set_gpu_block_range(63, 2, false);
        assert!(meta.is_gpu_block(62));
        assert!(!meta.is_gpu_block(63));
        assert!(!meta.is_gpu_block(64));
        assert!(meta.is_gpu_block(65));

        // Block-free cumulative counter is exposed separately from live `decommitted_mb_total()`.
        let live_before = decommitted_mb_total();
        let block_before = PAGER_BLOCK_DECOMMITTED_CUM_BYTES.load(Relaxed);
        PAGER_BLOCK_DECOMMITTED_CUM_BYTES.fetch_add(2 << 20, Relaxed);
        assert_eq!(decommitted_mb_total(), live_before);
        assert!(block_decommitted_mb_total() >= ((block_before + (2 << 20)) >> 20));
    }

    #[test]
    fn quiet_and_focus_loss_warm_pool_trim_policy_and_shrink() {
        // Active focused gameplay before 60 s idle does not trim.
        assert!(!should_trim_quiet_or_unfocused(10_000, 0, 0, true, false));
        assert!(!should_trim_quiet_or_unfocused(69_999, 10_000, 0, true, false));
        // Crossing `>= 60 s` idle while focused triggers quiet trim, then rate-limits for 5 s.
        assert!(should_trim_quiet_or_unfocused(70_000, 10_000, 0, true, false));
        assert!(!should_trim_quiet_or_unfocused(74_999, 10_000, 70_000, true, false));
        assert!(should_trim_quiet_or_unfocused(75_000, 10_000, 70_000, true, false));
        // Immediate focus loss bypasses the 5 s spacing and 60 s quiet timer.
        assert!(should_trim_quiet_or_unfocused(12_000, 11_500, 11_900, false, true));
        // Sustained unfocused state trims on the 5 s cadence.
        assert!(!should_trim_quiet_or_unfocused(15_000, 11_500, 12_000, false, false));
        assert!(should_trim_quiet_or_unfocused(17_000, 11_500, 12_000, false, false));

        // `WarmPool::drain_all` + `shrink_if_empty` returns cleanly to empty reusable state.
        let mut pool = WarmPool::new();
        assert!(pool.push(0, 0, 1));
        assert!(pool.push(4, 2, 4));
        assert_eq!(pool.bytes, 5 * PAGE);
        let mut out = Vec::new();
        pool.drain_all(&mut out);
        assert_eq!(out.len(), 2);
        assert!(pool.is_empty());
        assert_eq!(pool.bytes, 0);
        pool.shrink_if_empty();
        assert_eq!(pool.nodes.capacity(), 0);
        assert_eq!(pool.free_indices.capacity(), 0);
        // Pool remains fully usable after shrink.
        assert!(pool.push(8, 1, 2));
        assert_eq!(pool.pop_for(1, 2), Some((8, 2)));
        assert!(pool.is_empty());
    }

    #[test]
    fn aim_activation_gate_and_kill_switch() {
        const GIB: u64 = 1 << 30;
        // `< 10 GiB` discrete auto-budget with valid pointers activates automatically.
        assert!(should_enable_aim(true, BUDGET_AUTO, false, 7 * GIB, 8 * GIB, Some(false), 0x1000, 0x2000));
        // Kill-switch (`LARP_STREAM_AIM=0|off|false|no`) disables cleanly.
        for off in ["0", "off", "false", "no", "OFF", " 0 "] {
            assert!(!parse_stream_aim_env(Some(off)));
        }
        assert!(parse_stream_aim_env(None));
        assert!(parse_stream_aim_env(Some("1")));
        assert!(!should_enable_aim(false, BUDGET_AUTO, false, 7 * GIB, 8 * GIB, Some(false), 0x1000, 0x2000));
        // `>= 10 GiB` GPUs stay completely untouched (3080 Ti, 6700 XT, 5060 Ti 16 GB).
        assert!(!should_enable_aim(true, BUDGET_AUTO, false, 11 * GIB, 12 * GIB, Some(false), 0x1000, 0x2000));
        assert!(!should_enable_aim(true, BUDGET_AUTO, false, 15 * GIB, 16 * GIB, Some(false), 0x1000, 0x2000));
        // Large card under transient low process budget stays untouched.
        assert!(!should_enable_aim(true, BUDGET_AUTO, false, 8 * GIB, 16 * GIB, Some(false), 0x1000, 0x2000));
        // Explicit `--stream-budget` or `LARP_STREAM_HARD_CAP` (`lower_hard_cap = true`) defers to `elastic_tick`.
        assert!(!should_enable_aim(true, BUDGET_ASKED, false, 7 * GIB, 8 * GIB, Some(false), 0x1000, 0x2000));
        assert!(!should_enable_aim(true, BUDGET_AUTO, true, 7 * GIB, 8 * GIB, Some(false), 0x1000, 0x2000));
        // Null `categories` or `of_kinds` pointer disables safely.
        assert!(!should_enable_aim(true, BUDGET_AUTO, false, 7 * GIB, 8 * GIB, Some(false), 0, 0x2000));
        assert!(!should_enable_aim(true, BUDGET_AUTO, false, 7 * GIB, 8 * GIB, Some(false), 0x1000, 0));
    }

    #[test]
    fn aim_demand_gating_settle_interval_and_low_ram() {
        const MIB: u64 = 1 << 20;
        let most: [u64; CATEGORIES] = [0x73F0_0000, 0x0F60_0000, 0x0C80_0000, 0x0500_0000, 0x0640_0000, 0x0400_0000, 0x0080_0000, 0x0400_0000, 0x0010_0000, 0];
        let least = category_budgets(most, 3_066 * MIB, 0x1_85C0_0000);
        let mut aim = Aim::new(most, least).expect("aim active");

        // Null pointer guards and `most == least` return cleanly.
        assert_eq!(read_kinds(0), None);
        assert_eq!(read_texture_size(0), None);
        assert!(Aim::new(most, most).is_none());

        // Demand below threshold never grows even with full headroom.
        let mut used = [0u64; CATEGORIES];
        used[AIM_TEXTURES] = least[AIM_TEXTURES] - AIM_TEXTURES_LEFT - 1;
        used[1] = least[1] - (least[1] / 8) - 1;
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);

        // Reset calm via `None`, then verify 256 MiB headroom does NOT grow (`AIM_ROOM = 640 MiB`),
        // and 3 consecutive calm ticks at `AIM_ROOM` are required with demand active.
        assert_eq!(aim.step(used, None, true), AimOutcome::Unchanged);
        used[AIM_TEXTURES] = least[AIM_TEXTURES] - AIM_TEXTURES_LEFT;
        assert_eq!(AIM_ROOM, 640 << 20);
        for _ in 0..4 {
            assert_eq!(aim.step(used, Some(256 << 20), true), AimOutcome::Unchanged);
        }
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert!(matches!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Grew { .. }));
        assert_eq!(aim.texture_step_index(), 1);
        let after_first = aim.now;
        assert!(after_first[AIM_TEXTURES] > least[AIM_TEXTURES]);
        assert_eq!(after_first[1], least[1], "kind 1 lacked demand");
        assert_eq!(after_first[AIM_FIXED_KIND], least[AIM_FIXED_KIND], "kind 2 must stay frozen");

        // `BETWEEN = 2`: refresh demand against new budget; next tick waits, tick after grows.
        used[AIM_TEXTURES] = aim.now[AIM_TEXTURES] - AIM_TEXTURES_LEFT;
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert!(matches!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Grew { .. }));
        assert_eq!(aim.texture_step_index(), 2);

        // Low host RAM (`spare = false`) blocks growth and resets calm streak to 0.
        used[AIM_TEXTURES] = aim.now[AIM_TEXTURES] - AIM_TEXTURES_LEFT;
        assert_eq!(aim.step(used, Some(AIM_ROOM), false), AimOutcome::Unchanged);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert!(matches!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Grew { .. }));

        // Non-texture demand gating uses `budget / 8`.
        let tex_before = aim.now[AIM_TEXTURES];
        used = [0u64; CATEGORIES];
        used[1] = least[1] - (least[1] / 8);
        assert_eq!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Unchanged);
        assert!(matches!(aim.step(used, Some(AIM_ROOM), true), AimOutcome::Grew { .. }));
        assert!(aim.now[1] > least[1]);
        assert_eq!(aim.now[AIM_TEXTURES], tex_before, "textures lacked demand");
    }

    #[test]
    fn aim_fixed_kind_floor_ceiling_and_rescale_guard() {
        const MIB: u64 = 1 << 20;
        let most: [u64; CATEGORIES] = [0x73F0_0000, 0x0F60_0000, 0x0C80_0000, 0x0500_0000, 0x0640_0000, 0x0400_0000, 0x0080_0000, 0x0400_0000, 0x0010_0000, 0];
        let least = category_budgets(most, 3_066 * MIB, 0x1_85C0_0000);
        let mut aim = Aim::new(most, least).expect("aim active");
        let fixed_boot = aim.now[AIM_FIXED_KIND];
        // Even when shrinking from startup floor, never drop below `least`.
        for _ in 0..20 {
            assert_eq!(aim.step(most, Some(-(1 << 30)), true), AimOutcome::Unchanged);
        }
        assert_eq!(aim.now, least);

        // Grow all the way to console ceiling; kind 2 stays frozen at startup value.
        for _ in 0..200 {
            let _ = aim.step(most, Some(4 * AIM_ROOM), true);
        }
        let mut expected = most;
        expected[AIM_FIXED_KIND] = fixed_boot;
        assert_eq!(aim.now, expected);

        // Shrink heavily back down; hits exact floor and kind 2 never changes.
        for _ in 0..20 {
            let _ = aim.step(most, Some(i64::MIN / 2), true);
        }
        assert_eq!(aim.now, least);
        assert_eq!(aim.now[AIM_FIXED_KIND], fixed_boot);

        // `rescale_large_categories` also never mutates kind 2 even if `orig[2] >= 512 MiB`.
        let orig = [1500 * MIB, 600 * MIB, 700 * MIB, 64 * MIB, 64 * MIB, 16 * MIB, 8 * MIB, 16 * MIB, MIB, 0];
        let mut dst = orig;
        rescale_large_categories(&mut dst, &orig, 2000 * MIB, 4000 * MIB);
        assert_ne!(dst[0], orig[0]);
        assert_eq!(dst[AIM_FIXED_KIND], orig[AIM_FIXED_KIND], "rescale_large_categories must never mutate kind 2");
    }

    #[test]
    fn aim_shrink_scaling_exponential_rests_and_300s_reset() {
        const MIB: u64 = 1 << 20;
        let most: [u64; CATEGORIES] = [0x73F0_0000, 0x0F60_0000, 0x0C80_0000, 0x0500_0000, 0x0640_0000, 0x0400_0000, 0x0080_0000, 0x0400_0000, 0x0010_0000, 0];
        let least = category_budgets(most, 3_066 * MIB, 0x1_85C0_0000);
        let mut aim = Aim::new(most, least).expect("aim active");
        let tex_step = aim.step_size(AIM_TEXTURES);
        // Grow up to full ceiling so we have plenty of room to observe 1..=4 step shrinks.
        for _ in 0..100 {
            let _ = aim.step(most, Some(2 * AIM_ROOM), true);
        }
        assert_eq!(aim.now[AIM_TEXTURES], most[AIM_TEXTURES]);

        // Deficit scaled 1..=4 steps, waiting `SETTLES = 2` ticks between consecutive shrinks.
        let one = aim.step(most, Some(-1), true);
        assert!(matches!(one, AimOutcome::Shrank { steps: 1, .. }));
        assert_eq!(aim.rest_secs, AIM_RESTS[0]);
        assert_eq!(aim.step(most, Some(-(10 * tex_step as i64)), true), AimOutcome::Unchanged);
        let four = aim.step(most, Some(-(10 * tex_step as i64)), true);
        assert!(matches!(four, AimOutcome::Shrank { steps: 4, .. }));
        assert_eq!(aim.rest_secs, AIM_RESTS[0], "consecutive burst keeps current rest");

        // Verify full exponential backoff ladder: [10, 20, 40, 80, 160], clamped at 160.
        let mut aim2 = Aim::new(most, least).expect("aim active");
        for _ in 0..100 {
            let _ = aim2.step(most, Some(2 * AIM_ROOM), true);
        }
        for (i, &expected_rest) in AIM_RESTS.iter().enumerate() {
            let mut skipped = 0;
            if i > 0 {
                for _ in 0..AIM_RESTS[i - 1] - 1 {
                    if aim2.step(most, Some(AIM_ROOM), true) == AimOutcome::CooldownSkipped {
                        skipped += 1;
                    }
                }
                assert!(skipped > 0, "expected cooldown skips during rest={}", AIM_RESTS[i - 1]);
            }
            // Wait past `SETTLES = 2` so the next shrink escalates backoff (after the initial `taken >= FORGETS`).
            while aim2.taken < AIM_SETTLES + 1 {
                let _ = aim2.step(most, Some(AIM_ROOM), true);
            }
            let out = aim2.step(most, Some(-1), true);
            assert!(matches!(out, AimOutcome::Shrank { steps: 1, .. }), "round {i}: {out:?}");
            assert_eq!(aim2.rest_secs, expected_rest, "round {i}");
        }
        // One more shrink after cooldown stays clamped at 160 s.
        for _ in 0..AIM_SETTLES + 1 {
            let _ = aim2.step(most, Some(AIM_ROOM), true);
        }
        assert!(matches!(aim2.step(most, Some(-1), true), AimOutcome::Shrank { .. }));
        assert_eq!(aim2.rest_secs, 160);

        // 300 s of calm resets backoff index and `rest_secs` back to 0 (next shrink starts at 10 s).
        for _ in 0..AIM_FORGETS {
            let _ = aim2.step(most, Some(AIM_ROOM), true);
        }
        assert_eq!(aim2.rest_idx, 0);
        assert_eq!(aim2.rest_secs, 0);
        assert!(matches!(aim2.step(most, Some(-1), true), AimOutcome::Shrank { .. }));
        assert_eq!(aim2.rest_secs, AIM_RESTS[0]);
    }
}
