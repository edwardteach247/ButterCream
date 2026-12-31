//! Ray-tracing tuning — Ultra RT 2.0 (sov87, after github.com/sov87/larp-rt-ultra; succeeds
//! PR #248): every part off by default until verified here.
//!
//! - **Ultra (Q3) full-res safety & clean reflections** (`LARP_RT_Q3_NAN_GUARD=1`, or implied by
//!   `LARP_GI_ULTRA_PROBES`):
//!   - Guards all five degenerate `[1, 1, 1, 1]` vectors in entry 3 of the title's 4-tier RT
//!     quality table (`+0x60/+0x70` -> `[1, 2, 1, 1]`; `+0x80..+0xA0` -> High's `[0, 0.25, 0, 0]`)
//!     and their live copies so `1 / (e1 - e0)` never divides by zero.
//!   - Syncs `sr_upscale_mode` (`byte_146B4DF58`: `0` when active GI == 3, `1` when <= 2) so Q3
//!     runs the engine's native full-res direct SR path instead of feeding full-res buffers into
//!     the half-res 2x upscaler (root cause of Q3's 8x8 neon blue/purple dot grid).
//!   - Arms Q3-gated indirect dispatch splitting (`larp_gpu::set_q3_indirect_split`) only while
//!     active GI == 3 so Q0-Q2 pays zero extra indirect clamps or GPU barriers.
//!   - Clears aliased Q3 tile buffer/view pointers (`E640 == E680`, `E660 == E6A0`) before
//!     `sr_destroy` frees them, preventing double-free crashes on reset/exit without breaking
//!     `CS_Tiling_Generate_Opaque`.
//! - **Decoupled Q3 ScreenProbes density** (`LARP_GI_ULTRA_PROBES=32|16|8`, off by default):
//!   decouples Q3's 8 px ScreenProbes (`16x` probe tiles vs High's 32 px; ~21 base fps on RTX 5090
//!   at 4K DLSS Balanced) from Q3's Full-Res reflections, resetting the sticky `rtgi_probe_clamp`
//!   (`0x6B4_DC88`) before re-init.
//! - **GI High+** (`gi_high_plus`, `LARP_GI_HIGH_PLUS`): two of Ultra's clean upgrades written into
//!   High's row (SSR steps 24 -> 32, radiance cache atlas 16 -> 32), preserving High's half-res
//!   reflections and stock roughness cutoff `[0.5, 0.75, 0.5, 0.5]` (v1.0's roughness override
//!   triggered bright 16x16 squares on glossy surfaces in High's half-res SR upscaler).
//! - **RT denoiser clarity** (`rt_clarity`, `LARP_RT_CLARITY`): `off`, `crisp` (recommended for
//!   both DLSS-SR and DLSS-RR: 2-pass spatial pre-filter, shorter reflection/GI history, 1.5x
//!   trace distance, balanced `1x12` RTGI probe budget, stock local shadow blends), `rr_passthrough`
//!   (experimental raw 1-spp SR denoiser bypass, without v1.0's 9x `3x24` RTGI ray spike; on the
//!   breaking list: off unless `LARP_DEV=1`, as its raw noise grains and smears under DLSS-RR).
//!   Live, and put back at each frame's `sr_frame_update` where a timecycle tick put the build's
//!   own value back (the frame never waits: it skips a frame while larp's own writer holds the
//!   lock; each value one aligned atomic access, so none is torn).
//!
//! Every address is checked before anything is written there: the static table values must be the
//! build's own at the title's first SR reset, and the three values that reset writes must be ones
//! it writes. A group whose values differ is left alone, with a warning naming the address. Later
//! writes check again: the Ultra vectors and their live copies are written only over the exact
//! `[1, 1, 1, 1]`, the upscale switch only from `0`/`1` with the GI tier one of the title's four,
//! a frame's clarity value only over the build's own, a tile pointer only where it equals its
//! pair's. PR #282 by sov87 (RicerBoy/DropItLikeItsHot), reviewed and changed here.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, TryLockError};

use larp_game::hooks::RtClarity;

/// Proven finite replacements for Ultra's degenerate `[1, 1, 1, 1]` table vectors.
const Q3_SAFE_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const Q3_SAFE_REMAP_Q2: [f32; 4] = [0.0, 0.25, 0.0, 0.0];
const Q3_STOCK_VEC: [f32; 4] = [1.0; 4];

/// The build's own values (1.0.2.1), verified from the title image's `.data`.
const STOCK_Q2_SSR_STEPS: i32 = 24;
const STOCK_Q2_ATLAS_DIM: i32 = 16;
const STOCK_Q3_PROBE_SPACING: i32 = 8;
const STOCK_Q3_PROBE_MULT: i32 = 1;
const STOCK_Q3_PROBE_SCALE: f32 = 4.0;
const STOCK_RTGI_PROBE_CLAMP: i32 = 32;
const STOCK_SR_UPSCALE_MODE: u8 = 1;
const STOCK_SR_MIN_ALPHA2: [f32; 2] = [0.025, 0.05];
const STOCK_SR_MIN_BLEND_ALPHA: f32 = 0.05;
const STOCK_SR_TEMPORAL_RAMP: f32 = 8.0;
const STOCK_SR_TRACE_DIST4: [f32; 4] = [75.0, 150.0, 75.0, 75.0];
const STOCK_RTGI_SCREEN_WEIGHT: f32 = 8.0;
const STOCK_RTGI_SCREEN_HYST: f32 = 0.995;
const STOCK_RTGI_HYST: [f32; 3] = [0.995, 0.95, 0.95];
const STOCK_RTGI_ITERS: i32 = 1;
const STOCK_RTGI_BATCH: u32 = 8;

/// The clarity mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    Crisp = 1,
    RrPassthrough = 2,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Crisp,
            2 => Self::RrPassthrough,
            _ => Self::Off,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Crisp => "crisp",
            Self::RrPassthrough => "rr_passthrough",
        }
    }
}

/// Optional decoupled RTGI ScreenProbes spacing for GI Ultra (Q3), independent of Full-Res SR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Q3Probes {
    /// Leave Q3's stock `(8, 1, 4.0)` untouched.
    Stock = 0,
    /// `32px` `(32, 4, 2.0)`: Full-Res Q3 reflections at High's RTGI ScreenProbes cost.
    Fast32px = 1,
    /// `16px` `(16, 2, 2.0)`: 4x denser RTGI than High, 4x fewer probe tiles than native 8 px Q3.
    Ultra16px = 2,
    /// `8px` `(8, 1, 4.0)`: Native Q3 ScreenProbes (16x probe tiles vs High; very heavy GPU load).
    Native8px = 3,
}

impl Q3Probes {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Fast32px,
            2 => Self::Ultra16px,
            3 => Self::Native8px,
            _ => Self::Stock,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "off" | "stock" => Some(Self::Stock),
            "32" | "32px" | "fast" => Some(Self::Fast32px),
            "16" | "16px" | "ultra" => Some(Self::Ultra16px),
            "8" | "8px" | "native" => Some(Self::Native8px),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Fast32px => "32px",
            Self::Ultra16px => "16px",
            Self::Native8px => "8px",
        }
    }

    pub const fn params(self) -> Option<(i32, i32, f32)> {
        match self {
            Self::Stock => None,
            Self::Fast32px => Some((32, 4, 2.0)),
            Self::Ultra16px => Some((16, 2, 2.0)),
            Self::Native8px => Some((8, 1, 4.0)),
        }
    }
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static HIGH_PLUS: AtomicBool = AtomicBool::new(false);
static NAN_GUARD: AtomicBool = AtomicBool::new(false);
static Q3_PROBES: AtomicU8 = AtomicU8::new(Q3Probes::Stock as u8);
static PROBE_CLAMP_RESETS: AtomicU64 = AtomicU64::new(0);

/// Number of times `rtgi_probe_clamp` (`0x6B4_DC88`) was unconditionally reset back to `32`.
pub fn probe_clamp_resets() -> u64 {
    PROBE_CLAMP_RESETS.load(Ordering::Relaxed)
}

/// The image and table, and which groups [`Installed::check`] verified, for [`before_sr_destroy`]
/// (which takes no lock: it touches only the tile pointer arrays, which nothing else of larp's
/// writes).
static FRAME_BASE: AtomicUsize = AtomicUsize::new(0);
static FRAME_TABLE: AtomicPtr<RtClarity> = AtomicPtr::new(std::ptr::null_mut());
static CHECKED_BITS: AtomicU8 = AtomicU8::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);

const BIT_Q3: u8 = 1 << 0;
const BIT_Q2: u8 = 1 << 1;
const BIT_CLARITY: u8 = 1 << 2;
const BIT_Q3_PROBES: u8 = 1 << 3;

/// What the title's three reset-written values were after its last SR reset.
#[derive(Clone, Copy)]
struct ResetStock {
    denoiser: u8,
    temp_cap: [i32; 2],
    spatial_steps: i32,
}

/// Which groups of addresses held what was expected (checked at the first SR reset).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Checked {
    q3: bool,
    q3_probes: bool,
    q2: bool,
    clarity: bool,
}

impl Checked {
    fn bits(self) -> u8 {
        (if self.q3 { BIT_Q3 } else { 0 })
            | (if self.q2 { BIT_Q2 } else { 0 })
            | (if self.clarity { BIT_CLARITY } else { 0 })
            | (if self.q3_probes { BIT_Q3_PROBES } else { 0 })
    }
}

struct Installed {
    base: usize,
    table: &'static RtClarity,
    checked: Option<Checked>,
    /// After the last SR reset, if its values were ones it writes.
    reset: Option<ResetStock>,
    /// What is applied now (so Off and High+ off restore only what was changed).
    clarity_applied: Mode,
    high_plus_applied: bool,
    said_reset_odd: bool,
    /// Times [`on_sr_frame_update`] put a clarity value back after the title wrote its own (F10).
    reapplied: u64,
    said_frame_odd: bool,
    said_tier_odd: bool,
    /// We wrote the last observed `1 -> 0` transition on `sr_upscale_mode` (`37-legend 2913e33`).
    q3_upscale_forced: bool,
    /// The GI tier the upscale switch was last logged for.
    upscale_logged: Option<i32>,
}

static INSTALLED: Mutex<Option<Installed>> = Mutex::new(None);

fn installed() -> std::sync::MutexGuard<'static, Option<Installed>> {
    INSTALLED.lock().unwrap_or_else(|e| e.into_inner())
}

/// What `rr_passthrough` breaks (PR #282's own finding): why it runs only in a developer's run.
const RR_PASSTHROUGH_BREAKS: &str = "reflections: the game's reflection denoiser off feeds raw one-sample noise into \
     DLSS Ray Reconstruction and frame generation (grain, smearing in motion; PR #282)";

/// The clarity mode asked (settings, F10, `LARP_RT_CLARITY`); applied at once where verified.
/// `rr_passthrough` is held at off unless `LARP_DEV=1` (README, Safe settings).
pub fn set(mode: Mode) {
    let mode = if mode == Mode::RrPassthrough && larp_core::sense::refuse("rt_clarity", "rr_passthrough", RR_PASSTHROUGH_BREAKS, "off") {
        Mode::Off
    } else {
        mode
    };
    MODE.store(mode as u8, Ordering::Release);
    if let Some(inst) = installed().as_mut() {
        // SAFETY: the image `inst` was installed for.
        unsafe { inst.apply_clarity() };
    }
}

/// GI High+ asked (settings, `LARP_GI_HIGH_PLUS`): written into High's row now, read by the title
/// at its next SR reset.
pub fn set_high_plus(on: bool) {
    HIGH_PLUS.store(on, Ordering::Release);
    if let Some(inst) = installed().as_mut() {
        // SAFETY: as above.
        unsafe { inst.apply_high_plus() };
    }
}

pub fn mode() -> Mode {
    Mode::from_u8(MODE.load(Ordering::Acquire))
}

pub fn q3_probes() -> Q3Probes {
    Q3Probes::from_u8(Q3_PROBES.load(Ordering::Acquire))
}

/// Whether Q3 full-res safety guards (`LARP_RT_Q3_NAN_GUARD=1` or `LARP_GI_ULTRA_PROBES`) are asked.
pub fn q3_guard_asked() -> bool {
    NAN_GUARD.load(Ordering::Acquire)
}

/// Disables the Q3 guard (e.g. if `sr_destroy` could not be hooked, so Q3 never runs without its
/// double-free guard).
pub fn disable_q3_guard() {
    NAN_GUARD.store(false, Ordering::Release);
    Q3_PROBES.store(Q3Probes::Stock as u8, Ordering::Release);
    larp_gpu::set_q3_indirect_split(false);
}

/// Whether anything of this module is asked for: the hooks are placed only then.
pub fn asked() -> bool {
    mode() != Mode::Off || HIGH_PLUS.load(Ordering::Acquire) || NAN_GUARD.load(Ordering::Acquire)
}

fn env_switch_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

/// `LARP_RT_Q3_NAN_GUARD=1`, `LARP_GI_ULTRA_PROBES=32|16|8`, `LARP_RT_CLARITY=crisp|rr_passthrough`,
/// and `LARP_GI_HIGH_PLUS=1`, read once at the start.
pub fn read_env() {
    if let Ok(raw) = std::env::var("LARP_RT_CLARITY") {
        let m = match raw.trim().to_ascii_lowercase().as_str() {
            "crisp" | "1" => Some(Mode::Crisp),
            "rr_passthrough" | "2" => Some(Mode::RrPassthrough),
            "" | "0" | "off" => Some(Mode::Off),
            _ => None,
        };
        if let Some(mode) = m {
            set(mode);
        } else {
            tracing::warn!(
                value = raw.trim(),
                "rt tuning: unknown LARP_RT_CLARITY (expected off, crisp, or rr_passthrough)"
            );
        }
    }
    if env_switch_on("LARP_GI_HIGH_PLUS") {
        set_high_plus(true);
    }
    let (nan_guard, probes) = env_asks(
        env_switch_on("LARP_RT_Q3_NAN_GUARD"),
        std::env::var("LARP_GI_ULTRA_PROBES").ok(),
    );
    Q3_PROBES.store(probes as u8, Ordering::Release);
    NAN_GUARD.store(nan_guard, Ordering::Release);
}

/// The Q3 guard and probes asked by `LARP_RT_Q3_NAN_GUARD` (read as a switch) and
/// `LARP_GI_ULTRA_PROBES` (its text, if set).
fn env_asks(mut nan_guard: bool, probes: Option<String>) -> (bool, Q3Probes) {
    let probes = match probes {
        Some(raw) => match Q3Probes::parse(&raw) {
            Some(p) => p,
            None => {
                tracing::warn!(
                    value = raw.trim(),
                    "rt tuning: unknown LARP_GI_ULTRA_PROBES (expected 32, 16, 8, or off); leaving Q3 probes stock"
                );
                Q3Probes::Stock
            }
        },
        None => Q3Probes::Stock,
    };
    if probes != Q3Probes::Stock {
        // Decoupled Q3 probes imply the full Q3 guard suite (QNaN, DF58=0, SR_Destroy, OVER_Q3).
        nan_guard = true;
    }
    (nan_guard, probes)
}

/// A line for the F10 menu.
pub fn status() -> String {
    let guard = installed();
    let Some(inst) = guard.as_ref() else {
        return if asked() {
            "Not active: no hook for this build, or its bytes were not the expected ones (see the log).".to_owned()
        } else {
            "Off. The hooks are placed at the start only when something here is asked: restart after choosing.".to_owned()
        };
    };
    match inst.checked {
        None => "Hooked; checked at the title's first reflection reset.".to_owned(),
        Some(c) => format!(
            "Clarity {} ({}; put back {} times after the game's own), GI High+ {} ({}), Q3 guard {} ({}, probes {}).",
            inst.clarity_applied.label(),
            if c.clarity { "verified" } else { "refused: values not the build's" },
            inst.reapplied,
            if inst.high_plus_applied { "on" } else { "off" },
            if c.q2 { "verified" } else { "refused" },
            if NAN_GUARD.load(Ordering::Acquire) { "on" } else { "off" },
            if c.q3 { "verified" } else { "refused" },
            if q3_probes() == Q3Probes::Stock {
                "stock"
            } else if c.q3_probes {
                q3_probes().label()
            } else {
                "refused"
            },
        ) + &format!(" (clamp_resets={})", probe_clamp_resets()),
    }
}

/// Registers the image and its table once `sr_init_reset` is hooked. Nothing is read or written
/// until the title's first SR reset (its statics are set by then).
///
/// # Safety
/// `base` is the mapped title image `table` is for.
pub unsafe fn hooked(base: usize, table: &'static RtClarity) {
    CHECKED_BITS.store(0, Ordering::Release);
    FRAME_TABLE.store(std::ptr::from_ref(table).cast_mut(), Ordering::Release);
    FRAME_BASE.store(base, Ordering::Release);
    *installed() = Some(Installed {
        base,
        table,
        checked: None,
        reset: None,
        clarity_applied: Mode::Off,
        high_plus_applied: false,
        said_reset_odd: false,
        reapplied: 0,
        said_frame_odd: false,
        said_tier_odd: false,
        q3_upscale_forced: false,
        upscale_logged: None,
    });
    HOOKED.store(true, Ordering::Release);
}

/// Before the title's `sr_init_reset`: the first time, the addresses are checked; then the Ultra
/// row's guard, decoupled Q3 probes, and High+ are written before the title reads the table.
pub fn before_sr_reset() {
    if !HOOKED.load(Ordering::Acquire) {
        return;
    }
    if let Some(inst) = installed().as_mut() {
        // SAFETY: the image `inst` was installed for, on the title's reset.
        unsafe {
            if inst.checked.is_none() {
                inst.check();
            }
            inst.guard_q3();
            inst.apply_q3_probes();
            inst.apply_high_plus();
        }
    }
}

/// After the title's `sr_init_reset`: its reset-written values are taken as the stock ones (if
/// they are values it writes), the live copies and full-res direct SR switch are updated, and the
/// clarity mode is applied again.
pub fn after_sr_reset() {
    if !HOOKED.load(Ordering::Acquire) {
        return;
    }
    if let Some(inst) = installed().as_mut() {
        // SAFETY: as above.
        unsafe {
            let t = inst.table;
            let r = ResetStock {
                denoiser: inst.get::<u8>(t.sr_denoiser_enable),
                temp_cap: [inst.get::<i32>(t.sr_temp_cap[0]), inst.get::<i32>(t.sr_temp_cap[1])],
                spatial_steps: inst.get::<i32>(t.sr_spatial_steps),
            };
            if reset_values_known(r.denoiser, r.temp_cap, r.spatial_steps) {
                inst.reset = Some(r);
            } else {
                inst.reset = None;
                if !inst.said_reset_odd {
                    inst.said_reset_odd = true;
                    tracing::warn!(
                        denoiser = r.denoiser,
                        temp_cap = ?r.temp_cap,
                        spatial_steps = r.spatial_steps,
                        "rt tuning: the reflection reset's values at title+{:#x}/{:#x}/{:#x}/{:#x} are not ones it writes; \
                         they are left alone",
                        t.sr_denoiser_enable,
                        t.sr_temp_cap[0],
                        t.sr_temp_cap[1],
                        t.sr_spatial_steps
                    );
                }
            }
            inst.guard_live();
            inst.sync_q3_direct_mode();
            // The reset wrote its own values: what was applied of them is gone.
            let applied = inst.clarity_applied;
            inst.apply_clarity_from(applied, true);
        }
    }
}

/// At the entry of `sr_frame_update` (title+0x22AEE0, PR #282; once a frame on the render thread):
/// the clarity values and the Q3 upscale switch put back where the title's timecycle tick
/// (`sub_1415EB440`) put its own back.
///
/// Never waits: when larp's own writer holds the lock (F10's [`set`], the SR reset hooks,
/// [`status`]), this frame is skipped and the next one does it, so a mode change and this can
/// never interleave (the PR's lock-free form could write a stale mode's values after F10 put the
/// game's back). Against the title's writers each value is one aligned 32-bit (or 8-bit) atomic
/// access, so no value is torn; a value is put back only where it holds the build's own value
/// (what the timecycle restores), anything else is left alone with a warning.
pub fn on_sr_frame_update() {
    let mut guard = match INSTALLED.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return,
    };
    let Some(inst) = guard.as_mut() else { return };
    if inst.checked.is_none() {
        return;
    }
    // SAFETY: the image `inst` was installed for; verified groups only (each method checks).
    unsafe {
        inst.sync_q3_direct_mode();
        inst.reapply_clarity();
    }
}

/// At the entry of `sr_destroy` (title+0x358D170, PR #282): clears aliased Q3 tile buffer and view
/// pointers (`E640[i] == E680[i]`, `E660[i] == E6A0[i]`) before the title frees both arrays, so
/// GI Ultra does not free one twice on a frame reset or at exit. Only with the Q3 guard asked and
/// its group verified; a pointer is cleared only where it is the same non-null pointer as its
/// pair's (a free of it twice). No lock: nothing else of larp's writes these arrays.
pub fn before_sr_destroy() {
    if !NAN_GUARD.load(Ordering::Acquire) || CHECKED_BITS.load(Ordering::Acquire) & BIT_Q3 == 0 {
        return;
    }
    let base = FRAME_BASE.load(Ordering::Acquire);
    let table = FRAME_TABLE.load(Ordering::Acquire);
    if base == 0 || table.is_null() {
        return;
    }
    // SAFETY: `base` and `table` belong to the live title image; called on the title's own
    // `sr_destroy` thread right before it releases the two pointer arrays.
    unsafe {
        clear_aliased_tile_ptrs(base, &*table);
    }
}

/// Clears `A[i]` wherever `A[i] != 0 && A[i] == B[i]` for both tile buffers and tile views.
unsafe fn clear_aliased_tile_ptrs(base: usize, t: &RtClarity) {
    // SAFETY: caller guarantees `base` is the image `t` describes.
    unsafe {
        let buf_a = (base + t.sr_tile_buf_a) as *mut u64;
        let view_a = (base + t.sr_tile_view_a) as *mut u64;
        let buf_b = (base + t.sr_tile_buf_b) as *const u64;
        let view_b = (base + t.sr_tile_view_b) as *const u64;
        let mut cleared = 0;
        for i in 0..3 {
            let a = buf_a.add(i).read_unaligned();
            if a != 0 && a == buf_b.add(i).read_unaligned() {
                buf_a.add(i).write_unaligned(0);
                cleared += 1;
            }
            let va = view_a.add(i).read_unaligned();
            if va != 0 && va == view_b.add(i).read_unaligned() {
                view_a.add(i).write_unaligned(0);
                cleared += 1;
            }
        }
        if cleared > 0 {
            tracing::info!("rt tuning: {cleared} aliased reflection tile pointers cleared before sr_destroy (Q3 double-free guard)");
        }
    }
}

/// Whether the reflection reset's three values are ones the title writes (denoiser on; sample
/// caps 2 at Low to High, 16 at Ultra; spatial steps 4 at Low to High, 16 at Ultra).
fn reset_values_known(denoiser: u8, temp_cap: [i32; 2], spatial_steps: i32) -> bool {
    denoiser == 1 && temp_cap[0] == temp_cap[1] && matches!(temp_cap[0], 2 | 16) && matches!(spatial_steps, 4 | 16)
}

/// `[e0, e1, ..]` would divide by zero in `1 / (e1 - e0)` (the guards write only over the exact
/// `[1, 1, 1, 1]`; this says their replacements are not degenerate).
#[cfg(test)]
fn is_degenerate_remap(v: [f32; 4]) -> bool {
    (v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5
}

/// The clarity mode's v2.0 values: SR min alpha pair, denoiser, sample caps, min blend alpha,
/// temporal ramp, trace distances, spatial steps, ScreenProbes weight and hysteresis, radiance
/// cache hysteresis, RTGI iterations and batch. Local shadow blends are left stock.
struct Values {
    min_alpha2: [f32; 2],
    denoiser: u8,
    temp_cap: i32,
    min_blend_alpha: f32,
    temporal_ramp: f32,
    trace_dist4: [f32; 4],
    spatial_steps: i32,
    screen_weight: f32,
    screen_hyst: f32,
    hyst: [f32; 3],
    iters: i32,
    batch: u32,
}

fn values(mode: Mode) -> Option<Values> {
    match mode {
        Mode::Off => None,
        // Recommended for both DLSS-SR and DLSS-RR: keeps a light 2-pass spatial pre-filter so
        // the pre-RR HDR composite does not feed raw 1-spp noise into RR/FG, and keeps RTGI at
        // 1x12 (1.5x stock 1x8) rather than v1.0's 4x (2x16) ray spike.
        Mode::Crisp => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 2.0).clamp(0.005, 0.50)),
            denoiser: 1,
            temp_cap: 2,
            min_blend_alpha: 0.15,
            temporal_ramp: 3.0,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 1.5).clamp(50.0, 600.0)),
            spatial_steps: 2,
            screen_weight: 5.0,
            screen_hyst: 0.94,
            hyst: [0.94, 0.90, 0.90],
            iters: 1,
            batch: 12,
        }),
        // Experimental raw 1-spp SR denoiser bypass: removes v1.0's 9x (3x24) RTGI ray spike and
        // 2.5x trace-distance blowup while still letting testers A/B denoiser=0.
        Mode::RrPassthrough => Some(Values {
            min_alpha2: STOCK_SR_MIN_ALPHA2.map(|v| (v * 4.0).clamp(0.005, 0.50)),
            denoiser: 0,
            temp_cap: 1,
            min_blend_alpha: 0.30,
            temporal_ramp: 1.5,
            trace_dist4: STOCK_SR_TRACE_DIST4.map(|v| (v * 1.5).clamp(50.0, 600.0)),
            spatial_steps: 0,
            screen_weight: 5.0,
            screen_hyst: 0.94,
            hyst: [0.94, 0.90, 0.90],
            iters: 1,
            batch: 12,
        }),
    }
}

impl Installed {
    /// # Safety
    /// `rva` names a value of `T` in the image's data.
    unsafe fn get<T: Copy>(&self, rva: usize) -> T {
        unsafe { ((self.base + rva) as *const T).read_unaligned() }
    }

    /// # Safety
    /// As [`Installed::get`], writable.
    unsafe fn put<T>(&self, rva: usize, v: T) {
        unsafe { ((self.base + rva) as *mut T).write_unaligned(v) }
    }

    /// The aligned 32-bit word at `rva`, as one atomic access (never torn by the title's threads);
    /// `None` where it is not aligned.
    ///
    /// # Safety
    /// As [`Installed::get`], writable.
    unsafe fn word(&self, rva: usize) -> Option<&'static AtomicU32> {
        let at = self.base + rva;
        // SAFETY: the caller's; aligned for `AtomicU32`.
        at.is_multiple_of(4).then(|| unsafe { AtomicU32::from_ptr(at as *mut u32) })
    }

    /// Checks each group's addresses against the build's own values; logs what differs.
    unsafe fn check(&mut self) {
        let t = self.table;
        let mut odd: Vec<String> = Vec::new();
        let mut same = |what: &str, rva: usize, ok: bool| {
            if !ok {
                odd.push(format!("{what} at title+{rva:#x}"));
            }
            ok
        };
        // SAFETY: the table's addresses in the image's data.
        let c = unsafe {
            // (every address checked, so the log names each that differs; accept
            // `Q3_SAFE_ROUGH` too when startup `ultra_reflection_ranges` already
            // replaced `[1, 1, 1, 1]` -> `[1, 2, 1, 1]` at `0x06b4_dac0`.)
            let q3_rough_ok = t
                .q3_rough_table
                .map(|rva| {
                    let v = self.get::<[f32; 4]>(rva);
                    same("Ultra row roughness vector", rva, v == Q3_STOCK_VEC || v == Q3_SAFE_ROUGH)
                })
                .iter()
                .all(|&b| b);
            let q3_nan_ok = t
                .q3_nan_table
                .map(|rva| {
                    let v = self.get::<[f32; 4]>(rva);
                    same("Ultra row remap vector", rva, v == Q3_STOCK_VEC || v == Q3_SAFE_ROUGH)
                })
                .iter()
                .all(|&b| b);
            let q3_tier_ok = same(
                "SR active GI tier",
                t.sr_active_gi_tier,
                (0..=3).contains(&self.get::<i32>(t.sr_active_gi_tier)),
            );
            let upscale_now = self.get::<u8>(t.sr_upscale_mode);
            let q3_upscale_ok = same(
                "SR upscale mode",
                t.sr_upscale_mode,
                if crate::settings::full_reflections() || larp_gpu::rrraw::running() {
                    matches!(upscale_now, 0 | 1)
                } else {
                    upscale_now == STOCK_SR_UPSCALE_MODE
                },
            );
            let q3 = q3_rough_ok && q3_nan_ok && q3_tier_ok && q3_upscale_ok;

            let q3_probes = [
                same("Ultra row probe spacing", t.q3_probe_spacing, self.get::<i32>(t.q3_probe_spacing) == STOCK_Q3_PROBE_SPACING),
                same("Ultra row probe mult", t.q3_probe_mult, self.get::<i32>(t.q3_probe_mult) == STOCK_Q3_PROBE_MULT),
                same("Ultra row probe scale", t.q3_probe_scale, self.get::<f32>(t.q3_probe_scale) == STOCK_Q3_PROBE_SCALE),
                same(
                    "RTGI probe clamp",
                    t.rtgi_probe_clamp,
                    matches!(self.get::<i32>(t.rtgi_probe_clamp), 8 | 16 | STOCK_RTGI_PROBE_CLAMP),
                ),
            ]
            .iter()
            .all(|&b| b);

            let q2 = [
                same("High row SSR steps", t.q2_ssr_steps, self.get::<i32>(t.q2_ssr_steps) == STOCK_Q2_SSR_STEPS),
                same("High row atlas", t.q2_atlas_dim, self.get::<i32>(t.q2_atlas_dim) == STOCK_Q2_ATLAS_DIM),
            ]
            .iter()
            .all(|&b| b);

            let clarity = [
                same("SR min alpha pair", t.sr_min_alpha2, self.get::<[f32; 2]>(t.sr_min_alpha2) == STOCK_SR_MIN_ALPHA2),
                same("SR min blend alpha", t.sr_min_blend_alpha, self.get::<f32>(t.sr_min_blend_alpha) == STOCK_SR_MIN_BLEND_ALPHA),
                same("SR temporal ramp", t.sr_temporal_ramp, self.get::<f32>(t.sr_temporal_ramp) == STOCK_SR_TEMPORAL_RAMP),
                same("SR trace distances", t.sr_trace_dist4, self.get::<[f32; 4]>(t.sr_trace_dist4) == STOCK_SR_TRACE_DIST4),
                same("ScreenProbes weight", t.rtgi_screen_weight, self.get::<f32>(t.rtgi_screen_weight) == STOCK_RTGI_SCREEN_WEIGHT),
                same("ScreenProbes hysteresis", t.rtgi_screen_hyst, self.get::<f32>(t.rtgi_screen_hyst) == STOCK_RTGI_SCREEN_HYST),
                same("radiance cache hysteresis", t.rtgi_hyst[0], t.rtgi_hyst.map(|r| self.get::<f32>(r)) == STOCK_RTGI_HYST),
                same("RTGI iterations", t.rtgi_iters, self.get::<i32>(t.rtgi_iters) == STOCK_RTGI_ITERS),
                same("RTGI batch", t.rtgi_batch, self.get::<u32>(t.rtgi_batch) == STOCK_RTGI_BATCH),
            ]
            .iter()
            .all(|&b| b);
            Checked { q3, q3_probes, q2, clarity }
        };
        if odd.is_empty() {
            tracing::info!("rt tuning: every address holds the build's own value (checked at the first reflection reset)");
        } else {
            tracing::warn!(
                "rt tuning: not the build's values: {}; those groups are left alone (q3 guard {}, q3 probes {}, GI High+ {}, clarity {})",
                odd.join(", "),
                if c.q3 { "ok" } else { "refused" },
                if c.q3_probes { "ok" } else { "refused" },
                if c.q2 { "ok" } else { "refused" },
                if c.clarity { "ok" } else { "refused" }
            );
        }
        self.checked = Some(c);
        CHECKED_BITS.store(c.bits(), Ordering::Release);
    }

    fn ok(&self) -> Checked {
        self.checked.unwrap_or_default()
    }

    /// Guards all 5 degenerate Q3 table vectors (`+0x60/+0x70` -> `[1, 2, 1, 1]`,
    /// `+0x80..+0xA0` -> `[0, 0.25, 0, 0]`) before `sr_init_reset` copies them.
    unsafe fn guard_q3(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        let mut n = 0;
        for &rva in &self.table.q3_rough_table {
            // SAFETY: checked address of the image's data; written only where it holds the build's
            // own `[1, 1, 1, 1]`.
            unsafe {
                if self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC {
                    self.put(rva, Q3_SAFE_ROUGH);
                    n += 1;
                }
            }
        }
        for &rva in &self.table.q3_nan_table {
            // SAFETY: as above.
            unsafe {
                let v = self.get::<[f32; 4]>(rva);
                if v == Q3_STOCK_VEC || v == Q3_SAFE_ROUGH {
                    self.put(rva, Q3_SAFE_REMAP_Q2);
                    n += 1;
                }
            }
        }
        if n > 0 {
            tracing::info!("rt tuning: Ultra row's {n} degenerate vectors made finite (LARP_RT_Q3_NAN_GUARD)");
        }
    }

    /// Unconditionally resets the sticky `rtgi_probe_clamp` (`0x6B4_DC88`) back to stock `32`
    /// before `sr_init_reset` computes `min(clamp, spacing)` (`CT-A9`), so lowering GI from
    /// Ultra -> High/Med never stays stuck at `8 px` probe spacing for default `Stock` users.
    /// When `LARP_GI_ULTRA_PROBES=32|16|8` is set, also writes the decoupled Q3 ScreenProbes row.
    unsafe fn apply_q3_probes(&self) {
        if !self.ok().q3_probes {
            return;
        }
        let t = self.table;
        // SAFETY: checked address of the image's data.
        unsafe {
            let prev_clamp = self.get::<i32>(t.rtgi_probe_clamp);
            if prev_clamp != STOCK_RTGI_PROBE_CLAMP {
                self.put(t.rtgi_probe_clamp, STOCK_RTGI_PROBE_CLAMP);
                let count = PROBE_CLAMP_RESETS.fetch_add(1, Ordering::Relaxed) + 1;
                if count <= 8 || count.is_power_of_two() {
                    tracing::info!(
                        prev = prev_clamp,
                        reset_to = STOCK_RTGI_PROBE_CLAMP,
                        resets = count,
                        "rt tuning: reset sticky rtgi_probe_clamp (0x6B4_DC88) to 32 (CT-A9)"
                    );
                }
            }
        }
        let Some((spacing, mult, scale)) = q3_probes().params() else {
            return;
        };
        if !self.ok().q3 {
            return;
        }
        // SAFETY: checked addresses of the image's data.
        unsafe {
            self.put(t.q3_probe_spacing, spacing);
            self.put(t.q3_probe_mult, mult);
            self.put(t.q3_probe_scale, scale);
        }
    }

    /// The live copies the reset made of the Ultra row (only where they would divide by zero).
    unsafe fn guard_live(&self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        for &rva in &self.table.sr_live_rough {
            // SAFETY: an address of the image's data, written only where it holds the Ultra row's
            // `[1, 1, 1, 1]` the reset copied.
            unsafe {
                if self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC {
                    self.put(rva, Q3_SAFE_ROUGH);
                    tracing::info!("rt tuning: a live roughness vector at title+{rva:#x} made finite (LARP_RT_Q3_NAN_GUARD)");
                }
            }
        }
        for &rva in &self.table.sr_live_vecs {
            // SAFETY: as above.
            unsafe {
                if self.get::<[f32; 4]>(rva) == Q3_STOCK_VEC {
                    self.put(rva, Q3_SAFE_REMAP_Q2);
                    tracing::info!("rt tuning: a live reflection vector at title+{rva:#x} made finite (LARP_RT_Q3_NAN_GUARD)");
                }
            }
        }
    }

    /// Syncs `sr_upscale_mode` (`byte_146B4DF58`) and Q3-gated indirect dispatch splitting to the
    /// active GI tier: `0` (full-res direct SR) at GI Ultra (3), `1` (half-res 2x upscaler) below.
    /// After each SR reset and at each frame; only with the Q3 guard asked and its group verified,
    /// only while the tier is one of the title's four and the switch holds `0` or `1` (else left
    /// alone, said once). One-byte and aligned four-byte atomic accesses.
    unsafe fn sync_q3_direct_mode(&mut self) {
        if !NAN_GUARD.load(Ordering::Acquire) || !self.ok().q3 {
            return;
        }
        let t = self.table;
        let tier_at = self.base + t.sr_active_gi_tier;
        if !tier_at.is_multiple_of(4) {
            return;
        }
        // SAFETY: checked addresses of the image's data (a 4-byte aligned i32, a byte).
        let (tier, upscale) = unsafe { (AtomicI32::from_ptr(tier_at as *mut i32), AtomicU8::from_ptr((self.base + t.sr_upscale_mode) as *mut u8)) };
        let active_gi = tier.load(Ordering::Relaxed);
        if !(0..=3).contains(&active_gi) {
            if !self.said_tier_odd {
                self.said_tier_odd = true;
                tracing::warn!(active_gi, "rt tuning: the active GI tier at title+{:#x} is not one of the title's four; the SR upscale switch is left alone", t.sr_active_gi_tier);
            }
            return;
        }
        let now = upscale.load(Ordering::Relaxed);
        if now > 1 {
            if !self.said_tier_odd {
                self.said_tier_odd = true;
                tracing::warn!(now, "rt tuning: the SR upscale switch at title+{:#x} is not 0 or 1; left alone", t.sr_upscale_mode);
            }
            return;
        }
        let is_q3 = active_gi == 3;
        larp_gpu::set_q3_indirect_split(is_q3);
        // The timecycle can select direct mode (`0`) itself. Only undo a `1 -> 0`
        // transition we made, and use CAS so concurrent title writes are never clobbered.
        if is_q3 && now == 1 {
            self.q3_upscale_forced = upscale
                .compare_exchange(1, 0, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok();
            if self.q3_upscale_forced && self.upscale_logged != Some(active_gi) {
                self.upscale_logged = Some(active_gi);
                tracing::info!(active_gi, upscale_mode = 0, "rt tuning: SR upscale mode synced (0 = Q3 full-res direct, 1 = half-res upscaler)");
            }
        } else if !is_q3
            && std::mem::take(&mut self.q3_upscale_forced)
            && now == 0
            && upscale
                .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            && self.upscale_logged != Some(active_gi)
        {
            self.upscale_logged = Some(active_gi);
            tracing::info!(active_gi, upscale_mode = 1, "rt tuning: SR upscale mode restored (0 = Q3 full-res direct, 1 = half-res upscaler)");
        }
    }

    /// At each frame: the four clarity values the title's timecycle tick writes (SR min alpha
    /// pair, min blend alpha, temporal ramp, trace distances; 0x6B4DF00, DF40, DF48, E010) put
    /// back to the applied mode's, component by component, where the title put back the build's
    /// own value. A component holding anything else is left alone, said once.
    unsafe fn reapply_clarity(&mut self) {
        if !self.ok().clarity {
            return;
        }
        let Some(v) = values(self.clarity_applied) else { return };
        let t = self.table;
        // (address, the build's own, the mode's), one 32-bit word each; no allocation at the frame.
        let words: [(usize, f32, f32); 8] = [
            (t.sr_min_alpha2, STOCK_SR_MIN_ALPHA2[0], v.min_alpha2[0]),
            (t.sr_min_alpha2 + 4, STOCK_SR_MIN_ALPHA2[1], v.min_alpha2[1]),
            (t.sr_min_blend_alpha, STOCK_SR_MIN_BLEND_ALPHA, v.min_blend_alpha),
            (t.sr_temporal_ramp, STOCK_SR_TEMPORAL_RAMP, v.temporal_ramp),
            (t.sr_trace_dist4, STOCK_SR_TRACE_DIST4[0], v.trace_dist4[0]),
            (t.sr_trace_dist4 + 4, STOCK_SR_TRACE_DIST4[1], v.trace_dist4[1]),
            (t.sr_trace_dist4 + 8, STOCK_SR_TRACE_DIST4[2], v.trace_dist4[2]),
            (t.sr_trace_dist4 + 12, STOCK_SR_TRACE_DIST4[3], v.trace_dist4[3]),
        ];
        let mut put = 0u64;
        for (rva, stock, ours) in words {
            // SAFETY: an address of the verified clarity group.
            let Some(w) = (unsafe { self.word(rva) }) else { continue };
            let now = w.load(Ordering::Relaxed);
            if now == ours.to_bits() {
                continue;
            }
            if now == stock.to_bits() {
                w.store(ours.to_bits(), Ordering::Relaxed);
                put += 1;
            } else if !self.said_frame_odd {
                self.said_frame_odd = true;
                tracing::warn!(
                    value = f32::from_bits(now),
                    "rt tuning: a clarity value at title+{rva:#x} is neither the build's own nor larp's; left alone (said once)"
                );
            }
        }
        if put > 0 {
            if self.reapplied == 0 {
                tracing::info!("rt tuning: the game put its own clarity values back (its timecycle); larp's put back at the frame (said once; F10 counts)");
            }
            self.reapplied += put;
        }
    }

    /// Clean GI High+: upgrades SSR steps (`24 -> 32`) and Radiance Cache atlas (`16 -> 32`)
    /// without touching High's roughness cutoff `[0.5, 0.75, 0.5, 0.5]` (avoiding 16x16 glossy
    /// squares in the half-res SR upscaler).
    unsafe fn apply_high_plus(&mut self) {
        let want = HIGH_PLUS.load(Ordering::Acquire);
        if !self.ok().q2 || want == self.high_plus_applied {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data.
        unsafe {
            if want {
                self.put(t.q2_ssr_steps, 32i32);
                self.put(t.q2_atlas_dim, 32i32);
            } else {
                self.put(t.q2_ssr_steps, STOCK_Q2_SSR_STEPS);
                self.put(t.q2_atlas_dim, STOCK_Q2_ATLAS_DIM);
            }
        }
        self.high_plus_applied = want;
        tracing::info!("rt tuning: GI High+ {} (High's row; taken at the title's next reflection reset)", if want { "on" } else { "off" });
    }

    unsafe fn apply_clarity(&mut self) {
        let was = self.clarity_applied;
        // SAFETY: as the caller's.
        unsafe { self.apply_clarity_from(was, false) };
    }

    /// Applies the mode asked, from `was` (the mode whose values stand; after a reset its
    /// reset-written ones are the title's again).
    unsafe fn apply_clarity_from(&mut self, was: Mode, after_reset: bool) {
        let want = mode();
        let ok = self.ok();
        if !ok.clarity || (want == was && !after_reset) || (want == Mode::Off && was == Mode::Off) {
            return;
        }
        let t = self.table;
        // SAFETY: checked addresses of the image's data (the reset-written three only when the
        // reset's values were ones it writes).
        unsafe {
            match values(want) {
                Some(v) => {
                    self.put(t.sr_min_alpha2, v.min_alpha2);
                    self.put(t.sr_min_blend_alpha, v.min_blend_alpha);
                    self.put(t.sr_temporal_ramp, v.temporal_ramp);
                    self.put(t.sr_trace_dist4, v.trace_dist4);
                    self.put(t.rtgi_screen_weight, v.screen_weight);
                    self.put(t.rtgi_screen_hyst, v.screen_hyst);
                    for i in 0..3 {
                        self.put(t.rtgi_hyst[i], v.hyst[i]);
                    }
                    self.put(t.rtgi_iters, v.iters);
                    self.put(t.rtgi_batch, v.batch);
                    if self.reset.is_some() {
                        self.put(t.sr_denoiser_enable, v.denoiser);
                        self.put(t.sr_temp_cap[0], v.temp_cap);
                        self.put(t.sr_temp_cap[1], v.temp_cap);
                        self.put(t.sr_spatial_steps, v.spatial_steps);
                    }
                }
                None => {
                    self.put(t.sr_min_alpha2, STOCK_SR_MIN_ALPHA2);
                    self.put(t.sr_min_blend_alpha, STOCK_SR_MIN_BLEND_ALPHA);
                    self.put(t.sr_temporal_ramp, STOCK_SR_TEMPORAL_RAMP);
                    self.put(t.sr_trace_dist4, STOCK_SR_TRACE_DIST4);
                    self.put(t.rtgi_screen_weight, STOCK_RTGI_SCREEN_WEIGHT);
                    self.put(t.rtgi_screen_hyst, STOCK_RTGI_SCREEN_HYST);
                    for i in 0..3 {
                        self.put(t.rtgi_hyst[i], STOCK_RTGI_HYST[i]);
                    }
                    self.put(t.rtgi_iters, STOCK_RTGI_ITERS);
                    self.put(t.rtgi_batch, STOCK_RTGI_BATCH);
                    // After a reset the title's own stand already.
                    if let (Some(r), false) = (self.reset, after_reset) {
                        self.put(t.sr_denoiser_enable, r.denoiser);
                        self.put(t.sr_temp_cap[0], r.temp_cap[0]);
                        self.put(t.sr_temp_cap[1], r.temp_cap[1]);
                        self.put(t.sr_spatial_steps, r.spatial_steps);
                    }
                }
            }
        }
        self.clarity_applied = want;
        if want != was {
            tracing::info!("rt tuning: denoiser clarity {} (was {})", want.label(), was.label());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_q3_vectors_are_detected_and_safe_replacements_are_finite() {
        assert!(is_degenerate_remap(Q3_STOCK_VEC));
        assert!(!is_degenerate_remap(Q3_SAFE_ROUGH));
        assert!(!is_degenerate_remap(Q3_SAFE_REMAP_Q2));
        assert!(!is_degenerate_remap([0.0, 0.0, 0.0, 0.0]));
        let d_rough = Q3_SAFE_ROUGH[1] - Q3_SAFE_ROUGH[0];
        let d_remap = Q3_SAFE_REMAP_Q2[1] - Q3_SAFE_REMAP_Q2[0];
        assert!(d_rough > 0.0 && (1.0 / d_rough).is_finite());
        assert!(d_remap > 0.0 && (1.0 / d_remap).is_finite());
    }

    #[test]
    fn mode_and_probe_roundtrip_and_defaults() {
        assert_eq!(Mode::from_u8(0), Mode::Off);
        assert_eq!(Mode::from_u8(1), Mode::Crisp);
        assert_eq!(Mode::from_u8(2), Mode::RrPassthrough);
        assert_eq!(Mode::from_u8(99), Mode::Off);

        assert_eq!(Q3Probes::parse("off"), Some(Q3Probes::Stock));
        assert_eq!(Q3Probes::parse("32"), Some(Q3Probes::Fast32px));
        assert_eq!(Q3Probes::parse("16px"), Some(Q3Probes::Ultra16px));
        assert_eq!(Q3Probes::parse("8"), Some(Q3Probes::Native8px));
        assert_eq!(Q3Probes::parse("bogus"), None);
        assert_eq!(Q3Probes::Fast32px.params(), Some((32, 4, 2.0)));
        assert_eq!(Q3Probes::Ultra16px.params(), Some((16, 2, 2.0)));
        assert_eq!(Q3Probes::Native8px.params(), Some((8, 1, 4.0)));
        assert_eq!(Q3Probes::Stock.params(), None);
    }

    #[test]
    fn only_values_the_reset_writes_are_known() {
        assert!(reset_values_known(1, [2, 2], 4)); // Low to High
        assert!(reset_values_known(1, [16, 16], 16)); // Ultra
        assert!(!reset_values_known(0, [2, 2], 4)); // the denoiser off: not the title's
        assert!(!reset_values_known(1, [2, 16], 4));
        assert!(!reset_values_known(1, [0, 0], 4));
        assert!(!reset_values_known(1, [2, 2], 0));
    }

    #[test]
    fn the_modes_values_are_v2() {
        assert!(values(Mode::Off).is_none());
        let c = values(Mode::Crisp).unwrap();
        assert_eq!(c.trace_dist4, [112.5, 225.0, 112.5, 112.5]);
        assert!((c.min_alpha2[0] - 0.05).abs() < 1e-6 && (c.min_alpha2[1] - 0.10).abs() < 1e-6);
        assert_eq!((c.denoiser, c.temp_cap, c.spatial_steps), (1, 2, 2));
        assert_eq!((c.iters, c.batch), (1, 12));
        let r = values(Mode::RrPassthrough).unwrap();
        assert_eq!(r.trace_dist4, [112.5, 225.0, 112.5, 112.5]);
        assert!((r.min_alpha2[0] - 0.10).abs() < 1e-6 && (r.min_alpha2[1] - 0.20).abs() < 1e-6);
        assert_eq!((r.denoiser, r.temp_cap, r.spatial_steps), (0, 1, 0));
        assert_eq!((r.iters, r.batch), (1, 12));
    }

    /// Serialises the tests that use this module's statics (mode, switches, the installed image).
    static STATICS: Mutex<()> = Mutex::new(());

    fn statics() -> std::sync::MutexGuard<'static, ()> {
        let guard = STATICS.lock().unwrap_or_else(|e| e.into_inner());
        reset_statics();
        guard
    }

    /// Every switch at its start value and nothing installed.
    fn reset_statics() {
        MODE.store(Mode::Off as u8, Ordering::Release);
        HIGH_PLUS.store(false, Ordering::Release);
        NAN_GUARD.store(false, Ordering::Release);
        Q3_PROBES.store(Q3Probes::Stock as u8, Ordering::Release);
        PROBE_CLAMP_RESETS.store(0, Ordering::Relaxed);
        *installed() = None;
        FRAME_BASE.store(0, Ordering::Release);
        FRAME_TABLE.store(std::ptr::null_mut(), Ordering::Release);
        CHECKED_BITS.store(0, Ordering::Release);
        larp_gpu::set_q3_indirect_split(false);
    }

    const EMPTY_FN: larp_game::hooks::Function = larp_game::hooks::Function { rva: 0, entry: &[], rip_relative: &[] };
    static TABLE: RtClarity = RtClarity {
        sr_init_reset: EMPTY_FN,
        sr_frame_update: EMPTY_FN,
        sr_destroy: EMPTY_FN,
        q2_ssr_steps: 0x00,
        q2_atlas_dim: 0x04,
        q3_probe_spacing: 0x08,
        q3_probe_mult: 0x0C,
        q3_probe_scale: 0x10,
        q3_rough_table: [0x20, 0x30],
        q3_nan_table: [0x40, 0x50, 0x60],
        sr_live_rough: [0x70, 0x80, 0x90],
        sr_live_vecs: [0xA0, 0xB0, 0xC0],
        sr_active_gi_tier: 0xD0,
        sr_upscale_mode: 0xD4,
        rtgi_probe_clamp: 0xD8,
        sr_tile_buf_a: 0xE0,
        sr_tile_view_a: 0x100,
        sr_tile_buf_b: 0x120,
        sr_tile_view_b: 0x140,
        sr_min_alpha2: 0x160,
        sr_temp_cap: [0x168, 0x16C],
        sr_denoiser_enable: 0x170,
        sr_min_blend_alpha: 0x174,
        sr_temporal_ramp: 0x178,
        sr_trace_dist4: 0x180,
        sr_spatial_steps: 0x190,
        rtgi_screen_weight: 0x194,
        rtgi_screen_hyst: 0x198,
        rtgi_hyst: [0x19C, 0x1A0, 0x1A4],
        rtgi_iters: 0x1A8,
        rtgi_batch: 0x1AC,
    };

    /// A fake image (8-byte aligned) holding the build's own values at [`TABLE`]'s addresses: GI
    /// tier `tier`, the reset-written three as the title's reset leaves them at that tier, and
    /// aliased tile pointers in slots 0 and 2.
    struct Img(Vec<u64>);

    impl Img {
        fn new(tier: i32) -> Self {
            let mut img = Img(vec![0u64; 0x200 / 8]);
            img.put(0x00, STOCK_Q2_SSR_STEPS);
            img.put(0x04, STOCK_Q2_ATLAS_DIM);
            img.put(0x08, STOCK_Q3_PROBE_SPACING);
            img.put(0x0C, STOCK_Q3_PROBE_MULT);
            img.put(0x10, STOCK_Q3_PROBE_SCALE);
            for r in [0x20, 0x30, 0x40, 0x50, 0x60] {
                img.put(r, Q3_STOCK_VEC);
            }
            img.put(0xD0, tier);
            img.put(0xD4, STOCK_SR_UPSCALE_MODE);
            img.put(0xD8, STOCK_RTGI_PROBE_CLAMP);
            img.put(0xE0, [0x1111u64, 0x2222, 0x3333]);
            img.put(0x120, [0x1111u64, 0x9999, 0x3333]);
            img.put(0x100, [0x4444u64, 0x5555, 0x0]);
            img.put(0x140, [0x4444u64, 0x8888, 0x0]);
            img.put(0x160, STOCK_SR_MIN_ALPHA2);
            let (cap, steps) = if tier == 3 { (16i32, 16i32) } else { (2, 4) };
            img.put(0x168, [cap, cap]);
            img.put(0x170, 1u8);
            img.put(0x174, STOCK_SR_MIN_BLEND_ALPHA);
            img.put(0x178, STOCK_SR_TEMPORAL_RAMP);
            img.put(0x180, STOCK_SR_TRACE_DIST4);
            img.put(0x190, steps);
            img.put(0x194, STOCK_RTGI_SCREEN_WEIGHT);
            img.put(0x198, STOCK_RTGI_SCREEN_HYST);
            img.put(0x19C, STOCK_RTGI_HYST);
            img.put(0x1A8, STOCK_RTGI_ITERS);
            img.put(0x1AC, STOCK_RTGI_BATCH);
            img
        }

        fn base(&self) -> usize {
            self.0.as_ptr() as usize
        }

        fn put<T>(&mut self, rva: usize, v: T) {
            assert!(rva + size_of::<T>() <= self.0.len() * 8);
            // SAFETY: inside the buffer.
            unsafe { ((self.base() + rva) as *mut T).write_unaligned(v) }
        }

        fn get<T: Copy>(&self, rva: usize) -> T {
            assert!(rva + size_of::<T>() <= self.0.len() * 8);
            // SAFETY: inside the buffer.
            unsafe { ((self.base() + rva) as *const T).read_unaligned() }
        }
    }

    /// Off by default: with no switch set nothing is asked (so `apps/larp` places no hook), and
    /// even with the hooks in place a whole cycle (both reset halves, frames, `sr_destroy`) with
    /// nothing asked leaves every byte of the image as it was and Q3 splitting off.
    #[test]
    fn nothing_asked_places_nothing_and_writes_nothing() {
        let _s = statics();
        assert_eq!(env_asks(false, None), (false, Q3Probes::Stock));
        assert_eq!(env_asks(false, Some("off".into())), (false, Q3Probes::Stock));
        assert_eq!(env_asks(false, Some("bogus".into())), (false, Q3Probes::Stock));
        assert_eq!(env_asks(false, Some("16".into())), (true, Q3Probes::Ultra16px), "probes imply the Q3 guard");
        assert_eq!(env_asks(true, None), (true, Q3Probes::Stock));
        assert!(!asked(), "nothing asked at the start");

        for tier in [2, 3] {
            let img = Img::new(tier);
            let before = img.0.clone();
            // SAFETY: the fake image `TABLE` describes.
            unsafe { hooked(img.base(), &TABLE) };
            before_sr_reset();
            after_sr_reset();
            for _ in 0..3 {
                on_sr_frame_update();
            }
            before_sr_destroy();
            after_sr_reset();
            assert_eq!(img.0, before, "tier {tier}: nothing asked, nothing written");
            assert!(!larp_gpu::q3_indirect_split());
            reset_statics();
        }
    }

    /// `rr_passthrough` is on the breaking list: off in a player's run, as asked with `LARP_DEV=1`.
    #[test]
    fn rr_passthrough_needs_the_developer_override() {
        let _s = statics();
        larp_core::sense::dev_for_this_thread(Some(false));
        set(Mode::RrPassthrough);
        assert_eq!(mode(), Mode::Off);
        assert!(!asked());
        set(Mode::Crisp);
        assert_eq!(mode(), Mode::Crisp, "crisp is not held back");
        larp_core::sense::dev_for_this_thread(Some(true));
        set(Mode::RrPassthrough);
        assert_eq!(mode(), Mode::RrPassthrough);
        larp_core::sense::dev_for_this_thread(None);
        reset_statics();
    }

    /// The whole cycle through the module's entry points on a fake image: refused groups are never
    /// written, verified ones are guarded, applied and restored, the frame puts back what the
    /// timecycle restored (and only that), and aliased Q3 tile pointers are cleared.
    #[test]
    fn checked_groups_only_restored_and_q3_guards_work() {
        let _s = statics();
        let mut img = Img::new(3);
        // The atlas is not the build's: GI High+ is refused.
        img.put(0x04, 99i32);
        NAN_GUARD.store(true, Ordering::Release);
        Q3_PROBES.store(Q3Probes::Fast32px as u8, Ordering::Release);
        HIGH_PLUS.store(true, Ordering::Release);
        // SAFETY: the fake image `TABLE` describes.
        unsafe { hooked(img.base(), &TABLE) };
        before_sr_reset();
        assert_eq!(installed().as_ref().unwrap().checked, Some(Checked { q3: true, q3_probes: true, q2: false, clarity: true }));
        assert_eq!(img.get::<i32>(0x04), 99, "a refused group is not written");
        assert_eq!(img.get::<i32>(0x00), STOCK_Q2_SSR_STEPS);
        assert_eq!(img.get::<[f32; 4]>(0x20), Q3_SAFE_ROUGH);
        assert_eq!(img.get::<[f32; 4]>(0x30), Q3_SAFE_ROUGH);
        assert_eq!(img.get::<[f32; 4]>(0x40), Q3_SAFE_REMAP_Q2);
        assert_eq!((img.get::<i32>(0x08), img.get::<i32>(0x0C), img.get::<f32>(0x10), img.get::<i32>(0xD8)), (32, 4, 2.0, 32));
        // The title's reset: live copies of the (stock) Ultra row, its own reset-written three.
        img.put(0x70, Q3_STOCK_VEC);
        img.put(0xA0, Q3_STOCK_VEC);
        img.put(0xB0, [0.0f32, 0.25, 0.0, 0.0]);
        after_sr_reset();
        assert_eq!(img.get::<[f32; 4]>(0x70), Q3_SAFE_ROUGH);
        assert_eq!(img.get::<[f32; 4]>(0xA0), Q3_SAFE_REMAP_Q2);
        assert_eq!(img.get::<[f32; 4]>(0x80), [0.0; 4], "a live copy not the stock vector is left alone");
        assert_eq!(img.get::<u8>(0xD4), 0, "GI Ultra switches to full-res direct SR");
        assert!(larp_gpu::q3_indirect_split());

        set(Mode::Crisp);
        assert_eq!(img.get::<u8>(0x170), 1);
        assert_eq!(img.get::<i32>(0x190), 2);
        assert_eq!(img.get::<f32>(0x178), 3.0);

        // The timecycle puts the game's own back; the frame puts crisp's back.
        img.put(0xD4, 1u8);
        img.put(0x178, STOCK_SR_TEMPORAL_RAMP);
        img.put(0x184, STOCK_SR_TRACE_DIST4[1]);
        on_sr_frame_update();
        assert_eq!(img.get::<u8>(0xD4), 0, "frame update re-enforces DF58=0 at Q3");
        assert_eq!(img.get::<f32>(0x178), 3.0, "frame update re-enforces the temporal ramp");
        assert_eq!(img.get::<[f32; 4]>(0x180), values(Mode::Crisp).unwrap().trace_dist4);
        assert_eq!(installed().as_ref().unwrap().reapplied, 2);

        // While larp's own writer holds the lock the frame waits for nothing and writes nothing.
        img.put(0x178, STOCK_SR_TEMPORAL_RAMP);
        {
            let _held = installed();
            on_sr_frame_update();
        }
        assert_eq!(img.get::<f32>(0x178), STOCK_SR_TEMPORAL_RAMP, "skipped while the lock is held");
        on_sr_frame_update();
        assert_eq!(img.get::<f32>(0x178), 3.0);

        // A value that is neither the build's nor larp's is left alone; so is an odd upscale switch.
        img.put(0x178, 5.0f32);
        img.put(0xD4, 7u8);
        on_sr_frame_update();
        assert_eq!(img.get::<f32>(0x178), 5.0);
        assert_eq!(img.get::<u8>(0xD4), 7);
        img.put(0x178, 3.0f32);
        img.put(0xD4, 0u8);

        // Below Ultra the half-res upscaler is put back and splitting is off.
        img.put(0xD0, 2i32);
        on_sr_frame_update();
        assert_eq!(img.get::<u8>(0xD4), 1);
        assert!(!larp_gpu::q3_indirect_split());

        // Aliased tile pointers cleared before sr_destroy; distinct pointers stay.
        before_sr_destroy();
        assert_eq!(img.get::<[u64; 3]>(0xE0), [0, 0x2222, 0]);
        assert_eq!(img.get::<[u64; 3]>(0x100), [0, 0x5555, 0]);
        assert_eq!(img.get::<[u64; 3]>(0x120), [0x1111, 0x9999, 0x3333], "the pair's own pointers are freed once");

        // Off restores the build's values (the reset-written three to the reset's).
        set(Mode::Off);
        assert_eq!(img.get::<u8>(0x170), 1);
        assert_eq!(img.get::<[i32; 2]>(0x168), [16, 16]);
        assert_eq!(img.get::<i32>(0x190), 16);
        assert_eq!(img.get::<f32>(0x178), STOCK_SR_TEMPORAL_RAMP);
        assert_eq!(img.get::<[f32; 4]>(0x180), STOCK_SR_TRACE_DIST4);
        assert_eq!(img.get::<[f32; 2]>(0x160), STOCK_SR_MIN_ALPHA2);
        // And the frame no longer writes clarity values.
        img.put(0x178, 1.0f32);
        on_sr_frame_update();
        assert_eq!(img.get::<f32>(0x178), 1.0);
        reset_statics();
    }

    /// A Q3 group that is not the build's is never written, by the resets, the frame or `sr_destroy`.
    #[test]
    fn a_refused_q3_group_is_left_alone() {
        let _s = statics();
        let mut img = Img::new(3);
        img.put(0xD4, 0u8); // the upscale switch not the build's own `1`
        let before = img.0.clone();
        NAN_GUARD.store(true, Ordering::Release);
        // SAFETY: the fake image `TABLE` describes.
        unsafe { hooked(img.base(), &TABLE) };
        before_sr_reset();
        after_sr_reset();
        on_sr_frame_update();
        before_sr_destroy();
        assert!(!installed().as_ref().unwrap().checked.unwrap().q3);
        assert_eq!(img.0, before);
        reset_statics();
    }

    /// `CT-A9`: `rtgi_probe_clamp` (`0x6B4_DC88`) resets unconditionally to `32` when GI drops
    /// from Ultra -> High/Med even with `LARP_GI_ULTRA_PROBES=Stock` and even if `q3` is refused,
    /// while refusing to touch it when `q3_probes` verification failed.
    #[test]
    fn probe_clamp_resets_unconditionally_when_q3_probes_stock() {
        let _s = statics();
        let mut img = Img::new(2);
        img.put(0xD4, 0u8); // Refuse `q3` group while keeping `q3_probes` verified.
        Q3_PROBES.store(Q3Probes::Stock as u8, Ordering::Release);
        // SAFETY: the fake image `TABLE` describes.
        unsafe { hooked(img.base(), &TABLE) };
        before_sr_reset();
        let checked = installed().as_ref().unwrap().checked.unwrap();
        assert!(!checked.q3);
        assert!(checked.q3_probes);
        assert_eq!(probe_clamp_resets(), 0);
        // Simulate GI Ultra having clamped `rtgi_probe_clamp` down to 8 px.
        img.put(0xD8, 8i32);
        before_sr_reset();
        assert_eq!(img.get::<i32>(0xD8), STOCK_RTGI_PROBE_CLAMP);
        assert_eq!(probe_clamp_resets(), 1);
        assert_eq!(img.get::<i32>(0x08), STOCK_Q3_PROBE_SPACING, "Stock mode leaves Q3 row untouched");
        // Verify refused `q3_probes` (unknown non-retail value) never writes `rtgi_probe_clamp`.
        reset_statics();
        let mut bad = Img::new(2);
        bad.put(0xD8, 7i32);
        unsafe { hooked(bad.base(), &TABLE) };
        before_sr_reset();
        assert!(!installed().as_ref().unwrap().checked.unwrap().q3_probes);
        assert_eq!(bad.get::<i32>(0xD8), 7i32);
        assert_eq!(probe_clamp_resets(), 0);
        // Verify GI Ultra having already written 8 before the first reflection reset still passes
        // verification and resets cleanly to 32 (BNT-160).
        reset_statics();
        let mut ultra_boot = Img::new(2);
        ultra_boot.put(0xD8, 8i32);
        unsafe { hooked(ultra_boot.base(), &TABLE) };
        before_sr_reset();
        assert!(installed().as_ref().unwrap().checked.unwrap().q3_probes);
        assert_eq!(ultra_boot.get::<i32>(0xD8), STOCK_RTGI_PROBE_CLAMP);
        assert_eq!(probe_clamp_resets(), 1);
        reset_statics();
    }
}
