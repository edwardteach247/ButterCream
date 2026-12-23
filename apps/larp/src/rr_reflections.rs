//! Experimental DLSS Ray Reconstruction reflection-denoiser bypass (`LARP_RR_REFLECTION_BYPASS=auto|on|off`)
//! and aliased reflection-tile double-free guard (`50-larp-nerr c2a97eb`, `2d931a1`).
//!
//! Uses the live reflection controls identified by sov87 and larp-frontier
//! (`7388fb4`, `crates/larp-hle/src/rtultra.rs`). Keeps native quality counts in
//! the table so a reset supplies fresh fallback values, and clears identical
//! aliased handles before the retail reflection destructor tears down both pairs.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_hle::settings::full_size_reflections_state as fsr_refl;
use larp_loader::callhook::{self, Regs};

const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const DENOISE: usize = 0x06B4_DF28; // u8
const COUNTS: [usize; 3] = [0x06B4_DF18, 0x06B4_DF1C, 0x06B4_E030]; // sample caps, spatial passes

// Retail reflection functions and globals from larp-frontier's rtultra.rs
// and `extraSousacy/extraSousacy` `fd292b30` (`joeytho`, opt-in full-size car paint at GI High).
const RESET: usize = 0x01EE_A9E0;
const RESET_ENTRY: &[u8] = &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
const DESTROY: usize = 0x0358_D170;
const DESTROY_ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];
const PRESETS: usize = 0x06B4_D760;
const PRESET_BYTES: usize = 0x100;
const PRESET_HIGH: usize = 2;
const PRESET_SHIFTS: usize = 0x20;
const PRESET_COUNTS: usize = 0x2C;
const PRESET_RANGES: usize = 0x60;
const HIGH_STOCK_SHIFTS: [u32; 3] = [1, 1, 1];
const HIGH_SHIFTS_CAR_PAINT: [u32; 3] = [0, 1, 1];
const HIGH_STOCK_COUNTS: [u32; 2] = [2, 2];
const HIGH_STOCK_RANGES: [f32; 8] = [1.0, 2.0, 1.0, 1.0, 0.5, 0.75, 0.5, 0.5];
const SETUP_ARMED: usize = 0x0876_E10C;
const SETUP_PRESET: usize = 0x58;
const TIER: usize = 0x06B4_DEF4;
const UPSCALE: usize = 0x06B4_DF58;
const ULTRA: usize = 0x06B4_DA60;
const TILE_PAIRS: [(usize, usize); 2] = [(0x0876_E640, 0x0876_E680), (0x0876_E660, 0x0876_E6A0)];
const REQUIRED_SIZE: usize = TILE_PAIRS[1].1 + 3 * size_of::<u64>();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    denoise: u8,
    counts: [i32; 3],
}

const RAW: Settings = Settings {
    denoise: 0,
    counts: [1, 1, 0],
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Auto,
    On,
    Off,
}

impl Mode {
    fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "on" | "1" | "true" | "yes" => Self::On,
            "off" | "0" | "false" | "no" => Self::Off,
            other => {
                tracing::warn!(
                    other,
                    "Unknown LARP_RR_REFLECTION_BYPASS mode, leaving native filtering on"
                );
                Self::Off
            }
        }
    }

    fn active(self) -> bool {
        match self {
            Self::Auto => larp_hle::dlss::ray_reconstruction_has_history(),
            Self::On => larp_hle::dlss::ray_reconstruction_active(),
            Self::Off => false,
        }
    }
}

struct Controls {
    mode: Mode,
    /// Opt-in GI High layer-0 (car paint) full-size reflections (`full_size_reflections`).
    car_paint_full: bool,
    /// Whether `car_paint_full` setup hook currently cleared `UPSCALE` (`+0x6B4DF58`).
    upscale_off: AtomicBool,
    // Only the tuning/reset path depends on RR ever having run. The title
    // can alias reflection tiles before Auto has a single frame of history.
    armed: AtomicBool,
    base: usize,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    saved: Option<Settings>,
    resets: usize,
    reported_active: bool,
}

static CONTROLS: OnceLock<Controls> = OnceLock::new();
/// Trampoline to the original `RESET` (`0x141EEA9E0`) placed via `larp_loader::detour`
/// (balanced `CALL`/`RET`, zero Zen 4 RSB poisoning).
static RESET_ORIG: AtomicUsize = AtomicUsize::new(0);

fn env_disables_rt() -> bool {
    let is_off = |name: &str| {
        std::env::var(name).ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "no"
            )
        })
    };
    let is_on = |name: &str| {
        std::env::var(name).ok().is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "true" | "yes"
            )
        })
    };
    is_off("LARP_HW_RT") || is_off("LARP_RAY_TRACING") || is_on("LARP_NO_RT")
}

/// Installs retail reflection reset/teardown hooks for `LARP_RR_REFLECTION_BYPASS`
/// and coordinates opt-in `full_size_reflections` (GI High layer-0 car paint,
/// shifts `1,1,1 -> 0,1,1`) so both share a single `+0x1EEA9E0` / `+0x358D170` hook pair.
///
/// When `larp_hle::beer::armed()` is true, `beer.rs` owns `0x06B4_D980`, `0x06B4_E030`,
/// and `0x06B4_DF58`, so `LARP_RR_REFLECTION_BYPASS` and `car_paint_full` patching are
/// skipped while the `DESTROY` (`0x0358_D170`) aliased-tile double-free guard
/// (`0x0876_E640..E6A0`) ALWAYS remains installed and active.
///
/// # Safety
/// The original image with this hash is mapped writable in `.data` for the
/// lifetime of the settings hook. No title thread has started yet.
pub unsafe fn install(hash: &str, base: usize, size: usize, settings_hooked: bool) {
    let rt_disabled = env_disables_rt();
    let rr_raw_armed = larp_hle::beer::armed();
    if rr_raw_armed {
        if hash == RETAIL && size >= REQUIRED_SIZE {
            // SAFETY: checked retail image prologue before title threads start.
            let destroy_ok = unsafe {
                std::slice::from_raw_parts((base + DESTROY) as *const u8, DESTROY_ENTRY.len())
                    == DESTROY_ENTRY
            };
            if destroy_ok {
                if let Err(error) = unsafe { callhook::hook_entry(base + DESTROY, DESTROY_ENTRY, destroy) } {
                    tracing::warn!(%error, "RR aliased-tile destroy guard unavailable while raw reflections are armed");
                } else {
                    let _ = CONTROLS.set(Controls {
                        mode: Mode::Off,
                        car_paint_full: false,
                        upscale_off: AtomicBool::new(false),
                        armed: AtomicBool::new(false),
                        base,
                        state: Mutex::default(),
                    });
                    tracing::info!(
                        "raw reflections armed: skipped LARP_RR_REFLECTION_BYPASS & car_paint_full patching; kept DESTROY aliased-tile double-free guard active"
                    );
                }
            } else {
                tracing::warn!("RR aliased-tile destroy prologue differs from retail while raw reflections are armed");
            }
        }
        return;
    }
    let mode = if settings_hooked && !rt_disabled {
        Mode::parse(std::env::var("LARP_RR_REFLECTION_BYPASS").ok().as_deref())
    } else {
        Mode::Off
    };
    let mut want_car_paint = larp_hle::settings::full_size_reflections() && !rt_disabled;
    if want_car_paint && larp_hle::settings::full_reflections() {
        tracing::info!(
            "full-size reflections: skipped (reflection_resolution=full already enables full-size reflections on all layers)"
        );
        larp_hle::settings::set_full_size_reflections_state(fsr_refl::SUPERSEDED);
        want_car_paint = false;
    }
    if mode == Mode::Off && !want_car_paint {
        return;
    }
    if hash != RETAIL || size < REQUIRED_SIZE {
        if want_car_paint {
            tracing::info!("full-size reflections: not for this game build (1.0.2.1 only), nothing changed");
            larp_hle::settings::set_full_size_reflections_state(fsr_refl::OTHER_BUILD);
        }
        if mode != Mode::Off {
            tracing::warn!("RR reflection bypass unavailable for this build");
        }
        return;
    }
    // SAFETY: neighboring retail reflection constants within the checked image.
    let stock = |offset: usize| unsafe { ((base + offset) as *const f32).read() };
    let rr_constants_ok = stock(0x06B4_DF40) == 0.05 && stock(0x06B4_DF48) == 8.0;
    let effective_mode = if mode != Mode::Off && rr_constants_ok {
        mode
    } else {
        if mode != Mode::Off {
            tracing::warn!("RR reflection controls differ from retail, leaving them unchanged");
        }
        Mode::Off
    };
    let high = base + PRESETS + PRESET_HIGH * PRESET_BYTES;
    if want_car_paint {
        // SAFETY: exact retail image (hash and size verified above); aligned `.data` reads.
        let (shifts, counts, ranges, switch) = unsafe {
            (
                *((high + PRESET_SHIFTS) as *const [u32; 3]),
                *((high + PRESET_COUNTS) as *const [u32; 2]),
                *((high + PRESET_RANGES) as *const [f32; 8]),
                *((base + UPSCALE) as *const u8),
            )
        };
        if shifts != HIGH_STOCK_SHIFTS
            || counts != HIGH_STOCK_COUNTS
            || ranges != HIGH_STOCK_RANGES
            || switch != 1
        {
            tracing::warn!(
                ?shifts,
                ?counts,
                ?ranges,
                switch,
                "full-size reflections: left out (GI High preset or upscale switch differs from retail 1.0.2.1)"
            );
            larp_hle::settings::set_full_size_reflections_state(fsr_refl::DIFFERS);
            want_car_paint = false;
        }
    }
    if effective_mode == Mode::Off && !want_car_paint {
        return;
    }
    // SAFETY: all three offsets are in the checked retail image.
    let matches = |offset: usize, code: &[u8]| unsafe {
        std::slice::from_raw_parts((base + offset) as *const u8, code.len()) == code
    };
    if !matches(RESET, RESET_ENTRY)
        || !matches(DESTROY, DESTROY_ENTRY)
        || unsafe { ((base + UPSCALE) as *const u8).read() } != 1
    {
        if want_car_paint {
            tracing::warn!("full-size reflections: left out (reflection setup/teardown prologue differs from retail)");
            larp_hle::settings::set_full_size_reflections_state(fsr_refl::DIFFERS);
        }
        if effective_mode != Mode::Off {
            tracing::warn!("RR reflection hooks differ from retail, bypass disabled");
        }
        return;
    }
    // Publish controls only after both hooks succeed. A partially installed
    // callback is inert. The loader verifies each whole prologue again.
    let hooks = || -> anyhow::Result<()> {
        // SAFETY: checked retail functions with position-independent entries,
        // mapped before title execution. No branch enters either prologue.
        // `RESET_ENTRY` is 9 pure push bytes with zero RIP-relative operands.
        unsafe {
            callhook::hook_entry(base + DESTROY, DESTROY_ENTRY, destroy)?;
            larp_loader::detour(
                base + RESET,
                RESET_ENTRY,
                &[],
                reset_detour as *const () as usize,
                &RESET_ORIG,
            )?;
        }
        Ok(())
    };
    if let Err(error) = hooks() {
        if want_car_paint {
            tracing::warn!(%error, "full-size reflections: left out (reflection hooks failed)");
            larp_hle::settings::set_full_size_reflections_state(fsr_refl::DIFFERS);
        }
        if effective_mode != Mode::Off {
            tracing::warn!(%error, "RR reflection hooks unavailable, bypass disabled");
        }
        return;
    }
    if want_car_paint {
        // SAFETY: `.data` is writable before title threads start; exact stock shifts verified above.
        unsafe { *((high + PRESET_SHIFTS) as *mut [u32; 3]) = HIGH_SHIFTS_CAR_PAINT };
        larp_hle::settings::set_full_size_reflections_state(fsr_refl::ACTIVE);
        tracing::info!(
            "full-size reflections: on (GI High car paint layer 0 full size [0, 1, 1], upscale flag cleared during setup; glass/water half size)"
        );
    }
    let controls = Controls {
        mode: effective_mode,
        car_paint_full: want_car_paint,
        upscale_off: AtomicBool::new(false),
        armed: AtomicBool::new(effective_mode == Mode::On),
        base,
        state: Mutex::default(),
    };
    if effective_mode == Mode::On {
        controls.guard_ranges();
    }
    let _ = CONTROLS.set(controls);
    tracing::info!(mode = ?effective_mode, car_paint_full = want_car_paint, "reflection reset and teardown hooks installed");
}

/// Direct Win64 wrapper detour for `RESET` (`0x141EEA9E0..0x141EED8E1`):
/// verified to take `(rcx = settings_block)` with no `xmm0..xmm5` or incoming
/// stack arguments and a single `void` `ret` at `0x141EEAA37`. Forwards `rcx..r9`
/// and preserves `rax` with balanced `CALL`/`RET` (safe for nested re-entry).
unsafe extern "win64" fn reset_detour(rcx: u64, rdx: u64, r8: u64, r9: u64) -> u64 {
    // SAFETY: `RESET_ORIG` is published with `Release` by `larp_loader::detour` before entry is patched.
    let orig: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RESET_ORIG.load(Ordering::Acquire)) };
    let Some(controls) = CONTROLS.get() else {
        return unsafe { orig(rcx, rdx, r8, r9) };
    };
    if larp_hle::beer::armed() {
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    if controls.car_paint_full {
        controls.sync_car_paint_upscale(rcx as usize);
    }
    let armed = controls.armed.load(Ordering::Relaxed);
    if armed {
        controls.begin_reset();
    }
    let ret = unsafe { orig(rcx, rdx, r8, r9) };
    if armed {
        controls.finish_reset(controls.mode.active());
    }
    ret
}

unsafe extern "C" fn destroy(_: *mut Regs) {
    if let Some(controls) = CONTROLS.get() {
        // Both slot pairs are released unconditionally by the retail
        // destructor. Auto may still be unarmed (SR, or RR unavailable).
        // Off and RT-disabled runs never install this callback.
        controls.clear_aliases();
    }
}

impl Controls {
    fn clear_aliases(&self) {
        // Only remove the first of two identical non-null handles. The title
        // still owns the second slot and frees it during normal teardown.
        for (a, b) in TILE_PAIRS {
            for i in 0..3 {
                let slot = |offset: usize| (self.base + offset + i * 8usize) as *mut u64;
                // SAFETY: checked retail arrays, three aligned handles each,
                // at entry to their owning teardown routine.
                unsafe {
                    let handle = slot(a).read_volatile();
                    if handle != 0 && handle == slot(b).read_volatile() {
                        slot(a).write_volatile(0);
                    }
                }
            }
        }
    }

    fn guard_ranges(&self) {
        // Keep valid ranges, including gi_ultra's existing medium remap.
        let repair = |offset: usize, replacement: [f32; 4]| {
            let ptr = (self.base + offset) as *mut [f32; 4];
            // SAFETY: the retail row and live vectors are inside REQUIRED_SIZE.
            unsafe {
                let v = ptr.read_volatile();
                if v[0] > 0.5 && (v[1] - v[0]).abs() < 1e-4 {
                    ptr.write_volatile(replacement);
                }
            }
        };
        for offset in [
            ULTRA + 0x60,
            ULTRA + 0x70,
            0x06B4_DF70,
            0x06B4_DF80,
            0x06B4_DF90,
        ] {
            repair(offset, [1.0, 2.0, 1.0, 1.0]);
        }
        for offset in [
            ULTRA + 0x80,
            ULTRA + 0x90,
            ULTRA + 0xA0,
            0x0876_E160,
            0x0876_E170,
            0x0876_E180,
        ] {
            repair(offset, [0.0, 0.25, 0.0, 0.0]);
        }
    }

    fn sync_car_paint_upscale(&self, rcx: usize) {
        // SAFETY: checked retail image at `self.base`; `rcx` is the setup's settings
        // block, read at `+0x58` only when `SETUP_ARMED` is 1.
        unsafe {
            if ((self.base + SETUP_ARMED) as *const u8).read_volatile() != 1 || rcx == 0 {
                return;
            }
            let preset = ((rcx + SETUP_PRESET) as *const i32).read_volatile().clamp(0, 3) as usize;
            let shifts = ((self.base + PRESETS + preset * PRESET_BYTES + PRESET_SHIFTS) as *const [u32; 3]).read_volatile();
            let switch = (self.base + UPSCALE) as *mut u8;
            if shifts[0] == 0 {
                switch.write_volatile(0);
                if !self.upscale_off.swap(true, Ordering::Relaxed) {
                    tracing::info!(preset, ?shifts, "reflections: layer 0 full size, upscale switch cleared");
                }
            } else if self.upscale_off.swap(false, Ordering::Relaxed) {
                switch.write_volatile(1);
                tracing::info!(preset, ?shifts, "reflections: layer 0 reduced again, upscale switch restored");
            }
        }
    }

    fn sync_resolution(&self) {
        // SAFETY: checked retail tier and byte switch. Ignore uninitialized tiers.
        unsafe {
            let tier = ((self.base + TIER) as *const i32).read_volatile();
            let flag = (self.base + UPSCALE) as *mut u8;
            let upscale = if self.car_paint_full && (0..=3).contains(&tier) {
                let shift0 = ((self.base + PRESETS + tier as usize * PRESET_BYTES + PRESET_SHIFTS) as *const u32)
                    .read_volatile();
                u8::from(shift0 != 0)
            } else {
                u8::from(tier != 3)
            };
            if (0..=3).contains(&tier) && flag.read_volatile() != upscale {
                flag.write_volatile(upscale);
            }
        }
    }

    fn begin_reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.resets == 0 {
            self.guard_ranges();
            self.sync_resolution();
            // Let reset start with native values even when it only updates
            // some fields. Capture the new tier's actual values on return.
            self.apply(&mut state.saved, false);
        }
        state.resets += 1;
    }

    fn finish_reset(&self, active: bool) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.resets -= 1;
        self.refresh(&mut state, active);
    }

    fn refresh(&self, state: &mut State, active: bool) {
        if state.resets == 0 {
            self.guard_ranges();
            self.sync_resolution();
            self.apply(&mut state.saved, active);
            if state.reported_active != active {
                tracing::info!(active, native = ?state.saved, "RR reflection bypass");
                state.reported_active = active;
            }
        }
    }

    fn apply(&self, saved: &mut Option<Settings>, active: bool) {
        let was_active = saved.is_some();
        if !active && !was_active {
            return;
        }
        let flag = (self.base + DENOISE) as *mut u8;
        let counts = COUNTS.map(|offset| (self.base + offset) as *mut i32);
        // SAFETY: install checked the mapped retail globals. This hook runs
        // at settings update or a reset boundary, with the state lock held.
        unsafe {
            let live = Settings {
                denoise: flag.read_volatile(),
                counts: counts.map(|p| p.read_volatile()),
            };
            let next = update(saved, live, active);
            for (i, p) in counts.into_iter().enumerate() {
                if live.counts[i] != next.counts[i] {
                    p.write_volatile(next.counts[i]);
                }
            }
            if live.denoise != next.denoise {
                flag.write_volatile(next.denoise);
            }
        }
    }
}

// The title can rewrite individual fields during a quality change. Keep
// those newer values, including on the update that restores native filtering.
fn update(saved: &mut Option<Settings>, live: Settings, active: bool) -> Settings {
    if let Some(previous) = saved {
        if live.denoise != RAW.denoise {
            previous.denoise = live.denoise;
        }
        for (i, value) in live.counts.into_iter().enumerate() {
            if value != RAW.counts[i] {
                previous.counts[i] = value;
            }
        }
    }
    if active {
        saved.get_or_insert(live);
        RAW
    } else {
        saved.take().unwrap_or(live)
    }
}

/// Called on the title's settings thread before the next frame is built.
/// Only a completed RR dispatch can authorize the next frame's bypass.
pub fn frame() {
    if larp_hle::beer::armed() {
        return;
    }
    let Some(controls) = CONTROLS.get() else {
        return;
    };
    let active = controls.mode.active();
    if active {
        controls.armed.store(true, Ordering::Relaxed);
    } else if !controls.armed.load(Ordering::Relaxed) {
        return;
    }
    let mut state = controls.state.lock().unwrap_or_else(|e| e.into_inner());
    controls.refresh(&mut state, active);
}

#[cfg(test)]
mod tests {
    use super::*;

    const STOCK: Settings = Settings {
        denoise: 1,
        counts: [8, 16, 2],
    };

    #[test]
    fn default_and_legacy_modes() {
        assert_eq!(Mode::parse(None), Mode::Auto);
        assert_eq!(Mode::parse(Some(" Auto ")), Mode::Auto);
        for v in ["on", "1", "true", "yes"] {
            assert_eq!(Mode::parse(Some(v)), Mode::On);
        }
        for v in ["off", "0", "false", "no", "invalid"] {
            assert_eq!(Mode::parse(Some(v)), Mode::Off);
        }
    }

    #[test]
    fn teardown_before_first_rr_evaluation_preserves_distinct_tiles() {
        let mut memory = [0u64; 16];
        let controls = Controls {
            mode: Mode::Auto,
            car_paint_full: false,
            upscale_off: AtomicBool::new(false),
            armed: AtomicBool::new(false),
            base: memory.as_mut_ptr() as usize - TILE_PAIRS[0].0,
            state: Mutex::default(),
        };
        memory.copy_from_slice(&[1, 2, 3, 9, 4, 5, 6, 9, 1, 0, 2, 9, 0, 5, 6, 9]);
        controls.clear_aliases();
        controls.clear_aliases();
        assert_eq!(memory, [0, 2, 3, 9, 4, 0, 0, 9, 1, 0, 2, 9, 0, 5, 6, 9]);
    }

    #[test]
    fn reset_and_teardown_use_the_retail_layout() {
        let mut memory = vec![0u64; (REQUIRED_SIZE - ULTRA) / 8];
        let base = memory.as_mut_ptr() as usize - ULTRA;
        let controls = Controls {
            mode: Mode::Auto,
            car_paint_full: false,
            upscale_off: AtomicBool::new(false),
            armed: AtomicBool::new(true),
            base,
            state: Mutex::default(),
        };
        let at = |offset: usize| base + offset;
        let tier = at(TIER) as *mut i32;
        let upscale = at(UPSCALE) as *mut u8;
        let flag = at(DENOISE) as *mut u8;
        let counts = COUNTS.map(|offset| at(offset) as *mut i32);
        let rough = at(ULTRA + 0x60) as *mut [f32; 4];
        let valid = at(ULTRA + 0x80) as *mut [f32; 4];
        let live = at(0x0876_E180) as *mut [f32; 4];
        // SAFETY: aligned offsets inside the test allocation on this thread.
        unsafe {
            tier.write(2);
            flag.write(1);
            for (ptr, n) in counts.into_iter().zip(STOCK.counts) {
                ptr.write(n);
            }
            rough.write([1.0; 4]);
            valid.write([0.75, 1.0, 0.75, 0.75]);
            controls.refresh(&mut controls.state.lock().unwrap(), true);
            assert_eq!(rough.read(), [1.0, 2.0, 1.0, 1.0]);
            assert_eq!(valid.read(), [0.75, 1.0, 0.75, 0.75]);
            assert_eq!(upscale.read(), 1);
            assert_eq!(flag.read(), 0);
            assert_eq!(counts.map(|p| p.read()), RAW.counts);
            controls.begin_reset();
            assert_eq!(counts.map(|p| p.read()), STOCK.counts);
            controls.begin_reset();
            tier.write(3);
            live.write([1.0; 4]);
            let changed = [1, 4, 3];
            for (ptr, n) in counts.into_iter().zip(changed) {
                ptr.write(n);
            }
            controls.finish_reset(true);
            controls.refresh(&mut controls.state.lock().unwrap(), true);
            assert_eq!(counts.map(|p| p.read()), changed);
            controls.finish_reset(true);
            assert_eq!(live.read(), [0.0, 0.25, 0.0, 0.0]);
            assert_eq!(upscale.read(), 0);
            assert_eq!(counts.map(|p| p.read()), RAW.counts);
            controls.refresh(&mut controls.state.lock().unwrap(), false);
            assert_eq!(counts.map(|p| p.read()), changed);
            assert_eq!(flag.read(), 1);
            tier.write(1);
            controls.refresh(&mut controls.state.lock().unwrap(), false);
            assert_eq!(upscale.read(), 1);
            for (a, b) in TILE_PAIRS {
                (at(a) as *mut [u64; 3]).write([11, 22, 33]);
                (at(b) as *mut [u64; 3]).write([11, 44, 33]);
            }
            controls.clear_aliases();
            for (a, b) in TILE_PAIRS {
                assert_eq!((at(a) as *const [u64; 3]).read(), [0, 22, 0]);
                assert_eq!((at(b) as *const [u64; 3]).read(), [11, 44, 33]);
            }
        }
    }

    #[test]
    fn fallback_restores_native_values_and_allows_reentry() {
        let mut saved = None;
        assert_eq!(update(&mut saved, STOCK, false), STOCK);
        for _ in 0..2 {
            assert_eq!(update(&mut saved, STOCK, true), RAW);
            assert_eq!(update(&mut saved, RAW, true), RAW);
            assert_eq!(update(&mut saved, RAW, false), STOCK);
            assert_eq!(saved, None);
        }
    }

    #[test]
    fn quality_changes_survive_fallback() {
        let mut saved = Some(STOCK);
        assert_eq!(
            update(
                &mut saved,
                Settings {
                    counts: [4, 1, 0],
                    ..RAW
                },
                true
            ),
            RAW
        );
        let live = Settings {
            counts: [1, 1, 3],
            ..RAW
        };
        assert_eq!(
            update(&mut saved, live, false),
            Settings {
                counts: [4, 16, 3],
                ..STOCK
            }
        );
    }

    #[test]
    fn car_paint_full_size_clears_upscale_at_high_and_coordinates_with_rr() {
        let mut memory = vec![0u64; (REQUIRED_SIZE - PRESETS) / 8];
        let base = memory.as_mut_ptr() as usize - PRESETS;
        let controls = Controls {
            mode: Mode::Auto,
            car_paint_full: true,
            upscale_off: AtomicBool::new(false),
            armed: AtomicBool::new(true),
            base,
            state: Mutex::default(),
        };
        let mut setup_cfg = [0i32; 32];
        // SAFETY: aligned offsets inside `memory` and `setup_cfg`.
        unsafe {
            // Low/Med stock [1,1,1], High patched [0,1,1], Ultra stock [0,0,0].
            for (preset, shifts) in [
                (0, [1u32, 1, 1]),
                (1, [1, 1, 1]),
                (2, HIGH_SHIFTS_CAR_PAINT),
                (3, [0, 0, 0]),
            ] {
                ((base + PRESETS + preset * PRESET_BYTES + PRESET_SHIFTS) as *mut [u32; 3]).write(shifts);
            }
            ((base + UPSCALE) as *mut u8).write(1);
            ((base + SETUP_ARMED) as *mut u8).write(1);
            // Setup at GI High (2) clears upscale flag.
            setup_cfg[SETUP_PRESET / 4] = 2;
            controls.sync_car_paint_upscale(setup_cfg.as_ptr() as usize);
            assert_eq!(((base + UPSCALE) as *const u8).read(), 0);
            // RR `sync_resolution` at tier 2 must keep upscale = 0 while `car_paint_full` is active.
            ((base + TIER) as *mut i32).write(2);
            controls.sync_resolution();
            assert_eq!(((base + UPSCALE) as *const u8).read(), 0);
            // Dropping to GI Medium (1) restores upscale = 1.
            setup_cfg[SETUP_PRESET / 4] = 1;
            controls.sync_car_paint_upscale(setup_cfg.as_ptr() as usize);
            assert_eq!(((base + UPSCALE) as *const u8).read(), 1);
            ((base + TIER) as *mut i32).write(1);
            controls.sync_resolution();
            assert_eq!(((base + UPSCALE) as *const u8).read(), 1);
        }
    }
}
