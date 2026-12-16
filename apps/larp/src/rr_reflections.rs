//! Experimental DLSS Ray Reconstruction reflection-denoiser bypass (`LARP_RR_REFLECTION_BYPASS=auto|on|off`)
//! and aliased reflection-tile double-free guard (`50-larp-nerr c2a97eb`, `2d931a1`).
//!
//! Uses the live reflection controls identified by sov87 and larp-frontier
//! (`7388fb4`, `crates/larp-hle/src/rtultra.rs`). Keeps native quality counts in
//! the table so a reset supplies fresh fallback values, and clears identical
//! aliased handles before the retail reflection destructor tears down both pairs.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_loader::callhook::{self, Regs};

const RETAIL: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const DENOISE: usize = 0x06B4_DF28; // u8
const COUNTS: [usize; 3] = [0x06B4_DF18, 0x06B4_DF1C, 0x06B4_E030]; // sample caps, spatial passes

// Retail reflection functions and globals from larp-frontier's rtultra.rs.
const RESET: usize = 0x01EE_A9E0;
const RESET_ENTRY: &[u8] = &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const DESTROY: usize = 0x0358_D170;
const DESTROY_ENTRY: &[u8] = &[
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];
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
    // Only the tuning/reset path depends on RR ever having run. The title
    // can alias reflection tiles before Auto has a single frame of history.
    armed: AtomicBool,
    base: usize,
    after_reset: usize,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    saved: Option<Settings>,
    resets: usize,
    reported_active: bool,
}

static CONTROLS: OnceLock<Controls> = OnceLock::new();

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

/// Installs retail reflection reset/teardown hooks for `LARP_RR_REFLECTION_BYPASS`.
///
/// # Safety
/// The original image with this hash is mapped writable in `.data` for the
/// lifetime of the settings hook. No title thread has started yet.
pub unsafe fn install(hash: &str, base: usize, size: usize) {
    let mode = Mode::parse(std::env::var("LARP_RR_REFLECTION_BYPASS").ok().as_deref());
    if mode == Mode::Off || env_disables_rt() {
        return;
    }
    if hash != RETAIL || size < REQUIRED_SIZE {
        tracing::warn!("RR reflection bypass unavailable for this build");
        return;
    }
    // SAFETY: neighboring retail reflection constants within the checked image.
    let stock = |offset: usize| unsafe { ((base + offset) as *const f32).read() };
    if stock(0x06B4_DF40) != 0.05 || stock(0x06B4_DF48) != 8.0 {
        tracing::warn!("RR reflection controls differ from retail, leaving them unchanged");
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
        tracing::warn!("RR reflection hooks differ from retail, bypass disabled");
        return;
    }
    // Publish controls only after both hooks succeed. A partially installed
    // callback is inert. The loader verifies each whole prologue again.
    let hooks = || -> anyhow::Result<usize> {
        let stub = callhook::after_stub(reset_finished)?;
        // SAFETY: checked retail functions with position-independent entries,
        // mapped before title execution. No branch enters either prologue.
        unsafe {
            callhook::hook_entry(base + DESTROY, DESTROY_ENTRY, destroy)?;
            callhook::hook_entry(base + RESET, RESET_ENTRY, reset_started)?;
        }
        Ok(stub)
    };
    let after_reset = match hooks() {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "RR reflection hooks unavailable, bypass disabled");
            return;
        }
    };
    let controls = Controls {
        mode,
        armed: AtomicBool::new(mode == Mode::On),
        base,
        after_reset,
        state: Mutex::default(),
    };
    if mode == Mode::On {
        controls.guard_ranges();
    }
    let _ = CONTROLS.set(controls);
    tracing::info!(?mode, "RR reflection reset and teardown hooks installed");
}

thread_local! {
    static RETURNS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn reset_started(regs: *mut Regs) {
    let Some(controls) = CONTROLS.get() else {
        return;
    };
    if !controls.armed.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: loader supplies the saved registers at function entry.
    let regs = unsafe { &mut *regs };
    RETURNS.with(|stack| stack.borrow_mut().push(regs.ret));
    regs.ret = controls.after_reset as u64;
    controls.begin_reset();
}

unsafe extern "C" fn reset_finished(_: u64, slot: *mut u64) {
    let Some(address) = RETURNS.with(|stack| stack.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: after_stub supplies the return slot for this invocation.
    unsafe { slot.write(address) };
    if let Some(controls) = CONTROLS.get() {
        controls.finish_reset(controls.mode.active());
    }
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

    fn sync_resolution(&self) {
        // SAFETY: checked retail tier and byte switch. Ignore uninitialized tiers.
        unsafe {
            let tier = ((self.base + TIER) as *const i32).read_volatile();
            let flag = (self.base + UPSCALE) as *mut u8;
            let upscale = u8::from(tier != 3);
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
            armed: AtomicBool::new(false),
            base: memory.as_mut_ptr() as usize - TILE_PAIRS[0].0,
            after_reset: 0,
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
            armed: AtomicBool::new(true),
            base,
            after_reset: 0,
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
}
