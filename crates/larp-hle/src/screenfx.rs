//! Zero-shader-recompile screen effects toggle (ported from jaxe, GPL-3.0-or-later):
//! build 1.0.2.1 only (`vignette`, `film_grain`, `lens_flares`).
//!
//! Once a frame the title builds its post-processing settings from the frame's
//! time-of-day values (`VALUES`) and requested vignettes (`VIGNETTE_TABLES`).
//! Redirecting that single call neutralizes disabled effects before the builder
//! runs and restores the original values on return, so toggling takes effect
//! immediately with zero shader or PSO recompilation.
//!
//! All effects default ON (`OFF = [false; 3]`, matching stock visuals). Set
//! `LARP_SCREENFX_VIGNETTE=0|off`, `LARP_SCREENFX_GRAIN=0|off`, or
//! `LARP_SCREENFX_FLARES=0|off` (or call [`set`] live) to disable individually.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// `0x14162dda4: call 0x14162ddb0`, the post-processing settings builder.
const BUILD_CALL_SITE: usize = 0x0162_dda4;
const BUILDER: usize = 0x0162_ddb0;
/// The frame's values, one `f32` a variable, by the variable's index.
const VALUES: usize = 0x0ab4_8d40;
/// The vignettes asked for: two tables, each four entries of 0x40 bytes from +0x10.
const VIGNETTE_TABLES: [usize; 2] = [0x0765_9a80, 0x0765_9b90];

/// Variables as `(first index, count, neutral value)`.
type Neutral = (usize, usize, f32);

const VIGNETTE: &[Neutral] = &[
    // postfx_vignette_intensity
    (0x2e5, 1, 0.0),
    // Top-to-bottom screen gradient colours and factors
    (0x2af, 9, 1.0),
    (0x2bb, 6, 1.0),
    // Side-to-side screen gradient colours and factors
    (0x2c5, 9, 1.0),
    (0x2d1, 6, 1.0),
];

/// `postfx_noise`.
const FILM_GRAIN: &[Neutral] = &[(0x28f, 1, 0.0)];
/// `postfx_lens_flares_intensity`.
const LENS_FLARES: &[Neutral] = &[(0x33c, 1, 0.0)];

/// A screen effect of the title's with a live toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Vignette,
    FilmGrain,
    LensFlares,
}

impl Effect {
    pub const ALL: [Effect; 3] = [Effect::Vignette, Effect::FilmGrain, Effect::LensFlares];

    const fn neutral(self) -> &'static [Neutral] {
        match self {
            Effect::Vignette => VIGNETTE,
            Effect::FilmGrain => FILM_GRAIN,
            Effect::LensFlares => LENS_FLARES,
        }
    }
}

/// Whether each effect is disabled, indexed by [`Effect`]. Default: all drawn (`false`).
static OFF: [AtomicBool; 3] = [AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)];
static BASE: AtomicUsize = AtomicUsize::new(0);
static RETURN_STUB: AtomicUsize = AtomicUsize::new(0);

type Dropped = (u64, f32);

struct UnderWay {
    back: u64,
    values: Vec<(usize, f32)>,
    vignettes: Option<[[Dropped; 4]; 2]>,
}

thread_local! {
    static UNDER_WAY: RefCell<UnderWay> = const { RefCell::new(UnderWay { back: 0, values: Vec::new(), vignettes: None }) };
}

/// Disables (`off == true`) or restores (`off == false`) a screen effect live.
pub fn set(effect: Effect, off: bool) {
    OFF[effect as usize].store(off, Ordering::Release);
}

/// Whether an effect is currently disabled.
pub fn is_off(effect: Effect) -> bool {
    OFF[effect as usize].load(Ordering::Acquire)
}

fn left_out(off: [bool; 3]) -> impl Iterator<Item = Effect> {
    Effect::ALL.into_iter().filter(move |&e| off[e as usize])
}

unsafe fn neutralise(values: *mut f32, neutral: &[Neutral], saved: &mut Vec<(usize, f32)>) {
    for &(first, count, to) in neutral {
        for index in first..first + count {
            // SAFETY: caller ensures `values` holds every named index.
            unsafe {
                saved.push((index, values.add(index).read()));
                values.add(index).write(to);
            }
        }
    }
}

unsafe fn put_back(values: *mut f32, saved: &mut Vec<(usize, f32)>) {
    while let Some((index, was)) = saved.pop() {
        // SAFETY: caller ensures `values` holds every saved index.
        unsafe { values.add(index).write(was) };
    }
}

unsafe fn drop_vignettes(table: *mut u8) -> [Dropped; 4] {
    let mut were = [(0, 0.0); 4];
    for (n, was) in were.iter_mut().enumerate() {
        // SAFETY: the four entries lie inside the 0x110-byte vignette table.
        unsafe {
            let entry = table.add(0x10 + n * 0x40);
            *was = (
                entry.add(0x18).cast::<u64>().read_unaligned(),
                entry.add(0x30).cast::<f32>().read_unaligned(),
            );
            entry.add(0x18).cast::<u64>().write_unaligned(0);
            entry.add(0x30).cast::<f32>().write_unaligned(0.0);
        }
    }
    were
}

unsafe fn restore_vignettes(table: *mut u8, were: &[Dropped; 4]) {
    for (n, &(enabled, strength)) in were.iter().enumerate() {
        // SAFETY: the four entries lie inside the 0x110-byte vignette table.
        unsafe {
            let entry = table.add(0x10 + n * 0x40);
            entry.add(0x18).cast::<u64>().write_unaligned(enabled);
            entry.add(0x30).cast::<f32>().write_unaligned(strength);
        }
    }
}

unsafe extern "C" fn building(regs: *mut Regs) {
    let off = Effect::ALL.map(is_off);
    let base = BASE.load(Ordering::Acquire);
    let values = (base + VALUES) as *mut f32;
    let stub = RETURN_STUB.load(Ordering::Acquire);
    if off == [false; 3] || stub == 0 {
        return;
    }
    UNDER_WAY.with_borrow_mut(|under_way| {
        // SAFETY: build-checked title array and tables; `regs` is callhook's saved frame.
        unsafe {
            for effect in left_out(off) {
                neutralise(values, effect.neutral(), &mut under_way.values);
            }
            if off[Effect::Vignette as usize] {
                under_way.vignettes = Some(VIGNETTE_TABLES.map(|table| drop_vignettes((base + table) as *mut u8)));
            }
            under_way.back = (*regs).ret;
            (*regs).ret = stub as u64;
        }
    });
}

unsafe extern "C" fn built(_rax: u64, back_to: *mut u64) {
    UNDER_WAY.with_borrow_mut(|under_way| {
        let base = BASE.load(Ordering::Acquire);
        // SAFETY: restores what `building` saved on this thread.
        unsafe {
            put_back((base + VALUES) as *mut f32, &mut under_way.values);
            if let Some(were) = under_way.vignettes.take() {
                for (table, were) in VIGNETTE_TABLES.into_iter().zip(&were) {
                    restore_vignettes((base + table) as *mut u8, were);
                }
            }
            *back_to = under_way.back;
        }
    });
}

fn env_is_off(var: &str) -> bool {
    matches!(
        std::env::var(var).ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Applies optional `LARP_SCREENFX_{VIGNETTE,GRAIN,FLARES}=0|off` overrides (all ON by default).
pub fn apply_env() {
    if env_is_off("LARP_SCREENFX_VIGNETTE") {
        set(Effect::Vignette, true);
    }
    if env_is_off("LARP_SCREENFX_GRAIN") {
        set(Effect::FilmGrain, true);
    }
    if env_is_off("LARP_SCREENFX_FLARES") {
        set(Effect::LensFlares, true);
    }
}

/// Redirects the post-processing builder call on build 1.0.2.1 (`blake3_hex`).
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    apply_env();
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::debug!("screen effects: not build 1.0.2.1; hook skipped");
        return;
    }
    let stub = match callhook::after_stub(built) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "screen effects: no return stub; hook skipped");
            return;
        }
    };
    BASE.store(base, Ordering::Release);
    RETURN_STUB.store(stub, Ordering::Release);
    // SAFETY: caller guarantees mapped image before title threads start; call bytes verified.
    match unsafe { callhook::redirect_call(base + BUILD_CALL_SITE, base + BUILDER, building) } {
        Ok(()) => tracing::info!("screen effects: zero-recompile hook installed (vignette, film grain, lens flares)"),
        Err(e) => tracing::warn!(error = %e, "screen effects: not hooked"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values() -> Vec<f32> {
        (0..0x580).map(|i| i as f32 * 0.25 + 3.0).collect()
    }

    #[test]
    fn only_vignette_values_change_and_all_come_back() {
        let before = values();
        let mut now = before.clone();
        let mut saved = Vec::new();
        unsafe { neutralise(now.as_mut_ptr(), VIGNETTE, &mut saved) };
        assert_eq!(before.iter().zip(&now).filter(|(a, b)| a != b).count(), 31);
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
        assert!(saved.is_empty());
    }

    #[test]
    fn each_effect_changes_disjoint_variables_and_restores_cleanly() {
        let before = values();
        let mut changed_by_any = Vec::new();
        for effect in Effect::ALL {
            let mut now = before.clone();
            let mut saved = Vec::new();
            unsafe { neutralise(now.as_mut_ptr(), effect.neutral(), &mut saved) };
            let changed: Vec<usize> = (0..now.len()).filter(|&i| now[i] != before[i]).collect();
            assert!(!changed.is_empty(), "{effect:?} changes nothing");
            for i in &changed {
                assert!(!changed_by_any.contains(i), "{effect:?} shares variable {i:#x}");
            }
            changed_by_any.extend(changed);
            unsafe { put_back(now.as_mut_ptr(), &mut saved) };
            assert_eq!(now, before, "{effect:?}");
        }
    }

    #[test]
    fn vignette_table_drops_and_restores() {
        let mut table: Vec<u8> = (0..0x110u32).map(|i| (i * 7 + 1) as u8).collect();
        let before = table.clone();
        let were = unsafe { drop_vignettes(table.as_mut_ptr()) };
        assert_ne!(table, before);
        unsafe { restore_vignettes(table.as_mut_ptr(), &were) };
        assert_eq!(table, before);
        assert_eq!(left_out([false; 3]).count(), 0);
    }
}
