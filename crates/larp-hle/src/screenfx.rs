//! Zero-shader-recompile screen effects toggle (ported from jaxe, GPL-3.0-or-later):
//! build 1.0.2.1 only (`vignette`, `film_grain`, `lens_flares`, `chromatic_aberration`).
//!
//! Once a frame the title builds its post-processing settings from the frame's
//! time-of-day values (`VALUES`) and requested vignettes (`VIGNETTE_TABLES`).
//! Redirecting that single call neutralizes disabled effects before the builder
//! runs and restores the original values on return, so toggling takes effect
//! immediately with zero shader or PSO recompilation.
//!
//! Entries exceeding [`FADE_SKIP_ABOVE`] (`5.0`) are left untouched so cutscene
//! fade-to-black and screen transition pulses are never stripped or broken.
//!
//! All effects default ON (`OFF = [false; 4]`, matching stock visuals). Set
//! `LARP_SCREENFX_VIGNETTE=0|off`, `LARP_SCREENFX_GRAIN=0|off`,
//! `LARP_SCREENFX_FLARES=0|off`, or `LARP_SCREENFX_CA=0|off` (or call [`set`]
//! live) to disable individually.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The first 16 hex digits of build 1.0.2.1's BLAKE3 hash.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// `0x14162dda4: call 0x14162ddb0`, the post-processing settings builder.
/// Verified against `game_scarlett_master.exe` 1.0.2.1:
/// - Caller `0x14162dda0`: `sub rsp, 0x28; call 0x14162ddb0; mov al, 1; add rsp, 0x28; ret`
/// - Callee `0x14162ddb0..0x14163075b` (`UNWIND_INFO` `flags = 0`, single `ret` at `0x141630544`):
///   0-arg `void` builder with no incoming stack arguments or `xmm0..xmm5` inputs.
const BUILD_CALL_SITE: usize = 0x0162_dda4;
const BUILD_CALL_OLD: [u8; 5] = [0xE8, 0x07, 0x00, 0x00, 0x00];
const BUILDER: usize = 0x0162_ddb0;
/// The frame's values, one `f32` a variable, by the variable's index.
const VALUES: usize = 0x0ab4_8d40;
/// The vignettes asked for: two tables, each four entries of 0x40 bytes from +0x10.
const VIGNETTE_TABLES: [usize; 2] = [0x0765_9a80, 0x0765_9b90];

/// Fade-to-black / transition protection threshold: values strictly above `5.0`
/// are never neutralized so cutscene transitions remain intact.
pub const FADE_SKIP_ABOVE: f32 = 5.0;

/// Variables as `(first index, count, neutral value, optional skip_above guard)`.
#[derive(Debug, Clone, Copy)]
struct Neutral {
    first: usize,
    count: usize,
    to: f32,
    skip_above: Option<f32>,
}

const fn rule(first: usize, count: usize, to: f32) -> Neutral {
    Neutral {
        first,
        count,
        to,
        skip_above: Some(FADE_SKIP_ABOVE),
    }
}

const VIGNETTE: &[Neutral] = &[
    // postfx_vignette_intensity
    rule(0x2e5, 1, 0.0),
    // Vignette bloom intensity (index 649 / 0x289)
    rule(649, 1, 0.0),
    // Top-to-bottom screen gradient colours and factors
    rule(0x2af, 9, 1.0),
    rule(0x2bb, 6, 1.0),
    // Side-to-side screen gradient colours and factors
    rule(0x2c5, 9, 1.0),
    rule(0x2d1, 6, 1.0),
];

/// `postfx_noise`.
const FILM_GRAIN: &[Neutral] = &[rule(0x28f, 1, 0.0)];
/// `postfx_lens_flares_intensity`.
const LENS_FLARES: &[Neutral] = &[rule(0x33c, 1, 0.0)];
/// Chromatic aberration (indices `822..=823` / `0x336..=0x337`).
const CHROMATIC_ABERRATION: &[Neutral] = &[rule(822, 2, 0.0)];

/// A screen effect of the title's with a live toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Vignette,
    FilmGrain,
    LensFlares,
    ChromaticAberration,
}

impl Effect {
    pub const ALL: [Effect; 4] = [
        Effect::Vignette,
        Effect::FilmGrain,
        Effect::LensFlares,
        Effect::ChromaticAberration,
    ];

    const fn neutral(self) -> &'static [Neutral] {
        match self {
            Effect::Vignette => VIGNETTE,
            Effect::FilmGrain => FILM_GRAIN,
            Effect::LensFlares => LENS_FLARES,
            Effect::ChromaticAberration => CHROMATIC_ABERRATION,
        }
    }
}

/// Total distinct `f32` entries across all [`Effect::ALL`] tables (32 + 1 + 1 + 2).
const MAX_SAVED_VALUES: usize = 36;

/// Whether each effect is disabled, indexed by [`Effect`]. Default: all drawn (`false`).
static OFF: [AtomicBool; 4] = [
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
    AtomicBool::new(false),
];
static BASE: AtomicUsize = AtomicUsize::new(0);

type Dropped = (u64, f32);

struct SavedState {
    values: Vec<(usize, f32)>,
    vignettes: Option<[[Dropped; 4]; 2]>,
}

thread_local! {
    /// Reusable scratch buffer for [`SavedState::values`]; taken out of TLS across
    /// the wrapped call via `Cell::take` so re-entrant calls never alias or panic
    /// and each nested frame keeps its own LIFO [`SavedState`] on the call stack.
    static UNDER_WAY: Cell<Vec<(usize, f32)>> = const { Cell::new(Vec::new()) };
}

/// Disables (`off == true`) or restores (`off == false`) a screen effect live.
pub fn set(effect: Effect, off: bool) {
    OFF[effect as usize].store(off, Ordering::Release);
}

/// Whether an effect is currently disabled.
pub fn is_off(effect: Effect) -> bool {
    OFF[effect as usize].load(Ordering::Acquire)
}

fn left_out(off: [bool; 4]) -> impl Iterator<Item = Effect> {
    Effect::ALL.into_iter().filter(move |&e| off[e as usize])
}

unsafe fn neutralise(values: *mut f32, neutral: &[Neutral], saved: &mut Vec<(usize, f32)>) {
    for item in neutral {
        for index in item.first..item.first + item.count {
            // SAFETY: caller ensures `values` holds every named index.
            unsafe {
                let was = values.add(index).read();
                if let Some(limit) = item.skip_above
                    && was > limit
                {
                    continue;
                }
                saved.push((index, was));
                values.add(index).write(item.to);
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

unsafe fn enter_build(values: *mut f32, vignette_tables: [*mut u8; 2], off: [bool; 4]) -> SavedState {
    let mut saved = UNDER_WAY.try_with(Cell::take).unwrap_or_default();
    saved.clear();
    // Reserve before touching title memory so OOM cannot leave half-neutralised state.
    saved.reserve(MAX_SAVED_VALUES);
    // SAFETY: caller guarantees `values` and `vignette_tables` are valid mapped title buffers.
    unsafe {
        for effect in left_out(off) {
            neutralise(values, effect.neutral(), &mut saved);
        }
        let vignettes = off[Effect::Vignette as usize]
            .then(|| vignette_tables.map(|table| drop_vignettes(table)));
        SavedState {
            values: saved,
            vignettes,
        }
    }
}

unsafe fn exit_build(values: *mut f32, vignette_tables: [*mut u8; 2], mut saved: SavedState) {
    // SAFETY: restores the exact values and vignette entries captured by `enter_build`.
    unsafe {
        put_back(values, &mut saved.values);
        if let Some(were) = saved.vignettes.take() {
            for (table, were) in vignette_tables.into_iter().zip(&were) {
                restore_vignettes(table, were);
            }
        }
    }
    let _ = UNDER_WAY.try_with(|slot| slot.set(saved.values));
}

/// Direct Win64 call-site wrapper for `0x14162DDA4 -> 0x14162DDB0`: forwards
/// `rcx..r9` and preserves `rax` with balanced `CALL`/`RET` (zero RSB poisoning).
/// Each nested invocation saves/restores its own stack-local [`SavedState`] in
/// LIFO order, and Rust work is wrapped in `catch_unwind` so no panic ever
/// unwinds across the `extern "win64"` boundary.
unsafe extern "win64" fn builder_wrapper(rcx: u64, rdx: u64, r8: u64, r9: u64) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: `BASE` is published with `Release` before `call_site` patches `BUILD_CALL_SITE`.
    let orig: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(base + BUILDER) };
    let off = Effect::ALL.map(is_off);
    if off == [false; 4] || base == 0 {
        // SAFETY: verified 0-arg `void` builder at `0x14162DDB0`.
        return unsafe { orig(rcx, rdx, r8, r9) };
    }
    let values = (base + VALUES) as *mut f32;
    let tables = VIGNETTE_TABLES.map(|table| (base + table) as *mut u8);
    let saved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: build-checked title `VALUES` array and `VIGNETTE_TABLES`.
        unsafe { enter_build(values, tables, off) }
    }))
    .ok();
    // SAFETY: invoke title builder outside `catch_unwind` with balanced `CALL`/`RET`.
    let ret = unsafe { orig(rcx, rdx, r8, r9) };
    if let Some(saved) = saved {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: restores what `enter_build` saved for this frame.
            unsafe { exit_build(values, tables, saved) };
        }));
    }
    ret
}

fn env_is_off(var: &str) -> bool {
    matches!(
        std::env::var(var).ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Applies optional `LARP_SCREENFX_{VIGNETTE,GRAIN,FLARES,CA}=0|off` overrides (all ON by default).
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
    if env_is_off("LARP_SCREENFX_CA") {
        set(Effect::ChromaticAberration, true);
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
    BASE.store(base, Ordering::Release);
    // SAFETY: caller guarantees mapped image before title threads start; `call_site`
    // verifies the exact 5-byte `call rel32` encoding before writing, and `BASE` is
    // already published with `Release`.
    match unsafe {
        larp_loader::call_site(
            base + BUILD_CALL_SITE,
            &BUILD_CALL_OLD,
            builder_wrapper as *const () as usize,
        )
    } {
        Ok(()) => tracing::info!(
            "screen effects: zero-recompile hook installed (vignette+bloom, film grain, lens flares, CA)"
        ),
        Err(e) => tracing::warn!(error = %e, "screen effects: not hooked"),
    }
    // SAFETY: same mapped image before title threads start; opt-in default OFF and fail-closed.
    unsafe { crate::timecycle::install(blake3_hex, base) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values() -> Vec<f32> {
        // Strictly in `[1.25, 2.75]`: distinct from 0.0/1.0 and below `FADE_SKIP_ABOVE` (5.0).
        (0..0x580).map(|i| (i % 16) as f32 * 0.1 + 1.25).collect()
    }

    #[test]
    fn only_vignette_values_change_and_all_come_back() {
        let before = values();
        let mut now = before.clone();
        let mut saved = Vec::new();
        unsafe { neutralise(now.as_mut_ptr(), VIGNETTE, &mut saved) };
        assert_eq!(before.iter().zip(&now).filter(|(a, b)| a != b).count(), 32);
        assert_eq!(now[649], 0.0, "vignette bloom index 649 must be neutralized");
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
        assert!(saved.is_empty());
    }

    #[test]
    fn chromatic_aberration_and_vignette_bloom_indices_work() {
        let before = values();
        let mut now = before.clone();
        let mut saved = Vec::new();
        unsafe { neutralise(now.as_mut_ptr(), CHROMATIC_ABERRATION, &mut saved) };
        let changed: Vec<usize> = (0..now.len()).filter(|&i| now[i] != before[i]).collect();
        assert_eq!(changed, vec![822, 823]);
        assert_eq!(now[822], 0.0);
        assert_eq!(now[823], 0.0);
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
    }

    #[test]
    fn fade_to_black_values_above_five_are_preserved() {
        let mut now = values();
        now[0x2e5] = 5.0; // exact threshold is neutralized
        now[649] = 5.01; // above threshold is preserved
        now[822] = 10.0; // fade-to-black transition preserved
        now[823] = 2.0; // normal CA value neutralized
        let before = now.clone();
        let mut saved = Vec::new();
        unsafe {
            neutralise(now.as_mut_ptr(), VIGNETTE, &mut saved);
            neutralise(now.as_mut_ptr(), CHROMATIC_ABERRATION, &mut saved);
        }
        assert_eq!(now[0x2e5], 0.0);
        assert_eq!(now[649], 5.01);
        assert_eq!(now[822], 10.0);
        assert_eq!(now[823], 0.0);
        unsafe { put_back(now.as_mut_ptr(), &mut saved) };
        assert_eq!(now, before);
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
        assert_eq!(left_out([false; 4]).count(), 0);
    }

    #[test]
    fn build_call_old_targets_builder() {
        assert_eq!(BUILD_CALL_OLD[0], 0xE8);
        let rel = i32::from_le_bytes(BUILD_CALL_OLD[1..].try_into().unwrap());
        assert_eq!((BUILD_CALL_SITE as i64 + 5 + i64::from(rel)) as usize, BUILDER);
        let total: usize = Effect::ALL
            .iter()
            .flat_map(|e| e.neutral().iter().map(|n| n.count))
            .sum();
        assert_eq!(total, MAX_SAVED_VALUES);
    }

    #[test]
    fn reentrant_enter_and_exit_build_restores_lifo() {
        let before_vals = values();
        let mut vals = before_vals.clone();
        let before_t0: Vec<u8> = (0..0x110u32).map(|i| (i * 5 + 3) as u8).collect();
        let before_t1: Vec<u8> = (0..0x110u32).map(|i| (i * 11 + 9) as u8).collect();
        let mut t0 = before_t0.clone();
        let mut t1 = before_t1.clone();
        let tables = [t0.as_mut_ptr(), t1.as_mut_ptr()];

        // Outer call disables vignette + grain.
        let outer = unsafe { enter_build(vals.as_mut_ptr(), tables, [true, true, false, false]) };
        let mid_vals = vals.clone();
        assert_eq!(vals[0x2e5], 0.0);
        assert_eq!(vals[649], 0.0);
        assert_eq!(vals[0x28f], 0.0);
        assert_eq!(vals[0x33c], before_vals[0x33c]);
        assert_eq!(vals[822], before_vals[822]);

        // Nested re-entrant call disables vignette + lens flares + CA while outer is live.
        let inner = unsafe { enter_build(vals.as_mut_ptr(), tables, [true, false, true, true]) };
        assert_eq!(vals[0x33c], 0.0);
        assert_eq!(vals[822], 0.0);
        assert_eq!(vals[823], 0.0);
        unsafe { exit_build(vals.as_mut_ptr(), tables, inner) };
        assert_eq!(vals, mid_vals, "inner exit must restore outer's neutralised view");

        // Outer exit restores the original frame values and vignette tables intact.
        unsafe { exit_build(vals.as_mut_ptr(), tables, outer) };
        assert_eq!(vals, before_vals);
        assert_eq!(t0, before_t0);
        assert_eq!(t1, before_t1);
    }

    #[test]
    fn call_site_wrapper_preserves_args_return_and_restores_state() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };

        // Reserve a virtual slice matching the real build RVAs and commit only needed pages.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 0x0ac0_0000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        unsafe {
            assert!(!VirtualAlloc(((base + BUILD_CALL_SITE) & !0xfff) as _, 0x1000, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
            assert!(!VirtualAlloc(((base + VALUES) & !0xfff) as _, 0x2000, MEM_COMMIT, PAGE_READWRITE).is_null());
            for t in VIGNETTE_TABLES {
                assert!(!VirtualAlloc(((base + t) & !0xfff) as _, 0x1000, MEM_COMMIT, PAGE_READWRITE).is_null());
            }
            // Caller at +0x162dda0: sub rsp, 0x28; call +7 (builder); add rsp, 0x28; ret
            let caller = (base + BUILD_CALL_SITE - 4) as *mut u8;
            let caller_bytes: [u8; 14] = [
                0x48, 0x83, 0xEC, 0x28,
                0xE8, 0x07, 0x00, 0x00, 0x00,
                0x48, 0x83, 0xC4, 0x28,
                0xC3,
            ];
            std::ptr::copy_nonoverlapping(caller_bytes.as_ptr(), caller, caller_bytes.len());
            // Builder at +0x162ddb0: mov rax, rcx; xor rax, rdx; add rax, r8; add rax, r9; ret
            let builder = (base + BUILDER) as *mut u8;
            let builder_bytes: [u8; 13] = [
                0x48, 0x89, 0xC8,
                0x48, 0x31, 0xD0,
                0x4C, 0x01, 0xC0,
                0x4C, 0x01, 0xC8,
                0xC3,
            ];
            std::ptr::copy_nonoverlapping(builder_bytes.as_ptr(), builder, builder_bytes.len());
            ((base + VALUES) as *mut f32).add(0x28f).write(0.75);

            BASE.store(base, Ordering::Release);
            set(Effect::FilmGrain, true);
            larp_loader::call_site(base + BUILD_CALL_SITE, &BUILD_CALL_OLD, builder_wrapper as *const () as usize)
                .expect("call_site");

            let f: unsafe extern "win64" fn(u64, u64, u64, u64) -> u64 = std::mem::transmute(caller);
            let got = f(0x11, 0x03, 0x100, 0x2000);
            assert_eq!(got, (0x11 ^ 0x03) + 0x100 + 0x2000);
            assert_eq!(((base + VALUES) as *const f32).add(0x28f).read(), 0.75);

            for e in Effect::ALL {
                set(e, false);
            }
            BASE.store(0, Ordering::Release);
            let _ = VirtualFree(base as _, 0, MEM_RELEASE);
        }
    }
}
