//! Opt-in, fail-closed `CTimecycle` modifier dials (PEG-24, retail build
//! `1.0.2.1` only):
//!
//! Hooks `TC_ApplyAllModifiers` (`0x0049_4CA0`), which writes the frame's
//! timecycle `f32` table at `VALUES_RVA` (`0x0AB4_8D40`), after verifying the
//! build digest prefix, the 9-byte position-independent entry prologue, and
//! the 16-byte `.rdata` signature at `0x065D_9A20`.
//!
//! **ALL DIALS DEFAULT OFF** — zero title bytes are patched and zero visuals
//! change unless at least one dial is explicitly opted in via environment:
//! - `LARP_TC_WATER_REFRACT2`: Water 2nd Refraction (index `1252`).
//!   `1`/`on` sets `1.0`; explicit finite float clamps to `0.0..=4.0`.
//! - `LARP_TC_SMOOTH_SLOD`: Smooth SLOD Fade (indices `1392..=1393`).
//!   `1`/`on` sets `(1.0, 1.0)`; explicit `v` or `a,b` clamps to `0.0..=10.0`.
//! - `LARP_TC_GI_BOUNCE`: GI Probe Bounce (indices `41`, `119..=121`).
//!   `1`/`on` scales existing values by `1.25`; explicit finite float `k`
//!   scales by `k.clamp(0.0, 4.0)`.
//!
//! **HAZARD GUARD:** NEVER touch `0x06B4_DF60` (roughness override breaks
//! GI High `Q2`!).

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// First 16 hex digits of supported retail build `1.0.2.1`'s BLAKE3 digest.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

/// `TC_ApplyAllModifiers` (`0x140494CA0`, verified 44-byte 0-arg `void` routine).
/// First 9 bytes are whole, position-independent instructions:
/// `push rsi; sub rsp, 0x20; xor ecx, ecx; xor esi, esi`.
const TC_APPLY_RVA: usize = 0x0049_4CA0;
const TC_APPLY_ENTRY: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x20, 0x31, 0xC9, 0x31, 0xF6];

/// Fail-closed `.rdata` signature verified read-only before patching `TC_ApplyAllModifiers`.
const TC_CHECK_RVA: usize = 0x065D_9A20;
const TC_CHECK_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x36, 0xE5, 0x32, 0xEB,
    0x0A, 0xD7, 0x63, 0x3F, 0x04, 0x00, 0x00, 0x00,
];

/// Frame timecycle `f32` values array (`screenfx::VALUES`).
const VALUES_RVA: usize = 0x0AB4_8D40;

/// Water 2nd Refraction timecycle index.
pub const WATER_REFRACT2_INDEX: usize = 1252;
/// Smooth SLOD Fade timecycle indices (inclusive).
pub const SMOOTH_SLOD_INDICES: [usize; 2] = [1392, 1393];
/// GI Probe Bounce timecycle indices (scalar + RGB).
pub const GI_BOUNCE_INDICES: [usize; 4] = [41, 119, 120, 121];

/// Sentinel bit pattern encoding "dial disabled" (distinct from any valid float
/// override/scale because `NaN` is never a valid dial setting).
const OFF_BITS: u32 = u32::MAX;

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG: AtomicUsize = AtomicUsize::new(0);

static WATER_REFRACT2: AtomicU32 = AtomicU32::new(OFF_BITS);
static SMOOTH_SLOD_A: AtomicU32 = AtomicU32::new(OFF_BITS);
static SMOOTH_SLOD_B: AtomicU32 = AtomicU32::new(OFF_BITS);
static GI_BOUNCE_SCALE: AtomicU32 = AtomicU32::new(OFF_BITS);

/// Opt-in configuration snapshot for all three `CTimecycle` dials.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dials {
    pub water_refract2: Option<f32>,
    pub smooth_slod: Option<(f32, f32)>,
    pub gi_bounce_scale: Option<f32>,
}

impl Dials {
    pub fn any_enabled(self) -> bool {
        self.water_refract2.is_some()
            || self.smooth_slod.is_some()
            || self.gi_bounce_scale.is_some()
    }
}

fn encode_opt(v: Option<f32>) -> u32 {
    match v {
        Some(f) if f.is_finite() => f.to_bits(),
        _ => OFF_BITS,
    }
}

fn decode_opt(bits: u32) -> Option<f32> {
    if bits == OFF_BITS {
        None
    } else {
        let v = f32::from_bits(bits);
        v.is_finite().then_some(v)
    }
}

fn parse_scalar_dial(raw: Option<&str>, on_default: f32, max_val: f32) -> Option<f32> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" => Some(on_default),
        _ => {
            let v: f32 = text.parse().ok()?;
            v.is_finite().then_some(v.clamp(0.0, max_val))
        }
    }
}

fn parse_pair_dial(raw: Option<&str>, on_default: (f32, f32), max_val: f32) -> Option<(f32, f32)> {
    let text = raw?.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "off" | "false" | "no" => None,
        "1" | "on" | "true" | "yes" => Some(on_default),
        _ => {
            if let Some((a, b)) = text.split_once(',') {
                let va: f32 = a.trim().parse().ok()?;
                let vb: f32 = b.trim().parse().ok()?;
                (va.is_finite() && vb.is_finite())
                    .then_some((va.clamp(0.0, max_val), vb.clamp(0.0, max_val)))
            } else {
                let v: f32 = text.parse().ok()?;
                v.is_finite().then_some((v.clamp(0.0, max_val), v.clamp(0.0, max_val)))
            }
        }
    }
}

/// Parses the three opt-in dials from optional environment strings (all default OFF).
pub fn parse_env_dials(
    water_refract2: Option<&str>,
    smooth_slod: Option<&str>,
    gi_bounce: Option<&str>,
) -> Dials {
    Dials {
        water_refract2: parse_scalar_dial(water_refract2, 1.0, 4.0),
        smooth_slod: parse_pair_dial(smooth_slod, (1.0, 1.0), 10.0),
        gi_bounce_scale: parse_scalar_dial(gi_bounce, 1.25, 4.0),
    }
}

/// Returns the active [`Dials`] snapshot.
pub fn current_dials() -> Dials {
    let smooth_slod = match (
        decode_opt(SMOOTH_SLOD_A.load(Ordering::Acquire)),
        decode_opt(SMOOTH_SLOD_B.load(Ordering::Acquire)),
    ) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    };
    Dials {
        water_refract2: decode_opt(WATER_REFRACT2.load(Ordering::Acquire)),
        smooth_slod,
        gi_bounce_scale: decode_opt(GI_BOUNCE_SCALE.load(Ordering::Acquire)),
    }
}

/// Updates Water 2nd Refraction override (`None` = off).
pub fn set_water_refract2(value: Option<f32>) {
    WATER_REFRACT2.store(encode_opt(value.map(|v| v.clamp(0.0, 4.0))), Ordering::Release);
}

/// Updates Smooth SLOD Fade override (`None` = off).
pub fn set_smooth_slod(value: Option<(f32, f32)>) {
    match value {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            SMOOTH_SLOD_A.store(encode_opt(Some(a.clamp(0.0, 10.0))), Ordering::Release);
            SMOOTH_SLOD_B.store(encode_opt(Some(b.clamp(0.0, 10.0))), Ordering::Release);
        }
        _ => {
            SMOOTH_SLOD_A.store(OFF_BITS, Ordering::Release);
            SMOOTH_SLOD_B.store(OFF_BITS, Ordering::Release);
        }
    }
}

/// Updates GI Probe Bounce multiplier (`None` = off).
pub fn set_gi_bounce(scale: Option<f32>) {
    GI_BOUNCE_SCALE.store(encode_opt(scale.map(|k| k.clamp(0.0, 4.0))), Ordering::Release);
}

fn store_dials(dials: Dials) {
    set_water_refract2(dials.water_refract2);
    set_smooth_slod(dials.smooth_slod);
    set_gi_bounce(dials.gi_bounce_scale);
}

/// Applies enabled opt-in dials to `values` (length must exceed `1393`).
///
/// # Safety
/// Caller ensures `values` points to the live title timecycle `f32` table
/// containing at least `SMOOTH_SLOD_INDICES[1] + 1` elements.
unsafe fn apply_dials(values: *mut f32, dials: Dials) {
    if let Some(v) = dials.water_refract2 {
        // SAFETY: caller guarantees index 1252 is in bounds.
        unsafe { values.add(WATER_REFRACT2_INDEX).write(v) };
    }
    if let Some((a, b)) = dials.smooth_slod {
        // SAFETY: caller guarantees indices 1392..=1393 are in bounds.
        unsafe {
            values.add(SMOOTH_SLOD_INDICES[0]).write(a);
            values.add(SMOOTH_SLOD_INDICES[1]).write(b);
        }
    }
    if let Some(scale) = dials.gi_bounce_scale {
        for idx in GI_BOUNCE_INDICES {
            // SAFETY: caller guarantees indices 41, 119..=121 are in bounds.
            unsafe {
                let p = values.add(idx);
                let cur = p.read();
                if cur.is_finite() {
                    p.write(cur * scale);
                }
            }
        }
    }
}

fn verify_install_bytes(blake3_hex: &str, entry: &[u8], check: &[u8]) -> bool {
    blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1)
        && entry == TC_APPLY_ENTRY
        && check == TC_CHECK_BYTES
}

extern "system" fn tc_apply_detour() {
    let orig_addr = ORIG.load(Ordering::Acquire);
    if orig_addr != 0 {
        // SAFETY: `larp_loader::detour` published the displaced 0-arg `void` entry.
        let orig: extern "system" fn() = unsafe { std::mem::transmute(orig_addr) };
        orig();
    }
    let dials = current_dials();
    let base = BASE.load(Ordering::Acquire);
    if !dials.any_enabled() || base == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: build- and byte-verified retail `VALUES_RVA` (`0x0AB4_8D40`).
        unsafe { apply_dials((base + VALUES_RVA) as *mut f32, dials) };
    });
}

/// Installs the opt-in `TC_ApplyAllModifiers` detour on retail build `1.0.2.1`
/// only when at least one `LARP_TC_*` dial is explicitly enabled.
///
/// Fail-closed: verifies build digest prefix, `TC_APPLY_ENTRY` bytes at
/// `0x0049_4CA0`, and `TC_CHECK_BYTES` at `0x065D_9A20` before patching.
/// Never touches `0x06B4_DF60`.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let water = std::env::var("LARP_TC_WATER_REFRACT2").ok();
    let slod = std::env::var("LARP_TC_SMOOTH_SLOD").ok();
    let gi = std::env::var("LARP_TC_GI_BOUNCE").ok();
    let dials = parse_env_dials(water.as_deref(), slod.as_deref(), gi.as_deref());
    store_dials(dials);

    if !dials.any_enabled() {
        tracing::debug!("timecycle: all dials default OFF; hook not installed");
        return;
    }
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::warn!("timecycle: unsupported build digest; leaving bytes untouched");
        return;
    }
    // SAFETY: mapped build-verified image before any title thread starts.
    let (entry, check) = unsafe {
        (
            std::slice::from_raw_parts((base + TC_APPLY_RVA) as *const u8, TC_APPLY_ENTRY.len()),
            std::slice::from_raw_parts((base + TC_CHECK_RVA) as *const u8, TC_CHECK_BYTES.len()),
        )
    };
    if !verify_install_bytes(blake3_hex, entry, check) {
        tracing::warn!(
            "timecycle: signature check failed at 0x0049_4CA0 / 0x065D_9A20 (fail-closed); leaving bytes untouched"
        );
        return;
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: caller guarantees mapped image before title threads start; exact
    // 9-byte position-independent prologue checked again by `detour`.
    match unsafe {
        larp_loader::detour(
            base + TC_APPLY_RVA,
            TC_APPLY_ENTRY,
            &[],
            tc_apply_detour as *const () as usize,
            &ORIG,
        )
    } {
        Ok(()) => tracing::info!(
            water_refract2 = ?dials.water_refract2,
            smooth_slod = ?dials.smooth_slod,
            gi_bounce_scale = ?dials.gi_bounce_scale,
            "timecycle: opt-in TC_ApplyAllModifiers hook installed (0x06B4_DF60 untouched)"
        ),
        Err(e) => tracing::warn!(error = %e, "timecycle: not hooked"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Explicitly guarded address: roughness override breaks GI High `Q2`.
    const FORBIDDEN_GI_Q2_ROUGHNESS: usize = 0x06B4_DF60;

    #[test]
    fn default_off_leaves_all_timecycle_values_untouched() {
        let dials = parse_env_dials(None, None, None);
        assert_eq!(dials, Dials::default());
        assert!(!dials.any_enabled());
        assert!(!parse_env_dials(Some("0"), Some("off"), Some("false")).any_enabled());

        let before: Vec<f32> = (0..0x580).map(|i| i as f32 * 0.1 + 0.5).collect();
        let mut now = before.clone();
        unsafe { apply_dials(now.as_mut_ptr(), dials) };
        assert_eq!(now, before);
    }

    #[test]
    fn opt_in_dials_modify_exact_indices_only() {
        let before: Vec<f32> = (0..0x580).map(|i| (i % 10) as f32 * 0.2 + 0.5).collect();
        let mut now = before.clone();
        let dials = parse_env_dials(Some("1"), Some("0.4,0.8"), Some("1.5"));
        assert_eq!(dials.water_refract2, Some(1.0));
        assert_eq!(dials.smooth_slod, Some((0.4, 0.8)));
        assert_eq!(dials.gi_bounce_scale, Some(1.5));

        unsafe { apply_dials(now.as_mut_ptr(), dials) };
        let changed: Vec<usize> = (0..now.len()).filter(|&i| now[i] != before[i]).collect();
        assert_eq!(changed, vec![41, 119, 120, 121, 1252, 1392, 1393]);
        assert_eq!(now[1252], 1.0);
        assert_eq!(now[1392], 0.4);
        assert_eq!(now[1393], 0.8);
        for idx in GI_BOUNCE_INDICES {
            assert!((now[idx] - before[idx] * 1.5).abs() < 1e-6);
        }
    }

    #[test]
    fn fail_closed_checks_and_never_touches_gi_q2_roughness() {
        assert!(verify_install_bytes(BUILD_1_0_2_1, TC_APPLY_ENTRY, &TC_CHECK_BYTES));
        assert!(!verify_install_bytes("deadbeefdeadbeef", TC_APPLY_ENTRY, &TC_CHECK_BYTES));
        let mut bad_entry = TC_APPLY_ENTRY.to_vec();
        bad_entry[0] ^= 0xFF;
        assert!(!verify_install_bytes(BUILD_1_0_2_1, &bad_entry, &TC_CHECK_BYTES));
        let mut bad_check = TC_CHECK_BYTES;
        bad_check[8] ^= 0x01;
        assert!(!verify_install_bytes(BUILD_1_0_2_1, TC_APPLY_ENTRY, &bad_check));

        for rva in [TC_APPLY_RVA, TC_CHECK_RVA, VALUES_RVA] {
            assert_ne!(rva, FORBIDDEN_GI_Q2_ROUGHNESS);
        }
    }
}
