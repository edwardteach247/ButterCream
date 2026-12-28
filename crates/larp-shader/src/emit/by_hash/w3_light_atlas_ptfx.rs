//! Wave 3 Big-2 particle light-atlas compute shaders (`NS3-5.1`).
//!
//! Targets (`17,491` LOC `.hlsl` combined):
//! - `2561af9577c47289` (`ptfx_CS_lightAtlas_Sprite`, `10,018` LOC `.hlsl`)
//! - `c06aa62112ffba4c` (`ptfx_CS_lightAtlas_Trail`, `7,473` LOC `.hlsl`)
//!
//! ### Soundness proof for barrier-free wave-local lowering
//! Both `[64, 1, 1]` console Wave64 compute programs share the identical RAGE Forward+
//! clustered + Z-binned particle light-atlas structure with:
//! 1. **Zero guest LDS** (`0 B`), zero `s_barrier`, zero `v_mbcnt`, zero `s_bcnt1`,
//!    and zero `ds_permute`.
//! 2. **Intra-quad derivatives and swizzles only**: all 9 `ds_swizzle_b32` ops
//!    (`0x2800..0x2848` in `2561af95`, `0x2350..0x2398` in `c06aa621`, offsets
//!    `0x8000`/`0x8055`/`0x80aa`) and all implicit-gradient `image_sample` ops stay
//!    strictly inside each 4-lane linear quad and lower via `dx.op.quadReadLaneAt`
//!    (valid for every wave width `W >= 4`: SIMD8/16/32/64).
//! 3. **Scalar-spill `v_writelane`/`v_readlane` on `v128` lanes `0..3`**: unspilled
//!    into virtual scalars by `crate::spill::build` before lowering.
//! 4. **All 23 `v_readfirstlane_b32` sites** in each program read dispatch-uniform or
//!    wave-uniform values:
//!    - `0x0110`: format load at scalar index `s8` through scalar descriptor.
//!    - `0x2b90`/`0x2bec` (`0x26e0`/`0x273c` in `c06aa621`): scalar flags (`s76==4/5`,
//!      bit 8 of `0xfc`, `s_buffer_load s48`) materialized via `s_cselect_b64`.
//!    - `0x3818..0x3820` (`0x3368..0x3370`): `-log2(e) * (v69, v68, v67)` computed
//!      strictly from dispatch-uniform CBV reads (`table1+0x200`, `table0+0x2020`,
//!      `table0+0x1fa0`) and 4 `image_sample_lz` taps at uniform `-cam.xy`
//!      (note: `L14-leotux` treated `0x3818..0x3820` as per-lane; set
//!      `LARP_W3_LIGHT_ATLAS_PTFX=0` to revert to `Rule::LanePairs`/`Rule::WaveWideMade`
//!      for `~b` A/B bisect).
//!    - Remaining 17 sites (`0x35b8`, `0x3824..0x3854`, `0x38a0`, `0x3960`, `0x3980`,
//!      `0x3ab0..0x3b00`, `0x401c`, `0x414c`, `0x4168` and `c06aa621` equivalents):
//!      values made strictly of scalars / loop-uniform wave-OR mask bits.
//! 5. **Only 3 cross-lane reductions** — `WaveActiveMin(z_lo)` (`0x36a0`/`0x31f0`),
//!    `WaveActiveMax(z_hi)` (`0x36f8`/`0x3248`), and `WaveActiveBitOr(cluster_mask)`
//!    (`0x38dc`/`0x342c`):
//!    - Each lane `l` loads its Z-bin light index bounds `[z_lo[l], z_hi[l]]` (sorted by
//!      view-space Z; lights outside `[z_lo[l], z_hi[l]]` do not intersect texel `l`'s
//!      depth slice) and its 3D cluster cell light bitmask `mask[l]`.
//!    - For any active host wave `W` containing lane `l` (`|W| in {8, 16, 32, 64}`):
//!      `min_{j in W} z_lo[j] <= z_lo[l] <= z_hi[l] <= max_{j in W} z_hi[j]` and
//!      `OR_{j in W} mask[j] >= mask[l]` (bitwise superset).
//!    - Every light affecting texel `l` is therefore visited by the word/bit loops, each
//!      lane gates light accumulation on its own bit (`v_and_b32`/`v_cmpx_ne_u32` at
//!      `0x3990..0x3998`), and smaller host waves strictly tighten `[min_W, max_W]`,
//!      matching `c06aa62112ffba4c.compute.hlsl`'s verified zero-barrier Wave32 form.
//! 6. **No runaway loop & zero barriers**: keeping the unstripped per-wave `s_cbranch_execz`
//!    skips (`0x1cc`, `0x24c`, `0x33c`, `0x13b4`, `0x352c`, `0x377c`) guarantees every
//!    host wave entering the word loop (`0x3898..0x612c`) has `>= 1` active lane with
//!    matching `s65`/`v66` so `0x6128` (`s_cbranch_vccz`) and `0x3980` (`v_readfirstlane`)
//!    always terminate in exact count without widening, LDS, barriers, or `LanePairs`
//!    instruction/sample doubling. On Intel Arc (`LARP_INTEL_WAVE_NONE=1`), the lowered
//!    program emits `WaveSize = None` (`wave_split = false`) with zero barriers and zero
//!    allocas, running safely at SIMD8/16/32 without `[WaveSize(32)]` GRF spill.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use super::{Feed, Rule};

/// `ptfx_CS_lightAtlas_Sprite` (`10,018` LOC `.hlsl`).
pub(crate) const PTFX_LIGHT_ATLAS_SPRITE: u64 = 0x2561_af95_77c4_7289;
/// `ptfx_CS_lightAtlas_Trail` (`7,473` LOC `.hlsl`).
pub(crate) const PTFX_LIGHT_ATLAS_TRAIL: u64 = 0xc06a_a621_12ff_ba4c;

/// Unique cache-key digest tag for [`feed_digest`], collision-free with numeric tags.
pub(super) const W3_LIGHT_ATLAS_PTFX_TAG: u64 = u64::from_le_bytes(*b"w3ptfxla");
const W3_LIGHT_ATLAS_PTFX_VERSION: u64 = 1;

static LIGHT_ATLAS_PTFX_APPLIED: AtomicU64 = AtomicU64::new(0);
static LIGHT_ATLAS_STAGE0_LOGGED: Once = Once::new();

#[cfg(test)]
thread_local! {
    static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_enabled<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_ENABLED.set(self.0);
        }
    }
    let _restore = Restore(TEST_ENABLED.replace(Some(on)));
    f()
}

fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

/// Whether `LARP_W3_LIGHT_ATLAS_PTFX` is enabled (default ON; `0`/`false`/`off`/`no` disables).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_W3_LIGHT_ATLAS_PTFX").ok().as_deref()))
}

/// True iff `h` is one of the Big-2 particle light-atlas compute shaders.
#[inline]
pub(crate) const fn is_light_atlas_ptfx(h: u64) -> bool {
    matches!(h, PTFX_LIGHT_ATLAS_SPRITE | PTFX_LIGHT_ATLAS_TRAIL)
}

/// Pre-`3e627f39` `WHOLE` rules for `~b` A/B fallback when `LARP_W3_LIGHT_ATLAS_PTFX=0`
/// (both entries were removed from `by_hash/whole.rs` when `w3_light_atlas_ptfx` landed).
#[inline]
const fn prior_rule(h: u64) -> Option<Rule> {
    match h {
        PTFX_LIGHT_ATLAS_SPRITE => Some(Rule::LanePairs),
        PTFX_LIGHT_ATLAS_TRAIL => Some(Rule::WaveWideMade),
        _ => None,
    }
}

/// Stage 0 activation counter: number of rule resolutions routed through wave-local
/// lowering for `2561af9577c47289` / `c06aa62112ffba4c`.
#[allow(dead_code)]
pub(crate) fn applied_count() -> u64 {
    LIGHT_ATLAS_PTFX_APPLIED.load(Ordering::Relaxed)
}

fn rule_override_inner(h: u64, on: bool, counter: &AtomicU64) -> Option<Option<Rule>> {
    if !is_light_atlas_ptfx(h) {
        return None;
    }
    if !on {
        return Some(prior_rule(h));
    }
    let hits = counter.fetch_add(1, Ordering::Relaxed) + 1;
    LIGHT_ATLAS_STAGE0_LOGGED.call_once(|| {
        eprintln!(
            "larp-shader: stage0 ns3_51_w3_light_atlas_ptfx applied={hits} first={h:016x} mode=wave_local_unstripped (LARP_W3_LIGHT_ATLAS_PTFX=0 reverts)"
        );
    });
    Some(None)
}

/// Returns `Some(None)` for the Big-2 light-atlas shaders when enabled so `rule_for_host`
/// bypasses `WHOLE` (`LanePairs` / `WaveWideMade`) and lets `emit_forms_inner` lower the
/// unstripped program directly via barrier-free `with_local_waves` on Wave32/Intel hosts
/// (and native Wave64 on AMD Wave64 hosts). When `LARP_W3_LIGHT_ATLAS_PTFX=0`, returns the
/// prior `WHOLE` rule (`LanePairs` / `WaveWideMade`) so `~b` A/B bisects test the real fallback.
pub(super) fn rule_override(h: u64) -> Option<Option<Rule>> {
    rule_override_inner(h, enabled(), &LIGHT_ATLAS_PTFX_APPLIED)
}

/// Feeds a scoped per-hash cache key tag for ONLY the Big-2 light-atlas shaders when enabled
/// so default-ON digests match pre-switch builds and unrelated shader cache keys remain untouched.
pub(super) fn feed_digest(h: u64, f: &mut Feed) -> bool {
    if !is_light_atlas_ptfx(h) || !enabled() {
        return false;
    }
    f.u64(W3_LIGHT_ATLAS_PTFX_TAG);
    f.u64(W3_LIGHT_ATLAS_PTFX_VERSION);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::by_hash::{NO_RULES, Rules, enter_hash, keep_lds_size, rule_for_host, rules_for_with_phone};

    #[test]
    fn big2_light_atlas_rules_bypass_lane_pairs_and_wave_wide_made() {
        let other_a = 0x1234_5678_9abc_def0;
        let other_b = 0x1234_5678_9abc_def1;
        let base_a = rules_for_with_phone(other_a, &[], Rules::default(), None, None, 0);
        let base_b = rules_for_with_phone(other_b, &[], Rules::default(), None, None, 0);
        assert_eq!(base_a, base_b, "unrelated untabled hashes must share identical baseline digest");

        let mut expected_feed = Feed(blake3::Hasher::new());
        expected_feed.u64(W3_LIGHT_ATLAS_PTFX_TAG);
        expected_feed.u64(W3_LIGHT_ATLAS_PTFX_VERSION);
        let expected_tag_digest = *expected_feed.0.finalize().as_bytes();

        for (h, prior) in [
            (PTFX_LIGHT_ATLAS_SPRITE, Rule::LanePairs),
            (PTFX_LIGHT_ATLAS_TRAIL, Rule::WaveWideMade),
        ] {
            assert!(is_light_atlas_ptfx(h), "{h:016x}");
            let before = applied_count();
            let (on_ov, on_nv, on_other, on_digest, on_feed) = with_enabled(true, || {
                let mut f = Feed(blake3::Hasher::new());
                let fed = feed_digest(h, &mut f);
                (
                    rule_override(h),
                    rule_for_host(h, true),
                    rule_for_host(h, false),
                    rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                    (fed, *f.0.finalize().as_bytes()),
                )
            });
            assert_eq!(on_ov, Some(None), "enabled override {h:016x}");
            assert_eq!(on_nv, None, "NVIDIA {h:016x}");
            assert_eq!(on_other, None, "non-NVIDIA {h:016x}");
            assert!(
                applied_count() >= before + 3,
                "Stage 0 counter did not advance for {h:016x}"
            );

            let _g = enter_hash(h);
            assert!(!keep_lds_size(), "{h:016x} must not pin unused @lds");

            assert!(on_feed.0, "{h:016x} must feed scoped W3 tag when enabled");
            assert_eq!(on_feed.1, expected_tag_digest, "{h:016x} enabled tag digest must stay unchanged");
            assert_ne!(on_digest, NO_RULES, "{h:016x} must carry scoped W3 digest");
            assert_ne!(on_digest, base_a, "{h:016x} digest must differ from untabled hash");

            // Kill-switch disabled (`LARP_W3_LIGHT_ATLAS_PTFX=0`): restore prior WHOLE rule,
            // leave Stage 0 counter untouched, and yield a distinct baseline digest.
            let isolated_counter = AtomicU64::new(0);
            assert_eq!(rule_override_inner(h, false, &isolated_counter), Some(Some(prior)));
            assert_eq!(isolated_counter.load(Ordering::Relaxed), 0, "counter must stay untouched when disabled");
            let (off_ov, off_nv, off_other, off_digest, off_fed) = with_enabled(false, || {
                let mut f = Feed(blake3::Hasher::new());
                let fed = feed_digest(h, &mut f);
                (
                    rule_override(h),
                    rule_for_host(h, true),
                    rule_for_host(h, false),
                    rules_for_with_phone(h, &[], Rules::default(), None, None, 0),
                    fed,
                )
            });
            assert_eq!(off_ov, Some(Some(prior)), "disabled override {h:016x}");
            assert_eq!(off_nv, Some(prior), "disabled NVIDIA {h:016x}");
            assert_eq!(off_other, Some(prior), "disabled non-NVIDIA {h:016x}");
            assert!(!off_fed, "{h:016x} must not feed W3 tag when disabled");
            assert_ne!(on_digest, off_digest, "kill-switch must yield distinct cache key for {h:016x}");
            assert_ne!(off_digest, NO_RULES, "{h:016x} disabled digest must include prior WHOLE rule");
            assert_ne!(off_digest, base_a, "{h:016x} disabled digest must differ from untabled baseline");
        }

        // Unrelated hashes must never trigger `rule_override` or `feed_digest`.
        assert!(!is_light_atlas_ptfx(other_a));
        for on in [true, false] {
            with_enabled(on, || {
                assert_eq!(rule_override(other_a), None);
                let mut f_other = Feed(blake3::Hasher::new());
                assert!(!feed_digest(other_a, &mut f_other));
            });
        }
    }

    #[test]
    fn parse_enabled_defaults_on_and_disables_on_zero() {
        for raw in [None, Some(""), Some("1"), Some("true"), Some("on"), Some("yes")] {
            assert!(parse_enabled(raw), "{raw:?} must keep default ON");
        }
        for raw in [Some("0"), Some(" 0 "), Some("false"), Some("OFF"), Some("no")] {
            assert!(!parse_enabled(raw), "{raw:?} must disable");
        }
    }
}
