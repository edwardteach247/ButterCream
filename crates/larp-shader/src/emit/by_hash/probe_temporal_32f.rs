//! Clean-room 32-frame temporal probe history extension for the 5 unpatched
//! `CS_ScreenProbes_TemporalResolve*` siblings (`NS3-5.1` Wave 2 Lane 3).
//!
//! `34fb51b8a0312e82` (`CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped`)
//! already carries the 16 -> 32 frame probe history extension and openness-delta
//! drop in `by_hash/code.rs`. Inspection of `created-shaders.bin` found all 5
//! remaining siblings carry the exact same `v_mul_legacy_f32 vDst, 16.0, vSrc`
//! frame-history multiplier (`0x4180_0000`), clamping PC 60 FPS temporal probe
//! accumulation to half the console 30 FPS wall-clock window (and causing the
//! 32-frame probe wave to boil through bright wall patches and corners).
//!
//! Each patch replaces only the inline `16.0f` (`0x4180_0000`) literal with
//! `32.0f` (`0x4200_0000`) — plus the exact twin openness-delta factor drop on
//! `2fc5d11ece80c884` (`0x1084`) — with zero opcode/register/control-flow churn.
//!
//! Runtime kill-switch: `LARP_PROBE_TEMPORAL_32F=0` restores stock `16.0f`
//! (and distinct per-shader cache digests) for coordinator `shader_ab ~b`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use super::Code;

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

/// The 5 unpatched sibling `CS_ScreenProbes_TemporalResolve*` shader hashes.
#[allow(dead_code)]
pub(crate) const SIBLING_HASHES: [u64; 5] = [
    0x2fc5_d11e_ce80_c884, // CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped
    0x2bed_88a0_3a2f_5558, // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_757be8ff_Wrapped
    0x5053_352a_c437_0ca1, // CS_ScreenProbes_TemporalResolve_757be8ff_Wrapped
    0x3b4f_6eb5_edb7_9848, // CS_ScreenProbes_TemporalResolve_CB_ReflectiveCaustics_a1c765aa_Wrapped
    0xcf76_6305_7382_2d04, // CS_ScreenProbes_TemporalResolve_CB_a1c765aa_Wrapped
];

pub(crate) const RULES: &[Code] = &[
    // 2fc5d11ece80c884: CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped (twin of 34fb51b8)
    Code {
        len: 7424,
        fnv: 0xbe04_c28d_41a2_53f7,
        from: 0x1084,
        to: 0x1088,
        every_host: true,
        words: &[
            0x0E28_28F2, // v_mul_legacy_f32 v20, 1.0, v20 (was by v21, openness delta)
        ],
    },
    Code {
        len: 7424,
        fnv: 0xbe04_c28d_41a2_53f7,
        from: 0x10e8,
        to: 0x10ec,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    // 2bed88a03a2f5558: CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_757be8ff_Wrapped
    Code {
        len: 11072,
        fnv: 0xc542_ef8b_020c_5b35,
        from: 0x19b0,
        to: 0x19b4,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    // 5053352ac4370ca1: CS_ScreenProbes_TemporalResolve_757be8ff_Wrapped
    Code {
        len: 10624,
        fnv: 0xa2cc_d477_f5b6_b3e5,
        from: 0x19a4,
        to: 0x19a8,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    // 3b4f6eb5edb79848: CS_ScreenProbes_TemporalResolve_CB_ReflectiveCaustics_a1c765aa_Wrapped
    Code {
        len: 22144,
        fnv: 0xfbbd_54a6_8789_bfa1,
        from: 0x2cdc,
        to: 0x2ce0,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    Code {
        len: 22144,
        fnv: 0xfbbd_54a6_8789_bfa1,
        from: 0x4940,
        to: 0x4944,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    // cf76630573822d04: CS_ScreenProbes_TemporalResolve_CB_a1c765aa_Wrapped
    Code {
        len: 21696,
        fnv: 0x289a_67b0_863d_ef9f,
        from: 0x2ce8,
        to: 0x2cec,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
    Code {
        len: 21696,
        fnv: 0x289a_67b0_863d_ef9f,
        from: 0x4788,
        to: 0x478c,
        every_host: true,
        words: &[0x4200_0000], // 32.0f (was 16.0f)
    },
];

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `LARP_PROBE_TEMPORAL_32F` is enabled (default ON; `=0` disables).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::super::lower::parse_switch_default_on("LARP_PROBE_TEMPORAL_32F"))
}

/// Stage 0 activation counter.
#[allow(dead_code)]
pub(crate) fn applied_count() -> u64 {
    APPLIED.load(Ordering::Relaxed)
}

/// Returns active sibling rules when enabled and notes Stage 0 hits.
pub(crate) fn active_rules() -> &'static [Code] {
    if !enabled() {
        return &[];
    }
    RULES
}

/// Notes one matched rule application during code lookup.
pub(crate) fn note_hit(fnv: u64) {
    if RULES.iter().any(|r| r.fnv == fnv) {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!(
                "larp-shader: stage0 probe_temporal_32f hits={hits} first_fnv={fnv:#018x} (LARP_PROBE_TEMPORAL_32F=0 reverts)"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sibling_32f_rules_are_well_formed_and_toggle_cleanly() {
        assert_eq!(SIBLING_HASHES.len(), 5);
        assert_eq!(RULES.len(), 8);
        for (i, r) in RULES.iter().enumerate() {
            assert!(r.every_host);
            assert!(r.from < r.to && r.to <= r.len && r.from % 4 == 0);
            assert_eq!(r.words.len() * 4, r.to - r.from);
            for b in &RULES[i + 1..] {
                if r.fnv == b.fnv {
                    assert!(r.to <= b.from || b.to <= r.from);
                }
            }
        }
        let prev = TEST_ENABLED.replace(Some(true));
        assert_eq!(active_rules().len(), 8);
        TEST_ENABLED.set(Some(false));
        assert!(active_rules().is_empty());
        TEST_ENABLED.set(prev);

        let before = applied_count();
        note_hit(RULES[0].fnv);
        assert_eq!(applied_count(), before + 1);
    }
}
