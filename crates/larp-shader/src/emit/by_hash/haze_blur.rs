//! Clean-room resolution-invariant air haze blur (`68029c67dca01425`,
//! `CS_GenerateDiffusionMask_9c2d450c_Wrapped`, `len = 960`,
//! `fnv = 0x37ae_8eaf_4b4f_98e0`; idea ref `42-yotikz` `743854c`).
//!
//! Downstream haze passes blend two fixed-pixel-width blurred copies of the
//! rendered frame using the mask written by this compute shader. When the game
//! renders below 1920 px wide (upscaling), a fixed pixel kernel covers a wider
//! fraction of the screen. For air pixels only (water lanes skipped untouched),
//! this appended GFX10 routine rescales the mask using the view's own width
//! (`view + 0x44`) and midpoint (`K + 0xb28`) so the blur spread matches a
//! 1920 px frame:
//!
//! - Zero HLSL, zero `.dxil` blobs, zero host `shifts[]` changes, zero `isfinite()`.
//! - Widths `>= 1920.0`, `<= 0.0`, or `NaN` preserve the exact stock `v2` bits.
//! - Runtime kill-switch: `LARP_HAZE_BLUR_INVARIANT=0` restores stock bytecode
//!   (and distinct cache digest) for coordinator `shader_ab ~b`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, OnceLock};

use super::Code;

#[allow(dead_code)]
pub(crate) const HASH: u64 = 0x6802_9c67_dca0_1425;
pub(crate) const CODE_LEN: usize = 960;
pub(crate) const CODE_FNV: u64 = 0x37ae_8eaf_4b4f_98e0;

static APPLIED: AtomicU64 = AtomicU64::new(0);
static LOGGED: Once = Once::new();

pub(crate) const RULES: &[Code] = &[
    // 0x0094 replaces v_nop with s_mov_b32 s30, 0 so width is initialized even on
    // water-only waves where 0x01a0 skips the air branch.
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from: 0x0094,
        to: 0x0098,
        every_host: true,
        words: &[0xBE9E_0380], // 0094 s_mov_b32 s30, 0
    },
    // Replace 0x01dc..0x01f8 (28 bytes inside the air branch, while s24 = view.size.x
    // and s[16:19] = K CBV are both live and s[4:5] is not yet clobbered by 0x0250)
    // with a far jump via unused s[32:33] to Stub A at 0x03c0.
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from: 0x01dc,
        to: 0x01f8,
        every_host: true,
        words: &[
            0xBEA0_1F00, // 01dc s_getpc_b64 s[32:33]
            0x8020_FF20, // 01e0 s_add_u32 s32, s32, 0x1e0 -> 0x3c0
            0x0000_01E0,
            0x8221_8021, // 01e8 s_addc_u32 s33, s33, 0
            0xBE80_2020, // 01ec s_setpc_b64 s[32:33]
            0xBF80_0000, // 01f0 s_nop 0
            0xBF80_0000, // 01f4 s_nop 0
        ],
    },
    // Replace 0x02fc..0x0310 (20 bytes: s_mov_b64 exec, s_waitcnt, 3x v_mov v3..v5, v2)
    // with a far jump via unused s[32:33] to Stub B at 0x0400.
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from: 0x02fc,
        to: 0x0310,
        every_host: true,
        words: &[
            0xBEA0_1F00, // 02fc s_getpc_b64 s[32:33]
            0x8020_FF20, // 0300 s_add_u32 s32, s32, 0x100 -> 0x400
            0x0000_0100,
            0x8221_8021, // 0308 s_addc_u32 s33, s33, 0
            0xBE80_2020, // 030c s_setpc_b64 s[32:33]
        ],
    },
    // Stub A (0x03c0..0x0400): capture s30 = view.size.x and prefetch s31 = K[0xb28]
    // (middle) directly from live K descriptor s[16:19], replay 0x01dc..0x01f8, and
    // return to 0x01f8 so the CBV load overlaps with the air ALU.
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from: 0x03c0,
        to: 0x0400,
        every_host: true,
        words: &[
            0xBE9E_0318, // 03c0 s_mov_b32 s30, s24 (view.size.x)
            0xF420_07C8, 0xFA00_0B28, // 03c4 s_buffer_load_dword s31, s[16:19], 0xb28 (middle)
            0xF420_0608, 0xFA00_041C, // 03cc s_buffer_load_dword s24, s[16:19], 0x41c (replay 01dc)
            0xBEAA_03FF, 0x1850_0000, // 03d4 s_mov_b32 s42, 0x18500000 (replay 01e4)
            0xD543_0006, 0x0006_0CFF, 0x00C0_83C5, // 03dc v_mad_u32_u24 v6, 0x00c083c5, v6, s1 (replay 01ec)
            0xBEA0_1F00, // 03e8 s_getpc_b64 s[32:33]
            0x8020_FF20, 0xFFFF_FE0C, // 03ec s_add_u32 s32, s32, -0x1f4 -> 0x1f8
            0x8221_C121, // 03f4 s_addc_u32 s33, s33, -1
            0xBE80_2020, // 03f8 s_setpc_b64 s[32:33]
            0xBF80_0000, // 03fc s_nop 0
        ],
    },
    // Stub B (0x0400..0x04cc): pure-IEEE-754 resolution-invariant air haze scaler
    // using captured s30 (width) and s31 (middle). Zero s_load, zero s[4:5] dependency.
    // Preserves s[8:15] (image_store UAV), s[26:27] (saved exec), and v[0:1] (pixel).
    Code {
        len: CODE_LEN,
        fnv: CODE_FNV,
        from: 0x0400,
        to: 0x04cc,
        every_host: true,
        words: &[
            0xBF88_0028, // 0400 s_cbranch_execz 0x4a4 (skip air math if no air lanes)
            0xBF8C_3F70, // 0404 s_waitcnt vmcnt(0)
            0xBF8C_C07F, // 0408 s_waitcnt lgkmcnt(0)
            0x7E06_021E, // 040c v_mov_b32 v3, s30 (size.x)
            0x1006_06FF, 0x3A08_8889, // 0410 v_mul_f32 v3, (1/1920), v3
            0x1E06_06F2, // 0418 v_min_f32 v3, 1.0, v3
            0x2006_0680, // 041c v_max_f32 v3, 0.0, v3
            0x7C02_0680, // 0420 v_cmp_lt_f32 vcc, 0.0, v3
            0x0206_06F2, // 0424 v_cndmask_b32 v3, 1.0, v3, vcc
            0x1006_0703, // 0428 v_mul_f32 v3, v3, v3 (part = s * s)
            0x7E08_021F, // 042c v_mov_b32 v4, s31 (middle)
            0x7C02_0880, // 0430 v_cmp_lt_f32 vcc, 0.0, v4
            0xD404_0018, 0x0002_08F2, // 0434 v_cmp_gt_f32 s[24:25], 1.0, v4
            0x8798_186A, // 043c s_and_b64 s[24:25], vcc, s[24:25]
            0x7E0A_5504, // 0440 v_rcp_f32 v5, v4 (1 / middle)
            0x080C_08F2, // 0444 v_sub_f32 v6, 1.0, v4 (1 - middle)
            0x7E0E_5506, // 0448 v_rcp_f32 v7, v6 (1 / (1 - middle))
            0x1010_0B02, // 044c v_mul_f32 v8, v2, v5 (low_t)
            0x0812_0902, // 0450 v_sub_f32 v9, v2, v4
            0x1012_0F09, // 0454 v_mul_f32 v9, v9, v7
            0xD54B_0009, 0x03CA_12FF, 0x4170_0000, // 0458 v_fma_f32 v9, 15.0, v9, 1.0 (high_t)
            0x7C06_0902, // 0464 v_cmp_le_f32 vcc, v2, v4
            0x0210_1109, // 0468 v_cndmask_b32 v8, v9, v8, vcc (t)
            0x1010_1103, // 046c v_mul_f32 v8, v3, v8 (spread)
            0x1012_1104, // 0470 v_mul_f32 v9, v4, v8 (low_out)
            0x0614_10F3, // 0474 v_add_f32 v10, -1.0, v8 (spread - 1)
            0x1014_0D0A, // 0478 v_mul_f32 v10, v10, v6
            0xD54B_000A, 0x0412_14FF, 0x3D88_8889, // 047c v_fma_f32 v10, (1/15), v10, v4 (high_out)
            0x7C0C_10F2, // 0488 v_cmp_ge_f32 vcc, 1.0, v8 (spread <= 1.0)
            0x0212_130A, // 048c v_cndmask_b32 v9, v10, v9, vcc (mid_out)
            0x1014_0503, // 0490 v_mul_f32 v10, v3, v2 (plain_out)
            0xD501_0009, 0x0062_130A, // 0494 v_cndmask_b32 v9, v10, v9, s[24:25]
            0x7C08_06F2, // 049c v_cmp_gt_f32 vcc, 1.0, v3 (part < 1.0)
            0x0204_1302, // 04a0 v_cndmask_b32 v2, v2, v9, vcc
            0xBEFE_041A, // 04a4 skip_air: s_mov_b64 exec, s[26:27]
            0xBF8C_3F70, // 04a8 s_waitcnt vmcnt(0)
            0x7E06_0302, // 04ac v_mov_b32 v3, v2
            0x7E08_0302, // 04b0 v_mov_b32 v4, v2
            0x7E0A_0302, // 04b4 v_mov_b32 v5, v2
            0xBEA0_1F00, // 04b8 s_getpc_b64 s[32:33]
            0x8020_FF20, 0xFFFF_FE54, // 04bc s_add_u32 s32, s32, -0x1ac -> 0x310
            0x8221_C121, // 04c4 s_addc_u32 s33, s33, -1
            0xBE80_2020, // 04c8 s_setpc_b64 s[32:33]
        ],
    },
];

/// Pure scalar reference matching the appended GFX10 routine (1920 px anchor, wide spread = 16x).
#[allow(dead_code)]
pub(crate) fn scale_haze_amount(amount: f32, middle: f32, width: f32) -> f32 {
    const ASKED_PX: f32 = 1920.0;
    const WIDE: f32 = 16.0;
    if !(width > 0.0) || width >= ASKED_PX {
        return amount;
    }
    let s = (width / ASKED_PX).clamp(0.0, 1.0);
    let part = s * s;
    if !(middle > 0.0 && middle < 1.0) {
        return part * amount;
    }
    let t = if amount <= middle {
        amount / middle
    } else {
        1.0 + (WIDE - 1.0) * (amount - middle) / (1.0 - middle)
    };
    let spread = part * t;
    if spread <= 1.0 {
        middle * spread
    } else {
        middle + (1.0 - middle) * (spread - 1.0) / (WIDE - 1.0)
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether `LARP_HAZE_BLUR_INVARIANT` is enabled (default ON; `=0` disables).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ENABLED.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::super::lower::parse_switch_default_on("LARP_HAZE_BLUR_INVARIANT"))
}

/// Stage 0 activation counter.
#[allow(dead_code)]
pub(crate) fn applied_count() -> u64 {
    APPLIED.load(Ordering::Relaxed)
}

pub(crate) fn active_rules() -> &'static [Code] {
    if !enabled() {
        return &[];
    }
    RULES
}

pub(crate) fn note_hit(fnv: u64) {
    if fnv == CODE_FNV {
        let hits = APPLIED.fetch_add(1, Ordering::Relaxed) + 1;
        LOGGED.call_once(|| {
            eprintln!(
                "larp-shader: stage0 haze_blur_invariant hits={hits} (LARP_HAZE_BLUR_INVARIANT=0 reverts)"
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haze_scaler_preserves_1080p_plus_and_narrows_sub_1080p() {
        assert_eq!(scale_haze_amount(0.42, 0.5, 1920.0).to_bits(), 0.42f32.to_bits());
        assert_eq!(scale_haze_amount(0.42, 0.5, 2560.0).to_bits(), 0.42f32.to_bits());
        assert_eq!(scale_haze_amount(0.42, 0.5, 0.0).to_bits(), 0.42f32.to_bits());
        assert_eq!(scale_haze_amount(0.42, 0.5, f32::NAN).to_bits(), 0.42f32.to_bits());
        let narrowed = scale_haze_amount(0.4, 0.5, 960.0);
        assert!((narrowed - 0.1).abs() < 1e-6, "960px should scale spread by 0.25: {narrowed}");
        let hi = scale_haze_amount(0.75, 0.5, 960.0);
        assert!(hi > 0.5 && hi < 0.75, "high haze should narrow smoothly: {hi}");
        assert!((scale_haze_amount(0.8, 0.0, 960.0) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn haze_gfx10_trampoline_and_stub_decode_cleanly_and_toggle() {
        assert_eq!(RULES.len(), 5);
        let mut image = vec![0u8; 0x04d0];
        for at in (0..image.len()).step_by(4) {
            image[at..at + 4].copy_from_slice(&0xBF80_0000u32.to_le_bytes()); // s_nop
        }
        image[0x0318..0x031c].copy_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
        for r in RULES {
            assert!(r.every_host);
            assert_eq!(r.words.len() * 4, r.to - r.from);
            for (i, &w) in r.words.iter().enumerate() {
                let at = r.from + i * 4;
                image[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        image[0x04cc..0x04d0].copy_from_slice(&0xBF81_0000u32.to_le_bytes());
        let insns = crate::gfx10::decode(&image).expect("full haze trampoline+stub decode");
        for off in [0x0094usize, 0x01dc, 0x02fc, 0x03c0, 0x0400, 0x04a4] {
            assert!(insns.iter().any(|i| i.offset == off), "missing insn @ {off:#x}");
        }
        for ins in insns.iter().filter(|i| i.offset >= 0x03c0) {
            assert!(ins.name().is_some(), "unknown opcode @ {:#x}", ins.offset);
        }
        let prev = TEST_ENABLED.replace(Some(true));
        assert_eq!(active_rules().len(), 5);
        TEST_ENABLED.set(Some(false));
        assert!(active_rules().is_empty());
        TEST_ENABLED.set(prev);
    }
}
