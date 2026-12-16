// The entries of `by_hash::SHADOW_ATLAS_LINEAR` (`37-legend 29b7cee`, W9D-11): data only,
// read by `by_hash.rs`; not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
//
// Matches BC's seven linear shadow-atlas replacement shaders (`round(63 v) << 2 | min(class, 3)`,
// no `sqrt` in stores) for the two translated screen-space shadow writers (`eb9a057a81d18c42`,
// `e6ac855a4cddb16d`): strips `v_sqrt_f32` and shifts the linear visibility left by 2.
//
// eb9a057a81d18c42, CS_TraceShadowRays_ScreenSpaceOnlyFullRes: drops `v_sqrt_f32 v5, v5` at
// 0x60d0, keeping both `s_mov_b64` saves intact (so 0x6318 keeps reading `s[6:7]`), and puts
// `v_lshlrev_b32 v5, 2, v5` in the freed slot at 0x60ec.
//
// e6ac855a4cddb16d, CS_TraceShadowRays_ScreenSpaceOnlyCheckerboard: drops `v_sqrt_f32 v9, v9`
// at 0x6ccc and puts `v_lshlrev_b32 v5, 2, v5` at 0x6cec; turns `v_sqrt_f32 v6, v7` at 0x6f50
// into `v_mov_b32 v6, v7`, and puts the value above the class at 0x6f94.
&[
    Code {
        len: 29632,
        fnv: 0x40c3_10aa_bce1_82f4,
        from: 0x60d0,
        to: 0x60f0,
        every_host: true,
        words: &[
            0x4C0C_0880, // 60d0 v_sub_nc_u32 v6, 0, v4 (the title's at 0x60d4; its v_sqrt_f32 v5, v5 is gone)
            0xBEA4_047E, // 60d4 s_mov_b64 s[36:37], exec (the title's)
            0xBE86_047E, // 60d8 s_mov_b64 s[6:7], exec (the title's)
            0xD54B_0005, // 60dc v_fma_f32 v5, 63.0, v5, 0.5 (3 dwords, the title's at 0x60e0)
            0x03C2_0AFF,
            0x427C_0000,
            0x7E0A_0F05, // 60e8 v_cvt_u32_f32 v5, v5 (the title's at 0x60ec)
            0x340A_0A82, // 60ec v_lshlrev_b32 v5, 2, v5: linear layout, class 0
        ],
    },
    Code {
        len: 32896,
        fnv: 0x342a_9848_c7dc_1377,
        from: 0x6ccc,
        to: 0x6cf0,
        every_host: true,
        words: &[
            0x4C16_0A80, // 6ccc v_sub_nc_u32 v11, 0, v5 (the title's at 0x6cd0; its v_sqrt_f32 v9, v9 is gone)
            0x8700_7E50, // 6cd0 s_and_b32 s0, s80, exec_lo (the title's)
            0xBEA4_037E, // 6cd4 s_mov_b32 s36, exec_lo (the title's)
            0x8727_007E, // 6cd8 s_and_b32 s39, exec_lo, s0 (the title's)
            0xD54B_0009, // 6cdc v_fma_f32 v9, 63.0, v9, 0.5 (3 dwords, the title's at 0x6ce0)
            0x03C2_12FF,
            0x427C_0000,
            0x7E0A_0F09, // 6ce8 v_cvt_u32_f32 v5, v9 (the title's at 0x6cec)
            0x340A_0A82, // 6cec v_lshlrev_b32 v5, 2, v5: linear layout, class 0
        ],
    },
    Code {
        len: 32896,
        fnv: 0x342a_9848_c7dc_1377,
        from: 0x6f50,
        to: 0x6f54,
        every_host: true,
        words: &[
            0x7E0C_0307, // 6f50 v_mov_b32 v6, v7 (v_sqrt_f32 v6, v7 in the title's code)
        ],
    },
    Code {
        len: 32896,
        fnv: 0x342a_9848_c7dc_1377,
        from: 0x6f94,
        to: 0x6f9c,
        every_host: true,
        words: &[
            0xD76F_0006, // 6f94 v_lshl_or_b32 v6, v6, 2, v7 (v7, 6, v6 in the title's code)
            0x041D_0506,
        ],
    },
]
