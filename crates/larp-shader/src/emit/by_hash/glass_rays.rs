// The entries of `by_hash::RAYS`: data only, read by the code there (which says what an entry
// means, and what the switch `LARP_GLASS_RAYS` is for).
//
// 03e3e26783a5799b (CS_RayBudgeting_Cull_RayBinning) and 88def822f75bd744
// (CS_RayBudgeting_Cull) walk the rays of one kind of surface, which s6 names (1: glass). Each
// gives a ray a level by its tile's budget, 0 to 3, and keeps it where the level is 3 or where
// the frame's pattern has the pixel: frame >> 2 and frame >> 3, so that a pixel of a glass pane
// is without its ray for 4, 8 or 12 frames in a row and then has it again.
//
// `all`: a ray on glass is kept whatever its level, while the dispatch wants no more than
// 1,500,000 rays; past that the title's rule stands.
//
// `spread`: as many rays go as in the title, a pixel's never long in a row: the pattern's two
// numbers are t and t >> 1 of t = frame + (frame >> 2) on glass, where the title has
// frame >> 2 and frame >> 3.
[
    Rays {
        hash: "03e3e26783a5799b",
        len: 3456,
        fnv: 0xeb2a_d04b_8505_73f6,
        forms: [
            &[
                Change { at: 0x670, was: &[0x7E1A_0D17], now: &[s_branch(0x670, 0xcc4)] },
                // s_xor_b64 s[4:5], s[4:5], -1 -> s_nor_b64 s[4:5], s[4:5], s[64:65]
                Change { at: 0x99c, was: &[0x8984_C104], now: &[0x8D84_4004] },
                Change {
                    at: 0xcc4,
                    was: &[S_CODE_END; 8],
                    now: &[
                        0x7E1A_0D17, // cc4 v_cvt_f32_u32 v13, v23 (the title's, from 670; v23 the rays wanted)
                        0xBF06_8106, // cc8 s_cmp_eq_u32 s6, 1
                        0x85C0_807E, // ccc s_cselect_b64 s[64:65], exec, 0
                        0xD4C6_0042, // cd0 v_cmp_ge_u32 s[66:67], 1500000, v23
                        0x0002_2EFF,
                        MOST_RAYS,
                        0x87C0_4240, // cdc s_and_b64 s[64:65], s[64:65], s[66:67]
                        s_branch(0xce0, 0x674),
                    ],
                },
            ],
            &[
                Change { at: 0x670, was: &[0x7E1A_0D17], now: &[s_branch(0x670, 0xcc4)] },
                Change { at: 0x9b4, was: &[0x9008_8207], now: &[s_branch(0x9b4, 0xcd4)] },
                Change {
                    at: 0xcc4,
                    was: &[S_CODE_END; 11],
                    now: &[
                        0x7E1A_0D17, // cc4 v_cvt_f32_u32 v13, v23 (the title's, from 670)
                        0xBF06_8106, // cc8 s_cmp_eq_u32 s6, 1
                        0x8540_80C1, // ccc s_cselect_b32 s64, -1, 0
                        s_branch(0xcd0, 0x674),
                        0x9008_8207, // cd4 s_lshr_b32 s8, s7, 2 (the title's, from 9b4; s7 the frame)
                        0x8741_4007, // cd8 s_and_b32 s65, s7, s64
                        0x8008_4108, // cdc s_add_u32 s8, s8, s65 (t on glass)
                        0x8F41_8208, // ce0 s_lshl_b32 s65, s8, 2
                        0xBF07_8040, // ce4 s_cmp_lg_u32 s64, 0
                        0x8507_0741, // ce8 s_cselect_b32 s7, s65, s7 (the title's next takes it >> 3: t >> 1 on glass)
                        s_branch(0xcec, 0x9b8),
                    ],
                },
            ],
        ],
    },
    Rays {
        hash: "88def822f75bd744",
        len: 2880,
        fnv: 0x7c90_33b1_e259_c97e,
        forms: [
            &[
                Change { at: 0x674, was: &[0x7E22_0C07], now: &[s_branch(0x674, 0xa98)] },
                // s_xor_b64 s[4:5], s[4:5], -1 -> s_nor_b64 s[4:5], s[4:5], s[64:65]
                Change { at: 0x9a4, was: &[0x8984_C104], now: &[0x8D84_4004] },
                Change {
                    at: 0xa98,
                    was: &[S_CODE_END; 7],
                    now: &[
                        0x7E22_0C07, // a98 v_cvt_f32_u32 v17, s7 (the title's, from 674; s7 the rays wanted)
                        0xBF0B_FF07, // a9c s_cmp_le_u32 s7, 1500000
                        MOST_RAYS,
                        0x8540_8006, // aa4 s_cselect_b32 s64, s6, 0
                        0xBF06_8140, // aa8 s_cmp_eq_u32 s64, 1
                        0x85C0_807E, // aac s_cselect_b64 s[64:65], exec, 0
                        s_branch(0xab0, 0x678),
                    ],
                },
            ],
            &[
                Change { at: 0x674, was: &[0x7E22_0C07], now: &[s_branch(0x674, 0xa98)] },
                Change { at: 0x9bc, was: &[0x9007_8206], now: &[s_branch(0x9bc, 0xaa8)] },
                Change {
                    at: 0xa98,
                    was: &[S_CODE_END; 11],
                    now: &[
                        0x7E22_0C07, // a98 v_cvt_f32_u32 v17, s7 (the title's, from 674)
                        0xBF06_8106, // a9c s_cmp_eq_u32 s6, 1
                        0x8540_80C1, // aa0 s_cselect_b32 s64, -1, 0
                        s_branch(0xaa4, 0x678),
                        0x9007_8206, // aa8 s_lshr_b32 s7, s6, 2 (the title's, from 9bc; s6 the frame by now)
                        0x8741_4006, // aac s_and_b32 s65, s6, s64
                        0x8007_4107, // ab0 s_add_u32 s7, s7, s65 (t on glass)
                        0x8F41_8207, // ab4 s_lshl_b32 s65, s7, 2
                        0xBF07_8040, // ab8 s_cmp_lg_u32 s64, 0
                        0x8506_0641, // abc s_cselect_b32 s6, s65, s6 (the title's next takes it >> 3: t >> 1 on glass)
                        s_branch(0xac0, 0x9c0),
                    ],
                },
            ],
        ],
    },
]
