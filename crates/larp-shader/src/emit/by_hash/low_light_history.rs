// The entries of `by_hash::LOW_LIGHT_HISTORY`: data only, read by the code there.
//
// The program that gathers the bounced light over several frames (`34fb51b8a0312e82`,
// `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`) weighs its history by how well the four
// texels it comes from match the pixel's surface (v52, 0 until one matches), and multiplies the
// history's weight (v35) by that at 0xd84. Its constants give the comparison a tolerance (s42, a
// float). Where that is 0, as at the setting Low, all four comparisons are skipped: the match
// stays 0, the history gets no weight, and each frame starts from nothing.
//
// The multiplication is moved behind a test of that same tolerance, to the unused words after the
// program's last instruction: left out where no comparison was made. A tolerance above 0 takes
// it as before. (As integers the bits of 0.0 and of every negative float are at or below 0,
// those of every float above 0 are over it.)
//
// Disjoint from the existing `by_hash/code.rs` stretches for `(7808, 0xe36f_ad00_adf6_e332)` at
// `0x1094..0x1098` and `0x10e8..0x1138`.
//
// Ported from `02-larpcity` `47007aa43` (#1443, GPL-3.0-or-later, after the Coroq contributors).
&[
    // s_branch 0x1dfc (v_mul_legacy_f32 v35, v35, v52)
    Code {
        len: 7808,
        fnv: 0xe36f_ad00_adf6_e332,
        from: 0xd84,
        to: 0xd88,
        words: &[0xBF82_041D],
        every_host: true,
    },
    // s_cmp_le_i32 s42, 0; s_cbranch_scc1 0x1e08; v_mul_legacy_f32 v35, v35, v52; s_branch 0xd88
    Code {
        len: 7808,
        fnv: 0xe36f_ad00_adf6_e332,
        from: 0x1dfc,
        to: 0x1e0c,
        words: &[0xBF05_802A, 0xBF85_0001, 0x0E46_6923, 0xBF82_FBDF],
        every_host: true,
    },
]
