// The entries of `by_hash::PAIRED`: data only, read by the code there (which says what an entry
// means); not part of the translator's identity (`crate::sources`): the variants are entries of
// their own, and an entry here only chooses between them.
//
// Ported from `42-yotikz` `1f1711e` (`emit/by_hash/paired.rs`, GPL-3.0-or-later) for NVIDIA-only
// multi-lane mesh interleaving (`bitcode/weave.rs` wiring by coordinator):
//
// An RTX 4060 runs four mesh groups at once up to 23 scalars a vertex (the position's four among
// them), three up to 31, two up to 47, one from 48 on (128 vertices declared). Card time in town
// (2026-12-26), 60 pairs tested with their halves two to a scalar, against a copy of the plain
// code, frames by turns: 3.99 -> 3.06 ms a frame together with cars close by (a car's body near
// the camera up to half), little without. Kept: the 19 winning pairs (most gained first).
&[
    (0xdbbc_6ccc_5696_3935, 0x3b8e_20bf_bc47_af72),
    (0x674e_860f_9713_b8ce, 0x3b8e_20bf_bc47_af72),
    (0xa6a6_702e_5c2a_8ba9, 0x43fc_2af1_f709_20f1),
    (0x18bb_b989_c875_c8fb, 0x2af1_5279_e972_b948),
    (0xdf4b_2c77_98c1_4c90, 0xd9fc_b8a4_425f_c59b),
    (0xfd08_d25a_8c75_5b78, 0x2af1_5279_e972_b948),
    (0x8883_8524_63c3_c70d, 0x9ff3_db5a_b860_9686),
    (0x3ad1_0972_c3fb_398e, 0x311d_36f1_c9e4_eaa9),
    (0x04b9_be37_56e8_f41c, 0x1af4_a50c_7fb4_0c97),
    (0x95a2_80f6_2e6f_eedf, 0x3225_bca2_7ebe_64b1),
    (0x674e_860f_9713_b8ce, 0xfb93_cb23_cbe5_8dc0),
    (0x4ee6_e34d_8e00_8c63, 0xa0f0_a3c9_7bd2_074d),
    (0xfd08_d25a_8c75_5b78, 0x11f0_5e25_425b_af60),
    (0xc7ed_e3ef_60c9_fa72, 0x3f1c_61d9_54b4_6f31),
    (0x8258_5ef9_bcdc_4f9f, 0x7941_98ca_2f7c_9b67),
    (0x2b99_09d1_7b2f_919a, 0x2fda_f6ae_28f1_4b0a),
    (0xd6c4_91e1_d17d_60cb, 0xa825_f7c6_be0d_e95c),
    (0x4ef3_5022_ff26_c5bb, 0xd16a_a632_8e7f_5025),
    (0x6b57_e37f_e499_c6e7, 0x573d_1857_e903_fab5),
]
