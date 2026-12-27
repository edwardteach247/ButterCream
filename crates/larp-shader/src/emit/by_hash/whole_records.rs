// The entries of `by_hash::WHOLE_RECORDS`: data only, read by the code there.
//
// The rays of reflections and bounced light leave a record of three dwords for each pixel. The
// programs of materials read it at `3 * index`, in integers. These seventeen, which write the
// records or read them back, have the index as a float (`y * width + x`, exact below 2^24) and
// multiply that by 3.0 before they convert it: from index 5,592,406 on, a picture of more than
// 3,152 x 1,774 (directly hitting 4K `3840x2160 = 8,294,400` px), the product is past 2^24 and
// every odd one is rounded to a neighbour. A record then lies a dword beside the place the
// material looks at, over a part of the next one.
//
// Ported from `02-larpcity` `3a4abe1f1` (#1439, GPL-3.0-or-later, after the Coroq contributors).
// Combined with `WHOLE_RECORDS_NATIVE_HASHES` (the 12 native BC `emit/sites/table/<hash>.rs`
// shaders) in `by_hash.rs`, all 29 pure-IR ray-record compute shaders multiply as integers.
&[
    (2176, 0xde63_3298_e2f8_ce81),
    (3968, 0xd28b_9c54_f7b3_33fa),
    (6528, 0x8a1b_3b67_bd5b_1757),
    (6592, 0xdc7f_bbab_bafa_d7e6),
    (7232, 0x0640_87e2_36e7_4606),
    (7232, 0x6b83_ee2f_6e82_8464),
    (7232, 0xf1b5_911f_97f2_5707),
    (7872, 0x0022_57ff_1290_96eb),
    (8256, 0xe2a1_ba29_3f52_ab54),
    (11136, 0xf7e3_8f43_960c_33ed),
    (14976, 0xaaea_44c8_ba0b_0c9e),
    (30464, 0xc46a_e4d2_728f_03c6),
    (34048, 0x1e77_5929_6a0c_3ea4),
    (34240, 0xb45b_79d0_6f09_7bca),
    (57152, 0x819b_5549_368a_f520),
    (65216, 0x4c04_45ee_d773_4714),
    (65472, 0xb1ff_1c27_7dc8_54c6),
]
