//! Point and capsule distant-light cube-array profile sample offsets (`67-moist-larp` `9dcc486e`,
//! `GPL-3.0-or-later`). Only the `image_sample_lz` at each byte offset uses a cube-array view.

/// `(program_hash, image_sample_lz_byte_offset)` pairs for the 6 distant-light profile shaders.
pub(super) const LAMP_PROFILES: &[(u64, usize)] = &[
    (0x55e5_2a40_b5d7_9b20, 0x1600),
    (0xa885_ba5d_98ce_46bf, 0x1720),
    (0x5d43_8990_2b7a_1230, 0x1844),
    (0x84d6_9062_8d0f_4d29, 0x195c),
    (0x3418_d12b_aef0_2f3c, 0x08cc),
    (0x9ef4_880c_6edb_2123, 0x0adc),
];
