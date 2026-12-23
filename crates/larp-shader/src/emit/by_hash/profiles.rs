// The entries of `by_hash::PROFILE_GROUPS`: per-shader optimization profiles (`OptProfile`),
// grouped by profile to eliminate per-row enum repetition (97 verified hashes across 15 profiles).
// Not part of `crate::sources()`: each program's cache key takes what applies (`rules_for`).
//
// `V7-D2` full 97-pin audit vs `OptProfile::Auto` (`bitcode/opt.rs::opt_config_for`):
// - `LARP_PROFILES_AUTO_BUDGET=1` (default OFF) routes 31/97 non-replacement-overlapping
//   audited pins through `Auto`'s continuous per-loop VGPR pressure budget (preserving the
//   5 `shaders/replace/` overlaps in that set: `2561af95`, `48e74d16`, `940c2635`,
//   `d9fcb8a4`, `df11dcd0`, which are default-path dead under `LARP_SHADER_REPLACE=1`
//   and retained strictly for `LARP_SHADER_REPLACE=0` fallback until replacement
//   retirement completes).
// - `LARP_RETIRE_PROFILE_PINS=1` (default OFF for safe A/B testing with `visual-guard` + `CardTimes`)
//   retires all **36 redundant pins** covered by `Auto`'s generalized register-pressure budgeting
//   (exact table `RETIRED_PIN_CANDIDATES` in `bitcode/opt.rs`, logged once with count `36/97`):
//   - 23 `AggressiveSinkRematWide` (`Auto` tier when `loop_backedge_vgprs > 80`)
//   - 10 `WideLoads` (`Auto` default tier when `< 84` VGPRs)
//   -  3 `BalancedRematWide` (`Auto` high-pressure tier when `>= 84` VGPRs / high-LDS / `>= 64` + `>= 10` inv)
// - **61 pins KEPT pinned** (distinct `OptConfig` combinations `Auto` does not emit identically,
//   awaiting live `CardTimes` A/B before permanent removal):
//   - 18 `BalancedSinkRematWide`, 8 `LoopOnlyDescWide`, 8 `NoHoistWide`, 7 `Standard`,
//     4 `AggressiveSinkRemat`, 4 `BalancedSinkRemat`, 3 `NoFixed`, 3 `NoHoist`,
//     2 `RematOnly`, 2 `BalancedRemat`, 1 `AggressiveRemat`, 1 `Aggressive`.
// - All 97 entries remain present in this `include!()` slice so `by_hash.rs:1930` stays valid.
// - Cross-audit: 6 hashes overlap orthogonal `tune_table.rs` entries (no `OptProfile` override);
//   12 hashes also have files in `shaders/replace/` (`1cd9bc63`, `21e71a82`, `2561af95`,
//   `2dc364df`, `3084ebdc`, `488b12f5`, `48e74d16`, `6318f669`, `78a7a69c`, `940c2635`,
//   `d9fcb8a4`, `df11dcd0`) — keep pinned until replacement retirement finishes.
&[
    (OptProfile::AggressiveSinkRematWide, &[
        0x9c15_f00b_c280_65f6, 0xd6db_a265_fd10_bc2b, 0x776d_835d_a5ff_a646, 0xc7fe_ccae_4e01_e454,
        0x8bbc_bda6_008e_aa37, 0xf8f5_0ab8_5e7b_10bb, 0x90fe_2f65_e9e5_89b5, 0x87df_9971_1607_dd60,
        0x915e_d81e_a580_a276, 0x5e3d_d99e_0f06_7aee, 0x5929_3999_0765_7ce3, 0xc1d6_4482_b14e_4034,
        0x34b1_a6c4_2a50_41a5, 0xed73_4c95_3c0e_ac78, 0x6a17_862d_b2c7_0793, 0x2561_af95_77c4_7289,
        0x56a8_4ca7_3fca_9a9c, 0x02ff_1207_8399_abd9, 0x940c_2635_dc13_12f4, 0x42b6_5101_6277_2158,
        0x2932_083e_8535_5dab, 0xdf4b_2c77_98c1_4c90, 0xd9fc_b8a4_425f_c59b,
    ]),
    (OptProfile::BalancedSinkRematWide, &[
        0xc9da_71da_40af_2e28, 0x481d_8caa_494c_661c, 0xa53a_7977_fe76_2268, 0xbc6c_a78d_5425_c179,
        0xcd5a_af9c_a7c2_d8ee, 0x5a85_914b_4dbf_77fa, 0xafa8_b72f_7a6e_0236, 0x5114_3b3b_48a0_06c2,
        0xa764_02b7_1586_13cf, 0xb8ca_32a6_899b_87fb, 0x8c8f_0165_ddd5_199d, 0x4cde_9067_81d9_b043,
        0x2dc3_64df_5d32_78b8, 0x31d7_0320_7b51_549a, 0x321d_411b_20a3_5ef9, 0x4e1c_a500_1ecc_bd27,
        0xff2a_fa5e_9a46_0ff0, 0x3084_ebdc_38f9_b9ec,
    ]),
    // `OptProfile::Auto` default-tier overlap candidates (10): pinned against high-pressure drift.
    (OptProfile::WideLoads, &[
        0x5a51_983c_7d66_607b, 0x7a07_1f90_6f98_311b, 0x407e_2119_439e_40e1, 0x9be0_3685_02fe_75a0,
        0xd997_8c76_c746_d809, 0x6695_d7f5_e3f6_d351, 0x3488_a056_7a9d_10df, 0x8fc7_2d8f_a74c_12f0,
        0x0a2e_a81c_a59d_6510, 0x19ac_d330_dacc_8f32,
    ]),
    (OptProfile::LoopOnlyDescWide, &[
        0xcf7a_9d32_8289_d2a8, 0x9938_c251_a313_fe28, 0xb6df_66af_105d_8b2d, 0xbba9_0b2f_0ff2_eada,
        0x231d_2daa_6678_9312, 0x9a6e_b0b3_5e95_6927, 0x94d2_8115_1ca5_8b4f, 0xef54_0905_3e14_aa82,
    ]),
    (OptProfile::NoHoistWide, &[
        0x919b_afe0_17d5_9512, 0x5b6e_ed17_c131_f881, 0xe5a6_ec76_5799_0b89, 0xa0f0_a3c9_7bd2_074d,
        0x4ee6_e34d_8e00_8c63, 0x6608_1415_3af4_3185, 0x7842_e2ce_8ccd_9280, 0x919d_6cf0_7d39_b9f8,
    ]),
    // Explicit Standard pins guarding hot-loop shaders from Auto Balanced/WideLoads promotion.
    (OptProfile::Standard, &[
        0xbad0_1f53_f532_48e5, 0x1171_43a2_78e9_a631, 0x6318_f669_e4f1_7d65, 0x1af4_a50c_7fb4_0c97,
        0x8cb2_7ccf_2d50_c606, 0x982f_3ccc_d5c0_4294, 0x488b_12f5_81b3_7bfc,
    ]),
    (OptProfile::AggressiveSinkRemat, &[
        0xf133_e35e_fed2_a48a, 0x0a5e_cfee_6b79_e13b, 0x818a_9a0e_c6a5_3abb, 0x093c_6454_6c55_554e,
    ]),
    (OptProfile::BalancedSinkRemat, &[
        0xbe6c_e5d8_49d5_1127, 0x20b7_8ee1_2ecd_b57d, 0x78a7_a69c_077e_cfdc, 0xb36c_288f_ccc7_67b0,
    ]),
    // `OptProfile::Auto` high-pressure-tier overlap candidates (3): pinned against threshold drift.
    (OptProfile::BalancedRematWide, &[
        0xdf11_dcd0_12cd_7382, 0x48e7_4d16_cbfa_45e3, 0xa944_b2f7_3276_0372,
    ]),
    (OptProfile::NoFixed, &[0xa3d1_a26a_d0c8_c2cd, 0x348e_1e8c_414c_7eca, 0xab54_55fc_6abb_804f]),
    (OptProfile::NoHoist, &[0x922e_1d0e_e1e1_9a85, 0x1c81_6562_6a58_1de4, 0x21e7_1a82_55a2_3fba]),
    (OptProfile::RematOnly, &[0x3711_fdad_4565_38a1, 0xea2e_adde_5509_0b27]),
    (OptProfile::BalancedRemat, &[0x5cf0_0dc3_9042_edaf, 0x1cd9_bc63_4417_a981]),
    (OptProfile::AggressiveRemat, &[0x6bb4_93a3_9685_ddcc]),
    (OptProfile::Aggressive, &[0x3989_71d1_222d_8f95]),
]
