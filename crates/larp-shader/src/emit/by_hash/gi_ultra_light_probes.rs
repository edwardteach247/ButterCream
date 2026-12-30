// The entries of `by_hash::GI_ULTRA_LIGHT_PROBES`: data only, read by the code there.
//
// Ported from `02-larpcity` `83f3af14d` (#1657, GPL-3.0-or-later; find and words from the
// Visix fork, GPL-3.0-or-later).
//
// GI Ultra (`global_illumination_quality` ultra) makes the world's light probes of 32 x 32 texels;
// the title's quality levels on the console stop at 16 x 16 (the table at 0x6b4d760, +0xf0). A
// probe's texels are kept in LDS while they are integrated, and this program's LDS (5,120 bytes)
// and layout are for 16 x 16; the two others that integrate a probe have the room for 32 x 32. At
// ultra its texels land on its own sums and behind its LDS. The probes' light is then wrong and
// changes with every update: coloured, moving stripes in mirrors, whose materials read these
// probes.
//
// 5ed77e9e8f084dea, CS_Primary_PrefilterAndIntegrateIrradianceSH (32-lane waves, a group of one
// wave): texel (x, y) is the entry `x * 16 + y`, three dwords from byte 0, which ends at 0xc00 for
// 16 x 16; the sums over the lanes are at 0xc00-0x12ff. The rules put the entries behind the sums,
// at 0x1400 + 12 * (x * 32 + y), in the store and in the four reads. No other address changes, and
// at 16 x 16 every read finds what it found before. The room for it is in
// `by_hash::GI_ULTRA_LIGHT_PROBE_BYTES` (17,408 bytes).
&[
    // The store.
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x2bc,
        to: 0x2c4,
        every_host: true,
        words: &[
            0xD746_0027, 0x04A1_0B27, // 2bc v_lshl_add_u32 v39, v39, 5, v40
        ],
    },
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x34c,
        to: 0x350,
        every_host: true,
        words: &[
            0x164E_4E8C, // 34c v_mul_u32_u24 v39, 12, v39
        ],
    },
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x3b8,
        to: 0x3c0,
        every_host: true,
        words: &[
            0x4A4E_4EFF, 0x0000_1400, // 3b8 v_add_nc_u32 v39, 0x1400, v39
        ],
    },
    // The reads of the filter at the probe's size.
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x28b4,
        to: 0x28c8,
        every_host: true,
        words: &[
            0xD746_001A, 0x0469_0B1B, // 28b4 v_lshl_add_u32 v26, v27, 5, v26
            0xD543_001C, 0x03FD_191A, 0x0000_1400, // 28bc v_mad_u32_u24 v28, v26, 12, 0x1400
        ],
    },
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x2acc,
        to: 0x2ae0,
        every_host: true,
        words: &[
            0xD746_001A, 0x0469_0B1B, // 2acc v_lshl_add_u32 v26, v27, 5, v26
            0xD543_001C, 0x03FD_191A, 0x0000_1400, // 2ad4 v_mad_u32_u24 v28, v26, 12, 0x1400
        ],
    },
    // Of the filter at a quarter of it.
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x3284,
        to: 0x3298,
        every_host: true,
        words: &[
            0xD746_0019, 0x0465_0B1A, // 3284 v_lshl_add_u32 v25, v26, 5, v25
            0xD543_001B, 0x03FD_1919, 0x0000_1400, // 328c v_mad_u32_u24 v27, v25, 12, 0x1400
        ],
    },
    Code {
        len: 14528,
        fnv: 0x6adf_0d11_6bee_b3e7,
        from: 0x349c,
        to: 0x34b0,
        every_host: true,
        words: &[
            0xD746_0019, 0x0465_0B1A, // 349c v_lshl_add_u32 v25, v26, 5, v25
            0xD543_001B, 0x03FD_1919, 0x0000_1400, // 34a4 v_mad_u32_u24 v27, v25, 12, 0x1400
        ],
    },
]
