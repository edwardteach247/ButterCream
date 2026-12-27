// The entries of `by_hash::REFLECTION_CACHE`: data only, read by the code there.
//
// Five programs resolve the reflections over time. Each first fills a cache in group memory with
// the reflection texels its group of 8 x 8 pixels reads: the group's own and two more on each
// side. The title runs them with reflections of half the screen's size, where a group lies on
// 4 x 4 texels, and gives the cache the 8 x 8 entries that takes. With reflections of the
// screen's size a group lies on 8 x 8 texels and reads 12 x 12 entries: the last rows then come
// out as texels of the next column, and the last columns as entries nothing wrote. In two of the
// programs those lie past the group memory the header asks for. On the screen that is a grid of
// lines every 8 pixels over whatever has reflections.
//
// The title's cache: texel (x, y) is entry `x * 8 + y`, its colour 12 bytes at 12 * entry behind
// the first 256 or 260 bytes, its position 4 bytes at 4 * entry in front of the colours. One pass
// fills the 64 entries, thread i the texel (i & 7, i >> 3).
//
// Ours: 16 entries a column, so texel (x, y) is entry `x * 16 + y`. Three passes fill x 0..15 and
// y 0..11, index i the texel (i & 15, i >> 4). The colours stay where they were, and the positions
// go behind the last of them, at byte 3332. That ends at byte 4356 (`REFLECTION_CACHE_BYTES =
// 4608`). Reflections of half the size read the same texels as before, each at its place in our
// cache.
//
// Changed in each program: the two instructions that make (x, y) of an index, the test that ends
// the fill, every shift that makes an entry of an x, and the offset of each write and read of a
// position. The fill's test puts in EXEC the threads that are done. The title's
// (`v_cmpx_gt_u32 exec, 0xffffffc0, index`) lets them go after one pass, ours in the pass of
// index 128 and up.
//
// Disjoint from `34992f2b`'s five resolution-independent fixes in `by_hash/code.rs`
// (`0x180`, `0x904`, `0x928`, `0x224c`, `0x2320`).
//
// Ported from `02-larpcity` `00ef22507` (#1451, GPL-3.0-or-later): the first two programs' rules
// are zeldapkmn's (backported by MarkPorohnja), the other three's the Coroq contributors'.
&[
    // CS_TemporalResolve2_Opaque_FrameStatistics (71883e40620a567a)
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x2a8, to: 0x2b0, words: &[0x3616_0E8F, 0x2C18_0E84], every_host: true }, // v_and_b32 v11, 15, v7; v_lshrrev_b32 v12, 4, v7
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x3a8, to: 0x3b0, words: &[0xD746_000B, 0x0431_090B], every_host: true }, // v_lshl_add_u32 v11, v11, 4, v12
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x478, to: 0x488, words: &[0xD834_0D04, 0x0000_0C13, 0x7DA6_0EFF, 0x0000_0080], every_host: true }, // ds_write_b32 v19, v12 offset:3332; v_cmpx_le_u32 exec, 128, v7
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x668, to: 0x670, words: &[0xD746_0006, 0x042D_090C], every_host: true }, // v_lshl_add_u32 v6, v12, 4, v11
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x7e8, to: 0x7f0, words: &[0xD747_0027, 0x0212_180C], every_host: true }, // v_add_lshl_u32 v39, s12, v12, 4
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x868, to: 0x870, words: &[0xD8D8_0D04, 0x2B00_002B], every_host: true }, // ds_read_b32 v43, v43 offset:3332
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0x938, to: 0x940, words: &[0xD8D8_0D04, 0x2B00_002B], every_host: true }, // ds_read_b32 v43, v43 offset:3332
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0xa08, to: 0xa10, words: &[0xD8D8_0D04, 0x2B00_002B], every_host: true }, // ds_read_b32 v43, v43 offset:3332
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0xad8, to: 0xae0, words: &[0xD8D8_0D04, 0x2B00_002B], every_host: true }, // ds_read_b32 v43, v43 offset:3332
    Code { len: 8512, fnv: 0x425f_4f8e_ab8c_7578, from: 0xba4, to: 0xbac, words: &[0xD8D8_0D04, 0x2A00_002A], every_host: true }, // ds_read_b32 v42, v42 offset:3332
    // TemporalResolve1_Alpha (34992f2b65a789a5)
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x2d0, to: 0x2d8, words: &[0x361C_0C8F, 0x2C1E_0C84], every_host: true }, // v_and_b32 v14, 15, v6; v_lshrrev_b32 v15, 4, v6
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x39c, to: 0x3a4, words: &[0xD746_000E, 0x043D_090E], every_host: true }, // v_lshl_add_u32 v14, v14, 4, v15
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x470, to: 0x480, words: &[0xD834_0D04, 0x0000_0F15, 0x7DA6_0CFF, 0x0000_0080], every_host: true }, // ds_write_b32 v21, v15 offset:3332; v_cmpx_le_u32 exec, 128, v6
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x8c8, to: 0x8d0, words: &[0xD746_0009, 0x0421_0907], every_host: true }, // v_lshl_add_u32 v9, v7, 4, v8
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xa48, to: 0xa50, words: &[0xD747_001B, 0x0212_0F1B], every_host: true }, // v_add_lshl_u32 v27, v27, v7, 4
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xab0, to: 0xab8, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xb6c, to: 0xb74, words: &[0xD746_001E, 0x0421_091B], every_host: true }, // v_lshl_add_u32 v30, v27, 4, v8
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xbd0, to: 0xbd8, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xc98, to: 0xca0, words: &[0xD747_001C, 0x0212_0F1C], every_host: true }, // v_add_lshl_u32 v28, v28, v7, 4
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xd00, to: 0xd08, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0xdd8, to: 0xde0, words: &[0x3434_2E84, 0x3432_3084], every_host: true }, // v_lshlrev_b32 v26, 4, v23; v_lshlrev_b32 v25, 4, v24
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x1008, to: 0x100c, words: &[0x343E_3E84], every_host: true }, // v_lshlrev_b32 v31, 4, v31
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x1020, to: 0x1028, words: &[0xD8D8_0D04, 0x1B00_001B], every_host: true }, // ds_read_b32 v27, v27 offset:3332
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x12b8, to: 0x12bc, words: &[0x343E_3E84], every_host: true }, // v_lshlrev_b32 v31, 4, v31
    Code { len: 9728, fnv: 0x4a91_3b36_d8c4_f41d, from: 0x12d0, to: 0x12d8, words: &[0xD8D8_0D04, 0x1B00_001B], every_host: true }, // ds_read_b32 v27, v27 offset:3332
    // the opaque resolve's build with a second loop over the neighbours
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x230, to: 0x238, words: &[0x3616_028F, 0x2C18_0284], every_host: true }, // v_and_b32 v11, 15, v1; v_lshrrev_b32 v12, 4, v1
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x330, to: 0x338, words: &[0xD746_000B, 0x0431_090B], every_host: true }, // v_lshl_add_u32 v11, v11, 4, v12
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x400, to: 0x410, words: &[0xD834_0D04, 0x0000_0C13, 0x7DA6_02FF, 0x0000_0080], every_host: true }, // ds_write_b32 v19, v12 offset:3332; v_cmpx_le_u32 exec, 128, v1
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x5a0, to: 0x5a8, words: &[0xD746_0001, 0x0435_090C], every_host: true }, // v_lshl_add_u32 v1, v12, 4, v13
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x710, to: 0x718, words: &[0xD747_0019, 0x0212_1807], every_host: true }, // v_add_lshl_u32 v25, s7, v12, 4
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x770, to: 0x778, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x840, to: 0x848, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x910, to: 0x918, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0x9e0, to: 0x9e8, words: &[0xD8D8_0D04, 0x1E00_001E], every_host: true }, // ds_read_b32 v30, v30 offset:3332
    Code { len: 8512, fnv: 0x7e3c_ed6b_269c_dc97, from: 0xab0, to: 0xab8, words: &[0xD8D8_0D04, 0x2000_0020], every_host: true }, // ds_read_b32 v32, v32 offset:3332
    // its build with the colours at byte 256
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x220, to: 0x228, words: &[0x3616_108F, 0x2C18_1084], every_host: true }, // v_and_b32 v11, 15, v8; v_lshrrev_b32 v12, 4, v8
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x320, to: 0x328, words: &[0xD746_000B, 0x0431_090B], every_host: true }, // v_lshl_add_u32 v11, v11, 4, v12
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x3f0, to: 0x400, words: &[0xD834_0D04, 0x0000_0C13, 0x7DA6_10FF, 0x0000_0080], every_host: true }, // ds_write_b32 v19, v12 offset:3332; v_cmpx_le_u32 exec, 128, v8
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x594, to: 0x59c, words: &[0xD746_0008, 0x041D_0906], every_host: true }, // v_lshl_add_u32 v8, v6, 4, v7
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x700, to: 0x708, words: &[0xD747_001D, 0x0212_0C07], every_host: true }, // v_add_lshl_u32 v29, s7, v6, 4
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x760, to: 0x768, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x830, to: 0x838, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x900, to: 0x908, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0x9d0, to: 0x9d8, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 7168, fnv: 0x1b47_fc62_14f0_1eab, from: 0xaa0, to: 0xaa8, words: &[0xD8D8_0D04, 0x2000_0020], every_host: true }, // ds_read_b32 v32, v32 offset:3332
    // the smallest build, two halves of neighbours with the colours at byte 256
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x210, to: 0x218, words: &[0x3618_128F, 0x2C1A_1284], every_host: true }, // v_and_b32 v12, 15, v9; v_lshrrev_b32 v13, 4, v9
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x2b4, to: 0x2bc, words: &[0xD746_000C, 0x0435_090C], every_host: true }, // v_lshl_add_u32 v12, v12, 4, v13
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x388, to: 0x398, words: &[0xD834_0D04, 0x0000_0D13, 0x7DA6_12FF, 0x0000_0080], every_host: true }, // ds_write_b32 v19, v13 offset:3332; v_cmpx_le_u32 exec, 128, v9
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x688, to: 0x690, words: &[0xD746_0006, 0x0425_0908], every_host: true }, // v_lshl_add_u32 v6, v8, 4, v9
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x838, to: 0x840, words: &[0xD747_001D, 0x0212_1007], every_host: true }, // v_add_lshl_u32 v29, s7, v8, 4
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x8a0, to: 0x8a8, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0x978, to: 0x980, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0xa50, to: 0xa58, words: &[0xD8D8_0D04, 0x2000_0020], every_host: true }, // ds_read_b32 v32, v32 offset:3332
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0xad0, to: 0xad8, words: &[0xD747_001D, 0x0212_1007], every_host: true }, // v_add_lshl_u32 v29, s7, v8, 4
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0xb38, to: 0xb40, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0xc10, to: 0xc18, words: &[0xD8D8_0D04, 0x2100_0021], every_host: true }, // ds_read_b32 v33, v33 offset:3332
    Code { len: 6272, fnv: 0x9182_a516_b505_e2ab, from: 0xce8, to: 0xcf0, words: &[0xD8D8_0D04, 0x2000_0020], every_host: true }, // ds_read_b32 v32, v32 offset:3332
]
