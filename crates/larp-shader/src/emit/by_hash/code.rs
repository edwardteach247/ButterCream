// The entries of `by_hash::CODE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
{
// PS_PedTexturedCutOutTint_Zero's entry into its ordered section with no earlier wave to
// wait for: the stretch of the entries of its ten builds below, from the first read of
// s18 (+0x00) to the last read of the exiting wave's id (+0x88). The words are those of
// the title's code but the nine marked.
const POPS_NOTHING_TO_WAIT_FOR: &[u32] = &[
    0xBE81_0380, // +0x00 s_mov_b32 s1, 0 (s_bfe_u32 s1, s18, 28, 2 in the title's code: the packer)
    0xBF80_0000, // +0x04 s_nop 0 (the literal of the s_bfe_u32)
    0x7E18_0F0C, // +0x08 v_cvt_u32_f32 v12, v12
    0x7E1C_0F0E, // +0x0c v_cvt_u32_f32 v14, v14
    0xBE82_0381, // +0x10 s_mov_b32 s2, 1 (s_bfe_u32 s2, s18, 0, 10: the wave's own id)
    0xBF80_0000, // +0x14 s_nop 0
    0x7E16_0F0B, // +0x18 v_cvt_u32_f32 v11, v11
    0x8F01_8101, // +0x1c s_lshl_b32 s1, s1, 1
    0x3418_1886, // +0x20 v_lshlrev_b32 v12, 6, v12
    0x341C_1C8B, // +0x24 v_lshlrev_b32 v14, 11, v14
    0xBE85_0380, // +0x28 s_mov_b32 s5, 0 (s_bfe_u32 s5, s18, 16, 10: the newest overlapped wave's id)
    0xBF80_0000, // +0x2c s_nop 0
    0xBE84_0702, // +0x30 s_not_b32 s4, s2
    0xBE80_0380, // +0x34 s_mov_b32 s0, 0 (s_lshr_b32 s0, s18, 31: whether an earlier wave overlaps)
    0x8801_8101, // +0x38 s_or_b32 s1, s1, 1
    0x8105_0405, // +0x3c s_add_i32 s5, s5, s4
    0xD772_000B, // +0x40 v_or3_b32 v11, v12, v11, v14
    0x043A_170C, // +0x44
    0x7E08_0F04, // +0x48 v_cvt_u32_f32 v4, v4
    0xBF06_8000, // +0x4c s_cmp_eq_u32 s0, 0
    0xB981_1019, // +0x50 s_setreg_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), s1
    0x8580_807E, // +0x54 s_cselect_b64 s[0:1], exec, 0
    0x8102_0481, // +0x58 s_add_i32 s2, 1, s4 (src_pops_exiting_wave_id for the 1)
    0x3418_1690, // +0x5c v_lshlrev_b32 v12, 16, v11
    0x3616_08FF, // +0x60 v_and_b32 v11, lit(0x0000ffff), v4
    0x0000_FFFF, // +0x64
    0xBF08_0502, // +0x68 s_cmp_gt_u32 s2, s5
    0x8582_807E, // +0x6c s_cselect_b64 s[2:3], exec, 0
    0xD76F_0004, // +0x70 v_lshl_or_b32 v4, v11, 4, 15
    0x023D_090B, // +0x74
    0x8880_0200, // +0x78 s_or_b64 s[0:1], s[0:1], s[2:3]
    0x87EA_007E, // +0x7c s_and_b64 vcc, exec, s[0:1]
    0xBF87_0004, // +0x80 s_cbranch_vccnz to +0x94 (past the wait)
    0xBF8E_FFFF, // +0x84 s_sleep 0xffff
    0x8100_0481, // +0x88 s_add_i32 s0, 1, s4 (src_pops_exiting_wave_id for the 1)
];
&[
    // CS_DefragHeap_ComputeRelocations: thread groups of 128, two console waves, LDS.
    //
    // What the program does, between its `s_barrier`s (LDS offsets in bytes):
    //   0x000-0x0b0  thread 0 zeroes LDS[0], [4], [8] and copies six constants to [12]..[32].
    //   0x0b4-0x5e4  the scan. Threads 0..63 (`v_cmpx_gt_u32 64, v0` at 0xcc: console wave 0)
    //                walk the heap's blocks up from the first (LDS[20]) and list the free ones
    //                of two units or more: tag word to LDS[0x2024 + 4n], footer offset to
    //                LDS[0x3024 + 4n], count in LDS[4]. Threads 64..127 (the other lanes, 0x34c:
    //                wave 1) walk down from the last block's footer (LDS[16]) and list the used
    //                ones: tag word to LDS[0x24 + 4n], header offset to LDS[0x1024 + 4n], count
    //                in LDS[0].
    //   0x5e8-0x618  thread 0 clamps both counts to the lists' capacity (LDS[12]).
    //   0x61c-0x8f4  every thread t takes the used blocks t, t + 128, ... and looks for room in
    //                the free blocks in list order, claiming it with `ds_cmpst_rtn_b32` on the
    //                free block's word (retried until it holds or the room is gone); a block
    //                that found room takes a slot of the output with `ds_add_rtn_u32` on LDS[8].
    //   0x8f8-0xa68  per thread: the lists' tags written back to the heap.
    //   0xa6c-       thread 0 writes (LDS[8], 1, 1), the number of moves, to a buffer of its
    //                own (by its shape the arguments of a later dispatch).
    //
    // What the two console waves of a group share through LDS. In the scan: nothing but the
    // constants thread 0 wrote before the first barrier. Wave 0 reads and writes LDS[4] and the
    // lists at 0x2024 and 0x3024 only; wave 1 LDS[0] and the lists at 0x24 and 0x1024 only.
    // After the barrier at 0x5e4 they share everything, and the code is written for that: the
    // counts and the lists are only read (0x624-0x6cc, 0x8cc, 0x900-0xa28) except the free
    // blocks' words, which change by compare-and-store alone (0x7a4), and LDS[8], by atomic
    // add alone (0x898). No lane relies on what another lane of its wave did an instruction
    // earlier, so from 0x5e4 on the program is right a lane at a time, as every multi-wave
    // program with LDS is translated; the order in which threads win a free block or an output
    // slot is as open on the console (its two waves race) as on the host.
    //
    // The scan is the part that needs a wave of 64, and no exchange between host waves can
    // give it one: the two console waves run different loops for different numbers of rounds,
    // so a group barrier inside either would wait for threads that never come. But the scan is
    // a serial walk that the console only spreads over a wave. Each round takes the next 64
    // blocks: lane i walks i blocks on from the round's first (0x15c-0x1d0, the loop that ends
    // for a lane when `s21 >= v0`) and holds block i, or -1 once the walk passes the heap's
    // end (0x154, 0x1c8); the lanes whose block qualifies (0x214-0x234) take the list slots
    // LDS[4] + `v_mbcnt` (0x24c-0x26c) and store while the slot is below the capacity
    // (0x274-0x288); lane 63 adds `s_bcnt1_i32_b64` of them to LDS[4] (0x2b4-0x2c4) and, if
    // it held a block, the list is not full and the heap not at its end, steps to block 64
    // (0x2d8-0x31c), which `v_readlane_b32 ..., 63` hands the next round as its first
    // (0x32c-0x348). So block n of the walk is lane n % 64 of round n / 64, its list slot is
    // the number of qualifying blocks before it, and the walk goes on, round by round, to the
    // heap's end or to the first round's end at which the count has reached the capacity
    // (blocks that qualify past the capacity are counted and not stored; the clamp at 0x5e8
    // takes the count back). Wave 1's scan (0x34c-0x5d8) is the same downwards with `v0 - 64`
    // for the lane, a signed compare against the first block (0x3f4, 0x468, 0x578) and "used"
    // (0x4b8) for the test.
    //
    // The replacement is that walk, done once by one lane for each console wave (thread 0
    // for wave 0, thread 64 for wave 1; all other threads skip it): the same blocks' tags
    // loaded (each once, where the console's lanes load it up to 64 times over) and no
    // other dword of the heap, the same words to the same LDS dwords, the same final counts.
    // It keeps the console's rounds (an inner loop of 64, an outer one), so no loop runs
    // more often than the console's, which matters where the translation cuts loops short
    // (`lower::LOOP_LIMIT`). It has no cross-lane instruction, and it is itself valid console
    // code with the same result. Registers: it writes v5..v12 and s2, s3, which the code after
    // 0x5dc sets before reading (the console's scan leaves v2, v5..v11, v14, v15 and
    // s2..s7, s14, s18..s25 behind as scratch too); it reads v0, v4, v24, v25 and the heap's
    // descriptor (s8..s11) and touches no other register.
    //
    // Checked outside the translator by interpreting both codes, the console's in waves of 64
    // and the replacement a lane at a time, on well-formed and on arbitrary heaps: LDS after
    // the scan and the heap dwords read are identical, and so are the program's final outputs
    // wherever the order of the atomics is fixed.
    // The program 02384a60fda6f2d0 (the first 16 hex digits of its container's BLAKE3).
    Code {
        len: 2880,
        fnv: 0xbb0a_7864_d480_5479,
        from: 0xcc,
        to: 0x5dc,
        every_host: false,
        words: DEFRAG_SCAN,
    },
    // The same program in another build, 22338086ea4c5364: 2880 bytes too, and outside
    // 0xcc..0x5dc its instruction words are those of 02384a60fda6f2d0 but for the payloads of the
    // two `v_nop`s at 0x0 and 0xc. Inside, the compiler ordered independent instructions
    // otherwise: the moves at 0x130/0x138, 0x208/0x20c and 0x3d4/0x3d8 swapped, the operands of
    // `s_and_b64` at 0x230 commuted. So what the replacement reads (v0, v4, v24, v25, s8..s11,
    // set before 0xcc) and what the code after 0x5dc reads of it are the same.
    Code {
        len: 2880,
        fnv: 0xd18d_1f34_9527_02ae,
        from: 0xcc,
        to: 0x5dc,
        every_host: false,
        words: DEFRAG_SCAN,
    },
    // CalcChunkOffsets (the tessellation's compute pass): the mesh dispatch record it writes.
    //
    // A mesh dispatch of the console has one dimension. Its indirect signature is a single
    // mesh argument of 12 bytes (the title's descriptor at RVA 0x024794E8), its direct call is
    // always (x, 1, 1) (`gctx_dispatch_mesh` RVA 0x0555E640), and the console's mesh programs
    // read the group's x alone: a record means x groups whatever its second and third
    // dwords hold. On the host the same 12 bytes are the three counts of `DispatchMesh`, and
    // the dispatch runs x * y * z groups. The host reads the record itself, so the rule
    // "x groups" can be kept only where a record is written. Every writer of mesh records
    // stores (x, 1, 1) (the batch cull's InitArgs; the frame heap's defaults, the title's
    // constant at RVA 0x0615D5E0) but this program: at 0x24c it stores v[4:7] = (the groups of
    // the three chunk sizes summed at 0x224, 0, 0, 0), the record
    // `pass_meshlet_tess_draw_groups_q` RVA 0x0325B330 executes, which on the host is a dispatch
    // of x * 0 * 0 groups: every tessellated draw empty.
    //
    // The replacement stores (x, 1, 1, 0): the two moves of 0 into v5 and v6 at 0x1c4 and
    // 0x1c8 become moves of 1. Nothing reads v5 or v6 between them and the store at 0x24c
    // (the stores at 0x230-0x240 take v[14:17], v[0:3] and v[10:13]), and v7, the record's
    // fourth dword, stays 0. On the console the code is as valid and draws the same.
    // The program 792af18f4ca4c474 (the first 16 hex digits of its container's BLAKE3).
    Code {
        len: 768,
        fnv: 0x89a2_528d_b866_59d0,
        from: 0x1c4,
        to: 0x1cc,
        every_host: true,
        words: &[
            0x7E0A_0281, // 1c4 v_mov_b32 v5, 1
            0x7E0C_0281, // 1c8 v_mov_b32 v6, 1
        ],
    },
    // PS_PedTexturedCutOutTint_Zero, ten builds: the console's lowering of rasterizer-ordered
    // views (primitive-ordered pixel shading). Their stage word SPI_SHADER_PGM_RSRC2_PS (stage
    // data +0x128) has LOAD_COLLISION_WAVEID (bit 25) set, the only ten of the title's pixel
    // programs with it, so the hardware loads the collision wave id into s18, the register
    // after the user registers. The stretch (`POPS_NOTHING_TO_WAIT_FOR`, at 0x2d3c in the
    // builds of 12,544 bytes of code and at 0x2f94 in those of 13,120; the same words in all
    // ten) decodes it: bits 28-29 the packer, written to HW_REG_POPS_PACKER (+0x50); bits 0-9
    // the wave's own id; bits 16-25 the newest earlier wave that covers a pixel of this one;
    // bit 31 whether there is one. With bit 31 clear, s[0:1] = EXEC (+0x54) and the branch at
    // +0x80 skips the wait; else, unless the newest overlapped wave has already gone, the wave
    // sleeps at +0x84 and reads src_pops_exiting_wave_id (operand 239) until it has. Behind
    // the stretch the program reads and writes three UAVs at the pixel (the images of the
    // table at 0x1de0, 0x1e00, 0x1e60: loads with glc dlc, stores with glc) and sends
    // MSG_ORDERED_PS_DONE.
    //
    // The host has neither value, and the translator refuses both. The replacement decodes
    // the collision wave id 1 (wave 1, packer 0, nothing overlapping: bit 31 clear) and reads
    // 1 for the exiting wave. For a wave that has nothing to wait for, that is the title's own
    // path: s[0:1] = EXEC, the branch skips the wait. What differs is only in values nothing
    // reads behind the stretch: s1, s2, s4, s5, SCC and the packer's field (s[0:1], s[4:5] and
    // VCC are written right after it, s[2:3] before any read on either way on, the fall-through
    // and the branch to the end of the section). The exiting id is 1 and not 0 so that the
    // loop, if it were entered, would leave after one round (1 + !1 = 0xffffffff is above
    // s5 = 0 + !1); with 0 it would never leave.
    //
    // Every wave so runs the section at once, with no wait of its own: the ordering the
    // console's wait gives comes from the three UAVs declared rasterizer ordered
    // (`by_hash::ORDERED_VIEWS`), under which the host orders the accesses of overlapping
    // fragments at one pixel in primitive order.
    // The program 8c5ae9ea0f2158eb (the first 16 hex digits of its container's BLAKE3).
    Code {
        len: 12544,
        fnv: 0xc0b5_fee4_8189_eac6,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, a76619e2dcb45652.
    Code {
        len: 12544,
        fnv: 0x0d3d_a701_c314_2bfc,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, aafcf40b30b9df18.
    Code {
        len: 12544,
        fnv: 0x9dae_2159_b3ba_f2da,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, c1dacd75698a5db8.
    Code {
        len: 12544,
        fnv: 0x360c_f888_fda3_ba53,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, c94ff21793ffd81e.
    Code {
        len: 12544,
        fnv: 0xb9e3_5213_7512_6957,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, f0296ce9fbe481cb.
    Code {
        len: 12544,
        fnv: 0x6e52_c079_642e_05b6,
        from: 0x2d3c,
        to: 0x2dc8,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, 09cee52e3ebbdf51.
    Code {
        len: 13120,
        fnv: 0xafe8_a8de_c021_bf16,
        from: 0x2f94,
        to: 0x3020,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, 1b1bee1ab00a82b5.
    Code {
        len: 13120,
        fnv: 0x666d_e27d_4f9d_bbb1,
        from: 0x2f94,
        to: 0x3020,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, 5ac9e7769a54e90c.
    Code {
        len: 13120,
        fnv: 0x05f9_7ee1_33cf_94b3,
        from: 0x2f94,
        to: 0x3020,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // The same, bb3f113d13bd2788.
    Code {
        len: 13120,
        fnv: 0x3865_f318_9dcb_baa7,
        from: 0x2f94,
        to: 0x3020,
        every_host: true,
        words: POPS_NOTHING_TO_WAIT_FOR,
    },
    // PS_VoxelizeVisiblity: v56 is a park for scalars, lanes 0-4 (`v_writelane_b32` /
    // `v_readlane_b32`, and no other instruction names v56). The lane mask s[34:35] is parked
    // in lanes 3 and 4 at 0xa18/0xa38 and taken back at 0xe44/0xe4c; later, in the block
    // 0x2dac-0x31f0, which only the fall-through enters and leaves (no branch from outside
    // lands in 0x2dfc-0x3188 and none inside leaves it), s59 alone is parked in lane 3
    // (0x2df8) and taken back (0x3184). Where the two ways meet behind that block (0x3378),
    // the translator holds lane 3 as a mask on one edge and an opaque scalar on the other, and
    // refuses the program at 0x1020 ("an opaque lane mask"), though nothing reads lane 3 after
    // 0x3184 (the only later read of v56 is lane 0, at 0x3c6c, and no branch goes back to
    // 0xe44).
    //
    // The replacement parks s59 in lane 5, which no instruction of the program writes or
    // reads: the lane operand of the `v_writelane_b32` at 0x2df8 (its second word, 0x2dfc) and
    // of the `v_readlane_b32` at 0x3184 (0x3188). The write dominates the read and nothing
    // between writes lane 5, so s59 comes back the same, and lane 3 keeps the mask's low word,
    // which nothing reads either. On the console the code is as valid and does the same. The
    // stretch is every word from 0x2df8 to 0x3188 (whole instructions, from the
    // `v_writelane_b32` to the `v_readlane_b32`), the title's but those two.
    // The program 405bfb31f54125ae (the first 16 hex digits of its container's BLAKE3).
    Code {
        len: 17024,
        fnv: 0xa936_ffd2_ae90_59be,
        from: 0x2df8,
        to: 0x318c,
        every_host: true,
        words: &[
                0xD761_0038, // 2df8 v_writelane_b32 v56, s59 (the lane in the next word)
                0x0001_0A3B, // 2dfc the lane of v_writelane_b32 v56, s59 at 0x2df8: 5 (3 in the title's code)
                0xF408_1504, // 2e00 s_load_dwordx4 s[84:87], s[8:9], 0x000060
                0xFA00_0060, // 2e04
                0x812E_FF68, // 2e08 s_add_i32 s46, s104, lit(0x00000850)
                0x0000_0850, // 2e0c
                0xBE80_045E, // 2e10 s_mov_b64 s[0:1], s[94:95]
                0xBF8C_C07F, // 2e14 s_waitcnt lgkmcnt(0)
                0xF430_052A, // 2e18 s_buffer_load_dwordx16 s[20:35], s[84:87], s31
                0x3E00_0000, // 2e1c
                0xF430_0C2A, // 2e20 s_buffer_load_dwordx16 s[48:63], s[84:87], s92
                0xB800_0000, // 2e24
                0xBF8C_C07F, // 2e28 s_waitcnt lgkmcnt(0)
                0x7E10_0218, // 2e2c v_mov_b32 v8, s24
                0x0210_1014, // 2e30 v_cndmask_b32 v8, s20, v8, vcc
                0xD501_0008, // 2e34 v_cndmask_b32 v8, v8, s28, s[2:3]
                0x0008_3908, // 2e38
                0xD501_0008, // 2e3c v_cndmask_b32 v8, v8, s32, s[4:5]
                0x0010_4108, // 2e40
                0xD501_0008, // 2e44 v_cndmask_b32 v8, v8, s48, s[6:7]
                0x0018_6108, // 2e48
                0xF430_092A, // 2e4c s_buffer_load_dwordx16 s[36:51], s[84:87], s46
                0x5C00_0000, // 2e50
                0xD501_0008, // 2e54 v_cndmask_b32 v8, v8, s52, s[18:19]
                0x0048_6908, // 2e58
                0xD501_0008, // 2e5c v_cndmask_b32 v8, v8, s56, s[12:13]
                0x0030_7108, // 2e60
                0xD501_0008, // 2e64 v_cndmask_b32 v8, v8, s60, s[16:17]
                0x0040_7908, // 2e68
                0xF430_0D2A, // 2e6c s_buffer_load_dwordx16 s[52:67], s[84:87], s88
                0xB000_0000, // 2e70
                0xBF8C_C07F, // 2e74 s_waitcnt lgkmcnt(0)
                0xBEC2_047E, // 2e78 s_mov_b64 s[66:67], exec
                0x3412_1084, // 2e7c v_lshlrev_b32 v9, 4, v8
                0x7E10_0238, // 2e80 v_mov_b32 v8, s56
                0x0210_1034, // 2e84 v_cndmask_b32 v8, s52, v8, vcc
                0xD501_0008, // 2e88 v_cndmask_b32 v8, v8, s60, s[2:3]
                0x0008_7908, // 2e8c
                0xD501_0008, // 2e90 v_cndmask_b32 v8, v8, s64, s[4:5]
                0x0010_8108, // 2e94
                0xBEC0_047E, // 2e98 s_mov_b64 s[64:65], exec
                0xD501_0008, // 2e9c v_cndmask_b32 v8, v8, s36, s[6:7]
                0x0018_4908, // 2ea0
                0xD501_0008, // 2ea4 v_cndmask_b32 v8, v8, s40, s[18:19]
                0x0048_5108, // 2ea8
                0xD501_0008, // 2eac v_cndmask_b32 v8, v8, s44, s[12:13]
                0x0030_5908, // 2eb0
                0xD501_0008, // 2eb4 v_cndmask_b32 v8, v8, s48, s[16:17]
                0x0040_6108, // 2eb8
                0x341C_1085, // 2ebc v_lshlrev_b32 v14, 5, v8
                0x7E28_0509, // 2ec0 v_readfirstlane_b32 s20, v9
                0x7DA4_1214, // 2ec4 v_cmpx_eq_u32 exec, s20, v9
                0xBEC4_047E, // 2ec8 s_mov_b64 s[68:69], exec
                0xBEC6_047E, // 2ecc s_mov_b64 s[70:71], exec
                0x7E30_050E, // 2ed0 v_readfirstlane_b32 s24, v14
                0x7DA4_1C18, // 2ed4 v_cmpx_eq_u32 exec, s24, v14
                0xF408_0F07, // 2ed8 s_load_dwordx4 s[60:63], s[14:15], s20
                0x2800_0000, // 2edc
                0xF40C_0D31, // 2ee0 s_load_dwordx8 s[52:59], s[98:99], s24
                0x3000_0000, // 2ee4
                0xBF8C_C07F, // 2ee8 s_waitcnt lgkmcnt(0)
                0xBF80_0000, // 2eec s_nop 0x0000
                0xBF80_0000, // 2ef0 s_nop 0x0000
                0xF080_010A, // 2ef4 image_sample v8, [v28,v29], s[52:59], s[60:63] dim:SQ_RSRC_IMG_2D
                0x01ED_081C, // 2ef8
                0x0000_001D, // 2efc
                0xBEC6_3A46, // 2f00 s_andn2_wrexec_b64 s[70:71], s[70:71]
                0xBF89_FFF2, // 2f04 s_cbranch_execnz label_2ED0
                0xBEFE_0444, // 2f08 s_mov_b64 exec, s[68:69]
                0xBEC2_3A42, // 2f0c s_andn2_wrexec_b64 s[66:67], s[66:67]
                0xBF89_FFEB, // 2f10 s_cbranch_execnz label_2EC0
                0xBEFE_0440, // 2f14 s_mov_b64 exec, s[64:65]
                0xF430_112A, // 2f18 s_buffer_load_dwordx16 s[68:83], s[84:87], s88
                0xB000_0000, // 2f1c
                0x7E12_0219, // 2f20 v_mov_b32 v9, s25
                0xF430_0D2A, // 2f24 s_buffer_load_dwordx16 s[52:67], s[84:87], s92
                0xB800_0000, // 2f28
                0xBE98_047E, // 2f2c s_mov_b64 s[24:25], exec
                0x0212_1215, // 2f30 v_cndmask_b32 v9, s21, v9, vcc
                0xBE94_047E, // 2f34 s_mov_b64 s[20:21], exec
                0xD501_0009, // 2f38 v_cndmask_b32 v9, v9, s29, s[2:3]
                0x0008_3B09, // 2f3c
                0xD501_0009, // 2f40 v_cndmask_b32 v9, v9, s33, s[4:5]
                0x0010_4309, // 2f44
                0xBF8C_C07F, // 2f48 s_waitcnt lgkmcnt(0)
                0x7E1C_0249, // 2f4c v_mov_b32 v14, s73
                0xD501_0009, // 2f50 v_cndmask_b32 v9, v9, s53, s[6:7]
                0x0018_6B09, // 2f54
                0x021C_1C45, // 2f58 v_cndmask_b32 v14, s69, v14, vcc
                0xD501_0009, // 2f5c v_cndmask_b32 v9, v9, s57, s[18:19]
                0x0048_7309, // 2f60
                0xD501_000E, // 2f64 v_cndmask_b32 v14, v14, s77, s[2:3]
                0x0008_9B0E, // 2f68
                0xD501_0009, // 2f6c v_cndmask_b32 v9, v9, s61, s[12:13]
                0x0030_7B09, // 2f70
                0xD501_000E, // 2f74 v_cndmask_b32 v14, v14, s81, s[4:5]
                0x0010_A30E, // 2f78
                0xD501_0009, // 2f7c v_cndmask_b32 v9, v9, s65, s[16:17]
                0x0040_8309, // 2f80
                0xD501_000E, // 2f84 v_cndmask_b32 v14, v14, s37, s[6:7]
                0x0018_4B0E, // 2f88
                0xD501_000E, // 2f8c v_cndmask_b32 v14, v14, s41, s[18:19]
                0x0048_530E, // 2f90
                0xD501_000E, // 2f94 v_cndmask_b32 v14, v14, s45, s[12:13]
                0x0030_5B0E, // 2f98
                0xD501_000F, // 2f9c v_cndmask_b32 v15, v14, s49, s[16:17]
                0x0040_630E, // 2fa0
                0x341C_1284, // 2fa4 v_lshlrev_b32 v14, 4, v9
                0x341E_1E85, // 2fa8 v_lshlrev_b32 v15, 5, v15
                0xBF80_0000, // 2fac s_nop 0x0000
                0x7E38_050E, // 2fb0 v_readfirstlane_b32 s28, v14
                0x7DA4_1C1C, // 2fb4 v_cmpx_eq_u32 exec, s28, v14
                0xF408_0F07, // 2fb8 s_load_dwordx4 s[60:63], s[14:15], s28
                0x3800_0000, // 2fbc
                0xBE9C_047E, // 2fc0 s_mov_b64 s[28:29], exec
                0xBEA0_047E, // 2fc4 s_mov_b64 s[32:33], exec
                0x7E48_050F, // 2fc8 v_readfirstlane_b32 s36, v15
                0x7DA4_1E24, // 2fcc v_cmpx_eq_u32 exec, s36, v15
                0xF40C_0D31, // 2fd0 s_load_dwordx8 s[52:59], s[98:99], s36
                0x4800_0000, // 2fd4
                0xBF8C_C07F, // 2fd8 s_waitcnt lgkmcnt(0)
                0xBF80_0000, // 2fdc s_nop 0x0000
                0xBF80_0000, // 2fe0 s_nop 0x0000
                0xBF80_0000, // 2fe4 s_nop 0x0000
                0xF080_010A, // 2fe8 image_sample v9, [v26,v27], s[52:59], s[60:63] dim:SQ_RSRC_IMG_2D
                0x01ED_091A, // 2fec
                0x0000_001B, // 2ff0
                0xBEA0_3A20, // 2ff4 s_andn2_wrexec_b64 s[32:33], s[32:33]
                0xBF89_FFF3, // 2ff8 s_cbranch_execnz label_2FC8
                0xBF80_0000, // 2ffc s_nop 0x0000
                0xBEFE_041C, // 3000 s_mov_b64 exec, s[28:29]
                0xBE98_3A18, // 3004 s_andn2_wrexec_b64 s[24:25], s[24:25]
                0xBF89_FFE9, // 3008 s_cbranch_execnz label_2FB0
                0xBEFE_0414, // 300c s_mov_b64 exec, s[20:21]
                0xF430_112A, // 3010 s_buffer_load_dwordx16 s[68:83], s[84:87], s88
                0xB000_0000, // 3014
                0x7E1C_021A, // 3018 v_mov_b32 v14, s26
                0xF430_0D2A, // 301c s_buffer_load_dwordx16 s[52:67], s[84:87], s92
                0xB800_0000, // 3020
                0xBE94_047E, // 3024 s_mov_b64 s[20:21], exec
                0xBE98_047E, // 3028 s_mov_b64 s[24:25], exec
                0x021C_1C16, // 302c v_cndmask_b32 v14, s22, v14, vcc
                0xD501_000E, // 3030 v_cndmask_b32 v14, v14, s30, s[2:3]
                0x0008_3D0E, // 3034
                0xD501_000E, // 3038 v_cndmask_b32 v14, v14, s34, s[4:5]
                0x0010_450E, // 303c
                0xBF8C_C07F, // 3040 s_waitcnt lgkmcnt(0)
                0x7E1E_024A, // 3044 v_mov_b32 v15, s74
                0xD501_000E, // 3048 v_cndmask_b32 v14, v14, s54, s[6:7]
                0x0018_6D0E, // 304c
                0x021E_1E46, // 3050 v_cndmask_b32 v15, s70, v15, vcc
                0xD501_000E, // 3054 v_cndmask_b32 v14, v14, s58, s[18:19]
                0x0048_750E, // 3058
                0xD501_000F, // 305c v_cndmask_b32 v15, v15, s78, s[2:3]
                0x0008_9D0F, // 3060
                0xD501_000E, // 3064 v_cndmask_b32 v14, v14, s62, s[12:13]
                0x0030_7D0E, // 3068
                0xD501_000F, // 306c v_cndmask_b32 v15, v15, s82, s[4:5]
                0x0010_A50F, // 3070
                0xD501_000E, // 3074 v_cndmask_b32 v14, v14, s66, s[16:17]
                0x0040_850E, // 3078
                0xD501_000F, // 307c v_cndmask_b32 v15, v15, s38, s[6:7]
                0x0018_4D0F, // 3080
                0xD501_000F, // 3084 v_cndmask_b32 v15, v15, s42, s[18:19]
                0x0048_550F, // 3088
                0xD501_000F, // 308c v_cndmask_b32 v15, v15, s46, s[12:13]
                0x0030_5D0F, // 3090
                0xD501_0010, // 3094 v_cndmask_b32 v16, v15, s50, s[16:17]
                0x0040_650F, // 3098
                0x341E_1C84, // 309c v_lshlrev_b32 v15, 4, v14
                0x3420_2085, // 30a0 v_lshlrev_b32 v16, 5, v16
                0xBF80_0000, // 30a4 s_nop 0x0000
                0x7E2C_050F, // 30a8 v_readfirstlane_b32 s22, v15
                0x7DA4_1E16, // 30ac v_cmpx_eq_u32 exec, s22, v15
                0xF408_1707, // 30b0 s_load_dwordx4 s[92:95], s[14:15], s22
                0x2C00_0000, // 30b4
                0xBE9C_047E, // 30b8 s_mov_b64 s[28:29], exec
                0xBEA0_047E, // 30bc s_mov_b64 s[32:33], exec
                0x7E2C_0510, // 30c0 v_readfirstlane_b32 s22, v16
                0x7DA4_2016, // 30c4 v_cmpx_eq_u32 exec, s22, v16
                0xF40C_1531, // 30c8 s_load_dwordx8 s[84:91], s[98:99], s22
                0x2C00_0000, // 30cc
                0xBF8C_C07F, // 30d0 s_waitcnt lgkmcnt(0)
                0xBF80_0000, // 30d4 s_nop 0x0000
                0xBF80_0000, // 30d8 s_nop 0x0000
                0xBF80_0000, // 30dc s_nop 0x0000
                0xF080_0108, // 30e0 image_sample v14, v[12:13], s[84:91], s[92:95] dim:SQ_RSRC_IMG_2D
                0x02F5_0E0C, // 30e4
                0xBEA0_3A20, // 30e8 s_andn2_wrexec_b64 s[32:33], s[32:33]
                0xBF89_FFF4, // 30ec s_cbranch_execnz label_30C0
                0xBEFE_041C, // 30f0 s_mov_b64 exec, s[28:29]
                0xBE98_3A18, // 30f4 s_andn2_wrexec_b64 s[24:25], s[24:25]
                0xBF89_FFEB, // 30f8 s_cbranch_execnz label_30A8
                0xBEFE_0414, // 30fc s_mov_b64 exec, s[20:21]
                0x7E18_021B, // 3100 v_mov_b32 v12, s27
                0x7E1A_024B, // 3104 v_mov_b32 v13, s75
                0xBEDE_0400, // 3108 s_mov_b64 s[94:95], s[0:1]
                0x0218_1817, // 310c v_cndmask_b32 v12, s23, v12, vcc
                0x021A_1A47, // 3110 v_cndmask_b32 v13, s71, v13, vcc
                0xD501_000C, // 3114 v_cndmask_b32 v12, v12, s31, s[2:3]
                0x0008_3F0C, // 3118
                0xD501_000D, // 311c v_cndmask_b32 v13, v13, s79, s[2:3]
                0x0008_9F0D, // 3120
                0xBE82_047E, // 3124 s_mov_b64 s[2:3], exec
                0xD501_000C, // 3128 v_cndmask_b32 v12, v12, s35, s[4:5]
                0x0010_470C, // 312c
                0xD501_000D, // 3130 v_cndmask_b32 v13, v13, s83, s[4:5]
                0x0010_A70D, // 3134
                0xD501_000C, // 3138 v_cndmask_b32 v12, v12, s55, s[6:7]
                0x0018_6F0C, // 313c
                0xD501_000D, // 3140 v_cndmask_b32 v13, v13, s39, s[6:7]
                0x0018_4F0D, // 3144
                0xD501_000C, // 3148 v_cndmask_b32 v12, v12, s59, s[18:19]
                0x0048_770C, // 314c
                0xD501_000D, // 3150 v_cndmask_b32 v13, v13, s43, s[18:19]
                0x0048_570D, // 3154
                0xD501_000C, // 3158 v_cndmask_b32 v12, v12, s63, s[12:13]
                0x0030_7F0C, // 315c
                0xD501_000D, // 3160 v_cndmask_b32 v13, v13, s47, s[12:13]
                0x0030_5F0D, // 3164
                0xBE8C_047E, // 3168 s_mov_b64 s[12:13], exec
                0xD501_000C, // 316c v_cndmask_b32 v12, v12, s67, s[16:17]
                0x0040_870C, // 3170
                0xD501_000F, // 3174 v_cndmask_b32 v15, v13, s51, s[16:17]
                0x0040_670D, // 3178
                0x341A_1884, // 317c v_lshlrev_b32 v13, 4, v12
                0x341E_1E85, // 3180 v_lshlrev_b32 v15, 5, v15
                0xD760_003B, // 3184 v_readlane_b32 s59, v56, 5 (3 in the title's code)
                0x0001_0B38, // 3188
        ],
    },
    // CS_TV_Tiled (transmission volumetrics for water): thread groups of 8x8, one console
    // wave; v0, v1 the thread's x and y in the tile. The lanes taken out of EXEC on the way in
    // (outside the image at 0x94; the dry pixels at 0x128, by the test of the two gathers at
    // 0x118 with s6, which store nothing; and at 0x1f0 the lanes whose four texels picked at
    // 0x130-0x148 are all zero, which have stored their defaults at 0x1d4-0x1e4) are never put
    // back but for the wave sums of 0x570-0x6f0, which touch no LDS; each of those
    // `s_cbranch_execz` goes to the `s_endpgm` at 0x3834. So
    // from 0x1f0 (`s_andn2_b64 exec`) EXEC holds the tile's water lanes, or a part of them, at
    // every LDS access below. The tile's shared words: at 0x21c-0x238 thread 0 alone
    // (`v_or_b32 v19, v1, v0`, `v_cmpx_eq_u32 exec, 0, v19` at 0x224, EXEC put back from
    // s[10:11] at 0x238) writes LDS[0] = 0 and LDS[4] = -1 (`ds_write2_b32` at 0x230): the
    // identities of the `ds_max_u32` into LDS[0] at 0x440 and the `ds_min_u32` into LDS[4] at
    // 0x408, whose values are the f16 of a depth over the lane's y and x bytes (0x39c,
    // 0x3ec-0x3fc, 0x434-0x43c). The `ds_read2_b32` at 0x4c4 reads both words back, and
    // 0x4fc-0x530 pick the max lane and the min lane by those coordinate bytes. Nothing else
    // in the program touches LDS.
    //
    // When thread 0 of a tile is a dry pixel and other lanes are water, nothing writes the two
    // words: the min, the max and the two lanes picked from them come from whatever the memory
    // held, which on the host is undefined (a group's shared memory starts with no value). The
    // replacement is the `v_cmpx` at 0x224, so that every water lane writes the same two
    // constants to the same two dwords: the title's initial values in every tile that goes on
    // to use them, since EXEC at 0x408, 0x440 and 0x4c4 is a part of EXEC at 0x230. Nothing
    // between 0x224 and 0x238 reads EXEC but the store, v19 and v20 are written again at 0x24c
    // and 0x254 before any read, and the `v_cmpx` writes no other register. Where thread 0 is
    // water the words get the values they got before. On the console the code is as valid and
    // gives the same words.
    // The program 5dc3b25986622949 (the first 16 hex digits of its container's BLAKE3).
    Code {
        len: 14528,
        fnv: 0xdd96_a4a9_16a1_62b7,
        from: 0x224,
        to: 0x228,
        every_host: true,
        words: &[
            0xBF80_0000, // 224 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
        ],
    },
    // TV_Tiled_LocalLights 6f225b641c5b0708: the same tile and the same words as
    // CS_TV_Tiled 5dc3b25986622949 above. EXEC holds the water lanes from 0x200
    // (`s_andn2_b64 exec`; the lanes taken out on the way in are put back only for the wave
    // sums of 0x580-0x700, which touch no LDS, and their `s_cbranch_execz` go to the
    // `s_endpgm` at 0x5794); thread 0 alone (`v_cmpx_eq_u32 exec, 0, v19` at 0x238, EXEC put
    // back at 0x24c) writes LDS[0] = 0 and LDS[4] = -1 (0x244); `ds_min_u32` at 0x41c,
    // `ds_max_u32` at 0x454, `ds_read2_b32` at 0x4e4, the lanes picked by the coordinate bytes
    // from 0x520. The replacement is the `v_cmpx` at 0x238, for the same reason; v19 and v20
    // are written again at 0x260 and 0x268.
    Code {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        from: 0x238,
        to: 0x23c,
        every_host: true,
        words: &[
            0xBF80_0000, // 238 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
        ],
    },
    // TV_Tiled_LocalLights 6f225b641c5b0708 again (a second stretch of the same code): the loop
    // over the light bits of one word, 0x3038-0x48bc, inside the loop over the words
    // 0x2f50-0x48c4 ([`WHOLE`]). On entry s0 is the word's bits in range (0x301c: the
    // exchanged first-lane read at 0x3018 ANDed with the wave OR at 0x2fe4), and the compiler
    // carries the bits still to visit through a VGPR: `v_mov_b32 v105, s0` (0x3030) or
    // `v_mov_b32 v105, s6` (0x3038, s6 = s89 ^ s88 from 0x48b4) and back with
    // `v_readfirstlane_b32 s88, v105` (0x3040). The loop ends when one bit is left
    // (`s_cmp_eq_u32 s88, s89`, 0x48b8; s89 = 1 << ff1(s88), 0x3048-0x3050), after at most 32
    // rounds. EXEC at 0x3030 and 0x3038 is the lanes of the region at 0x2ea4 (none taken out
    // until 0x3058; 0x48b0 puts back EXEC of 0x3044), never empty there, so the console's s88
    // is s0, then s6: scalars of the wave. On a host of 32-lane waves the read at 0x3040 stands
    // where not every lane runs and is the host wave's own first lane; a host wave with no lane
    // of the region (the other one has them, or the region's lanes skip at 0x3028 when s0 is 0
    // while the others go round) reads a thread whose v105 the v_movs never wrote. Its s88
    // then never changes, and unless that stale number has one bit set the loop goes to the
    // iteration limit and the wave leaves the program before its stores at 0x5774-0x578c.
    // The replacement moves the scalar itself: s_mov_b32 s88, s0 and s88, s6 in place of the
    // two v_movs, and no read at 0x3040. v105 is written again at 0x3054 under the same EXEC
    // before any other read (0x3058; 0x4880 on), so no lane's v105 changes for anything that
    // reads it. On the console the code gives the same s88.
    Code {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        from: 0x3030,
        to: 0x3044,
        every_host: false,
        words: &[
            0xBED8_0300, // 3030 s_mov_b32 s88, s0 (v_mov_b32 v105, s0 in the title's code)
            0xBF82_0002, // 3034 s_branch 2 (to 0x3040, as in the title's code)
            0xBED8_0306, // 3038 s_mov_b32 s88, s6 (v_mov_b32 v105, s6)
            // 303c s_nop 0; 3040 s_nop 0 (v_readfirstlane_b32 s88, v105)
        ],
    },
    // CS_TransmissionVolumetrics 6871d6e4b3ac9a10, the transmission volumetrics for water
    // run over the whole half-size image (8x8 groups, one console wave, group ids x and y
    // from s7 and s8), where CS_TV_Tiled 5dc3b25986622949 runs over a tile list: the title
    // dispatches it directly at ceil(W/8) x ceil(H/8) of the half-size image (140x79 at a
    // render size of 2227x1252). Each lane gathers two depths at 0xc0
    // and 0xc8: table +0x160 (the water depth) and +0x100 (a 1x1 fallback texture in the
    // runs looked at). At 0x100 the lanes whose first gather is all zero branch to 0x108; of them those
    // whose second is all zero too store their defaults at 0x178-0x180 and leave, the rest
    // run the first copy of the body (0x194 to 0x587c); the other lanes, those with water,
    // run the second copy (from 0x5880, EXEC from `s_andn2_b64 exec, s[80:81]`). The two
    // copies are the same code. Each begins as CS_TV_Tiled's tile does: thread 0 alone
    // (`v_or_b32 v20, v1, v0`, `v_cmpx_eq_u32 exec, 0, v20`, EXEC put back from s[14:15]
    // after the store) writes LDS[0] = 0 and LDS[4] = -1 (`ds_write2_b32`, 0x1cc and
    // 0x58c4), the identities of the `ds_min_u32` into LDS[4] (0x3c0, 0x5ac0) and the
    // `ds_max_u32` into LDS[0] (0x414, 0x5b18), and the `ds_read2_b32` (0x4b4, 0x5ba8)
    // reads both back to pick the group's min and max lanes. Nothing else touches LDS.
    //
    // A group whose thread 0 is a dry pixel and whose other lanes are water runs the second
    // copy with nothing having written the two words: the min, the max and the lanes picked
    // come from undefined memory, and the group's texels of the transmission data are
    // wrong (CS_Transmission cad2edef5ecea3ba then finds no weight at its taps and writes
    // black 16x16 blocks of render pixels along the waterline). The replacement is each
    // `v_cmpx`, as for CS_TV_Tiled: every lane of the copy writes the same two constants
    // to the same two dwords before its `ds_min`/`ds_max`, since EXEC at those is a part of
    // EXEC at the store. The first copy has no lanes where the second gather reads a zero
    // texture, so no group runs both copies and inherits words from the other; where thread
    // 0 runs the copy the words are those it wrote before. v19 and v20 are written again
    // before any read (0x1d8 and 0x1e0; 0x5934 and 0x5a88), the `v_cmpx` writes no other
    // register, and nothing between it and the EXEC restore reads EXEC but the store.
    Code {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        from: 0x1c0,
        to: 0x1c4,
        every_host: true,
        words: &[
            0xBF80_0000, // 1c0 s_nop 0 (v_cmpx_eq_u32 exec, 0, v20 in the title's code)
        ],
    },
    // CS_TransmissionVolumetrics 6871d6e4b3ac9a10 again: the second copy's thread 0 store.
    Code {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        from: 0x58b8,
        to: 0x58bc,
        every_host: true,
        words: &[
            0xBF80_0000, // 58b8 s_nop 0 (v_cmpx_eq_u32 exec, 0, v20 in the title's code)
        ],
    },
    // CS_TransmissionVolumetrics_VolumePortalsOnly a10179ab7eda0dc3: the same program with
    // the same two copies and the same words (first copy `v_cmpx_eq_u32 exec, 0, v19` at
    // 0x1c0 before the `ds_write2_b32` at 0x1cc, v19 and v20 written again at 0x1e0 and
    // 0x1e8; second copy from 0x5714, the `v_cmpx` at 0x5728 before the store at 0x5734, v19
    // and v20 written again at 0x5748 and 0x57b8). The replacement is each `v_cmpx`, for the
    // same reason.
    Code {
        len: 44032,
        fnv: 0x3167_8bb5_96b1_579e,
        from: 0x1c0,
        to: 0x1c4,
        every_host: true,
        words: &[
            0xBF80_0000, // 1c0 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
        ],
    },
    Code {
        len: 44032,
        fnv: 0x3167_8bb5_96b1_579e,
        from: 0x5728,
        to: 0x572c,
        every_host: true,
        words: &[
            0xBF80_0000, // 5728 s_nop 0 (v_cmpx_eq_u32 exec, 0, v19 in the title's code)
        ],
    },
    // VS_WaterResolveTiled_Variant 24abbd85477b8da6, the vertex program of the four water surface
    // draws (PS_ResolveDeferred_0..3): six vertices for each 128x128 block of the screen, the
    // block the vertex number / 6, two triangles that cover it. The corner comes from bits 1
    // and 0 of the vertex number, after `v_cndmask_b32 v0, v0, v7, vcc` at 0x1d8 adds 2 to it
    // (v7 = v0 + 2 at 0x1a4) for the vertices whose place in the block, v3 = v0 - 6 * block at
    // 0x1c8, is above 2 (`v_cmp_lt_u32 vcc, 2, v3` at 0x1cc): places 0..5 take the corners of
    // vertex numbers 0, 1, 2, 5, 6, 7 of the block's start, and the two triangles cover the
    // block. The translation rebuilds vcc at 0x1cc from the mask tests whose results vcc held
    // before (a chain of i1 selects over the block masks' bits and the user data flags, which
    // reduces to the compare wherever a lane reaches it), and the host runs it as if the compare
    // were false: in PIX's vertex outputs of a capture (frame at 2304x1296, the first of the four
    // draws, 1188 vertices) places 3..5 take the corners of numbers 3, 4, 5, the second triangle
    // of each block crosses the first, and half-blocks along a diagonal are never covered: the
    // water's stencil and colour have diamond and rectangle holes there.
    //
    // The replacement computes the same number without vcc: v3 = ((place + 1) >> 1) & 2 (2 for
    // places 3, 4, 5, 0 for 0, 1, 2) added to v0, with 6 * block as one `v_mul_u32_u24` (the
    // block is below 2^24) in place of the shift and `v_lshl_add_u32`, so that the stretch keeps
    // its length. The other instructions are the title's, in its order but the block product
    // before the second `v_rcp_f32` that reuses v4. vcc and v7 are read nowhere after 0x1d8, and
    // v3 and v4 are written again before any other read (0x1dc and 0x1d0).
    Code {
        len: 704,
        fnv: 0x38bf_6bf8_a176_2414,
        from: 0x1a4,
        to: 0x1dc,
        every_host: true,
        words: &[
            0x7E0A_540F, // 1a4 v_rcp_f32 v5, s15 (the title's at 0x1a8)
            0x7E02_0D01, // 1a8 v_cvt_f32_u32 v1, v1 (0x1ac)
            0x7E04_0D02, // 1ac v_cvt_f32_u32 v2, v2 (0x1b0)
            0x2C06_0682, // 1b0 v_lshrrev_b32 v3, 2, v3 (0x1b4): the block
            0x1608_0686, // 1b4 v_mul_u32_u24 v4, 6, v3 (0x1b8 and 0x1bc: 6 * block)
            0x4C06_0900, // 1b8 v_sub_nc_u32 v3, v0, v4 (0x1c8: the place in the block)
            0x7E08_540E, // 1bc v_rcp_f32 v4, s14 (0x1c4)
            0x4A06_0681, // 1c0 v_add_nc_u32 v3, 1, v3
            0x2C06_0681, // 1c4 v_lshrrev_b32 v3, 1, v3
            0x3606_0682, // 1c8 v_and_b32 v3, 2, v3
            0x4A00_0700, // 1cc v_add_nc_u32 v0, v0, v3 (0x1d8, without vcc and v7)
            0x0E08_08FF, // 1d0 v_mul_legacy_f32 v4, lit(0x43800000), v4 (0x1d0)
            0x4380_0000, // 1d4
            // 1d8 s_nop 0
        ],
    },
    // TV_GenerateTiles (#1aa247ed3653b616), the water's tile lists: dark blocks on the water.
    // Each of its two tile-list allocations (`buffer_atomic_add` of the counter buffer's
    // dwords 0 and 8) elects one lane (`v_cmpx_eq_i32 exec, s14, v6` with s14 the first lane of
    // EXEC), adds the lane count (`s_bcnt1_i32_b64`) and hands each lane base + its rank
    // (`v_readfirstlane_b32` and `v_mbcnt`). On a host of 32-lane waves the lanes of one console
    // wave reach the allocation on different loop passes: a part without the elected lane takes
    // slots another part reserved, so tiles are overwritten and lose their light. Here every
    // lane takes its own slot: no election, an add of 1, and the atomic's own result as its
    // slot (base 0, rank the result). The rest is the title's code; the stretches keep their
    // lengths (an 8-byte `v_mbcnt` becomes `v_mov_b32` and `s_nop`), so no branch moves.
    Code {
        len: 2112,
        fnv: 0x377a_8d97_4fb8_631f,
        from: 0x6c8,
        to: 0x700,
        every_host: false,
        words: &[
            0xBF80_0000, // 6c8 s_nop 0 (v_cmpx_eq_i32 exec, s14, v6: the election)
            0xBF88_0005, // 6cc s_cbranch_execz
            0xBE82_0381, // 6d0 s_mov_b32 s2, 1 (s_bcnt1_i32_b64 s2, s[2:3])
            0x7E0A_0202, // 6d4 v_mov_b32 v5, s2
            0xBF80_0000, // 6d8 s_nop 0
            0xE0C8_4000, // 6dc buffer_atomic_add v5, off, s[36:39], 0 glc (dword 0)
            0x8009_0500, // 6e0
            0xBEFE_040C, // 6e4 s_mov_b64 exec, s[12:13]
            0x7E0C_0280, // 6e8 v_mov_b32 v6, 0 (v_mbcnt_lo_u32_b32 v6, exec_lo, 0)
            0xBF80_0000, // 6ec s_nop 0
            0xBF8C_3F70, // 6f0 s_waitcnt vmcnt(0)
            0xBE82_0380, // 6f4 s_mov_b32 s2, 0 (v_readfirstlane_b32 s2, v5)
            0x7E0A_0305, // 6f8 v_mov_b32 v5, v5 (v_mbcnt_hi_u32_b32 v5, exec_hi, v6)
            // 6fc s_nop 0; 700 v_add_nc_u32 v5, s2, v5: the lane's own slot
        ],
    },
    // TV_GenerateTiles' second allocation (dword 8): see the first.
    Code {
        len: 2112,
        fnv: 0x377a_8d97_4fb8_631f,
        from: 0x72c,
        to: 0x76c,
        every_host: false,
        words: &[
            0xBF80_0000, // 72c s_nop 0 (v_cmpx_eq_i32 exec, s14, v6: the election)
            0xBF88_0005, // 730 s_cbranch_execz
            0xBE82_0381, // 734 s_mov_b32 s2, 1 (s_bcnt1_i32_b64 s2, s[2:3])
            0x7E0A_0202, // 738 v_mov_b32 v5, s2
            0xBF80_0000, // 73c s_nop 0
            0xE0C8_4020, // 740 buffer_atomic_add v5, off, s[36:39], 0 offset:32 glc (dword 8)
            0x8009_0500, // 744
            0xBEFE_040C, // 748 s_mov_b64 exec, s[12:13]
            0xF420_008E, // 74c s_buffer_load_dword s2, s[28:31], 0xbc
            0xFA00_00BC, // 750
            0x7E0C_0280, // 754 v_mov_b32 v6, 0 (v_mbcnt_lo_u32_b32 v6, exec_lo, 0)
            0xBF80_0000, // 758 s_nop 0
            0xBF8C_3F70, // 75c s_waitcnt vmcnt(0)
            0xBE83_0380, // 760 s_mov_b32 s3, 0 (v_readfirstlane_b32 s3, v5)
            0x7E0A_0305, // 764 v_mov_b32 v5, v5 (v_mbcnt_hi_u32_b32 v5, exec_hi, v6)
            // 768 s_nop 0; 76c v_add_nc_u32 v5, s3, v5: the lane's own slot
        ],
    },
    // The shadow-mask atlas of the ray-traced local shadows' constant-cost path (issue #2806):
    // 8x8 tiles of bytes that the tiled lighting (TL_PS_*, e.g. 1cd9bc634417a981) reads as a
    // plain visibility, byte / 255 (or two 4-bit ones), and that the passes of that path write
    // Shadow-atlas writers (`eb9a057a81d18c42`, `e6ac855a4cddb16d`) moved to
    // `by_hash/shadow_atlas_linear.rs` (`37-legend 29b7cee`, W9D-11), matching BC's
    // linear `round(63 v) << 2 | min(class, 3)` shadow-atlas replacement shaders.
    // `W23D-5(d)` (`02-larpcity` `00ef22507` #1451): the 12x16 / 3,584 B cache-widening entries
    // for `71883e40620a567a` and `34992f2b65a789a5` moved to `by_hash/reflection_cache.rs`,
    // unified with the 3 missing variants (`7e3ced6b`, `1b47fc62`, `9182a516`) at 16x16 / 4,608 B.
    // `34992f2b` resolution-independent sparse-tile parity fixes remain below.
    // TemporalResolve1_Alpha (`34992f2b65a789a5`, `54-opex d75a564` / `vodka#2259`, `W12D-3`):
    // a nonempty tile with 1..4 marked 2x2 blocks can lose every local sample when the frame
    // phase selects the other parity. Restrict coarse stride (`s30 = 2`) to empty tiles (`0`)
    // and route 1..8 marked blocks through the existing 5..8 wide path (applies at all
    // reflection resolutions, independent of Ultra GI LDS widening).
    Code {
        len: 9728,
        fnv: 0x4a91_3b36_d8c4_f41d,
        from: 0x180,
        to: 0x188,
        every_host: true,
        words: &[
            0xD4C4_0034, // v_cmp_gt_u32 s[52:53], 1, v13 (was 5)
            0x0002_1A81,
        ],
    },
    Code {
        len: 9728,
        fnv: 0x4a91_3b36_d8c4_f41d,
        from: 0x904,
        to: 0x908,
        every_host: true,
        words: &[0x4A1A_1AC1], // v_add_nc_u32 v13, -1, v13 (was -5)
    },
    // Unsigned `(count - 1) > 7` excludes both 0 and counts above 8.
    Code {
        len: 9728,
        fnv: 0x4a91_3b36_d8c4_f41d,
        from: 0x928,
        to: 0x930,
        every_host: true,
        words: &[
            0xD4C1_0008, // v_cmp_lt_u32 s[8:9], 7, v13 (was 3)
            0x0002_1A87,
        ],
    },
    // sr_denoising:CS_SpatialFilter_Std (63381c3250b287fa) and sr_denoising:CS_SpatialFilter
    // (ff6fdf23ce0b9048), the reflections' spatial filters, are written for a reflection traced
    // at half resolution. Ported from `zeldapkmn/larp-RT` (`60d5d4a16`, GPL-3.0-or-later, via
    // `05-larp-dilih` `gi_ultra_reflect.rs`): replaces the older `.w`-only store + `+64 B`
    // four-groups-a-tile shift (which dropped pixels on texel-center gather rounding and read
    // unused `2cc4c197` lists `+0xa0/+0xe0`) with:
    //   1. `s90 = 2 - s6` (1 at half res, 0 at full res) in place of `s_waitcnt vmcnt(0)` at
    //      `0xcc`: all four stores write `(v0, v1)` at full res so any valid gathered pixel
    //      preserves the texel (identical `(2*v0+i, 2*v1+j)` at half res).
    //   2. Four-passes-in-one-group tile loop (`s91` pass, `s92` group, `s93 = s6 * s6` passes,
    //      `s[94:95]` entry EXEC, `s96` saved `s4`, redirecting both `s_endpgm` exits to `0x70`)
    //      so the title's 1-group-per-tile lists (`+0x120/+0x60`, counts `+0x140 +0/+32`) work
    //      at both half and full resolution without `SrShift::Filter`.
    // 63381c3250b287fa: `s90` and the four stores' coordinates: (0, 1), (1, 1), (1, 0), (0, 0).
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0xcc,
        to: 0xd0,
        every_host: true,
        words: &[
            0x81DA_0682, // cc s_sub_i32 s90, 2, s6 (s_waitcnt vmcnt(0))
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x13dc,
        to: 0x13e8,
        every_host: true,
        words: &[
            0xD76F_0008, // 13dc v_lshl_or_b32 v8, v1, s90, s90
            0x0168_B501,
            0x340E_005A, // 13e4 v_lshlrev_b32 v7, s90, v0
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x1410,
        to: 0x1420,
        every_host: true,
        words: &[
            0xD76F_0003, // 1410 v_lshl_or_b32 v3, v1, s90, s90
            0x0168_B501,
            0xD76F_0002, // 1418 v_lshl_or_b32 v2, v0, s90, s90
            0x0168_B500,
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x145c,
        to: 0x1468,
        every_host: true,
        words: &[
            0x3406_025A, // 145c v_lshlrev_b32 v3, s90, v1
            0xD76F_0002, // 1460 v_lshl_or_b32 v2, v0, s90, s90
            0x0168_B500,
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x14a4,
        to: 0x14ac,
        every_host: true,
        words: &[
            0x3406_025A, // 14a4 v_lshlrev_b32 v3, s90, v1
            0x3404_005A, // 14a8 v_lshlrev_b32 v2, s90, v0
        ],
    },
    // ff6fdf23ce0b9048: `s90` and the four stores' coordinates.
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0xcc,
        to: 0xd0,
        every_host: true,
        words: &[
            0x81DA_0682, // cc s_sub_i32 s90, 2, s6 (s_waitcnt vmcnt(0))
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x366c,
        to: 0x3678,
        every_host: true,
        words: &[
            0xD76F_000C, // 366c v_lshl_or_b32 v12, v1, s90, s90
            0x0168_B501,
            0x3416_005A, // 3674 v_lshlrev_b32 v11, s90, v0
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x36a0,
        to: 0x36b0,
        every_host: true,
        words: &[
            0xD76F_0003, // 36a0 v_lshl_or_b32 v3, v1, s90, s90
            0x0168_B501,
            0xD76F_0002, // 36a8 v_lshl_or_b32 v2, v0, s90, s90
            0x0168_B500,
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x36ec,
        to: 0x36f8,
        every_host: true,
        words: &[
            0x3406_025A, // 36ec v_lshlrev_b32 v3, s90, v1
            0xD76F_0002, // 36f0 v_lshl_or_b32 v2, v0, s90, s90
            0x0168_B500,
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x3734,
        to: 0x373c,
        every_host: true,
        words: &[
            0x3406_025A, // 3734 v_lshlrev_b32 v3, s90, v1
            0x3404_005A, // 3738 v_lshlrev_b32 v2, s90, v0
        ],
    },
    // 63381c3250b287fa: 1 group = 1 tile, 4 passes at full resolution (`s[64:65]` table base).
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x0,
        to: 0x28,
        every_host: true,
        words: &[
            0xBEC0_0305, // 0 s_mov_b32 s64, s5 (the title's 0x1c)
            0xBE85_0380, // 4 s_mov_b32 s5, 0 (0x20)
            0xBEC1_0380, // 8 s_mov_b32 s65, 0 (0x24)
            0xBEE0_0304, // c s_mov_b32 s96, s4
            0xBEDE_047E, // 10 s_mov_b64 s[94:95], exec
            0xBEDC_030A, // 14 s_mov_b32 s92, s10: the group
            0xBEDB_0380, // 18 s_mov_b32 s91, 0: the pass
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x64,
        to: 0xc0,
        every_host: true,
        words: &[
            0x935D_0606, // 64 s_mul_i32 s93, s6, s6: the passes, 1 or 4
            0xBE89_035C, // 68 s_mov_b32 s9, s92: the tile is the group
            0xBF82_0014, // 6c s_branch 0xc0
            0x815B_815B, // 70 s_add_i32 s91, s91, 1
            0xBF0A_5D5B, // 74 s_cmp_lt_u32 s91, s93
            0xBF84_0006, // 78 s_cbranch_scc0 0x94
            0xBEFE_045E, // 7c s_mov_b64 exec, s[94:95]
            0x3600_0087, // 80 v_and_b32 v0, 7, v0: the thread in its group again
            0x3602_0287, // 84 v_and_b32 v1, 7, v1
            0xBE84_0360, // 88 s_mov_b32 s4, s96
            0xBE85_0380, // 8c s_mov_b32 s5, 0
            0xBF82_FFE5, // 90 s_branch 0x28
            0xBF81_0000, // 94 s_endpgm
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0xf0,
        to: 0x100,
        every_host: true,
        words: &[
            0xBE80_035B, // f0 s_mov_b32 s0, s91
            0x8106_C106, // f4 s_add_i32 s6, s6, -1 (the title's 0xfc)
            0x8F03_0603, // f8 s_lshl_b32 s3, s3, s6: x
            0x8F02_0602, // fc s_lshl_b32 s2, s2, s6: y
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x29c,
        to: 0x2a0,
        every_host: true,
        words: &[
            0xBF82_FF74, // 29c s_branch 0x70 (s_endpgm)
        ],
    },
    Code {
        len: 5504,
        fnv: 0x5760_82ff_a6c8_171c,
        from: 0x14dc,
        to: 0x14e0,
        every_host: true,
        words: &[
            0xBF82_FAE4, // 14dc s_branch 0x70 (s_endpgm)
        ],
    },
    // ff6fdf23ce0b9048: 1 group = 1 tile, 4 passes at full resolution (`s[76:77]` table base).
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x0,
        to: 0x28,
        every_host: true,
        words: &[
            0xBECC_0305, // 0 s_mov_b32 s76, s5 (the title's 0x1c)
            0xBE85_0380, // 4 s_mov_b32 s5, 0 (0x20)
            0xBECD_0380, // 8 s_mov_b32 s77, 0 (0x24)
            0xBEE0_0304, // c s_mov_b32 s96, s4
            0xBEDE_047E, // 10 s_mov_b64 s[94:95], exec
            0xBEDC_030A, // 14 s_mov_b32 s92, s10: the group
            0xBEDB_0380, // 18 s_mov_b32 s91, 0: the pass
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x64,
        to: 0xc0,
        every_host: true,
        words: &[
            0x935D_0606, // 64 s_mul_i32 s93, s6, s6: the passes, 1 or 4
            0xBE89_035C, // 68 s_mov_b32 s9, s92: the tile is the group
            0xBF82_0014, // 6c s_branch 0xc0
            0x815B_815B, // 70 s_add_i32 s91, s91, 1
            0xBF0A_5D5B, // 74 s_cmp_lt_u32 s91, s93
            0xBF84_0006, // 78 s_cbranch_scc0 0x94
            0xBEFE_045E, // 7c s_mov_b64 exec, s[94:95]
            0x3600_0087, // 80 v_and_b32 v0, 7, v0: the thread in its group again
            0x3602_0287, // 84 v_and_b32 v1, 7, v1
            0xBE84_0360, // 88 s_mov_b32 s4, s96
            0xBE85_0380, // 8c s_mov_b32 s5, 0
            0xBF82_FFE5, // 90 s_branch 0x28
            0xBF81_0000, // 94 s_endpgm
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0xf0,
        to: 0x100,
        every_host: true,
        words: &[
            0xBE80_035B, // f0 s_mov_b32 s0, s91
            0x8106_C106, // f4 s_add_i32 s6, s6, -1 (the title's 0xfc)
            0x8F03_0603, // f8 s_lshl_b32 s3, s3, s6: x
            0x8F02_0602, // fc s_lshl_b32 s2, s2, s6: y
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x2a8,
        to: 0x2ac,
        every_host: true,
        words: &[
            0xBF82_FF71, // 2a8 s_branch 0x70 (s_endpgm)
        ],
    },
    Code {
        len: 14336,
        fnv: 0x0af3_8db4_05c5_9ec3,
        from: 0x376c,
        to: 0x3770,
        every_host: true,
        words: &[
            0xBF82_F240, // 376c s_branch 0x70 (s_endpgm)
        ],
    },
    // CS_TemporalResolve2_Water (9a33a94e), from Nerr 5.2 by phys1ks: at full resolution (global
    // illumination ultra) the resolve doubled its lane's pixel, so the water's reflection was drawn
    // at twice its size and three quarters of the target was never written. The doubling becomes no
    // shift at full resolution (s96 = 2 - s75); at half resolution every value is the title's.
    Code {
        len: 78528,
        fnv: 0x50dd_1599_dd20_8467,
        from: 0x88,
        to: 0xe0,
        every_host: true,
        words: &[
            0x9007_814B, // 88 s_lshr_b32 s7, s75, 1: k, 1 at full resolution
            0x8F08_8107, // 8c s_lshl_b32 s8, s7, 1
            0x9006_080A, // 90 s_lshr_b32 s6, s10, s8: the tile, the group's number >> 2k
            0x8111_C110, // 94 s_add_i32 s17, s16, -1
            0x8711_110A, // 98 s_and_b32 s17, s10, s17: the quarter, the number & (s75 * s75 - 1)
            0x81E0_0781, // 9c s_sub_i32 s96, 1, s7: the doubling's shift
        ],
    },
    Code {
        len: 78528,
        fnv: 0x50dd_1599_dd20_8467,
        from: 0x1d0,
        to: 0x1d8,
        every_host: true,
        words: &[
            0x3402_1660, // 1d0 v_lshlrev_b32_e32 v1, s96, v11 (was 1): y
            0x3400_1460, // 1d4 v_lshlrev_b32_e32 v0, s96, v10 (was 1): x
        ],
    },
    // CS_TemporalResolve2_Water (9a33a94e28209a2f, `57-larp-more-better` W9D+-6):
    // Adapted from upstream community shader-translator contributors (GPL-3.0-or-later).
    // Convert the nine history candidates first and halve only on the reconstruction path,
    // and at full resolution (s96 == 0) branch past the three half-res neighbor stores
    // (+1,0), (0,+1), (+1,+1) so adjacent lanes across tile boundaries do not race.
    Code {
        len: 78528,
        fnv: 0x50dd_1599_dd20_8467,
        from: 0x11e8c,
        to: 0x11ea8,
        every_host: true,
        words: &[
            0x87EA_067E, // s_and_b64 vcc, exec, s[6:7]
            0x7E1C_0F0E, // v_cvt_u32_f32 v14, v14
            0x7E1E_0F0F, // v_cvt_u32_f32 v15, v15
            0xBF87_002B, // s_cbranch_vccnz 0x11f48
            0x2C1C_1C81, // v_lshrrev_b32 v14, 1, v14
            0x2C1E_1E81, // v_lshrrev_b32 v15, 1, v15
        ],
    },
    Code {
        len: 78528,
        fnv: 0x50dd_1599_dd20_8467,
        from: 0x12f98,
        to: 0x12f9c,
        every_host: true,
        words: &[0xBF06_8060], // s_cmp_eq_u32 s96, 0
    },
    Code {
        len: 78528,
        fnv: 0x50dd_1599_dd20_8467,
        from: 0x13048,
        to: 0x1304c,
        every_host: true,
        words: &[0xBF85_0062], // s_cbranch_scc1 0x131d4 (s_endpgm)
    },
    // Native `any_live` patches for the 4 shadow tile classifiers (`57-larp-more-better`,
    // W11D-4d, active on the native `LARP_SHADER_REPLACE=0` path):
    // `eae3498e6553afa8`, `67353810417f6c19`, `b8f3f7979d6bbc50`, `4e9b58cc637d9272`.
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0x138, to: 0x13c,
        words: &[0xBF80_0000],
    },
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0x278, to: 0x2b0,
        words: &[
            0xD76F_0002, 0x0406_0681, 0xD501_0001, 0x0002_0501,
            0xBE80_25C1, 0x7D84_0080, 0xBEFE_046A, 0xBF88_0326,
            0x7E04_02FF, 0x0000_0400, 0x4A06_0502, 0x4A08_0702,
            0x7E0A_0280,
        ],
    },
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0xf44, to: 0xf48,
        words: &[0x7E08_02C0],
    },
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0xf74, to: 0xf98,
        words: &[
            0x8F04_8505, 0xBE80_1000, 0xD747_0002, 0x0208_0900,
            0x7E06_0200, 0xD834_0000, 0x0000_0302, 0xD834_0C00,
            0x0000_0404,
        ],
    },
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0xfb0, to: 0xfbc,
        words: &[0xBE80_047E, 0xBEFE_046A, 0xBF88_00A1],
    },
    Code { len: 4864, fnv: 0x42c4_d6d2_d42c_eca5, every_host: true, from: 0x102c, to: 0x1044,
        words: &[
            0xD8D8_0BE0, 0x0000_0001, 0xBF8C_C07F, 0x7DAA_0080,
            0xBF88_0080, 0xB004_0C80,
        ],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0x138, to: 0x13c,
        words: &[0xBF80_0000],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0x268, to: 0xf20,
        words: &[
            0xD76F_0002, 0x0406_0681, 0xD501_0001, 0x0002_0501,
            0xBE80_25C1,              // s_or_saveexec_b64 s[0:1], -1
            // Every thread clears one dword of the 800 (the last one several times), where the
            // title has thread 0 clear them all while the others wait at the barrier behind it.
            0x2604_00FF, 0x0000_031F, // v_min_u32 v2, 799, v0
            0x3404_0482,              // v_lshlrev_b32 v2, 2, v2
            0x7E0A_0280,              // v_mov_b32 v5, 0
            0xD834_0000, 0x0000_0502, // ds_write_b32 v2, v5
            // Thread 0 alone, for the sums below (nothing is left of what it did here).
            0x7D84_0080,              // v_cmp_eq_u32 vcc, 0, v0
            0xBEFE_046A,              // s_mov_b64 exec, vcc
            0xBF88_0320,              // s_cbranch_execz (behind the clear)
        ],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0xf34, to: 0xf38,
        words: &[0x7E08_02C0],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0xf64, to: 0xf88,
        words: &[
            0x8F04_8505, 0xBE80_1000, 0xD747_0002, 0x0208_0900,
            0x7E06_0200, 0xD834_0000, 0x0000_0302, 0xD834_0C00,
            0x0000_0404,
        ],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0xfa0, to: 0xfac,
        words: &[0xBE80_047E, 0xBEFE_046A, 0xBF88_00A1],
    },
    Code { len: 4800, fnv: 0xf674_d57a_15df_1e2c, every_host: true, from: 0x101c, to: 0x1034,
        words: &[
            0xD8D8_0BE0, 0x0000_0001, 0xBF8C_C07F, 0x7DAA_0080,
            0xBF88_0080, 0xB004_0C80,
        ],
    },
    Code { len: 4544, fnv: 0xd906_e19b_df67_973c, every_host: true, from: 0x134, to: 0x138,
        words: &[0xBF80_0000],
    },
    Code { len: 4544, fnv: 0xd906_e19b_df67_973c, every_host: true, from: 0x274, to: 0x2ac,
        words: &[
            0xD76F_0006, 0x0412_0A81, 0xD501_0004, 0x0002_0D04,
            0xBE80_25C1, 0x7D84_0080, 0xBEFE_046A, 0xBF88_0326,
            0x7E0A_02FF, 0x0000_0400, 0x4A0C_0B05, 0x4A0E_0D05,
            0x7E10_0280,
        ],
    },
    Code { len: 4544, fnv: 0xd906_e19b_df67_973c, every_host: true, from: 0xfc0, to: 0xfd8,
        words: &[
            0xBE84_047E, 0xBEFE_046A, 0xBF88_0022, 0xF408_0008,
            0xFA00_0040, 0xBE89_0380,
        ],
    },
    Code { len: 4544, fnv: 0x4fdb_e2f0_c8d3_ea21, every_host: true, from: 0x134, to: 0x138,
        words: &[0xBF80_0000],
    },
    Code { len: 4544, fnv: 0x4fdb_e2f0_c8d3_ea21, every_host: true, from: 0x264, to: 0xf1c,
        words: &[
            0xD76F_0006, 0x0412_0A81, 0xD501_0004, 0x0002_0D04,
            0xBE80_25C1,              // s_or_saveexec_b64 s[0:1], -1
            // Every thread clears one dword of the 800 (the last one several times), where the
            // title has thread 0 clear them all while the others wait at the barrier behind it.
            0x260A_00FF, 0x0000_031F, // v_min_u32 v5, 799, v0
            0x340A_0A82,              // v_lshlrev_b32 v5, 2, v5
            0x7E10_0280,              // v_mov_b32 v8, 0
            0xD834_0000, 0x0000_0805, // ds_write_b32 v5, v8
            // Thread 0 alone, for the sums below (nothing is left of what it did here).
            0x7D84_0080,              // v_cmp_eq_u32 vcc, 0, v0
            0xBEFE_046A,              // s_mov_b64 exec, vcc
            0xBF88_0320,              // s_cbranch_execz (behind the clear)
        ],
    },
    Code { len: 4544, fnv: 0x4fdb_e2f0_c8d3_ea21, every_host: true, from: 0xfb0, to: 0xfc8,
        words: &[
            0xBE84_047E, 0xBEFE_046A, 0xBF88_0022, 0xF408_0008,
            0xFA00_0040, 0xBE8D_0380,
        ],
    },
    // b30b0ce52e51bc0c (10-bit f24 -> 8-bit f28 final SDR copy/dither pass): runs right
    // after PS_Composite* (e.g. 6318f669e4f17d65) and reads the exact same 64x64x8 blue-noise
    // texel (ix, iy, frmBuf[0x5f0] & 31) with uniform [-1, +1] * cb[0x18c], stacking coherently
    // with PS_Composite*'s dither to ~±2 LSB animated flickering noise (GH #69/#70). Zero the
    // duplicate noise term (`v_fma_f32 v11, v0, 2.0, -1.0` -> `v_mov_b32 v11, 0; s_nop 0`) so
    // only PS_Composite* dithers (at <=0.5/255 TPDF in replaced 7c649c42/6318f669).
    Code { len: 448, fnv: 0x75cb_95ef_e872_bb60, every_host: true, from: 0xd0, to: 0xd8,
        words: &[0x7E16_0280],
    },
    // Tombstone (`P0 WL-S01`, owner-approved `WL7`, after `09-darner 44476212` &
    // `132-hustler-amd 4af9280`): the `34992f2b65a789a5` (`fnv: 0x4a91_3b36_d8c4_f41d`)
    // unclamped-history rules at `0x224c` (`s_mov_b64 vcc, s2`) and `0x2320..0x232c`
    // (`v_cndmask_b32`) were removed after both upstream forks proved they leave dotted
    // upright dark trails on moving glass / car windows. The three clean sparse-tile parity
    // rules at `0x180`, `0x904`, `0x928` above remain active.
    // CS_GenerateMaterialMasks (`f0c91b4d2578f5bf`, larp-more-better PR #552 by Bionov via
    // CoinTosser CT-A5, GPL-3.0-or-later): replaces 9 `frame & 7` roughness-fade noise reads
    // (which phase-locked to the 8-frame upscaler jitter cycle as static grain on half-rough
    // floors) with the full frame counter (`s48`, 256-frame cycle).
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x32ac, to: 0x32b0, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x3368, to: 0x336c, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x3428, to: 0x342c, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x3690, to: 0x3694, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x374c, to: 0x3750, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x37fc, to: 0x3800, every_host: true, words: &[0xBE97_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x39c8, to: 0x39cc, every_host: true, words: &[0xBE94_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x3a84, to: 0x3a88, every_host: true, words: &[0xBE94_0330] },
    Code { len: 16512, fnv: 0xdba2_8495_e5b3_36c0, from: 0x3b34, to: 0x3b38, every_host: true, words: &[0xBE84_0330] },
    // CS_ScreenProbes_TemporalResolve_ReflectiveCaustics (`34fb51b8a0312e82`, GH #73, ported
    // from `119-tempo` `by_hash/{corner_history,light_history}.rs` &
    // `docs/notes/screen-probe-history.md`, GPL-3.0-or-later):
    // 1. At `0x1094`: drop the noisy openness-delta factor (`v25`), which collapsed history in
    //    corners/stairwells to 4-7 frames and let the title's 32-frame probe wave boil through
    //    bright wall patches beside small windows (`PC-5060 Ti`: L/R `16.24/21.85 -> 11.76/12.96`).
    // 2. At `0x10e8..0x1138`: extend full probe history from 16 to 32 frames (matching the
    //    title's 32-frame wrapped counter; at 60 FPS, 32 frames matches console 16 frames at
    //    30 FPS wall-clock time). Combined on GH #73 stairwell: L `det_p99 16.24->7.34` (-55%,
    //    `k1 72.3->30.7`), R `21.85->6.68` (-69%, `k1 90.5->26.0`), `ftf99 7.43/6.57->4.14/4.00`.
    // Cache: PER-SHADER ONLY (`34fb51b8a0312e82`, 0 global cache bust).
    Code {
        len: 7808,
        fnv: 0xe36f_ad00_adf6_e332,
        from: 0x1094,
        to: 0x1098,
        every_host: true,
        words: &[
            0x0E30_30F2, // v_mul_legacy_f32 v24, 1.0, v24 (was by v25, change of openness)
        ],
    },
    Code {
        len: 7808,
        fnv: 0xe36f_ad00_adf6_e332,
        from: 0x10e8,
        to: 0x1138,
        every_host: true,
        words: &[
            0x0E46_3601, // v_mul_legacy_f32 v35, s1, v27
            0x7C28_50F0, // v_cmpx_gt_f32 exec_lo, 0.5, v40
            0x0E30_30FF, 0x4200_0000, // v_mul_legacy_f32 v24, 32.0, v24 (was 16.0)
            0x0E30_4718, // v_mul_legacy_f32 v24, v24, v35 (was by v27, then by s1)
            0x2030_30F2, // v_max_f32 v24, 1.0, v24
            0x7E30_1118, // v_cvt_i32_f32 v24, v24
            0x2248_4B18, // v_min_i32 v36, v24, v37
            0xBEFE_0300, // s_mov_b32 exec_lo, s0
            0x7E30_0229, // v_mov_b32 v24, s41
            0x7E4E_6729, // v_sqrt_f32 v39, v41
            0x0236_3028, // v_cndmask_b32 v27, s40, v24, vcc_lo
            0x7C02_52F2, // v_cmp_lt_f32 vcc_lo, 1.0, v41
            0x7E34_672B, // v_sqrt_f32 v26, v43
            0x2230_491B, // v_min_i32 v24, v27, v36
            0x0232_4F29, // v_cndmask_b32 v25, v41, v39, vcc_lo
            0x7C02_56F2, // v_cmp_lt_f32 vcc_lo, 1.0, v43
            0x2C36_3084, // v_lshrrev_b32 v27, 4, v24 (added: 16 -> 32)
            0x3430_311B, // v_lshlrev_b32 v24, v27, v24 (added: 16 -> 32)
            0x7E36_672A, // v_sqrt_f32 v27, v42
        ],
    },
    // CS_ProjDecalClassify (`0e90505eff274aa4`, clean-room W32 fix):
    // NOP the `s_cbranch_execz +4` at `0x184` on Wave32 hosts (NV/Intel) while
    // leaving AMD Wave64 untouched (`every_host: false` -> `host_uses_wave32()`).
    Code {
        len: 768,
        fnv: 0xe912_9e71_94fa_7de5,
        every_host: false,
        from: 0x184,
        to: 0x188,
        words: &[],
    },
    // Light grid (`ps_light_proxy_conservative`, `5ad3a82b1c3cc63a`, `WL-A03`, owner-approved
    // `WL7`, ported from `09-darner 7ff8c26d`, GPL-3.0-or-later): vertex shaders place light
    // outlines by the view's true pixel size (`width / (tiles * 32)`), while this pixel shader
    // divided by whole tile counts (`x / tiles`), shifting tile culling up to 3/4 tile on
    // non-32-aligned resolutions (1080p/960p/DLSS) and dropping lights on glass/fog edges.
    // Recomputes tile edges from `32 / width` and `32 / height` with output clamp.
    Code {
        len: 47232,
        fnv: 0xe7e7_54db_dba2_9163,
        from: 0x0,
        to: 0xf4,
        every_host: true,
        words: &[
            0xBFA0_0003, // +0x00 s_inst_prefetch 0x0003
            0xBEB0_0309, // +0x04 s_mov_b32 s48, s9
            0xBEB1_0380, // +0x08 s_mov_b32 s49, 0
            0xBE89_0380, // +0x0c s_mov_b32 s9, 0
            0xF408_0818, 0xFA00_0000, // +0x10 s_load_dwordx4 s[32:35], s[48:49], null
            0xF408_0418, 0xFA00_0060, // +0x18 s_load_dwordx4 s[16:19], s[48:49], 0x000060
            0xF408_0704, 0xFA00_00A0, // +0x20 s_load_dwordx4 s[28:31], s[8:9], 0x0000a0
            0xF40C_0004, 0xFA00_0140, // +0x28 s_load_dwordx8 s[0:7], s[8:9], 0x000140
            0xF408_0A04, 0xFA00_0040, // +0x30 s_load_dwordx4 s[40:43], s[8:9], 0x000040
            0xF408_0504, 0xFA00_0080, // +0x38 s_load_dwordx4 s[20:23], s[8:9], 0x000080
            0x7E00_0F02, // +0x40 v_cvt_u32_f32 v0, v2
            0xBEFC_030A, // +0x44 s_mov_b32 m0, s10
            0x7E04_02FF, 0x0000_0400, // +0x48 v_mov_b32 v2, lit(0x00000400)
            0xC8A2_0002, // +0x50 v_interp_mov_f32 v40, p0, attr0.x
            0x7E02_0F03, // +0x54 v_cvt_u32_f32 v1, v3
            0x7E0C_0D00, // +0x58 v_cvt_f32_u32 v6, v0
            0xBE8A_047E, // +0x5c s_mov_b64 s[10:11], exec
            0x7E08_0D01, // +0x60 v_cvt_f32_u32 v4, v1
            0x060A_0CF2, // +0x64 v_add_f32 v5, 1.0, v6
            0x0616_08F2, // +0x68 v_add_f32 v11, 1.0, v4
            0xBF8C_C07F, // +0x6c s_waitcnt lgkmcnt(0)
            0xF428_0308, 0xFA00_0028, // +0x70 s_buffer_load_dwordx4 s[12:15], s[16:19], 0x000028
            0xF428_0908, 0xFA00_0010, // +0x78 s_buffer_load_dwordx4 s[36:39], s[16:19], 0x000010
            0xF424_0B08, 0xFA00_0044, // +0x80 s_buffer_load_dwordx2 s[44:45], s[16:19], 0x000044 (view width/height)
            0xF428_0408, 0xFA00_001C, // +0x88 s_buffer_load_dwordx4 s[16:19], s[16:19], 0x00001c
            0xE000_2000, 0x800A_1A02, // +0x90 buffer_load_format_x v26, v2, s[40:43], 0 idxen
            0xF428_060A, 0xFA00_050C, // +0x98 s_buffer_load_dwordx4 s[24:27], s[20:23], 0x00050c
            0xF000_1308, 0x0000_1000, // +0xa0 image_load v[16:17], v[0:1], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm
            0xBF8C_C07F, // +0xa8 s_waitcnt lgkmcnt(0)
            0x7E0E_562C, // +0xac v_rcp_iflag_f32 v7, s44 (1 / width)
            0x7E04_562D, // +0xb0 v_rcp_iflag_f32 v2, s45 (1 / height)
            0x7E48_0C1A, // +0xb4 v_cvt_f32_u32 v36, s26
            0x0E0E_0EFF, 0x4200_0000, // +0xb8 v_mul_legacy_f32 v7, 32.0, v7
            0x0E04_04FF, 0x4200_0000, // +0xc0 v_mul_legacy_f32 v2, 32.0, v2
            0x7E3A_5724, // +0xc8 v_rcp_iflag_f32 v29, v36
            0x0E58_0F06, // +0xcc v_mul_legacy_f32 v44, v6, v7
            0xD507_802A, 0x0002_0F05, // +0xd0 v_mul_legacy_f32 v42, v5, v7 clamp
            0xE030_200C, 0x8008_0728, // +0xd8 buffer_load_dword v7, v40, s[32:35], 0 idxen offset:12
            0x0E56_0504, // +0xe0 v_mul_legacy_f32 v43, v4, v2
            0xD507_8029, 0x0002_050B, // +0xe4 v_mul_legacy_f32 v41, v11, v2 clamp
            0xE034_2080, 0x8008_2628, // +0xec buffer_load_dwordx2 v[38:39], v40, s[32:35], 0 idxen offset:128
        ],
    },
    // Distant trees and foliage batching (`WL-A02`, owner-approved `WL7`, ported from
    // `09-darner ae9378c5` after `manupa14` / `larp-more-better` PR #571 & `Visix 264fcd5`,
    // GPL-3.0-or-later): on Wave32 hosts (`every_host: false`), add `s_barrier` so both 32-lane
    // halves finish `buffer_atomic_add` before lane 0 decrements the group counter and packs
    // draw counts (fixes 1-frame vanishing distant trees/plants; AMD Wave64 untouched).
    // 1c4b3c0547e3e6fa
    Code {
        len: 21376,
        fnv: 0x0d55_91d8_3a5a_8bcb,
        from: 0x4ee8,
        to: 0x4f1c,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE86_2400, // s_and_saveexec_b64 s[6:7], s[0:1]
            0xBF88_000C, // s_cbranch_execz to +0x3c
            0xF408_0002, // s_load_dwordx4 s[0:3], s[4:5], 0x001720
            0xFA00_1720,
            0x8108_1F1B, // s_add_i32 s8, s27, s31
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9308_9408, // s_mul_i32 s8, s8, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8108_5108, // s_add_i32 s8, s8, s81
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[0:3], s8 glc
            0x0800_0100,
        ],
    },
    Code {
        len: 21376,
        fnv: 0x0d55_91d8_3a5a_8bcb,
        from: 0x4f30,
        to: 0x4f34,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // 651c3e09492461e5 (imposters only)
    Code {
        len: 11136,
        fnv: 0x0454_e1ad_b35e_9aac,
        from: 0x26c8,
        to: 0x26fc,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE86_2400, // s_and_saveexec_b64 s[6:7], s[0:1]
            0xBF88_000C, // s_cbranch_execz to +0x3c
            0xF408_0002, // s_load_dwordx4 s[0:3], s[4:5], 0x001720
            0xFA00_1720,
            0x8108_2723, // s_add_i32 s8, s35, s39
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9308_9408, // s_mul_i32 s8, s8, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8108_4A08, // s_add_i32 s8, s8, s74
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[0:3], s8 glc
            0x0800_0100,
        ],
    },
    Code {
        len: 11136,
        fnv: 0x0454_e1ad_b35e_9aac,
        from: 0x2710,
        to: 0x2714,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // 038bdace6570bb21 (reflections)
    Code {
        len: 8832,
        fnv: 0x3038_4946_b5c4_c819,
        from: 0x1e74,
        to: 0x1e9c,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE80_2400, // s_and_saveexec_b64 s[0:1], s[0:1]
            0xBF88_0009, // s_cbranch_execz to +0x30
            0x8102_563B, // s_add_i32 s2, s59, s86
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9302_9402, // s_mul_i32 s2, s2, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8102_4002, // s_add_i32 s2, s2, s64
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[12:15], s2 glc
            0x0203_0100,
        ],
    },
    Code {
        len: 8832,
        fnv: 0x3038_4946_b5c4_c819,
        from: 0x1eb0,
        to: 0x1eb4,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // 508bd37c5156bbe2 (no-cull variant)
    Code {
        len: 8832,
        fnv: 0x9b23_a084_7bc3_2624,
        from: 0x1e74,
        to: 0x1e9c,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE80_2400, // s_and_saveexec_b64 s[0:1], s[0:1]
            0xBF88_0009, // s_cbranch_execz to +0x30
            0x8102_563B, // s_add_i32 s2, s59, s86
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9302_9402, // s_mul_i32 s2, s2, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8102_4002, // s_add_i32 s2, s2, s64
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[12:15], s2 glc
            0x0203_0100,
        ],
    },
    Code {
        len: 8832,
        fnv: 0x9b23_a084_7bc3_2624,
        from: 0x1eb0,
        to: 0x1eb4,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // a80875c42562d595 (per-plant check A)
    Code {
        len: 19584,
        fnv: 0x3f88_2082_9385_7e16,
        from: 0x4808,
        to: 0x483c,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE86_2400, // s_and_saveexec_b64 s[6:7], s[0:1]
            0xBF88_000C, // s_cbranch_execz to +0x3c
            0xF408_0002, // s_load_dwordx4 s[0:3], s[4:5], 0x001720
            0xFA00_1720,
            0x8108_1F1B, // s_add_i32 s8, s27, s31
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9308_9408, // s_mul_i32 s8, s8, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8108_5308, // s_add_i32 s8, s8, s83
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[0:3], s8 glc
            0x0800_0100,
        ],
    },
    Code {
        len: 19584,
        fnv: 0x3f88_2082_9385_7e16,
        from: 0x4850,
        to: 0x4854,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // 67988243e32ad516 (per-plant check B)
    Code {
        len: 19584,
        fnv: 0xf37f_3f88_02d6_64ce,
        from: 0x4800,
        to: 0x4834,
        every_host: false,
        words: &[
            0xBF8A_0000, // s_barrier
            0xBE86_2400, // s_and_saveexec_b64 s[6:7], s[0:1]
            0xBF88_000C, // s_cbranch_execz to +0x3c
            0xF408_0002, // s_load_dwordx4 s[0:3], s[4:5], 0x001720
            0xFA00_1720,
            0x8108_1F1B, // s_add_i32 s8, s27, s31
            0x7E02_02C1, // v_mov_b32 v1, -1
            0x9308_9408, // s_mul_i32 s8, s8, 20
            0x7E04_0280, // v_mov_b32 v2, 0
            0x8108_5308, // s_add_i32 s8, s8, s83
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xE0C8_4000, // buffer_atomic_add v1, v0, s[0:3], s8 glc
            0x0800_0100,
        ],
    },
    Code {
        len: 19584,
        fnv: 0xf37f_3f88_02d6_64ce,
        from: 0x4848,
        to: 0x484c,
        every_host: false,
        words: &[0xBF8A_0000], // s_barrier
    },
    // Note: the `28-vodka-gtx10` `5c29a39` `L^1.5/512` emissive override for
    // `909d7b7af414d9e0` (`PS_DeferredTextured`, `fnv: 0x9d88_3fda_e7bb_eed0`) was
    // removed because on RTGI-capable GPUs it multiplied phone-screen emissive up to
    // ~2048x at high lux (`L=256`), blowing out player and NPC phones to solid white
    // (GH #6). `by_hash::phone_screen()` (`LARP_PHONE_SCREEN`, `44-lumegx-rdna1` `6548792`)
    // was also removed after GH #89 proved it patched ALL `909d7b7af414d9e0` draws (TVs,
    // shop screens, and phones), multiplying `max3(R,G,B) < 2.0` by unclamped `1/exposure`
    // and dropping the `0.0` floor clamp (`v_med3_f32` -> `v_min_f32`), blowing up dark
    // spots and TV black letterbox bars to neon colors. Stock `909d7b7af414d9e0` runs intact.
    //
    // W37-SH06: Power cables, drawn as a strip of triangles along the wire (`20-tequila 497c2db5`,
    // `recompdev`/`dd-drs`, GPL-3.0-or-later, after PengVIn `c9d6c639`). Mesh programs widen thin
    // wires by `0.5 * saturate(w)` and pixel programs stochastically discard against coverage;
    // keep native width and double coverage so DLSS/FSR/XeSS do not fray cables while far wires
    // still fade cleanly.
    // PS_Cable_Deferred (`d42a2d8a9d2c954a` and tessellated `ff25dd14b2e3c94b`).
    Code {
        len: 2240,
        fnv: 0x9843_5f7c_a605_b139,
        from: 0x50,
        to: 0x54,
        every_host: true,
        words: &[0x060E_0F07], // v_add_f32 v7, v7, v7: twice the coverage (replaces unused s_waitcnt)
    },
    Code {
        len: 2240,
        fnv: 0x3391_05b6_bb65_7ffe,
        from: 0x50,
        to: 0x54,
        every_host: true,
        words: &[0x060E_0F07], // v_add_f32 v7, v7, v7
    },
    // MSNC_VS_Cable (`38ad582f523fd7cf`) and tessellated MSTS_VS_PNTri (`124a1580cd80cde1`).
    Code {
        len: 2880,
        fnv: 0x1ad5_558d_f03f_1eee,
        from: 0x538,
        to: 0x53c,
        every_host: true,
        words: &[0x563E_2C80], // v_fmac_f32 v31, 0, v22 (0.5: this frame's width)
    },
    Code {
        len: 2880,
        fnv: 0x1ad5_558d_f03f_1eee,
        from: 0x724,
        to: 0x728,
        every_host: true,
        words: &[0x5624_3E80], // v_fmac_f32 v18, 0, v31 (0.5: last frame's width)
    },
    Code {
        len: 4096,
        fnv: 0xa3b5_3569_7c89_38e3,
        from: 0x530,
        to: 0x534,
        every_host: true,
        words: &[0x5640_2680], // v_fmac_f32 v32, 0, v19
    },
    Code {
        len: 4096,
        fnv: 0xa3b5_3569_7c89_38e3,
        from: 0x768,
        to: 0x76c,
        every_host: true,
        words: &[0x5668_3480], // v_fmac_f32 v52, 0, v26
    },
    // W37-SH04: Light-probe placement (`39f0e9aeb156a61c`, `20-tequila 9f9b78c0`, `recompdev`,
    // GPL-3.0-or-later). Lower the unrolled 8-cell free check (13,500 of 13,900 blocks, 320 of
    // 326 KiB) to an 8-iteration loop at both sites (`0x23c8..0x24fc` -> `0x2a068` and
    // `0x2b358..0x2b48c` -> `0x50708`), avoiding AMD's 5.6 KB/lane spill (-3 ms/f on RX 6600).
    // Offset-disjoint from `gi_ultra_probes.rs` (`0xc50..0xc68`, `0x517c0..0x517fc`).
    // (`probe_places.rs` removed for BNT-128: sequential `frame & 15` ordering caused lockstep
    // period-16 specular stipple pops on metal facing bright lights.)
    Code {
        len: 333760,
        fnv: 0x8631_d364_a1b0_2e46,
        from: 0x23c8,
        to: 0x24fc,
        every_host: true,
        words: &[
            0xF408_0302, 0xFA00_0380, // +0x00 s_load_dwordx4 s[12:15], s[4:5], 0x000380
            0xD54B_001B, 0x03C1_E10E, // +0x08 v_fma_f32 v27, v14, 0.5, 0.5
            0xD54B_0015, 0x03C1_E117, // +0x10 v_fma_f32 v21, v23, 0.5, 0.5
            0xD54B_0014, 0x03C1_E118, // +0x18 v_fma_f32 v20, v24, 0.5, 0.5
            0x7E1A_0D0D, // +0x20 v_cvt_f32_u32 v13, v13
            0x7E1A_0F0D, // +0x24 v_cvt_u32_f32 v13, v13
            0x7E96_050D, // +0x28 v_readfirstlane_b32 s75, v13
            0xBF8C_C07F, // +0x2c s_waitcnt lgkmcnt(0)
            0xF424_1706, 0xFA00_0408, // +0x30 s_buffer_load_dwordx2 s[92:93], s[12:15], 0x000408
            0xBF8C_C07F, // +0x38 s_waitcnt lgkmcnt(0)
            0x7E2C_0C5C, // +0x3c v_cvt_f32_u32 v22, s92
            0x7E2E_0C5D, // +0x40 v_cvt_f32_u32 v23, s93
            0xD54B_000E, 0x03C6_3716, // +0x44 v_fma_f32 v14, v22, v27, -0.5
            0xD54B_0015, 0x03C6_2B16, // +0x4c v_fma_f32 v21, v22, v21, -0.5
            0xD54B_0014, 0x03C6_2917, // +0x54 v_fma_f32 v20, v23, v20, -0.5
            0x7E1C_110E, // +0x5c v_cvt_i32_f32 v14, v14
            0x7EA0_050E, // +0x60 v_readfirstlane_b32 s80, v14
            0x7E1C_1115, // +0x64 v_cvt_i32_f32 v14, v21
            0x7EB4_050E, // +0x68 v_readfirstlane_b32 s90, v14
            0x7E1C_1114, // +0x6c v_cvt_i32_f32 v14, v20
            0x7E24_050E, // +0x70 v_readfirstlane_b32 s18, v14
            0xF408_0302, 0xFA00_0640, // +0x74 s_load_dwordx4 s[12:15], s[4:5], 0x000640
            0x934B_5C4B, // +0x7c s_mul_i32 s75, s75, s92
            0xBE88_0B84, // +0x80 s_brev_b32 s8, 4
            0xBE93_0380, // +0x84 s_mov_b32 s19, 0
            0x874C_8113, // +0x88 s_and_b32 s76, s19, 1
            0x814C_4C50, // +0x8c s_add_i32 s76, s80, s76
            0xBF0B_4C5C, // +0x90 s_cmp_le_u32 s92, s76
            0xBF85_001B, // +0x94 s_cbranch_scc1 label_24CC
            0x904D_8113, // +0x98 s_lshr_b32 s77, s19, 1
            0x874D_814D, // +0x9c s_and_b32 s77, s77, 1
            0x814D_4D5A, // +0xa0 s_add_i32 s77, s90, s77
            0xBF0B_4D5C, // +0xa4 s_cmp_le_u32 s92, s77
            0xBF85_0016, // +0xa8 s_cbranch_scc1 label_24CC
            0x904E_8213, // +0xac s_lshr_b32 s78, s19, 2
            0x814E_4E12, // +0xb0 s_add_i32 s78, s18, s78
            0xBF0B_4E5D, // +0xb4 s_cmp_le_u32 s93, s78
            0xBF85_0012, // +0xb8 s_cbranch_scc1 label_24CC
            0x8807_4D4C, // +0xbc s_or_b32 s7, s76, s77
            0x8807_4E07, // +0xc0 s_or_b32 s7, s7, s78
            0xBF04_8007, // +0xc4 s_cmp_lt_i32 s7, 0
            0xBF85_000E, // +0xc8 s_cbranch_scc1 label_24CC
            0x8107_4C4B, // +0xcc s_add_i32 s7, s75, s76
            0x9307_5C07, // +0xd0 s_mul_i32 s7, s7, s92
            0x8107_4D07, // +0xd4 s_add_i32 s7, s7, s77
            0x9307_5D07, // +0xd8 s_mul_i32 s7, s7, s93
            0x8107_4E07, // +0xdc s_add_i32 s7, s7, s78
            0x7E1A_0207, // +0xe0 v_mov_b32 v13, s7
            0xBF8C_C07F, // +0xe4 s_waitcnt lgkmcnt(0)
            0xE000_2000, 0x8003_0D0D, // +0xe8 buffer_load_format_x v13, v13, s[12:15], 0 idxen
            0xBF8C_3F70, // +0xf0 s_waitcnt vmcnt(0)
            0x7E0E_050D, // +0xf4 v_readfirstlane_b32 s7, v13
            0x8707_0807, // +0xf8 s_and_b32 s7, s7, s8
            0xBF06_8007, // +0xfc s_cmp_eq_u32 s7, 0
            0xBF85_0005, // +0x100 s_cbranch_scc1 label_24E0
            0x8113_8113, // +0x104 s_add_i32 s19, s19, 1
            0xBF0A_8813, // +0x108 s_cmp_lt_u32 s19, 8
            0xBF85_FFDE, // +0x10c s_cbranch_scc1 label_2450
            0xBE87_031B, // +0x110 s_mov_b32 s7, s27
            0xBF82_0001, // +0x114 s_branch label_24E4
            0x8807_881B, // +0x118 s_or_b32 s7, s27, 8
            0x7E28_0207, // +0x11c v_mov_b32 v20, s7
            0xBE8C_1F00, // +0x120 s_getpc_b64 s[12:13]
            0x800C_FF0C, 0x0002_7B7C, // +0x124 s_add_u32 s12, s12, lit(0x00027b7c) -> 0x2a068
            0x820D_800D, // +0x12c s_addc_u32 s13, s13, 0
            0xBE80_200C, // +0x130 s_setpc_b64 s[12:13]
        ],
    },
    Code {
        len: 333760,
        fnv: 0x8631_d364_a1b0_2e46,
        from: 0x2b358,
        to: 0x2b48c,
        every_host: true,
        words: &[
            0xF408_0302, 0xFA00_0380, // +0x00 s_load_dwordx4 s[12:15], s[4:5], 0x000380
            0xD54B_0011, 0x03C1_E115, // +0x08 v_fma_f32 v17, v21, 0.5, 0.5
            0xD54B_0013, 0x03C1_E113, // +0x10 v_fma_f32 v19, v19, 0.5, 0.5
            0xD54B_0014, 0x03C1_E114, // +0x18 v_fma_f32 v20, v20, 0.5, 0.5
            0x7E24_0D12, // +0x20 v_cvt_f32_u32 v18, v18
            0xBF8C_C07F, // +0x24 s_waitcnt lgkmcnt(0)
            0xF424_1506, 0xFA00_0408, // +0x28 s_buffer_load_dwordx2 s[84:85], s[12:15], 0x000408
            0xBF8C_C07F, // +0x30 s_waitcnt lgkmcnt(0)
            0x7E2A_0C54, // +0x34 v_cvt_f32_u32 v21, s84
            0x7E2C_0C55, // +0x38 v_cvt_f32_u32 v22, s85
            0xD54B_0013, 0x03C6_2715, // +0x3c v_fma_f32 v19, v21, v19, -0.5
            0xD54B_0014, 0x03C6_2915, // +0x44 v_fma_f32 v20, v21, v20, -0.5
            0xD54B_0011, 0x03C6_2316, // +0x4c v_fma_f32 v17, v22, v17, -0.5
            0x7E26_1113, // +0x54 v_cvt_i32_f32 v19, v19
            0x7E22_1111, // +0x58 v_cvt_i32_f32 v17, v17
            0x7E96_0513, // +0x5c v_readfirstlane_b32 s75, v19
            0x7E26_1114, // +0x60 v_cvt_i32_f32 v19, v20
            0x7E24_0511, // +0x64 v_readfirstlane_b32 s18, v17
            0x7E22_0F12, // +0x68 v_cvt_u32_f32 v17, v18
            0x7E34_0513, // +0x6c v_readfirstlane_b32 s26, v19
            0x7E36_0511, // +0x70 v_readfirstlane_b32 s27, v17
            0xF408_0302, 0xFA00_0640, // +0x74 s_load_dwordx4 s[12:15], s[4:5], 0x000640
            0x931B_541B, // +0x7c s_mul_i32 s27, s27, s84
            0xBE88_0B84, // +0x80 s_brev_b32 s8, 4
            0xBE93_0380, // +0x84 s_mov_b32 s19, 0
            0x874C_8113, // +0x88 s_and_b32 s76, s19, 1
            0x814C_4C4B, // +0x8c s_add_i32 s76, s75, s76
            0xBF0B_4C54, // +0x90 s_cmp_le_u32 s84, s76
            0xBF85_001B, // +0x94 s_cbranch_scc1 label_2B45C
            0x904D_8113, // +0x98 s_lshr_b32 s77, s19, 1
            0x874D_814D, // +0x9c s_and_b32 s77, s77, 1
            0x814D_4D1A, // +0xa0 s_add_i32 s77, s26, s77
            0xBF0B_4D54, // +0xa4 s_cmp_le_u32 s84, s77
            0xBF85_0016, // +0xa8 s_cbranch_scc1 label_2B45C
            0x904E_8213, // +0xac s_lshr_b32 s78, s19, 2
            0x814E_4E12, // +0xb0 s_add_i32 s78, s18, s78
            0xBF0B_4E55, // +0xb4 s_cmp_le_u32 s85, s78
            0xBF85_0012, // +0xb8 s_cbranch_scc1 label_2B45C
            0x8807_4D4C, // +0xbc s_or_b32 s7, s76, s77
            0x8807_4E07, // +0xc0 s_or_b32 s7, s7, s78
            0xBF04_8007, // +0xc4 s_cmp_lt_i32 s7, 0
            0xBF85_000E, // +0xc8 s_cbranch_scc1 label_2B45C
            0x8107_4C1B, // +0xcc s_add_i32 s7, s27, s76
            0x9307_5407, // +0xd0 s_mul_i32 s7, s7, s84
            0x8107_4D07, // +0xd4 s_add_i32 s7, s7, s77
            0x9307_5507, // +0xd8 s_mul_i32 s7, s7, s85
            0x8107_4E07, // +0xdc s_add_i32 s7, s7, s78
            0x7E22_0207, // +0xe0 v_mov_b32 v17, s7
            0xBF8C_C07F, // +0xe4 s_waitcnt lgkmcnt(0)
            0xE000_2000, 0x8003_1111, // +0xe8 buffer_load_format_x v17, v17, s[12:15], 0 idxen
            0xBF8C_3F70, // +0xf0 s_waitcnt vmcnt(0)
            0x7E0E_0511, // +0xf4 v_readfirstlane_b32 s7, v17
            0x8707_0807, // +0xf8 s_and_b32 s7, s7, s8
            0xBF06_8007, // +0xfc s_cmp_eq_u32 s7, 0
            0xBF85_0005, // +0x100 s_cbranch_scc1 label_2B470
            0x8113_8113, // +0x104 s_add_i32 s19, s19, 1
            0xBF0A_8813, // +0x108 s_cmp_lt_u32 s19, 8
            0xBF85_FFDE, // +0x10c s_cbranch_scc1 label_2B3E0
            0xBE87_0318, // +0x110 s_mov_b32 s7, s24
            0xBF82_0001, // +0x114 s_branch label_2B474
            0x8807_8818, // +0x118 s_or_b32 s7, s24, 8
            0x7E22_0207, // +0x11c v_mov_b32 v17, s7
            0xBE8C_1F00, // +0x120 s_getpc_b64 s[12:13]
            0x800C_FF0C, 0x0002_528C, // +0x124 s_add_u32 s12, s12, lit(0x0002528c) -> 0x50708
            0x820D_800D, // +0x12c s_addc_u32 s13, s13, 0
            0xBE80_200C, // +0x130 s_setpc_b64 s[12:13]
        ],
    },
]
}
