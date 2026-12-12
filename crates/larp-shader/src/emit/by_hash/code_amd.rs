// AMD-only `Code` rules from JAXE (MrEikka, commit `a11cc8d`, GPL-3.0-or-later):
// distant tree foliage `64ea0f3428db6a24` volume-grid skip + 333 PS `s_wqm_b64 -> s_mov_b64`
// waterfall-proof fixes that eliminate AMD RDNA 2/3/4 `DEVICE_HUNG` / `DEVICE_REMOVED`.
// Scoped strictly to `super::host_amd()` so NVIDIA/Intel keep full foliage occlusion and
// alpha-cutout helper derivatives (`Extra-5B-2`).
&[
    // Distant tree foliage (pixel 64ea0f3428db6a24, drawn with mesh adc5c689b0552cc2): its volume
    // grid lookup. The program reads a flag of the title's (bit 0 of +0x28 in s[68:71], 0x438)
    // and, set, walks a list of volumes for the first that holds the pixel (0x468..0x720, a loop
    // left by the wave's mask with three `v_readfirstlane_b32` inside, 0x580..0x590) and samples a
    // 3 x 3 x 3 occupancy mask of it (0x740..0x8b0); clear, it takes 1.0 and jumps over all of
    // it (0x460, 0x464 to 0x8c8). On AMD cards this pipeline lost the device: an RX 7900 XT hung
    // minutes into play (0x887A0006, the pipeline in the submission that hung, three runs), an
    // RX 9070 XT lost it eight seconds in while the pipeline was being made (0x887A0020, two
    // runs); left out (JAXE_LEAVE_OUT=64ea0f3428db6a24) a 15-minute drive ran clean, and some
    // trees lost their leaves. The lookup is the one part of the program that its twin with the
    // same mesh, inputs and views (d3bf7d8dc468a3d7, drawn without a loss) does not have. The
    // branch to it is taken out: the program always goes the title's own way with the flag
    // clear, so the leaves are drawn, without the grid's occlusion term.
    Code {
        len: 3648,
        fnv: 0x7d9c_5006_8ad4_8719,
        from: 0x45c,
        to: 0x460,
        every_host: true,
        words: &[
            0xBF80_0000, // 45c s_nop 0 (s_cbranch_vccnz to the lookup at 0x468)
        ],
    },
    // Pixel 59b1ba494f18c894 (drawn with meshes c89489afd89ee7f0 and 45f081396c2c59ba,
    // indirect): the whole-quad mask after its first discard. It reads its textures through
    // twelve waterfall loops (a texture index that differs between lanes: read the first
    // lane's, run the lanes that match, take them out). Nine are proven and translated as
    // each lane's own access; the three after the discard at 0x39c (0x4b0, 0x4f8, 0x538) were
    // not ("a waterfall loop whose retry does not keep the lanes still waiting"): there EXEC
    // is the live lanes made whole-quad (`s_wqm_b64` at 0x3a8, `s_and_b64 exec` at 0x3ac),
    // which the per-lane form does not follow, so they stayed loops of wave operations,
    // `WaveReadLaneFirst`, `WaveActiveBallot` and `WaveReadLaneAt` per pass: the form the
    // lowering's notes give draws of 0.3 to 1.3 s and then DEVICE_HUNG for. On an RX 7900 XT
    // the device was lost (0x887A0006) with the crash data naming this pipeline as the work
    // the card stood on (command 94 of 135, an indirect draw of it), after hitches of about
    // 1.3 s. With the live lanes alone (`s_mov_b64` in place of `s_wqm_b64`) all twelve loops
    // are proven. The cost: from here to the second discard (0xdc8) a lane the first discard
    // killed no longer runs as its quad's helper, so a live lane's implicit derivatives next
    // to such a lane, on the edges the discard cuts, can be off.
    Code {
        len: 4480,
        fnv: 0x0114_740c_fc2b_567d,
        from: 0x3a8,
        to: 0x3ac,
        every_host: true,
        words: &[
            0xBE84_042C, // 3a8 s_mov_b64 s[4:5], s[44:45] (s_wqm_b64 s[4:5], s[44:45])
        ],
    },
    // The same as 59b1ba494f18c894's rule just above, in the programs of its family a scan of a player's pipeline
    // cache found with it (an alpha-test discard, then `s_wqm_b64 s[4:5], sN` / `s_and_b64 exec, s[0:1], s[4:5]`, then
    // waterfall loops jaxe refused as "a waterfall loop whose retry does not keep the lanes still waiting", left as
    // loops of wave operations). On an RX 7900 XT the card hung ~18 s and was lost (0x887A0006) with b8ca32a6899b87fb
    // (beside 59b1ba494f18c894 in the same list) among the work in flight. With the live lanes alone (`s_mov_b64` in
    // place of `s_wqm_b64`) every one of their waterfall loops is proven (checked program by program); the cost is
    // 59b1's: a lane the discard killed no longer runs as its quad's helper, so derivatives on the cut edges can be off.
    Code {
        // pixel 16400b2f082a2006
        len: 704,
        fnv: 0x8178_daec_e870_9510,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 1a2d33fcacdd8389
        len: 704,
        fnv: 0xc9d2_4a5a_5c85_98ef,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 49216da6a6b18a20
        len: 704,
        fnv: 0xc421_1369_06ab_23a6,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 777e24cfdcf9fe92
        len: 704,
        fnv: 0xcac3_dcb5_72d2_2887,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 790b97ccee50deee
        len: 704,
        fnv: 0x09b9_6427_96cf_ca0d,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 915b880f058c9d6f
        len: 704,
        fnv: 0xf03b_a4a1_8547_360b,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel 9a826980c0568e8c
        len: 704,
        fnv: 0x96d0_67f8_e62b_15c4,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel a94def4e8f3166b6
        len: 704,
        fnv: 0x04c7_cfc0_2141_b8d2,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel b3c8d5bdb2d6f4cd
        len: 704,
        fnv: 0x5384_347a_cd4c_ebe7,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel cd27047f3cc5f9f8
        len: 704,
        fnv: 0xfa54_eff5_6f91_4630,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel d1d7dfe54adfd53e
        len: 704,
        fnv: 0xe074_044a_5642_415b,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel ebb178237a2059dc
        len: 704,
        fnv: 0xf2fb_c109_1b19_abc3,
        from: 0xb8,
        to: 0xbc,
        every_host: true,
        words: &[
            0xBE84_0412, // b8 s_mov_b64 s[4:5], s[18:19] (s_wqm_b64 s[4:5], s[18:19])
        ],
    },
    Code {
        // pixel b8ca32a6899b87fb
        len: 4608,
        fnv: 0xc6c7_88c4_a9e3_a691,
        from: 0x3b0,
        to: 0x3b4,
        every_host: true,
        words: &[
            0xBE84_0434, // 3b0 s_mov_b64 s[4:5], s[52:53] (s_wqm_b64 s[4:5], s[52:53])
        ],
    },
    Code {
        // pixel 89e9ab1395b5d1c9
        len: 4096,
        fnv: 0xb705_4dc3_fbda_ced8,
        from: 0x178,
        to: 0x17c,
        every_host: true,
        words: &[
            0xBE8E_040A, // 178 s_mov_b64 s[14:15], s[10:11] (s_wqm_b64 s[14:15], s[10:11])
        ],
    },
    Code {
        // pixel 89e9ab1395b5d1c9
        len: 4096,
        fnv: 0xb705_4dc3_fbda_ced8,
        from: 0x474,
        to: 0x478,
        every_host: true,
        words: &[
            0xBE8E_040A, // 474 s_mov_b64 s[14:15], s[10:11] (s_wqm_b64 s[14:15], s[10:11])
        ],
    },
    Code {
        // pixel 89e9ab1395b5d1c9
        len: 4096,
        fnv: 0xb705_4dc3_fbda_ced8,
        from: 0x47c,
        to: 0x480,
        every_host: true,
        words: &[
            0xBE8E_040A, // 47c s_mov_b64 s[14:15], s[10:11] (s_wqm_b64 s[14:15], s[10:11])
        ],
    },
    Code {
        // pixel 89e9ab1395b5d1c9
        len: 4096,
        fnv: 0xb705_4dc3_fbda_ced8,
        from: 0x634,
        to: 0x638,
        every_host: true,
        words: &[
            0xBE84_040A, // 634 s_mov_b64 s[4:5], s[10:11] (s_wqm_b64 s[4:5], s[10:11])
        ],
    },
    // The same fix as the 59b1 family's above, for every pixel program of a player's pipeline cache with the
    // pattern under other registers (`s_wqm_b64 sD, sS` right after the discard's `s_andn2_b64 sS, sS, exec`, any D
    // and S): 318 programs, 919 sites, each one whose translation still left waterfall loops refused. A second
    // player's RX 7900 XT hung and was lost (0x887A0006) after 73 minutes with ee8a444586dfe30d (0x00cc, 0x038c) in
    // the submission the card never finished. With the live lanes alone (`s_mov_b64` in place of `s_wqm_b64`) none of
    // these programs keeps a loop refused as "a waterfall loop whose retry does not keep the lanes still waiting"
    // (18 have all their loops proven; the others keep only loops nested in another, as before). The cost is 59b1's:
    // a lane the discard killed no longer runs as its quad's helper, so derivatives on the cut edges can be off.
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x200, to: 0x204, every_host: true, words: &[0xBE82_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x37ac, to: 0x37b0, every_host: true, words: &[0xBE84_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x7bc2_c7b7_a7c6_8ad2, from: 0x37b4, to: 0x37b8, every_host: true, words: &[0xBE84_043C] }, // pixel 1144bd85b1f78e34: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x200, to: 0x204, every_host: true, words: &[0xBE82_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x37ac, to: 0x37b0, every_host: true, words: &[0xBE84_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0xc20b_d255_b369_3626, from: 0x37b4, to: 0x37b8, every_host: true, words: &[0xBE84_043C] }, // pixel ed8748e450d557e0: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x3364, to: 0x3368, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x4dfd_efd7_fa34_d7a1, from: 0x336c, to: 0x3370, every_host: true, words: &[0xBE82_0440] }, // pixel 9ad959690b63ad02: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x3364, to: 0x3368, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30400, fnv: 0x018c_2bdb_d63b_3a85, from: 0x336c, to: 0x3370, every_host: true, words: &[0xBE82_0440] }, // pixel 04297025d4d1c7d2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x200, to: 0x204, every_host: true, words: &[0xBE82_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x36ec, to: 0x36f0, every_host: true, words: &[0xBE84_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0x921b_36e9_6822_f4b3, from: 0x36f4, to: 0x36f8, every_host: true, words: &[0xBE84_043C] }, // pixel 262406e289648ab3: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x200, to: 0x204, every_host: true, words: &[0xBE82_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x36ec, to: 0x36f0, every_host: true, words: &[0xBE84_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30784, fnv: 0xbef6_e668_5b52_094c, from: 0x36f4, to: 0x36f8, every_host: true, words: &[0xBE84_043C] }, // pixel dd28511621aaada8: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x35a4, to: 0x35a8, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x92fa_d1a6_da76_8ac0, from: 0x35ac, to: 0x35b0, every_host: true, words: &[0xBE82_043C] }, // pixel 22c4b78340fa88a9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x35a4, to: 0x35a8, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30976, fnv: 0x5e3e_8edb_44ef_8068, from: 0x35ac, to: 0x35b0, every_host: true, words: &[0xBE82_043C] }, // pixel 41d854e1f62a9f0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x3544, to: 0x3548, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0x2084_7661_feed_8a31, from: 0x354c, to: 0x3550, every_host: true, words: &[0xBE82_0440] }, // pixel 8eba26d4abccf2ce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x3544, to: 0x3548, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 31104, fnv: 0xc044_7471_7a87_99e9, from: 0x354c, to: 0x3550, every_host: true, words: &[0xBE82_0440] }, // pixel 0b9ad6a078789b24: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x387c, to: 0x3880, every_host: true, words: &[0xBE84_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0x28e7_d191_a7a8_ef0b, from: 0x3884, to: 0x3888, every_host: true, words: &[0xBE84_043C] }, // pixel a188c07547fd55ee: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x387c, to: 0x3880, every_host: true, words: &[0xBE84_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 30720, fnv: 0xfccc_8361_b41c_a9ca, from: 0x3884, to: 0x3888, every_host: true, words: &[0xBE84_043C] }, // pixel 1c8450987aed28b6: s_mov_b64 s[4:5], s[60:61] (s_wqm_b64)
    Code { len: 960, fnv: 0xf5a3_443c_937b_6026, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel 99ea8e0d2ae067fc: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x7398_33d4_595a_5403, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel e1e7c41957d25701: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x14a1_c505_77ac_68ad, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel 102b874824f918eb: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x96be_ed29_410a_0a07, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel eec5562df1b7c9e1: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0xe7ad_3e46_8fa5_a1d6, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel ea90eea5044117c0: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x2566_bef3_e1da_82b6, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel d0e64fcea6ae88d9: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x0fc9_bb54_b0e2_92ef, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel 6570ba42966e84b7: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 960, fnv: 0x3d4e_5448_2b6b_b8b2, from: 0x148, to: 0x14c, every_host: true, words: &[0xBE82_040C] }, // pixel 7c2226865d5fad00: s_mov_b64 s[2:3], s[12:13] (s_wqm_b64)
    Code { len: 1152, fnv: 0x7b9d_151f_7904_8144, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 2dc83683113c95b0: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x7b9d_151f_7904_8144, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 2dc83683113c95b0: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x04e1_640b_a3b1_ae7f, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 90a13582d5123d22: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x04e1_640b_a3b1_ae7f, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 90a13582d5123d22: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0xfd43_707f_02c4_1359, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 8aa447f69530f07d: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0xfd43_707f_02c4_1359, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 8aa447f69530f07d: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x824e_d5a0_9569_9a9a, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 5a1553ce0e9485c6: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x824e_d5a0_9569_9a9a, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 5a1553ce0e9485c6: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x76ff_59ec_574d_4b52, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 33fbcfdaf4b56d72: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x76ff_59ec_574d_4b52, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 33fbcfdaf4b56d72: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0xf476_5c4e_d083_642c, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 11ef2e7bc596738e: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0xf476_5c4e_d083_642c, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 11ef2e7bc596738e: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x6e77_79fe_129e_c561, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 06fedde8ed8adc20: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x6e77_79fe_129e_c561, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 06fedde8ed8adc20: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x82be_d5f5_666e_d963, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_040E] }, // pixel 6f3b5fdad5b2e13c: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 1152, fnv: 0x82be_d5f5_666e_d963, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_040E] }, // pixel 6f3b5fdad5b2e13c: s_mov_b64 s[2:3], s[14:15] (s_wqm_b64)
    Code { len: 24832, fnv: 0x16ff_9c24_c21a_4eed, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel e1d8daa6ccec1c50: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x16ff_9c24_c21a_4eed, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel e1d8daa6ccec1c50: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x8908_1671_f8d2_b353, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel ad44af615c79a60e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x8908_1671_f8d2_b353, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel ad44af615c79a60e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x0752_1a1f_28a4_67cd, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel addd640519009bb3: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x0752_1a1f_28a4_67cd, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel addd640519009bb3: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0xb645_5a40_922e_5843, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 8a52ff75b2ec1c4f: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xb645_5a40_922e_5843, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 8a52ff75b2ec1c4f: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xfae4_383c_9824_3c0f, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 222c81db7585babf: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xfae4_383c_9824_3c0f, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 222c81db7585babf: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0x41ec_9088_8702_7011, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel ee8a444586dfe30d: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0x41ec_9088_8702_7011, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel ee8a444586dfe30d: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0x2c52_7e22_5293_b616, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 29944038a139fdcd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0x2c52_7e22_5293_b616, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 29944038a139fdcd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xcb24_c1b8_14f2_9ca9, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 47aefb67800467e2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xcb24_c1b8_14f2_9ca9, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 47aefb67800467e2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xe3bb_39f5_a5d5_b4d4, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 3847458f4cebb0ba: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xe3bb_39f5_a5d5_b4d4, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 3847458f4cebb0ba: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 20224, fnv: 0x6d89_a7a8_f30c_cd53, from: 0xb0, to: 0xb4, every_host: true, words: &[0xBE82_0460] }, // pixel 6bebacb358d039f8: s_mov_b64 s[2:3], s[96:97] (s_wqm_b64)
    Code { len: 25536, fnv: 0x261b_0e00_7cdd_f662, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 26d0da44912092b7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25536, fnv: 0x261b_0e00_7cdd_f662, from: 0x394, to: 0x398, every_host: true, words: &[0xBE82_0440] }, // pixel 26d0da44912092b7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25536, fnv: 0x66bc_bef6_def1_5d11, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 08ba005e45c963d8: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25536, fnv: 0x66bc_bef6_def1_5d11, from: 0x394, to: 0x398, every_host: true, words: &[0xBE82_0440] }, // pixel 08ba005e45c963d8: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25536, fnv: 0xd78f_453a_46f6_2605, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 9d623e172337cf40: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25536, fnv: 0xd78f_453a_46f6_2605, from: 0x394, to: 0x398, every_host: true, words: &[0xBE82_0440] }, // pixel 9d623e172337cf40: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 20224, fnv: 0xfd1e_a81b_6a61_c127, from: 0xb0, to: 0xb4, every_host: true, words: &[0xBE82_0460] }, // pixel 3b561099a9a4b1f8: s_mov_b64 s[2:3], s[96:97] (s_wqm_b64)
    Code { len: 21632, fnv: 0x1a8d_65d4_145d_d006, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_0446] }, // pixel f443aa162c870355: s_mov_b64 s[2:3], s[70:71] (s_wqm_b64)
    Code { len: 20992, fnv: 0x2038_572e_4108_e87e, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_045E] }, // pixel e327e735b09c47fe: s_mov_b64 s[2:3], s[94:95] (s_wqm_b64)
    Code { len: 23424, fnv: 0x7c3b_16a0_bfce_0b50, from: 0xb0, to: 0xb4, every_host: true, words: &[0xBE82_0450] }, // pixel 34fb103734f7bd94: s_mov_b64 s[2:3], s[80:81] (s_wqm_b64)
    Code { len: 21056, fnv: 0x9cd5_a7a0_537c_4182, from: 0xb8, to: 0xbc, every_host: true, words: &[0xBE82_0460] }, // pixel 86fb0b9c0f0627b6: s_mov_b64 s[2:3], s[96:97] (s_wqm_b64)
    Code { len: 29632, fnv: 0x0af8_0d05_f583_057f, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 682102558ac13298: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 29632, fnv: 0x0af8_0d05_f583_057f, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0444] }, // pixel 682102558ac13298: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 29632, fnv: 0x338e_9b10_3177_cc42, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 8b99c2a32cec307d: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 29632, fnv: 0x338e_9b10_3177_cc42, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0444] }, // pixel 8b99c2a32cec307d: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 29632, fnv: 0x094f_4566_5e78_df57, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel d6948d4924026beb: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0x094f_4566_5e78_df57, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0440] }, // pixel d6948d4924026beb: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0x401e_6b0d_17c0_bf31, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 69f50ca1be990de2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0x401e_6b0d_17c0_bf31, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0440] }, // pixel 69f50ca1be990de2: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0x8329_d9c0_2f2e_0030, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel bbc7d43928eaf129: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0x8329_d9c0_2f2e_0030, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0440] }, // pixel bbc7d43928eaf129: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0xcc7e_3d9b_2199_d29b, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel ec1581ec4e66a16c: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 29632, fnv: 0xcc7e_3d9b_2199_d29b, from: 0x3bc, to: 0x3c0, every_host: true, words: &[0xBE82_0440] }, // pixel ec1581ec4e66a16c: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 30272, fnv: 0x78aa_f27c_d6bc_872f, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0436] }, // pixel 4b170b1a61b0b6a8: s_mov_b64 s[2:3], s[54:55] (s_wqm_b64)
    Code { len: 30272, fnv: 0x78aa_f27c_d6bc_872f, from: 0x3c4, to: 0x3c8, every_host: true, words: &[0xBE82_0436] }, // pixel 4b170b1a61b0b6a8: s_mov_b64 s[2:3], s[54:55] (s_wqm_b64)
    Code { len: 30272, fnv: 0xac37_aee5_e41d_5d9b, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0436] }, // pixel 8b2919d0de90f177: s_mov_b64 s[2:3], s[54:55] (s_wqm_b64)
    Code { len: 30272, fnv: 0xac37_aee5_e41d_5d9b, from: 0x3c4, to: 0x3c8, every_host: true, words: &[0xBE82_0436] }, // pixel 8b2919d0de90f177: s_mov_b64 s[2:3], s[54:55] (s_wqm_b64)
    Code { len: 25024, fnv: 0xf7d0_9d45_cb25_4f2d, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 8faa764a30faa4f5: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0xf7d0_9d45_cb25_4f2d, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel 8faa764a30faa4f5: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0xe526_ebda_1975_df76, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 1b06bc0d8c3da380: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0xe526_ebda_1975_df76, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel 1b06bc0d8c3da380: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 24832, fnv: 0x5c1f_0401_a04a_8652, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 8730bdb72d38dbe0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0x5c1f_0401_a04a_8652, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 8730bdb72d38dbe0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xa5c0_b3af_55fd_f5e5, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 00ae82eaf8b736cf: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24832, fnv: 0xa5c0_b3af_55fd_f5e5, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0440] }, // pixel 00ae82eaf8b736cf: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25024, fnv: 0x1916_db64_32e0_43b3, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 4f5126436096abc0: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0x1916_db64_32e0_43b3, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel 4f5126436096abc0: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0x5b21_fc6a_0ea7_0056, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0444] }, // pixel 4bd8c059e1821fb5: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25024, fnv: 0x5b21_fc6a_0ea7_0056, from: 0x38c, to: 0x390, every_host: true, words: &[0xBE82_0444] }, // pixel 4bd8c059e1821fb5: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 20224, fnv: 0xaad9_25e0_d96a_ad20, from: 0xb0, to: 0xb4, every_host: true, words: &[0xBE82_0460] }, // pixel 8fe51ad48d811dbd: s_mov_b64 s[2:3], s[96:97] (s_wqm_b64)
    Code { len: 25408, fnv: 0xcb99_41c9_6321_8387, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel 082f55d46612cf76: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25408, fnv: 0xcb99_41c9_6321_8387, from: 0x394, to: 0x398, every_host: true, words: &[0xBE82_0440] }, // pixel 082f55d46612cf76: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25408, fnv: 0xad54_4e06_0535_68d0, from: 0xcc, to: 0xd0, every_host: true, words: &[0xBE82_0440] }, // pixel edf432452796e024: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25408, fnv: 0xad54_4e06_0535_68d0, from: 0x394, to: 0x398, every_host: true, words: &[0xBE82_0440] }, // pixel edf432452796e024: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x1f4, to: 0x1f8, every_host: true, words: &[0xBE82_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x375c, to: 0x3760, every_host: true, words: &[0xBE84_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xf828_54f9_1a65_9da4, from: 0x3764, to: 0x3768, every_host: true, words: &[0xBE84_0440] }, // pixel c92995c83e2211be: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x1f4, to: 0x1f8, every_host: true, words: &[0xBE82_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x375c, to: 0x3760, every_host: true, words: &[0xBE84_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42496, fnv: 0xbd00_81c9_b345_4718, from: 0x3764, to: 0x3768, every_host: true, words: &[0xBE84_0440] }, // pixel 89c7d3b870eb1e0e: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x31fc, to: 0x3200, every_host: true, words: &[0xBE84_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0xf54b_864e_2692_7767, from: 0x3204, to: 0x3208, every_host: true, words: &[0xBE84_0444] }, // pixel 834b3db0649f0790: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x31fc, to: 0x3200, every_host: true, words: &[0xBE84_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41472, fnv: 0x88f5_7c77_c9f6_08aa, from: 0x3204, to: 0x3208, every_host: true, words: &[0xBE84_0444] }, // pixel 6531f7f99607e38a: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x1f4, to: 0x1f8, every_host: true, words: &[0xBE82_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x36bc, to: 0x36c0, every_host: true, words: &[0xBE84_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0x1999_c9da_48ad_3a40, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel edf38cf7ab847756: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x1f4, to: 0x1f8, every_host: true, words: &[0xBE82_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x36bc, to: 0x36c0, every_host: true, words: &[0xBE84_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 42368, fnv: 0xd2e3_e4fe_9df2_b8cc, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel 8553e7d134dbe3e3: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x3384, to: 0x3388, every_host: true, words: &[0xBE84_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0x7a03_e851_3acf_cc3f, from: 0x338c, to: 0x3390, every_host: true, words: &[0xBE84_0444] }, // pixel 5331a1596548bb91: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x3384, to: 0x3388, every_host: true, words: &[0xBE84_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41856, fnv: 0xeeff_094a_2e1a_da18, from: 0x338c, to: 0x3390, every_host: true, words: &[0xBE84_0444] }, // pixel 9797d86521bf6aad: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x321c, to: 0x3220, every_host: true, words: &[0xBE84_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0x2446_bb73_2313_5888, from: 0x3224, to: 0x3228, every_host: true, words: &[0xBE84_0444] }, // pixel 8c08b71b23c7f0e9: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x321c, to: 0x3220, every_host: true, words: &[0xBE84_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41536, fnv: 0xb191_8e0a_f19f_c602, from: 0x3224, to: 0x3228, every_host: true, words: &[0xBE84_0444] }, // pixel 1fc502a00dec2240: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x3834, to: 0x3838, every_host: true, words: &[0xBE84_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0xda5e_201f_8533_afb0, from: 0x383c, to: 0x3840, every_host: true, words: &[0xBE84_0440] }, // pixel 48d7fe092cf5e609: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x1f0, to: 0x1f4, every_host: true, words: &[0xBE82_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x1f8, to: 0x1fc, every_host: true, words: &[0xBE82_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x2f8, to: 0x2fc, every_host: true, words: &[0xBE82_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x300, to: 0x304, every_host: true, words: &[0xBE82_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x3834, to: 0x3838, every_host: true, words: &[0xBE84_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 41728, fnv: 0x5e94_bfcb_b402_55cc, from: 0x383c, to: 0x3840, every_host: true, words: &[0xBE84_0440] }, // pixel 3deeadbe0a44f2bd: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 43776, fnv: 0x0c80_af44_258f_d48c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043E] }, // pixel e0ffa80c59600c4d: s_mov_b64 s[2:3], s[62:63] (s_wqm_b64)
    Code { len: 43776, fnv: 0x4bb2_b643_9058_b9ff, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043E] }, // pixel a1b8ae7a39d8b588: s_mov_b64 s[2:3], s[62:63] (s_wqm_b64)
    Code { len: 44032, fnv: 0xe2c3_6705_d37e_c70d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel a14a6c07c17462b5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44032, fnv: 0x87fb_1dcc_5c67_1c2b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel f3e4eb4e4d9437bc: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 40000, fnv: 0x50c4_3779_db27_9408, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 668d81f26419547a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 40000, fnv: 0xedf1_6df3_7088_1263, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 5b1c5e9c7d8f168a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43200, fnv: 0x9071_1f9d_974f_dfa6, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 3d9cf80735b37273: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 43200, fnv: 0x5ec6_1329_3ac5_43f9, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 76a56d136ad33500: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 39680, fnv: 0xab91_13bc_e61b_9001, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel ec5a5f7657091cbd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39680, fnv: 0xa60c_f1b8_a9aa_ae55, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel ea06069fde0ebe0d: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42048, fnv: 0x100d_8bc8_665b_9c90, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ebcde84330df5ae6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42048, fnv: 0x093c_8239_cc7a_991b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel bc9dbcc2e004abf7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0x4778_0c95_1514_3ee1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel b79ae8df50319905: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0xc3a0_9bbc_563d_d8f5, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 728f3ef0b20f3483: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 41408, fnv: 0xb96a_b51e_ec9f_b965, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ebc12a44dcf66b31: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 41408, fnv: 0xf849_c213_4a76_fb06, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel a0bc3079eba85ed6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 43904, fnv: 0xd177_3dc2_4ce3_ac66, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 491c45d48f6c8fce: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 43904, fnv: 0x9679_75c9_d1f6_e498, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel aa77128b4bde3abe: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 43200, fnv: 0xaf4d_cb74_1336_17ba, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel bf3f38af0adc3f08: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 43200, fnv: 0x6273_83aa_da79_8cd9, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 15cf7067e0e2a366: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 39616, fnv: 0x904b_3dba_bfdc_b509, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 9106f1160feaa263: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0xfd8e_f085_bebc_9076, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 2991af74db5fae17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42048, fnv: 0x59d7_bcd0_68f3_3a54, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 5b5156d2dee5469e: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42048, fnv: 0x0c28_edd9_0f27_8610, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel bd5fa0f757019a3f: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42048, fnv: 0xfd64_4c3d_4b5c_3b49, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 29b0d4e3a8e8d82e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42048, fnv: 0x062a_770e_f282_0362, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel c8f8ce881fc1f05e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 40000, fnv: 0xee25_7356_1dc4_b526, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 8d6ff2273aba5957: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 40000, fnv: 0x5e0e_f81c_2a02_0161, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 04aece2509f0e3ea: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 37888, fnv: 0xbc32_5c73_185d_f57a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 4cee61d056a16dfb: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 37888, fnv: 0x892c_227a_8007_36dd, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel e94ab59fe89082db: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 37696, fnv: 0x4b2b_0978_0a48_bd2b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel bc36eb17999f77eb: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 37696, fnv: 0xd255_0f7d_3cea_ed3b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0442] }, // pixel 28a95e688d8be8cd: s_mov_b64 s[2:3], s[66:67] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x37cc, to: 0x37d0, every_host: true, words: &[0xBE84_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0xd2bc_9f61_9a7b_a27a, from: 0x37d4, to: 0x37d8, every_host: true, words: &[0xBE84_0440] }, // pixel f9e9c02768cf99f4: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x37cc, to: 0x37d0, every_host: true, words: &[0xBE84_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44544, fnv: 0x3e4a_b454_2d4e_ad4c, from: 0x37d4, to: 0x37d8, every_host: true, words: &[0xBE84_0440] }, // pixel e7bdd8b081286a92: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x3374, to: 0x3378, every_host: true, words: &[0xBE84_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0x53f7_79ae_998b_7f72, from: 0x337c, to: 0x3380, every_host: true, words: &[0xBE84_0444] }, // pixel 71ca097f3ae8c734: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x3374, to: 0x3378, every_host: true, words: &[0xBE84_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb6d1_90b6_e446_6bba, from: 0x337c, to: 0x3380, every_host: true, words: &[0xBE84_0444] }, // pixel d702b57adeb57896: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x370c, to: 0x3710, every_host: true, words: &[0xBE84_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x37b0_7c9b_efcc_c21b, from: 0x3714, to: 0x3718, every_host: true, words: &[0xBE84_0440] }, // pixel 9d70ff199baf071a: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x370c, to: 0x3710, every_host: true, words: &[0xBE84_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xd56c_b1d4_9847_da78, from: 0x3714, to: 0x3718, every_host: true, words: &[0xBE84_0440] }, // pixel 31413ee1b52276f6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x35c4, to: 0x35c8, every_host: true, words: &[0xBE84_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xd0f4_eeb3_cf2a_18b5, from: 0x35cc, to: 0x35d0, every_host: true, words: &[0xBE84_0440] }, // pixel 31d101adb46262b6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x35c4, to: 0x35c8, every_host: true, words: &[0xBE84_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44224, fnv: 0xbf62_e6ce_af28_0e86, from: 0x35cc, to: 0x35d0, every_host: true, words: &[0xBE84_0440] }, // pixel 73644c6a0b7b5b35: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x355c, to: 0x3560, every_host: true, words: &[0xBE84_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x5248_7da4_156e_c1fc, from: 0x3564, to: 0x3568, every_host: true, words: &[0xBE84_0444] }, // pixel 2d5414b2e86a465e: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x355c, to: 0x3560, every_host: true, words: &[0xBE84_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 44352, fnv: 0x3c41_e9c4_c823_e568, from: 0x3564, to: 0x3568, every_host: true, words: &[0xBE84_0444] }, // pixel 7978fc1bf5d076af: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x3894, to: 0x3898, every_host: true, words: &[0xBE84_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0x8a4c_16d0_c3cb_3469, from: 0x389c, to: 0x38a0, every_host: true, words: &[0xBE84_0440] }, // pixel bfb49f898e08c0fe: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x1fc, to: 0x200, every_host: true, words: &[0xBE82_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x308, to: 0x30c, every_host: true, words: &[0xBE82_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x310, to: 0x314, every_host: true, words: &[0xBE82_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x3894, to: 0x3898, every_host: true, words: &[0xBE84_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 43840, fnv: 0xf071_5411_98e6_a049, from: 0x389c, to: 0x38a0, every_host: true, words: &[0xBE84_0440] }, // pixel 1dfc731666f925ff: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xb732_1895_e6d1_5c56, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 566d495fd1b1fbd6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xb732_1895_e6d1_5c56, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 566d495fd1b1fbd6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xb732_1895_e6d1_5c56, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 566d495fd1b1fbd6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xb732_1895_e6d1_5c56, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel 566d495fd1b1fbd6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xb732_1895_e6d1_5c56, from: 0x36cc, to: 0x36d0, every_host: true, words: &[0xBE84_0440] }, // pixel 566d495fd1b1fbd6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x96ea_a28f_4ae9_5b08, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 77acecce8ef23f38: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x96ea_a28f_4ae9_5b08, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 77acecce8ef23f38: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x96ea_a28f_4ae9_5b08, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 77acecce8ef23f38: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x96ea_a28f_4ae9_5b08, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel 77acecce8ef23f38: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x96ea_a28f_4ae9_5b08, from: 0x36cc, to: 0x36d0, every_host: true, words: &[0xBE84_0440] }, // pixel 77acecce8ef23f38: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x6d5a_8503_f7b5_7a0f, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 861de1aa54f3ef1f: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x6d5a_8503_f7b5_7a0f, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 861de1aa54f3ef1f: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x6d5a_8503_f7b5_7a0f, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 861de1aa54f3ef1f: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x6d5a_8503_f7b5_7a0f, from: 0x36ac, to: 0x36b0, every_host: true, words: &[0xBE84_0440] }, // pixel 861de1aa54f3ef1f: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x6d5a_8503_f7b5_7a0f, from: 0x36b4, to: 0x36b8, every_host: true, words: &[0xBE84_0440] }, // pixel 861de1aa54f3ef1f: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2446_0d7e_118c_460e, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel dd65531b36a161f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2446_0d7e_118c_460e, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel dd65531b36a161f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2446_0d7e_118c_460e, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel dd65531b36a161f6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2446_0d7e_118c_460e, from: 0x36ac, to: 0x36b0, every_host: true, words: &[0xBE84_0440] }, // pixel dd65531b36a161f6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2446_0d7e_118c_460e, from: 0x36b4, to: 0x36b8, every_host: true, words: &[0xBE84_0440] }, // pixel dd65531b36a161f6: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xc637_ed0f_e24a_d399, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 89d5a095bc21a6dd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xc637_ed0f_e24a_d399, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 89d5a095bc21a6dd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xc637_ed0f_e24a_d399, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 89d5a095bc21a6dd: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xc637_ed0f_e24a_d399, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel 89d5a095bc21a6dd: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xc637_ed0f_e24a_d399, from: 0x36cc, to: 0x36d0, every_host: true, words: &[0xBE84_0440] }, // pixel 89d5a095bc21a6dd: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x5a80_6ed5_dcd1_7563, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 0fb70027d60e9264: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x5a80_6ed5_dcd1_7563, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 0fb70027d60e9264: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x5a80_6ed5_dcd1_7563, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 0fb70027d60e9264: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x5a80_6ed5_dcd1_7563, from: 0x36c4, to: 0x36c8, every_host: true, words: &[0xBE84_0440] }, // pixel 0fb70027d60e9264: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0x5a80_6ed5_dcd1_7563, from: 0x36cc, to: 0x36d0, every_host: true, words: &[0xBE84_0440] }, // pixel 0fb70027d60e9264: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xb2bc_8c5f_3649_8c66, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 6ef1721f1fd72de9: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xb2bc_8c5f_3649_8c66, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 6ef1721f1fd72de9: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xb2bc_8c5f_3649_8c66, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 6ef1721f1fd72de9: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xb2bc_8c5f_3649_8c66, from: 0x35ec, to: 0x35f0, every_host: true, words: &[0xBE84_0440] }, // pixel 6ef1721f1fd72de9: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xb2bc_8c5f_3649_8c66, from: 0x35f4, to: 0x35f8, every_host: true, words: &[0xBE84_0440] }, // pixel 6ef1721f1fd72de9: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xab28_9a17_c679_d6db, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel b17e42cd89cd4338: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xab28_9a17_c679_d6db, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel b17e42cd89cd4338: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xab28_9a17_c679_d6db, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel b17e42cd89cd4338: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xab28_9a17_c679_d6db, from: 0x35ec, to: 0x35f0, every_host: true, words: &[0xBE84_0440] }, // pixel b17e42cd89cd4338: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0xab28_9a17_c679_d6db, from: 0x35f4, to: 0x35f8, every_host: true, words: &[0xBE84_0440] }, // pixel b17e42cd89cd4338: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x25ab_4b3f_0bfd_b787, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 2cdd76afd095fb69: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x25ab_4b3f_0bfd_b787, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 2cdd76afd095fb69: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x25ab_4b3f_0bfd_b787, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 2cdd76afd095fb69: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x25ab_4b3f_0bfd_b787, from: 0x35ec, to: 0x35f0, every_host: true, words: &[0xBE84_0440] }, // pixel 2cdd76afd095fb69: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x25ab_4b3f_0bfd_b787, from: 0x35f4, to: 0x35f8, every_host: true, words: &[0xBE84_0440] }, // pixel 2cdd76afd095fb69: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x0b18_9472_f3a4_830d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 486ca86e9f1054dc: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x0b18_9472_f3a4_830d, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 486ca86e9f1054dc: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x0b18_9472_f3a4_830d, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 486ca86e9f1054dc: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x0b18_9472_f3a4_830d, from: 0x35ec, to: 0x35f0, every_host: true, words: &[0xBE84_0440] }, // pixel 486ca86e9f1054dc: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 47232, fnv: 0x0b18_9472_f3a4_830d, from: 0x35f4, to: 0x35f8, every_host: true, words: &[0xBE84_0440] }, // pixel 486ca86e9f1054dc: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0xfc7c_f6f3_fb5a_1821, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 5185d533387b5eb8: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0xfc7c_f6f3_fb5a_1821, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 5185d533387b5eb8: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0xfc7c_f6f3_fb5a_1821, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 5185d533387b5eb8: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0xfc7c_f6f3_fb5a_1821, from: 0x3914, to: 0x3918, every_host: true, words: &[0xBE84_0440] }, // pixel 5185d533387b5eb8: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0xfc7c_f6f3_fb5a_1821, from: 0x391c, to: 0x3920, every_host: true, words: &[0xBE84_0440] }, // pixel 5185d533387b5eb8: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0x4416_fae8_af6e_ca9f, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 9e8ae57e64f04da7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0x4416_fae8_af6e_ca9f, from: 0x2f4, to: 0x2f8, every_host: true, words: &[0xBE82_0440] }, // pixel 9e8ae57e64f04da7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0x4416_fae8_af6e_ca9f, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 9e8ae57e64f04da7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0x4416_fae8_af6e_ca9f, from: 0x3914, to: 0x3918, every_host: true, words: &[0xBE84_0440] }, // pixel 9e8ae57e64f04da7: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 46720, fnv: 0x4416_fae8_af6e_ca9f, from: 0x391c, to: 0x3920, every_host: true, words: &[0xBE84_0440] }, // pixel 9e8ae57e64f04da7: s_mov_b64 s[4:5], s[64:65] (s_wqm_b64)
    Code { len: 44672, fnv: 0xc2ee_f075_24ee_bd6a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 074cfe1535af1f87: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 44672, fnv: 0x7aa2_c15e_0751_16c0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel dd8a9bf9d238fb49: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 43648, fnv: 0xce74_6f99_1513_39a6, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 530464740e47e73c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 43648, fnv: 0xb86f_f4d8_9371_1d17, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel e236822c61ba1a3d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0x963e_6ba1_f5fc_e75a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 84506245b2f66839: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39616, fnv: 0x54a6_aa7a_986f_fac0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel b124f8301a8cb093: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0xdaac_9098_fd24_3c3b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel c292727f72c6dbb3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44352, fnv: 0x278f_7a21_be26_9e37, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 5a465e2c0bcd36e1: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39744, fnv: 0x205c_6452_32fb_5093, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 5bfa07a0465dad14: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39744, fnv: 0x4f41_7685_537b_ecaf, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 3e99e1fd7d90b0ec: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42432, fnv: 0x0263_84a1_58b4_b492, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 2116f6c5214c354d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0x4635_2082_9f0a_3ffb, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel adea833bcd59334a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0xc7e7_5ba4_67e6_fe85, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 3c4ce27bbb0b0d29: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0x62e2_8b5f_4781_3620, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 4758b8df55f89852: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0x2c85_f96b_5e09_97f5, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel dc6f957e090f33ca: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0xe81c_598a_429f_0f06, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 856fc65db6461eed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 44672, fnv: 0xd092_8870_5ffa_02ac, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 7ab6902e0f67e0bf: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44672, fnv: 0xc4f2_9d4c_e94a_9ad2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel d16575a282d7a5a0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44160, fnv: 0x802a_128a_ec5a_e698, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel aa1c43289a2c22c3: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 44160, fnv: 0x919c_ff14_b1e7_c1d0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel fa2e4cf6e6e4887e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39680, fnv: 0x9f7b_01ab_bdf3_a89f, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 119f82a2ea2f2aff: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39680, fnv: 0xe508_4d39_d391_ab1e, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 4fb9e382a3ccef30: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42432, fnv: 0xf200_04eb_ae4b_f7f2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ba8cf533a9cac92d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0x43b2_e108_ad8f_2633, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 7e19e292838c9db0: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0x31df_b75c_17ff_851b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 14c2775d4e3a7697: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42432, fnv: 0xeee7_474a_cb89_a47b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 708e4c22204edee9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 39616, fnv: 0xeded_93eb_cf8e_de36, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 2fbd272f89c1ec61: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 39616, fnv: 0x7767_dfea_97c8_1630, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 3edeaa10aabf4b80: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 37632, fnv: 0xe420_3a3a_eeb0_24b6, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 9aa2377dfc60afb2: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 37632, fnv: 0x8c8e_5315_e72b_0bbd, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 5c30a59bf97659e6: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 37824, fnv: 0x37a5_2147_ba88_b4dd, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel a4904caeff32126c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 37824, fnv: 0x23fc_8f96_2074_3de1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 03694f8fe1f0f7f3: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdf7c_7329_2050_d0cf, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel c00b3c60528a10cb: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdf7c_7329_2050_d0cf, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel c00b3c60528a10cb: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdf7c_7329_2050_d0cf, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel c00b3c60528a10cb: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdf7c_7329_2050_d0cf, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel c00b3c60528a10cb: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdf7c_7329_2050_d0cf, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel c00b3c60528a10cb: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xcc6e_5949_bb4a_2dc3, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel 6a4f8d02a173232f: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xcc6e_5949_bb4a_2dc3, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel 6a4f8d02a173232f: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xcc6e_5949_bb4a_2dc3, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel 6a4f8d02a173232f: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xcc6e_5949_bb4a_2dc3, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel 6a4f8d02a173232f: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xcc6e_5949_bb4a_2dc3, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel 6a4f8d02a173232f: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xc09d_8f72_51d5_c0e1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel cdb36e2788eff74e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xc09d_8f72_51d5_c0e1, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel cdb36e2788eff74e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xc09d_8f72_51d5_c0e1, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel cdb36e2788eff74e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xc09d_8f72_51d5_c0e1, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel cdb36e2788eff74e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xc09d_8f72_51d5_c0e1, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel cdb36e2788eff74e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x48b6_4575_fbe4_55e2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel 1b4a634f8d04ab1e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x48b6_4575_fbe4_55e2, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel 1b4a634f8d04ab1e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x48b6_4575_fbe4_55e2, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel 1b4a634f8d04ab1e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x48b6_4575_fbe4_55e2, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel 1b4a634f8d04ab1e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x48b6_4575_fbe4_55e2, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel 1b4a634f8d04ab1e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10752, fnv: 0x7013_30fc_b6c3_5e35, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0454] }, // pixel 8c46c4908df280bf: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x7013_30fc_b6c3_5e35, from: 0x27c, to: 0x280, every_host: true, words: &[0xBE82_0454] }, // pixel 8c46c4908df280bf: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x7013_30fc_b6c3_5e35, from: 0x284, to: 0x288, every_host: true, words: &[0xBE82_0454] }, // pixel 8c46c4908df280bf: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x7013_30fc_b6c3_5e35, from: 0x12b0, to: 0x12b4, every_host: true, words: &[0xBE82_0454] }, // pixel 8c46c4908df280bf: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x7013_30fc_b6c3_5e35, from: 0x12b8, to: 0x12bc, every_host: true, words: &[0xBE82_0454] }, // pixel 8c46c4908df280bf: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x3f53_9040_35f2_4e1a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0454] }, // pixel 1c822f64be34bb0f: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x3f53_9040_35f2_4e1a, from: 0x27c, to: 0x280, every_host: true, words: &[0xBE82_0454] }, // pixel 1c822f64be34bb0f: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x3f53_9040_35f2_4e1a, from: 0x284, to: 0x288, every_host: true, words: &[0xBE82_0454] }, // pixel 1c822f64be34bb0f: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x3f53_9040_35f2_4e1a, from: 0x12b0, to: 0x12b4, every_host: true, words: &[0xBE82_0454] }, // pixel 1c822f64be34bb0f: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10752, fnv: 0x3f53_9040_35f2_4e1a, from: 0x12b8, to: 0x12bc, every_host: true, words: &[0xBE82_0454] }, // pixel 1c822f64be34bb0f: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 17472, fnv: 0xd019_eccb_58f2_621e, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0458] }, // pixel 578e2ba641dbe64e: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17472, fnv: 0xd019_eccb_58f2_621e, from: 0x3dc, to: 0x3e0, every_host: true, words: &[0xBE82_0458] }, // pixel 578e2ba641dbe64e: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17472, fnv: 0xd019_eccb_58f2_621e, from: 0x3e4, to: 0x3e8, every_host: true, words: &[0xBE82_0458] }, // pixel 578e2ba641dbe64e: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17472, fnv: 0xd019_eccb_58f2_621e, from: 0x2884, to: 0x2888, every_host: true, words: &[0xBE9C_0458] }, // pixel 578e2ba641dbe64e: s_mov_b64 s[28:29], s[88:89] (s_wqm_b64)
    Code { len: 17216, fnv: 0x4ac9_182f_09df_1708, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0458] }, // pixel 74c5a246600728b9: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17216, fnv: 0x4ac9_182f_09df_1708, from: 0x3dc, to: 0x3e0, every_host: true, words: &[0xBE82_0458] }, // pixel 74c5a246600728b9: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17216, fnv: 0x4ac9_182f_09df_1708, from: 0x3e4, to: 0x3e8, every_host: true, words: &[0xBE82_0458] }, // pixel 74c5a246600728b9: s_mov_b64 s[2:3], s[88:89] (s_wqm_b64)
    Code { len: 17216, fnv: 0x4ac9_182f_09df_1708, from: 0x274c, to: 0x2750, every_host: true, words: &[0xBE9C_0458] }, // pixel 74c5a246600728b9: s_mov_b64 s[28:29], s[88:89] (s_wqm_b64)
    Code { len: 10880, fnv: 0x3646_64a6_b968_31e3, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel fd2b0bf0c0629d3e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x3646_64a6_b968_31e3, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel fd2b0bf0c0629d3e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x3646_64a6_b968_31e3, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel fd2b0bf0c0629d3e: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x3646_64a6_b968_31e3, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel fd2b0bf0c0629d3e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x3646_64a6_b968_31e3, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel fd2b0bf0c0629d3e: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdc99_c54a_9a5d_7e63, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel 6b243b1af419b934: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdc99_c54a_9a5d_7e63, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel 6b243b1af419b934: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdc99_c54a_9a5d_7e63, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel 6b243b1af419b934: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdc99_c54a_9a5d_7e63, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel 6b243b1af419b934: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0xdc99_c54a_9a5d_7e63, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel 6b243b1af419b934: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x0ccc_9939_e682_eb94, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel 973bdfa084c8169a: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x0ccc_9939_e682_eb94, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel 973bdfa084c8169a: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x0ccc_9939_e682_eb94, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel 973bdfa084c8169a: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x0ccc_9939_e682_eb94, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel 973bdfa084c8169a: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x0ccc_9939_e682_eb94, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel 973bdfa084c8169a: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x7e90_f0cc_dbcc_939b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_044C] }, // pixel 934a03f6b113dcb5: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x7e90_f0cc_dbcc_939b, from: 0x290, to: 0x294, every_host: true, words: &[0xBE8E_044C] }, // pixel 934a03f6b113dcb5: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x7e90_f0cc_dbcc_939b, from: 0x298, to: 0x29c, every_host: true, words: &[0xBE8E_044C] }, // pixel 934a03f6b113dcb5: s_mov_b64 s[14:15], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x7e90_f0cc_dbcc_939b, from: 0x12a0, to: 0x12a4, every_host: true, words: &[0xBE82_044C] }, // pixel 934a03f6b113dcb5: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10880, fnv: 0x7e90_f0cc_dbcc_939b, from: 0x12a8, to: 0x12ac, every_host: true, words: &[0xBE82_044C] }, // pixel 934a03f6b113dcb5: s_mov_b64 s[2:3], s[76:77] (s_wqm_b64)
    Code { len: 10816, fnv: 0xd3df_53e1_e682_9278, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0454] }, // pixel 33e795faa23831a8: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0xd3df_53e1_e682_9278, from: 0x27c, to: 0x280, every_host: true, words: &[0xBE82_0454] }, // pixel 33e795faa23831a8: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0xd3df_53e1_e682_9278, from: 0x284, to: 0x288, every_host: true, words: &[0xBE82_0454] }, // pixel 33e795faa23831a8: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0xd3df_53e1_e682_9278, from: 0x12b0, to: 0x12b4, every_host: true, words: &[0xBE82_0454] }, // pixel 33e795faa23831a8: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0xd3df_53e1_e682_9278, from: 0x12b8, to: 0x12bc, every_host: true, words: &[0xBE82_0454] }, // pixel 33e795faa23831a8: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0x9555_9c00_28c4_d1d0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0454] }, // pixel c089d19ab0dfbb22: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0x9555_9c00_28c4_d1d0, from: 0x27c, to: 0x280, every_host: true, words: &[0xBE82_0454] }, // pixel c089d19ab0dfbb22: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0x9555_9c00_28c4_d1d0, from: 0x284, to: 0x288, every_host: true, words: &[0xBE82_0454] }, // pixel c089d19ab0dfbb22: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0x9555_9c00_28c4_d1d0, from: 0x12b0, to: 0x12b4, every_host: true, words: &[0xBE82_0454] }, // pixel c089d19ab0dfbb22: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 10816, fnv: 0x9555_9c00_28c4_d1d0, from: 0x12b8, to: 0x12bc, every_host: true, words: &[0xBE82_0454] }, // pixel c089d19ab0dfbb22: s_mov_b64 s[2:3], s[84:85] (s_wqm_b64)
    Code { len: 13504, fnv: 0x2587_e665_06c8_4b82, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0448] }, // pixel 82934430ec54fceb: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x2587_e665_06c8_4b82, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_0448] }, // pixel 82934430ec54fceb: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x2587_e665_06c8_4b82, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_0448] }, // pixel 82934430ec54fceb: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x2587_e665_06c8_4b82, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_0448] }, // pixel 82934430ec54fceb: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x2587_e665_06c8_4b82, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_0448] }, // pixel 82934430ec54fceb: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x23da_5226_0a25_fd0c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0448] }, // pixel 3f1cf913785b15f6: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x23da_5226_0a25_fd0c, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_0448] }, // pixel 3f1cf913785b15f6: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x23da_5226_0a25_fd0c, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_0448] }, // pixel 3f1cf913785b15f6: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x23da_5226_0a25_fd0c, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_0448] }, // pixel 3f1cf913785b15f6: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13504, fnv: 0x23da_5226_0a25_fd0c, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_0448] }, // pixel 3f1cf913785b15f6: s_mov_b64 s[2:3], s[72:73] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3674_e532_9cb2_5fce, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 7e1d96ebdbe6606c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3674_e532_9cb2_5fce, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 7e1d96ebdbe6606c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3674_e532_9cb2_5fce, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 7e1d96ebdbe6606c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3674_e532_9cb2_5fce, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 7e1d96ebdbe6606c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3674_e532_9cb2_5fce, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 7e1d96ebdbe6606c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x85da_e0c6_5bf4_2480, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 03d91919bb1f5bed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x85da_e0c6_5bf4_2480, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 03d91919bb1f5bed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x85da_e0c6_5bf4_2480, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 03d91919bb1f5bed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x85da_e0c6_5bf4_2480, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 03d91919bb1f5bed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x85da_e0c6_5bf4_2480, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 03d91919bb1f5bed: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0x9779_c761_c316_ea8a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 0c2b827e4eb74e80: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0x9779_c761_c316_ea8a, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 0c2b827e4eb74e80: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0x9779_c761_c316_ea8a, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 0c2b827e4eb74e80: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0x9779_c761_c316_ea8a, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 0c2b827e4eb74e80: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0x9779_c761_c316_ea8a, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 0c2b827e4eb74e80: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0xc4fc_9177_af54_a4f7, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 1305661dac0a2d3b: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0xc4fc_9177_af54_a4f7, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 1305661dac0a2d3b: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0xc4fc_9177_af54_a4f7, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 1305661dac0a2d3b: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0xc4fc_9177_af54_a4f7, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 1305661dac0a2d3b: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13504, fnv: 0xc4fc_9177_af54_a4f7, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 1305661dac0a2d3b: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xbc50_8b28_6291_6755, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 096807b2aa9cf877: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xbc50_8b28_6291_6755, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 096807b2aa9cf877: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xbc50_8b28_6291_6755, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 096807b2aa9cf877: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xbc50_8b28_6291_6755, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 096807b2aa9cf877: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xbc50_8b28_6291_6755, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 096807b2aa9cf877: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xc0e7_c268_6457_4e65, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 38e119267baa5fd9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xc0e7_c268_6457_4e65, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel 38e119267baa5fd9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xc0e7_c268_6457_4e65, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel 38e119267baa5fd9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xc0e7_c268_6457_4e65, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel 38e119267baa5fd9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0xc0e7_c268_6457_4e65, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel 38e119267baa5fd9: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3a3c_7178_5ff8_9f08, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel cba5edaae35b60d5: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3a3c_7178_5ff8_9f08, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel cba5edaae35b60d5: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3a3c_7178_5ff8_9f08, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel cba5edaae35b60d5: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3a3c_7178_5ff8_9f08, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel cba5edaae35b60d5: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x3a3c_7178_5ff8_9f08, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel cba5edaae35b60d5: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x26ef_1889_7281_d550, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ffd6aeff83db8033: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x26ef_1889_7281_d550, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel ffd6aeff83db8033: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x26ef_1889_7281_d550, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel ffd6aeff83db8033: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x26ef_1889_7281_d550, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel ffd6aeff83db8033: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x26ef_1889_7281_d550, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel ffd6aeff83db8033: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x4574_40da_3766_3180, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel cd2eb706fc62f987: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x4574_40da_3766_3180, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel cd2eb706fc62f987: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x4574_40da_3766_3180, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel cd2eb706fc62f987: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x4574_40da_3766_3180, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel cd2eb706fc62f987: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x4574_40da_3766_3180, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel cd2eb706fc62f987: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x88fd_a2c3_9446_6b3c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel fef8b47d9b838325: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x88fd_a2c3_9446_6b3c, from: 0x2c4, to: 0x2c8, every_host: true, words: &[0xBE82_043C] }, // pixel fef8b47d9b838325: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x88fd_a2c3_9446_6b3c, from: 0x2cc, to: 0x2d0, every_host: true, words: &[0xBE82_043C] }, // pixel fef8b47d9b838325: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x88fd_a2c3_9446_6b3c, from: 0x12f0, to: 0x12f4, every_host: true, words: &[0xBE82_043C] }, // pixel fef8b47d9b838325: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13568, fnv: 0x88fd_a2c3_9446_6b3c, from: 0x12f8, to: 0x12fc, every_host: true, words: &[0xBE82_043C] }, // pixel fef8b47d9b838325: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 22016, fnv: 0x598a_1550_a398_571b, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 472bbf599d4d59f7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22016, fnv: 0x598a_1550_a398_571b, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 472bbf599d4d59f7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22016, fnv: 0x598a_1550_a398_571b, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 472bbf599d4d59f7: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22016, fnv: 0xd105_5ece_ce38_5c38, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 2c89a0266ba42781: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22016, fnv: 0xd105_5ece_ce38_5c38, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 2c89a0266ba42781: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22016, fnv: 0xd105_5ece_ce38_5c38, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 2c89a0266ba42781: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0x681f_3e44_dfe4_043f, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 01a5cee320e55f84: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0x681f_3e44_dfe4_043f, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 01a5cee320e55f84: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0x681f_3e44_dfe4_043f, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 01a5cee320e55f84: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xbef4_7220_b72a_613e, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 56f35bb611966cb0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xbef4_7220_b72a_613e, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 56f35bb611966cb0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xbef4_7220_b72a_613e, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 56f35bb611966cb0: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x7219_4dda_5407_124c, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel e52c9e3006d730d5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x7219_4dda_5407_124c, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel e52c9e3006d730d5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x7219_4dda_5407_124c, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel e52c9e3006d730d5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x94ee_a94c_99f6_1e99, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 615c729107616dce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x94ee_a94c_99f6_1e99, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 615c729107616dce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 22144, fnv: 0x94ee_a94c_99f6_1e99, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 615c729107616dce: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 23104, fnv: 0xe67e_c807_6f65_0392, from: 0x36c, to: 0x370, every_host: true, words: &[0xBE82_041A] }, // pixel 65280f667ce64624: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 23104, fnv: 0xe67e_c807_6f65_0392, from: 0x374, to: 0x378, every_host: true, words: &[0xBE82_041A] }, // pixel 65280f667ce64624: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 23104, fnv: 0xe67e_c807_6f65_0392, from: 0x3e0, to: 0x3e4, every_host: true, words: &[0xBE82_041A] }, // pixel 65280f667ce64624: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 23680, fnv: 0x0130_1163_08b2_b875, from: 0x36c, to: 0x370, every_host: true, words: &[0xBE82_041A] }, // pixel 59d04dfeb06ddcde: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 23680, fnv: 0x0130_1163_08b2_b875, from: 0x374, to: 0x378, every_host: true, words: &[0xBE82_041A] }, // pixel 59d04dfeb06ddcde: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 23680, fnv: 0x0130_1163_08b2_b875, from: 0x3e0, to: 0x3e4, every_host: true, words: &[0xBE82_041A] }, // pixel 59d04dfeb06ddcde: s_mov_b64 s[2:3], s[26:27] (s_wqm_b64)
    Code { len: 21376, fnv: 0xeab4_1c59_0e3a_33f5, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0444] }, // pixel d5ac07c00db5790d: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21376, fnv: 0xeab4_1c59_0e3a_33f5, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0444] }, // pixel d5ac07c00db5790d: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21376, fnv: 0xeab4_1c59_0e3a_33f5, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0444] }, // pixel d5ac07c00db5790d: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21376, fnv: 0xec05_ee4f_0dd5_ff64, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0444] }, // pixel 97175c2c1a214a2f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21376, fnv: 0xec05_ee4f_0dd5_ff64, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0444] }, // pixel 97175c2c1a214a2f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21376, fnv: 0xec05_ee4f_0dd5_ff64, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0444] }, // pixel 97175c2c1a214a2f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 21440, fnv: 0xd342_4465_8238_de89, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 5d47c937abd6ae1e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xd342_4465_8238_de89, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 5d47c937abd6ae1e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xd342_4465_8238_de89, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 5d47c937abd6ae1e: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xafda_0d8f_e66c_4281, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 44b474fa09978757: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xafda_0d8f_e66c_4281, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 44b474fa09978757: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21440, fnv: 0xafda_0d8f_e66c_4281, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 44b474fa09978757: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x1fb2_68bb_4b42_b191, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 6bdccb5f4be43275: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x1fb2_68bb_4b42_b191, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 6bdccb5f4be43275: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x1fb2_68bb_4b42_b191, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 6bdccb5f4be43275: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x679c_ab8d_0cde_4483, from: 0x234, to: 0x238, every_host: true, words: &[0xBE82_0440] }, // pixel 564ae734b38b6c61: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x679c_ab8d_0cde_4483, from: 0x23c, to: 0x240, every_host: true, words: &[0xBE82_0440] }, // pixel 564ae734b38b6c61: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 21248, fnv: 0x679c_ab8d_0cde_4483, from: 0x2a8, to: 0x2ac, every_host: true, words: &[0xBE82_0440] }, // pixel 564ae734b38b6c61: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 11584, fnv: 0x4354_f7e3_ed97_0e18, from: 0x2b0, to: 0x2b4, every_host: true, words: &[0xBE86_0450] }, // pixel 913512a61052ce7e: s_mov_b64 s[6:7], s[80:81] (s_wqm_b64)
    Code { len: 18752, fnv: 0xd1b6_31d1_407a_8099, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel a5bd6012886726bf: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 18752, fnv: 0xf53a_9779_485b_0445, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 4e25b4ddad87e05f: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 23680, fnv: 0x2ba9_b67f_eccf_5852, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 132b1c5465644bac: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 23680, fnv: 0x50ab_06e6_f1c8_0f38, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 323afcbb4a4dcd37: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19712, fnv: 0xee91_021c_33ea_cf78, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel e72c40992af7dcc0: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19712, fnv: 0x337a_9d69_39fe_579f, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 587afff3eeb8767f: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 20096, fnv: 0x9216_bd3f_6130_1589, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel 37bfe8b9b4adb704: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 20096, fnv: 0xcbc1_2cf6_bf81_6774, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel e7722dad4f8f53c1: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 19776, fnv: 0x988c_f6d0_284f_1f25, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel f08128e8b3ba4354: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19776, fnv: 0xbf3b_223a_81d9_99e5, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 2637ff81b034d445: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 11584, fnv: 0x3328_e27c_1a3c_4b60, from: 0x2b0, to: 0x2b4, every_host: true, words: &[0xBE86_0450] }, // pixel d689f3a22d258c0b: s_mov_b64 s[6:7], s[80:81] (s_wqm_b64)
    Code { len: 19328, fnv: 0x8ab1_5588_1fc1_90e0, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel 6b573eb47aad21f4: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 19328, fnv: 0x6307_d3cf_2bae_2c3a, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel e6c209a6a43ebadd: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 20608, fnv: 0x969a_b9a4_3506_4dc5, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 5df6285207f982e4: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 20608, fnv: 0x7e29_ca4a_e87c_f5e5, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel c99edaf61e3f4429: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 18560, fnv: 0x8971_e100_7ae9_d353, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel cfd2c839bae4010f: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 18560, fnv: 0xcc19_a5fb_2f9d_b831, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 9a186851d1950660: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 11456, fnv: 0x0fc5_545b_d848_0133, from: 0x2b0, to: 0x2b4, every_host: true, words: &[0xBE86_0454] }, // pixel 70b9d6638d0e4af4: s_mov_b64 s[6:7], s[84:85] (s_wqm_b64)
    Code { len: 19456, fnv: 0xf75d_5b15_870b_6911, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel 1e671b1d554cd725: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 19456, fnv: 0xf5f3_481c_cee8_cdd6, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel ee1b6ac4805fda30: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 19840, fnv: 0x1e8c_1131_08f4_fd60, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 793207afa267be54: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19840, fnv: 0x606d_065c_a738_65b1, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel d0dabbb0ac959426: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 20032, fnv: 0xc9cd_40fb_c4b1_b606, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 001159bb19434797: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 20032, fnv: 0x4b97_a91f_f183_15b7, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 2dc521a2175477fc: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 10496, fnv: 0x6cce_9ce6_a8bc_b630, from: 0x2b0, to: 0x2b4, every_host: true, words: &[0xBE86_0448] }, // pixel d6b0989f6f8f4e5f: s_mov_b64 s[6:7], s[72:73] (s_wqm_b64)
    Code { len: 19328, fnv: 0x6b4b_6213_90db_96f5, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel 57b3455947ba37cc: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 19328, fnv: 0xc97d_38eb_088e_29e4, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_0440] }, // pixel bbad4ce32268a161: s_mov_b64 s[0:1], s[64:65] (s_wqm_b64)
    Code { len: 18560, fnv: 0xed5f_c6cb_c9b3_25b4, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel a29f239156b4e9cb: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 18560, fnv: 0x0d46_d854_3771_709b, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 9f277e413680371f: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 11648, fnv: 0x6758_28de_e210_c923, from: 0x2d0, to: 0x2d4, every_host: true, words: &[0xBE86_0460] }, // pixel 421f0ef9dd04b2bb: s_mov_b64 s[6:7], s[96:97] (s_wqm_b64)
    Code { len: 19712, fnv: 0xda4b_cd40_7b83_a039, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 6c410915f0bd5f16: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19712, fnv: 0x5123_15a6_b0ab_6997, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel e89aa23a1f5a0110: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19776, fnv: 0xf457_4cfa_b9ab_7fa3, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel b6748ae6f2eb737e: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19776, fnv: 0x769e_0e13_5c59_ffb8, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 84c89e3ff394022d: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19648, fnv: 0x2494_b6ec_b939_c30e, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel 46fdb60c05f6d5d8: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 19648, fnv: 0x149a_8599_583f_eb57, from: 0x14c, to: 0x150, every_host: true, words: &[0xBE80_043C] }, // pixel f9512ad3bf2f3543: s_mov_b64 s[0:1], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb40a_9af3_c1aa_91af, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel c74c9161f39e35f1: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb40a_9af3_c1aa_91af, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel c74c9161f39e35f1: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb40a_9af3_c1aa_91af, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel c74c9161f39e35f1: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb40a_9af3_c1aa_91af, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel c74c9161f39e35f1: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb40a_9af3_c1aa_91af, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel c74c9161f39e35f1: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xe0e1_a4c2_f50f_68be, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel eac12e87510bb5a7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xe0e1_a4c2_f50f_68be, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel eac12e87510bb5a7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xe0e1_a4c2_f50f_68be, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel eac12e87510bb5a7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xe0e1_a4c2_f50f_68be, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel eac12e87510bb5a7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xe0e1_a4c2_f50f_68be, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel eac12e87510bb5a7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb0bc_72e4_02bd_26a1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 6d319ccd9ff2b61d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb0bc_72e4_02bd_26a1, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 6d319ccd9ff2b61d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb0bc_72e4_02bd_26a1, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 6d319ccd9ff2b61d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb0bc_72e4_02bd_26a1, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 6d319ccd9ff2b61d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xb0bc_72e4_02bd_26a1, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 6d319ccd9ff2b61d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x4eb6_99ac_9928_5a52, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 4e6f8a4d2170c1d7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x4eb6_99ac_9928_5a52, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 4e6f8a4d2170c1d7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x4eb6_99ac_9928_5a52, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 4e6f8a4d2170c1d7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x4eb6_99ac_9928_5a52, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 4e6f8a4d2170c1d7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x4eb6_99ac_9928_5a52, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 4e6f8a4d2170c1d7: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xecc1_14bf_71ab_a7cd, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 00e6d4cfb7e55c17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xecc1_14bf_71ab_a7cd, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 00e6d4cfb7e55c17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xecc1_14bf_71ab_a7cd, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 00e6d4cfb7e55c17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xecc1_14bf_71ab_a7cd, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 00e6d4cfb7e55c17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xecc1_14bf_71ab_a7cd, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 00e6d4cfb7e55c17: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xee9e_93dc_f437_871d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 2bff18a8a4de6752: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xee9e_93dc_f437_871d, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 2bff18a8a4de6752: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xee9e_93dc_f437_871d, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 2bff18a8a4de6752: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xee9e_93dc_f437_871d, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 2bff18a8a4de6752: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xee9e_93dc_f437_871d, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 2bff18a8a4de6752: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x5d1a_5de1_8bd3_b97c, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 1470fbc64c04f350: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x5d1a_5de1_8bd3_b97c, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 1470fbc64c04f350: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x5d1a_5de1_8bd3_b97c, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 1470fbc64c04f350: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x5d1a_5de1_8bd3_b97c, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 1470fbc64c04f350: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x5d1a_5de1_8bd3_b97c, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 1470fbc64c04f350: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xd26b_89ee_9415_2cf2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 1ab003ce6cba7abd: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xd26b_89ee_9415_2cf2, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 1ab003ce6cba7abd: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xd26b_89ee_9415_2cf2, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 1ab003ce6cba7abd: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xd26b_89ee_9415_2cf2, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 1ab003ce6cba7abd: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xd26b_89ee_9415_2cf2, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 1ab003ce6cba7abd: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x84a7_e358_b3b5_9ff5, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 4e35ff42dae8d7db: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x84a7_e358_b3b5_9ff5, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel 4e35ff42dae8d7db: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x84a7_e358_b3b5_9ff5, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel 4e35ff42dae8d7db: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x84a7_e358_b3b5_9ff5, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel 4e35ff42dae8d7db: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0x84a7_e358_b3b5_9ff5, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel 4e35ff42dae8d7db: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xf825_b601_74b0_043d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel bde6026721f2259a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xf825_b601_74b0_043d, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_043C] }, // pixel bde6026721f2259a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xf825_b601_74b0_043d, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_043C] }, // pixel bde6026721f2259a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xf825_b601_74b0_043d, from: 0x1330, to: 0x1334, every_host: true, words: &[0xBE82_043C] }, // pixel bde6026721f2259a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 13824, fnv: 0xf825_b601_74b0_043d, from: 0x1338, to: 0x133c, every_host: true, words: &[0xBE82_043C] }, // pixel bde6026721f2259a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 14080, fnv: 0xedbe_1102_b4bf_a144, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0438] }, // pixel 32f21722ae81441a: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0xedbe_1102_b4bf_a144, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_0438] }, // pixel 32f21722ae81441a: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0xedbe_1102_b4bf_a144, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_0438] }, // pixel 32f21722ae81441a: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0xedbe_1102_b4bf_a144, from: 0x1320, to: 0x1324, every_host: true, words: &[0xBE82_0438] }, // pixel 32f21722ae81441a: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0xedbe_1102_b4bf_a144, from: 0x1328, to: 0x132c, every_host: true, words: &[0xBE82_0438] }, // pixel 32f21722ae81441a: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0x000a_5200_1558_4ac2, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0438] }, // pixel 53e0eccce13f8ca8: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0x000a_5200_1558_4ac2, from: 0x2e8, to: 0x2ec, every_host: true, words: &[0xBE82_0438] }, // pixel 53e0eccce13f8ca8: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0x000a_5200_1558_4ac2, from: 0x2f0, to: 0x2f4, every_host: true, words: &[0xBE82_0438] }, // pixel 53e0eccce13f8ca8: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0x000a_5200_1558_4ac2, from: 0x1320, to: 0x1324, every_host: true, words: &[0xBE82_0438] }, // pixel 53e0eccce13f8ca8: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 14080, fnv: 0x000a_5200_1558_4ac2, from: 0x1328, to: 0x132c, every_host: true, words: &[0xBE82_0438] }, // pixel 53e0eccce13f8ca8: s_mov_b64 s[2:3], s[56:57] (s_wqm_b64)
    Code { len: 26048, fnv: 0x29c8_fe89_8946_8005, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel 48217cdfc8483ee5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 26048, fnv: 0x29c8_fe89_8946_8005, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel 48217cdfc8483ee5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 26048, fnv: 0x29c8_fe89_8946_8005, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 48217cdfc8483ee5: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 26048, fnv: 0xcc6e_6522_37cc_6d26, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel ba356296f0319825: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 26048, fnv: 0xcc6e_6522_37cc_6d26, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel ba356296f0319825: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 26048, fnv: 0xcc6e_6522_37cc_6d26, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel ba356296f0319825: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25344, fnv: 0x6d1d_c564_e6ae_3e55, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel bc98108576aa7ac8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25344, fnv: 0x6d1d_c564_e6ae_3e55, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel bc98108576aa7ac8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25344, fnv: 0x6d1d_c564_e6ae_3e55, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel bc98108576aa7ac8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25344, fnv: 0xe573_de5d_2172_f1b6, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel 371a20cda5b9587c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25344, fnv: 0xe573_de5d_2172_f1b6, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel 371a20cda5b9587c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25344, fnv: 0xe573_de5d_2172_f1b6, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel 371a20cda5b9587c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x4ba6_2104_1584_f2f1, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel 345231746a0ecdbf: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x4ba6_2104_1584_f2f1, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel 345231746a0ecdbf: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x4ba6_2104_1584_f2f1, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel 345231746a0ecdbf: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x451c_2891_15a6_9827, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel ed94b3dd2fd3df9f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x451c_2891_15a6_9827, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel ed94b3dd2fd3df9f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 26048, fnv: 0x451c_2891_15a6_9827, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel ed94b3dd2fd3df9f: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0x39b0_c6d0_8b0b_c7b1, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel 9b0b7f4d1fdd2ee1: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0x39b0_c6d0_8b0b_c7b1, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel 9b0b7f4d1fdd2ee1: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0x39b0_c6d0_8b0b_c7b1, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel 9b0b7f4d1fdd2ee1: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0xfa7b_8a4e_ee20_4ea8, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0444] }, // pixel 34fa4815fa14d79e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0xfa7b_8a4e_ee20_4ea8, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0444] }, // pixel 34fa4815fa14d79e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25152, fnv: 0xfa7b_8a4e_ee20_4ea8, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0444] }, // pixel 34fa4815fa14d79e: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 25280, fnv: 0xb902_6372_70b9_384c, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel d74e04807558b191: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25280, fnv: 0xb902_6372_70b9_384c, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel d74e04807558b191: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25280, fnv: 0xb902_6372_70b9_384c, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel d74e04807558b191: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25280, fnv: 0x5281_6286_7bf8_e732, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel 759ded50af072c15: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25280, fnv: 0x5281_6286_7bf8_e732, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel 759ded50af072c15: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 25280, fnv: 0x5281_6286_7bf8_e732, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 759ded50af072c15: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0xb619_87a8_5c73_960b, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel b8576a8b55dbeb96: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0xb619_87a8_5c73_960b, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel b8576a8b55dbeb96: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0xb619_87a8_5c73_960b, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel b8576a8b55dbeb96: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0x2712_52ab_00c7_4a36, from: 0x288, to: 0x28c, every_host: true, words: &[0xBE82_0440] }, // pixel 50e4494af8739f51: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0x2712_52ab_00c7_4a36, from: 0x290, to: 0x294, every_host: true, words: &[0xBE82_0440] }, // pixel 50e4494af8739f51: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 24960, fnv: 0x2712_52ab_00c7_4a36, from: 0x2fc, to: 0x300, every_host: true, words: &[0xBE82_0440] }, // pixel 50e4494af8739f51: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x3714, to: 0x3718, every_host: true, words: &[0xBE84_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xb817_838e_44f8_61fd, from: 0x371c, to: 0x3720, every_host: true, words: &[0xBE84_0444] }, // pixel 2961e769455ec832: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x3714, to: 0x3718, every_host: true, words: &[0xBE84_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47680, fnv: 0xe596_dc3a_79d2_de7b, from: 0x371c, to: 0x3720, every_host: true, words: &[0xBE84_0444] }, // pixel fab587d9d2468fa2: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46208, fnv: 0xb26b_bc3c_5eed_c2b0, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 7113364df8741223: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xb26b_bc3c_5eed_c2b0, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 7113364df8741223: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xb26b_bc3c_5eed_c2b0, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 7113364df8741223: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x2b0d_3201_d97d_c3d9, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 47593e7e76e56778: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x2b0d_3201_d97d_c3d9, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 47593e7e76e56778: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x2b0d_3201_d97d_c3d9, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 47593e7e76e56778: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 48000, fnv: 0x02bd_9f84_be58_9b6d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 0eff4007f5c4227d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 48000, fnv: 0xf42e_4200_4690_7447, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel d62bd99055166253: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 47360, fnv: 0x62a8_45a1_5cf7_526d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 819992038fe7d846: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47360, fnv: 0xf163_828d_5461_8cff, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 0a08e491b1b9254a: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42944, fnv: 0x1fd1_31d6_4d0a_56ac, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 3fc32b028faf6a3c: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42944, fnv: 0x143a_d915_3738_d6c6, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel ee4fd9a06dcf9fdc: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 47424, fnv: 0x2355_1091_0be0_66b9, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 7a6305945f10d78e: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 47424, fnv: 0x3cbc_6918_46c6_257e, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ed3f0b993a1bea51: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42816, fnv: 0x55c6_26a0_9d07_20b4, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 512c5d2bde39f5b6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42816, fnv: 0x4a80_3934_b44a_27e0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 954b8a4bbc59de65: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46208, fnv: 0xc2be_90e6_dfb2_c848, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel b099ad8894e64368: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46208, fnv: 0x3eb8_bd15_20eb_de4d, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 8ea50b2b41f2d1ac: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43072, fnv: 0x714e_659b_f1d7_4bed, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel c18690991e8cc5db: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 43072, fnv: 0x2b80_2b65_3bf1_facc, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 0c092a5230eafbf6: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46080, fnv: 0x950f_0365_8426_2c38, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 9e901d763c784717: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46080, fnv: 0x617b_b72c_0dc2_19c6, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel ddea93c449ad66e8: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x3244, to: 0x3248, every_host: true, words: &[0xBE84_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0xe10f_63ea_f2c3_db7b, from: 0x324c, to: 0x3250, every_host: true, words: &[0xBE84_0444] }, // pixel b95bdf2533be3545: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x3244, to: 0x3248, every_host: true, words: &[0xBE84_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46720, fnv: 0x5f63_2e9a_34c1_e16f, from: 0x324c, to: 0x3250, every_host: true, words: &[0xBE84_0444] }, // pixel e60ea78220a659b8: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x37b4, to: 0x37b8, every_host: true, words: &[0xBE84_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0xd0a2_d4a3_0237_7401, from: 0x37bc, to: 0x37c0, every_host: true, words: &[0xBE84_0444] }, // pixel 2bf45493b5269ded: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x37b4, to: 0x37b8, every_host: true, words: &[0xBE84_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47872, fnv: 0x818c_fb0a_f820_8094, from: 0x37bc, to: 0x37c0, every_host: true, words: &[0xBE84_0444] }, // pixel 8517b82e26a87f47: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46208, fnv: 0x0b04_f906_0bb6_a4df, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 6e39ba1c78ed2017: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x0b04_f906_0bb6_a4df, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 6e39ba1c78ed2017: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x0b04_f906_0bb6_a4df, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 6e39ba1c78ed2017: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xde02_e91d_7dbd_21c7, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 12c1a4c7a57d8d61: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xde02_e91d_7dbd_21c7, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 12c1a4c7a57d8d61: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xde02_e91d_7dbd_21c7, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 12c1a4c7a57d8d61: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xbc83_5617_1721_6df9, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 53e711017e4c57fe: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xbc83_5617_1721_6df9, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 53e711017e4c57fe: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xbc83_5617_1721_6df9, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 53e711017e4c57fe: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x4f8b_d672_8a87_7547, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 0232213039196c87: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x4f8b_d672_8a87_7547, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 0232213039196c87: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x4f8b_d672_8a87_7547, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 0232213039196c87: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 48192, fnv: 0x7126_22cf_a8da_5ff1, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 49bb36add631dacb: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 48192, fnv: 0xe808_12f8_564c_8d51, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel e36135da96317e25: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 47296, fnv: 0x2549_ea40_2edc_88a7, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 833f794071600827: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 47296, fnv: 0x9916_2486_5307_7086, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel bb4721312c790d88: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42944, fnv: 0xe982_cee2_9032_96f7, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 2685b2294988e970: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42944, fnv: 0x593a_a146_f19c_ae5a, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel fcbfca73e8a36e63: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0x412f_7cbe_bfbb_60ab, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 5105de0442a18c87: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46208, fnv: 0x61c2_5e51_f9c4_9aaf, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel e3191b306e83dc65: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46080, fnv: 0x7c7e_501d_31ca_0952, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 48adb7378e8e717d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46080, fnv: 0x380c_2941_ad93_2155, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel f14bd206d83b12ba: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 42944, fnv: 0x9742_20b5_8be9_0778, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel 04fdb0ba46cb367c: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 42944, fnv: 0xb02c_d8e1_670a_1d27, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_0440] }, // pixel b85b337171e8fb5b: s_mov_b64 s[2:3], s[64:65] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x3364, to: 0x3368, every_host: true, words: &[0xBE84_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x266e_3f67_91fb_9931, from: 0x336c, to: 0x3370, every_host: true, words: &[0xBE84_0444] }, // pixel 866be63c0ef8c81b: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x3364, to: 0x3368, every_host: true, words: &[0xBE84_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46976, fnv: 0x2885_cef4_93d1_a2fe, from: 0x336c, to: 0x3370, every_host: true, words: &[0xBE84_0444] }, // pixel db07933e964ee6d6: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 41216, fnv: 0xe1bc_f496_3207_ac05, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 05e944a36a84924c: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 41216, fnv: 0x9919_38dc_06f2_dcd0, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel b9ee52062a3cfd0d: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xa903_0c71_e471_bfa1, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 1d90b7aeee46caec: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xa903_0c71_e471_bfa1, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 1d90b7aeee46caec: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xa903_0c71_e471_bfa1, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 1d90b7aeee46caec: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xe8ab_5379_8d5b_df71, from: 0xbc, to: 0xc0, every_host: true, words: &[0xBE82_043C] }, // pixel 18b2437b9972da8a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xe8ab_5379_8d5b_df71, from: 0x12c, to: 0x130, every_host: true, words: &[0xBE82_043C] }, // pixel 18b2437b9972da8a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46208, fnv: 0xe8ab_5379_8d5b_df71, from: 0x378, to: 0x37c, every_host: true, words: &[0xBE82_043C] }, // pixel 18b2437b9972da8a: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x31bc, to: 0x31c0, every_host: true, words: &[0xBE84_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0x08be_703e_bb18_3631, from: 0x31c4, to: 0x31c8, every_host: true, words: &[0xBE84_0444] }, // pixel eb1d22cc8b88d471: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x31bc, to: 0x31c0, every_host: true, words: &[0xBE84_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 46592, fnv: 0xf6c0_7800_ca88_4464, from: 0x31c4, to: 0x31c8, every_host: true, words: &[0xBE84_0444] }, // pixel e478008ec6b49905: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 40960, fnv: 0x853d_5e0e_50aa_1181, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel f168b52ff6ce05bf: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 40960, fnv: 0xbb3d_271f_16b3_ffce, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE82_043C] }, // pixel 61e72dafa975a895: s_mov_b64 s[2:3], s[60:61] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x388c, to: 0x3890, every_host: true, words: &[0xBE84_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0x1d57_ba3f_07c2_a288, from: 0x3894, to: 0x3898, every_host: true, words: &[0xBE84_0444] }, // pixel d242544f9099d86c: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x98, to: 0x9c, every_host: true, words: &[0xBE86_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[6:7], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x224, to: 0x228, every_host: true, words: &[0xBE82_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x22c, to: 0x230, every_host: true, words: &[0xBE82_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x330, to: 0x334, every_host: true, words: &[0xBE82_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x338, to: 0x33c, every_host: true, words: &[0xBE82_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[2:3], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x388c, to: 0x3890, every_host: true, words: &[0xBE84_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 47232, fnv: 0xca55_d0c3_e511_7599, from: 0x3894, to: 0x3898, every_host: true, words: &[0xBE84_0444] }, // pixel 3d499e23d7d12320: s_mov_b64 s[4:5], s[68:69] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0x7c, to: 0x80, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0x3fc, to: 0x400, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0x404, to: 0x408, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0x748, to: 0x74c, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0xeb0, to: 0xeb4, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 4416, fnv: 0x13f0_69f6_805e_466c, from: 0xeb8, to: 0xebc, every_host: true, words: &[0xBE82_040A] }, // pixel 64974027a11daa59: s_mov_b64 s[2:3], s[10:11] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x6c, to: 0x70, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x170, to: 0x174, every_host: true, words: &[0xBE8E_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[14:15], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x204, to: 0x208, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x20c, to: 0x210, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x4c4, to: 0x4c8, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x4cc, to: 0x4d0, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
    Code { len: 8896, fnv: 0x6aed_f0ff_ae60_afac, from: 0x818, to: 0x81c, every_host: true, words: &[0xBE82_0406] }, // pixel 175b7bea0cfc9a9c: s_mov_b64 s[2:3], s[6:7] (s_wqm_b64)
]
