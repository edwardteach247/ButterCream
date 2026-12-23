// The entries of `by_hash::REFLECTED`: data only, read by the code there. GLASS-RAYS-1 part B,
// `LARP_REFLECTION_QUALITY`: the programs of the title's reflections that are changed for Ray Reconstruction,
// and the words of the instructions each change is made at. From Darner / Mangrove VIr (GPL-3.0).
// Note: the 5 `RR_RAW` siblings (`03e3e26783a5799b`, `f0c91b4d2578f5bf`, `fd8393c7f4e0e3da`,
// `049459e0c78e0d50`, `11276d0c8bbe180a`) are coordinated with `emit/by_hash/rr_raw.rs`:
// inside `with_raw_reflections`, `rr_raw` takes precedence and `REFLECTED` yields cleanly.
[
    Reflected {
        hash: "03e3e26783a5799b", // CS_RayBudgeting_Cull_RayBinning
        part: Reflections::Cull,
        words: &[
            (0x0038, &[0xBF06_8006]),              // s_cmp_eq_u32 s6, 0: the layer
            (0x019C, &[0x7E18_0D02]),              // v_cvt_f32_u32 v12, v2: the pixel's x
            (0x01A0, &[0x7E1A_0D03]),              // v_cvt_f32_u32 v13, v3: its y
            (0x0990, &[0x7D84_1883]),              // v_cmp_eq_u32 vcc, 3, v12: the level
            (0x0A08, &[0x7E2A_0281]),              // v_mov_b32 v21, 1
            (0x0A3C, &[0x7DAA_2A80]),              // v_cmpx_ne_u32 exec, 0, v21
            (0x0A4C, &[0x7DAA_2880]),              // v_cmpx_ne_u32 exec, 0, v20: the ray is kept
            (0x0B94, &[0xD501_0004, 0x0002_0B04]), // v_cndmask_b32 v4, v4, v5, s[0:1]: its word
        ],
    },
    Reflected {
        hash: "f0c91b4d2578f5bf", // CS_GenerateMaterialMasks
        part: Reflections::Masks { tests: [0x334C, 0x3408, 0x34B8, 0x3730, 0x37DC, 0x3A68, 0x3B14, 0x3BC4] },
        // v_cmp_gt_f32 vcc, the term, the dither
        words: &[
            (0x334C, &[0x7C08_0D0B]),
            (0x3408, &[0x7C08_0D0B]),
            (0x34B8, &[0x7C08_0B04]),
            (0x3730, &[0x7C08_0D0B]),
            (0x37DC, &[0x7C08_0B04]),
            (0x3A68, &[0x7C08_0D0B]),
            (0x3B14, &[0x7C08_0B04]),
            (0x3BC4, &[0x7C08_0B04]),
        ],
    },
    Reflected {
        hash: "fd8393c7f4e0e3da", // the opaque surfaces' ray set-up
        part: Reflections::OpaqueRays { table: 0x1930, frame: (0x19DC, 56), numbers: true },
        words: &[
            (0x0328, &[0xF000_1208, 0x0004_130A]),              // image_load v19, v[10:11]: the pixel
            (0x1930, &[0xD771_0012, 0x0445_FF12, 0x0000_3F80]), // v_and_or_b32 v18, v18, 0x3f80, v17
            (0x19DC, &[0xD56A_0017, 0x0002_2E38]),              // v_mul_hi_u32 v23, s56, v23: the frame
            (0x1A90, &[0x4E2A_5C0F]),                           // v_subrev_nc_u32 v21, s15, v46: the try
            (0x1AB8, &[0x7E2C_2515]),                           // v_cvt_f32_ubyte1 v22, v21
            (0x1ABC, &[0x7E2A_2315]),                           // v_cvt_f32_ubyte0 v21, v21
        ],
    },
    Reflected {
        hash: "7168dd781ca7efb9", // the same with the screen's own pixels traced first
        part: Reflections::OpaqueRays { table: 0x1980, frame: (0x1A3C, 64), numbers: false },
        words: &[
            (0x1980, &[0xD771_001A, 0x0465_FF1A, 0x0000_3F80]),
            (0x1A3C, &[0xD56A_001F, 0x0002_3E40]),
        ],
    },
    Reflected {
        hash: "049459e0c78e0d50", // the water's ray set-up
        part: Reflections::WaterRays { numbers: [0x06E8, 0x06EC] },
        words: &[
            (0x06DC, &[0xE000_2000, 0x8002_1A1A]), // buffer_load_format_x v26, v26
            (0x06E8, &[0x7E36_231A]),              // v_cvt_f32_ubyte0 v27, v26
            (0x06EC, &[0x7E34_251A]),              // v_cvt_f32_ubyte1 v26, v26
        ],
    },
    Reflected {
        hash: "11276d0c8bbe180a", // CS_RayPrePass_Water_SSR
        part: Reflections::WaterRays { numbers: [0x0818, 0x081C] },
        words: &[
            (0x080C, &[0xE000_2000, 0x8003_1212]),
            (0x0818, &[0x7E26_2312]),
            (0x081C, &[0x7E24_2512]),
        ],
    },
    // The resolves: their image stores, all to one R32_UINT image bound twice.
    Reflected {
        hash: "4031c6c05fa7ec48", // CS_TemporalResolveOpaque_FrameStatistics
        part: Reflections::Resolve(Resolve { samples: 48, outputs: [120, 136], rays: 136, shift: None, fills: false }),
        words: &[(0x1FEC, &[0xF020_1F08, 0x0004_0402]), (0x205C, &[0xF020_1F08, 0x0001_0402])],
    },
    Reflected {
        hash: "1069ceb574bc92ca", // CS_TemporalResolveAlpha
        part: Reflections::Resolve(Resolve { samples: 72, outputs: [80, 88], rays: 40, shift: Some(4), fills: false }),
        words: &[
            (0x06EC, &[0xF020_1F08, 0x0006_0402]),
            (0x0708, &[0xF020_1F08, 0x0008_0402]),
            (0x07D0, &[0xF020_1F08, 0x0006_0402]),
            (0x07EC, &[0xF020_1F08, 0x0008_0402]),
            (0x16E0, &[0xF020_1F08, 0x0006_0402]),
            (0x16F0, &[0xF020_1F08, 0x0008_0402]),
        ],
    },
    Reflected {
        hash: "441c0b3940ddfa2d", // CS_TemporalResolveWater
        part: Reflections::Resolve(Resolve { samples: 72, outputs: [80, 88], rays: 40, shift: Some(8), fills: true }),
        words: &[
            (0x0690, &[0xF020_1F08, 0x0006_0402]),
            (0x06AC, &[0xF020_1F08, 0x0008_0402]),
            (0x1210, &[0xF020_1F08, 0x0006_0402]),
            (0x1220, &[0xF020_1F08, 0x0008_0402]),
        ],
    },
]
