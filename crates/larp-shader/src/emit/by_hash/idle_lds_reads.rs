// The entries of `by_hash::IDLE_LDS_READS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // - CS_ScanMip0-3: the lanes with an odd x or y at the reads of the 2 x 2 reduction
    //   (0x3d4-0x43c in ScanMip0, 0x338-0x398 in ScanMip1-3; the addresses are made under the
    //   same mask: v19 at 0x424 of ScanMip0 still holds a gathered texel in the other lanes),
    //   three of four lanes at the second reduction (0x510-0x550 / 0x464-0x4ac), and every
    //   lane but thread 0 at 0x5dc / 0x534.
    // - CS_TemporalResolve2_Opaque_FrameStatistics: the lanes without work (s6 at 0x520) at the
    //   reads of the 8 x 8 cache (0x67c-0xb5c), and every lane but thread 0 at 0x1fc0.
    // - CS_GenerateShadowMasks_HairOnly: the read at 0x7ad8, which the wave-wide branches keep
    //   under EXEC as a guard; CS_GenerateShadowMasks / _Raytraced: the same read at 0x7aa8 /
    //   0x7a18.
    // - CS_Tiling_Generate_Opaque: in the class loop the read of LDS[0] at 0x49c by the lanes
    //   that are not in it (their address register holds a gathered value's bits), and every
    //   lane but thread 0 at the read at 0x758 behind it.
    0x3c196d81eca7ff15, // CS_ScanMip0
    0xacf14a70f37fb012, // CS_ScanMip1
    0xf79824724d8e2daf, // CS_ScanMip2
    0xf0aa2b1e79275592, // CS_ScanMip3
    0x71883e40620a567a, // CS_TemporalResolve2_Opaque_FrameStatistics
    0x0a5ecfee6b79e13b, // CS_GenerateShadowMasks_HairOnly
    0xbc76c37f9fa3672b, // CS_GenerateShadowMasks
    0x12b0005a30bc18a9, // CS_GenerateShadowMasks_Raytraced
    0x888af37a584acf98, // CS_GenerateShadowMasksHairOnly_SampleHairScreenSpace
    0x2889c21328c69e58, // CS_GenerateShadowMasks_SampleHairScreenSpace (`A-02`, `02-larpcity #1590`)
    0x2cc4c197ee29e291, // CS_Tiling_Generate_Opaque
    // - CS_DensityShadowMapMips: three reductions through LDS, each under an EXEC that a
    //   `v_cmpx_eq_u32` on the lane's coordinate bits narrows in front of an `s_cbranch_execz`
    //   the translation leaves out (0xf4 / 0xf8 with the reads 0x11c-0x188, 0x1e4 / 0x1e8 with
    //   0x22c-0x254, 0x2cc / 0x2d0 with 0x318-0x348); the address registers are made under the
    //   same mask, and a lane outside it holds a float's bits there: an NVIDIA card with its
    //   shader error reporting on stops the program at such a read ("Out-Of-Range Address").
    0x5b2ce592c3a5dd09, // CS_DensityShadowMapMips
    // - CS_TV_Tiled and TV_Tiled_LocalLights: the read of the tile's max and min words (LDS[0]
    //   and LDS[1], 0x4c4 / 0x4e4) by the lanes that `v_cmpx_eq_u32 exec, 0, v14` and the
    //   `s_andn2_b64` after it (0x454-0x470 / 0x468-0x490) take out of EXEC: v22, the address
    //   register, is set to 0 under that EXEC (0x4ac / 0x4d4), and a lane outside it still holds
    //   a gathered texel's bits there (`image_gather4_lz v[20:23]`, 0xe8 / 0xf8).
    0x5dc3b25986622949, // CS_TV_Tiled
    0x6f225b641c5b0708, // TV_Tiled_LocalLights
    // The other programs that read LDS in a form with skips or early-outs left out and have no
    // replacement shader: the same holds for each (every `ds_read` behind a branch left out is
    // reached by the lanes the console kept from it), the places not listed one by one.
    0x03e3e26783a5799b, // CS_RayBudgeting_Cull_RayBinning
    0x119ee96f602f1668, // CS_MergeQuads
    0x55679a0547649d0b, // CS_Tree_BatchCull
    0x647443e8b7b68415, // CS_GeneratePowerOfTwoMips
    0x7168dd781ca7efb9, // CS_RayPrePass_Opaque_SSR
    0x78c04f8d197a2904, // CS_AmbientMapSkyClassified32
    0x7c4002c5baa28f33, // CS_GenerateNonPowerOfTwoAlongYMips
    0x89d08e561897d4e5, // CS_Tree_BatchCull_ImposterOnly
    0xd2b169b82f67ec5b, // CS_RayPrePass_Alpha
    0xdd411d22d78b3625, // CS_GenerateRayBins
    0xdf3cf10a274e26ca, // CS_Emit_Static_Cylinder
    // CS_Emit_Static_Sphere: inactive lanes can retain float bits as the address of the read at 0x4128 (#5329).
    0x06cf47dbd76827cd,
    0xe24dff38794241ab, // CS_AmbientMapSkyClassified16
    0xeae3498e6553afa8, // CS_CalcRasterClassificationListCounts
    0xe798cc38df9dabc0, // CS_LightMapPropagate
    0xf8f50ab85e7b10bb, // CS_DrawBatch
    0xcbf9b65f2249ba96, // CS_CullWaterPatchesUsingCalmingInfo (#3531 / #2404)
    0xbad01f53f53248e5, // plane-shot LDS fault (#3531 / #2410)
    // CS_TraceShadowRays_ScreenSpaceOnlyFullRes: LDS[0] read at 0x6324 where v1=0 under EXEC only (`20-tequila`).
    0xeb9a057a81d18c42,
    // `57-larp-more-better` `af6892c` (#67/#88, W11D+-2):
    0x34992f2b65a789a5, // TemporalResolve1_Alpha
    0x67353810417f6c19, // CS_CalcRTClassificationListCounts
    // CS_TraceShadowRays_Fullres (`67-moist-larp a0f91d5`, `W12D-3`): at the read of LDS[0]
    // after the two visibility sums, only thread 0 holds an address; idle lanes hold squared
    // visibility bits in the address register.
    0x4e81_6e1e_f600_ddcf,
    // `A-02` (`02-larpcity f99ccdaf0` #1592, after `09-darner 959e7db382`, GPL-3.0-or-later):
    // 23 more Wave32 LDS-meeting programs where idle lanes outside EXEC carry float/coord bits
    // into `ds_read`; route idle lanes to dword 0 (result discarded).
    0x070a_5e1b_3f1b_d670, // CS_AmbientMapSkyCB32
    0x9b0e_0aa2_2013_6c9b, // CS_AmbientMapSkyCB16
    0x407d_9e8a_4dae_72e5, // CS_AmbientMapSkyClassified64
    0x1e39_de85_388c_6540, // CS_GenerateNonPowerOfTwoAlongXMips
    0xb208_a056_b297_b48d, // CS_GenerateNonPowerOfTwoAlongXYMips
    0x95ef_e597_345a_9e17, // CS_ReduceSumTechnique
    0x24a8_3bd1_f400_880f, // CS_ReduceProductTechnique
    0xc41e_e784_53b1_eed8, // CS_ReduceMeanTechnique
    0x6b1e_c09d_ad51_d662, // CS_ReduceStdTechnique
    0x3931_481a_3e2f_f49f, // CS_ReduceArgMaxTechnique
    0x7031_554d_409c_394f, // CS_ReduceArgMinTechnique
    0x3eed_5349_5087_63fb, // CS_DotOperation
    0x38a6_5783_327c_30b6, // CS_BiasedDotOperation
    0x4031_c6c0_5fa7_ec48, // CS_TemporalResolveOpaque_FrameStatistics
    0x0ffd_3b91_1e35_e7d0, // CS_TemporalResolve1_Opaque_FrameStatistics
    0x3c9d_23fa_83d6_3d43, // CS_TemporalResolveOpaque2
    0x1127_6d0c_8bbe_180a, // CS_RayPrePass_Water_SSR
    0x2da4_beb3_8650_9b77, // CS_AlphTransmissionPrefilterMip
    0x5c62_24a6_bc3a_4066, // CS_AlphaTransmissionDepthTileGenerationMip1
    0x5787_51e8_c166_1b17, // CS_Lightning_PointSelection
    0x98fe_f92f_7a6d_825e, // CS_SpawnLiquidTrail_SampleDecalRaycastTriangleTest_Nodes
    0x105a_79da_d3c5_dfbf, // CS_AccelerationVolume
    0x926c_46ba_b3b8_6bd6, // CS_TransmissionVolumetricsSubmerged
    // `WL-A01` (owner-approved `WL7`, `09-darner 2a0fab53` / `Mandy 9ed213056` by OreoFR,
    // GPL-3.0-or-later): 50 additional net-new programs (`0x06cf47dbd76827cd` already above)
    // covering group sums/mips, reflection resolves, screen probes, and particle makers.
    0x0494_59e0_c78e_0d50,
    0x04e3_6794_ef6f_df63,
    0x0687_86c4_b7e0_4851,
    0x0a5d_4f90_47b3_dce4,
    0x1069_ceb5_74bc_92ca,
    0x17e7_3620_4a05_a105,
    0x18d9_57e6_2926_ed3e,
    0x1963_cfb4_71a3_cf19,
    0x2bed_88a0_3a2f_5558,
    0x34d8_8edf_583f_3778,
    0x369c_be90_6ea7_2764,
    0x3999_8898_c908_89b2,
    0x407e_ca66_9212_d400,
    0x441c_0b39_40dd_fa2d,
    0x4e9b_58cc_637d_9272,
    0x5053_352a_c437_0ca1,
    0x57f1_b81d_e55c_2842,
    0x5e3d_d99e_0f06_7aee,
    0x6547_aeee_f562_cc81,
    0x7805_46be_ec57_8f2c,
    0x7842_e2ce_8ccd_9280,
    0x9662_5151_12a3_f961,
    0x9fe7_1156_6bec_0d0a,
    0xa09f_0c1f_ae2b_5ca3,
    0xa40a_e275_9463_1121,
    0xa4cb_3ce5_27ad_8569,
    0xae0d_eeaf_e219_c15c,
    0xaeac_9d88_0daf_f3ba,
    0xc042_a10e_d342_8758,
    0xc907_4ed5_3445_fd20,
    0xcd5a_af9c_a7c2_d8ee,
    0xcdaa_46da_629c_a631,
    0xcf76_6305_7382_2d04,
    0xd24a_d002_f525_0958,
    0xd2ac_c0ba_d489_16d2,
    0xd44a_a899_b31c_6491,
    0xd894_b34b_8007_0ea1,
    0xd89f_f746_914b_8cf7,
    0xdd4e_462e_22e1_7379,
    0xe328_f21c_870d_6a84,
    0xe451_7260_2f62_80b6,
    0xe52a_6557_e730_c889,
    0xe5d3_e62b_d4df_c1fb,
    0xe724_89e9_4f2e_167a,
    0xedb8_e662_37fc_38e6,
    0xf38f_8343_9083_b9ef,
    0xfcbb_2e25_040a_325b,
    0xfcd8_b294_ee41_c57f,
    0xfd83_93c7_f4e0_e3da,
    0xffa3_a764_5374_474b,
]
