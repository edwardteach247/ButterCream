//! Retail `1.0.2.1` RVA definitions owned by `larp-recomp`, `larp-loader`, and `larp-bolt` (`NS3-4.4`).

/// Retail `1.0.2.1` RVAs used by `larp-loader::fwpool`.
pub mod fwpool {
    pub const FWPOOL_RVA: usize = 0x0524_7960;
    pub const FWPOOL_BITSET_LOAD_RVA: usize = 0x0524_7970;
    pub const FWPOOL_BITSET_SLOT_RVA: usize = 0x077A_CCD8;
    pub const FWPOOL_DESC_LEA_RVA: usize = 0x0524_799A;
    pub const FWPOOL_DESC_BASE_RVA: usize = 0x076D_5CD0;
    pub const FWPOOL_REFCOUNT_LOAD_RVA: usize = 0x0524_7B08;
    pub const FWPOOL_REFCOUNT_SLOT_RVA: usize = 0x077A_CCC8;
    pub const FWPOOL_BITSET_OR_RVA: usize = 0x0524_7E56;
    pub const FWPOOL_BITSET_WRITE_SLOT_RVA: usize = 0x077A_CCE8;
    pub const FWPOOL_SWISSTABLE_RVA: usize = 0x077A_E160;
}

/// Retail `1.0.2.1` RVAs used by `larp-loader::hooks`.
pub mod hooks {
    pub const WATCHDOG_HEARTBEAT_RVA: usize = 0x071B_6338;
    pub const WATCHDOG_QUIT_RVA: usize = 0x071B_6340;
    pub const WATCHDOG_TRAP_RVA: usize = 0x023C_F683;
    pub const FIXUP_MISS_TRAP_RVA: usize = 0x04DA_6315;
    pub const FIXUP_CALLER_RVA: usize = 0x04DA_62A0;
    pub const FIXUP_CALLER_RETURN_RVA: usize = 0x04DA_62B9;
}

/// Retail `1.0.2.1` RVAs used by `larp-loader::ps5_rumble`.
pub mod ps5_rumble {
    pub const SLOT_RVA: usize = 0x0619_4E18;
    pub const SINGLE_RVA: usize = 0x041C_5E30;
    pub const XBOX_CURVE_HELPER_RVA: usize = 0x043A_2BA0;
    pub const DUAL_RVA: usize = 0x00C1_6170;
    pub const DUAL_TABLE_RVA: usize = 0x065B_4C68;
}

/// Retail `1.0.2.1` RVAs used by `larp-loader::vehicle_notch`.
pub mod vehicle_notch {
    pub const CALLER_RVA: usize = 0x00D1_AB40;
    pub const CALL_SITE_RVA: usize = 0x00D1_AB6A;
    pub const PRODUCER_RVA: usize = 0x00D1_B510;
    pub const PLAYER_VEHICLE_RVA: usize = 0x04DD_7540;
    pub const CONTROL_MODE_RVA: usize = 0x0074_F3B0;
    pub const PROFILE_CHOOSER_RVA: usize = 0x00D1_BC90;
    pub const PRODUCER_GATE_RVA: usize = 0x00D1_BAB0;
    pub const SOURCE_FIND_RVA: usize = 0x00D1_B0B0;
    pub const SOURCE_GET_RVA: usize = 0x00D1_B010;
    pub const COMPONENT_12_RVA: usize = 0x04EC_2D10;
    pub const COMPONENT_17_RVA: usize = 0x04E2_4670;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::alloc`.
pub mod alloc {
    pub const ALLOC_LCM_BUMP_RVA: usize = 0x0003_1E30;
    pub const ALIGN_DOWN_REL_RVA: usize = 0x055B_0C00;
    pub const ALIGN_UP_REL_RVA: usize = 0x055B_0890;
    pub const FLUSH_CPU_CACHE_CLWB_RVA: usize = 0x04E4_B670;
    pub const FLUSH_VIDEO_PLANES_CLWB_RVA: usize = 0x0532_F140;
    pub const FILL_BUFFER_NT_0XFF_RVA: usize = 0x04F1_81E0;
    pub const ZERO_BUFFER_1024_NT_RVA: usize = 0x04D9_F6C0;
    pub const SET_TLS_ALLOCATOR_RVA: usize = 0x04FD_9D80;
    pub const PUSH_SCOPED_TLS_ALLOC_RVA: usize = 0x04FD_9DD0;
    pub const ALLOC_ENGINE_ALIGNED_RVA: usize = 0x0000_3A10;
    pub const FREE_ENGINE_BLOCK_DIRECT_RVA: usize = 0x0000_3AB0;
    pub const PUSH_SCOPED_MEM_TYPE_HEAP_RVA: usize = 0x04FC_9930;
    pub const PUSH_DEFAULT_HEAP_TLS_SCOPE_RVA: usize = 0x04EC_6720;
    pub const POP_DEFAULT_HEAP_TLS_SCOPE_RVA: usize = 0x04EC_6670;
    pub const FRAMEHEAP_FLIP_RVA: usize = 0x0267_84B0;

    pub const TYPE_ALIGN_TABLE_RVA: usize = 0x0620_85C0;
    pub const POOL_SUB_BASE_RVA: usize = 0x077A_E1D0;
    pub const POOL_BIAS_RVA: usize = 0x077A_E2A0;
    pub const POOL_BASE_RVA: usize = 0x077A_E310;
    pub const POOL_STATE_RVA: usize = 0x077A_E340;
    pub const OOM_LOCK_RVA: usize = 0x077A_E4A8;
    pub const OOM_GUARD_RVA: usize = 0x077A_E4C8;
    pub const INIT_GUARD_ENTER_RVA: usize = 0x055D_B8CC;
    pub const INIT_GUARD_LEAVE_RVA: usize = 0x055D_B934;
    pub const TLS_INIT_HELPER_RVA: usize = 0x055D_B994;
    pub const DEFAULT_HEAP_TABLE_RVA: usize = 0x0AAD_45B0;
    pub const ENGINE_ALLOC_DISPATCH_RVA: usize = 0x04FA_C3C0;
    pub const ENGINE_FREE_DISPATCH_RVA: usize = 0x0009_3420;
    pub const STATIC_POOL0_BASE_RVA: usize = 0x09E1_DAC0;
    pub const STATIC_POOL_LEN_RVA: usize = 0x09E1_DAC8;
    pub const STATIC_POOL1_BASE_RVA: usize = 0x09E1_DAD0;
    pub const ALLOC_LIST_ITER_BEGIN_RVA: usize = 0x0005_A140;
    pub const ALLOC_LIST_ITER_END_RVA: usize = 0x0005_A120;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::lookup`.
pub mod lookup {
    pub const LOOKUP_SHADER_PARAM_RVA: usize = 0x001D_7580;
    pub const OPEN_HASH_LOOKUP_U32_RVA: usize = 0x0004_7DC0;
    pub const FIND_NEXT_PRIME_RVA: usize = 0x000F_6200;
    pub const LOOKUP_CHAINED_MAP_U32_RVA: usize = 0x050C_EF40;
    pub const LOOKUP_GLOBAL_CHAINED_U64_RVA: usize = 0x0165_D660;
    pub const FIND_KEY_IN_CHAINED_TABLES_RVA: usize = 0x0007_46E0;
    pub const MURMUR3_LOOKUP_U16_RVA: usize = 0x008E_8930;
    pub const MURMUR3_LOCKED_LOOKUP_PTR_RVA: usize = 0x04F6_1F30;
    pub const LOOKUP_ENTITY_FADE_PARAMS_RVA: usize = 0x04DA_33F0;
    pub const RT_SWISSTABLE_A_RVA: usize = 0x04EE_2B60;
    pub const RT_SWISSTABLE_B_RVA: usize = 0x055B_B360;

    pub const RT_SWISSTABLE_A_REHASH_RVA: usize = 0x0200_AB10;
    pub const RT_SWISSTABLE_B_REHASH_RVA: usize = 0x0200_A950;

    pub const MURMUR3_TABLE1_RVA: usize = 0x075C_7268;
    pub const MURMUR3_TABLE2_RVA: usize = 0x075C_72A8;
    pub const GLOBAL_CHAINED_U64_BUCKETS_RVA: usize = 0x0800_2878;
    pub const GLOBAL_CHAINED_U64_COUNT_RVA: usize = 0x0800_2880;
    pub const MURMUR3_PTR_CAP_RVA: usize = 0x098C_1840;
    pub const MURMUR3_PTR_ENTRIES_RVA: usize = 0x098C_1848;
    pub const MURMUR3_PTR_CS_RVA: usize = 0x098C_1878;
    pub const ENTITY_FADE_BASE2_RVA: usize = 0x0752_89A0;
    pub const ENTITY_FADE_COUNT_RVA: usize = 0x0752_89AC;
    pub const ENTITY_FADE_TABLE_RVA: usize = 0x0752_89B0;
    pub const FRAME_STAMP_RVA: usize = 0x0A94_37AC;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::render`.
pub mod render {
    pub const BIND_SHADER_PARAMS_RVA: usize = 0x04DA_8BD0;
    pub const CLEAR_BOUND_SLOTS_RVA: usize = 0x04DA_9EC0;
    pub const BIND_GFX_TABLES_RVA: usize = 0x0248_C2A0;
    pub const BIND_CMP_TABLES_RVA: usize = 0x0248_C6B0;
    pub const BIND_GFX_TABLES_ALT_RVA: usize = 0x0003_2130;
    pub const BIND_DRAW_VERTEX_STREAMS_RVA: usize = 0x0003_3CC0;
    pub const INDIRECT_DRAW_DISPATCH_RVA: usize = 0x04E3_3E10;
    pub const INDIRECT_DRAW_OFFSET_RVA: usize = 0x0555_E800;

    pub const HEAP_BASE_PTR_RVA: usize = 0x075D_F140;
    pub const INDIRECT_ARG_BUF_RVA: usize = 0x075D_F108;
    pub const RING_BASE_PTR_RVA: usize = 0x075D_F1B8;
    pub const RING_RECORDS_PTR_RVA: usize = 0x075D_F1C0;
    pub const RING_PAGE_SIZE_RVA: usize = 0x075D_F1CC;
    pub const DESC_STRIDE_RVA: usize = 0x075E_7000;
    pub const DESC_GPU_OFFSET_RVA: usize = 0x075E_73B0;
    pub const INDIRECT_CMD_SIG_RVA: usize = 0x075E_75F8;
    pub const DEFAULT_CBV_REG_RVA: usize = 0x0760_E1E2;
    pub const DEVICE_PTR_RVA: usize = 0x0875_9D00;
    pub const TEX_HANDLE_TABLE_RVA: usize = 0x09C3_E108;
    pub const FRAME_STAMP_RVA: usize = 0x0A94_37AC;

    pub const CLEAR_SRV_TRACKED_RVA: usize = 0x0000_4430;
    pub const CLEAR_CBV_TRACKED_RVA: usize = 0x0000_6B10;
    pub const FLUSH_STATE_FULL_RVA: usize = 0x0003_2520;
    pub const CLEAR_SLOTS_PRE_RVA: usize = 0x04E8_AA10;

    pub const GFX_TABLE_FILL_RVA: usize = 0x04D9_EFD0;
    pub const GFX_SRV_DIRTY_HELPER_RVA: usize = 0x04D9_F1F0;
    pub const GFX_CBV_DIRTY_HELPER_RVA: usize = 0x04D9_F500;
    pub const GFX_NULL_SRV_DESCS_RVA: usize = 0x075E_7540;
    pub const GFX_NULL_UAV_DESCS_RVA: usize = 0x075E_7570;
    pub const GFX_NULL_CBV_DESC_RVA: usize = 0x075E_7598;
    pub const CMP_TABLE_FILL_RVA: usize = 0x04EE_C8E0;

    pub const GFX_ENSURE_CMDLIST_RVA: usize = 0x0018_8430;
    pub const CMP_ENSURE_CMDLIST_RVA: usize = 0x0247_4A90;
    pub const GFX_PRE_BIND_RVA: usize = 0x04E3_4010;
    pub const CMP_PRE_BIND_RVA: usize = 0x04DA_6190;
    pub const GFX_ALLOC_SLOW_RVA: usize = 0x04D9_F450;
    pub const CMP_ALLOC_SLOW_RVA: usize = 0x04E3_2460;

    pub const TLS_LAZY_INIT_RVA: usize = 0x055D_B994;
    pub const MESH_CHECK_READY_RVA: usize = 0x04D9_DB40;
    pub const MESH_BIND_GEOM_RVA: usize = 0x0555_EE70;
    pub const PRE_DRAW_NOTIFY_RVA: usize = 0x04F2_2150;
    pub const MAP_VERTEX_SLOT_RVA: usize = 0x0078_B960;
    pub const MAP_VERTEX_SLOT_TABLE_RVA: usize = 0x061E_0270;
    pub const DUMMY_VB_GLOBAL_RVA: usize = 0x09AB_3B70;
    pub const DUMMY_VB_INIT_RVA: usize = 0x043A_4AB0;
    pub const ROOT_CBV0_REMAP_BASE_RVA: usize = 0x09E1_DAC0;
    pub const ROOT_CBV0_REMAP_SIZE_RVA: usize = 0x09E1_DAC8;
    pub const ROOT_CBV0_REMAP_DST_RVA: usize = 0x09E1_DAD0;

    pub const DRAW_VERTEX_STREAMS_VBUF_PATCH0_RVA: usize = 0x0003_3EF9;
    pub const DRAW_VERTEX_STREAMS_VBUF_PATCH1_RVA: usize = 0x0003_433E;
    pub const DRAW_VERTEX_STREAMS_VBUF_PATCH_END_RVA: usize = 0x0003_4342;
}

/// Retail `1.0.2.1` RVAs and verified prologue for `larp-recomp::ring` (`BNT-126`).
pub mod ring {
    /// `.pdata [0x378c0..0x3792c]` (len `0x6c`): `vic_PushDynamicCbvGraphics`.
    pub const PUSH_DYNAMIC_CBV_GFX_RVA: usize = 0x0003_78C0;
    pub const PUSH_DYNAMIC_CBV_GFX_LEN: usize = 0x6C;
    pub const PUSH_DYNAMIC_CBV_GFX_PROLOGUE: &[u8; 24] = &[
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48,
        0x83, 0xEC, 0x30, 0x4C, 0x89, 0xCE, 0x4C, 0x89,
        0xC7, 0x89, 0xD3, 0x49, 0x89, 0xCE, 0x48, 0x81,
    ];
    /// `vic_WriteDynamicCbvRecordGraphics(ctx_ring, reg_code, heap_base, rel_off, len)`.
    pub const WRITE_DYNAMIC_CBV_REC_GFX_RVA: usize = 0x04DA_8E70;
    /// Heap base global read at `+0x37901` (`mov r8, [rip+0x75a7830]`).
    pub const PUSH_CBV_HEAP_BASE_PTR_RVA: usize = 0x075D_F138;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::rt_build`.
pub mod rt_build {
    pub const RVA_BUILD_B: usize = 0x0326_0DB0;
    pub const RVA_LOOP1_HDR: usize = 0x0326_1032;
    pub const RVA_EPILOGUE: usize = 0x0326_1F9D;
    pub const RVA_JUMP_TABLE: usize = 0x0675_6AF4;
    pub const JUMP_TABLE_TARGET_RVAS: [usize; 11] = [
        0x0326_1273,
        0x0326_1273,
        0x0326_12C6,
        0x0326_1330,
        0x0326_1343,
        0x0326_12EC,
        0x0326_12FF,
        0x0326_1326,
        0x0326_1436,
        0x0326_1366,
        0x0326_135C,
    ];

    pub const FN_0003_7930: usize = 0x0003_7930;
    pub const FN_0007_5420: usize = 0x0007_5420;
    pub const FN_0261_DDC0: usize = 0x0261_DDC0;
    pub const FN_0326_0D50: usize = 0x0326_0D50;
    pub const FN_0326_1FB0: usize = 0x0326_1FB0;
    pub const FN_04E3_E310: usize = 0x04E3_E310;
    pub const FN_04E3_E340: usize = 0x04E3_E340;
    pub const FN_04E6_CF90: usize = 0x04E6_CF90;
    pub const FN_04E8_F430: usize = 0x04E8_F430;
    pub const FN_04E9_29D0: usize = 0x04E9_29D0;
    pub const FN_04FA_7A70: usize = 0x04FA_7A70;
    pub const FN_04FA_7A90: usize = 0x04FA_7A90;
    pub const FN_052A_0A00: usize = 0x052A_0A00;
    pub const FN_055D_B994: usize = 0x055D_B994;

    pub const RVA_NEG_ZERO_MASK: usize = 0x05FC_6F10;
    pub const RVA_7C1_73B0: usize = 0x07C1_73B0;
    pub const RVA_7C1_73B4: usize = 0x07C1_73B4;
    pub const RVA_ITEMS_634C: usize = 0x0840_634C;
    pub const RVA_ITEMS_6350: usize = 0x0840_6350;
    pub const RVA_ITEMS_635C: usize = 0x0840_635C;
    pub const RVA_ITEMS_6360: usize = 0x0840_6360;
    pub const RVA_840_6380: usize = 0x0840_6380;
    pub const RVA_840_6388: usize = 0x0840_6388;
    pub const RVA_840_6390: usize = 0x0840_6390;
    pub const RVA_840_6398: usize = 0x0840_6398;
    pub const RVA_840_63A0: usize = 0x0840_63A0;
    pub const RVA_840_63A8: usize = 0x0840_63A8;
    pub const RVA_840_63C2: usize = 0x0840_63C2;
    pub const RVA_840_63C6: usize = 0x0840_63C6;
    pub const RVA_840_63C8: usize = 0x0840_63C8;
    pub const RVA_840_63CC: usize = 0x0840_63CC;
    pub const RVA_840_63CE: usize = 0x0840_63CE;
    pub const RVA_840_6440: usize = 0x0840_6440;
    pub const RVA_840_C814: usize = 0x0840_C814;
    pub const RVA_SWISS_B: usize = 0x0840_D850;
    pub const RVA_SWISS_A: usize = 0x0840_D870;
    pub const RVA_ITEMS_D894: usize = 0x0840_D894;
    pub const RVA_ITEMS_D898: usize = 0x0840_D898;
    pub const RVA_TABLE_IDX: usize = 0x0840_D8A8;
    pub const RVA_840_D8D0: usize = 0x0840_D8D0;
    pub const RVA_FLAG_D8E1: usize = 0x0840_D8E1;
    pub const RVA_FLAG_D8E3: usize = 0x0840_D8E3;
    pub const RVA_FLAG_D8E4: usize = 0x0840_D8E4;
    pub const RVA_DISP_D8F0: usize = 0x0840_D8F0;
    pub const RVA_DISP_D8F4: usize = 0x0840_D8F4;
    pub const RVA_PSO_L1_OBJ: usize = 0x0840_DAA8;
    pub const RVA_PSO_FIX_OBJ: usize = 0x0840_DAB0;
    pub const RVA_PSO_L1_IDX: usize = 0x0840_DAB8;
    pub const RVA_PSO_FIX_IDX: usize = 0x0840_DAB9;
    pub const RVA_PSO_L4_OBJ: usize = 0x0840_DAC0;
    pub const RVA_PSO_L4_IDX: usize = 0x0840_DAC8;
    pub const RVA_840_DACA: usize = 0x0840_DACA;
    pub const RVA_840_DACC: usize = 0x0840_DACC;
    pub const RVA_840_DACE: usize = 0x0840_DACE;
    pub const RVA_840_DC78: usize = 0x0840_DC78;
    pub const RVA_840_DCB8: usize = 0x0840_DCB8;
    pub const RVA_840_DCC0: usize = 0x0840_DCC0;
    pub const RVA_842_07B0: usize = 0x0842_07B0;
    pub const RVA_842_07B8: usize = 0x0842_07B8;
    pub const RVA_842_07C0: usize = 0x0842_07C0;
    pub const RVA_842_07C8: usize = 0x0842_07C8;
    pub const RVA_842_07D8: usize = 0x0842_07D8;
    pub const RVA_842_07F8: usize = 0x0842_07F8;
    pub const RVA_PSO_L5_OBJ: usize = 0x0856_2680;
    pub const RVA_PSO_L5_IDX: usize = 0x0856_2688;
    pub const RVA_856_268A: usize = 0x0856_268A;
    pub const RVA_856_268C: usize = 0x0856_268C;
    pub const RVA_8D7_A9D0: usize = 0x08D7_A9D0;
    pub const RVA_999_EF14: usize = 0x0999_EF14;

    pub const VTBL_GFX_CTX_RVA: usize = 0x061E_D2C0;
    pub const VTBL_CMP_CTX_RVA: usize = 0x061E_CFC0;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::rt_ring`.
pub mod rt_ring {
    pub const SITE_RVA: usize = 0x0007_58DB;
    pub const CALL_RVA: usize = 0x04E8_ABD0;
    pub const RET_RVA: usize = 0x0007_58E8;
    pub const LOOP_EXIT_JMP_RVA: usize = 0x0007_58B3;
    pub const ZERO_COUNT_EBX_RVA: usize = 0x0007_58D9;
    pub const STORE_NUM_DESCS_RVA: usize = 0x0007_590E;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::spatial`.
pub mod spatial {
    pub const SPATIAL_RADIUS_CULL_RVA: usize = 0x054C_03E0;
    pub const ADVANCE_SPATIAL_GRID_ITER_RVA: usize = 0x04EA_A760;
    pub const BITSET_VTABLE_FN_A_RVA: usize = 0x05EA_FC40;
    pub const BITSET_VTABLE_FN_B_RVA: usize = 0x023C_73D0;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::sync`.
pub mod sync {
    pub const CRIT_SECTION_LOCK_RVA: usize = 0x0000_4B40;
    pub const CRIT_SECTION_UNLOCK_RVA: usize = 0x04D9_DAB0;
    pub const MPMC_PRIORITY_POP_RVA: usize = 0x04D9_D9F0;
    pub const MPMC_PRIORITY_PUSH_RVA: usize = 0x04DA_41A0;
    pub const MPMC_DRAIN_QUEUE_RVA: usize = 0x04D9_D900;
    pub const MARK_STREAMING_BIT_RVA: usize = 0x04D9_ED60;
    pub const MARK_STREAMING_RAW_RVA: usize = 0x04D9_EDF0;
    pub const RWLOCK_ACQ_READ_RVA: usize = 0x0007_16E0;
    pub const RWLOCK_ACQ_WRITE_RVA: usize = 0x000F_D6E0;
    pub const RWLOCK_REL_READ_RVA: usize = 0x002C_59F0;
    pub const RWLOCK_REL_WRITE_RVA: usize = 0x0046_5670;
    pub const RWLOCK_REL_SHARED_DIRECT_RVA: usize = 0x0032_3580;
    pub const WAIT_GFX_FLUSH_RVA: usize = 0x0003_7A50;

    pub const INIT_TLS_TID_RVA: usize = 0x010D_65A0;
    pub const CRIT_SECTION_WAIT_RVA: usize = 0x00A7_C330;
    pub const CRIT_SECTION_WAKE_RVA: usize = 0x0001_9C50;
    pub const RWLOCK_GET_TID_RVA: usize = 0x0000_63F0;
    pub const WAIT_EVENT_ACQ_SLOW_RVA: usize = 0x0000_6180;
    pub const WAIT_EVENT_REL_SLOW_RVA: usize = 0x0000_62D0;
    pub const GFX_FLUSH_EVENT_TABLE_RVA: usize = 0x075D_EFC0;
    pub const GFX_FLUSH_WAIT_OBJ_RVA: usize = 0x002A_1BE0;
    pub const STREAMING_MGR_PTR_RVA: usize = 0x0764_B240;
    pub const MPMC_DRAIN_ITEM_RVA: usize = 0x0000_4330;
    pub const MURMUR3_PTR_CS_RVA: usize = 0x098C_1878;
}

/// Retail `1.0.2.1` RVAs used by `larp-recomp::title_jobs`.
pub mod title_jobs {
    pub const FIND_KEY_INDEX_RVA: usize = 0x0004_7DC0;
    pub const EMPTY_BUCKET_TABLE_RVA: usize = 0x055A_E100;
    pub const RELEASE_DEPENDANTS_RVA: usize = 0x04E5_3AD0;
}

/// Retail `1.0.2.1` RVAs and verified prologues for Opt-Loop Wave 33 Guest RAGE
/// clean-room detours (`larp-recomp::ext_find` and `larp-recomp::bucket_filter`).
///
/// Note: `#12` (`0x0550_C7C0..0x0550_D261`, 2,721 B voxel SDF grid) is deferred
/// cleanly until dedicated build + golden-image validation can verify all SIMD
/// lanes (`vrsqrtps`/`vrcpps`/`vhaddps`, overflow eviction, `0x04DB_CE00` fence
/// paths, and `0x0852_7C30` lock-ring aliasing for any dirty-cell shadow cache).
pub mod opt_w33 {
    /// `#4+#21`: `fwExtensionList::find` (`0x0507_05D0..0x0507_060B`, 60 B leaf, NO `.pdata`).
    pub mod ext_find {
        use crate::PrologueByte;

        pub const RVA: usize = 0x0507_05D0;
        pub const BODY_LEN: usize = 0x3C;

        /// Exact 19-byte entry prologue (zero RIP-relative displacements, zero TLS bytes):
        /// `mov rax, [rcx+0x10]; mov r8d, 1; shlx r8, r8, rdx; shr rax, 0x1f`.
        pub const PROLOGUE: &[u8; 19] = &[
            0x48, 0x8B, 0x41, 0x10,
            0x41, 0xB8, 0x01, 0x00, 0x00, 0x00,
            0xC4, 0x42, 0xE9, 0xF7, 0xC0,
            0x48, 0xC1, 0xE8, 0x1F,
        ];

        pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
            0x48, 0x8B, 0x41, 0x10,
            0x41, 0xB8, 0x01, 0x00, 0x00, 0x00,
            0xC4, 0x42, 0xE9, 0xF7, 0xC0,
            0x48, 0xC1, 0xE8, 0x1F,
        ];
    }

    /// `#15`: filtered draw-bucket dispatch (`0x0013_9BB0..0x0013_9F96`, 998 B, `.pdata`).
    pub mod bucket_filter {
        use crate::PrologueByte;

        pub const RVA: usize = 0x0013_9BB0;
        pub const PDATA_BEGIN: u32 = 0x0013_9BB0;
        pub const PDATA_END: u32 = 0x0013_9F96;
        pub const PDATA_UNWIND: u32 = 0x067A_0F40;
        pub const BODY_LEN: usize = (PDATA_END - PDATA_BEGIN) as usize;

        /// Retail lazy TLS init helper invoked when `[tls + 0x08] == 0`.
        pub const TLS_LAZY_INIT_RVA: usize = crate::rvadb::recomp::alloc::TLS_INIT_HELPER_RVA;
        /// Retail `tls + 0x76c` swap/restore helpers inlined via `current_title_tls_block()`.
        pub const TLS_FLAG_SWAP_RVA: usize = 0x000C_4DE0;
        pub const TLS_FLAG_RESTORE_RVA: usize = 0x04F5_DA20;
        /// Jump table (`pass_idx <= 7`, 8 signed `i32` offsets relative to table base).
        pub const JUMP_TABLE_RVA: usize = 0x0674_FBAC;

        /// Exact 26-byte entry prologue (zero RIP-relative displacements; BOLT-safe):
        /// `push r15..rbx; sub rsp, 0x88; mov eax, [rsp+0x108]`.
        pub const PROLOGUE_MASK: &[PrologueByte] = crate::exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
            0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00,
            0x8B, 0x84, 0x24, 0x08, 0x01, 0x00, 0x00,
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::{opt_w33, ring};

    #[test]
    fn opt_w33_prologue_and_span_tables_are_consistent() {
        assert_eq!(opt_w33::ext_find::PROLOGUE.len(), 19);
        assert_eq!(opt_w33::ext_find::PROLOGUE_MASK.len(), 19);
        assert_eq!(opt_w33::ext_find::BODY_LEN, 60);
        assert_eq!(opt_w33::bucket_filter::BODY_LEN, 998);
        assert_eq!(opt_w33::bucket_filter::PROLOGUE_MASK.len(), 26);
        assert_eq!(opt_w33::bucket_filter::TLS_LAZY_INIT_RVA, 0x055D_B994);
        assert_eq!(ring::PUSH_DYNAMIC_CBV_GFX_PROLOGUE.len(), 24);
        assert_eq!(ring::PUSH_DYNAMIC_CBV_GFX_LEN, 0x6C);
    }
}
