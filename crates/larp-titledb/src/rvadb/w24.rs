//! Retail `1.0.2.1` Wave 24 / `NS3-8.1` / `NS3-8.2` / `NS3-7.3` RVAs,
//! verified instruction bytes, and replacement payloads.
//!
//! Kept strictly under `crates/larp-titledb/` so `apps/larp/` and
//! `crates/larp-loader/` stay at `architecture_lint` `0/0/0`.
//!
//! Sources (all verified against retail `game_scarlett_master.exe` `1.0.2.1`
//! BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`):
//! - [`ray_scene_rest`]: `20-tequila 8b057b40` (`GPL-3.0-or-later`, via COROQ)
//! - [`rt_local_shadows`]: clean-room retail `1.0.2.1` `#30` linear RT local shadows
//! - [`taa2_entity_mask`]: clean-room retail `1.0.2.1` `#32(2)` scaled TAA2 EntityMask
//! - [`series_s_heap`]: `46-ravana c29bb994` (`GPL-3.0-or-later`)
//! - [`frame_number`]: clean-room `44-lumegx PR #320` (`72e1d6a`)
//! - [`nitrous_horn`]: `109-jf 3dc1924` (`GPL-3.0-or-later`, nitrous & KERS horn split)
//! - [`low_rt_corners`]: `20-tequila f98d88b1` (`GPL-3.0-or-later`, via `Ememas07/tequila ff6eb5b0`)

/// `NS3-8.2 #6a` (`20-tequila 8b057b40`, `GPL-3.0-or-later`): when ray tracing is
/// off, skip the per-frame ray-scene preparation task (`+0x16EF290`) by taking
/// the engine's own short menu path and returning `false` for its private queue.
pub mod ray_scene_rest {
    /// `.pdata [0x93cd30..0x93cdb4]`: `mov ecx, ebx` -> `xor ecx, ecx`.
    pub const IN_FULL_RVA: usize = 0x0093_CD9A;
    pub const IN_FULL_ORIG: [u8; 2] = [0x89, 0xD9];
    pub const IN_FULL_PATCH: [u8; 2] = [0x31, 0xC9];

    /// Immediately follows `IN_FULL_RVA`: `call 0x016E_F290`.
    pub const IN_FULL_CALL_RVA: usize = 0x0093_CD9C;
    pub const IN_FULL_CALL_ORIG: [u8; 5] = [0xE8, 0xEF, 0x24, 0xDB, 0x00];
    pub const TASK_FN_RVA: usize = 0x016E_F290;

    /// `.pdata [0x16ef290..0x16f2b5e]`: `test cl, cl; je +0x28cf` short menu path.
    pub const TASK_SHORT_RVA: usize = 0x016E_F2FD;
    pub const TASK_SHORT_ORIG: [u8; 8] = [0x84, 0xC9, 0x0F, 0x84, 0xCF, 0x28, 0x00, 0x00];

    /// `.pdata [0x325ed20..0x325f6c0]`: `call 0x01F9_1A00` -> `xor eax, eax; nop3`.
    pub const OWN_QUEUE_RVA: usize = 0x0325_EDD8;
    pub const OWN_QUEUE_ORIG: [u8; 5] = [0xE8, 0x23, 0x2C, 0xD3, 0xFE];
    pub const OWN_QUEUE_PATCH: [u8; 5] = [0x31, 0xC0, 0x0F, 0x1F, 0x00];
    pub const OWN_QUEUE_CALLEE_RVA: usize = 0x01F9_1A00;

    /// Stores `al` into `OWN_QUEUE_GLOBAL_RVA` (`0x0840_D8B2`).
    pub const OWN_QUEUE_STORE_RVA: usize = 0x0325_EDE1;
    pub const OWN_QUEUE_STORE_ORIG: [u8; 6] = [0x88, 0x05, 0xCB, 0xEA, 0x1A, 0x05];
    pub const OWN_QUEUE_GLOBAL_RVA: usize = 0x0840_D8B2;
}

/// `NS3-8.1 #7b` (clean-room retail `1.0.2.1` `#30`): keep `g_bRTLocalShadows = 1`
/// when `rt_local_shadows` is above Low, skip setting `g_bRTConstantCostShadows`
/// (`8x8` packed penumbra tiles that material shaders read as linear `0..255`),
/// and clear `g_bRTHairShadowMask` using `cl == 0`.
pub mod rt_local_shadows {
    /// Boot initializer `.pdata [0x5b28110..0x5b2815b]`.
    pub const BOOT_FN_RVA: usize = 0x05B2_8110;
    /// `xor ecx, ecx`, proving `cl == 0` along the path to `CONST_COST_AND_HAIR_RVA`.
    pub const XOR_ECX_RVA: usize = 0x05B2_8125;
    pub const XOR_ECX_ORIG: [u8; 2] = [0x31, 0xC9];

    /// `mov [g_bRTConstantCostShadows], al; mov [g_bRTHairShadowMask], al`.
    pub const CONST_COST_AND_HAIR_RVA: usize = 0x05B2_814D;
    pub const CONST_COST_AND_HAIR_ORIG: [u8; 12] = [
        0x88, 0x05, 0xD6, 0x1A, 0x23, 0x03, // mov [0x08d59c29], al
        0x88, 0x05, 0x87, 0x29, 0x25, 0x03, // mov [0x08d7aae0], al
    ];
    /// `nop x6; mov [g_bRTHairShadowMask], cl` (`cl == 0`).
    pub const CONST_COST_AND_HAIR_PATCH: [u8; 12] = [
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, // keep g_bRTConstantCostShadows == 0
        0x88, 0x0D, 0x87, 0x29, 0x25, 0x03, // mov [0x08d7aae0], cl
    ];

    pub const FLAG_LOCAL_SHADOWS_RVA: usize = 0x08D5_9C28;
    pub const FLAG_CONST_COST_RVA: usize = 0x08D5_9C29;
    pub const FLAG_HAIR_SHADOW_MASK_RVA: usize = 0x08D7_AAE0;
}

/// `NS3-8.1 #7c` (clean-room retail `1.0.2.1` `#32(2)`): when render resolution
/// differs from display resolution (`is_render_ne_display() != 0`), route TAA2
/// EntityMask through the full resolution-aware pass (`0x028F_0D50`) instead of
/// clipping inline stores into render-res scratch UAVs.
pub mod taa2_entity_mask {
    /// `TAA2::Dispatch` `.pdata [0x28f1ea0..0x28f3d1c]`.
    pub const DISPATCH_FN_RVA: usize = 0x028F_1EA0;

    /// Leaf helper returning `al = 1` when render size != display size.
    pub const IS_RENDER_NE_DISPLAY_RVA: usize = 0x0575_A620;
    pub const IS_RENDER_NE_DISPLAY_ORIG: [u8; 30] = [
        0x8B, 0x05, 0xD2, 0x46, 0x2A, 0x04, 0x8B, 0x0D, 0x30, 0x1F, 0x88, 0x03, 0x33, 0x05, 0x26,
        0x1F, 0x88, 0x03, 0x33, 0x0D, 0xC4, 0x46, 0x2A, 0x04, 0x09, 0xC1, 0x0F, 0x95, 0xC0, 0xC3,
    ];

    pub const BIND_COMMON_AND_MASK_RVA: usize = 0x0127_5C30;
    pub const COPY_ENTITY_MASK_RVA: usize = 0x028F_1360;
    pub const RUN_FULL_ENTITY_MASK_RVA: usize = 0x028F_0D50;
    pub const ALLOC_INLINE_CB_RVA: usize = 0x04E3_D460;
    pub const BIND_INLINE_CB_RVA: usize = 0x04DA_8E20;
    pub const EM_UAV_SLOT0_RVA: usize = 0x07B9_93D6;
    pub const EM_UAV_SLOT1_RVA: usize = 0x07B9_93E0;

    /// Site 1: `movzx eax, byte ptr [rsp+0x180]; mov [rdi+0x100], eax` (14 bytes).
    pub const SITE1_RVA: usize = 0x028F_1FF4;
    pub const SITE1_RESUME_RVA: usize = 0x028F_2002;
    pub const SITE1_ORIG: [u8; 14] = [
        0x0F, 0xB6, 0x84, 0x24, 0x80, 0x01, 0x00, 0x00, 0x89, 0x87, 0x00, 0x01, 0x00, 0x00,
    ];

    /// Site 2: `call 0x0127_5C30` (5 bytes).
    pub const SITE2_RVA: usize = 0x028F_356B;
    pub const SITE2_RESUME_RVA: usize = 0x028F_3570;
    pub const SITE2_ORIG: [u8; 5] = [0xE8, 0xC0, 0x26, 0x98, 0xFE];

    /// Site 3: `call 0x028F_1360` (5 bytes).
    pub const SITE3_RVA: usize = 0x028F_3B30;
    pub const SITE3_RESUME_RVA: usize = 0x028F_3B35;
    pub const SITE3_ORIG: [u8; 5] = [0xE8, 0x2B, 0xD8, 0xFF, 0xFF];
}

/// `NS3-8.1 #8c` (`46-ravana c29bb994`, `GPL-3.0-or-later`): Series S vs X main
/// graphics heap table entries in `.rdata` and the OOM assertion RVA.
///
/// Note: ButterCream's `hooks::capacities` lifts both entries to
/// `WC_HEAP = 0xF000_0000` (3,840 MiB demand-committed); the `poolfix` floor
/// helper preserves any size `>= SERIES_X_HEAP_BYTES`.
pub mod series_s_heap {
    pub const SERIES_S_HEAP_RVA: usize = 0x0618_6268;
    pub const SERIES_X_HEAP_RVA: usize = 0x0618_62B8;
    pub const SERIES_S_HEAP_BYTES: u64 = 1_277 << 20;
    pub const SERIES_X_HEAP_BYTES: u64 = 2_199 << 20;
    /// `.pdata [0x2219620..0x2219662]`: `int3` when main graphics heap is full.
    pub const HEAP_OOM_ASSERT_RVA: usize = 0x0221_9650;
    /// Minimum physical host RAM required to lift Series S's retail heap floor.
    pub const MIN_HOST_RAM_GIB: u64 = 16;
}

/// `NS3-8.1 #10` (clean-room `44-lumegx PR #320` `72e1d6a`): when the title's
/// built-in TAA flag (`g_taa`) is off under an external temporal upscaler, the
/// title's shader frame-number getter returns `0` every frame, freezing dither
/// fade patterns (e.g. distant trees) into a static dot grid. Advancing modulo
/// `DITHER_PERIOD` (`lcm(9, 64) == 576`) from `g_frame_index` restores temporal
/// dithering without touching `apps/larp/src/hooks.rs`.
pub mod frame_number {
    /// `.pdata [0x4e58110..0x4e581b8]`: `push rsi; sub rsp, 0x20`.
    pub const FN_RVA: usize = 0x04E5_8110;
    pub const FN_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20];
    /// Immediately follows `FN_ENTRY`: `cmp byte ptr [rip + disp32], 1`.
    pub const FN_CMP_TAA_RVA: usize = 0x04E5_8115;
    pub const FN_CMP_TAA_ORIG: [u8; 7] = [0x80, 0x3D, 0x2C, 0xE5, 0xCE, 0x05, 0x01];
    /// `.data` BSS byte: `1` when the title's built-in TAA is active.
    pub const G_TAA_RVA: usize = 0x0AB4_6648;
    /// `.data` `u64` global (`cs:g_frame_index`, read by `post_frame_token`).
    pub const G_FRAME_INDEX_RVA: usize = 0x06CE_E308;
    /// Least common multiple of the title shaders' 9- and 64-step dither cycles.
    pub const DITHER_PERIOD: u32 = 576;
}

/// `NS3-8.13D` (`109-jf 3dc1924`, `GPL-3.0-or-later`): player horn handler
/// query asking whether the horn is already sounding before triggering boost
/// (nitrous or KERS). Redirecting this single `call rel32` lets the horn key
/// answer `true` (honk only), the nitrous key answer `false` (boost), and a
/// physical controller keep the title's own answer.
pub mod nitrous_horn {
    /// Inside player horn handler: `call ENTITY_FLAG_RVA`.
    pub const HORN_HANDLER_ASKS_RVA: usize = 0x0382_2418;
    /// `e8 83 41 b9 01` -> `0x053B_65A0`.
    pub const HORN_HANDLER_ASKS_ORIG: [u8; 5] = [0xE8, 0x83, 0x41, 0xB9, 0x01];
    /// `EntityFlag(entity: *const u8, flag: u32) -> u32`.
    pub const ENTITY_FLAG_RVA: usize = 0x053B_65A0;
    pub const ENTITY_FLAG_ENTRY: [u8; 8] = [0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x85, 0xC9];
    /// Flag id queried for "horn is sounding already".
    pub const HORN_SOUNDS_FLAG: u32 = 0x12;

    /// `_HAS_NITROUS`'s work call sites and helpers (`TANKS_PART` covers both nitrous `+0xa8` and KERS `+0xb4`).
    pub const HAS_NITROUS_CALL_RVA: usize = 0x04A8_819E;
    pub const HAS_NITROUS_CALL_ORIG: [u8; 5] = [0xE8, 0x2D, 0x13, 0x02, 0x00];
    pub const HAS_NITROUS_WORK_RVA: usize = 0x04AA_94D0;
    pub const HAS_NITROUS_ENTITY_CALL_RVA: usize = 0x04AA_94EF;
    pub const HAS_NITROUS_ENTITY_CALL_ORIG: [u8; 5] = [0xE8, 0x5C, 0xBB, 0x28, 0xFC];
    pub const ENTITY_OF_RVA: usize = 0x00D3_5050;
    pub const HAS_NITROUS_PART_CALL_RVA: usize = 0x04AA_94FF;
    pub const HAS_NITROUS_PART_CALL_ORIG: [u8; 5] = [0xE8, 0x9C, 0xDD, 0x5A, 0x00];
    pub const TANKS_PART_RVA: usize = 0x0505_72A0;
    /// Offsets inside the tanks part for nitrous (`+0xa8`) and KERS (`+0xb4`) full capacities.
    pub const TANK_CAPACITY_OFFSETS: [usize; 2] = [0xA8, 0xB4];
}

/// `NS3-8.2 #6b` (`20-tequila f98d88b1`, `GPL-3.0-or-later`, adapted from
/// `Ememas07/tequila ff6eb5b0`): raise Low-RT (`level == 0`) moving-object
/// corner capacity from `0x10_0000` (1M) to `0x30_0000` (3M, `+40 MiB` VRAM
/// across the 12 B + 2x4 B corner buffers) on `>= 10 GiB` GPUs when RT is on,
/// preventing cars from dropping out of puddle reflections under busy traffic.
///
/// Patched at the `LOW_IMM_RVA` immediate inside `SETUP_FN_RVA` (strictly
/// disjoint from `rt_bvh_heap`'s `0x0325_E79D` / `0x0325_E7DA` sites and from
/// `p78_parallel`'s `LOCK_ITEMS` wrapper around `TAKE_CORNERS_RVA`).
pub mod low_rt_corners {
    /// `RtSetQualityTierBudgets(level)` entry (same retail function as `rt_bvh_heap`).
    pub const SETUP_FN_RVA: usize = 0x0325_E740;
    /// Single call site to `SETUP_FN_RVA`: `call 0x0325_E740`.
    pub const SETUP_CALL_RVA: usize = 0x00BF_B0D8;
    pub const SETUP_CALL_ORIG: [u8; 5] = [0xE8, 0x63, 0x36, 0x66, 0x02];

    /// `.bss` `u32` frame cap for moving-object corners and running per-frame count.
    pub const CORNERS_ROOM_RVA: usize = 0x0842_07DC;
    pub const CORNERS_TAKEN_RVA: usize = 0x0840_D90C;
    /// `TAKE_CORNERS(corners, geometries) -> bool` (wrapped by `p78_parallel` `LOCK_ITEMS`).
    pub const TAKE_CORNERS_RVA: usize = 0x0007_51C0;
    pub const TAKE_CORNERS_ORIG: [u8; 22] = [
        0x03, 0x0D, 0x46, 0x87, 0x39, 0x08, // add ecx, [CORNERS_TAKEN_RVA]
        0x8B, 0x05, 0x10, 0xB6, 0x3A, 0x08, // mov eax, [CORNERS_ROOM_RVA]
        0x39, 0xC1, // cmp ecx, eax
        0x76, 0x08, // jbe +8
        0x89, 0x05, 0x36, 0x87, 0x39, 0x08, // mov [CORNERS_TAKEN_RVA], eax
    ];

    /// Retail Low-RT (`level 0`) and Medium/High-RT (`level 1|2`) corner caps.
    pub const LOW_CORNERS: u32 = 0x10_0000;
    pub const MEDIUM_CORNERS: u32 = 0x30_0000;
    /// Bytes per moving-object corner across the two buffers allocated after `SETUP`.
    pub const CORNER_BYTES_PER_ENTRY: u64 = 12 + 4 + 4;
    /// Minimum dedicated VRAM required to enable the `+40 MiB` Low-RT corner lift.
    pub const MIN_VRAM_BYTES: u64 = 10 << 30;

    /// Inside `SETUP_FN_RVA`: `mov dword ptr [CORNERS_ROOM_RVA], 0x10_0000` -> `0x30_0000`.
    pub const LOW_IMM_RVA: usize = 0x0325_E759;
    pub const LOW_IMM_ORIG: [u8; 10] = [0xC7, 0x05, 0x79, 0x20, 0x1C, 0x05, 0x00, 0x00, 0x10, 0x00];
    pub const LOW_IMM_PATCH: [u8; 10] = [0xC7, 0x05, 0x79, 0x20, 0x1C, 0x05, 0x00, 0x00, 0x30, 0x00];

    /// Inside `SETUP_FN_RVA`: Medium/High `mov dword ptr [CORNERS_ROOM_RVA], 0x30_0000`.
    pub const MEDIUM_IMM_RVA: usize = 0x0325_E7D0;
    pub const MEDIUM_IMM_ORIG: [u8; 10] =
        [0xC7, 0x05, 0x02, 0x20, 0x1C, 0x05, 0x00, 0x00, 0x30, 0x00];

    /// Buffer allocations consuming `CORNERS_ROOM_RVA` immediately after `SETUP_CALL_RVA`.
    pub const ALLOC_BUF0_RVA: usize = 0x00BF_B18E;
    pub const ALLOC_BUF0_ORIG: [u8; 6] = [0x8B, 0x15, 0x48, 0x56, 0x82, 0x07];
    pub const ALLOC_BUF1_RVA: usize = 0x00BF_B1FC;
    pub const ALLOC_BUF1_ORIG: [u8; 6] = [0x8B, 0x1D, 0xDA, 0x55, 0x82, 0x07];

    /// Counter load/store sites updating `CORNERS_TAKEN_RVA`.
    pub const COUNT_LOAD_RVA: usize = 0x04EE_032A;
    pub const COUNT_LOAD_ORIG: [u8; 6] = [0x8B, 0x3D, 0xDC, 0xD5, 0x52, 0x03];
    pub const COUNT_STORE_RVA: usize = 0x04EE_03B0;
    pub const COUNT_STORE_ORIG: [u8; 9] = [0x03, 0x7E, 0x1C, 0x89, 0x3D, 0x53, 0xD5, 0x52, 0x03];

    /// Complete fail-closed retail `1.0.2.1` byte-verification set checked before patching.
    pub const VERIFY_SITES: &[(usize, &[u8])] = &[
        (SETUP_CALL_RVA, &SETUP_CALL_ORIG),
        (LOW_IMM_RVA, &LOW_IMM_ORIG),
        (MEDIUM_IMM_RVA, &MEDIUM_IMM_ORIG),
        (ALLOC_BUF0_RVA, &ALLOC_BUF0_ORIG),
        (ALLOC_BUF1_RVA, &ALLOC_BUF1_ORIG),
        (TAKE_CORNERS_RVA, &TAKE_CORNERS_ORIG),
        (COUNT_LOAD_RVA, &COUNT_LOAD_ORIG),
        (COUNT_STORE_RVA, &COUNT_STORE_ORIG),
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::retail_va;

    fn decode_rip_target(insn_rva: usize, insn_len: usize, disp_bytes: [u8; 4]) -> usize {
        let disp = i32::from_le_bytes(disp_bytes) as isize;
        insn_rva
            .wrapping_add(insn_len)
            .wrapping_add_signed(disp)
    }

    #[test]
    fn ray_scene_rest_rel32_and_rip_targets_match_retail() {
        let call_disp = ray_scene_rest::IN_FULL_CALL_ORIG[1..5].try_into().unwrap();
        assert_eq!(
            decode_rip_target(ray_scene_rest::IN_FULL_CALL_RVA, 5, call_disp),
            ray_scene_rest::TASK_FN_RVA
        );
        let q_disp = ray_scene_rest::OWN_QUEUE_ORIG[1..5].try_into().unwrap();
        assert_eq!(
            decode_rip_target(ray_scene_rest::OWN_QUEUE_RVA, 5, q_disp),
            ray_scene_rest::OWN_QUEUE_CALLEE_RVA
        );
        let store_disp = ray_scene_rest::OWN_QUEUE_STORE_ORIG[2..6].try_into().unwrap();
        assert_eq!(
            decode_rip_target(ray_scene_rest::OWN_QUEUE_STORE_RVA, 6, store_disp),
            ray_scene_rest::OWN_QUEUE_GLOBAL_RVA
        );
        assert_eq!(ray_scene_rest::IN_FULL_RVA + 2, ray_scene_rest::IN_FULL_CALL_RVA);
        assert_eq!(retail_va(ray_scene_rest::TASK_FN_RVA), 0x1_416E_F290);
    }

    #[test]
    fn rt_local_shadows_patch_preserves_rip_target_and_clears_const_cost() {
        assert_eq!(&rt_local_shadows::CONST_COST_AND_HAIR_PATCH[..6], &[0x90; 6]);
        assert_eq!(&rt_local_shadows::CONST_COST_AND_HAIR_PATCH[6..8], &[0x88, 0x0D]);
        let d0 = rt_local_shadows::CONST_COST_AND_HAIR_ORIG[2..6]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(rt_local_shadows::CONST_COST_AND_HAIR_RVA, 6, d0),
            rt_local_shadows::FLAG_CONST_COST_RVA
        );
        let d1_orig: [u8; 4] = rt_local_shadows::CONST_COST_AND_HAIR_ORIG[8..12]
            .try_into()
            .unwrap();
        let d1_patch: [u8; 4] = rt_local_shadows::CONST_COST_AND_HAIR_PATCH[8..12]
            .try_into()
            .unwrap();
        assert_eq!(d1_orig, d1_patch);
        assert_eq!(
            decode_rip_target(rt_local_shadows::CONST_COST_AND_HAIR_RVA + 6, 6, d1_patch),
            rt_local_shadows::FLAG_HAIR_SHADOW_MASK_RVA
        );
    }

    #[test]
    fn taa2_entity_mask_sites_and_call_targets_match_retail() {
        assert_eq!(
            taa2_entity_mask::SITE1_RVA + taa2_entity_mask::SITE1_ORIG.len(),
            taa2_entity_mask::SITE1_RESUME_RVA
        );
        assert_eq!(
            taa2_entity_mask::SITE2_RVA + taa2_entity_mask::SITE2_ORIG.len(),
            taa2_entity_mask::SITE2_RESUME_RVA
        );
        assert_eq!(
            taa2_entity_mask::SITE3_RVA + taa2_entity_mask::SITE3_ORIG.len(),
            taa2_entity_mask::SITE3_RESUME_RVA
        );
        let s2 = taa2_entity_mask::SITE2_ORIG[1..5].try_into().unwrap();
        assert_eq!(
            decode_rip_target(taa2_entity_mask::SITE2_RVA, 5, s2),
            taa2_entity_mask::BIND_COMMON_AND_MASK_RVA
        );
        let s3 = taa2_entity_mask::SITE3_ORIG[1..5].try_into().unwrap();
        assert_eq!(
            decode_rip_target(taa2_entity_mask::SITE3_RVA, 5, s3),
            taa2_entity_mask::COPY_ENTITY_MASK_RVA
        );
    }

    #[test]
    fn series_s_heap_and_frame_number_constants_match_retail() {
        assert_eq!(series_s_heap::SERIES_X_HEAP_RVA - series_s_heap::SERIES_S_HEAP_RVA, 0x50);
        assert_eq!(series_s_heap::SERIES_S_HEAP_BYTES, 0x4FD0_0000);
        assert_eq!(series_s_heap::SERIES_X_HEAP_BYTES, 0x8970_0000);
        assert_eq!(retail_va(series_s_heap::HEAP_OOM_ASSERT_RVA), 0x1_4221_9650);

        let cmp_disp = frame_number::FN_CMP_TAA_ORIG[2..6].try_into().unwrap();
        assert_eq!(
            decode_rip_target(frame_number::FN_CMP_TAA_RVA, 7, cmp_disp),
            frame_number::G_TAA_RVA
        );
        assert_eq!(frame_number::FN_RVA + frame_number::FN_ENTRY.len(), frame_number::FN_CMP_TAA_RVA);
        assert_eq!(frame_number::DITHER_PERIOD, 9 * 64);
    }

    #[test]
    fn nitrous_horn_call_targets_match_retail() {
        let ask_disp = nitrous_horn::HORN_HANDLER_ASKS_ORIG[1..5]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(nitrous_horn::HORN_HANDLER_ASKS_RVA, 5, ask_disp),
            nitrous_horn::ENTITY_FLAG_RVA
        );
        let work_disp = nitrous_horn::HAS_NITROUS_CALL_ORIG[1..5]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(nitrous_horn::HAS_NITROUS_CALL_RVA, 5, work_disp),
            nitrous_horn::HAS_NITROUS_WORK_RVA
        );
        let ent_disp = nitrous_horn::HAS_NITROUS_ENTITY_CALL_ORIG[1..5]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(nitrous_horn::HAS_NITROUS_ENTITY_CALL_RVA, 5, ent_disp),
            nitrous_horn::ENTITY_OF_RVA
        );
        let part_disp = nitrous_horn::HAS_NITROUS_PART_CALL_ORIG[1..5]
            .try_into()
            .unwrap();
        assert_eq!(
            decode_rip_target(nitrous_horn::HAS_NITROUS_PART_CALL_RVA, 5, part_disp),
            nitrous_horn::TANKS_PART_RVA
        );
        assert_eq!(nitrous_horn::HAS_NITROUS_WORK_RVA + 0x1F, nitrous_horn::HAS_NITROUS_ENTITY_CALL_RVA);
        assert_eq!(nitrous_horn::HAS_NITROUS_WORK_RVA + 0x2F, nitrous_horn::HAS_NITROUS_PART_CALL_RVA);
    }

    #[test]
    fn low_rt_corners_rip_targets_and_patch_match_retail() {
        let call_disp = low_rt_corners::SETUP_CALL_ORIG[1..5].try_into().unwrap();
        assert_eq!(
            decode_rip_target(low_rt_corners::SETUP_CALL_RVA, 5, call_disp),
            low_rt_corners::SETUP_FN_RVA
        );

        let low_disp = low_rt_corners::LOW_IMM_ORIG[2..6].try_into().unwrap();
        assert_eq!(
            decode_rip_target(low_rt_corners::LOW_IMM_RVA, 10, low_disp),
            low_rt_corners::CORNERS_ROOM_RVA
        );
        assert_eq!(&low_rt_corners::LOW_IMM_ORIG[..6], &low_rt_corners::LOW_IMM_PATCH[..6]);
        assert_eq!(
            u32::from_le_bytes(low_rt_corners::LOW_IMM_ORIG[6..10].try_into().unwrap()),
            low_rt_corners::LOW_CORNERS
        );
        assert_eq!(
            u32::from_le_bytes(low_rt_corners::LOW_IMM_PATCH[6..10].try_into().unwrap()),
            low_rt_corners::MEDIUM_CORNERS
        );

        let med_disp = low_rt_corners::MEDIUM_IMM_ORIG[2..6].try_into().unwrap();
        assert_eq!(
            decode_rip_target(low_rt_corners::MEDIUM_IMM_RVA, 10, med_disp),
            low_rt_corners::CORNERS_ROOM_RVA
        );
        assert_eq!(
            u32::from_le_bytes(low_rt_corners::MEDIUM_IMM_ORIG[6..10].try_into().unwrap()),
            low_rt_corners::MEDIUM_CORNERS
        );

        // Disjoint from `larp-loader::rt_bvh_heap` (`0x0325_E79D` Tier 3 and `0x0325_E7DA` Tier 1/2).
        assert!(low_rt_corners::LOW_IMM_RVA + low_rt_corners::LOW_IMM_ORIG.len() <= 0x0325_E79D);
        assert!(low_rt_corners::MEDIUM_IMM_RVA + low_rt_corners::MEDIUM_IMM_ORIG.len() <= 0x0325_E7DA);

        for (rva, bytes) in [
            (low_rt_corners::ALLOC_BUF0_RVA, &low_rt_corners::ALLOC_BUF0_ORIG),
            (low_rt_corners::ALLOC_BUF1_RVA, &low_rt_corners::ALLOC_BUF1_ORIG),
        ] {
            assert_eq!(
                decode_rip_target(rva, 6, bytes[2..6].try_into().unwrap()),
                low_rt_corners::CORNERS_ROOM_RVA
            );
        }

        assert_eq!(
            decode_rip_target(
                low_rt_corners::TAKE_CORNERS_RVA,
                6,
                low_rt_corners::TAKE_CORNERS_ORIG[2..6].try_into().unwrap()
            ),
            low_rt_corners::CORNERS_TAKEN_RVA
        );
        assert_eq!(
            decode_rip_target(
                low_rt_corners::TAKE_CORNERS_RVA + 6,
                6,
                low_rt_corners::TAKE_CORNERS_ORIG[8..12].try_into().unwrap()
            ),
            low_rt_corners::CORNERS_ROOM_RVA
        );
        assert_eq!(
            decode_rip_target(
                low_rt_corners::TAKE_CORNERS_RVA + 16,
                6,
                low_rt_corners::TAKE_CORNERS_ORIG[18..22].try_into().unwrap()
            ),
            low_rt_corners::CORNERS_TAKEN_RVA
        );

        assert_eq!(
            decode_rip_target(
                low_rt_corners::COUNT_LOAD_RVA,
                6,
                low_rt_corners::COUNT_LOAD_ORIG[2..6].try_into().unwrap()
            ),
            low_rt_corners::CORNERS_TAKEN_RVA
        );
        assert_eq!(
            decode_rip_target(
                low_rt_corners::COUNT_STORE_RVA + 3,
                6,
                low_rt_corners::COUNT_STORE_ORIG[5..9].try_into().unwrap()
            ),
            low_rt_corners::CORNERS_TAKEN_RVA
        );

        assert_eq!(
            u64::from(low_rt_corners::MEDIUM_CORNERS - low_rt_corners::LOW_CORNERS)
                * low_rt_corners::CORNER_BYTES_PER_ENTRY,
            40 << 20
        );
        assert_eq!(low_rt_corners::MIN_VRAM_BYTES, 10 << 30);
        assert_eq!(low_rt_corners::VERIFY_SITES.len(), 8);
        assert!(
            low_rt_corners::VERIFY_SITES
                .iter()
                .any(|&(rva, _)| rva == low_rt_corners::TAKE_CORNERS_RVA)
        );
    }
}
