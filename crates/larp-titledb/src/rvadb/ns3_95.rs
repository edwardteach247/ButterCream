//! Retail `1.0.2.1` Wave `NS3-9.5` (`BNT-046`) RVAs, verified instruction
//! bytes, and replacement payloads.
//!
//! Kept strictly under `crates/larp-titledb/` so `crates/larp-hle/` and
//! `apps/larp/` stay at `architecture_lint` `0/0/0`.
//!
//! Sources (all verified against retail `game_scarlett_master.exe` `1.0.2.1`
//! BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`):
//! - [`asked`]: `20-tequila` `origin/main:native/crates/tequila-pc/src/render/asked.rs`
//!   (`GPL-3.0-or-later`; call-site relays only — NEVER patch `0x0193_DE10` entry)
//! - [`tree_fade`]: `20-tequila ab869c2b` (`GPL-3.0-or-later`, Marc Mas)
//! - [`csm_crisp`]: `20-tequila d54775e7` (`GPL-3.0-or-later`, recompdev / Peacerabbit)
//! - [`faster_startup`]: `20-tequila 1327962e` (adapted from Zlizz3R Faster Startup
//!   1.2.0, `MIT`, Copyright (c) 2026 Zlizz3R). **Hard-excludes** `startup_profiles.rs`
//!   `nvapi64.dll` export-table `VirtualProtect` patch.

/// `asked.rs` call-site relays behind the two calls to `tex_create_resource`
/// (`0x0193_DE10`). Never patch `CREATE_RVA`'s entry directly.
pub mod asked {
    /// `bool tex_create_resource(texture, from)` (verify-only, NEVER patch entry).
    pub const CREATE_RVA: usize = 0x0193_DE10;
    pub const CREATE_CODE: [u8; 60] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xE0, 0x00,
        0x00, 0x00, 0x0F, 0xB7, 0x69, 0x0E, 0x48, 0x89, 0xD7, 0x48, 0x89, 0xCE, 0x48, 0x85, 0xD2,
        0x74, 0x3B, 0x48, 0x8B, 0x47, 0x10, 0x48, 0x85, 0xC0, 0x74, 0x0D, 0x48, 0x83, 0x7F, 0x18,
        0x00, 0x74, 0x06, 0xF6, 0x46, 0x10, 0x10, 0x75, 0x02, 0x31, 0xC0, 0x48, 0x89, 0x46, 0x18,
    ];

    /// Call site 0 in the engine's texture factory: `call 0x0193_DE10`.
    pub const CALL_0_RVA: usize = 0x0034_BFFC;
    pub const CALL_0_ORIG: [u8; 5] = [0xE8, 0x0F, 0x1E, 0x5F, 0x01];

    /// Call site 1 in the engine's target factory: `call 0x0193_DE10`.
    pub const CALL_1_RVA: usize = 0x0131_A288;
    pub const CALL_1_ORIG: [u8; 5] = [0xE8, 0x83, 0x3B, 0x62, 0x00];

    /// Both verified `call rel32` sites targeting `CREATE_RVA`.
    pub const CALLS: [(usize, [u8; 5]); 2] = [(CALL_0_RVA, CALL_0_ORIG), (CALL_1_RVA, CALL_1_ORIG)];

    /// Struct field offsets: texture memory pointer, D3D object pointer, and `from` given memory.
    pub const TEX_MEMORY_OFF: usize = 0x18;
    pub const TEX_OBJECT_OFF: usize = 0x20;
    pub const FROM_GIVEN_OFF: usize = 0x10;
}

/// `20-tequila ab869c2b`: lengthen tree imposter-to-3D crossfade from 5 m to 10 m
/// (or optional 15 m) by redirecting `0x035A_40D8` to the retail `.rdata` constant.
pub mod tree_fade {
    /// `vmovss xmm0, dword ptr [r15 + 0x334]` inside `CS_Tree_BatchCull`.
    pub const LOAD_RVA: usize = 0x035A_40D8;
    pub const LOAD_STOCK: [u8; 9] = [0xC4, 0xC1, 0x7A, 0x10, 0x87, 0x34, 0x03, 0x00, 0x00];

    /// Retail `.rdata` `f32` constants `10.0` and `15.0`.
    pub const CONST_10M_RVA: usize = 0x0615_9BD0;
    pub const CONST_15M_RVA: usize = 0x0615_B980;
    pub const CONST_10M_BYTES: [u8; 4] = 10.0f32.to_le_bytes();
    pub const CONST_15M_BYTES: [u8; 4] = 15.0f32.to_le_bytes();

    /// `vmovss xmm0, dword ptr [rip + (CONST_10M - (LOAD + 8))]; nop`
    pub const PATCH_10M: [u8; 9] = [0xC5, 0xFA, 0x10, 0x05, 0xF0, 0x5A, 0xBB, 0x02, 0x90];
    /// `vmovss xmm0, dword ptr [rip + (CONST_15M - (LOAD + 8))]; nop`
    pub const PATCH_15M: [u8; 9] = [0xC5, 0xFA, 0x10, 0x05, 0xA0, 0x78, 0xBB, 0x02, 0x90];
}

/// `20-tequila d54775e7`: keep sun shadows full-res (`CSM_NO_HALFRES`) and prevent
/// crisp shadow tuning from making any cascade coarser than stock (`KEEP_DENSITY`).
pub mod csm_crisp {
    /// Minimum GPU VRAM (GiB) to enable crisp sun shadow upgrades automatically.
    pub const MIN_CRISP_VRAM_GIB: u64 = 10;

    /// Retail `.rdata` directional shadow map resolution table: `[1536, 1280, 2048, 4096]`.
    pub const CSM_RES_TABLE_RVA: usize = 0x063D_EFF8;
    pub const CSM_RES_TABLE_STOCK: [u8; 16] = [
        0x00, 0x06, 0x00, 0x00, // low    = 1536
        0x00, 0x05, 0x00, 0x00, // medium = 1280
        0x00, 0x08, 0x00, 0x00, // high   = 2048
        0x00, 0x10, 0x00, 0x00, // ultra  = 4096
    ];

    /// `ComputeDirectionalShadowRes(out, quality, clamp, half, out_bias)`.
    pub const CSM_RES_RVA: usize = 0x01CE_8BB0;
    pub const CSM_RES_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
    pub const CSM_HIGH_QUALITY: u32 = 2;
    pub const CSM_HIGH_STOCK: u32 = 2048;
    pub const CSM_HIGH_CRISP: u32 = 3072;
    pub const CSM_LAMBDA_CRISP: f32 = 0.78;

    /// `ShouldUseHalfResShadows(mgr) -> bool` (sole caller `0x0146_E483`).
    pub const CSM_HALFRES_RVA: usize = 0x0328_2450;
    pub const CSM_HALFRES_ENTRY: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x58];

    /// `ApplyPSSMSplits(lambda: f32)` and its 5 live `f32` cascade splits global.
    pub const CSM_PSSM_RVA: usize = 0x00CC_1690;
    pub const CSM_PSSM_ENTRY: [u8; 12] = [
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC8, 0x01, 0x00, 0x00,
    ];
    pub const CSM_SPLITS_RVA: usize = 0x084D_DB40;

    /// Tight-bubble Cascade 0 call site: `call LOCAL_BUBBLE_SPHERE_RVA` (`0x002E_E0F0`).
    pub const CSM_TIGHT_C0_CALL_RVA: usize = 0x0098_142E;
    pub const CSM_TIGHT_C0_CALL_ORIG: [u8; 5] = [0xE8, 0xBD, 0xCC, 0x96, 0xFF];

    /// `ComputeBubbleSphere(out_sphere, arg1, arg2) -> u8`.
    pub const LOCAL_BUBBLE_SPHERE_RVA: usize = 0x002E_E0F0;
    pub const LOCAL_BUBBLE_SPHERE_ENTRY: [u8; 10] = [
        0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xE0, 0x00, 0x00, 0x00,
    ];
}

/// `20-tequila 1327962e`: Zlizz3R Faster Startup 1.2.0 (`MIT`, Copyright (c) 2026 Zlizz3R).
///
/// Strictly excludes `startup_profiles.rs` (`nvapi64.dll` export-table `VirtualProtect` patch).
/// Note: `HAND_OVER_RVA` (`0x04E3_10F0`) is shared with `apps/larp/src/hooks.rs`
/// `global_cbuf_upload`; compose via `tequila_retail::faster_startup_should_skip_hand_over`.
pub mod faster_startup {
    pub const POLL_SPIN_US: u128 = 25;
    pub const ACCOUNT_CONFIRM_SIGNAL: u32 = 0x3CCA_F19B;

    /// The 7 verified hook/patch sites from Zlizz3R Faster Startup 1.2.0.
    pub const ACCOUNT_UPDATE_RVA: usize = 0x027E_D280;
    pub const ACCOUNT_UPDATE_ENTRY: [u8; 15] = [
        0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x80, 0xB9, 0x80, 0x00, 0x00, 0x00, 0x01,
    ];

    pub const DEVICE_READY_RVA: usize = 0x0041_E8C0;
    pub const DEVICE_READY_ENTRY: [u8; 12] = [
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE,
    ];

    /// Shared with `rvadb::apps::GLOBAL_CBUF_UPLOAD_RVA` (verify-only in FasterStartup).
    pub const HAND_OVER_RVA: usize = 0x04E3_10F0;
    pub const HAND_OVER_ENTRY: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70];

    pub const SEARCH_RVA: usize = 0x055B_8B50;
    pub const SEARCH_ENTRY: [u8; 12] = [
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCF,
    ];

    pub const FLIGHT_SCENES_RVA: usize = 0x03C1_9150;
    pub const FLIGHT_SCENES_ENTRY: [u8; 10] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x83, 0x79, 0x10, 0x00];

    pub const FLIGHT_CREATE_RVA: usize = 0x04BF_3120;
    pub const FLIGHT_CREATE_ENTRY: [u8; 11] = [
        0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x83, 0x79, 0x10, 0x00,
    ];

    pub const SHADER_READ_RVA: usize = 0x0031_4200;
    pub const SHADER_READ_ENTRY: [u8; 16] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC,
        0x58,
    ];

    /// Supporting retail helpers and globals.
    pub const PLAYER_RVA: usize = 0x027E_D730;
    pub const LOST_CALL_RVA: usize = 0x0264_2FE5;
    pub const LOST_CALL_ORIG: [u8; 5] = [0xE8, 0xD6, 0xB8, 0xDD, 0xFD];
    pub const LOST_RET_RVA: usize = 0x0264_2FEA;
    pub const LOADING_RVA: usize = 0x01F6_A7C0;
    pub const SAME_NAME_RVA: usize = 0x02EB_F810;
    pub const ROOM_RVA: usize = 0x077A_E264;
    pub const SLEEP_THUNK_RVA: usize = 0x0092_ECA0;
    pub const SLEEP_THUNK_CODE: [u8; 7] = [0x48, 0xFF, 0x25, 0xF1, 0x4E, 0xE6, 0x05];

    /// Flight opening-script globals.
    pub const FLIGHT_MANAGER_RVA: usize = 0x0A9E_CAC8;
    pub const FLIGHT_CURRENT_RVA: usize = 0x0800_2EDC;
    pub const FLIGHT_BUSY_RVA: usize = 0x09DD_7D4D;
    pub const FLIGHT_CLOCK_RVA: usize = 0x0A94_3768;

    /// `.pdata`-safe call-site relays to `DEVICE_READY_RVA` (eliminates `#[unsafe(naked)]`).
    pub const IDLE_WAIT_CALLS: [(usize, [u8; 5], usize); 3] = [
        (0x021B_7092, [0xE8, 0x29, 0x78, 0x26, 0xFE], 0x021B_7097),
        (0x021B_75B8, [0xE8, 0x03, 0x73, 0x26, 0xFE], 0x021B_75BD),
        (0x027E_9067, [0xE8, 0x54, 0x58, 0xC3, 0xFD], 0x027E_906C),
    ];

    /// The 8 loading file-polling return-address RVAs (`naps.rs:191-202`).
    pub const POLLS: [usize; 8] = [
        0x01E1_011F,
        0x01E1_018F,
        0x01E1_01D7,
        0x01E1_0287,
        0x01C8_2BA3,
        0x01C8_2C00,
        0x01DE_F27D,
        0x0576_1A6B,
    ];

    /// The 8 `call SLEEP_THUNK_RVA` instructions immediately preceding each `POLLS` return site.
    pub const POLL_CALL_SITES: [(usize, [u8; 5]); 8] = [
        (0x01E1_011A, [0xE8, 0x81, 0xEB, 0xB1, 0xFE]),
        (0x01E1_018A, [0xE8, 0x11, 0xEB, 0xB1, 0xFE]),
        (0x01E1_01D2, [0xE8, 0xC9, 0xEA, 0xB1, 0xFE]),
        (0x01E1_0282, [0xE8, 0x19, 0xEA, 0xB1, 0xFE]),
        (0x01C8_2B9E, [0xE8, 0xFD, 0xC0, 0xCA, 0xFE]),
        (0x01C8_2BFB, [0xE8, 0xA0, 0xC0, 0xCA, 0xFE]),
        (0x01DE_F278, [0xE8, 0x23, 0xFA, 0xB3, 0xFE]),
        (0x0576_1A66, [0xE8, 0x35, 0xD2, 0x1C, 0xFB]),
    ];

    /// Full 20-entry retail `1.0.2.1` integrity verification table (`fast_startup.rs::CHECKS`).
    pub const CHECKS: &[(usize, &[u8])] = &[
        (
            PLAYER_RVA,
            &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0x57, 0xAD, 0xB9, 0xFD, 0x84, 0xC0, 0x74, 0x09],
        ),
        (
            LOST_CALL_RVA,
            &[0xE8, 0xD6, 0xB8, 0xDD, 0xFD, 0x89, 0xC1, 0xB0, 0x02, 0x84, 0xC9, 0x75, 0x0B],
        ),
        (0x021B_7092, &[0xE8, 0x29, 0x78, 0x26, 0xFE, 0x84, 0xC0, 0x75, 0x18]),
        (0x021B_75B8, &[0xE8, 0x03, 0x73, 0x26, 0xFE, 0x84, 0xC0, 0x75, 0x22]),
        (0x027E_9067, &[0xE8, 0x54, 0x58, 0xC3, 0xFD, 0x84, 0xC0, 0x75, 0x18]),
        (0x0041_E8CC, &[0x48, 0x8B, 0x89, 0x90, 0x01, 0x00, 0x00]),
        (
            0x0041_E8FA,
            &[0x89, 0x3C, 0x1E, 0x42, 0x83, 0x7C, 0x36, 0x18, 0x00, 0x0F, 0x95, 0xC0],
        ),
        (0x04E3_10FA, &[0x8B, 0x05, 0x2C, 0x7A, 0xFD, 0x01]),
        (0x00CC_81CD, &[0xC5, 0xF9, 0xD6, 0x05, 0x8B, 0x60, 0xAE, 0x06]),
        (0x04C0_E630, &[0x48, 0x8B, 0x05, 0x91, 0xE4, 0xDD, 0x05]),
        (0x04DA_3590, &[0x8B, 0x05, 0x46, 0xF9, 0x25, 0x03, 0xC3]),
        (0x0276_1077, &[0x8A, 0x05, 0xD0, 0x6C, 0x67, 0x07]),
        (0x01F6_8F41, &[0x8B, 0x05, 0x21, 0xA8, 0x9D, 0x08, 0x2B, 0x05, 0x23, 0xA8, 0x9D, 0x08]),
        (
            SAME_NAME_RVA,
            &[
                0x44, 0x8B, 0x02, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x45, 0x85, 0xC0, 0x74, 0x11, 0x4C,
                0x8B, 0x49, 0x08, 0x45, 0x39, 0x01, 0x75, 0x08, 0x48, 0x8B, 0x01, 0x48, 0x89, 0x10,
                0x31, 0xC0, 0xC3,
            ],
        ),
        (LOADING_RVA, &[0xE9, 0x0B, 0xBB, 0x01, 0x03]),
        (0x04F8_62D0, &[0x83, 0x3D, 0xF9, 0xDB, 0x4C, 0x02, 0x00, 0x0F, 0x95, 0xC0, 0xC3]),
        (0x03C1_9196, &[0x48, 0xB9, 0xB5, 0x48, 0xEB, 0x1E, 0x40, 0x1A, 0x23, 0x57]),
        (0x04BF_318A, &[0x48, 0xB9, 0x78, 0x67, 0x19, 0xB1, 0x4F, 0xC1, 0x60, 0x6E]),
        (0x0031_4240, &[0x4C, 0x8B, 0x2D, 0x29, 0xF7, 0x47, 0x06]),
        (SLEEP_THUNK_RVA, &SLEEP_THUNK_CODE),
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_rel(site: usize, len: usize, disp: [u8; 4]) -> usize {
        site.wrapping_add(len)
            .wrapping_add_signed(i32::from_le_bytes(disp) as isize)
    }

    #[test]
    fn asked_call_sites_decode_to_create_resource() {
        for (site, code) in asked::CALLS {
            assert_eq!(code[0], 0xE8);
            assert_eq!(
                decode_rel(site, 5, code[1..5].try_into().unwrap()),
                asked::CREATE_RVA
            );
        }
    }

    #[test]
    fn tree_fade_rip_patches_target_retail_float_constants() {
        assert_eq!(
            decode_rel(
                tree_fade::LOAD_RVA,
                8,
                tree_fade::PATCH_10M[4..8].try_into().unwrap()
            ),
            tree_fade::CONST_10M_RVA
        );
        assert_eq!(
            decode_rel(
                tree_fade::LOAD_RVA,
                8,
                tree_fade::PATCH_15M[4..8].try_into().unwrap()
            ),
            tree_fade::CONST_15M_RVA
        );
        assert_eq!(tree_fade::PATCH_10M[8], 0x90);
        assert_eq!(tree_fade::PATCH_15M[8], 0x90);
    }

    #[test]
    fn csm_tight_c0_call_decodes_to_bubble_sphere() {
        assert_eq!(csm_crisp::CSM_TIGHT_C0_CALL_ORIG[0], 0xE8);
        assert_eq!(
            decode_rel(
                csm_crisp::CSM_TIGHT_C0_CALL_RVA,
                5,
                csm_crisp::CSM_TIGHT_C0_CALL_ORIG[1..5].try_into().unwrap()
            ),
            csm_crisp::LOCAL_BUBBLE_SPHERE_RVA
        );
    }

    #[test]
    fn faster_startup_calls_and_polls_decode_cleanly() {
        assert_eq!(faster_startup::CHECKS.len(), 20);
        assert_eq!(
            decode_rel(
                faster_startup::LOST_CALL_RVA,
                5,
                faster_startup::LOST_CALL_ORIG[1..5].try_into().unwrap()
            ),
            faster_startup::DEVICE_READY_RVA
        );
        assert_eq!(faster_startup::LOST_CALL_RVA + 5, faster_startup::LOST_RET_RVA);
        for (site, code, ret) in faster_startup::IDLE_WAIT_CALLS {
            assert_eq!(site + 5, ret);
            assert_eq!(
                decode_rel(site, 5, code[1..5].try_into().unwrap()),
                faster_startup::DEVICE_READY_RVA
            );
        }
        for ((site, code), ret) in faster_startup::POLL_CALL_SITES
            .into_iter()
            .zip(faster_startup::POLLS)
        {
            assert_eq!(site + 5, ret);
            assert_eq!(code[0], 0xE8);
            assert_eq!(
                decode_rel(site, 5, code[1..5].try_into().unwrap()),
                faster_startup::SLEEP_THUNK_RVA
            );
        }
    }
}
