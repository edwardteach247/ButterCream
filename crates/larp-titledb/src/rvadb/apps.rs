//! Retail `1.0.2.1` RVA definitions owned by `apps/larp`, `larp-game`, and `larp-native` (`NS3-4.4`).

// ---------------------------------------------------------------------------
// `apps/larp/src/hooks.rs`
// ---------------------------------------------------------------------------

/// `SysDependency::WakeWorkers(pool, count)` (`LARP_JOB_FUTEX`).
pub const SYSDEP_WAKE_WORKERS_RVA: usize = 0x04DA_4240;
/// `SysDependency` job-worker sleep-order repair (`S-04`, `BNT-031` / `BNT-073`,
/// adapted from `02-larpcity 2094185ad` / `PengVIn` `job_workers.rs`, GPL-3.0-or-later).
/// Ends at `0x0221_C3B4`, 5 bytes before [`SYSDEP_WORKER_WAIT_CALL_RVA`] (`0x0221_C3B9`).
pub const SYSDEP_JOB_WAKE_RVA: usize = 0x0221_C381;
/// Original retail `1.0.2.1` 51-byte sequence at [`SYSDEP_JOB_WAKE_RVA`]:
/// checks `[rdi+0x30]` (helped pool) before `xor eax, eax; xchg [rsi+0x10], eax`.
pub const SYSDEP_JOB_WAKE_OLD: [u8; 51] = [
    0x48, 0x8B, 0x4F, 0x30, 0x48, 0x85, 0xC9, 0x74, 0x0E, 0xE8, 0x61, 0x16, 0xB8, 0x02, 0x48,
    0x85, 0xC0, 0x0F, 0x85, 0xD2, 0xFE, 0xFF, 0xFF, 0x31, 0xC0, 0x87, 0x46, 0x10, 0x48, 0x89,
    0xF9, 0xE8, 0x4B, 0x16, 0xB8, 0x02, 0x48, 0x85, 0xC0, 0x74, 0x0F, 0x48, 0x89, 0xC3, 0xC7,
    0x46, 0x10, 0x01, 0x00, 0x00, 0x00,
];
/// Repaired 51-byte sequence at [`SYSDEP_JOB_WAKE_RVA`]:
/// moves `xor eax, eax; xchg [rsi+0x10], eax` ahead of both helped-pool and own-pool
/// checks; a helped-pool hit branches to `+0x29` (`mov rbx, rax; mov [rsi+0x10], 1`).
pub const SYSDEP_JOB_WAKE_NEW: [u8; 51] = [
    0x31, 0xC0, 0x87, 0x46, 0x10, 0x48, 0x8B, 0x4F, 0x30, 0x48, 0x85, 0xC9, 0x74, 0x0E, 0xE8,
    0x5C, 0x16, 0xB8, 0x02, 0x48, 0x85, 0xC0, 0x0F, 0x85, 0x0D, 0x00, 0x00, 0x00, 0x48, 0x89,
    0xF9, 0xE8, 0x4B, 0x16, 0xB8, 0x02, 0x48, 0x85, 0xC0, 0x74, 0x0F, 0x48, 0x89, 0xC3, 0xC7,
    0x46, 0x10, 0x01, 0x00, 0x00, 0x00,
];
/// `Job_PoolPop(pool)` target called by both checks in [`SYSDEP_JOB_WAKE_OLD`] / [`SYSDEP_JOB_WAKE_NEW`].
pub const SYSDEP_JOB_WAKE_TAKE_RVA: usize = 0x04D9_D9F0;
/// `SysDependency` worker wait `call` site (`LARP_JOB_FUTEX`).
pub const SYSDEP_WORKER_WAIT_CALL_RVA: usize = 0x0221_C3B9;

/// Native ultrawide SDR output mode entry (`ultrawide_output`).
pub const ULTRAWIDE_SDR_MODE_RVA: usize = 0x0615_C100;
/// Native ultrawide temporal upscaler scale float (`ultrawide_output`).
pub const ULTRAWIDE_TEMPORAL_SCALE_RVA: usize = 0x028F_1E7E;
/// UI memory pool budget `mov eax, imm32` (Series S, `ultrawide_output`).
pub const ULTRAWIDE_UI_POOL_SERIES_S_RVA: usize = 0x0247_AD45;
/// UI memory pool budget `mov ecx, imm32` (Series X, `ultrawide_output`).
pub const ULTRAWIDE_UI_POOL_SERIES_X_RVA: usize = 0x0247_AD4A;
/// UI memory pool oversized assertion branch (`ultrawide_output`).
pub const ULTRAWIDE_UI_POOL_SIZE_CHECK_RVA: usize = 0x0247_AF2B;

/// `xmem_readback_item_alloc_dest_q(item)`.
pub const XMEM_READBACK_ITEM_ALLOC_DEST_RVA: usize = 0x0097_99E0;
/// `global_cbuf_upload(ctx, table, buf)`.
pub const GLOBAL_CBUF_UPLOAD_RVA: usize = 0x04E3_10F0;

/// Synthetic test offset used by `ui_pool_tests::settings_copy_reads_the_shared_hud_size`.
pub const TEST_SETTINGS_STAGE_OFFSET: usize = 0x0800_0000;
/// Synthetic table RVA used by `retail_crash_guard_tests` (`retail_va_u64` -> `0x1_4F28_08A0`).
pub const TEST_GLOBAL_CBUF_TABLE_RVA: u64 = 0x0F28_08A0;

// ---------------------------------------------------------------------------
// `apps/larp/src/subrender_lpt.rs` — phase entries, bodies, and split sites
// ---------------------------------------------------------------------------

/// Phase 69 (`g-buffer, batch lod`) body.
pub const SUBRENDER_P69_BODY_RVA: usize = 0x00DC_0130;
/// Phase 70 (`g-buffer, lod`) body.
pub const SUBRENDER_P70_BODY_RVA: usize = 0x00DC_05D0;
/// Phase 77 (`g-buffer, grass`) body.
pub const SUBRENDER_P77_BODY_RVA: usize = 0x00EC_9F40;
/// Phase 76 (`g-buffer, trees`) body.
pub const SUBRENDER_P76_BODY_RVA: usize = 0x00F0_8D30;
/// Phase 67 (`g-buffer, main opaque`) body.
pub const SUBRENDER_P67_BODY_RVA: usize = 0x00FD_2D90;
/// Cascade shadows (`pid=24/25/26`) shared body.
pub const SUBRENDER_CASCADE_SHADOW_BODY_RVA: usize = 0x0111_C550;
/// Phase 74 (`g-buffer, decals`) body.
pub const SUBRENDER_P74_BODY_RVA: usize = 0x011C_E1A0;

/// Phase 11 entry wrapper.
pub const SUBRENDER_P11_ENTRY_RVA: usize = 0x0125_8AD0;
/// Phase 11 body.
pub const SUBRENDER_P11_BODY_RVA: usize = 0x0125_8AE0;
/// Phase 11 marker `0x58` call site.
pub const SUBRENDER_P11_CALL_AT_58_RVA: usize = 0x0125_8B62;
/// Phase 11 Part B resume target.
pub const SUBRENDER_P11_PART_B_RESUME_RVA: usize = 0x0125_90B2;
/// Phase 11 marker `0x6d` call site.
pub const SUBRENDER_P11_CALL_AT_6D_RVA: usize = 0x0125_90BA;
/// Phase 11 Part A epilog jump target.
pub const SUBRENDER_P11_EPILOG_RVA: usize = 0x0125_9375;

/// Phase 1 (lighting) entry wrapper.
pub const SUBRENDER_LIGHTING_ENTRY_RVA: usize = 0x015B_4AA0;
/// Phase 1 (lighting) body.
pub const SUBRENDER_LIGHTING_BODY_RVA: usize = 0x015B_4AB0;
/// Phase 1 lighting marker `0x3f` call site.
pub const SUBRENDER_LIGHTING_CALL_AT_3F_RVA: usize = 0x015B_4B71;
/// Phase 1 lighting Part A2 split call site & resume target.
pub const SUBRENDER_LIGHTING_PART_A2_RVA: usize = 0x015B_5120;
/// Phase 1 lighting marker `0x47` call site.
pub const SUBRENDER_LIGHTING_CALL_AT_47_RVA: usize = 0x015B_58AE;
/// Phase 1 lighting marker `0x48` call site.
pub const SUBRENDER_LIGHTING_CALL_AT_48_RVA: usize = 0x015B_5C14;
/// Phase 1 lighting Part B resume target.
pub const SUBRENDER_LIGHTING_PART_B_RESUME_RVA: usize = 0x015B_5C3C;
/// Phase 1 lighting marker `0x49` call site.
pub const SUBRENDER_LIGHTING_CALL_AT_49_RVA: usize = 0x015B_5C66;
/// Phase 1 lighting `49b` deferred-mirror call site.
pub const SUBRENDER_LIGHTING_CALL_AT_49B_RVA: usize = 0x015B_6207;
/// Phase 1 lighting Part C resume target.
pub const SUBRENDER_LIGHTING_PART_C_RESUME_RVA: usize = 0x015B_63AB;
/// Phase 1 lighting 3-way split call site (`0x63b4`).
pub const SUBRENDER_LIGHTING_CALL_AT_63B4_RVA: usize = 0x015B_63B4;
/// Phase 1 lighting marker `0x4e` call site.
pub const SUBRENDER_LIGHTING_CALL_AT_4E_RVA: usize = 0x015B_644A;
/// Phase 1 lighting shared epilog jump target.
pub const SUBRENDER_LIGHTING_EPILOG_RVA: usize = 0x015B_6D84;

// ---------------------------------------------------------------------------
// `apps/larp/src/subrender_lpt.rs` — phase 78 RT BVH profiling & counters
// ---------------------------------------------------------------------------

/// Phase 78 bucket builder call site (`p78_prof_3261fd0`).
pub const SUBRENDER_P78_CALL_BUCKET_FN_RVA: usize = 0x016E_FAB6;
/// Phase 78 `build_a` (BLAS/dyn) call site.
pub const SUBRENDER_P78_CALL_BUILD_A_RVA: usize = 0x016F_20DA;
/// Phase 78 `build_b` (TLAS) call site.
pub const SUBRENDER_P78_CALL_BUILD_B_RVA: usize = 0x016F_221B;
/// Phase 78 build body function (`run_build_b_profiled`).
pub const SUBRENDER_P78_BUILD_FN_RVA: usize = 0x0326_0DB0;
/// Phase 78 bucket build function (`p78_prof_3261fd0`).
pub const SUBRENDER_P78_BUCKET_FN_RVA: usize = 0x0326_1FD0;

/// Phase 78 active items global (`u32`).
pub const SUBRENDER_P78_ITEMS_634C_RVA: usize = 0x0840_634C;
/// Phase 78 bucket stat `647a` (`u16`).
pub const SUBRENDER_P78_STAT_647A_RVA: usize = 0x0840_647A;
/// Phase 78 bucket stat `647c` (`u16`).
pub const SUBRENDER_P78_STAT_647C_RVA: usize = 0x0840_647C;
/// Phase 78 bucket stat `647e` (`u16`).
pub const SUBRENDER_P78_STAT_647E_RVA: usize = 0x0840_647E;
/// Phase 78 total buckets global (`u32`).
pub const SUBRENDER_P78_BUCKETS_TOTAL_RVA: usize = 0x0840_A4F4;
/// Phase 78 bucket array base (`0x460` stride).
pub const SUBRENDER_P78_BUCKET_ARRAY_RVA: usize = 0x0840_A500;
/// Phase 78 bucket stat `d894` (`u32`).
pub const SUBRENDER_P78_STAT_D894_RVA: usize = 0x0840_D894;
/// Phase 78 bucket stat `d918` (`u16`).
pub const SUBRENDER_P78_STAT_D918_RVA: usize = 0x0840_D918;
/// Phase 78 bucket stat `dc54` (`u32`).
pub const SUBRENDER_P78_STAT_DC54_RVA: usize = 0x0840_DC54;

// ---------------------------------------------------------------------------
// `apps/larp/src/subrender_lpt.rs` — engine helpers, hooks & globals
// ---------------------------------------------------------------------------

/// `bind_cbv_1()` lighting/P11 state setup helper.
pub const SUBRENDER_BIND_CBV_1_RVA: usize = 0x001D_9C50;
/// `bind_cbv_2()` lighting/P11 state setup helper.
pub const SUBRENDER_BIND_CBV_2_RVA: usize = 0x001D_9CF0;
/// Lighting marker function start.
pub const SUBRENDER_LIGHT_MARKER_FN_RVA: usize = 0x0036_9A50;
/// Lighting marker function end (for `detour_found`).
pub const SUBRENDER_LIGHT_MARKER_END_RVA: usize = 0x0036_9A79;
/// Deferred-mirror UAV bind helper (`bind_uav(gctx, 0)`).
pub const SUBRENDER_BIND_MIRROR_UAV_RVA: usize = 0x0202_E7D0;
/// Deferred-mirror temporal blend tau getter.
pub const SUBRENDER_MIRROR_GET_TAU_RVA: usize = 0x025E_6980;
/// Deferred-mirror temporal blend weights getter.
pub const SUBRENDER_MIRROR_GET_WEIGHTS_RVA: usize = 0x025E_85C0;
/// Lighting `49b` target function.
pub const SUBRENDER_LIGHT_49B_FN_RVA: usize = 0x0329_8510;
/// `bind_gi_cbv()` lighting/P11 state setup helper.
pub const SUBRENDER_BIND_GI_CBV_RVA: usize = 0x0357_4440;
/// Subrender worker pop-loop `lock(queue_mutex)` call site.
pub const SUBRENDER_POP_LOCK_CALL_RVA: usize = 0x043C_42AC;
/// Subrender worker `exec_task` call site (fallback when `subrender_order` is off).
pub const SUBRENDER_EXEC_TASK_CALL_RVA: usize = 0x043C_430F;
/// Subrender worker `exec_task(task, gctx, async_ctx)` target function.
pub const SUBRENDER_EXEC_TASK_FN_RVA: usize = 0x043C_4370;
/// Graphics context CBV dirty notification helper.
pub const SUBRENDER_NOTIFY_CBV_RVA: usize = 0x04DA_8E20;
/// Graphics context CBV upload helper.
pub const SUBRENDER_UPLOAD_CBV_RVA: usize = 0x04E3_D460;
/// Subrender queue mutex unlock function.
pub const SUBRENDER_UNLOCK_QUEUE_RVA: usize = 0x04E9_B630;
/// Subrender queue mutex lock function.
pub const SUBRENDER_LOCK_QUEUE_RVA: usize = 0x04E9_B640;
/// `free_phase(mgr, phase)` function start.
pub const SUBRENDER_FREE_PHASE_FN_RVA: usize = 0x04EA_5B20;
/// `free_phase` function end (for `detour_found`).
pub const SUBRENDER_FREE_PHASE_END_RVA: usize = 0x04EA_5B74;
/// `RenderDrawBucket` function start.
pub const SUBRENDER_RENDER_DRAW_BUCKET_FN_RVA: usize = 0x04FF_4760;
/// `RenderDrawBucket` function end (for `detour_found`).
pub const SUBRENDER_RENDER_DRAW_BUCKET_END_RVA: usize = 0x04FF_4871;
/// `set_vp(vp_ptr)` P11 viewport setup helper.
pub const SUBRENDER_SET_VP_RVA: usize = 0x0500_3EE0;
/// `bind_g0(0)` P11 G-buffer 0 setup helper.
pub const SUBRENDER_BIND_G0_RVA: usize = 0x050C_C3C0;
/// `bind_depth_srv()` lighting/P11 state setup helper & `0x5120` target.
pub const SUBRENDER_BIND_DEPTH_SRV_RVA: usize = 0x050C_CB70;
/// `bind_gbuffers(gctx)` lighting/P11 state setup helper.
pub const SUBRENDER_BIND_GBUFFERS_RVA: usize = 0x050D_0D10;
/// Lighting `0x63b4` 3-way split original call target.
pub const SUBRENDER_LIGHT_63B4_TARGET_RVA: usize = 0x052D_22E0;
/// Title `expf(f32) -> f32` helper used by deferred-mirror blend.
pub const SUBRENDER_TITLE_EXPF_RVA: usize = 0x05F4_0780;
/// Deferred-mirror flags global (`u32`).
pub const SUBRENDER_MIRROR_FLAGS_GLOBAL_RVA: usize = 0x0765_8974;
/// Deferred-mirror CBV id 0 global (`u16`).
pub const SUBRENDER_MIRROR_CBV_ID0_RVA: usize = 0x0765_8A00;
/// Deferred-mirror CBV id 2 global (`u16`).
pub const SUBRENDER_MIRROR_CBV_ID2_RVA: usize = 0x0765_8A02;
/// Lighting state pointer global (`*const *const u8`, `lighting_dil_snapshot`).
pub const SUBRENDER_LIGHTING_STATE_PTR_RVA: usize = 0x08FD_C570;
/// Frame delta time global (`f32`).
pub const SUBRENDER_FRAME_DT_RVA: usize = 0x0A94_3794;

// ---------------------------------------------------------------------------
// `apps/larp/src/queue_turn.rs` (`W37-B04`, `02-larpcity 4c57e10b3` `#1696`)
// ---------------------------------------------------------------------------

/// Retail `1.0.2.1` ordered spin-queue put backoff site and verification bytes.
pub mod queue_turn {
    /// Entry of the queue put (`movzx edi, [rcx+16h]; ...; lock cmpxchg [rsi+12h], dx`).
    pub const PUT_AT: usize = 0x0024_25d0;
    pub const PUT: [u8; 57] = [
        0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20, 0x0f, 0xb7, 0x79, 0x16, 0x66,
        0x8b, 0x41, 0x12, 0x48, 0x89, 0xd3, 0x48, 0x89, 0xce, 0x0f, 0xb7, 0xc8, 0x31, 0xd2, 0x8d,
        0x41, 0x01, 0xf7, 0xf7, 0x89, 0xc8, 0x66, 0xf0, 0x0f, 0xb1, 0x56, 0x12, 0x66, 0x39, 0xc1,
        0x75, 0xe9, 0x85, 0xd2, 0x48, 0x8b, 0x0e, 0x0f, 0x45, 0xfa, 0xff, 0xcf,
    ];
    /// Full-queue check immediately preceding [`WAIT_AT`].
    pub const FULL_AT: usize = 0x0024_26b9;
    pub const FULL: [u8; 10] = [0x0f, 0xb7, 0x46, 0x10, 0x66, 0x39, 0xd0, 0x75, 0x01, 0xcc];
    /// Tight 10-byte `lock cmpxchg [rsi+14h], dx; jne -10` wait replaced via `call_stub`.
    pub const WAIT_AT: usize = 0x0024_26c3;
    pub const WAIT: [u8; 10] = [0x89, 0xf8, 0x66, 0xf0, 0x0f, 0xb1, 0x56, 0x14, 0x75, 0xf6];
    /// Function epilog immediately following [`WAIT_AT`].
    pub const END_AT: usize = 0x0024_26cd;
    pub const END: [u8; 11] = [0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5e, 0xc3];
}

// ---------------------------------------------------------------------------
// `apps/larp/src/record_room.rs` (`W37-A21`, `02-larpcity 8003180e3` `#1635`)
// ---------------------------------------------------------------------------

/// Retail `1.0.2.1` material-constant heap layout & maker guards.
///
/// Expands the stock `18 MiB` material-constant heap into the unused `~9 MiB`
/// tail of the pre-committed R3 region (`~27 MiB`, zero extra allocation) when
/// `poolfix`'s `+46 MiB` (`18 -> 64 MiB`) R3 slab growth is not active.
/// The unsafe last-MiB block-reuse fallback is intentionally excluded.
pub mod constant_room {
    /// `call 0x05AC_F0E0` inside `FUN_140cc8170` that initializes the heap.
    pub const MAKES_AT: usize = 0x00CC_8863;
    pub const MAKES_CALL_ORIG: [u8; 5] = [0xE8, 0x78, 0x68, 0xE0, 0x04];

    /// 48-byte window around [`MAKES_AT`] (`0x00CC_883F..0x00CC_886F`): stores
    /// heap bytes to [`LAID_BYTES_RVA`], calls [`MAKER_RVA`], reads bytes back.
    pub const LAYOUT_WINDOW_RVA: usize = 0x00CC_883F;
    pub const LAYOUT_WINDOW_ORIG: [u8; 48] = [
        0x48, 0x8B, 0x54, 0x24, 0x78, 0x48, 0x8B, 0x74, 0x24, 0x48, 0x48, 0x85, 0xD2, 0x74, 0x21,
        0x49, 0x8D, 0x0C, 0x2F, 0x48, 0x89, 0x15, 0x2F, 0x5B, 0xAE, 0x06, 0x48, 0x89, 0x0D, 0x20,
        0x5B, 0xAE, 0x06, 0xC5, 0xF8, 0x77, 0xE8, 0x78, 0x68, 0xE0, 0x04, 0x48, 0x03, 0x2D, 0x19,
        0x5B, 0xAE, 0x06,
    ];
    pub const LAYOUT_WINDOW_FNV: u64 = 0x73E3_D4CF_2A50_BF65;

    /// Material-constant heap maker `(heap, bytes)` called at [`MAKES_AT`].
    pub const MAKER_RVA: usize = 0x05AC_F0E0;
    pub const MAKER_ORIG: [u8; 21] = [
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00, 0xC6, 0x05, 0xF0, 0xF0, 0xB3, 0x01,
        0x01, 0x48, 0x83, 0xC4, 0x28, 0xC3,
    ];
    pub const MAKER_FNV: u64 = 0xEF9B_C41F_1A07_68A9;

    /// Secondary verification spans (FNV-1a 64-bit, exact retail `1.0.2.1`).
    pub const INIT_WORDS_RVA: usize = 0x05AC_F100;
    pub const INIT_WORDS_LEN: usize = 0x58;
    pub const INIT_WORDS_FNV: u64 = 0x4360_25B7_B9BB_F67F;

    pub const ALLOC_RVA: usize = 0x000F_9F00;
    pub const ALLOC_LEN: usize = 0x1B0;
    pub const ALLOC_FNV: u64 = 0xBAC6_E52E_40EF_44CB;

    pub const FREE_RVA: usize = 0x04FB_0330;
    pub const FREE_LEN: usize = 0x50;
    pub const FREE_FNV: u64 = 0x1819_86E7_8645_F48E;

    /// Retail `.data`/`.bss` globals read/written during R3 layout.
    pub const LAID_BYTES_RVA: usize = 0x077A_E388;
    pub const REGION_BASE_RVA: usize = 0x077A_EB08;
    pub const REGION_SIZE_RVA: usize = 0x077A_EB18;

    /// Stock R3 reservation (`47 MiB`) and `poolfix`-without-`matcb` (`47 + 4 MiB`).
    pub const STOCK_REGION_SIZE: usize = 49_283_072;
    pub const POOLFIX_R3_EXTRA_BYTES: usize = 4 << 20;
    pub const KNOWN_REGION_SIZES: [usize; 2] = [
        STOCK_REGION_SIZE,
        STOCK_REGION_SIZE + POOLFIX_R3_EXTRA_BYTES,
    ];

    /// Stock material-constant heap size (`18 MiB`), alignment unit, and page step.
    pub const STOCK_MATCB_BYTES: usize = 18 << 20;
    pub const PAGE: usize = 64 << 10;
    pub const UNIT: usize = 16;
    /// Reserve full space for the 40,000-entry 48-byte draw record pool plus one page.
    pub const RECORD48_MOST: usize = 40_000;
    pub const RECORD48_SIZE: usize = 48;
    /// Reserved tail kept behind the expanded material-constant heap.
    pub const RECORD48_RESERVE_BYTES: usize = RECORD48_MOST * RECORD48_SIZE + PAGE;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE, resolve_rva, retail_va, retail_va_u64};

    fn fnv1a64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
        })
    }

    fn decode_rel32(site: usize, len: usize, disp: [u8; 4]) -> usize {
        site.wrapping_add(len)
            .wrapping_add_signed(i32::from_le_bytes(disp) as isize)
    }

    #[test]
    fn retail_apps_rvas_match_preferred_vas() {
        assert_eq!(retail_va(SYSDEP_WAKE_WORKERS_RVA), 0x1_44DA_4240);
        assert_eq!(retail_va(SYSDEP_JOB_WAKE_RVA), 0x1_4221_C381);
        assert_eq!(retail_va(SYSDEP_JOB_WAKE_TAKE_RVA), 0x1_44D9_D9F0);
        assert_eq!(SYSDEP_JOB_WAKE_RVA + SYSDEP_JOB_WAKE_OLD.len() + 5, SYSDEP_WORKER_WAIT_CALL_RVA);
        assert_eq!(retail_va(SYSDEP_WORKER_WAIT_CALL_RVA), 0x1_4221_C3B9);
        assert_eq!(retail_va(ULTRAWIDE_SDR_MODE_RVA), 0x1_4615_C100);
        assert_eq!(retail_va(XMEM_READBACK_ITEM_ALLOC_DEST_RVA), 0x1_4097_99E0);
        assert_eq!(retail_va(GLOBAL_CBUF_UPLOAD_RVA), 0x1_44E3_10F0);
        assert_eq!(retail_va_u64(TEST_GLOBAL_CBUF_TABLE_RVA), 0x1_4F28_08A0);
        assert_eq!(
            resolve_rva(RETAIL_1_0_2_1_IMAGE_BASE, SUBRENDER_RENDER_DRAW_BUCKET_FN_RVA),
            0x1_44FF_4760
        );
        assert_eq!(
            resolve_rva(RETAIL_1_0_2_1_IMAGE_BASE, SUBRENDER_LIGHTING_BODY_RVA),
            0x1_415B_4AB0
        );
        assert_eq!(queue_turn::FULL_AT + queue_turn::FULL.len(), queue_turn::WAIT_AT);
        assert_eq!(queue_turn::WAIT_AT + queue_turn::WAIT.len(), queue_turn::END_AT);
    }

    #[test]
    fn constant_room_byte_guards_and_targets_match_retail() {
        let call_off = constant_room::MAKES_AT - constant_room::LAYOUT_WINDOW_RVA;
        assert_eq!(call_off, 0x24);
        assert_eq!(
            &constant_room::LAYOUT_WINDOW_ORIG[call_off..call_off + 5],
            &constant_room::MAKES_CALL_ORIG
        );
        assert_eq!(
            decode_rel32(
                constant_room::MAKES_AT,
                5,
                constant_room::MAKES_CALL_ORIG[1..5].try_into().unwrap()
            ),
            constant_room::MAKER_RVA
        );
        assert_eq!(
            decode_rel32(
                constant_room::LAYOUT_WINDOW_RVA + 0x13,
                7,
                constant_room::LAYOUT_WINDOW_ORIG[0x16..0x1A].try_into().unwrap()
            ),
            constant_room::LAID_BYTES_RVA
        );
        assert_eq!(
            decode_rel32(
                constant_room::LAYOUT_WINDOW_RVA + 0x29,
                7,
                constant_room::LAYOUT_WINDOW_ORIG[0x2C..0x30].try_into().unwrap()
            ),
            constant_room::LAID_BYTES_RVA
        );
        assert_eq!(
            decode_rel32(
                constant_room::MAKER_RVA + 4,
                5,
                constant_room::MAKER_ORIG[5..9].try_into().unwrap()
            ),
            constant_room::INIT_WORDS_RVA
        );
        assert_eq!(fnv1a64(&constant_room::LAYOUT_WINDOW_ORIG), constant_room::LAYOUT_WINDOW_FNV);
        assert_eq!(fnv1a64(&constant_room::MAKER_ORIG), constant_room::MAKER_FNV);
        assert_eq!(retail_va(constant_room::MAKES_AT), 0x1_40CC_8863);
        assert_eq!(retail_va(constant_room::MAKER_RVA), 0x1_45AC_F0E0);
        // Zero TLS `mov r64, gs:[0x58]` patterns inside exact byte windows.
        assert!(!constant_room::LAYOUT_WINDOW_ORIG.windows(3).any(|w| w == [0x65, 0x48, 0x8B]));
        assert!(!constant_room::MAKER_ORIG.windows(3).any(|w| w == [0x65, 0x48, 0x8B]));
    }
}
