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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rvadb::{RETAIL_1_0_2_1_IMAGE_BASE, resolve_rva, retail_va, retail_va_u64};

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
    }
}
