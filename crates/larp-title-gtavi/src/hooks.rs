//! Grand Theft Auto VI (`1.0.2.1`) HLE quirk descriptors, detour specs, and
//! image-offset tables owned by [`crate::GtaViRetailProfile`] (`NS4-5`).
//!
//! Keeps retail `1.0.2.1` RVAs, prologue byte masks, cave bounds, and quirk
//! metadata inside `larp-title-gtavi` so core runtime crates and `apps/larp`
//! carry zero hardcoded title RVAs and non-GTA-VI Scarlett images install zero
//! GTA VI detours.

use larp_title_api::{HleQuirkDescriptor, HookKind, HostPolicy, MemoryHookSpec, QuirkCategory};

/// Canonical BLAKE3 digest for untouched retail GTA VI `1.0.2.1`.
pub use larp_titledb::RETAIL_1_0_2_1_BLAKE3;

/// Settings-collection copy site redirected into a 59-byte `int3` code cave
/// enabling RAGE's 2-plane UI switch (`[rsi+0x638] = 1`) and dynamic output size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SettingsCaveSpec {
    pub copy_rva: u32,
    pub copy_len: usize,
    pub stock_copy_blake3: &'static str,
    pub cave_rva: u32,
    pub cave_len: usize,
}

pub const SETTINGS_CAVE_SPEC: SettingsCaveSpec = SettingsCaveSpec {
    copy_rva: 0x01d7_0b98,
    copy_len: 11,
    stock_copy_blake3: "9d8829e6720f7624fd7004b8905ccfd6e1d9c6610ec186100f8350e091344038",
    cave_rva: 0x055f_f285,
    cave_len: 59,
};

/// Boot-init DAG and frame-reset listener singletons polled before allowing
/// live resolution/upscaler frame resets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResetListenerGlobals {
    pub settings_listener: usize,
    pub radar_txd: usize,
    pub reset_listener_35: usize,
    pub boot_init_dag: usize,
}

pub const RESET_LISTENER_GLOBALS: ResetListenerGlobals = ResetListenerGlobals {
    settings_listener: 0x07b9_7610,
    radar_txd: 0x0861_5fe8,
    reset_listener_35: 0x07bc_7e78,
    boot_init_dag: 0x0984_4898,
};

/// UI memory pool load and slack-check patch sites (Series X & Series S).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiPoolPatchSites {
    pub series_x_rva: usize,
    pub series_x_len: usize,
    pub series_s_rva: usize,
    pub series_s_len: usize,
    pub slack_check_rva: usize,
    pub slack_check_len: usize,
    pub series_x_stock_bytes: u32,
    pub series_s_floor_bytes: u32,
}

pub const UI_POOL_SITES: UiPoolPatchSites = UiPoolPatchSites {
    series_x_rva: 0x0247_AD4A,
    series_x_len: 5,
    series_s_rva: 0x0247_AD45,
    series_s_len: 5,
    slack_check_rva: 0x0247_AF2B,
    slack_check_len: 2,
    series_x_stock_bytes: 0x0400_0000,
    series_s_floor_bytes: 0x0520_0000,
};

/// Frame-ahead render-end fence wait/poll sites and exact verified bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameAheadSites {
    pub loop_rva: usize,
    pub loop_bytes: [u8; 22],
    pub wait_call_rva: usize,
    pub wait_call_bytes: [u8; 5],
    pub wait_rva: usize,
    pub wait_prologue: [u8; 6],
    pub arm_from_rva: usize,
    pub arm_bytes: [u8; 14],
    pub frame_wait_rva: usize,
    pub poll_rva: usize,
    pub poll_prologue: [u8; 6],
}

pub const FRAME_AHEAD_SITES: FrameAheadSites = FrameAheadSites {
    loop_rva: 0x0247_4799,
    loop_bytes: [
        0x89, 0xf8, 0x83, 0xe0, 0x01, 0x48, 0x8b, 0x0c, 0xc3, 0x48, 0x83, 0xf9, 0xff, 0x74, 0x07,
        0xb2, 0x01, 0xe8, 0xa1, 0xc2, 0xb3, 0x02,
    ],
    wait_call_rva: 0x0247_47aa,
    wait_call_bytes: [0xe8, 0xa1, 0xc2, 0xb3, 0x02],
    wait_rva: 0x04fb_0a50,
    wait_prologue: [0x48, 0x89, 0xc8, 0x41, 0x89, 0xd0],
    arm_from_rva: 0x0248_48bd,
    arm_bytes: [
        0x48, 0x8B, 0x0E, 0xE8, 0x7B, 0xFE, 0xFE, 0xFF, 0x41, 0xBF, 0x01, 0x00, 0x00, 0x00,
    ],
    frame_wait_rva: 0x0247_4740,
    poll_rva: 0x04da_d000,
    poll_prologue: [0x48, 0x89, 0xc8, 0x48, 0x89, 0xca],
};

/// GI Ultra five reflection ranges (`[1, 1, 1, 1]` -> `[1, 2, 1, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UltraReflectionRangesSpec {
    pub rva: usize,
    pub float_count: usize,
}

pub const ULTRA_REFL_RANGES: UltraReflectionRangesSpec = UltraReflectionRangesSpec {
    rva: 0x06b4_dac0,
    float_count: 5 * 4,
};

/// Empty frame-batch pool `int3` VEH recovery descriptors (`#2989`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBatchTakeSpec {
    pub pool_rva: usize,
    pub free_head: usize,
    pub free_index: u64,
    pub free_none: u64,
    pub retest_rva: usize,
    pub breaks_rva: usize,
    pub empty_rsi: u64,
    pub retest_old: [u8; 22],
    pub breaks_byte: u8,
}

pub const FRAME_BATCH_TAKE: FrameBatchTakeSpec = FrameBatchTakeSpec {
    pool_rva: 0x099A_AD38,
    free_head: 0x20,
    free_index: 0x1_FFFF,
    free_none: 0x1_FFFE,
    retest_rva: 0x008F_6607,
    breaks_rva: 0x008F_67E7,
    empty_rsi: 0xFFFF_FFFF_0000_0000,
    retest_old: [
        0x48, 0x8B, 0x0D, 0x2A, 0x47, 0x0B, 0x09, 0x48, 0x8B, 0x41, 0x20, 0x3D, 0xFE, 0xFF, 0x01,
        0x00, 0x0F, 0x84, 0xCA, 0x01, 0x00, 0x00,
    ],
    breaks_byte: 0xCC,
};

/// Certified retail GTA VI `1.0.2.1` runtime [`HostPolicy`] overrides.
///
/// Reflects shipped engine realities:
/// - `frame_ahead_cap: 2`: `pacing.rs` supports `0|1|2` frames ahead (never `3`).
/// - `allow_async_compute: true`: `gpu_detile` async `COMPUTE` default-ON + DAG overlap.
/// - `audio_slots_floor: 8`: `audio_slots.rs` buffers 6 extra slots atop 2 retail slots.
/// - `render_sim_decouple: false`: deferred to future `NS4-4` prototype.
/// - `prefer_direct_sm66_bindless: true`: matches SM 6.6 bindless preference.
/// - `allow_cross_frame_overlap: false`: conservative until default-ON promotion.
pub const fn gtavi_1_0_2_1_policy() -> HostPolicy {
    HostPolicy {
        frame_ahead_cap: 2,
        allow_async_compute: true,
        audio_slots_floor: 8,
        render_sim_decouple: false,
        prefer_direct_sm66_bindless: true,
        allow_cross_frame_overlap: false,
    }
}

/// Real GTA VI `1.0.2.1` HLE and COW-RAM quirk descriptors.
pub const GTAVI_1_0_2_1_QUIRKS: &[HleQuirkDescriptor] = &[
    HleQuirkDescriptor {
        id: "gtavi-audio-slots-8",
        category: QuirkCategory::Audio,
        summary: "Buffers 6 FIFO audio slots atop retail 2-slot handoff (8 total) to remove ~107 FPS semaphore ceiling",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-audio-mix-unlock",
        category: QuirkCategory::Audio,
        summary: "Redirects no-output audio mix early return to the stream-lock-releasing epilogue",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-sysdep-futex-exact-wake",
        category: QuirkCategory::Scheduler,
        summary: "Repairs cross-pool lost wakeup and replaces SysDependency wait/wake with WaitOnAddress exact wake",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-frame-ahead-cap-2",
        category: QuirkCategory::Scheduler,
        summary: "Hooks render-end fence wait/poll for bounded frame-ahead overlap (cap 2, never 3)",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-frame-batch-take-guard",
        category: QuirkCategory::Scheduler,
        summary: "VEH recovery guard retrying empty frame-batch pool int3 until a context returns",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-wc-alias-capacities",
        category: QuirkCategory::MemoryPool,
        summary: "Expands write-combined heap, alias pool page table, and backbuffer budgets beyond console defaults",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-ui-pool-dynamic-live",
        category: QuirkCategory::DisplayUi,
        summary: "Dynamic UI pool stub, 2-plane UI cave, HudRecreateUiCompare pulse, and listener-readiness gate for live F10 Apply",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-constant-align-256",
        category: QuirkCategory::Graphics,
        summary: "Aligns transient constant-buffer uploads to 256 bytes for bind-in-place without list scratch copies",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-gpu-detile-async-compute",
        category: QuirkCategory::Graphics,
        summary: "Routes GPU detile batches to the dedicated async COMPUTE queue when supported",
        default_enabled: true,
        requires_cow_ram: false,
    },
    HleQuirkDescriptor {
        id: "gtavi-ultra-refl-ranges",
        category: QuirkCategory::RayTracing,
        summary: "Rewrites GI Ultra degenerate [1, 1, 1, 1] reflection ranges to [1, 2, 1, 1] preventing zero-span NaNs",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-rt-clarity-and-population",
        category: QuirkCategory::RayTracing,
        summary: ".pdata-registered thunk slabs for RT clarity pre-hooks and live population density scaling",
        default_enabled: true,
        requires_cow_ram: true,
    },
    HleQuirkDescriptor {
        id: "gtavi-mouse-turn-limit-uncap",
        category: QuirkCategory::Input,
        summary: "Lifts console fast-turn camera motion-vector clamp during rapid mouse flicks",
        default_enabled: true,
        requires_cow_ram: true,
    },
];

/// Declarative `.pdata`-verified memory hook/site descriptors for retail `1.0.2.1`
/// sites migrated out of `apps/larp/src/hooks.rs`.
pub const GTAVI_1_0_2_1_HOOK_SPECS: &[MemoryHookSpec] = &[
    MemoryHookSpec {
        id: "settings_copy_site",
        subsystem: "display",
        kind: HookKind::CaveTrampoline,
        rva: SETTINGS_CAVE_SPEC.copy_rva,
        expected_len: SETTINGS_CAVE_SPEC.copy_len,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "settings_cave_slot",
        subsystem: "display",
        kind: HookKind::CaveTrampoline,
        rva: SETTINGS_CAVE_SPEC.cave_rva,
        expected_len: SETTINGS_CAVE_SPEC.cave_len,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "reset_listener_settings",
        subsystem: "settings",
        kind: HookKind::DataGlobal,
        rva: RESET_LISTENER_GLOBALS.settings_listener as u32,
        expected_len: 8,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "reset_listener_radar_txd",
        subsystem: "settings",
        kind: HookKind::DataGlobal,
        rva: RESET_LISTENER_GLOBALS.radar_txd as u32,
        expected_len: 8,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "reset_listener_35",
        subsystem: "settings",
        kind: HookKind::DataGlobal,
        rva: RESET_LISTENER_GLOBALS.reset_listener_35 as u32,
        expected_len: 8,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "boot_init_dag",
        subsystem: "settings",
        kind: HookKind::DataGlobal,
        rva: RESET_LISTENER_GLOBALS.boot_init_dag as u32,
        expected_len: 8,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "ui_pool_series_x",
        subsystem: "display",
        kind: HookKind::CallStub,
        rva: UI_POOL_SITES.series_x_rva as u32,
        expected_len: UI_POOL_SITES.series_x_len,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "ui_pool_series_s",
        subsystem: "display",
        kind: HookKind::CallStub,
        rva: UI_POOL_SITES.series_s_rva as u32,
        expected_len: UI_POOL_SITES.series_s_len,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "ui_pool_slack_check",
        subsystem: "display",
        kind: HookKind::InlinePatch,
        rva: UI_POOL_SITES.slack_check_rva as u32,
        expected_len: UI_POOL_SITES.slack_check_len,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_loop",
        subsystem: "scheduler",
        kind: HookKind::InlinePatch,
        rva: FRAME_AHEAD_SITES.loop_rva as u32,
        expected_len: FRAME_AHEAD_SITES.loop_bytes.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_wait_call",
        subsystem: "scheduler",
        kind: HookKind::CallStub,
        rva: FRAME_AHEAD_SITES.wait_call_rva as u32,
        expected_len: FRAME_AHEAD_SITES.wait_call_bytes.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_wait",
        subsystem: "scheduler",
        kind: HookKind::Detour,
        rva: FRAME_AHEAD_SITES.wait_rva as u32,
        expected_len: FRAME_AHEAD_SITES.wait_prologue.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_arm_from",
        subsystem: "scheduler",
        kind: HookKind::CallStub,
        rva: FRAME_AHEAD_SITES.arm_from_rva as u32,
        expected_len: FRAME_AHEAD_SITES.arm_bytes.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_frame_wait",
        subsystem: "scheduler",
        kind: HookKind::Detour,
        rva: FRAME_AHEAD_SITES.frame_wait_rva as u32,
        expected_len: 4,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_ahead_poll",
        subsystem: "scheduler",
        kind: HookKind::Detour,
        rva: FRAME_AHEAD_SITES.poll_rva as u32,
        expected_len: FRAME_AHEAD_SITES.poll_prologue.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "ultra_reflection_ranges",
        subsystem: "ray_tracing",
        kind: HookKind::DataGlobal,
        rva: ULTRA_REFL_RANGES.rva as u32,
        expected_len: ULTRA_REFL_RANGES.float_count * 4,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_batch_take_pool",
        subsystem: "scheduler",
        kind: HookKind::DataGlobal,
        rva: FRAME_BATCH_TAKE.pool_rva as u32,
        expected_len: 8,
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_batch_take_retest",
        subsystem: "scheduler",
        kind: HookKind::GuardSite,
        rva: FRAME_BATCH_TAKE.retest_rva as u32,
        expected_len: FRAME_BATCH_TAKE.retest_old.len(),
        pdata_verified: true,
        requires_cow: true,
    },
    MemoryHookSpec {
        id: "frame_batch_take_break",
        subsystem: "scheduler",
        kind: HookKind::GuardSite,
        rva: FRAME_BATCH_TAKE.breaks_rva as u32,
        expected_len: 1,
        pdata_verified: true,
        requires_cow: true,
    },
];

const FRAME_BATCH_TAKE_BREAK_BYTES: [u8; 1] = [FRAME_BATCH_TAKE.breaks_byte];

/// Expected exact byte slices checked inside `GtaViRetailProfile::install_memory_hooks`
/// for migrated cartridge sites that are not yet mirrored in `larp_titledb::TitleDb`.
pub(crate) fn expected_bytes_for_spec(id: &str) -> Option<&'static [u8]> {
    match id {
        "frame_ahead_loop" => Some(&FRAME_AHEAD_SITES.loop_bytes),
        "frame_ahead_wait_call" => Some(&FRAME_AHEAD_SITES.wait_call_bytes),
        "frame_ahead_wait" => Some(&FRAME_AHEAD_SITES.wait_prologue),
        "frame_ahead_arm_from" => Some(&FRAME_AHEAD_SITES.arm_bytes),
        "frame_ahead_poll" => Some(&FRAME_AHEAD_SITES.poll_prologue),
        "frame_batch_take_retest" => Some(&FRAME_BATCH_TAKE.retest_old),
        "frame_batch_take_break" => Some(&FRAME_BATCH_TAKE_BREAK_BYTES),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn migrated_site_encodings_and_displacements_are_self_consistent() {
        // `wait_call` sits verbatim at offset +17 inside `loop_bytes`.
        assert_eq!(
            FRAME_AHEAD_SITES.loop_rva + 17,
            FRAME_AHEAD_SITES.wait_call_rva
        );
        assert_eq!(
            &FRAME_AHEAD_SITES.loop_bytes[17..22],
            &FRAME_AHEAD_SITES.wait_call_bytes
        );
        let wait_disp = i32::from_le_bytes(
            FRAME_AHEAD_SITES.wait_call_bytes[1..5]
                .try_into()
                .expect("4-byte rel32"),
        );
        assert_eq!(
            (FRAME_AHEAD_SITES.wait_call_rva + 5).wrapping_add_signed(wait_disp as isize),
            FRAME_AHEAD_SITES.wait_rva
        );

        let arm_disp = i32::from_le_bytes(
            FRAME_AHEAD_SITES.arm_bytes[4..8]
                .try_into()
                .expect("4-byte rel32"),
        );
        assert_eq!(
            (FRAME_AHEAD_SITES.arm_from_rva + 8).wrapping_add_signed(arm_disp as isize),
            FRAME_AHEAD_SITES.frame_wait_rva
        );

        // `frame_batch_take` RIP-relative load references `pool_rva`.
        let pool_disp = i32::from_le_bytes(
            FRAME_BATCH_TAKE.retest_old[3..7]
                .try_into()
                .expect("4-byte disp32"),
        );
        assert_eq!(
            (FRAME_BATCH_TAKE.retest_rva + 7).wrapping_add_signed(pool_disp as isize),
            FRAME_BATCH_TAKE.pool_rva
        );

        // GI Ultra ranges sit at Ultra row (`REFL_ULTRA_ROW_RVA`) + 0x60.
        assert_eq!(
            ULTRA_REFL_RANGES.rva,
            larp_titledb::w22_b2::REFL_ULTRA_ROW_RVA + 0x60
        );
        assert_eq!(ULTRA_REFL_RANGES.float_count, 20);
    }

    #[test]
    fn quirk_and_hook_spec_tables_are_unique_pdata_safe_and_cow_only() {
        let mut quirk_ids = BTreeSet::new();
        for q in GTAVI_1_0_2_1_QUIRKS {
            assert!(quirk_ids.insert(q.id), "duplicate quirk id `{}`", q.id);
            assert!(!q.summary.is_empty());
        }
        assert!(GTAVI_1_0_2_1_QUIRKS.len() >= 10);

        let mut hook_ids = BTreeSet::new();
        for spec in GTAVI_1_0_2_1_HOOK_SPECS {
            assert!(hook_ids.insert(spec.id), "duplicate hook id `{}`", spec.id);
            assert!(spec.pdata_verified, "hook `{}` must be .pdata-verified", spec.id);
            assert!(spec.requires_cow, "hook `{}` must require COW RAM (§7.0)", spec.id);
            assert!(spec.end_rva().is_some(), "hook `{}` overflows u32", spec.id);
            if let Some(expected) = expected_bytes_for_spec(spec.id) {
                assert_eq!(
                    expected.len(),
                    spec.expected_len,
                    "hook `{}` byte len mismatch",
                    spec.id
                );
            }
        }
        assert_eq!(GTAVI_1_0_2_1_HOOK_SPECS.len(), 19);
    }

    #[test]
    fn gtavi_policy_differs_from_stock_and_reflects_shipped_quirks() {
        let stock = HostPolicy::stock();
        let gtavi = gtavi_1_0_2_1_policy();
        assert_ne!(gtavi, stock);
        assert_eq!(gtavi.frame_ahead_cap, 2);
        assert!(gtavi.allow_async_compute);
        assert_eq!(gtavi.audio_slots_floor, 8);
        assert!(!gtavi.render_sim_decouple);
        assert!(gtavi.prefer_direct_sm66_bindless);
        assert!(!gtavi.allow_cross_frame_overlap);
    }
}
