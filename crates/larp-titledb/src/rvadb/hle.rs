//! Retail `1.0.2.1` RVA definitions owned by `larp-hle` (`NS3-4.4`).

/// `crashguard.rs` composite-entity child null-vtable guards.
pub mod crashguard {
    /// `mov rax, [r15]; call [rax+0x28]` in child state propagation loop.
    pub const PASS_ON: usize = 0x00da_b0ee;
    /// `mov edx, 0x1d458290` type-query prologue in child loop.
    pub const ASK: usize = 0x00da_b157;
}

/// `firstperson.rs` view-state & 1P camera finalize hooks.
pub mod firstperson {
    /// `view_state::Update` pre-toggle call site (`RVA 0x0422_42ba -> RVA 0x020b_9640`).
    pub const FP_VIEW_STATE_1_0_2_1_CALL: usize = 0x0422_42ba;
    /// First-person camera finalize routine (`push rsi; push rbx; sub rsp, 0x98`).
    pub const FP_FINALIZE_RVA: usize = 0x0420_c260;
}

/// `fov.rs` gameplay camera viewport call site.
pub mod fov {
    /// Call site invoking `VIEWPORT_FROM_FRAME` (`rcx` = viewport, `rdx` = camera frame).
    pub const VIEWPORT_CALL_SITE: usize = 0x04a2_4896;
    /// `ViewportFromCameraFrame` callee.
    pub const VIEWPORT_FROM_FRAME: usize = 0x0087_4e80;
}

/// `joinwake.rs` & `joinpending.rs` RAGE task-graph join & job-pool RVAs.
pub mod joinwake {
    /// `TaskGraph_WaitAndReset` function entry.
    pub const WAIT_RESET: usize = 0x0509_8940;
    /// `TaskGraph_RunAndWait` sibling function entry (`BNT-073`, 6-byte prologue, 17 callers).
    pub const RUN_WAIT: usize = 0x0509_b3e0;
    /// `Job_CreatePoolN` function entry.
    pub const CREATE_POOL: usize = 0x0582_cab0;
    /// `Job_PoolPop` function entry.
    pub const POOL_POP: usize = 0x04d9_d9f0;
    /// `Job_QueueEmpty` function entry.
    pub const QUEUE_EMPTY: usize = 0x04d9_da50;
    /// `Job_QueuePop` function entry.
    pub const QUEUE_POP: usize = 0x04d9_da60;
    /// `Job_PoolSignalPending` function entry.
    pub const SIGNAL_PENDING: usize = 0x04da_4200;
    /// `Job_PoolWakeWorkers` function entry.
    pub const WAKE_WORKERS: usize = 0x04da_4240;
    /// Descriptor wait function entry (`W9C+-4`).
    pub const DESC_WAIT_FN: usize = 0x005d_f600;
    /// Descriptor wait pre-wake call site inside `DESC_WAIT_FN`.
    pub const DESC_WAIT_CALL: usize = 0x005d_f640;
    /// Descriptor wait `WaitForSingleObject` thunk target.
    pub const WAIT_THUNK: usize = 0x0017_84d0;
    /// Four contiguous `0x40`-byte job pool objects in `.data`.
    pub const POOLS: usize = 0x071b_fd00;
    /// Return address RVA inside `World_JoinGraphUpdate` identifying `title-main`.
    pub const MAIN_JOIN_RET: u64 = 0x0067_b779;
}

/// `mapmouse.rs` world-map `MapInputHandler` & `MapCam` RVAs.
pub mod mapmouse {
    pub const MAP_MGR: usize = 0x074f_c260;
    pub const MAP_INPUT_HANDLER_VTABLE: usize = 0x061b_ae50;
    pub const MAP_UPDATE_ENTRY: usize = 0x0232_2ea0;
    pub const MAP_BIND_INPUT: usize = 0x0232_3df0;
    pub const MAP_UNBIND_INPUT: usize = 0x0232_2a20;
    pub const MAP_DTOR_ENTRY: usize = 0x0232_2dc0;
    pub const MAP_GET_CAM_SITE: usize = 0x0232_2ec3;
    pub const MAP_GET_CAM_TARGET: usize = 0x0232_4020;
    pub const MAP_HOVER_COORDS_SITE: usize = 0x0232_3009;
    pub const MAP_HOVER_COORDS_TARGET: usize = 0x0232_4d50;
    pub const MAP_CENTER_CURSOR_SITE: usize = 0x0232_3392;
    pub const MAP_ADD_TARGET_DELTA: usize = 0x022d_aac0;
    pub const MAP_ZOOM_STEP_PIVOT: usize = 0x022d_af20;
    pub const MAP_SCREEN_NORM_TO_WORLD: usize = 0x022d_a8c0;
    pub const MAP_SET_INTERIOR_MODE: usize = 0x022d_a980;
    pub const MAP_ON_DRAG_POST: usize = 0x022c_9be0;
    pub const MAP_SET_CURSOR_NORM: usize = 0x0232_46d0;
    pub const MAP_INIT_CURSOR: usize = 0x0232_4060;
    pub const MAP_SET_CURSOR_ACTIVE: usize = 0x0232_40c0;
    pub const MAP_MARK_PANNED: usize = 0x0232_4120;
    pub const MAP_MGR_RESET_IDLE: usize = 0x022d_dfc0;
}

/// `mousehook.rs` direct 1:1 mouse camera RVAs.
pub mod mousehook {
    pub const LOOK_PULL: usize = 0x00e4_e3d0;
    pub const ENGINE_TIME_MS: usize = 0x0abb_ef40;
    pub const ENGINE_FRAME: usize = 0x0abb_ef44;
    pub const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
    pub const USER_PAUSE: usize = 0x0abb_e2e0;
    pub const MENU_PAUSE: usize = 0x0abb_e2e1;
    pub const SYS_PAUSE: usize = 0x0744_6278;
    pub const LOCAL_PLAYER: usize = 0x0ab5_6e38;
    pub const UI_HUD_MGR: usize = 0x0999_abd8;
    pub const HUD_STD_STATE_VFN: usize = 0x04df_8430;
    pub const FOV_PUBLISH_CALL: usize = 0x00c6_cb20;
    pub const FOV_PUBLISH_TARGET: usize = 0x00f5_1cb0;
}

/// `mousehook/linearlook.rs` linear mouse look turn-scale RVAs.
pub mod linearlook {
    pub const TURN_SCALE_CALL: usize = 0x00a0_51d7;
    pub const TURN_SCALE: usize = 0x00a0_5220;
    pub const TURN_SCALE_TAIL_AT: usize = 0x00a0_52ae;
    pub const TIMER_PICK_AT: usize = 0x00a0_5171;
    pub const ENGINE_TIMER: usize = 0x0abb_ef40;
    pub const OTHER_TIMER: usize = 0x0a95_8358;
}

/// `mouselook/phone.rs` touch-phone `fwuiWidget` RVAs.
pub mod phone {
    pub const CONTROLLER: u64 = 0x061b_9f10;
    pub const FOCUS_WIDGET: usize = 0x0230_b6e0;
    pub const SCALER: u64 = 0x0631_2440;
    pub const LAYER_CLASS: u64 = 0x0631_a9a0;
    pub const INVALIDATE: usize = 0x0076_c100;
    pub const PAINT_PASS: usize = 0x0530_d5e0;
    pub const SELECT_NEAREST: usize = 0x0232_ed00;
    pub const SECTION: u64 = 0x0631_ad00;
    pub const ITEM_PLACE: usize = 0x02a2_94d0;
    pub const LIST_WIDGET: usize = 0x0232_8ed0;
    pub const CONTEXT: usize = 0x0160_1b90;
    pub const SET_COLUMN: usize = 0x0232_e8f0;
    pub const SET_ROW: usize = 0x0232_e910;
    pub const SET_ACTIVE: usize = 0x0232_e930;
    pub const NO_REPEAT: usize = 0x0230_b090;
    pub const TAKE_OVER: usize = 0x0232_e720;
    pub const UNSELECT: usize = 0x0230_b540;
    pub const LEAVE_LIST: usize = 0x0232_e8a0;
    pub const SELECTABLE: usize = 0x00c8_0b90;
    pub const SCROLL_BY: usize = 0x02a2_a4e0;
    pub const SCROLL_RANGE: usize = 0x058c_8c50;
    pub const SCROLL_TO: usize = 0x02a2_8cd0;
    pub const SCROLLED: usize = 0x02a2_a680;
    pub const SHOW_ITEM: usize = 0x02a3_f3b0;
    pub const SHOW_PART: usize = 0x02a3_f070;
    pub const LONG_LIST: u64 = 0x0631_b060;
    pub const ITEM_INDEX: usize = 0x02a2_d4f0;
    pub const SHIFT_ROWS: usize = 0x0631_71c0;
    pub const SEND: usize = 0x01b1_9f00;
    pub const EVENTS: usize = 0x0078_7a40;
}

/// `recguard.rs` type-0x1a record-set 16-bit capacity overflow guard RVAs.
pub mod recguard {
    pub const PUSHER: usize = 0x04e4_e010;
    pub const KILL: usize = 0x04e4_e790;
    pub const KILL_RELEASE_CALL: usize = 0x04e4_e7ba;
    pub const COMPACT: usize = 0x0529_6600;
    pub const GROW_CAP_STORE: usize = 0x04da_2eac;
    pub const DEDUP_EXEMPTION: usize = 0x04e4_e59e;
    pub const PUSHER_CALL_SITE: usize = 0x04e4_df49;
}

/// `screenfx.rs` zero-shader-recompile post-processing toggle RVAs.
pub mod screenfx {
    pub const BUILD_CALL_SITE: usize = 0x0162_dda4;
    pub const BUILDER: usize = 0x0162_ddb0;
    pub const VALUES: usize = 0x0ab4_8d40;
    pub const VIGNETTE_TABLES: [usize; 2] = [0x0765_9a80, 0x0765_9b90];
}

/// `settings/pause.rs` native pause-menu RBF reader & label hooks.
pub mod pause {
    pub const READ_STREAM: u32 = 0x051d_2260;
    pub const DESTROY_RBF_READER: u32 = 0x0164_2120;
    pub const LOOKUP_TEXT: u32 = 0x0375_d280;
    pub const RBF_CTOR_CALLS: [u32; 2] = [0x0406_5888, 0x016b_31e8];
    pub const RBF_CTOR: u32 = 0x016b_3200;
}

/// `timecycle.rs` `CTimecycle` modifier dial RVAs.
pub mod timecycle {
    pub const TC_APPLY_RVA: usize = 0x0049_4ca0;
    pub const TC_CHECK_RVA: usize = 0x065d_9a20;
    pub const VALUES_RVA: usize = 0x0ab4_8d40;
}

/// `ultrawide.rs` ultrawide & 16:10 frustum/safezone RVAs.
pub mod ultrawide {
    pub const FRUSTUM_ASPECT_SITE: usize = 0x0073_7d0d;
    pub const FRUSTUM_ASPECT_TARGET: usize = 0x0073_c0d0;
    pub const OUTPUT_ASPECT_RVA: usize = 0x0a94_3960;
    pub const VFOV_SYNC_SITE: usize = 0x0073_7ba6;
    pub const VFOV_SYNC_TARGET: usize = 0x053a_f7f0;
    pub const SAFEZONE_SITE_1: usize = 0x01f6_9e02;
    pub const SAFEZONE_TARGET_1: usize = 0x005c_61a0;
    pub const SAFEZONE_SITE_2: usize = 0x012a_5051;
    pub const SAFEZONE_TARGET_2: usize = 0x007b_d520;
    pub const SAFEZONE_REFRESH_SITE: usize = 0x01e0_fd30;
    pub const UI_WIDTH_RVA: usize = 0x092d_7924;
    pub const UI_HEIGHT_RVA: usize = 0x092d_7928;
    pub const SAFEZONE_VTABLE_RVA: usize = 0x061a_16d0;
    pub const VIEWBOX_VTABLE_RVA: usize = 0x0631_2440;
    pub const VIEWBOX_PARAMS_VTABLE_RVA: usize = 0x0630_ff60;
    pub const SAFEZONE_VISIT_THUNK_RVA: usize = 0x022c_2a90;
    pub const SAFEZONE_VISITOR_BUILD_RVA: usize = 0x01f6_9dec;
    pub const SAFEZONE_VISITOR_CALL_RVA: usize = 0x005c_633a;
}

/// `vehicle.rs` vehicle seat, camera director, and auto-center RVAs.
pub mod vehicle {
    pub const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
    pub const USER_PAUSE: usize = 0x0abb_e2e0;
    pub const MENU_PAUSE: usize = 0x0abb_e2e1;
    pub const SYS_PAUSE: usize = 0x0744_6278;
    pub const LOCAL_PLAYER: usize = 0x0ab5_6e38;
    pub const AUTO_CENTER_CALL_SITE: usize = 0x007c_5ee1;
    pub const AUTO_CENTER_UPDATE: usize = 0x00b6_9900;
    pub const CAM_GAMEPLAY_DIRECTOR: usize = 0x099f_ece8;
    pub const CAM_CINEMATIC_DIRECTOR: usize = 0x098c_1470;
    pub const CAM_CINEMATIC_ALT_DIRECTOR: usize = 0x098c_1478;
    pub const CAM_DOMINANT_DIRECTOR: usize = 0x098c_14e8;
    pub const PED_COMP_STRIDE: usize = 0x0abb_eecc;
    pub const PED_COMP_MAP: usize = 0x0abb_eed8;
    pub const PED_COMP_POOLS: usize = 0x0abb_eee8;
    pub const PED_POOL: usize = 0x0abb_6918;
    pub const ENTITY_POOL_PED: usize = 0x0abb_e7d8;
    pub const GLOBAL_COMP_REGISTRY: usize = 0x0abb_f3b0;
    pub const GAME_CLOCK: usize = 0x0ab5_cdc0;
}

/// `modules/waits.rs` `Sleep` caller identification RVAs.
pub mod waits {
    /// Return address RVA of the audio mixer thread's `Sleep` call.
    pub const MIXER_PACER_RET: usize = 0x01e9_51bb;
}

/// `modules/gameinput/haptics.rs` standalone DualSense WASAPI haptics RVAs.
pub mod gameinput_haptics {
    pub const OUTPUT_STEP: usize = 0x04e5_9960;
    pub const MANAGER: usize = 0x0a92_4088;
    pub const PAD_HAPTICS_ID: usize = 0x0aa3_6944;
}

/// `modules/gameinput/minigame.rs` control-table minigame pointing RVAs.
pub mod minigame {
    pub const CONTROLS_COUNT: usize = 0x0ab7_7bd4;
    pub const SOURCES_CAP: usize = 0x0ab7_7e80;
}

/// `modules/gameinput/dualsense/` PS5-parity DualSense hook RVAs.
pub mod dualsense {
    /// Title pad class apply routine and its vtable slot.
    pub const APPLY: usize = 0x00c1_6250;
    pub const APPLY_SLOT: usize = 0x065f_1cf0;

    /// `dualsense/haptics.rs` mixer submix & PS5 gain RVAs.
    pub mod haptics {
        pub const OUTPUT_STEP: usize = 0x04e5_9960;
        pub const MANAGER: usize = 0x0a92_4088;
        pub const PAD_HAPTICS: usize = 0x0aa3_6944;
        pub const GAIN_NAME: usize = 0x05ad_0dd4;
    }

    /// `dualsense/limiter.rs` Adaptive Speed Limiter RVAs.
    pub mod limiter {
        pub const CALL_SITE: usize = 0x0381_fee6;
        pub const RESUME: usize = 0x0381_ff77;
        pub const PAST_STAMP: usize = 0x0381_fef4;
        pub const KILL_SWITCH: usize = 0x04fa_7490;
        pub const VEHICLE_SLOT_18: usize = 0x0505_72a0;
        pub const SET_FLAG: usize = 0x01a7_b4d0;
        pub const UPDATE_CONTROLS: usize = 0x02e1_6180;
        pub const DRIVER_CHECK: usize = 0x04fe_3840;
        pub const VEHICLE_CHECK: usize = 0x04eb_36c0;
    }

    /// `dualsense/notch.rs` R2 vehicle throttle notch RVAs.
    pub mod notch {
        pub const CALL_SITE: usize = 0x00d1_ab6a;
        pub const PRODUCER: usize = 0x00d1_b510;
        pub const PLAYER_VEHICLE: usize = 0x04dd_7540;
        pub const CONTROL_MODE: usize = 0x0074_f3b0;
        pub const PROFILE_CHOOSER: usize = 0x00d1_bc90;
        pub const PRODUCER_GATE: usize = 0x00d1_bab0;
        pub const SOURCE_FIND: usize = 0x00d1_b0b0;
        pub const SOURCE_GET: usize = 0x00d1_b010;
        pub const COMPONENT_12: usize = 0x04ec_2d10;
        pub const COMPONENT_17: usize = 0x04e2_4670;
    }

    /// `dualsense/rumble.rs` PS5 motor split & shake RVAs.
    pub mod rumble {
        pub const CURVE: usize = 0x043a_2ba0;
        pub const SHAKE: usize = 0x0112_d920;
        pub const TRACKS: usize = 0x0223_4860;
        pub const SHAKE_MULTIPLIER: usize = 0x0684_8190;
        pub const SUBMIT: usize = 0x0112_d9d0;
        pub const MANAGER: usize = 0x0ab7_78d0;
    }

    /// `dualsense/speaker.rs` PS5 `Pad` mix group & police-radio routing RVAs.
    pub mod speaker {
        pub const MAKERS_CALL: usize = 0x01d2_dd9d;
        pub const PAD_HAPTICS_MAKER: usize = 0x05cb_2fd0;
        pub const MAKE_GROUP: usize = 0x0180_e380;
        pub const REGISTER_GROUP: usize = 0x058f_baa0;
        pub const FALLBACK: usize = 0x04de_69cf;
        pub const LOOKUP: usize = 0x04de_7250;
        pub const LOOKUP_CALL: usize = 0x04de_6ab3;
        pub const SELECTOR_6: usize = 0x04de_6bc0;
        pub const SELECTOR_6_CASE: usize = 0x04de_6fbc;
        pub const SEND: usize = 0x04de_7800;
        pub const PAN_SEND: usize = 0x04de_7060;
        pub const RADIO_GROUP_STORE: usize = 0x00b9_a3bd;
        pub const RADIO_UPDATE: usize = 0x00b9_9f80;
        pub const SOUND_OF_HANDLE: usize = 0x04da_31b0;
        pub const SOUND_STOP: usize = 0x0095_19a0;
    }

    /// `dualsense/vehicle.rs` car engine haptics settings lookup RVAs.
    pub mod vehicle {
        pub const LOOKUP: usize = 0x0083_ca10;
        pub const FIND: usize = 0x0083_ca40;
    }

    /// `dualsense/watch.rs` diagnostic haptic-level watcher RVAs.
    pub mod watch {
        pub const COMBINE_CALL: usize = 0x0148_13ca;
        pub const COMBINE: usize = 0x04dd_2000;
        pub const ROUTE: usize = 0x04de_6a20;
        pub const SEND: usize = 0x04de_7140;
        pub const SETTER: usize = 0x051e_3e40;
        pub const SETTER_CALLS: [usize; 12] = [
            0x0019_092b, 0x004a_7cd6, 0x0083_a61c, 0x0083_b985, 0x0083_bce4, 0x00c0_2bbe,
            0x00e8_a2a4, 0x00f9_0e86, 0x0171_4823, 0x0178_cf04, 0x051e_37ab, 0x051e_3830,
        ];
        pub const POOLS: usize = 0x0ab7_3aa0;
        pub const SLOT_SIZE: usize = 0x0ab7_3a8c;
        pub const CURRENT: usize = 0x09e2_fecc;
    }
}

/// `modules/waits.rs` loading-screen tick handover (`W37-B05`, `02-larpcity 33533944a`).
/// Read-only return-address matching + code-byte verification (`0` binary patches).
pub mod loadwait {
    /// Return address RVA of the main thread's `Sleep(1)` inside the loading-screen loop.
    pub const MAIN_SLEEPS: usize = 0x023c_f729;
    /// Return address RVA of the render thread's `Sleep(2)` inside the frame limiter.
    pub const RENDER_SLEEPS: usize = 0x0012_073e;
    /// Timestamp word written once per loading-screen tick posted by the main thread.
    pub const TICK: usize = 0x0a21_0d98;
    /// Loading-screen active flag (`0` when no loading screen is up).
    pub const SCREEN: usize = 0x0745_3ed0;

    /// Verification signatures establishing the four RVAs above for retail `1.0.2.1`.
    pub const CODE: [(usize, &[u8]); 4] = [
        // mov [TICK], rax
        (0x023c_f6ea, &[0x48, 0x89, 0x05, 0xa7, 0x16, 0xe4, 0x07]),
        // poll done; Sleep(1); call; loop
        (
            0x023c_f716,
            &[
                0xe8, 0x65, 0xbb, 0xff, 0xff, 0x84, 0xc0, 0x75, 0x16, 0xb9, 0x01, 0x00, 0x00,
                0x00, 0xe8, 0x77, 0xf5, 0x55, 0xfe, 0xe8, 0x22, 0x3e, 0xf4, 0xfd, 0xeb, 0xe6,
            ],
        ),
        // Sleep(2); return "not yet"
        (
            0x0012_0734,
            &[0xb9, 0x02, 0x00, 0x00, 0x00, 0xe8, 0x62, 0xe5, 0x80, 0x00, 0xb0, 0x01],
        ),
        // mov eax, [SCREEN]
        (0x0225_72d5, &[0x8b, 0x05, 0xf5, 0xcb, 0x1f, 0x05]),
    ];
}
