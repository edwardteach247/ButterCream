//! Retail `1.0.2.1` Wave 28 (`NS3-8.1 #11`) consolidated crash, high-FPS save,
//! script-rate, GI Ultra mirror, cutscene-query, clean-room `WL-S06`, and
//! `02-larpcity #1633` VEH gone-object/stand-in RVA & verified byte tables.
//!
//! Kept strictly under `crates/larp-titledb/` so `apps/larp/` and
//! `crates/larp-loader/` stay at `architecture_lint` `0/0/0`.
//!
//! All offsets and instruction masks are verified byte-for-byte against retail
//! `game_scarlett_master.exe` `1.0.2.1`
//! (BLAKE3 `b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93`):
//! - [`save_wait`]: `116-ryuki a54a976` / Beer `0.15.5` (`GPL-3.0-or-later`)
//! - [`script_rate`]: `84-victory-ma 5202b23f6` (`GPL-3.0-or-later`)
//! - [`end_stop`]: `116-ryuki a54a976` `dead_ends.rs` (`GPL-3.0-or-later`;
//!   complements live `w22_fixes::install_script_shutdown_gc`)
//! - [`small_pool`]: `116-ryuki a54a976` `small_pool.rs` / `larp-more-better #873` (`GPL-3.0-or-later`)
//! - [`name_sets`]: `116-ryuki a54a976` `title_stops.rs` / Jaxe `1aa48b0` (`GPL-3.0-or-later`)
//! - [`karma_fills`]: `108-karma 8a10885` (`GPL-3.0-or-later`)
//! - [`wl_s06`]: `[CLEAN-ROOM ONLY]` derived directly from retail `1.0.2.1` machine code
//! - [`wl_a05`]: `09-darner 602a3fa7` `engine/cutscene_question.rs` (`GPL-3.0-or-later`)
//! - [`gi_ultra_mirror_cells`]: `09-darner 171b59a8` `engine/small.rs` (`GPL-3.0-or-later`, `WL-A04`)
//! - [`veh_gone`]: `02-larpcity 3a4cf54bd` (`#1633`) + `8644d7615` (`#1671`, `GPL-3.0-or-later`, read-only)


/// `A-01` `save_wait`: replaces retail's frame-counted buffer deadline
/// (`+0x1420E90` writer & `+0x25967D0` expiry check) with the title's unpaused
/// millisecond clock (`+0xA943768`) scaled at `20 FPS` (`50 ms/frame`, so a
/// 100-frame save request waits 5,000 ms regardless of frame rate `> 100 FPS`).
pub mod save_wait {
    /// `.pdata [0x1420e90..0x1420f08]`: `(handle, bytes, kind, category, frames)`.
    pub const REQUEST_RVA: usize = 0x0142_0E90;
    pub const REQUEST_ENTRY: [u8; 5] = [0x41, 0x57, 0x41, 0x56, 0x56];
    pub const REQUEST_CALL_RELEASE_RVA: usize = 0x0142_0EAF;
    pub const REQUEST_CALL_RELEASE_ORIG: [u8; 5] = [0xE8, 0x8C, 0x8A, 0x29, 0xFF];
    pub const REQUEST_CALL_CREATE_RVA: usize = 0x0142_0EC2;
    pub const REQUEST_CALL_CREATE_ORIG: [u8; 5] = [0xE8, 0x09, 0x4E, 0xFB, 0x00];
    pub const REQUEST_CALL_LOOK_RVA: usize = 0x0142_0ED9;
    pub const REQUEST_CALL_LOOK_ORIG: [u8; 5] = [0xE8, 0x82, 0xFB, 0xDA, 0x03];
    pub const REQUEST_CALL_ASK_RVA: usize = 0x0142_0EE6;
    pub const REQUEST_CALL_ASK_ORIG: [u8; 5] = [0xE8, 0x55, 0xED, 0xBC, 0x03];

    /// `.pdata [0x25967d0..0x2596806]`: `(handle) -> u8` (non-zero if expired).
    pub const EXPIRED_RVA: usize = 0x0259_67D0;
    pub const EXPIRED_ENTRY: [u8; 5] = [0x56, 0x48, 0x83, 0xEC, 0x20];
    pub const EXPIRED_CALL_RESIDENT_RVA: usize = 0x0259_67DE;
    pub const EXPIRED_CALL_RESIDENT_ORIG: [u8; 5] = [0xE8, 0xFD, 0xDF, 0xF9, 0x02];
    pub const EXPIRED_CALL_RELEASE_RVA: usize = 0x0259_67F5;
    pub const EXPIRED_CALL_RELEASE_ORIG: [u8; 5] = [0xE8, 0x46, 0x31, 0x12, 0xFE];

    /// Helper functions invoked by `REQUEST_RVA` and `EXPIRED_RVA`.
    pub const RELEASE_RVA: usize = 0x006B_9940;
    pub const CREATE_RVA: usize = 0x023D_5CD0;
    pub const LOOK_RVA: usize = 0x051D_0A60;
    pub const ASK_RVA: usize = 0x04FE_FC40;
    pub const RESIDENT_RVA: usize = 0x0553_47E0;

    /// Retail `.data` globals: unpaused clock (ms), buffer module id, frame counter.
    pub const UNPAUSED_CLOCK_MS_RVA: usize = 0x0A94_3768;
    pub const BUFFER_MODULE_RVA: usize = 0x0764_A92C;
    pub const FRAME_COUNT_RVA: usize = 0x0ABB_EF44;

    /// Byte offset of the deadline `u32` inside the `[u32; 2]` buffer handle.
    pub const DEADLINE_OFF: usize = 4;
    /// Frame-to-ms conversion rate (`20 FPS` = `50 ms/frame`, never shorter than console 30 FPS).
    pub const SLOWEST_FRAMES_PER_SECOND: u32 = 20;
}

/// `A-01` `script_rate`: caps uncapped (`> 300`) frame-rate answers returned to
/// scripts at `60` FPS while passing explicit limits (`<= 300`) verbatim.
pub mod script_rate {
    /// `.pdata [0x3e87e50..0x3e87e9c]`: `call 0x03EA_F5D0` inside script query.
    pub const ASK_RVA: usize = 0x03E8_7E6E;
    pub const ASK_CALL_ORIG: [u8; 5] = [0xE8, 0x5D, 0x77, 0x02, 0x00];
    pub const ASK_WINDOW_ORIG: [u8; 14] = [
        0xE8, 0x5D, 0x77, 0x02, 0x00, 0x48, 0x8B, 0x4E, 0x08, 0x48, 0x98, 0x48, 0x89, 0x01,
    ];
    pub const RATE_FN_RVA: usize = 0x03EA_F5D0;
    pub const FASTEST_CONSOLE_FPS: i32 = 60;
    pub const HIGHEST_EXPLICIT_CAP_FPS: i32 = 300;
}

/// `A-01` `end_stop`: turns the session-end script-pool leftover debugger trap
/// (`int3` at `+0x03DD_E8AD`) into a `nop`, complementing live multi-pass
/// `w22_fixes::install_script_shutdown_gc` (`+0x029D_FB69`).
pub mod end_stop {
    /// `.pdata [0x3dde870..0x3dde92e]`: 24-byte window spanning `STOP_RVA`.
    pub const WINDOW_RVA: usize = 0x03DD_E89C;
    pub const WINDOW_ORIG: [u8; 24] = [
        0x83, 0x7E, 0x2C, 0x00, 0x74, 0x0B, 0x49, 0xC1, 0xE0, 0x02, 0x31, 0xD2, 0xE8, 0xD3, 0x1C,
        0x16, 0x02, 0xCC, 0x8B, 0x3E, 0x85, 0xFF, 0x74, 0x46,
    ];
    pub const STOP_RVA: usize = 0x03DD_E8AD;
    pub const STOP_ORIG: [u8; 1] = [0xCC];
    pub const STOP_PATCH: [u8; 1] = [0x90];
}

/// `A-01` `small_pool`: scales the 16-byte element pool from `40,000` up to
/// `60,000` (`< 0xFFFE` 16-bit empty sentinel, `+320 KiB`), preventing the
/// 60–70 minute `int3` crash at `+0x03E4_25DA`. Strictly disjoint from
/// `TextureRoomMade` (`0x05DC_1061`) and `poolfix.rs` worker pools.
pub mod small_pool {
    pub const MAKER_START_RVA: usize = 0x05DC_1000;
    pub const MAKER_END_RVA: usize = 0x05DC_1061;
    pub const MAKER_CALL_RVA: usize = 0x05DC_1020;
    pub const MAKER_CALL_ORIG: [u8; 5] = [0xE8, 0x1B, 0xDF, 0x30, 0xFF];
    pub const LOOKUP_RVA: usize = 0x050C_EF40;
    pub const LOOKUP_ENTRY: [u8; 7] = [0x85, 0xD2, 0x74, 0x2A, 0x41, 0x89, 0xD2];
    pub const POOL_NAME_HASH: u32 = 0xFD0C_01EF;
    pub const POOL_GLOBAL_RVA: usize = 0x098D_26A0;
    pub const TAKE_INT3_RVA: usize = 0x03E4_25DA;
    pub const ELEMENT_BYTES: u32 = 16;
    pub const DEFAULT_SCALE: u32 = 4;
    /// Strictly below the 16-bit empty free-list sentinel (`0xFFFE`).
    pub const MAX_ELEMENTS: u32 = 60_000;
}

/// `A-01` `name_sets`: drops the 28th overflow name in fixed 27-entry name sets
/// cleanly instead of executing `int3` at `+0x02B2_258F`.
pub mod name_sets {
    /// `.pdata [0x2b224d0..0x2b2275c]`: `int3; mov ebx,[rcx]; imul edx,ebx,0x570; mov rdi,rbx`.
    pub const STOP_RVA: usize = 0x02B2_258F;
    pub const STOP_ORIG: [u8; 12] = [
        0xCC, 0x8B, 0x19, 0x69, 0xD3, 0x70, 0x05, 0x00, 0x00, 0x48, 0x89, 0xDF,
    ];
    /// Function epilogue (`pop rbx..pop r15; ret`) returning `rax = place`.
    pub const EPILOGUE_RVA: usize = 0x02B2_26F6;
    pub const EPILOGUE_ORIG: [u8; 13] = [
        0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3,
    ];
    /// Stack offset of the caller's return address inside the `call_stub` target
    /// (`8` pushed callee-saved registers + `8`-byte stub return address).
    pub const CALLER_RSP_OFFSET: u8 = 0x48;
}

/// `A-01` `karma_fills` (`108-karma 8a10885`): bounds-checks 1-based Scaleform
/// menu shape fill (`+0x0077_45F0`) and line (`+0x002B_8B10`) lookups, clearing
/// the output struct and releasing held objects via `LET_GO` (`+0x0503_E5C0`).
pub mod karma_fills {
    /// `.pdata [0x7745f0..0x774647]`: `push rsi; push rdi; push rbx; sub rsp, 0x20`.
    pub const FILL_RVA: usize = 0x0077_45F0;
    pub const FILL_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
    /// `.pdata [0x2b8b10..0x2b8baf]`: `push rsi; push rdi; push rbx; sub rsp, 0x20`.
    pub const LINE_RVA: usize = 0x002B_8B10;
    pub const LINE_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
    /// Leaf refcount decrement + virtual deleting destructor on zero.
    pub const LET_GO_RVA: usize = 0x0503_E5C0;
    pub const LET_GO_ENTRY: [u8; 7] = [0xF0, 0xFF, 0x49, 0x08, 0x74, 0x01, 0xC3];

    pub const FILL_COUNT_OFF: usize = 0x28;
    pub const LINE_COUNT_OFF: usize = 0x2C;
    pub const FILL_PLAIN_BYTES: usize = 4;
    pub const LINE_PLAIN_BYTES: usize = 0x14;
    pub const FILL_HELD_OFFS: [usize; 1] = [0x08];
    pub const LINE_HELD_OFFS: [usize; 2] = [0x18, 0x20];
}

/// `WL-S06` (`[CLEAN-ROOM ONLY]`): 3 retail `1.0.2.1` crash/OOB fixes derived
/// directly from retail `game_scarlett_master.exe` `.pdata` & machine code:
/// 1. `0x053F_EB7B` (`LAST_QUEUE`): exit loop when local queue count reaches `0`
///    instead of unconditionally jumping back on a shared global flag (fixes
///    post-teleport stack underflow / OOB `memmove`).
/// 2. `0x04E6_85C1` (`NO_MODEL_LOADED`, plus leaf helper `0x04E6_85F4`): return
///    `0` (`false`) for the `0x0FFF_FFFF` invalid-model sentinel instead of
///    loading `0xFFFF_FFFF` and indexing `[table + 0xFFFF_FFFF * 4]` (+16 GiB OOB).
/// 3. `0x044F_4190` / `0x044F_41A4` (`OBJECT_FLAG`): guard null lookup result
///    before reading `[rax + 0xE5D]` bit 6 (matching sibling function `0x044F_41C0`).
pub mod wl_s06 {
    /// `.pdata [0x53fea70..0x53feb94]`: local queue decrement + loop branch.
    pub const LAST_QUEUE_RVA: usize = 0x053F_EB7B;
    /// `mov eax,[rsi+4]; dec eax; mov [rsi+4],eax; jmp 0x053F_EB34`.
    pub const LAST_QUEUE_ORIG: [u8; 10] = [0x8B, 0x46, 0x04, 0xFF, 0xC8, 0x89, 0x46, 0x04, 0xEB, 0xAF];
    /// `dec dword ptr [rsi+4]; mov eax,[rsi+4]; jnz 0x053F_EB34; nop2`.
    pub const LAST_QUEUE_PATCH: [u8; 10] = [0xFF, 0x4E, 0x04, 0x8B, 0x46, 0x04, 0x75, 0xB1, 0x66, 0x90];
    pub const LAST_QUEUE_LOOP_TARGET_RVA: usize = 0x053F_EB34;
    pub const LAST_QUEUE_EPILOGUE_RVA: usize = 0x053F_EB85;
    pub const LAST_QUEUE_EPILOGUE_ORIG: [u8; 15] = [
        0x48, 0x83, 0xC4, 0x30, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5E, 0x41, 0x5F, 0xC3,
    ];

    /// `.pdata [0x4e68560..0x4e685c8]`: `IsModelLoaded(u32) -> u8`.
    pub const NO_MODEL_ENTRY_RVA: usize = 0x04E6_8560;
    pub const NO_MODEL_ENTRY_ORIG: [u8; 22] = [
        0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xC8, 0x89, 0xCE, 0x25, 0xFF, 0xFF, 0xFF, 0x0F,
        0x3D, 0xFF, 0xFF, 0xFF, 0x0F, 0x74, 0x4B,
    ];
    pub const NO_MODEL_EPILOGUE_RVA: usize = 0x04E6_8595;
    pub const NO_MODEL_EPILOGUE_ORIG: [u8; 7] = [0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5E, 0xC3];
    /// Sentinel branch: `mov eax, 0xFFFFFFFF; jmp 0x04E6_8576` -> `xor eax, eax; jmp 0x04E6_8595; nop3`.
    pub const NO_MODEL_SITE_RVA: usize = 0x04E6_85C1;
    pub const NO_MODEL_SITE_ORIG: [u8; 7] = [0xB8, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0xAE];
    pub const NO_MODEL_SITE_PATCH: [u8; 7] = [0x31, 0xC0, 0xEB, 0xD0, 0x90, 0x90, 0x90];

    /// Leaf helper `0x04E6_85D0`: `IsModelBitSet(u32) -> u8` (same `0x0FFF_FFFF -> -1` OOB bug).
    pub const NO_MODEL_BIT_ENTRY_RVA: usize = 0x04E6_85D0;
    pub const NO_MODEL_BIT_ENTRY_ORIG: [u8; 14] = [
        0x81, 0xE1, 0xFF, 0xFF, 0xFF, 0x0F, 0x81, 0xF9, 0xFF, 0xFF, 0xFF, 0x0F, 0x74, 0x16,
    ];
    /// Sentinel branch: `mov ecx, 0xFFFFFFFF; jmp 0x04E6_85DE` -> `xor eax, eax; ret; nop4`.
    pub const NO_MODEL_BIT_SITE_RVA: usize = 0x04E6_85F4;
    pub const NO_MODEL_BIT_SITE_ORIG: [u8; 7] = [0xB9, 0xFF, 0xFF, 0xFF, 0xFF, 0xEB, 0xE3];
    pub const NO_MODEL_BIT_SITE_PATCH: [u8; 7] = [0x31, 0xC0, 0xC3, 0x90, 0x90, 0x90, 0x90];

    /// `.pdata [0x44f4190..0x44f41b8]`: full 40-byte function reading `[rax + 0xE5D]` without null check.
    pub const OBJ_FLAG_FN_RVA: usize = 0x044F_4190;
    pub const OBJ_FLAG_FN_ORIG: [u8; 40] = [
        0x48, 0x83, 0xEC, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x1B, 0x8B, 0x89, 0x9C, 0x00, 0x00, 0x00,
        0xE8, 0xBC, 0xD6, 0xAA, 0x00, 0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00, 0x24, 0x40, 0xC0, 0xE8,
        0x06, 0x48, 0x83, 0xC4, 0x28, 0xC3, 0x31, 0xC0, 0xEB, 0xF7,
    ];
    /// First two whole instructions (`sub rsp, 0x28; test rcx, rcx`); leaves `OBJ_FLAG_READ_RVA` untouched.
    pub const OBJ_FLAG_ENTRY_LEN: usize = 7;
    pub const OBJ_FLAG_READ_RVA: usize = 0x044F_41A4;
    pub const OBJ_FLAG_LOOKUP_RVA: usize = 0x04FA_1860;
    pub const OBJ_FLAG_ID_OFF: usize = 0x9C;
    pub const OBJ_FLAG_BYTE_OFF: usize = 0x0E5D;
    pub const OBJ_FLAG_BIT_MASK: u8 = 0x40;
    pub const OBJ_FLAG_BIT_SHIFT: u8 = 6;
}

/// `WL-A05` (`09-darner 602a3fa7`): guards `is_cutscene_playing` (`+0x01D7_B380`)
/// against null running-script dereference at `+0x01D7_B3B0` during world load.
pub mod wl_a05 {
    use crate::PrologueByte;
    /// `.pdata [0x1d7b380..0x1d80df8]`: `push r15..rbx; sub rsp, 0x68`.
    pub const IS_CUTSCENE_PLAYING_RVA: usize = 0x01D7_B380;
    pub const IS_CUTSCENE_PLAYING_ENTRY: [u8; 12] = [
        0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x68,
    ];
    /// Leaf TLS reader for the running script id (`mov rax, gs:[0x58]; mov rax, [rax]; mov rdx, [rax+0x1478]`).
    pub const SCRIPT_NUMBER_RVA: usize = 0x04F6_1F00;
    /// Uses [`PrologueByte::TlsMovGs`] so verification succeeds under raw PE,
    /// `LARP_TLS_DIRECT` inline TEB slots, and legacy TLS thunks.
    pub const SCRIPT_NUMBER_MASK: &[PrologueByte] = &[
        PrologueByte::TlsMovGs,
        PrologueByte::Exact(0x48),
        PrologueByte::Exact(0x8B),
        PrologueByte::Exact(0x00),
        PrologueByte::Exact(0x48),
        PrologueByte::Exact(0x8B),
        PrologueByte::Exact(0x90),
        PrologueByte::Exact(0x78),
        PrologueByte::Exact(0x14),
        PrologueByte::Exact(0x00),
        PrologueByte::Exact(0x00),
    ];
    /// `.pdata [0x4f61f30..0x4f6200d]`: resolves a script id to its script object pointer.
    pub const SCRIPT_OF_RVA: usize = 0x04F6_1F30;
    pub const SCRIPT_OF_ENTRY: [u8; 15] = [
        0x56, 0x48, 0x83, 0xEC, 0x20, 0x85, 0xC9, 0x75, 0x08, 0x31, 0xC0, 0x48, 0x83, 0xC4, 0x20,
    ];
    /// Retail `.data` global: active cutscene pointer checked before script lookup.
    pub const CUTSCENE_ACTIVE_PTR_RVA: usize = 0x0A9E_CAE0;
}

/// `WL-A04` (`09-darner 171b59a8` `engine/small.rs:69-89`): GI Ultra bounced-light
/// cell width (`0x06B4_DB50`, `ULTRA + 0xF0`). Stock Ultra sets `32` vs `16` on
/// Low/Medium/High, turning sunlit-room mirrors pink/blue.
pub mod gi_ultra_mirror_cells {
    pub const PRESETS_TABLE_RVA: usize = 0x06B4_D760;
    pub const PRESET_STRIDE: usize = 0x100;
    pub const CELL_WIDTH_OFF: usize = 0xF0;
    /// Low, Medium, High, and Ultra bounced-light cell width `u32` slots.
    pub const PRESET_CELL_WIDTH_RVAS: [usize; 4] = [
        0x06B4_D850,
        0x06B4_D950,
        0x06B4_DA50,
        0x06B4_DB50,
    ];
    pub const ULTRA_CELL_WIDTH_RVA: usize = 0x06B4_DB50;
    pub const STOCK_ULTRA_CELL_WIDTH: u32 = 32;
    pub const FIXED_CELL_WIDTH: u32 = 16;
}

/// `02-larpcity 3a4cf54bd` (`#1633`) + `8644d7615` (`#1671`, `GPL-3.0-or-later`):
/// 27 verified read-only gone-object (`18`: 7 original + 10 audio-mix effect +
/// 1 late-helper) and stand-in (`9`) `<64 KiB` null-read VEH sites, strictly
/// sorted ascending by `at` for lock-free binary search in
/// `larp-loader::script_guard`. List writes from `#1671` are strictly omitted.
pub mod veh_gone {
    /// Static read-only stand-in buffer substituted for `rax` on a null-read retry.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum StandInKind {
        /// Zero-filled aligned block (`STAND_IN_ZEROS_BYTES` bytes).
        Zeros,
        /// Inverted empty AABB (`min = (1,1,1,0)`, `max = (-1,-1,-1,0)`).
        EmptyBox,
    }

    /// One verified read of a gone object whose loop/function has a clean skip continuation.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct GoneObjectRow {
        pub at: usize,
        pub code: &'static [u8],
        pub reads: &'static [usize],
        pub end: usize,
        pub end_code: &'static [u8],
        /// Optional alternate continuation taken when `eax != 0`.
        pub or_else: Option<(usize, &'static [u8])>,
    }

    /// One verified read through `rax` of a gone object that retries safely against a stand-in.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct StandInReadRow {
        pub at: usize,
        pub code: &'static [u8],
        /// Expected value of `rax` at the fault (`0` or a fixed field offset like `0x70`).
        pub holds: usize,
        /// Displacement added to `rax` by the faulting instruction.
        pub field: usize,
        pub kind: StandInKind,
    }

    /// Byte length of the aligned zero stand-in block (covers `[rax + 0xE5D]` cleanly).
    pub const STAND_IN_ZEROS_BYTES: usize = 0x0E80;

    const PAIR_DONE: (usize, &[u8]) = (
        0x051C_3539,
        &[0x90, 0x48, 0x81, 0xC4, 0xB0, 0x00, 0x00, 0x00, 0x5B],
    );
    const PAIR_ENDS: (usize, &[u8]) = (0x051C_3534, &[0xE8, 0x17, 0x01, 0x00, 0x00]);
    const NEXT_FIXED: (usize, &[u8]) = (
        0x0131_AB2A,
        &[0x48, 0x8B, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, 0xFF, 0xC7, 0xE9],
    );
    /// `inc rdi; cmp rdi, 0x24; jne -0x16` (shared by two 36-effect audio mix loops).
    const NEXT_EFFECT: &[u8] = &[0x48, 0xFF, 0xC7, 0x48, 0x83, 0xFF, 0x24, 0x75, 0xEA];
    /// `nop; add rsp, 0x90` (shared epilogue for empty audio-mix effect commands).
    const COMMAND_DONE: (usize, &[u8]) = (
        0x04EE_E5CE,
        &[0x90, 0x48, 0x81, 0xC4, 0x90, 0x00, 0x00, 0x00],
    );

    const fn effect(
        at: usize,
        code: &'static [u8],
        reads: &'static [usize],
        end: usize,
        end_code: &'static [u8],
    ) -> GoneObjectRow {
        GoneObjectRow { at, code, reads, end, end_code, or_else: None }
    }

    /// All 18 verified read-only gone-object skip sites (`02-larpcity #1633` +
    /// `#1671`), strictly sorted ascending by `at`.
    pub const GONE_OBJECT_SITES: &[GoneObjectRow] = &[
        // Audio-mix effect teardown race (`#1671`): empty slot before clearing vtable
        // (`call [rax+0x20]` -> `mov qword ptr [rsi+rdi*8+0x508], 0`).
        effect(
            0x0007_ACF6,
            &[0xFF, 0x50, 0x20],
            &[0x20],
            0x0007_AD3D,
            &[0x48, 0xC7, 0x84, 0xFE, 0x08, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        ),
        // GC mark-object null/tagged cell header (`mov rbx, [rax+8]`).
        GoneObjectRow {
            at: 0x006E_03DB,
            code: &[0x48, 0x8B, 0x58, 0x08],
            reads: &[0x08, 0x0A],
            end: 0x006E_039A,
            end_code: &[
                0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5E, 0x41, 0x5F,
                0xC5, 0xF8, 0x77, 0xC3,
            ],
            or_else: None,
        },
        // Composite child state pass-on (`call [rax+0x28]`).
        GoneObjectRow {
            at: 0x00DA_B0F1,
            code: &[0xFF, 0x50, 0x28],
            reads: &[0x28],
            end: 0x00DA_B11F,
            end_code: &[0x8B, 0x86, 0x6C, 0x01, 0x00, 0x00, 0x48, 0x39, 0xC7, 0x72, 0x96],
            or_else: None,
        },
        // Composite child type query (`call [rax+0x90]`).
        GoneObjectRow {
            at: 0x00DA_B162,
            code: &[0xFF, 0x90, 0x90, 0x00, 0x00, 0x00],
            reads: &[0x90],
            end: 0x00DA_B196,
            end_code: &[0x49, 0x83, 0xC7, 0x08, 0x4C, 0x39, 0xFB, 0x75, 0xB4],
            or_else: None,
        },
        // Broken-object half A missing (`mov rax, [rcx]`).
        GoneObjectRow {
            at: 0x0131_A8C5,
            code: &[0x48, 0x8B, 0x01],
            reads: &[0x00],
            end: NEXT_FIXED.0,
            end_code: NEXT_FIXED.1,
            or_else: None,
        },
        // Broken-object half B missing (`mov rax, [rcx]`).
        GoneObjectRow {
            at: 0x0131_A90E,
            code: &[0x48, 0x8B, 0x01],
            reads: &[0x00],
            end: NEXT_FIXED.0,
            end_code: NEXT_FIXED.1,
            or_else: None,
        },
        // Late helper arriving after shared physics work ended (`#1671`):
        // `mov eax, [rdi+0x170]` -> exit `0x04BA_E5FF` (`mov eax, [rip+0x225a527]`).
        // The following `mov rcx, gs:[0x58]` is rewritten by `tls.rs` and excluded.
        GoneObjectRow {
            at: 0x04BA_E4FB,
            code: &[0x8B, 0x87, 0x70, 0x01, 0x00, 0x00],
            reads: &[0x0170],
            end: 0x04BA_E5FF,
            end_code: &[0x8B, 0x05, 0x27, 0xA5, 0x25, 0x02],
            or_else: None,
        },
        // Audio-mix effect notify all done (`#1671`): `call [rax+0x18]`.
        effect(0x04E5_978C, &[0xFF, 0x50, 0x18], &[0x18], 0x04E5_977B, NEXT_EFFECT),
        // Audio-mix effect completion poll (`#1671`): `mov rax, [rax+0x40]`.
        effect(0x04E5_984B, &[0x48, 0x8B, 0x40, 0x40], &[0x40], 0x04E5_983D, NEXT_EFFECT),
        // Audio-mix step caller query (`#1671`): `mov rax, [rax+0x48]`.
        effect(
            0x04E5_9AE4,
            &[0x48, 0x8B, 0x40, 0x48],
            &[0x48],
            0x04E5_9AA0,
            &[0x49, 0xFF, 0xC6, 0x49, 0x83, 0xFE, 0x24, 0x74, 0x61],
        ),
        // Audio-mix step leaf query (`#1671`): `mov rax, [rax+0x50]`.
        effect(
            0x04E5_9BCA,
            &[0x48, 0x8B, 0x40, 0x50],
            &[0x50],
            0x04E5_9B3F,
            &[0xC3, 0x8B, 0x96, 0xF8, 0x07, 0x00, 0x00],
        ),
        // Audio-mix effect command dispatch (`#1671`): `[rax+0x28|0x30|0x38]`.
        effect(0x04EE_E4EC, &[0x48, 0x8B, 0x40, 0x28], &[0x28], COMMAND_DONE.0, COMMAND_DONE.1),
        effect(0x04EE_E543, &[0x48, 0x8B, 0x40, 0x30], &[0x30], COMMAND_DONE.0, COMMAND_DONE.1),
        effect(0x04EE_E65A, &[0x48, 0x8B, 0x40, 0x28], &[0x28], COMMAND_DONE.0, COMMAND_DONE.1),
        effect(0x04EE_E682, &[0x48, 0x8B, 0x40, 0x30], &[0x30], COMMAND_DONE.0, COMMAND_DONE.1),
        effect(0x04EE_E6ED, &[0x48, 0x8B, 0x40, 0x38], &[0x38], COMMAND_DONE.0, COMMAND_DONE.1),
        // Fast-body CCD pair body A missing (`cmp byte ptr [rdx+0x156], 3`).
        GoneObjectRow {
            at: 0x051C_3516,
            code: &[0x80, 0xBA, 0x56, 0x01, 0x00, 0x00, 0x03],
            reads: &[0x0156],
            end: PAIR_ENDS.0,
            end_code: PAIR_ENDS.1,
            or_else: Some(PAIR_DONE),
        },
        // Fast-body CCD pair body B missing (`cmp byte ptr [r8+0x156], 3`).
        GoneObjectRow {
            at: 0x051C_351F,
            code: &[0x41, 0x80, 0xB8, 0x56, 0x01, 0x00, 0x00, 0x03],
            reads: &[0x0156],
            end: PAIR_ENDS.0,
            end_code: PAIR_ENDS.1,
            or_else: Some(PAIR_DONE),
        },
    ];

    /// All 9 verified stand-in null-read sites (`02-larpcity #1633`), strictly sorted by `at`.
    pub const STAND_IN_READ_SITES: &[StandInReadRow] = &[
        // Leg-IK character height (`vbroadcastss xmm1, [rax+0x28]`).
        StandInReadRow {
            at: 0x000C_AA81,
            code: &[0xC4, 0xE2, 0x79, 0x18, 0x48, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Leg-IK character height (`vmovss xmm10, [rax+0x28]`).
        StandInReadRow {
            at: 0x000D_1823,
            code: &[0xC5, 0x7A, 0x10, 0x50, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Leg-IK character height (`vaddss xmm0, xmm1, [rax+0x28]`).
        StandInReadRow {
            at: 0x000D_6458,
            code: &[0xC5, 0xF2, 0x58, 0x40, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Missing object part flag (`test byte ptr [rax+0x20], 1`).
        StandInReadRow {
            at: 0x0069_AF23,
            code: &[0xF6, 0x40, 0x20, 0x01],
            holds: 0,
            field: 0x20,
            kind: StandInKind::Zeros,
        },
        // Leg-IK character height (`vaddss xmm0, xmm1, [rax+0x28]`).
        StandInReadRow {
            at: 0x0202_1665,
            code: &[0xC5, 0xF2, 0x58, 0x40, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Leg-IK character height (`vaddss xmm0, xmm0, [rax+0x28]`).
        StandInReadRow {
            at: 0x0202_6FDE,
            code: &[0xC5, 0xFA, 0x58, 0x40, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Leg-IK character height (`vmovss xmm11, [rax+0x28]`).
        StandInReadRow {
            at: 0x0340_A489,
            code: &[0xC5, 0x7A, 0x10, 0x58, 0x28],
            holds: 0,
            field: 0x28,
            kind: StandInKind::Zeros,
        },
        // Missing object flag (`mov al, [rax+0xE5D]`, VEH defense-in-depth behind `wl_s06`).
        StandInReadRow {
            at: 0x044F_41A4,
            code: &[0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00],
            holds: 0,
            field: 0x0E5D,
            kind: StandInKind::Zeros,
        },
        // Missing room AABB (`vmovaps xmm1, [rax]` when `rax == 0x70`).
        StandInReadRow {
            at: 0x050E_732E,
            code: &[0xC5, 0xF8, 0x28, 0x08],
            holds: 0x70,
            field: 0,
            kind: StandInKind::EmptyBox,
        },
    ];
}

/// `BNT-126` (GH #92 `shop_menu`): sole call site (`+0x290B11F`) into
/// `+0x5CD5F10`, which reads `grcContext = *(TLS[0] + 0x12A8)` without a null
/// check before calling `+0x4E3D460` (`vic_PushDynamicCbvGraphics`),
/// `+0x4DA8E20`, and writing `[rsi + rbx*2 + 0x70C0] = 0`.
pub mod bnt126 {
    /// `.pdata [0x290b0a0..0x290b132]`: `call +0x5cd5f10`.
    pub const CALL_SITE_RVA: usize = 0x0290_B11F;
    pub const CALL_SITE_ORIG: [u8; 5] = [0xE8, 0xEC, 0xAD, 0x3C, 0x03];
    /// `.pdata [0x5cd5f10..0x5cd607b]`: 0-arg void Win64 helper.
    pub const CALLEE_RVA: usize = 0x05CD_5F10;
    pub const CALLEE_ENTRY: [u8; 10] = [
        0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xF0, 0x00, 0x00, 0x00,
    ];
    /// Offset of the active `grcContext` pointer in the title's static TLS block.
    pub const GRC_CONTEXT_TLS_OFF: usize = 0x12A8;
}

/// `BNT-127` (GH #92): stale pool handle generation mismatch causes
/// `+0x5297A90` to return NULL inside `+0x537B210`'s child DAG walk, faulting
/// at `+0x537B25B` (`mov rcx, [rax]`).
pub mod bnt127 {
    /// `.pdata [0x537b210..0x537b292]` (len `0x82`), vtable-dispatched
    /// `(this: *mut u8, arg2: u32, arg3: u32)`.
    pub const PROPAGATE_RVA: usize = 0x0537_B210;
    pub const PROPAGATE_LEN: usize = 0x82;
    pub const PROPAGATE_PROLOGUE: [u8; 24] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57,
        0x53, 0x48, 0x83, 0xEC, 0x28, 0x89, 0xD7, 0x44,
        0x89, 0xC2, 0x44, 0x89, 0xC6, 0x48, 0x89, 0xCB,
    ];
    /// Whole instructions for `replace`: `push r15; push r14; push r12` (6 B).
    pub const PROPAGATE_ENTRY_LEN: usize = 6;
    /// Helper at `+0x5297B80`: `lock xadd word [rcx + rdx*2 + 0x08], +1`.
    pub const INC_REF_RVA: usize = 0x0529_7B80;
    pub const INC_REF_ENTRY: [u8; 16] = [
        0x48, 0x63, 0xD2, 0x66, 0xB8, 0x01, 0x00, 0x66,
        0xF0, 0x0F, 0xC1, 0x44, 0x51, 0x08, 0xFF, 0xC0,
    ];
    /// Helper at `+0x4EA56B0`: `lock xadd word [rcx + rdx*2 + 0x08], -1`.
    pub const DEC_REF_RVA: usize = 0x04EA_56B0;
    pub const DEC_REF_ENTRY: [u8; 16] = [
        0x48, 0x63, 0xD2, 0x66, 0xB8, 0xFF, 0xFF, 0x66,
        0xF0, 0x0F, 0xC1, 0x44, 0x51, 0x08, 0xFF, 0xC8,
    ];
    /// Pool handle lookup (`u16 -> *mut u8`, returns NULL on gen mismatch).
    pub const POOL_LOOKUP_RVA: usize = 0x0529_7A90;
    pub const POOL_LOOKUP_ENTRY: [u8; 10] = [
        0x66, 0x83, 0xF9, 0xFD, 0x0F, 0x86, 0x16, 0x00, 0x00, 0x00,
    ];
    /// Direct-call devirtualized child target (`lea r12, [rip+0x4f]` at `+0x537B24A`).
    pub const CHILD_FAST_TARGET_RVA: usize = 0x0537_B2A0;
    pub const CHILD_COUNT_OFF: usize = 0x1C;
    pub const CHILD_ARRAY_OFF: usize = 0x20;
    pub const VTABLE_PROPAGATE_OFF: usize = 0x50;
}

/// `BNT-139`: null split-pointer slot (`(hi << 32) | lo == 0`) inside
/// `+0x54D3FB0` (sole caller `+0x00F09180`) faults at `+0x54D4027`
/// (`mov r9, [r10 + r9 - 0x20]`, reading `0xFFFFFFFFFFFFFFE0`).
pub mod bnt139 {
    /// `.pdata [0x00F09160..0x00F091B1]` (len `0x51`): `call +0x054D3FB0`.
    pub const CALL_SITE_RVA: usize = 0x00F0_9180;
    pub const CALL_SITE_ORIG: [u8; 5] = [0xE8, 0x2B, 0xAE, 0x5C, 0x04];
    /// `.pdata [0x054D3FB0..0x054D409B]` (len `0xEB`): 0-arg void Win64 helper.
    pub const CALLEE_RVA: usize = 0x054D_3FB0;
    pub const CALLEE_ENTRY: [u8; 16] = [
        0x56, 0x57, 0xB8, 0x28, 0x40, 0x00, 0x00, 0xE8,
        0x84, 0x31, 0x17, 0x00, 0x48, 0x29, 0xC4, 0x48,
    ];
    /// `.pdata [0x00F091C0..0x00F09912]` (len `0x752`): populates 4 `f32[1024]` arrays.
    pub const POPULATE_RVA: usize = 0x00F0_91C0;
    pub const POPULATE_ENTRY: [u8; 19] = [
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
        0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x48,
        0x03, 0x00, 0x00,
    ];
    /// `.pdata [0x05D0DDF0..0x05D0DE4F]` (len `0x5F`): grows `[0x07C32900]` (stride `0x20`).
    pub const GROW_RVA: usize = 0x05D0_DDF0;
    pub const GROW_ENTRY: [u8; 16] = [
        0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
        0x48, 0x8B, 0x3D, 0x01, 0x4B, 0xF2, 0x01, 0x89,
    ];
    pub const GLOBAL_SOURCE_PTR_RVA: usize = 0x0AB7_2E08;
    pub const GLOBAL_OUT_ARRAY_RVA: usize = 0x07C3_2900;
    pub const GLOBAL_OUT_COUNT_RVA: usize = 0x07C3_2908;
    pub const GLOBAL_OUT_CAP_RVA: usize = 0x07C3_2910;
    pub const SOURCE_HI_ARRAY_OFF: usize = 0x30;
    pub const SOURCE_LO_ARRAY_OFF: usize = 0x38;
    pub const SOURCE_COUNT_OFF: usize = 0x4C;
    /// Retail allocates 4 x `0x1000`-byte stack buffers (`1024` `f32` entries each).
    pub const MAX_ENTRIES: usize = 1024;
    pub const OUT_STRIDE: usize = 0x20;
    pub const SPLIT_PTR_BIAS: usize = 0x20;
    pub const PTR_ALIGN_MASK: u64 = !0xFu64;
    pub const OUT_F0_OFF: usize = 0x08;
    pub const OUT_F1_OFF: usize = 0x0C;
    pub const OUT_F2_OFF: usize = 0x10;
    pub const OUT_F3_OFF: usize = 0x14;
}

/// `BNT-152`: retail `1.0.2.1` fn `+0x050B_4170..+0x050B_4440` (sole caller
/// `+0x00C2_07E1`) jumps on invalid/empty slot (`+0x050B_42B1 jae`,
/// `+0x050B_42C8 je`) to `+0x050B_43EB` (`xor esi, esi; jmp +0x050B_42DC`).
/// When `r8 != 0`, `+0x050B_437E` jumps straight to `+0x050B_42E7`
/// (`vmovss xmm0, [rsi]`) with no null check on `rsi`, causing `0xC0000005`.
/// Redirecting `+0x050B_43EB` to intra-function `+0x050B_43C3` (`mov al, 7;
/// jmp epilogue`) returns sentinel `7` (caller `+0x00C2_07F9` skips the entry)
/// with zero cave, zero stack change, and exact `.pdata` preservation.
pub mod bnt152 {
    pub const FN_START_RVA: usize = 0x050B_4170;
    pub const FN_END_RVA: usize = 0x050B_4440;
    /// `cmp r10d, [r14+0x24]; jae +0x050B_43EB`.
    pub const JAE_OOB_RVA: usize = 0x050B_42AD;
    pub const JAE_OOB_ORIG: [u8; 10] = [
        0x45, 0x3B, 0x56, 0x24, 0x0F, 0x83, 0x34, 0x01, 0x00, 0x00,
    ];
    /// `cmp dword ptr [r14+r10+4], 0; je +0x050B_43EB`.
    pub const JE_EMPTY_RVA: usize = 0x050B_42C2;
    pub const JE_EMPTY_ORIG: [u8; 12] = [
        0x43, 0x83, 0x7C, 0x16, 0x04, 0x00, 0x0F, 0x84, 0x1D, 0x01, 0x00, 0x00,
    ];
    /// `vmovss xmm0, [rsi]; vmovss xmm1, [rsi+4]`.
    pub const DEREF_RVA: usize = 0x050B_42E7;
    pub const DEREF_ORIG: [u8; 9] = [0xC5, 0xFA, 0x10, 0x06, 0xC5, 0xFA, 0x10, 0x4E, 0x04];
    pub const RESUME_RVA: usize = 0x050B_42DC;
    /// `vmovaps xmm6, [rsp+0x60]; add rsp, 0x78; pop x8; ret`.
    pub const EPILOGUE_RVA: usize = 0x050B_4362;
    pub const EPILOGUE_ORIG: [u8; 23] = [
        0xC5, 0xF8, 0x28, 0x74, 0x24, 0x60, 0x48, 0x83, 0xC4, 0x78, 0x5B, 0x5D,
        0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3,
    ];
    /// `mov al, 0x7; jmp +0x050B_4362`.
    pub const SENTINEL_RVA: usize = 0x050B_43C3;
    pub const SENTINEL_ORIG: [u8; 4] = [0xB0, 0x07, 0xEB, 0x9B];
    /// `xor esi, esi; jmp +0x050B_42DC`.
    pub const PATCH_RVA: usize = 0x050B_43EB;
    pub const PATCH_ORIG: [u8; 7] = [0x31, 0xF6, 0xE9, 0xEA, 0xFE, 0xFF, 0xFF];
    /// `jmp short +0x050B_43C3; nop x5`.
    pub const PATCH_BYTES: [u8; 7] = [0xEB, 0xD6, 0x90, 0x90, 0x90, 0x90, 0x90];
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::rvadb::retail_va;
    use crate::{TitleDbError, verify_prologue_bytes, w22_b2};

    fn decode_rel32(site: usize, len: usize, disp_bytes: [u8; 4]) -> usize {
        site.wrapping_add(len)
            .wrapping_add_signed(i32::from_le_bytes(disp_bytes) as isize)
    }

    fn decode_rel8(site: usize, len: usize, disp_byte: u8) -> usize {
        site.wrapping_add(len)
            .wrapping_add_signed(disp_byte as i8 as isize)
    }

    #[test]
    fn save_wait_and_script_rate_and_small_pool_calls_match_retail() {
        for (site, bytes, expect) in [
            (save_wait::REQUEST_CALL_RELEASE_RVA, save_wait::REQUEST_CALL_RELEASE_ORIG, save_wait::RELEASE_RVA),
            (save_wait::REQUEST_CALL_CREATE_RVA, save_wait::REQUEST_CALL_CREATE_ORIG, save_wait::CREATE_RVA),
            (save_wait::REQUEST_CALL_LOOK_RVA, save_wait::REQUEST_CALL_LOOK_ORIG, save_wait::LOOK_RVA),
            (save_wait::REQUEST_CALL_ASK_RVA, save_wait::REQUEST_CALL_ASK_ORIG, save_wait::ASK_RVA),
            (save_wait::EXPIRED_CALL_RESIDENT_RVA, save_wait::EXPIRED_CALL_RESIDENT_ORIG, save_wait::RESIDENT_RVA),
            (save_wait::EXPIRED_CALL_RELEASE_RVA, save_wait::EXPIRED_CALL_RELEASE_ORIG, save_wait::RELEASE_RVA),
            (script_rate::ASK_RVA, script_rate::ASK_CALL_ORIG, script_rate::RATE_FN_RVA),
            (small_pool::MAKER_CALL_RVA, small_pool::MAKER_CALL_ORIG, small_pool::LOOKUP_RVA),
        ] {
            assert_eq!(bytes[0], 0xE8, "{site:#x}");
            assert_eq!(
                decode_rel32(site, 5, bytes[1..5].try_into().unwrap()),
                expect,
                "{site:#x}"
            );
        }
        assert_eq!(&script_rate::ASK_WINDOW_ORIG[..5], &script_rate::ASK_CALL_ORIG);
        assert!(small_pool::MAX_ELEMENTS < 0xFFFE);
        assert_eq!(end_stop::WINDOW_ORIG[end_stop::STOP_RVA - end_stop::WINDOW_RVA], 0xCC);
        assert_eq!(name_sets::STOP_ORIG[0], 0xCC);
        assert_eq!(name_sets::EPILOGUE_ORIG.last(), Some(&0xC3));
    }

    #[test]
    fn wl_s06_clean_room_branches_and_targets_match_retail() {
        // 1. LAST_QUEUE: both original `jmp` and patched `jnz` jump to `0x053F_EB34`.
        assert_eq!(
            decode_rel8(wl_s06::LAST_QUEUE_RVA + 8, 2, wl_s06::LAST_QUEUE_ORIG[9]),
            wl_s06::LAST_QUEUE_LOOP_TARGET_RVA
        );
        assert_eq!(
            decode_rel8(wl_s06::LAST_QUEUE_RVA + 6, 2, wl_s06::LAST_QUEUE_PATCH[7]),
            wl_s06::LAST_QUEUE_LOOP_TARGET_RVA
        );
        assert_eq!(wl_s06::LAST_QUEUE_RVA + wl_s06::LAST_QUEUE_ORIG.len(), wl_s06::LAST_QUEUE_EPILOGUE_RVA);
        assert_eq!(wl_s06::LAST_QUEUE_EPILOGUE_ORIG.last(), Some(&0xC3));

        // 2. NO_MODEL_LOADED: `je` targets `0x04E6_85C1`, patched `jmp` targets `0x04E6_8595`.
        assert_eq!(
            decode_rel8(wl_s06::NO_MODEL_ENTRY_RVA + 20, 2, wl_s06::NO_MODEL_ENTRY_ORIG[21]),
            wl_s06::NO_MODEL_SITE_RVA
        );
        assert_eq!(
            decode_rel8(wl_s06::NO_MODEL_SITE_RVA + 5, 2, wl_s06::NO_MODEL_SITE_ORIG[6]),
            wl_s06::NO_MODEL_ENTRY_RVA + wl_s06::NO_MODEL_ENTRY_ORIG.len()
        );
        assert_eq!(
            decode_rel8(wl_s06::NO_MODEL_SITE_RVA + 2, 2, wl_s06::NO_MODEL_SITE_PATCH[3]),
            wl_s06::NO_MODEL_EPILOGUE_RVA
        );
        assert_eq!(wl_s06::NO_MODEL_EPILOGUE_ORIG.last(), Some(&0xC3));

        // Leaf helper `0x04E6_85D0`: `je` targets `0x04E6_85F4`, patch returns 0.
        assert_eq!(
            decode_rel8(wl_s06::NO_MODEL_BIT_ENTRY_RVA + 12, 2, wl_s06::NO_MODEL_BIT_ENTRY_ORIG[13]),
            wl_s06::NO_MODEL_BIT_SITE_RVA
        );
        assert_eq!(
            decode_rel8(wl_s06::NO_MODEL_BIT_SITE_RVA + 5, 2, wl_s06::NO_MODEL_BIT_SITE_ORIG[6]),
            wl_s06::NO_MODEL_BIT_ENTRY_RVA + wl_s06::NO_MODEL_BIT_ENTRY_ORIG.len()
        );
        assert_eq!(&wl_s06::NO_MODEL_BIT_SITE_PATCH[..3], &[0x31, 0xC0, 0xC3]);

        // 3. OBJECT_FLAG: call at +15 targets `0x04FA_1860` and read sits at `0x044F_41A4`.
        assert_eq!(wl_s06::OBJ_FLAG_FN_ORIG[15], 0xE8);
        assert_eq!(
            decode_rel32(
                wl_s06::OBJ_FLAG_FN_RVA + 15,
                5,
                wl_s06::OBJ_FLAG_FN_ORIG[16..20].try_into().unwrap()
            ),
            wl_s06::OBJ_FLAG_LOOKUP_RVA
        );
        assert_eq!(wl_s06::OBJ_FLAG_FN_RVA + 20, wl_s06::OBJ_FLAG_READ_RVA);
        assert_eq!(
            &wl_s06::OBJ_FLAG_FN_ORIG[20..26],
            &[0x8A, 0x80, 0x5D, 0x0E, 0x00, 0x00]
        );
    }

    #[test]
    fn wl_a05_tls_mask_accepts_raw_direct_and_thunk_variants() {
        let tail = [0x48, 0x8B, 0x00, 0x48, 0x8B, 0x90, 0x78, 0x14, 0x00, 0x00];
        let mut raw = [0u8; 19];
        raw[..9].copy_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00]);
        raw[9..].copy_from_slice(&tail);
        let m_raw = verify_prologue_bytes("wl_a05_raw", &raw, wl_a05::SCRIPT_NUMBER_MASK, None).unwrap();
        assert_eq!((m_raw.bytes_checked, m_raw.tls_original_matched), (19, 1));

        let mut direct = raw;
        direct[5..9].copy_from_slice(&0x1490u32.to_le_bytes());
        let m_dir = verify_prologue_bytes("wl_a05_dir", &direct, wl_a05::SCRIPT_NUMBER_MASK, None).unwrap();
        assert_eq!(m_dir.tls_direct_matched, 1);

        let mut thunk = raw;
        thunk[..9].copy_from_slice(&[0xE8, 0x10, 0x20, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00]);
        let m_thk = verify_prologue_bytes("wl_a05_thk", &thunk, wl_a05::SCRIPT_NUMBER_MASK, None).unwrap();
        assert_eq!(m_thk.tls_thunk_matched, 1);

        let mut bad = raw;
        bad[18] ^= 1;
        assert!(matches!(
            verify_prologue_bytes("wl_a05_bad", &bad, wl_a05::SCRIPT_NUMBER_MASK, None),
            Err(TitleDbError::PrologueMismatch { offset: 18, .. })
        ));
    }

    #[test]
    fn gi_ultra_mirror_cells_layout_matches_retail() {
        for (tier, &rva) in gi_ultra_mirror_cells::PRESET_CELL_WIDTH_RVAS.iter().enumerate() {
            assert_eq!(
                rva,
                gi_ultra_mirror_cells::PRESETS_TABLE_RVA
                    + tier * gi_ultra_mirror_cells::PRESET_STRIDE
                    + gi_ultra_mirror_cells::CELL_WIDTH_OFF
            );
        }
        assert_eq!(gi_ultra_mirror_cells::ULTRA_CELL_WIDTH_RVA, 0x06B4_DB50);
        assert_eq!(retail_va(gi_ultra_mirror_cells::ULTRA_CELL_WIDTH_RVA), 0x1_46B4_DB50);
    }

    #[test]
    fn veh_gone_tables_are_sorted_unique_bounded_and_disjoint_from_w22_b2() {
        assert_eq!(veh_gone::GONE_OBJECT_SITES.len(), 18);
        assert_eq!(veh_gone::STAND_IN_READ_SITES.len(), 9);
        assert_eq!(w22_b2::EMPTY_READ_SITES.len(), 49);
        assert_eq!(w22_b2::EMPTY_SEARCH_SITES.len(), 5);

        for pair in veh_gone::GONE_OBJECT_SITES.windows(2) {
            assert!(pair[0].at < pair[1].at, "GONE_OBJECT_SITES not strictly sorted: {:#x} >= {:#x}", pair[0].at, pair[1].at);
        }
        for pair in veh_gone::STAND_IN_READ_SITES.windows(2) {
            assert!(pair[0].at < pair[1].at, "STAND_IN_READ_SITES not strictly sorted: {:#x} >= {:#x}", pair[0].at, pair[1].at);
        }

        let mut all_rvas = BTreeSet::new();
        for row in w22_b2::EMPTY_READ_SITES {
            assert!(all_rvas.insert(row.rva), "duplicate EMPTY_READ_SITES rva {:#x}", row.rva);
        }
        for row in w22_b2::EMPTY_SEARCH_SITES {
            assert!(all_rvas.insert(row.at), "duplicate EMPTY_SEARCH_SITES rva {:#x}", row.at);
        }
        for row in veh_gone::GONE_OBJECT_SITES {
            assert!(all_rvas.insert(row.at), "overlap on GONE_OBJECT_SITES rva {:#x}", row.at);
            assert!(!row.code.is_empty() && row.code.len() <= 32);
            assert!(!row.end_code.is_empty() && row.end_code.len() <= 32);
            assert!(!row.code.windows(3).any(|w| w == [0x65, 0x48, 0x8B]), "TLS rewrite bytes in code {:#x}", row.at);
            assert!(!row.end_code.windows(3).any(|w| w == [0x65, 0x48, 0x8B]), "TLS rewrite bytes in end_code {:#x}", row.at);
            assert!(!row.reads.is_empty());
            assert!(row.reads.iter().all(|&a| a < 0x1_0000));
            if let Some((_, alt_code)) = row.or_else {
                assert!(!alt_code.is_empty() && alt_code.len() <= 32);
            }
        }
        for row in veh_gone::STAND_IN_READ_SITES {
            assert!(all_rvas.insert(row.at), "overlap on STAND_IN_READ_SITES rva {:#x}", row.at);
            assert!(!row.code.is_empty() && row.code.len() <= 32);
            assert!(row.holds + row.field < 0x1_0000);
            if row.kind == veh_gone::StandInKind::Zeros {
                assert!(row.field + 16 <= veh_gone::STAND_IN_ZEROS_BYTES);
            }
        }
        assert_eq!(all_rvas.len(), 49 + 5 + 18 + 9);
    }

    #[test]
    fn bnt126_and_bnt127_targets_and_prologues_match_retail() {
        assert_eq!(bnt126::CALL_SITE_ORIG[0], 0xE8);
        assert_eq!(
            decode_rel32(
                bnt126::CALL_SITE_RVA,
                5,
                bnt126::CALL_SITE_ORIG[1..5].try_into().unwrap(),
            ),
            bnt126::CALLEE_RVA
        );
        assert_eq!(bnt126::GRC_CONTEXT_TLS_OFF, 0x12A8);
        assert_eq!(bnt127::PROPAGATE_LEN, 0x82);
        assert_eq!(bnt127::PROPAGATE_ENTRY_LEN, 6);
        assert_eq!(
            &bnt127::PROPAGATE_PROLOGUE[..bnt127::PROPAGATE_ENTRY_LEN],
            &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54]
        );
        assert_eq!(bnt127::INC_REF_RVA, 0x0529_7B80);
        assert_eq!(bnt127::DEC_REF_RVA, 0x04EA_56B0);
        assert_eq!(bnt127::POOL_LOOKUP_RVA, 0x0529_7A90);
        assert_eq!(bnt127::CHILD_FAST_TARGET_RVA, 0x0537_B2A0);
    }

    #[test]
    fn bnt139_call_site_and_constants_match_retail() {
        assert_eq!(bnt139::CALL_SITE_ORIG[0], 0xE8);
        assert_eq!(
            decode_rel32(
                bnt139::CALL_SITE_RVA,
                5,
                bnt139::CALL_SITE_ORIG[1..5].try_into().unwrap(),
            ),
            bnt139::CALLEE_RVA
        );
        assert_eq!(bnt139::MAX_ENTRIES, 1024);
        assert_eq!(bnt139::OUT_STRIDE, 0x20);
        assert_eq!(bnt139::SPLIT_PTR_BIAS, 0x20);
        assert_eq!(bnt139::PTR_ALIGN_MASK, 0xFFFF_FFFF_FFFF_FFF0);
        assert_eq!(bnt139::GLOBAL_SOURCE_PTR_RVA, 0x0AB7_2E08);
        assert_eq!(bnt139::GLOBAL_OUT_ARRAY_RVA, 0x07C3_2900);
        assert_eq!(bnt139::GLOBAL_OUT_COUNT_RVA, 0x07C3_2908);
        assert_eq!(bnt139::GLOBAL_OUT_CAP_RVA, 0x07C3_2910);
    }

    #[test]
    fn bnt152_intra_function_sentinel_patch_matches_retail() {
        assert_eq!(
            decode_rel32(
                bnt152::JAE_OOB_RVA + 4,
                6,
                bnt152::JAE_OOB_ORIG[6..10].try_into().unwrap(),
            ),
            bnt152::PATCH_RVA
        );
        assert_eq!(
            decode_rel32(
                bnt152::JE_EMPTY_RVA + 6,
                6,
                bnt152::JE_EMPTY_ORIG[8..12].try_into().unwrap(),
            ),
            bnt152::PATCH_RVA
        );
        assert_eq!(bnt152::PATCH_ORIG[2], 0xE9);
        assert_eq!(
            decode_rel32(
                bnt152::PATCH_RVA + 2,
                5,
                bnt152::PATCH_ORIG[3..7].try_into().unwrap(),
            ),
            bnt152::RESUME_RVA
        );
        assert_eq!(bnt152::PATCH_BYTES.len(), bnt152::PATCH_ORIG.len());
        assert_eq!(bnt152::PATCH_BYTES[0], 0xEB);
        assert_eq!(
            decode_rel8(bnt152::PATCH_RVA, 2, bnt152::PATCH_BYTES[1]),
            bnt152::SENTINEL_RVA
        );
        assert_eq!(&bnt152::PATCH_BYTES[2..], &[0x90; 5]);
        assert_eq!(bnt152::SENTINEL_ORIG[..3], [0xB0, 0x07, 0xEB]);
        assert_eq!(
            decode_rel8(bnt152::SENTINEL_RVA + 2, 2, bnt152::SENTINEL_ORIG[3]),
            bnt152::EPILOGUE_RVA
        );
        assert_eq!(bnt152::DEREF_ORIG[..4], [0xC5, 0xFA, 0x10, 0x06]);
        for (rva, len) in [
            (bnt152::JAE_OOB_RVA, bnt152::JAE_OOB_ORIG.len()),
            (bnt152::JE_EMPTY_RVA, bnt152::JE_EMPTY_ORIG.len()),
            (bnt152::DEREF_RVA, bnt152::DEREF_ORIG.len()),
            (bnt152::EPILOGUE_RVA, bnt152::EPILOGUE_ORIG.len()),
            (bnt152::SENTINEL_RVA, bnt152::SENTINEL_ORIG.len()),
            (bnt152::PATCH_RVA, bnt152::PATCH_ORIG.len()),
        ] {
            assert!(rva >= bnt152::FN_START_RVA && rva + len <= bnt152::FN_END_RVA);
        }
    }
}
