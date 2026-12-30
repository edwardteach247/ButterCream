//! Typed build identity, retail `1.0.2.1` symbol registry, prologue
//! verification (with `LARP_TLS_DIRECT` and legacy TLS-thunk tolerance), and
//! shadow-verifier contracts (`FN2-ARC.1`).
//!
//! Architecture adapted cleanly in Rust from `OtherRepos/lowtide-vi`
//! (`src/titledb/` and `src/hook/`, `GPL-3.0-or-later`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub mod rvadb;

/// Retail `game_scarlett_master.exe` `1.0.2.1` executable BLAKE3 digest.
pub const RETAIL_1_0_2_1_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Windows x64 `TEB::TlsSlots[0]` offset and byte span (`64 * 8` bytes).
pub const TEB_TLS_SLOTS_BEGIN: u32 = 0x1480;
pub const TEB_TLS_SLOTS_END: u32 = 0x1480 + 64 * 8;
/// Original executable static TLS array offset in `TEB` (`gs:[0x58]`).
pub const TEB_TLS_ARRAY_OFFSET: u32 = 0x58;
/// Exact length of `mov r64, gs:[disp32]` and `call rel32; nop4`.
pub const TLS_LOAD_INSN_LEN: usize = 9;

/// Identifies a specific title executable build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildId {
    pub label: &'static str,
    pub version: &'static str,
    pub blake3_hex: &'static str,
}

impl BuildId {
    /// Xbox Series master retail build `1.0.2.1`.
    pub const RETAIL_1_0_2_1: BuildId = BuildId {
        label: "Xbox Series master",
        version: "1.0.2.1",
        blake3_hex: RETAIL_1_0_2_1_BLAKE3,
    };

    /// Case-insensitive comparison against a computed BLAKE3 hex string.
    #[inline]
    pub fn matches_hex(&self, hex: &str) -> bool {
        self.blake3_hex.eq_ignore_ascii_case(hex.trim())
    }
}

/// Engine subsystem owning a registered symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Subsystem {
    Memory,
    Graphics,
    RayTracing,
    Streaming,
    Settings,
    Scheduler,
    Display,
    Audio,
    Input,
    Other,
}

/// Single matcher element inside a symbol's expected prologue mask.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrologueByte {
    /// Must match this exact byte.
    Exact(u8),
    /// Matches any single byte (e.g., rel32 displacements or build-local constants).
    Wildcard,
    /// Matches one 9-byte `mov r64, gs:[0x58]` TLS load slot, tolerating:
    /// - original `mov r64, gs:[0x58]`,
    /// - `LARP_TLS_DIRECT` inline `mov r64, gs:[TEB->TlsSlots[slot]]`, or
    /// - legacy TLS thunk `call rel32; nop4` (`E8 xx xx xx xx 0F 1F 40 00`).
    TlsMovGs,
}

impl PrologueByte {
    /// Number of instruction bytes consumed by this mask element.
    #[inline]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::Exact(_) | Self::Wildcard => 1,
            Self::TlsMovGs => TLS_LOAD_INSN_LEN,
        }
    }
}

/// Converts a literal byte slice into a slice of [`PrologueByte::Exact`].
#[macro_export]
macro_rules! exact_bytes {
    ($($b:expr),* $(,)?) => {
        &[$($crate::PrologueByte::Exact($b)),*]
    };
}

/// Typed identifiers for core retail `1.0.2.1` hook and patch sites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolId {
    XmemSmallTex,
    P78RtVis,
    P78CallSite,
    RecorderCapMask,
    GbufCreateResource,
    GbufRingLockWrite,
    TexLock,
    TexUnlock,
    LetterboxBlend,
    CullAreaFar,
    LodScaleInit,
    GctxSetRootSrv,
    CctxSetRootSrv,
    StreamedPlace,
    StreamedRelease,
    StreamedReleaseMap,
    GbufRingFill,
    GbufReleaseParts,
    SettingsApply,
    TableFillGfx,
    TableFillCompute,
    GrcFlushDrawState,
    GrcFlushDrawBindings,
    GrcFlushComputeWide,
    GrcFlushComputeNarrow,
    // FN2-P0.7: instance list, null script list read, loading-screen race guard, and WL3-A2..A4.
    InstanceListAdd,
    InstanceListAddBatch,
    ScriptListRead,
    ScriptAfterList,
    LoadingFrameUpdate,
    LoadingFrameApplyMarked,
    WaitEventTake,
    WaitEventGive,
    WaitLockTake,
    WaitLockGive,
    RecordSetReserve,
    ModCarRecordList0,
    ModCarRecordList1,
    ModCarRecordList2,
    ModCarRecordList3,
    ModCarRecordList4,
    ModCarRecordList5,
    // FN2-AUD.4 & FN2-P0.9: pre-free reverb room-block teardown and WM_ENTERSIZEMOVE watchdog heartbeat.
    ReverbBlocksFree,
    WatchdogHeartbeat,
    // FN2-GFX.1: Baphomet Patch (`09-darner` `9fb71388`) loose segment list split & unawaited label word.
    ListSplits,
    LabelWord,
    // FN2-CPU.1: `121-cointosser` `jobs.rs` worker pool spin-look call sites (`>= 12 LP` only).
    JobPoolAsks,
    JobPoolSleeps,
    JobPoolWakes,
    // NS3-1.1 / NS3-1.3: small-texture 2 MiB commit helper and !rt Low-GI probe preset table.
    XmemSmallTexHelper,
    LowProbes,
    // NS3-4.3: RAGE queue-put `[rsi+14h]` (`47-clancy 032c9cd1`) and recursive spinlock
    // (`68-hyperport` `+0x4b8a`) sites verified against retail `1.0.2.1`.
    RageQueuePutEntry,
    RageQueuePutFullTest,
    RageQueuePutWait,
    RageQueuePutEpilogue,
    RageSpinLockEntry,
    RageSpinLockLoop,
    RageSpinLockSlow,
    RageSpinLockAcquired,
    RagePauseLeaf,
    // NS3-6.1 (W18E-1): verified retail 1.0.2.1 live Shadow Sharpness & Sun Reach constants.
    ShadowSharpness0,
    ShadowSharpness1,
    SunReachConst,
    // NS3-4.4: retail 1.0.2.1 symbols migrated out of `apps/larp/src/`.
    HudSettingsGet,
    HudRecreateUiCompare,
    HudLegacyUiFlag,
    RageDiv4FormatCheck,
    RageDiv4PreWindow,
    RageDiv4PostWindow,
    RageDiv4Helper,
    RageDiv4FmtStrideEntry,
    RageTanfThunk,
    ZeroCtxClzero,
    P78SwissCurIdx,
    P78Items634c,
    P78Items635c,
    P78ScratchExt17244,
    RecguardPusher,
    RecguardKill,
    RecguardCompact,
    // NS3-1.4: retail `1.0.2.1` shared 24-pool deferred-free ring writer (`+0xB44B0`)
    // and its three `.data` BSS globals (`128-claudetheftauto-hustler` `crowd.rs`).
    PoolGiveBack,
    PoolGiveBackLists,
    PoolGiveBackTurn,
    PoolGiveBackListed,
    // NS3-1.5 (`W23A-4` #1405): pack-entry null-type guard (`02-larpcity 93cc13846`).
    EntryTypeRead,
    EntryTypeResume,
    EntryTypeRegisters,
    EntryTypeWalk0,
    EntryTypeWalk1,
    EntryTypeReader0,
    EntryTypeReader1,
    EntryTypeReader2,
    EntryTypeReader3,
    EntryTypeReader4,
    EntryTypeReader5,
    // NS3-1.5 (`W23A-9(d)` clean-room): 128-task recording ring wait cap.
    RecordQueueCount,
    RecordQueueLock,
    RecordQueuePut0,
    RecordQueuePut1,
    // Wave 8.2: `effects.rs` live post-FX hooks, `WL3-M1` `SHADOW_BY_DRAWING`, and `WL3-M2` Arena 4.
    EffectsDarkEdges,
    EffectsVignette,
    EffectsHeatHaze,
    EffectsDofObject,
    EffectsAimVignette,
    EffectsFastVignette,
    ShadowByDrawingRange,
    ShadowByDrawingSwitch,
    Arena4Range0,
    Arena4Range1,
    // NS3-1.5 / NS3-2.3 sibling (`W23A-5`): pager watch global for `wt-81-ns3-2-vram`.
    PagerWatch,
    // Wave 22 (`W22C-1` AVX-512 software occlusion & `W22A-1` 60k texture-streaming record pool).
    OcclusionMesh,
    OcclusionSmall,
    OcclusionLarge,
    OcclusionCutter0,
    OcclusionCutter1,
    OcclusionCutter2,
    OcclusionCutter3,
    OcclusionCutter4,
    TextureRoomMade,
    TextureRoomMaker,
    // Wave 8.1-B B2a (`W22A-3..8`, `W22A-19/20`, `Q-0.6`, `Q-0.8`, `Q-2.2`, `W22D-5`).
    CrashPoolA,
    CrashPoolB,
    StaleJobPreLock,
    StreamStop,
    MipsAddEntry,
    MipsFirstRange,
    CcdWalkerAdvance,
    CcdLookup1,
    CcdProcessLookup,
    CcdProcessTailIdx,
    AsyncJobPoolAllocSlow,
    AsyncJobPoolRelease,
    VehicleLodAppendGuard,
    TaskDeleteSetImmediate,
    AmbientPoolPremature,
    SecmoOverlapLoad,
    LegIkAsyncPelvisCheck,
    SkeletonBoneLookup,
    ScriptShutdownGcCall,
    MapTypesFits,
    FirstMoveStore,
    PhotoFlashCopyCall,
    ImposterQuality,
    CutsceneLensCall,
    ReflSrUpscale,
    RainDropsStrength,
    FrameHeapAlloc,
    // NS3-8.1: retail `1.0.2.1` world-object pool, shared-shader free UAF, emptied-request
    // null check, High/Ultra billboard distance, countdown fractional-ms remainder, and
    // 3.3 s save-wait wall-clock floor.
    WorldObjectPoolCap,
    WorldObjectPoolPtr,
    SharedShaderFree,
    RequestNullCheck,
    TreeBillboardDist,
    CountdownStep,
    CountdownStoreMs,
    SaveTimeoutCheck,
    SaveWaitCall0,
    SaveWaitCall1,
    SaveWaitCall2,
    // NS3-9.5 (`BNT-046`): Tequila v0.8.2 retail 1.0.2.1 call-sites, 10 m tree crossfade,
    // crisp sun shadows (CSM_NO_HALFRES / KEEP_DENSITY), and Zlizz3R MIT Faster Startup 1.2.0.
    AskedTexCreate,
    AskedCallSite0,
    AskedCallSite1,
    TreeCrossfadeLoad,
    CsmRes,
    CsmHalfres,
    CsmPssm,
    CsmTightC0Call,
    FastStartupAccountUpdate,
    FastStartupDeviceReady,
    FastStartupHandOver,
    FastStartupSearch,
    FastStartupFlightScenes,
    FastStartupFlightCreate,
    FastStartupShaderRead,
    FastStartupPoll0,
    FastStartupPoll1,
    FastStartupPoll2,
    FastStartupPoll3,
    FastStartupPoll4,
    FastStartupPoll5,
    FastStartupPoll6,
    FastStartupPoll7,
    // Opt-Loop Wave 33 Guest RAGE (`larp-recomp::{ext_find, bucket_filter}`).
    ExtListFind,
    BucketFilterDispatch,
}

impl SymbolId {
    /// NS3-3.1 alias for [`Self::ListSplits`] (`0x0504_03A0`, same-segment Baphomet rotation).
    pub const BAPHOMET_ROTATE: Self = Self::ListSplits;
    /// NS3-3.1 alias for [`Self::LabelWord`] (`0x04ED_4670`, unawaited Baphomet progress word).
    pub const BAPHOMET_PROGRESS: Self = Self::LabelWord;
}

/// Declarative symbol descriptor stored in a [`TitleDb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolEntry {
    pub id: SymbolId,
    pub name: &'static str,
    pub rva: u32,
    pub prologue_mask: &'static [PrologueByte],
    pub subsystem: Subsystem,
}

impl SymbolEntry {
    /// Total byte length covered by `prologue_mask`.
    #[inline]
    pub fn mask_byte_len(&self) -> usize {
        mask_byte_len(self.prologue_mask)
    }

    /// Returns `true` when this entry carries verified prologue bytes.
    #[inline]
    pub const fn has_verified_prologue(&self) -> bool {
        !self.prologue_mask.is_empty()
    }
}

/// Computes the exact byte span covered by `mask`.
#[inline]
pub fn mask_byte_len(mask: &[PrologueByte]) -> usize {
    mask.iter().map(|b| b.byte_len()).sum()
}

/// Verified core retail `1.0.2.1` symbol registry (51/51 non-empty masks).
///
/// Executable entries carry verified retail `1.0.2.1` instruction prologues;
/// `.data` BSS globals (currently [`SymbolId::LetterboxBlend`]) use a typed
/// 4-byte [`PrologueByte::Wildcard`] span because they are uninitialized on
/// disk and hold live runtime data rather than code. [`TitleDb::verify_prologue`]
/// still fails closed on empty masks rather than passing vacuously.
pub const RETAIL_1_0_2_1_SYMBOLS: &[SymbolEntry] = &[
    // retail 1.0.2.1 .text file_off 0x193D620: call rel32; mov r8, r15; mov r15, rax
    SymbolEntry {
        id: SymbolId::XmemSmallTex,
        name: "xmem_small_tex",
        rva: 0x0193_E220,
        prologue_mask: exact_bytes![
            0xE8, 0x9B, 0x1A, 0x60, 0x04, 0x4D, 0x89, 0xF8, 0x49, 0x89, 0xC7
        ],
        subsystem: Subsystem::Memory,
    },
    // retail 1.0.2.1 .text file_off 0x32613D0: push r15..rbx; sub rsp, 0xf8
    SymbolEntry {
        id: SymbolId::P78RtVis,
        name: "p78_rt_vis",
        rva: 0x0326_1FD0,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0xF8
        ],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::P78CallSite,
        name: "p78_call_site",
        rva: 0x016E_FAB6,
        prologue_mask: exact_bytes![0xE8, 0x15, 0x25, 0xB7, 0x01],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::RecorderCapMask,
        name: "recorder_cap_mask",
        rva: 0x0247_51D0,
        prologue_mask: exact_bytes![0x66, 0xF0, 0x09, 0x05, 0xE0, 0x2C, 0x17, 0x05],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::GbufCreateResource,
        name: "gbuf_create_resource",
        rva: 0x0006_DC20,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x56],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::GbufRingLockWrite,
        name: "gbuf_ring_lock_write",
        rva: 0x0512_1550,
        prologue_mask: exact_bytes![0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::TexLock,
        name: "tex_lock",
        rva: 0x0512_1690,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::TexUnlock,
        name: "tex_unlock",
        rva: 0x04E8_ABE0,
        prologue_mask: exact_bytes![0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10],
        subsystem: Subsystem::Memory,
    },
    // `.data` BSS global `f32` (uninitialized `0.0f` on disk, live runtime `f32` in `[0.0, 1.0]`),
    // NOT executable code — wildcard 4-byte span verifies the readable `f32` slot width.
    SymbolEntry {
        id: SymbolId::LetterboxBlend,
        name: "letterbox_blend",
        rva: 0x098C_16CC,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Display,
    },
    // retail 1.0.2.1 .text file_off 0x55C9620: sub rsp, 0x88; vmovaps [rsp+0x70], xmm13
    SymbolEntry {
        id: SymbolId::CullAreaFar,
        name: "cull_area_far",
        rva: 0x055C_A220,
        prologue_mask: exact_bytes![
            0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x6C, 0x24, 0x70
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::LodScaleInit,
        name: "lod_scale_init",
        rva: 0x01DF_5040,
        prologue_mask: exact_bytes![
            0x48, 0x83, 0xEC, 0x28, 0xC4, 0xE2, 0x79, 0x18, 0x05, 0x8B, 0x1E, 0x1D, 0x04
        ],
        subsystem: Subsystem::Settings,
    },
    SymbolEntry {
        id: SymbolId::GctxSetRootSrv,
        name: "gctx_set_root_srv",
        rva: 0x04F8_0240,
        prologue_mask: exact_bytes![0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CctxSetRootSrv,
        name: "cctx_set_root_srv",
        rva: 0x0248_FF90,
        prologue_mask: exact_bytes![0x4C, 0x8B, 0x0D, 0x29, 0xDB, 0x98, 0x07],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::StreamedPlace,
        name: "streamed_place",
        rva: 0x050F_75C0,
        prologue_mask: exact_bytes![0x48, 0x8B, 0x05, 0xF9, 0x64, 0xD2, 0x04],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::StreamedRelease,
        name: "streamed_release",
        rva: 0x04F8_EB60,
        prologue_mask: exact_bytes![0x48, 0x81, 0xEC, 0x98, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::StreamedReleaseMap,
        name: "streamed_release_map",
        rva: 0x04F8_EA40,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::GbufRingFill,
        name: "gbuf_ring_fill",
        rva: 0x0249_59D0,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::GbufReleaseParts,
        name: "gbuf_release_parts",
        rva: 0x04FA_FE10,
        prologue_mask: exact_bytes![0x56, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::SettingsApply,
        name: "settings_apply",
        rva: 0x01D7_0C40,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53
        ],
        subsystem: Subsystem::Settings,
    },
    // FN2-GFX.3: RAGE descriptor table fills (verified against `larp-game/src/hooks.rs:1848-1855`).
    SymbolEntry {
        id: SymbolId::TableFillGfx,
        name: "table_fill_gfx",
        rva: 0x04D9_EFD0,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::TableFillCompute,
        name: "table_fill_compute",
        rva: 0x04EE_C8E0,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54],
        subsystem: Subsystem::Graphics,
    },
    // FN2-GFX.3: 4 `grcContext::Flush` entry points (RVAs & 24-byte prologues verified
    // against retail 1.0.2.1 `game_scarlett_master.exe` `.text` and
    // `crates/larp-recomp/src/render.rs:34-36,57,99-112`).
    SymbolEntry {
        id: SymbolId::GrcFlushDrawState,
        name: "grc_flush_draw_state",
        rva: 0x0003_2520,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0x18, 0x03, 0x00, 0x00, 0x4C, 0x8B, 0xB1, 0xC8, 0x27
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::GrcFlushDrawBindings,
        name: "grc_flush_draw_bindings",
        rva: 0x0003_2130,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xA9, 0x28, 0x23, 0x01, 0x00, 0x48
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::GrcFlushComputeWide,
        name: "grc_flush_compute_wide",
        rva: 0x0248_C2A0,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xB9, 0xC8, 0x27, 0x01, 0x00, 0x48
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::GrcFlushComputeNarrow,
        name: "grc_flush_compute_narrow",
        rva: 0x0248_C6B0,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xB9, 0x48, 0x23, 0x01, 0x00, 0x48
        ],
        subsystem: Subsystem::Graphics,
    },
    // FN2-P0.7: verified against retail 1.0.2.1 `game_scarlett_master.exe`.
    SymbolEntry {
        id: SymbolId::InstanceListAdd,
        name: "instance_list_add",
        rva: 0x025E_6310,
        prologue_mask: exact_bytes![0x56, 0x57, 0x53, 0xB8, 0x20, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::InstanceListAddBatch,
        name: "instance_list_add_batch",
        rva: 0x04F2_AAD0,
        prologue_mask: exact_bytes![0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::ScriptListRead,
        name: "script_list_read",
        rva: 0x03DE_39F1,
        prologue_mask: exact_bytes![0x3B, 0x50, 0x08, 0x73, 0x11, 0x0F, 0xAF, 0x50, 0x10],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::ScriptAfterList,
        name: "script_after_list",
        rva: 0x03DE_82F7,
        prologue_mask: exact_bytes![0x49, 0x83, 0x45, 0x00, 0xF8, 0xE9, 0x24, 0x13, 0x00, 0x00],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::LoadingFrameUpdate,
        name: "loading_frame_update",
        rva: 0x04FD_1C39,
        prologue_mask: exact_bytes![0xE8, 0x52, 0x05, 0x15, 0xFB],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::LoadingFrameApplyMarked,
        name: "loading_frame_apply_marked",
        rva: 0x04E3_0830,
        prologue_mask: exact_bytes![0x56, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::WaitEventTake,
        name: "wait_event_take",
        rva: 0x055D_43A0,
        prologue_mask: exact_bytes![0x48, 0x8B, 0x05, 0x59, 0x1B, 0xA1, 0x04],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::WaitEventGive,
        name: "wait_event_give",
        rva: 0x0503_0CD0,
        prologue_mask: exact_bytes![0x48, 0x8D, 0x05, 0xE9, 0x4E, 0xFB, 0x04],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::WaitLockTake,
        name: "wait_lock_take",
        rva: 0x00AD_5DB0,
        prologue_mask: exact_bytes![0x48, 0x8B, 0x05, 0x51, 0x01, 0x51, 0x09],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::WaitLockGive,
        name: "wait_lock_give",
        rva: 0x0044_8320,
        prologue_mask: exact_bytes![0x48, 0x8D, 0x05, 0x99, 0xD8, 0xB9, 0x09],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RecordSetReserve,
        name: "record_set_reserve",
        rva: 0x04DA_2E30,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList0,
        name: "mod_car_record_list_0",
        rva: 0x00ED_1640,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList1,
        name: "mod_car_record_list_1",
        rva: 0x02E0_ED80,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList2,
        name: "mod_car_record_list_2",
        rva: 0x032D_3770,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList3,
        name: "mod_car_record_list_3",
        rva: 0x032D_3B00,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList4,
        name: "mod_car_record_list_4",
        rva: 0x032D_8650,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::ModCarRecordList5,
        name: "mod_car_record_list_5",
        rva: 0x032D_8910,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28],
        subsystem: Subsystem::Memory,
    },
    // FN2-AUD.4 & FN2-P0.9: verified against retail 1.0.2.1 `game_scarlett_master.exe`.
    SymbolEntry {
        id: SymbolId::ReverbBlocksFree,
        name: "reverb_blocks_free",
        rva: 0x0116_5F8F,
        prologue_mask: exact_bytes![0xE8, 0xBC, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Audio,
    },
    SymbolEntry {
        id: SymbolId::WatchdogHeartbeat,
        name: "watchdog_heartbeat",
        rva: 0x0221_59F0,
        prologue_mask: exact_bytes![
            0x56, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x74, 0x24, 0x28, 0x48, 0x89, 0xF1
        ],
        subsystem: Subsystem::Scheduler,
    },
    // FN2-GFX.1: Baphomet Patch (`09-darner` `9fb71388`), verified from retail 1.0.2.1 `game_scarlett_master.exe`.
    SymbolEntry {
        id: SymbolId::ListSplits,
        name: "list_splits",
        rva: 0x0504_03A0,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x41, 0x08, 0x48, 0x89, 0xCE, 0x39, 0xD0,
            0x0F, 0x94
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::LabelWord,
        name: "label_word",
        rva: 0x04ED_4670,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x79, 0x48, 0x89, 0xD6, 0x48, 0x85,
            0xFF, 0x74
        ],
        subsystem: Subsystem::Graphics,
    },
    // FN2-CPU.1: `121-cointosser` `jobs.rs` worker pool spin-look (`>= 12 LP` only),
    // verified byte-for-byte against retail 1.0.2.1 `game_scarlett_master.exe`.
    SymbolEntry {
        id: SymbolId::JobPoolAsks,
        name: "job_pool_asks",
        rva: 0x0221_C25C,
        prologue_mask: exact_bytes![0xE8, 0x8F, 0x17, 0xB8, 0x02],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::JobPoolSleeps,
        name: "job_pool_sleeps",
        rva: 0x0221_C3BD,
        prologue_mask: exact_bytes![0xE8, 0x0E, 0xC1, 0xF5, 0xFD],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::JobPoolWakes,
        name: "job_pool_wakes",
        rva: 0x04DA_42B1,
        prologue_mask: exact_bytes![0xE8, 0x7A, 0x16, 0x26, 0xFB],
        subsystem: Subsystem::Scheduler,
    },
    // NS3-1.1: retail 1.0.2.1 .text small-texture 2 MiB commit helper
    // (`push rsi; sub rsp, 0x40; test byte ptr [rcx+0x44], 0x40; mov rsi, rcx`).
    SymbolEntry {
        id: SymbolId::XmemSmallTexHelper,
        name: "xmem_small_tex_helper",
        rva: 0x04FB_0460,
        prologue_mask: exact_bytes![
            0x56, 0x48, 0x83, 0xEC, 0x40, 0xF6, 0x41, 0x44, 0x40, 0x48, 0x89, 0xCE
        ],
        subsystem: Subsystem::Memory,
    },
    // NS3-1.3: retail 1.0.2.1 .data LOW_PROBES preset table (`+4` is `[0]: 2 -> 4`, `+16` is `[12]: 0 -> 1`).
    SymbolEntry {
        id: SymbolId::LowProbes,
        name: "low_probes",
        rva: 0x06B4_D760,
        prologue_mask: exact_bytes![
            0x20, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00,
            0x00, 0x40
        ],
        subsystem: Subsystem::RayTracing,
    },
    // NS3-4.3: RAGE queue-put `[rsi+14h]` (`47-clancy 032c9cd1`), verified byte-for-byte
    // against retail `1.0.2.1` `game_scarlett_master.exe` (`.pdata` `[0x2425d0..0x2426d8]`).
    SymbolEntry {
        id: SymbolId::RageQueuePutEntry,
        name: "rage_queue_put_entry",
        rva: 0x0024_25D0,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageQueuePutFullTest,
        name: "rage_queue_put_full_test",
        rva: 0x0024_26B9,
        prologue_mask: exact_bytes![0x0F, 0xB7, 0x46, 0x10, 0x66, 0x39, 0xD0, 0x75, 0x01, 0xCC],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageQueuePutWait,
        name: "rage_queue_put_wait",
        rva: 0x0024_26C3,
        prologue_mask: exact_bytes![0x89, 0xF8, 0x66, 0xF0, 0x0F, 0xB1, 0x56, 0x14, 0x75, 0xF6],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageQueuePutEpilogue,
        name: "rage_queue_put_epilogue",
        rva: 0x0024_26CD,
        prologue_mask: exact_bytes![
            0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3
        ],
        subsystem: Subsystem::Scheduler,
    },
    // NS3-4.3: RAGE recursive spinlock (`68-hyperport` `+0x4b8a`), verified byte-for-byte
    // against retail `1.0.2.1` `game_scarlett_master.exe` (`.pdata` `[0x4b40..0x4c09]`).
    // Offset +18 is the 9-byte `mov rax, gs:[0x58]` TLS load slot (`PrologueByte::TlsMovGs`).
    SymbolEntry {
        id: SymbolId::RageSpinLockEntry,
        name: "rage_spin_lock_entry",
        rva: 0x0000_4B40,
        prologue_mask: &[
            PrologueByte::Exact(0x41),
            PrologueByte::Exact(0x57),
            PrologueByte::Exact(0x41),
            PrologueByte::Exact(0x56),
            PrologueByte::Exact(0x56),
            PrologueByte::Exact(0x57),
            PrologueByte::Exact(0x55),
            PrologueByte::Exact(0x53),
            PrologueByte::Exact(0x48),
            PrologueByte::Exact(0x83),
            PrologueByte::Exact(0xEC),
            PrologueByte::Exact(0x28),
            PrologueByte::Exact(0x8B),
            PrologueByte::Exact(0x69),
            PrologueByte::Exact(0x1C),
            PrologueByte::Exact(0x48),
            PrologueByte::Exact(0x8B),
            PrologueByte::Exact(0x19),
            PrologueByte::TlsMovGs,
        ],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageSpinLockLoop,
        name: "rage_spin_lock_loop",
        rva: 0x0000_4B8A,
        prologue_mask: exact_bytes![
            0x85, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            0x4C, 0x89, 0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4,
            0x04, 0xFF, 0xCD, 0x75, 0xED
        ],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageSpinLockSlow,
        name: "rage_spin_lock_slow",
        rva: 0x0000_4BAB,
        prologue_mask: exact_bytes![
            0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4C, 0x39, 0xF3
        ],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RageSpinLockAcquired,
        name: "rage_spin_lock_acquired",
        rva: 0x0000_4BDF,
        prologue_mask: exact_bytes![0xC7, 0x46, 0x10, 0x01, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Scheduler,
    },
    // Leaf `pause; ret` helper called from `RageSpinLockLoop` (no `.pdata` entry).
    SymbolEntry {
        id: SymbolId::RagePauseLeaf,
        name: "rage_pause_leaf",
        rva: 0x04F4_B620,
        prologue_mask: exact_bytes![0xF3, 0x90, 0xC3],
        subsystem: Subsystem::Scheduler,
    },
    // NS3-6.1 (W18E-1): live Shadow Sharpness & Sun Reach retail 1.0.2.1 sites.
    SymbolEntry {
        id: SymbolId::ShadowSharpness0,
        name: "shadow_sharpness_0",
        rva: 0x0097_FEB0,
        prologue_mask: exact_bytes![
            0xC5, 0xFA, 0x59, 0x05, 0x68, 0xBF, 0x7D, 0x05,
            0xE9, 0x83, 0x09, 0x5C, 0x05, 0xCC, 0xCC, 0xCC
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::ShadowSharpness1,
        name: "shadow_sharpness_1",
        rva: 0x0097_EB10,
        prologue_mask: exact_bytes![
            0xC5, 0xFA, 0x59, 0x05, 0x08, 0xD3, 0x7D, 0x05,
            0xC5, 0xF8, 0x28, 0xB6, 0x60, 0x2E, 0x00, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::SunReachConst,
        name: "sun_reach_const",
        rva: 0x0615_BE20,
        prologue_mask: exact_bytes![0x35, 0xFA, 0x0E, 0x3C, 0x60, 0x0B, 0xB6, 0x3B],
        subsystem: Subsystem::Graphics,
    },
    // NS3-4.4: retail 1.0.2.1 sites migrated from `apps/larp/src/{hud_virtual,rage_opt,zeroing,p78_parallel,recguard}.rs`.
    // Full BLAKE3-verified in `hud_virtual.rs`; prologue bytes pending capture.
    SymbolEntry {
        id: SymbolId::HudSettingsGet,
        name: "hud_settings_get",
        rva: 0x0504_C1B0,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Settings,
    },
    SymbolEntry {
        id: SymbolId::HudRecreateUiCompare,
        name: "hud_recreate_ui_compare",
        rva: 0x0248_D829,
        prologue_mask: exact_bytes![0x38, 0x05, 0xC5, 0x60, 0x4B, 0x08],
        subsystem: Subsystem::Display,
    },
    // `.data` global byte flag read by `hud_recreate_ui_compare`.
    SymbolEntry {
        id: SymbolId::HudLegacyUiFlag,
        name: "hud_legacy_ui_flag",
        rva: 0x0A94_38F4,
        prologue_mask: &[PrologueByte::Wildcard; 1],
        subsystem: Subsystem::Display,
    },
    SymbolEntry {
        id: SymbolId::RageDiv4FormatCheck,
        name: "rage_div4_format_check",
        rva: 0x04D9_F28E,
        prologue_mask: exact_bytes![0xB1, 0x27],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::RageDiv4PreWindow,
        name: "rage_div4_pre_window",
        rva: 0x04D9_F2DA,
        prologue_mask: exact_bytes![
            0x4C, 0x89, 0xF0, 0x31, 0xD2, 0xC1, 0xE9, 0x03,
            0x4C, 0x89, 0x44, 0x24, 0x20,
            0xC7, 0x44, 0x24, 0x28, 0x88, 0x16, 0x00, 0x00,
            0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::RageDiv4PostWindow,
        name: "rage_div4_post_window",
        rva: 0x04D9_F2FB,
        prologue_mask: exact_bytes![
            0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x89, 0x44, 0x24, 0x38,
            0x48, 0x8B, 0x05, 0xB0, 0xE7, 0x07, 0x05,
            0x48, 0x89, 0x4C, 0x24, 0x3C
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::RageDiv4Helper,
        name: "rage_div4_helper",
        rva: 0x04D9_F3C0,
        prologue_mask: exact_bytes![
            0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xEB, 0xE1, 0x44, 0x01,
            0x0F, 0xB6, 0xC1, 0x8B, 0x04, 0x82, 0xC3, 0x31, 0xC0, 0xC3
        ],
        subsystem: Subsystem::Graphics,
    },
    // `0x061E_D5B8 + 0x26 * 4` format-table stride entry (`32u32`).
    SymbolEntry {
        id: SymbolId::RageDiv4FmtStrideEntry,
        name: "rage_div4_fmt_stride_entry",
        rva: 0x061E_D650,
        prologue_mask: exact_bytes![0x20, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::RageTanfThunk,
        name: "rage_tanf_thunk",
        rva: 0x05F4_0840,
        prologue_mask: exact_bytes![0xFF, 0x25, 0xCA, 0x3E, 0x85, 0x00],
        subsystem: Subsystem::Other,
    },
    // `zeroing.rs` scans the 128-byte body for `0F 01 FC` (`clzero`); prologue mask pending capture.
    SymbolEntry {
        id: SymbolId::ZeroCtxClzero,
        name: "zero_ctx_clzero",
        rva: 0x04E8_AA10,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    // `.data` BSS globals accessed by `p78_parallel.rs`.
    SymbolEntry {
        id: SymbolId::P78SwissCurIdx,
        name: "p78_swiss_cur_idx",
        rva: 0x0840_D8A8,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::P78Items634c,
        name: "p78_items_634c",
        rva: 0x0840_634C,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::P78Items635c,
        name: "p78_items_635c",
        rva: 0x0840_635C,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::P78ScratchExt17244,
        name: "p78_scratch_ext_17244",
        rva: 0x0841_7244,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::RayTracing,
    },
    // Retail `1.0.2.1` `recguard.rs` type-`0x1a` pusher, kill, and compact helpers.
    SymbolEntry {
        id: SymbolId::RecguardPusher,
        name: "recguard_pusher",
        rva: 0x04E4_E010,
        prologue_mask: exact_bytes![
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x4D, 0x89, 0xCE, 0x4C, 0x89,
            0xC3, 0x41, 0xB0, 0x1A, 0x41, 0xB1, 0x20, 0x48, 0x89, 0xCE, 0xE8, 0x63, 0x4D, 0xF5,
            0xFF
        ],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::RecguardKill,
        name: "recguard_kill",
        rva: 0x04E4_E790,
        prologue_mask: exact_bytes![
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x0F, 0xB7, 0x41, 0x0C, 0xA9, 0x00, 0x10, 0x00, 0x00,
            0x75, 0x1A, 0x25, 0xFF, 0xEF, 0x00, 0x00, 0xC7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00,
            0xC6, 0x41, 0x0F, 0x00, 0x66, 0x89, 0x41, 0x0C
        ],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::RecguardCompact,
        name: "recguard_compact",
        rva: 0x0529_6600,
        prologue_mask: exact_bytes![
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83,
            0xEC, 0x18
        ],
        subsystem: Subsystem::Memory,
    },
    // NS3-1.4: retail `1.0.2.1` leaf function `+0xB44B0` (51 bytes, no `.pdata` entry),
    // verified byte-for-byte against `game_scarlett_master.exe` and `128-claudetheftauto-hustler`
    // `crowd.rs` (`GPL-3.0-or-later`, Mercinarie88). Writes `(pool & 0xFF) | (place << 8)`
    // into the active 40,000-slot deferred-free ring without checking bounds.
    SymbolEntry {
        id: SymbolId::PoolGiveBack,
        name: "pool_give_back",
        rva: 0x000B_44B0,
        prologue_mask: exact_bytes![
            0xB8, 0x01, 0x00, 0x00, 0x00, 0x4C, 0x8D, 0x0D, 0x74, 0xF8, 0xE6, 0x08, 0x0F, 0xB6,
            0xC9, 0xC1, 0xE2, 0x08, 0xF0, 0x0F, 0xC1, 0x05, 0xAA, 0xBC, 0xF0, 0x08, 0x09, 0xCA,
            0x44, 0x8B, 0x05, 0x9D, 0xBC, 0xF0, 0x08, 0x4D, 0x69, 0xC0, 0x08, 0x71, 0x02, 0x00,
            0x4D, 0x01, 0xC1, 0x41, 0x89, 0x54, 0x81, 0x08, 0xC3
        ],
        subsystem: Subsystem::Memory,
    },
    // `.data` BSS globals touched by `pool_give_back` (zero-initialized on disk; live runtime data).
    SymbolEntry {
        id: SymbolId::PoolGiveBackLists,
        name: "pool_give_back_lists",
        rva: 0x08F2_3D30,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::PoolGiveBackTurn,
        name: "pool_give_back_turn",
        rva: 0x08FC_0170,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::PoolGiveBackListed,
        name: "pool_give_back_listed",
        rva: 0x08FC_0174,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Memory,
    },
    // NS3-1.5 (`W23A-4` #1405): retail `1.0.2.1` pack-entry null-type unchecked read
    // (`mov al, [rax+0xe]; movzx eax, al; add rsp, 0x28; pop rdi; pop rsi; ret`).
    SymbolEntry {
        id: SymbolId::EntryTypeRead,
        name: "entry_type_read",
        rva: 0x0056_EDAB,
        prologue_mask: exact_bytes![
            0x8A, 0x40, 0x0E, 0x0F, 0xB6, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeResume,
        name: "entry_type_resume",
        rva: 0x0056_EDAE,
        prologue_mask: exact_bytes![
            0x0F, 0xB6, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3
        ],
        subsystem: Subsystem::Streaming,
    },
    // Return addresses checked by `larp-loader::entry_type` (behind `call rel32`).
    SymbolEntry {
        id: SymbolId::EntryTypeRegisters,
        name: "entry_type_registers",
        rva: 0x0258_E252,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeWalk0,
        name: "entry_type_walk_0",
        rva: 0x01DE_F358,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeWalk1,
        name: "entry_type_walk_1",
        rva: 0x01DE_F3D3,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader0,
        name: "entry_type_reader_0",
        rva: 0x0258_FC01,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader1,
        name: "entry_type_reader_1",
        rva: 0x0056_ECF2,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader2,
        name: "entry_type_reader_2",
        rva: 0x0056_ED49,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader3,
        name: "entry_type_reader_3",
        rva: 0x0056_F212,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader4,
        name: "entry_type_reader_4",
        rva: 0x0056_F234,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::EntryTypeReader5,
        name: "entry_type_reader_5",
        rva: 0x028C_D645,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    // NS3-1.5 (`W23A-9(d)` clean-room): 128-task recording ring wait cap sites
    // (executable masks verified byte-for-byte against retail `1.0.2.1`).
    SymbolEntry {
        id: SymbolId::RecordQueueCount,
        name: "record_queue_count",
        rva: 0x09C3_BE50,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RecordQueueLock,
        name: "record_queue_lock",
        rva: 0x04E9_B640,
        prologue_mask: exact_bytes![
            0xB8, 0x01, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x41, 0x08, 0x85, 0xC0, 0x0F, 0x85,
            0x3E, 0x0D, 0x1C, 0xFB, 0xC3
        ],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RecordQueuePut0,
        name: "record_queue_put_0",
        rva: 0x043C_3C77,
        prologue_mask: exact_bytes![0xE8, 0xC4, 0x79, 0xAD, 0x00],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::RecordQueuePut1,
        name: "record_queue_put_1",
        rva: 0x043C_3B41,
        prologue_mask: exact_bytes![0xE8, 0xFA, 0x7A, 0xAD, 0x00],
        subsystem: Subsystem::Scheduler,
    },
    // Wave 8.2: `effects.rs` live post-FX hooks, `WL3-M1` `SHADOW_BY_DRAWING`, and `WL3-M2` Arena 4
    // (all executable and `.rdata` masks verified byte-for-byte against retail `1.0.2.1`;
    // `EffectsDofObject` is a `.data` BSS pointer slot).
    SymbolEntry {
        id: SymbolId::EffectsDarkEdges,
        name: "effects_dark_edges",
        rva: 0x025F_2A60,
        prologue_mask: exact_bytes![
            0x48, 0x81, 0xEC, 0xD8, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0xBC, 0x24, 0xC0, 0x00,
            0x00, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::EffectsVignette,
        name: "effects_vignette",
        rva: 0x0067_E110,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xA0, 0x00, 0x00, 0x00, 0xC5, 0xF8, 0x29, 0xBC,
            0x24, 0x90
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::EffectsHeatHaze,
        name: "effects_heat_haze",
        rva: 0x00AA_1290,
        prologue_mask: exact_bytes![
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x48, 0x83, 0xC1, 0x44, 0xE8, 0x4F,
            0x00, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::EffectsDofObject,
        name: "effects_dof_object",
        rva: 0x09E2_4E70,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::EffectsAimVignette,
        name: "effects_aim_vignette",
        rva: 0x0049_6AAF,
        prologue_mask: exact_bytes![0x80, 0x3D, 0xF6, 0x0F, 0x70, 0x07, 0x01, 0x75, 0x27],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::EffectsFastVignette,
        name: "effects_fast_vignette",
        rva: 0x0049_6B47,
        prologue_mask: exact_bytes![
            0xA8, 0x40, 0x0F, 0x94, 0xC1, 0x08, 0xD9, 0xF6, 0xC1, 0x01, 0x75, 0x43
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::ShadowByDrawingRange,
        name: "shadow_by_drawing_range",
        rva: 0x0106_534F,
        prologue_mask: exact_bytes![
            0xB8, 0xC1, 0x00, 0x00, 0x00, 0xB9, 0x21, 0x00, 0x00, 0x00, 0x0F, 0x45, 0xC8, 0x66,
            0x41, 0xC7, 0x47, 0x12, 0x00, 0x00, 0x66, 0x41, 0x89, 0x4F, 0x14, 0x66, 0x41, 0xC7,
            0x47, 0x16, 0x00, 0x10
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::ShadowByDrawingSwitch,
        name: "shadow_by_drawing_switch",
        rva: 0x00CB_FE81,
        prologue_mask: exact_bytes![0x40, 0x88, 0x2D, 0xF8, 0xFC, 0x7D, 0x07],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::Arena4Range0,
        name: "arena4_range_0",
        rva: 0x0618_6278,
        prologue_mask: exact_bytes![
            0x00, 0x00, 0x20, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x10, 0x00, 0x00,
            0x00, 0x00
        ],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::Arena4Range1,
        name: "arena4_range_1",
        rva: 0x0618_62C8,
        prologue_mask: exact_bytes![
            0x00, 0x00, 0x30, 0x23, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x25, 0x00, 0x00,
            0x00, 0x00
        ],
        subsystem: Subsystem::Memory,
    },
    // NS3-1.5 / NS3-2.3 (`W23A-5`): retail `1.0.2.1` pager watch address for sibling VRAM lane.
    SymbolEntry {
        id: SymbolId::PagerWatch,
        name: "pager_watch",
        rva: 0x0745_5E68,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Memory,
    },
    // Wave 22 (`W22C-1`, `119-tempo 9618f24+032aa28`): bit-exact AVX-512 software occlusion hooks.
    SymbolEntry {
        id: SymbolId::OcclusionMesh,
        name: "occlusion_mesh",
        rva: 0x04DE_9760,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionSmall,
        name: "occlusion_small",
        rva: 0x0528_36E0,
        prologue_mask: exact_bytes![0x56, 0x48, 0x81, 0xEC, 0xD0, 0x01, 0x00, 0x00],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionLarge,
        name: "occlusion_large",
        rva: 0x0528_3BF0,
        prologue_mask: exact_bytes![0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionCutter0,
        name: "occlusion_cutter_0",
        rva: 0x04DE_B200,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionCutter1,
        name: "occlusion_cutter_1",
        rva: 0x04DE_A8E0,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionCutter2,
        name: "occlusion_cutter_2",
        rva: 0x04DE_AB20,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionCutter3,
        name: "occlusion_cutter_3",
        rva: 0x04DE_AD60,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::OcclusionCutter4,
        name: "occlusion_cutter_4",
        rva: 0x04DE_AFB0,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    // Wave 22 (`W22A-1`, `02-larpcity d5cb16a4b` #1396): 40k -> 60k texture-streaming record pool.
    SymbolEntry {
        id: SymbolId::TextureRoomMade,
        name: "texture_room_made",
        rva: 0x05DC_1061,
        prologue_mask: &[PrologueByte::Wildcard; 5],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::TextureRoomMaker,
        name: "texture_room_maker",
        rva: 0x05B5_5A90,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    // Wave 8.1-B B2a (`Q-2.2`, `104-favela 175b6c4`): 48-byte record allocator pools.
    SymbolEntry {
        id: SymbolId::CrashPoolA,
        name: "crash_pool_a",
        rva: 0x08F2_37C8,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::CrashPoolB,
        name: "crash_pool_b",
        rva: 0x08F2_37D0,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Memory,
    },
    // `W22A-3(b)` (`02-larpcity #1400`): pre-lock stale job vtable guard.
    SymbolEntry {
        id: SymbolId::StaleJobPreLock,
        name: "stale_job_prelock",
        rva: 0x0027_EFA9,
        prologue_mask: exact_bytes![
            0x4C, 0x89, 0xE9, 0xE8, 0x8F, 0x5B, 0xD8, 0xFF, 0x41, 0x83, 0x7F, 0x0C, 0x03, 0x74,
            0x09, 0x49, 0x8B, 0x07, 0x4C, 0x89, 0xF9, 0xFF, 0x50, 0x08, 0x4C, 0x89, 0xE9, 0xE8,
            0xE7, 0xEA, 0xB1, 0x04
        ],
        subsystem: Subsystem::Scheduler,
    },
    // `W22A-3(c)` (`02-larpcity #1399`): scripted streaming-stop debugger `int3`.
    SymbolEntry {
        id: SymbolId::StreamStop,
        name: "stream_stop",
        rva: 0x0227_9DAA,
        prologue_mask: exact_bytes![0xCC],
        subsystem: Subsystem::Streaming,
    },
    // `W22A-3(d)` (`02-larpcity #1402`): `tex_mip_job_add_entry_q` & entry-0 range guard.
    SymbolEntry {
        id: SymbolId::MipsAddEntry,
        name: "mips_add_entry",
        rva: 0x000F_CFB0,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::MipsFirstRange,
        name: "mips_first_range",
        rva: 0x000F_D188,
        prologue_mask: exact_bytes![
            0x80, 0x7C, 0x24, 0x2E, 0x00, 0x74, 0x0A, 0x45, 0x8D, 0x46, 0xFF, 0x66, 0x47, 0x2B,
            0x4C, 0x47, 0x18
        ],
        subsystem: Subsystem::Streaming,
    },
    // `W22A-4` (`L1-pengvin ccd_pair_lookup.rs`): CCD pair-list & handle guards.
    SymbolEntry {
        id: SymbolId::CcdWalkerAdvance,
        name: "ccd_walker_advance",
        rva: 0x0057_381C,
        prologue_mask: exact_bytes![0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x16],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::CcdLookup1,
        name: "ccd_lookup_1",
        rva: 0x002F_EB48,
        prologue_mask: exact_bytes![0x0F, 0xB7, 0xC8, 0x41, 0x89, 0xC0],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::CcdProcessLookup,
        name: "ccd_process_lookup",
        rva: 0x051C_34DC,
        prologue_mask: exact_bytes![0x8B, 0x56, 0x04, 0x48, 0x89, 0xF1],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::CcdProcessTailIdx,
        name: "ccd_process_tail_idx",
        rva: 0x051C_3608,
        prologue_mask: exact_bytes![0x0F, 0xB7, 0xC1, 0x89, 0xCA],
        subsystem: Subsystem::Other,
    },
    // `W22A-5` (`L1-pengvin async_job_pool.rs`): overflow slots for lock-free async job pool.
    SymbolEntry {
        id: SymbolId::AsyncJobPoolAllocSlow,
        name: "async_job_pool_alloc_slow",
        rva: 0x0005_4982,
        prologue_mask: exact_bytes![
            0x4C, 0x89, 0x74, 0x24, 0x28, 0x48, 0x89, 0x7C, 0x24, 0x30, 0x31, 0xFF
        ],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::AsyncJobPoolRelease,
        name: "async_job_pool_release",
        rva: 0x0256_FD63,
        prologue_mask: exact_bytes![
            0x48, 0x8B, 0x0D, 0x86, 0xAB, 0x0D, 0x05, 0x48, 0x89, 0xF0, 0x31, 0xD2
        ],
        subsystem: Subsystem::Scheduler,
    },
    // `W22A-6` (`L1-pengvin vehicle_lod_distances.rs`): high-FPS pause stack overflow guard.
    SymbolEntry {
        id: SymbolId::VehicleLodAppendGuard,
        name: "vehicle_lod_append_guard",
        rva: 0x0314_BC94,
        prologue_mask: exact_bytes![
            0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00
        ],
        subsystem: Subsystem::Other,
    },
    // `W22A-7` (`L1-pengvin`): task_delete_sync, world_clear_sync, secmo_colliders.
    SymbolEntry {
        id: SymbolId::TaskDeleteSetImmediate,
        name: "task_delete_set_immediate",
        rva: 0x051E_E620,
        prologue_mask: exact_bytes![0x88, 0x0D, 0x2F, 0x14, 0xA8, 0x01, 0xC3],
        subsystem: Subsystem::Scheduler,
    },
    SymbolEntry {
        id: SymbolId::AmbientPoolPremature,
        name: "ambient_pool_premature",
        rva: 0x00E5_0F92,
        prologue_mask: exact_bytes![
            0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88
        ],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::SecmoOverlapLoad,
        name: "secmo_overlap_load",
        rva: 0x04F0_1507,
        prologue_mask: exact_bytes![
            0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48,
            0x89, 0xD7
        ],
        subsystem: Subsystem::Other,
    },
    // `W22A-8` (`L1-pengvin`): leg_ik_bound, skeleton_bone_lookup, script_shutdown_gc, map_types, frame heap.
    SymbolEntry {
        id: SymbolId::LegIkAsyncPelvisCheck,
        name: "leg_ik_async_pelvis_check",
        rva: 0x0202_15C5,
        prologue_mask: exact_bytes![
            0x48, 0x83, 0x7E, 0x08, 0x00, 0x0F, 0x84, 0x0D, 0x01, 0x00, 0x00
        ],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::SkeletonBoneLookup,
        name: "skeleton_bone_lookup",
        rva: 0x0131_A8EB,
        prologue_mask: exact_bytes![
            0x8B, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC1, 0x4C, 0x8D, 0x84, 0x24, 0xA0, 0x00, 0x00,
            0x00, 0xE8, 0x91, 0x67, 0xA8, 0x03, 0x8B, 0x48, 0x1C
        ],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::ScriptShutdownGcCall,
        name: "script_shutdown_gc_call",
        rva: 0x029D_FB69,
        prologue_mask: exact_bytes![0xE8, 0xB2, 0x70, 0x66, 0x01],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::MapTypesFits,
        name: "map_types_fits",
        rva: 0x0096_2D70,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x48, 0x81, 0xEC, 0xC8, 0x00, 0x00, 0x00, 0x8B, 0x81, 0xDC, 0x00, 0x00,
            0x00
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FrameHeapAlloc,
        name: "frame_heap_alloc",
        rva: 0x0003_1E30,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
            0xEC, 0x38
        ],
        subsystem: Subsystem::Memory,
    },
    // `W22A-19/20`, `W22D-5`, `Q-0.6`, `Q-0.8`.
    SymbolEntry {
        id: SymbolId::FirstMoveStore,
        name: "first_move_store",
        rva: 0x0008_FBD8,
        prologue_mask: exact_bytes![0x89, 0x87, 0xF4, 0x00, 0x00, 0x00],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::PhotoFlashCopyCall,
        name: "photo_flash_copy_call",
        rva: 0x017C_1B25,
        prologue_mask: exact_bytes![0xE8, 0xA6, 0xE9, 0x0F, 0x01],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::ImposterQuality,
        name: "imposter_quality",
        rva: 0x05EB_78D0,
        prologue_mask: exact_bytes![
            0x83, 0xF9, 0x03, 0x77, 0x2B, 0x89, 0xC8, 0x4C, 0x8D, 0x05, 0x32, 0x28, 0x2A, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CutsceneLensCall,
        name: "cutscene_lens_call",
        rva: 0x0416_21D8,
        prologue_mask: exact_bytes![0xE8, 0xA3, 0x0F, 0x00, 0x00],
        subsystem: Subsystem::Display,
    },
    SymbolEntry {
        id: SymbolId::ReflSrUpscale,
        name: "refl_sr_upscale",
        rva: 0x06B4_DF58,
        prologue_mask: &[PrologueByte::Wildcard; 1],
        subsystem: Subsystem::RayTracing,
    },
    SymbolEntry {
        id: SymbolId::RainDropsStrength,
        name: "rain_drops_strength",
        rva: 0x09E6_FFD0,
        prologue_mask: &[PrologueByte::Wildcard; 4],
        subsystem: Subsystem::Graphics,
    },
    // NS3-8.1 (`09-darner bc59b57d`): world-object pool `1,500 -> 3,000` init lookup call
    // and `.data` BSS pool pointer global (`game_scarlett_master.exe` `.pdata` `[0x5bb10c0..0x5bb1140]`).
    SymbolEntry {
        id: SymbolId::WorldObjectPoolCap,
        name: "world_object_pool_cap",
        rva: 0x05BB_10E0,
        prologue_mask: exact_bytes![0xE8, 0x5B, 0xDE, 0x51, 0xFF],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::WorldObjectPoolPtr,
        name: "world_object_pool_ptr",
        rva: 0x098F_1478,
        prologue_mask: &[PrologueByte::Wildcard; 8],
        subsystem: Subsystem::Memory,
    },
    // NS3-8.1 (`131-charlatan d77cc08` / Darner `aa6a3bd0`): skip dtor+free of shared shader
    // pointer `[+0x084D_CA20]` (fixes `+0x5387667` UAF; `.pdata` `[0x328f990..0x328f9d2]`).
    SymbolEntry {
        id: SymbolId::SharedShaderFree,
        name: "shared_shader_free",
        rva: 0x0328_F9A1,
        prologue_mask: exact_bytes![
            0x48, 0x89, 0xF1, 0xE8, 0x87, 0x06, 0xD2, 0x01, 0xBA, 0x40, 0x00, 0x00, 0x00, 0x48,
            0x89, 0xF1, 0xE8, 0x7A, 0xC7, 0xB0, 0x01
        ],
        subsystem: Subsystem::Graphics,
    },
    // NS3-8.1 (`131-charlatan d77cc08` / Darner `aa6a3bd0`): guard null `[rdi+0x10]` before
    // `[rax+0x28]` read (fixes `+0x1EC8C3D`; `.pdata` `[0x1ec84f0..0x1ec8eb3]`).
    SymbolEntry {
        id: SymbolId::RequestNullCheck,
        name: "request_null_check",
        rva: 0x01EC_8C2F,
        prologue_mask: exact_bytes![
            0x48, 0x8B, 0x47, 0x10, 0x49, 0xBC, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            0x80, 0x78, 0x28, 0x00, 0x0F, 0x88, 0x0C, 0x01, 0x00, 0x00
        ],
        subsystem: Subsystem::Streaming,
    },
    // NS3-8.1 (clean-room, High/Ultra tree billboard transition scale `[1.5f32, 2.0f32]` in `.rdata`).
    SymbolEntry {
        id: SymbolId::TreeBillboardDist,
        name: "tree_billboard_dist",
        rva: 0x0620_34C0,
        prologue_mask: exact_bytes![0x00, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x00, 0x40],
        subsystem: Subsystem::Graphics,
    },
    // NS3-8.1 (clean-room, countdown clock step entry & frame-only ms store `mov [rcx+0x10], edx`).
    SymbolEntry {
        id: SymbolId::CountdownStep,
        name: "countdown_step",
        rva: 0x0222_6040,
        prologue_mask: exact_bytes![
            0x45, 0x84, 0xC9, 0x74, 0x51, 0xC5, 0xFA, 0x10, 0x1D, 0x73, 0x3E, 0xF3, 0x03, 0x80,
            0x3D, 0x6C
        ],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::CountdownStoreMs,
        name: "countdown_store_ms",
        rva: 0x0222_60F7,
        prologue_mask: exact_bytes![0x89, 0x51, 0x10],
        subsystem: Subsystem::Other,
    },
    // NS3-8.1 (clean-room, save-memory timeout predicate `.pdata` `[0x25967d0..0x2596806]` and
    // the three save-wait caller sites that receive a 3.3 s wall-clock floor).
    SymbolEntry {
        id: SymbolId::SaveTimeoutCheck,
        name: "save_timeout_check",
        rva: 0x0259_67D0,
        prologue_mask: exact_bytes![
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x04, 0x00, 0x74, 0x23, 0x48, 0x89, 0xCE,
            0xE8, 0xFD
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::SaveWaitCall0,
        name: "save_wait_call_0",
        rva: 0x0289_95BC,
        prologue_mask: exact_bytes![0xE8, 0x0F, 0xD2, 0xCF, 0xFF],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::SaveWaitCall1,
        name: "save_wait_call_1",
        rva: 0x0289_B653,
        prologue_mask: exact_bytes![0xE8, 0x78, 0xB1, 0xCF, 0xFF],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::SaveWaitCall2,
        name: "save_wait_call_2",
        rva: 0x0289_CA9C,
        prologue_mask: exact_bytes![0xE8, 0x2F, 0x9D, 0xCF, 0xFF],
        subsystem: Subsystem::Streaming,
    },
    // NS3-9.5 (`BNT-046`): `asked.rs` (verify CREATE entry only; relay call-sites),
    // 10 m tree crossfade (`ab869c2b`), crisp sun shadows (`d54775e7`), and
    // Zlizz3R MIT Faster Startup 1.2.0 (`1327962e`, zero NVAPI IAT patch).
    SymbolEntry {
        id: SymbolId::AskedTexCreate,
        name: "asked_tex_create",
        rva: 0x0193_DE10,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xE0,
            0x00, 0x00, 0x00, 0x0F, 0xB7, 0x69, 0x0E, 0x48, 0x89, 0xD7, 0x48, 0x89, 0xCE, 0x48,
            0x85, 0xD2, 0x74, 0x3B, 0x48, 0x8B, 0x47, 0x10, 0x48, 0x85, 0xC0, 0x74, 0x0D, 0x48,
            0x83, 0x7F, 0x18, 0x00, 0x74, 0x06, 0xF6, 0x46, 0x10, 0x10, 0x75, 0x02, 0x31, 0xC0,
            0x48, 0x89, 0x46, 0x18
        ],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::AskedCallSite0,
        name: "asked_call_site_0",
        rva: 0x0034_BFFC,
        prologue_mask: exact_bytes![0xE8, 0x0F, 0x1E, 0x5F, 0x01],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::AskedCallSite1,
        name: "asked_call_site_1",
        rva: 0x0131_A288,
        prologue_mask: exact_bytes![0xE8, 0x83, 0x3B, 0x62, 0x00],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::TreeCrossfadeLoad,
        name: "tree_crossfade_load",
        rva: 0x035A_40D8,
        prologue_mask: exact_bytes![0xC4, 0xC1, 0x7A, 0x10, 0x87, 0x34, 0x03, 0x00, 0x00],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CsmRes,
        name: "csm_res",
        rva: 0x01CE_8BB0,
        prologue_mask: exact_bytes![0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CsmHalfres,
        name: "csm_halfres",
        rva: 0x0328_2450,
        prologue_mask: exact_bytes![0x56, 0x57, 0x48, 0x83, 0xEC, 0x58],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CsmPssm,
        name: "csm_pssm",
        rva: 0x00CC_1690,
        prologue_mask: exact_bytes![
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC8, 0x01, 0x00, 0x00
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::CsmTightC0Call,
        name: "csm_tight_c0_call",
        rva: 0x0098_142E,
        prologue_mask: &[
            PrologueByte::Exact(0xE8),
            PrologueByte::Wildcard,
            PrologueByte::Wildcard,
            PrologueByte::Wildcard,
            PrologueByte::Wildcard,
        ],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::FastStartupAccountUpdate,
        name: "fast_startup_account_update",
        rva: 0x027E_D280,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x80, 0xB9, 0x80, 0x00, 0x00, 0x00,
            0x01
        ],
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::FastStartupDeviceReady,
        name: "fast_startup_device_ready",
        rva: 0x0041_E8C0,
        prologue_mask: exact_bytes![
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE
        ],
        subsystem: Subsystem::Input,
    },
    SymbolEntry {
        id: SymbolId::FastStartupHandOver,
        name: "fast_startup_hand_over",
        rva: 0x04E3_10F0,
        prologue_mask: exact_bytes![0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70],
        subsystem: Subsystem::Graphics,
    },
    SymbolEntry {
        id: SymbolId::FastStartupSearch,
        name: "fast_startup_search",
        rva: 0x055B_8B50,
        prologue_mask: exact_bytes![
            0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCF
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupFlightScenes,
        name: "fast_startup_flight_scenes",
        rva: 0x03C1_9150,
        prologue_mask: exact_bytes![0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x83, 0x79, 0x10, 0x00],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupFlightCreate,
        name: "fast_startup_flight_create",
        rva: 0x04BF_3120,
        prologue_mask: exact_bytes![
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x83, 0x79, 0x10, 0x00
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupShaderRead,
        name: "fast_startup_shader_read",
        rva: 0x0031_4200,
        prologue_mask: exact_bytes![
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83,
            0xEC, 0x58
        ],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll0,
        name: "fast_startup_poll_0",
        rva: 0x01E1_011A,
        prologue_mask: exact_bytes![0xE8, 0x81, 0xEB, 0xB1, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll1,
        name: "fast_startup_poll_1",
        rva: 0x01E1_018A,
        prologue_mask: exact_bytes![0xE8, 0x11, 0xEB, 0xB1, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll2,
        name: "fast_startup_poll_2",
        rva: 0x01E1_01D2,
        prologue_mask: exact_bytes![0xE8, 0xC9, 0xEA, 0xB1, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll3,
        name: "fast_startup_poll_3",
        rva: 0x01E1_0282,
        prologue_mask: exact_bytes![0xE8, 0x19, 0xEA, 0xB1, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll4,
        name: "fast_startup_poll_4",
        rva: 0x01C8_2B9E,
        prologue_mask: exact_bytes![0xE8, 0xFD, 0xC0, 0xCA, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll5,
        name: "fast_startup_poll_5",
        rva: 0x01C8_2BFB,
        prologue_mask: exact_bytes![0xE8, 0xA0, 0xC0, 0xCA, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll6,
        name: "fast_startup_poll_6",
        rva: 0x01DE_F278,
        prologue_mask: exact_bytes![0xE8, 0x23, 0xFA, 0xB3, 0xFE],
        subsystem: Subsystem::Streaming,
    },
    SymbolEntry {
        id: SymbolId::FastStartupPoll7,
        name: "fast_startup_poll_7",
        rva: 0x0576_1A66,
        prologue_mask: exact_bytes![0xE8, 0x35, 0xD2, 0x1C, 0xFB],
        subsystem: Subsystem::Streaming,
    },
    // Opt-Loop Wave 33 Guest RAGE: `fwExtensionList::find` (60 B leaf, no `.pdata`)
    // and filtered draw-bucket dispatch (998 B, `.pdata [0x139BB0..0x139F96]`).
    SymbolEntry {
        id: SymbolId::ExtListFind,
        name: "ext_list_find",
        rva: rvadb::recomp::opt_w33::ext_find::RVA as u32,
        prologue_mask: rvadb::recomp::opt_w33::ext_find::PROLOGUE_MASK,
        subsystem: Subsystem::Other,
    },
    SymbolEntry {
        id: SymbolId::BucketFilterDispatch,
        name: "bucket_filter_dispatch",
        rva: rvadb::recomp::opt_w33::bucket_filter::RVA as u32,
        prologue_mask: rvadb::recomp::opt_w33::bucket_filter::PROLOGUE_MASK,
        subsystem: Subsystem::Graphics,
    },
];

/// Verified retail `1.0.2.1` constants for Wave 22 (`W22C-1` AVX-512 software occlusion
/// and `W22A-1` 60,000-entry texture-streaming record pool).
pub mod w22 {
    pub const OCCLUSION_MESH_ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
    pub const OCCLUSION_SMALL_ENTRY: &[u8] = &[0x56, 0x48, 0x81, 0xEC, 0xD0, 0x01, 0x00, 0x00];
    pub const OCCLUSION_LARGE_ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
    pub const TEXTURE_ROOM_STOCK: u32 = 40_000;
    pub const TEXTURE_ROOM_MOST: u32 = 60_000;
    pub const TEXTURE_ROOM_TABLE_MORE: u32 = 4_096;
}

/// Verified retail `1.0.2.1` RVAs and byte masks for Wave 8.1-B `B2a`
/// (`W22A-3..8`, `W22A-19/20`, `Q-0.6`, `Q-0.8`, `Q-2.2`, `W22D-5`).
/// Keeping every retail RVA and prologue here keeps `larp-loader` and `apps/larp`
/// at `architecture_lint` `0/0/0`.
pub mod w22_b2 {
    /// Target register index for [`EmptyReadRow`] (`02-larpcity 797c7e0f5 #1415`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EmptyReadReg {
        Rax,
        Rcx,
        Rdx,
    }

    /// Action for one verified script-interpreter read-through-null instruction.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum EmptyReadKind {
        Zero(EmptyReadReg),
        CmpZero(EmptyReadReg),
    }

    /// One verified script-interpreter read-through-null site (`#1415`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct EmptyReadRow {
        pub rva: usize,
        pub code: &'static [u8],
        pub kind: EmptyReadKind,
    }

    /// One verified empty-result search site (`#1415`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct EmptySearchRow {
        pub at: usize,
        pub code: &'static [u8],
        pub field: usize,
        pub end: usize,
        pub end_code: &'static [u8],
        pub callers: Option<(usize, &'static [usize])>,
    }

    /// All 49 retail `1.0.2.1` script-interpreter null-address reads (`02-larpcity #1415`).
    pub const EMPTY_READ_SITES: &[EmptyReadRow] = &[
        EmptyReadRow { rva: 0x03DE_5030, code: &[0x8B, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_45D8, code: &[0x0F, 0xB6, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_4AE7, code: &[0x0F, 0xB7, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_4412, code: &[0x0F, 0xBE, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_475C, code: &[0x0F, 0xBF, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_5553, code: &[0x48, 0x8B, 0x12], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_52CB, code: &[0x3B, 0x4A, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_27EE, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_29D2, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_2C30, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_2F54, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_39F1, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_9530, code: &[0x3B, 0x50, 0x08], kind: EmptyReadKind::CmpZero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_915C, code: &[0x8B, 0x52, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_916C, code: &[0x8B, 0x52, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rdx) },
        EmptyReadRow { rva: 0x03DE_683B, code: &[0x8B, 0x04, 0x10], kind: EmptyReadKind::Zero(EmptyReadReg::Rax) },
        EmptyReadRow { rva: 0x03DE_3655, code: &[0x8B, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_4797, code: &[0x8B, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_2B48, code: &[0x0F, 0xB6, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_39B5, code: &[0x0F, 0xB6, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_312E, code: &[0x0F, 0xB7, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_6DC8, code: &[0x0F, 0xB7, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_2963, code: &[0x0F, 0xBE, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_61CD, code: &[0x0F, 0xBE, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_2DD7, code: &[0x0F, 0xBF, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_508D, code: &[0x0F, 0xBF, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_6899, code: &[0x48, 0x8B, 0x04, 0x10], kind: EmptyReadKind::Zero(EmptyReadReg::Rax) },
        EmptyReadRow { rva: 0x03DE_460A, code: &[0x48, 0x8B, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_5401, code: &[0x48, 0x8B, 0x0C, 0x11], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_62CA, code: &[0x8B, 0x44, 0x10, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rax) },
        EmptyReadRow { rva: 0x03DE_298C, code: &[0x8B, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_6D94, code: &[0x8B, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_53EB, code: &[0x8B, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_527D, code: &[0x0F, 0xB6, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_8E27, code: &[0x0F, 0xB6, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_49A5, code: &[0x0F, 0xB6, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_792B, code: &[0x0F, 0xB7, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_9724, code: &[0x0F, 0xB7, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_4F10, code: &[0x0F, 0xB7, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_64B2, code: &[0x0F, 0xBE, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_8A50, code: &[0x0F, 0xBE, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_498E, code: &[0x0F, 0xBE, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_45C6, code: &[0x0F, 0xBF, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_922E, code: &[0x0F, 0xBF, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_4AD5, code: &[0x0F, 0xBF, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_531D, code: &[0x48, 0x8B, 0x44, 0x10, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rax) },
        EmptyReadRow { rva: 0x03DE_2B7B, code: &[0x48, 0x8B, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_5770, code: &[0x48, 0x8B, 0x4C, 0x11, 0x08], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
        EmptyReadRow { rva: 0x03DE_591F, code: &[0x48, 0x8B, 0x4C, 0x11, 0x18], kind: EmptyReadKind::Zero(EmptyReadReg::Rcx) },
    ];

    /// All 5 empty-result search sites (`02-larpcity 797c7e0f5 #1415`).
    pub const EMPTY_SEARCH_SITES: &[EmptySearchRow] = &[
        EmptySearchRow {
            at: 0x04AA_D563,
            code: &[0x49, 0x8B, 0x4E, 0x08],
            field: 0x8,
            end: 0x04AA_D5E9,
            end_code: &[0x31, 0xED, 0x89, 0xE8, 0x48, 0x83, 0xC4, 0x78],
            callers: None,
        },
        EmptySearchRow {
            at: 0x04BE_BB60,
            code: &[0x48, 0x8B, 0x80, 0x50, 0x06, 0x00, 0x00],
            field: 0x650,
            end: 0x04BE_BBB1,
            end_code: &[0x31, 0xFF, 0x89, 0xF8, 0x48, 0x83, 0xC4, 0x28],
            callers: None,
        },
        EmptySearchRow {
            at: 0x033A_DB05,
            code: &[0xC5, 0xF8, 0x59, 0x44, 0x38, 0x10],
            field: 0x30,
            end: 0x033A_DEE9,
            end_code: &[0x31, 0xED, 0xC5, 0xF8, 0x28, 0xB4, 0x24, 0x90, 0x00, 0x00, 0x00],
            callers: Some((0x178, &[0x033A_E34D, 0x033A_E997])),
        },
        EmptySearchRow {
            at: 0x033A_E9A0,
            code: &[0xC5, 0xFA, 0x10, 0x44, 0x01, 0x08],
            field: 0x8,
            end: 0x033A_E9D9,
            end_code: &[0x48, 0x83, 0xC4, 0x70, 0x5B, 0x5F],
            callers: None,
        },
        EmptySearchRow {
            at: 0x033A_E356,
            code: &[0xC5, 0xFA, 0x10, 0x44, 0x01, 0x08],
            field: 0x8,
            end: 0x033A_E309,
            end_code: &[0x89, 0xC7, 0xEB, 0x7F],
            callers: None,
        },
    ];

    // `W22A-3(b)` (`02-larpcity #1400`): pre-lock stale job guard (`+0x27_EFA9`).
    pub const STALE_JOB_PRELOCK_RVA: usize = 0x0027_EFA9;
    pub const STALE_JOB_PRELOCK_CODE: [u8; 32] = [
        0x4C, 0x89, 0xE9, 0xE8, 0x8F, 0x5B, 0xD8, 0xFF, 0x41, 0x83, 0x7F, 0x0C, 0x03, 0x74, 0x09,
        0x49, 0x8B, 0x07, 0x4C, 0x89, 0xF9, 0xFF, 0x50, 0x08, 0x4C, 0x89, 0xE9, 0xE8, 0xE7, 0xEA,
        0xB1, 0x04,
    ];
    pub const STALE_JOB_PRELOCK_CALL_AT: usize = 3;
    pub const STALE_JOB_LOCK_RVA: usize = 0x0000_4B40;
    pub const STALE_JOB_LOCK_ENTRY: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
    pub const RDATA_START_RVA: u32 = 0x05F4_1000;
    pub const RDATA_LEN: u32 = 0x067E_1C0C - RDATA_START_RVA;

    // `W22A-3(c)` (`02-larpcity #1399`): scripted streaming-stop `0x80000003` + escalating >=256 MiB loan.
    pub const STREAM_STOP_RVA: usize = 0x0227_9DAA;
    pub const STREAM_STOP_LEAST_BYTES: u64 = 256 << 20;

    // `Q-2.2` (`104-favela 175b6c4`): diag-only crash pool dump RVAs.
    pub const CRASH_POOL_A_GLOBAL_RVA: usize = 0x08F2_37C8;
    pub const CRASH_POOL_B_RVA: usize = 0x08F2_37D0;

    // `W22A-3(d)` (`02-larpcity #1402`): `tex_mip_job_add_entry_q` entry-0 range guard.
    pub const MIPS_ADD_ENTRY_RVA: usize = 0x000F_CFB0;
    pub const MIPS_FIRST_RANGE_RVA: usize = 0x000F_D188;
    pub const MIPS_FIRST_RANGE_CODE: [u8; 17] = [
        0x80, 0x7C, 0x24, 0x2E, 0x00, 0x74, 0x0A, 0x45, 0x8D, 0x46, 0xFF, 0x66, 0x47, 0x2B, 0x4C,
        0x47, 0x18,
    ];

    // `W22D-5` runtime (`L1-pengvin mips/imposters.rs`): imposter quality + `world_mip_bias`.
    pub const IMPOSTER_QUALITY_RVA: usize = 0x05EB_78D0;
    pub const IMPOSTER_QUALITY_ENTRY: [u8; 14] = [
        0x83, 0xF9, 0x03, 0x77, 0x2B, 0x89, 0xC8, 0x4C, 0x8D, 0x05, 0x32, 0x28, 0x2A, 0x00,
    ];
    pub const IMPOSTER_LEVEL_OFFSET: usize = 0x0767_6648;
    pub const IMPOSTER_LEVEL_OFFSETS: usize = 0x0615_A110;
    pub const IMPOSTER_UNSEEN_OFFSET: usize = 0x068B_D134;
    pub const IMPOSTER_UNSEEN_OFFSETS: usize = 0x05FC_6EF0;

    // `W22A-20(b)` (`02-larpcity #1387`): first-move delta-pos zeroing.
    pub const FIRST_MOVE_STORE_RVA: usize = 0x0008_FBD8;
    pub const FIRST_MOVE_STORE_CODE: [u8; 6] = [0x89, 0x87, 0xF4, 0x00, 0x00, 0x00];

    // `W22A-19(d)` (`02-larpcity #1366`): reflection upscale byte sync.
    pub const REFL_HIGH_ROW_RVA: usize = 0x06B4_D960;
    pub const REFL_ULTRA_ROW_RVA: usize = 0x06B4_DA60;
    pub const REFL_GI_TIER_RVA: usize = 0x06B4_DEF4;
    pub const REFL_SR_UPSCALE_RVA: usize = 0x06B4_DF58;
    pub const REFL_SHIFTS: [usize; 3] = [0x20, 0x24, 0x28];

    // `W22A-19(e)` (`L1-pengvin photo_flash.rs`): delay phone photo copy past shutter flash.
    pub const PHOTO_FLASH_LOAD_RVA: usize = 0x017C_1AA2;
    pub const PHOTO_FLASH_LOAD_BYTES: [u8; 8] = [0xC5, 0xF8, 0x28, 0x87, 0xE0, 0x0F, 0x01, 0x00];
    pub const PHOTO_COPY_CALL_RVA: usize = 0x017C_1B25;
    pub const PHOTO_COPY_CALL_BYTES: [u8; 5] = [0xE8, 0xA6, 0xE9, 0x0F, 0x01];
    pub const PHOTO_COPY_TARGET_RVA: usize = 0x028C_04D0;

    // `Q-0.6` (`116-ryuki 401ee99` `rainfix.rs` / `weather.rs`): `Drops` falling-rain strength.
    pub const RAIN_OVER_TYPE_RVA: usize = 0x0AB4_61B0;
    pub const RAIN_FORCED_TYPE_RVA: usize = 0x0AB4_61CC;
    pub const RAIN_TRANSITION_FROM_RVA: usize = 0x0AB4_61E8;
    pub const RAIN_BLEND_FROM_RVA: usize = 0x0AB4_6190;
    pub const RAIN_BLEND_TO_RVA: usize = 0x0AB4_6194;
    pub const RAIN_BLEND_WEIGHT_RVA: usize = 0x0AB4_6198;
    pub const RAIN_OVER_WEIGHT_RVA: usize = 0x0AB4_61BC;
    pub const RAIN_HELD_TYPE_RVA: usize = 0x0AB4_6418;
    pub const RAIN_DROPS_RVA: usize = 0x09E6_FFD0;
    pub const RAIN_DROPS_KEPT_RVA: usize = 0x09E6_FFE0;
    pub const RAIN_NOW_RVA: usize = 0x0AB4_A03C;

    // `Q-0.8` (`L1-pengvin ultrawide.rs`): 32:9 `CutsceneFrame` zoom.
    pub const CUTSCENE_LENS_CALL_RVA: usize = 0x0416_21D8;
    pub const CUTSCENE_LENS_CALL_BYTES: [u8; 5] = [0xE8, 0xA3, 0x0F, 0x00, 0x00];
    pub const CUTSCENE_LENS_RVA: usize = 0x0416_3180;
    pub const LETTERBOX_OVERRIDE_RVA: usize = 0x098C_16CA;
    pub const LETTERBOX_RATIO_RVA: usize = 0x0801_2A30;
    pub const LETTERBOX_OVERRIDE_RATIO_RVA: usize = 0x0801_2A40;

    // `W22A-4` (`L1-pengvin ccd_pair_lookup.rs`).
    pub const CCD_PH_LEVEL_RVA: usize = 0x0ABB_F348;
    pub const CCD_WALKER_ADVANCE_AT: usize = 0x0057_381C;
    pub const CCD_WALKER_ADVANCE: [u8; 7] = [0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x16];
    pub const CCD_WALKER_CALL_AT: usize = 0x0057_3839;
    pub const CCD_WALKER_EPILOGUE_AT: usize = 0x0057_386C;
    pub const CCD_LOOKUP_1_AT: usize = 0x002F_EB48;
    pub const CCD_LOOKUP_1: [u8; 6] = [0x0F, 0xB7, 0xC8, 0x41, 0x89, 0xC0];
    pub const CCD_CONT_AT: usize = 0x002F_EBB0;
    pub const CCD_EXIT_ZERO_AT: usize = 0x002F_F164;
    pub const CCD_PROCESS_LOOKUP_AT: usize = 0x051C_34DC;
    pub const CCD_PROCESS_LOOKUP: [u8; 6] = [0x8B, 0x56, 0x04, 0x48, 0x89, 0xF1];
    pub const CCD_PROCESS_CLEAR_CALL_AT: usize = 0x051C_3534;
    pub const CCD_PROCESS_EPILOGUE_AT: usize = 0x051C_3539;
    pub const CCD_PROCESS_HIT_CONT_AT: usize = 0x051C_3556;
    pub const CCD_PROCESS_TAIL_IDX_AT: usize = 0x051C_3608;
    pub const CCD_PROCESS_TAIL_IDX: [u8; 5] = [0x0F, 0xB7, 0xC1, 0x89, 0xCA];
    pub const CCD_PROCESS_TAIL_TABLE_AT: usize = 0x051C_360D;
    pub const CCD_ANCHORS: [(usize, &[u8]); 17] = [
        (0x0057_381C, &[0x89, 0xC1, 0x44, 0x29, 0xF1, 0x76, 0x16]),
        (0x0057_3823, &[0x0F, 0xB7, 0xD5, 0x48, 0x8D, 0x14, 0xD2, 0xC1, 0xE2, 0x04, 0xFF, 0xC9, 0x0F, 0xB7, 0x6C, 0x13, 0x4E, 0x75, 0xED, 0x41, 0x89, 0xC6]),
        (0x0057_3839, &[0x0F, 0xB7, 0xC5, 0x48, 0x89, 0xF2, 0x48, 0x8D, 0x0C, 0xC0, 0xC1, 0xE1, 0x04, 0x48, 0x01, 0xD9, 0xE8, 0x32, 0xFC, 0xC4, 0x04]),
        (0x0057_386C, &[0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3]),
        (0x002F_EB2D, &[0x49, 0x89, 0xD2, 0x8B, 0x41, 0x04, 0x48, 0x8B, 0x15, 0x0E, 0x08, 0x8C, 0x0A, 0x4C, 0x89, 0x84, 0x24, 0xA8, 0x00, 0x00, 0x00, 0x49, 0x89, 0xCE, 0x4C, 0x89, 0xCB]),
        (0x002F_EB48, &[0x0F, 0xB7, 0xC8, 0x41, 0x89, 0xC0]),
        (0x002F_EBA5, &[0x41, 0xF6, 0x46, 0x68, 0x04, 0x0F, 0x84, 0xB7, 0x05, 0x00, 0x00]),
        (0x002F_EBB0, &[0x41, 0x0F, 0xB7, 0x76, 0x5C, 0x81, 0xFE, 0xFF, 0xFF, 0x00, 0x00]),
        (0x002F_F164, &[0x45, 0x31, 0xE4, 0xC5, 0xF8, 0x28, 0xB4, 0x24, 0x10, 0x04, 0x00, 0x00]),
        (0x051C_34D7, &[0xE8, 0xE4, 0xB5, 0x13, 0xFB]),
        (0x051C_34DC, &[0x8B, 0x56, 0x04, 0x48, 0x89, 0xF1]),
        (0x051C_34E2, &[0x48, 0x8B, 0x35, 0x5F, 0xBE, 0x9F, 0x05]),
        (0x051C_350A, &[0x44, 0x0F, 0xB7, 0x09, 0x41, 0xC1, 0xE1, 0x04, 0x4A, 0x8B, 0x14, 0x0A, 0x80, 0xBA, 0x56, 0x01, 0x00, 0x00, 0x03, 0x74, 0x26, 0x41, 0x80, 0xB8, 0x56, 0x01, 0x00, 0x00, 0x03, 0x75, 0x21, 0x48, 0x8B, 0x52, 0x20, 0x41, 0xB0, 0x01]),
        (0x051C_3534, &[0xE8, 0x17, 0x01, 0x00, 0x00, 0x90, 0x48, 0x81, 0xC4, 0xB0, 0x00, 0x00, 0x00, 0x5B, 0x5F, 0x5E, 0xC3]),
        (0x051C_3556, &[0x48, 0x85, 0xD2, 0x41, 0x0F, 0x95, 0xC1, 0x45, 0x20, 0xC8, 0x83, 0xF8, 0x01]),
        (0x051C_3608, &[0x0F, 0xB7, 0xC1, 0x89, 0xCA]),
        (0x051C_360D, &[0x48, 0x8B, 0x4E, 0x28, 0xC1, 0xEA, 0x10, 0xC1, 0xE0, 0x04, 0x66, 0x39, 0x54, 0x01, 0x08]),
    ];

    // `W22A-5` (`L1-pengvin async_job_pool.rs`).
    pub const ASYNC_POOL_GLOBAL_RVA: usize = 0x0764_A8F0;
    pub const ASYNC_POOL_EMPTY_CHECK_RVA: usize = 0x0005_4907;
    pub const ASYNC_POOL_EMPTY_CHECK_BYTES: [u8; 12] = [0x49, 0x8B, 0x44, 0x24, 0x20, 0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x74, 0x6F];
    pub const ASYNC_POOL_ALLOC_SLOW_RVA: usize = 0x0005_4982;
    pub const ASYNC_POOL_ALLOC_CONT_RVA: usize = 0x0005_4A45;
    pub const ASYNC_POOL_ALLOC_SLOW_BYTES: [u8; 195] = [
        0x4C, 0x89, 0x74, 0x24, 0x28, 0x48, 0x89, 0x7C, 0x24, 0x30, 0x31, 0xFF, 0x44, 0x8D, 0x77, 0x01,
        0x41, 0xF6, 0xC6, 0x0F, 0x74, 0x07, 0xE8, 0x83, 0x6C, 0xEF, 0x04, 0xEB, 0x0A, 0xB9, 0x01, 0x00,
        0x00, 0x00, 0xE8, 0xF7, 0xA2, 0x8D, 0x00, 0x49, 0x8B, 0x44, 0x24, 0x20, 0x3D, 0xFE, 0xFF, 0x01,
        0x00, 0x74, 0x55, 0x4D, 0x8B, 0x4C, 0x24, 0x28, 0x89, 0xC2, 0x49, 0x89, 0xC0, 0x89, 0xC1, 0x4D,
        0x21, 0xE8, 0x45, 0x8B, 0x0C, 0x91, 0x41, 0x81, 0xE1, 0xFF, 0xFF, 0x01, 0x00, 0x4D, 0x09, 0xC1,
        0xF0, 0x4D, 0x0F, 0xB1, 0x4C, 0x24, 0x20, 0x75, 0xD3, 0xF0, 0x41, 0xFF, 0x44, 0x24, 0x10, 0x41,
        0x8B, 0x44, 0x24, 0x30, 0x4D, 0x8B, 0x44, 0x24, 0x28, 0x41, 0x09, 0x04, 0x90, 0x49, 0x8B, 0x1C,
        0x24, 0x41, 0x8B, 0x44, 0x24, 0x08, 0x48, 0x85, 0xDB, 0x74, 0x08, 0x49, 0x83, 0x7C, 0x24, 0x18,
        0x00, 0x75, 0x1D, 0x48, 0x85, 0xDB, 0x75, 0x2B, 0x81, 0xFF, 0x10, 0x27, 0x00, 0x00, 0x44, 0x89,
        0xF7, 0x0F, 0x82, 0x75, 0xFF, 0xFF, 0xFF, 0xCC, 0x44, 0x89, 0xF7, 0xE9, 0x6C, 0xFF, 0xFF, 0xFF,
        0x0F, 0xAF, 0xC1, 0x4C, 0x89, 0xE1, 0x48, 0x01, 0xC3, 0x48, 0x89, 0xDA, 0xE8, 0xFD, 0x75, 0xFF,
        0xFF, 0xEB, 0x06, 0x0F, 0xAF, 0xC1, 0x48, 0x01, 0xC3, 0x48, 0x8B, 0x7C, 0x24, 0x30, 0x4C, 0x8B,
        0x74, 0x24, 0x28,
    ];
    pub const ASYNC_POOL_RELEASE_RVA: usize = 0x0256_FD63;
    pub const ASYNC_POOL_RELEASE_CONT_RVA: usize = 0x0256_FDF5;
    pub const ASYNC_POOL_RELEASE_BYTES: [u8; 146] = [
        0x48, 0x8B, 0x0D, 0x86, 0xAB, 0x0D, 0x05, 0x48, 0x89, 0xF0, 0x31, 0xD2, 0x41, 0xB9, 0x00, 0x00,
        0xFE, 0xFF, 0x48, 0x2B, 0x01, 0x44, 0x8B, 0x41, 0x08, 0x49, 0xF7, 0xF0, 0x48, 0x89, 0xC2, 0x48,
        0x8B, 0x41, 0x28, 0x41, 0x89, 0xD0, 0x46, 0x23, 0x0C, 0x80, 0x41, 0x09, 0xD1, 0x81, 0xE2, 0xFF,
        0xFF, 0x01, 0x00, 0x81, 0xCA, 0x00, 0x00, 0x02, 0x00, 0x41, 0x8D, 0x81, 0x00, 0x00, 0x02, 0x00,
        0x41, 0x81, 0xF9, 0x00, 0x00, 0xFE, 0xFF, 0x0F, 0x42, 0xD0, 0x48, 0x8B, 0x41, 0x20, 0xF0, 0xFF,
        0x49, 0x10, 0x41, 0x89, 0xD0, 0x81, 0xE2, 0xFF, 0xFF, 0x01, 0x00, 0x41, 0x81, 0xE0, 0x00, 0x00,
        0xFE, 0xFF, 0x4C, 0x8B, 0x59, 0x28, 0x49, 0x89, 0xC1, 0x41, 0x89, 0xC2, 0x41, 0x81, 0xE2, 0xFF,
        0xFF, 0x01, 0x00, 0x4D, 0x21, 0xF1, 0x4D, 0x01, 0xF9, 0x45, 0x09, 0xC2, 0x49, 0x09, 0xD1, 0x45,
        0x89, 0x14, 0x93, 0xF0, 0x4C, 0x0F, 0xB1, 0x49, 0x20, 0x75, 0xD7, 0x48, 0x83, 0x79, 0x18, 0x00,
        0x75, 0x2A,
    ];
    pub const ASYNC_POOL_TRACK_ALLOC_RVA: usize = 0x0004_C030;
    pub const ASYNC_POOL_TRACK_FREE_RVA: usize = 0x0018_9080;

    // `W22A-6` (`L1-pengvin vehicle_lod_distances.rs`).
    pub const VEH_LOD_APPEND_GUARD_RVA: usize = 0x0314_BC94;
    pub const VEH_LOD_APPEND_GUARD_BYTES: [u8; 12] = [0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00];
    pub const VEH_LOD_CAM_COUNT_RVA: usize = 0x0AB5_6FA4;
    pub const VEH_LOD_ANCHORS: [(usize, &[u8]); 9] = [
        (0x0314_BC8F, &[0x48, 0x8B, 0x54, 0x24, 0x40, 0x8B, 0x85, 0xCC, 0x04, 0x00, 0x00, 0x3B, 0x85, 0xC8, 0x04, 0x00, 0x00, 0x0F, 0x85, 0xB1, 0x02, 0x00, 0x00]),
        (0x0314_BF57, &[0x48, 0x8B, 0xBD, 0xD0, 0x04, 0x00, 0x00, 0x8D, 0x48, 0x01, 0x89, 0xC0, 0x89, 0x8D, 0xCC, 0x04, 0x00, 0x00, 0x48, 0x8B, 0x8C, 0x24, 0xC8, 0x00, 0x00, 0x00, 0x48, 0xC1, 0xE0, 0x05, 0xC5, 0xF8, 0x29, 0x3C, 0x07, 0xC5, 0xFA, 0x11, 0x74, 0x07, 0x10, 0x88, 0x4C, 0x07, 0x14]),
        (0x03D4_3CE7, &[0x48, 0xC7, 0x84, 0x24, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00]),
        (0x03D4_3E00, &[0x44, 0x8B, 0xA6, 0xCC, 0x04, 0x00, 0x00]),
        (0x03D4_3E15, &[0x4C, 0x8B, 0xAE, 0xD0, 0x04, 0x00, 0x00]),
        (0x03D4_4284, &[0x83, 0x3D, 0x19, 0x2D, 0xE1, 0x06, 0x00]),
        (0x03D4_4BD4, &[0xC7, 0x86, 0xCC, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]),
        (0x051E_CE45, &[0x41, 0x8B, 0x4E, 0x04, 0x8D, 0x41, 0x01, 0x41, 0x89, 0x46, 0x04, 0xC4, 0xC1, 0x7A, 0x11, 0x44, 0x8E, 0x08]),
        (0x051E_CF70, &[0x41, 0x89, 0xC1, 0xFF, 0xC0, 0x41, 0x89, 0x46, 0x04, 0xC4, 0x81, 0x7A, 0x11, 0x6C, 0x8E, 0x08]),
    ];

    // `W22A-7(a)` (`L1-pengvin task_delete_sync.rs`).
    pub const TD_FLAG_RVA: usize = 0x06C6_FA55;
    pub const TD_REFCOUNT_RVA: usize = 0x0712_77D8;
    pub const TD_SET_IMMEDIATE_RVA: usize = 0x051E_E620;
    pub const TD_SET_IMMEDIATE_BYTES: [u8; 7] = [0x88, 0x0D, 0x2F, 0x14, 0xA8, 0x01, 0xC3];
    pub const TD_DAG_ACQUIRE_RVA: usize = 0x051E_E600;
    pub const TD_DAG_ACQUIRE_BYTES: [u8; 25] = [
        0xB8, 0x01, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x05, 0xCB, 0x91, 0xF3, 0x01, 0x85, 0xC0,
        0x74, 0x01, 0xC3, 0x31, 0xC9, 0xE9, 0x07, 0x00, 0x00, 0x00,
    ];
    pub const TD_DAG_RELEASE_RVA: usize = 0x0509_8920;
    pub const TD_DAG_RELEASE_BYTES: [u8; 17] = [
        0xF0, 0xFF, 0x0D, 0xB1, 0xEE, 0x08, 0x02, 0x74, 0x01, 0xC3, 0xB1, 0x01, 0xE9, 0xEF, 0x5C,
        0x15, 0x00,
    ];
    pub const TD_SIM_DAG_FLAGS_RVA: usize = 0x020A_6230;
    pub const TD_SIM_DAG_FLAGS_BYTES: [u8; 51] = [
        0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCF, 0x8B, 0x89, 0x80, 0x04, 0x00, 0x00,
        0x89, 0xD6, 0x83, 0xE1, 0x02, 0xD1, 0xE9, 0x40, 0xF6, 0xC6, 0x02, 0x0F, 0x94, 0xC0, 0x30,
        0xC8, 0x75, 0x05, 0xE8, 0xCA, 0x83, 0x14, 0x03, 0x89, 0xB7, 0x80, 0x04, 0x00, 0x00, 0x48,
        0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3,
    ];
    pub const TD_PED_AI_ENTER_CTX_RVA: usize = 0x0009_383F;
    pub const TD_PED_AI_ENTER_CTX_BYTES: [u8; 21] = [
        0x80, 0x3D, 0x0F, 0xC2, 0xBD, 0x06, 0x01, 0x75, 0x0C, 0x31, 0xC9, 0x48, 0x83, 0xC4, 0x30,
        0x5E, 0xE9, 0xCC, 0xAD, 0x15, 0x05,
    ];
    pub const TD_PED_AI_ENTER_JNE_RVA: usize = 0x0009_3846;
    pub const TD_PED_AI_ENTER_JMP_RVA: usize = 0x0009_384F;
    pub const TD_PED_AI_ENTER_JMP_BYTES: [u8; 5] = [0xE9, 0xCC, 0xAD, 0x15, 0x05];
    pub const TD_PED_AI_LEAVE_CALL_RVA: usize = 0x0009_36DF;
    pub const TD_PED_AI_LEAVE_CALL_BYTES: [u8; 5] = [0xE8, 0x3C, 0xAF, 0x15, 0x05];
    pub const TD_SCOPED_ENTER_CTX_RVA: usize = 0x05BA_6ED7;
    pub const TD_SCOPED_ENTER_CTX_BYTES: [u8; 20] = [
        0x40, 0x8A, 0x2D, 0x77, 0x8B, 0x0C, 0x01, 0x40, 0x80, 0xFD, 0x01, 0x75, 0x07, 0x31, 0xC9,
        0xE8, 0x35, 0x77, 0x64, 0xFF,
    ];
    pub const TD_SCOPED_ENTER_LOAD_RVA: usize = 0x05BA_6ED7;
    pub const TD_SCOPED_ENTER_CALL_RVA: usize = 0x05BA_6EE6;
    pub const TD_SCOPED_ENTER_CALL_BYTES: [u8; 5] = [0xE8, 0x35, 0x77, 0x64, 0xFF];
    pub const TD_SCOPED_LEAVE_CTX_RVA: usize = 0x05BA_6F78;
    pub const TD_SCOPED_LEAVE_CTX_BYTES: [u8; 12] = [
        0x40, 0x84, 0xED, 0x74, 0x07, 0xB1, 0x01, 0xE8, 0x9C, 0x76, 0x64, 0xFF,
    ];
    pub const TD_SCOPED_LEAVE_CALL_RVA: usize = 0x05BA_6F7F;
    pub const TD_SCOPED_LEAVE_CALL_BYTES: [u8; 5] = [0xE8, 0x9C, 0x76, 0x64, 0xFF];

    // `W22A-7(b)` (`L1-pengvin world_clear_sync.rs`).
    pub const WC_POOL_GLOBAL_RVA: usize = 0x0A04_EC10;
    pub const WC_ADD_DEPENDENCY_RVA: usize = 0x0019_02FD0;
    pub const WC_CURRENT_NODE_RVA: usize = 0x0012_EC1F0;
    pub const WC_PREMATURE_RVA: usize = 0x00E5_0F92;
    pub const WC_PREMATURE_BYTES: [u8; 11] = [0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88];
    pub const WC_PUBLISH_CALL_RVA: usize = 0x00E5_1040;
    pub const WC_PUBLISH_CALL_BYTES: [u8; 5] = [0xE8, 0xBB, 0x2E, 0x05, 0x04];
    pub const WC_DAG_NODE18_CALL_RVA: usize = 0x02E1_DD38;
    pub const WC_DAG_NODE18_CALL_BYTES: [u8; 5] = [0xE8, 0xB3, 0xE4, 0x4C, 0xFE];
    pub const WC_ANCHORS: [(usize, &[u8]); 7] = [
        (0x00E5_0F86, &[0xF0, 0x4C, 0x0F, 0xB1, 0x59, 0x20, 0x75, 0xD0, 0xF0, 0xFF, 0x41, 0x10, 0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88, 0x48, 0x8B, 0x39, 0x48, 0x85, 0xFF, 0x0F]),
        (0x00E5_1011, &[0x89, 0xC2, 0x48, 0x8B, 0x0D, 0xBE, 0x92, 0x30, 0x09, 0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE0, 0x04, 0x48, 0x01, 0xC1, 0x48, 0x89, 0x8F, 0x28, 0x0C, 0x00, 0x00, 0x48, 0x8D, 0x8F, 0x80, 0x0A, 0x00, 0x00, 0x48, 0x03, 0x05, 0xAF, 0x92, 0x30, 0x09, 0x48, 0x89, 0x87, 0x30, 0x0C, 0x00, 0x00, 0xE8, 0xBB, 0x2E, 0x05, 0x04, 0x48, 0x89, 0xF8, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]),
        (0x04EA_3F00, &[0x48, 0x89, 0x11, 0xC3]),
        (0x02E1_DB5F, &[0x4C, 0x89, 0x64, 0x24, 0x50, 0xE8, 0x67, 0x54, 0xAE, 0xFE]),
        (0x02E1_DCFB, &[0x48, 0x8D, 0x05, 0x7E, 0x21, 0x00, 0x00, 0xBA, 0x33, 0xAB, 0x70, 0xC4, 0x45, 0x31, 0xC0, 0x4C, 0x89, 0x35, 0x07, 0x89, 0xE1, 0x04, 0x4C, 0x89, 0x29, 0x48, 0x89, 0x41, 0x08, 0x48, 0x8D, 0x05, 0x61, 0x66, 0x1E, 0xFD, 0x48, 0x89, 0x41, 0x10, 0x48, 0x8D, 0x05, 0x56, 0x66, 0x1E, 0xFD, 0x48, 0x89, 0x41, 0x18, 0xE8, 0x5D, 0x88, 0xE6, 0xFE, 0x48, 0x89, 0x44, 0x24, 0x30, 0xE8, 0xB3, 0xE4, 0x4C, 0xFE, 0x4C, 0x8B, 0xB0]),
        (0x0190_2FD0, &[0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x28, 0x89, 0xD3, 0x48, 0x89, 0xCE]),
        (0x012E_C1F0, &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00, 0x8B, 0x48, 0x3C, 0x48, 0x8B, 0x40, 0x40]),
    ];

    // `W22A-7(c)` (`L1-pengvin secmo_colliders.rs`).
    pub const SECMO_OVERLAP_LOAD_AT: usize = 0x04F0_1507;
    pub const SECMO_OVERLAP_LOAD: [u8; 16] = [0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7];
    pub const SECMO_OVERLAP_CONT_AT: usize = 0x04F0_1517;
    pub const SECMO_REBUILD_PROLOGUE_AT: usize = 0x0509_0B80;
    pub const SECMO_REALLOC_COLLIDERS_WRITE_AT: usize = 0x01FC_9847;
    pub const SECMO_REALLOC_COLLIDERS_WRITE: [u8; 6] = [0x48, 0x89, 0x5F, 0x08, 0x89, 0x37];
    pub const SECMO_REALLOC_COLLIDERS_EPILOGUE_AT: usize = 0x01FC_984D;
    pub const SECMO_REALLOC_CLOTHS_WRITE_AT: usize = 0x01D3_DB0B;
    pub const SECMO_REALLOC_CLOTHS_WRITE: [u8; 6] = [0x48, 0x89, 0x47, 0x08, 0x89, 0x37];
    pub const SECMO_REALLOC_CLOTHS_EPILOGUE_AT: usize = 0x01D3_DB11;
    pub const SECMO_PRESERVE_PATCH_RVAS: [usize; 4] = [0x02B9_9E99, 0x02B9_9F32, 0x02B9_9FB5, 0x02B9_A035];
    pub const SECMO_ADD_SKIP_RVAS: [usize; 4] = [0x0060_46E2, 0x0086_95C3, 0x042A_8061, 0x042A_8247];
    pub const SECMO_ANCHORS: [(usize, &[u8]); 16] = [
        (0x04F0_14E0, &[0x55, 0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x18, 0x48, 0x8D, 0x6C, 0x24, 0x10, 0x83, 0xB9, 0xAC, 0x00, 0x00, 0x00, 0x00, 0x75, 0x0D]),
        (0x04F0_1507, &[0x8B, 0x59, 0x78, 0x4C, 0x8B, 0xB1, 0x80, 0x00, 0x00, 0x00, 0x4C, 0x89, 0xC6, 0x48, 0x89, 0xD7]),
        (0x04F0_1517, &[0x48, 0x83, 0xEC, 0x20, 0x89, 0xD9, 0x4C, 0x89, 0xF2, 0xE8, 0xAB, 0x00, 0x00, 0x00]),
        (0x0509_0B80, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78]),
        (0x01FC_9847, &[0x48, 0x89, 0x5F, 0x08, 0x89, 0x37]),
        (0x01FC_984D, &[0x48, 0x83, 0xC4, 0x58, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3]),
        (0x01D3_DB0B, &[0x48, 0x89, 0x47, 0x08, 0x89, 0x37]),
        (0x01D3_DB11, &[0x48, 0x83, 0xC4, 0x48, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F, 0xC3]),
        (0x02B9_9E8B, &[0x49, 0x89, 0x87, 0xB0, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0xA8, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40]),
        (0x02B9_9F24, &[0x49, 0x89, 0x87, 0x90, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0x88, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40]),
        (0x02B9_9FA7, &[0x49, 0x89, 0x87, 0x90, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0x88, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40]),
        (0x02B9_A027, &[0x49, 0x89, 0x87, 0x90, 0x00, 0x00, 0x00, 0x41, 0x89, 0xB7, 0x88, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x47, 0x08, 0x4C, 0x8B, 0x78, 0x40]),
        (0x0060_46D8, &[0x83, 0xB9, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0xCE, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00, 0x40]),
        (0x0086_95BC, &[0x83, 0xBE, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00, 0x40]),
        (0x042A_805A, &[0x83, 0xBE, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00, 0x40]),
        (0x042A_8240, &[0x83, 0xBE, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x74, 0x07, 0x80, 0x8E, 0x04, 0x02, 0x00, 0x00, 0x40]),
    ];

    // `W22A-8(a)` (`L1-pengvin leg_ik_bound.rs`).
    pub const LEG_IK_ANCHORS: [(usize, &[u8]); 12] = [
        (0x0202_15C5, &[0x48, 0x83, 0x7E, 0x08, 0x00, 0x0F, 0x84, 0x0D, 0x01, 0x00, 0x00]),
        (0x0202_1659, &[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x49, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40, 0x28]),
        (0x0340_A363, &[0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x1C]),
        (0x0340_A482, &[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x58, 0x28]),
        (0x000D_6243, &[0x48, 0x83, 0x7E, 0x08, 0x00, 0x74, 0x18]),
        (0x000D_644C, &[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC4, 0xE2, 0x41, 0xAB, 0xC8, 0xC5, 0xF2, 0x58, 0x40, 0x28]),
        (0x000D_16FF, &[0x48, 0x83, 0x7F, 0x08, 0x00, 0x74, 0x19]),
        (0x000D_181C, &[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0x7A, 0x10, 0x50, 0x28]),
        (0x000C_AA2A, &[0x4D, 0x85, 0xF6, 0x0F, 0x94, 0xC1, 0x08, 0xC1, 0x75, 0x5F]),
        (0x000C_AA76, &[0x49, 0x8B, 0x86, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xF8, 0x59, 0xC6, 0xC4, 0xE2, 0x79, 0x18, 0x48, 0x28, 0xC5, 0xF8, 0x5C, 0xC9, 0xC4, 0xE3, 0x79, 0x0C, 0xF9, 0x04]),
        (0x0202_6FD2, &[0x48, 0x8B, 0x80, 0x28, 0x09, 0x00, 0x00, 0xC5, 0xC1, 0xC6, 0xC7, 0x01, 0xC5, 0xFA, 0x58, 0x40, 0x28]),
        (0x0202_6FE3, &[0xC4, 0xE3, 0x41, 0x21, 0xF8, 0x20]),
    ];
    pub const LEG_IK_FALLBACKS: [usize; 5] = [0x0202_16DD, 0x0340_A386, 0x000D_6262, 0x000D_171F, 0x000C_AA93];
    pub const LEG_IK_CONTACT_Z_INSERT_AT: usize = 0x0202_6FE3;
    pub const LEG_IK_CONTACT_Z_SKIP: usize = 0x0202_6FE9;

    // `W22A-8(b)` (`L1-pengvin skeleton_bone_lookup.rs`).
    pub const SKEL_ENTITY_GUARD_AT: usize = 0x0131_A8B8;
    pub const SKEL_ENTITY_CONT_AT: usize = 0x0131_A8C2;
    pub const SKEL_BONE_LOOKUP_AT: usize = 0x0131_A8EB;
    pub const SKEL_BONE_CONT_AT: usize = 0x0131_A902;
    pub const SKEL_B_GUARD_AT: usize = 0x0131_A930;
    pub const SKEL_B_CONT_AT: usize = 0x0131_A938;
    pub const SKEL_SKIP_TARGET_AT: usize = 0x0131_AB2A;
    pub const SKEL_ANCHORS: [(usize, &[u8]); 9] = [
        (0x0131_A8B8, &[0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x4C, 0x24, 0x78]),
        (0x0131_A8C2, &[0x8B, 0x68, 0x10, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x88, 0x02, 0x00, 0x00]),
        (0x0131_A8DD, &[0x48, 0x8B, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00]),
        (0x0131_A8EB, &[0x8B, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC1, 0x4C, 0x8D, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8, 0x91, 0x67, 0xA8, 0x03, 0x8B, 0x48, 0x1C]),
        (0x0131_A902, &[0x89, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00]),
        (0x0131_A927, &[0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00]),
        (0x0131_A930, &[0x44, 0x8B, 0x44, 0x24, 0x78, 0x48, 0x89, 0xC1]),
        (0x0131_A938, &[0x48, 0x8D, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8, 0xFB, 0x3E, 0xD5, 0xFE]),
        (0x0131_AB2A, &[0x48, 0x8B, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, 0xFF, 0xC7, 0xE9, 0x30, 0xFC, 0xFF, 0xFF]),
    ];

    // `W22A-8(c)` (`L1-pengvin script_shutdown_gc.rs`).
    pub const GC_SHUTDOWN_RVA: usize = 0x0404_6C20;
    pub const GC_DRAIN_ASYNC_RVA: usize = 0x0006_71F60;
    pub const GC_CALL_RVA: usize = 0x029D_FB69;
    pub const GC_CALL_BYTES: [u8; 5] = [0xE8, 0xB2, 0x70, 0x66, 0x01];
    pub const GC_ANCHORS: [(usize, &[u8]); 4] = [
        (0x029D_FB5A, &[0xB9, 0x08, 0x00, 0x00, 0x00, 0xE8, 0x7C, 0x94, 0x85, 0xFF, 0xE8, 0x77, 0x62, 0xFF, 0xFF, 0xE8, 0xB2, 0x70, 0x66, 0x01, 0xE8, 0xBD, 0x92, 0x42, 0x01, 0xE8, 0xC8, 0x70, 0x66, 0x01, 0xE8, 0xE3, 0x21, 0x44, 0x01]),
        (0x0404_6C20, &[0x48, 0x83, 0xEC, 0x28, 0xB9, 0x01, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xE8, 0xC0, 0xEB, 0x9B, 0xFC, 0xE8, 0xBB, 0x64, 0xC9, 0xFC, 0x90, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x71, 0x9C, 0xD1, 0xFD]),
        (0x0067_1F60, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38, 0x8B, 0x05, 0xCE, 0x25, 0x46, 0x0A, 0x8B, 0x0D, 0xCC, 0x25, 0x46, 0x0A, 0x39, 0xC8, 0x75, 0x11]),
        (0x03E0_8E30, &[0x48, 0x83, 0xEC, 0x28, 0xE8, 0xD7, 0x76, 0xFD, 0xFF, 0xE8, 0x22, 0x00, 0x00, 0x00, 0x48, 0x8B, 0x0D, 0xF3, 0x89, 0xAB, 0x05, 0xE8, 0x36, 0xD7, 0x81, 0xFD, 0x90, 0x48, 0x83, 0xC4, 0x28, 0xE9, 0x1C, 0x00, 0x00, 0x00]),
    ];

    // `W22A-8(d)` (`L1-pengvin map_types.rs`; reads live reserve capacity from `poolfix.rs:447` `0x98F_14D0`).
    pub const MAP_TYPES_FITS_RVA: usize = 0x0096_2D70;
    pub const MAP_TYPES_FITS_ENTRY: usize = 15;
    pub const MAP_TYPES_FIND_RVA: usize = 0x000B_F810;
    pub const MAP_TYPES_GLOBAL_INDEX_RVA: usize = 0x04D9_EDB0;
    pub const MAP_TYPES_PLACED_RVA: usize = 0x0540_67B0;
    pub const MAP_TYPES_RESERVE_RVA: usize = 0x098F_14D0;
    pub const MAP_TYPES_FITS_CODE: [u8; 117] = [
        0x56, 0x57, 0x48, 0x81, 0xEC, 0xC8, 0x00, 0x00, 0x00, 0x8B, 0x81, 0xDC, 0x00, 0x00, 0x00,
        0x85, 0xC0, 0x74, 0x5E, 0x48, 0x89, 0xCE, 0x8B, 0x49, 0x08, 0x48, 0x8D, 0x7C, 0x24, 0x2C,
        0x41, 0x89, 0xD0, 0x48, 0x89, 0xFA, 0xE8, 0x17, 0xC0, 0x43, 0x04, 0x8B, 0x17, 0x48, 0x8D,
        0x7C, 0x24, 0x30, 0x48, 0x89, 0xF9, 0xE8, 0x08, 0x3A, 0xAA, 0x04, 0x48, 0x8B, 0x47, 0x10,
        0x0F, 0xB7, 0x78, 0x20, 0xF0, 0x0F, 0xC1, 0xBE, 0xE0, 0x00, 0x00, 0x00, 0x03, 0x3D, 0xEA,
        0x2E, 0xD7, 0x06, 0x03, 0xBE, 0xD8, 0x00, 0x00, 0x00, 0xE8, 0x27, 0x00, 0x00, 0x00, 0x39,
        0xC7, 0x0F, 0x92, 0xC0, 0x72, 0x07, 0xC6, 0x86, 0xE4, 0x00, 0x00, 0x00, 0x01, 0x48, 0x81,
        0xC4, 0xC8, 0x00, 0x00, 0x00, 0x5F, 0x5E, 0xC3, 0xB0, 0x01, 0xEB, 0xF2,
    ];
    pub const MAP_TYPES_FIND_CODE: [u8; 16] = [
        0x56, 0x57, 0x55, 0x53, 0x48, 0x85, 0xC9, 0x74, 0x4B, 0x44, 0x8B, 0x15, 0xB4, 0x64, 0x61,
        0x07,
    ];

    // `W22A-8(d)` (`L1-pengvin spin_fixes/spare.rs`): 4 x 8 x 4 MiB frame-heap overflow constants.
    pub const FRAME_HEAP_AT_RVA: usize = 0x0003_1E30;
    pub const FRAME_HEAP_TURN_AT_RVA: usize = 0x0267_84B0;
    pub const FRAME_HEAP_MATRIX_BYTES_RVA: usize = 0x077A_E2E4;
    pub const FRAME_HEAP_CHUNK_BYTES: usize = 4 << 20;
    pub const FRAME_HEAP_FRAMES_KEPT: usize = 4;
    pub const FRAME_HEAP_MOST_CHUNKS: usize = 8;
}

/// Verified retail `1.0.2.1` constants for `NS3-1.5` (`W23A-4` #1405 pack-entry
/// null-type guard and `W23A-9(d)` clean-room 128-task recording ring wait cap).
pub mod ns3_15 {
    /// Expected 13-byte sequence at [`crate::SymbolId::EntryTypeRead`].
    pub const ENTRY_TYPE_READ_BYTES: [u8; 13] = [
        0x8A, 0x40, 0x0E, 0x0F, 0xB6, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3,
    ];
    /// Byte offset of the entry-type field inside the third pack table record.
    pub const ENTRY_TYPE_FIELD: usize = 0x0E;
    /// Title sentinel value meaning "no type".
    pub const ENTRY_TYPE_NO_TYPE: u64 = 0xFF;
    /// Stack offset of the getter's return address relative to `rsp` at `EntryTypeRead`.
    pub const ENTRY_TYPE_READER_AT: usize = 0x38;
    /// Stack offset of the registrant's return address when `EntryTypeRegisters` is the reader.
    pub const ENTRY_TYPE_REGISTRANT_AT: usize = ENTRY_TYPE_READER_AT + 8 + 0x48 + 8 * 8;
    /// Capacity of the retail recording task ring (`W23A-9(d)`).
    pub const RECORD_QUEUE_CAP: u32 = 128;
    /// Maximum wait (ms) before surfacing a stalled full recording ring (`W23A-9(d)`).
    pub const RECORD_QUEUE_MAX_WAIT_MS: u64 = 10_000;
}

/// Verified retail `1.0.2.1` layout constants for `NS3-1.4` (`+0xB44B0`
/// shared 24-pool deferred-free ring bounded overflow guard; adapted from
/// `128-claudetheftauto-hustler` `crowd.rs`, `GPL-3.0-or-later`, Mercinarie88).
pub mod ns3_14 {
    /// Exact byte length of the retail `1.0.2.1` leaf function `+0xB44B0`.
    pub const GIVE_BACK_LEN: usize = 51;
    /// Maximum entries per per-frame deferred-free ring.
    pub const GIVE_BACK_RING_CAP: u32 = 40_000;
    /// Header bytes before slot `0` in each ring (`8 + 4 * 40_000 = 0x2_7108`).
    pub const GIVE_BACK_RING_FIRST: usize = 8;
    /// Stride in bytes between ring 0 and ring 1.
    pub const GIVE_BACK_RING_STEP: usize = 0x2_7108;
}

/// Verified retail `1.0.2.1` constants and anchor bytes for `NS3-8.1` runtime
/// guards (`w22_fixes.rs`).
pub mod ns3_81 {
    /// Chained-map lookup callee targeted by `WorldObjectPoolCap` (`0x05BB_10E0`).
    pub const WORLD_OBJECT_POOL_LOOKUP_RVA: usize = 0x050C_EF40;
    pub const WORLD_OBJECT_POOL_OLD_CAP: u32 = 1_500;
    pub const WORLD_OBJECT_POOL_NEW_CAP: u32 = 3_000;
    /// Shared shader pointer global cleared right after `SharedShaderFree` (`+0x0328_F9B6`).
    pub const SHARED_SHADER_GLOBAL_RVA: usize = 0x084D_CA20;
    /// Destructor and 64-byte free targets inside `SharedShaderFree`.
    pub const SHARED_SHADER_DTOR_RVA: usize = 0x04FB_0030;
    pub const SHARED_SHADER_FREE_RVA: usize = 0x04D9_C130;
    /// Skip destination reached by `RequestNullCheck` (`+0x01EC_8C2F`).
    pub const REQUEST_SKIP_TARGET_RVA: usize = 0x01EC_8D53;
    /// `vcvttss2si eax, xmm1` (cumulative ms) and `vcvttss2si edx, xmm1` (frame-only ms)
    /// inside `CountdownStep` (`+0x0222_6040`).
    pub const COUNTDOWN_SUM_MS_RVA: usize = 0x0222_60D3;
    pub const COUNTDOWN_SUM_MS_BYTES: [u8; 5] = [0xC4, 0xE1, 0xFA, 0x2C, 0xC1];
    pub const COUNTDOWN_FRAME_MS_RVA: usize = 0x0222_60EA;
    pub const COUNTDOWN_FRAME_MS_BYTES: [u8; 5] = [0xC4, 0xE1, 0xFA, 0x2C, 0xD1];
    /// Console 30 fps wall-clock equivalent of the title's 100-frame save-memory wait.
    pub const SAVE_WAIT_FLOOR_MS: u64 = 3_300;
}

/// Callee RVA for `FN2-AUD.4` (`ReverbBlocksFree` `call rel32` target).
pub mod fn2_aud4 {
    pub const BLOCKS_CALLEE_RVA: usize = 0x0116_6050;
}

/// Verified retail `1.0.2.1` `.pdata` bounds and spin constants for `NS3-4.3`
/// (`47-clancy 032c9cd1` queue-put `[rsi+14h]` + `68-hyperport` `+0x4b8a` spinlock).
pub mod ns3_43 {
    pub const QUEUE_PUT_END_RVA: usize = 0x0024_26D8;
    pub const QUEUE_PUT_UNWIND_RVA: usize = 0x067A_0CD4;
    pub const SPIN_LOCK_END_RVA: usize = 0x0000_4C09;
    pub const SPIN_LOCK_UNWIND_RVA: usize = 0x067A_0D64;
    pub const SPIN_LOCK_FREE_VALUE: u64 = 0xFFFF_FFFF_0000_0000;
    pub const SPIN_LOCK_MAX_SPINS: u32 = 1024;
}

/// Data RVAs, call targets, and verified structure sizes for `FN2-CPU.1`
/// (`121-cointosser` `jobs.rs` retail `1.0.2.1` worker pool spin-look).
pub mod fn2_cpu1 {
    pub const JOB_POOLS_RVA: usize = 0x071B_FD00;
    pub const JOB_POOL_SIZE: usize = 0x40;
    pub const JOB_QUEUE_SIZE: usize = 0x6008;
    pub const JOB_POOL_ASKS_TARGET_RVA: usize = 0x04D9_D9F0;
    pub const JOB_POOL_SLEEPS_TARGET_RVA: usize = 0x0017_84D0;
    pub const JOB_POOL_WAKES_TARGET_RVA: usize = 0x0000_5930;
}

/// Data RVAs and verified structure offsets for `FN2-P0.7` retail `1.0.2.1` guards.
pub mod fn2_p07 {
    /// Visibility instance-list tables (47,500 records × 32 B, 5,500 batches × 16 B).
    pub const INSTANCE_LIST_RECORDS_RVA: usize = 0x0940_BFF0;
    pub const INSTANCE_LIST_NEXT_RVA: usize = 0x0957_F170;
    pub const INSTANCE_LIST_BATCHES_RVA: usize = 0x093F_6820;
    pub const INSTANCE_LIST_BATCHES_USED_RVA: usize = 0x0940_BFE0;
    pub const INSTANCE_LIST_SCAN_NEXT_AT: usize = 0x0002_8578;
    pub const INSTANCE_LIST_RECORD_STRIDE: usize = 32;
    pub const INSTANCE_LIST_BATCH_STRIDE: usize = 16;

    /// Script interpreter null-list read recovery (`+0x3DE39F1` -> `+0x3DE82F7`).
    pub const SCRIPT_LIST_READ_RVA: usize = 0x03DE_39F1;
    pub const SCRIPT_AFTER_LIST_RVA: usize = 0x03DE_82F7;

    /// Proactive `+0x31F50` loading-screen race guard (`apply_marked` `lea r8, [rip+disp]`).
    pub const LOADING_FRAME_HEAP_STATE_RVA: usize = 0x077A_E340;
    pub const LOADING_FRAME_HEAP_1_OFFSET: usize = 8;
    pub const LOADING_FRAME_DIRTY_WORDS_RVA: usize = 0x08FC_F880;
    pub const LOADING_FRAME_APPLY_MARKED_LEA_OFFSET: usize = 0x46;
    pub const LOADING_FRAME_MARKED_BIT: u32 = 8;
    pub const LOADING_FRAME_CONTEXT_AT: usize = 0x12A8;
    pub const LOADING_FRAME_INDEX_AT: usize = 0x1294;
    pub const LOADING_FRAME_FLAG_AT: usize = 0x1110;

    /// `WL3-A2`: 40-event and 16-lock wait-pool globals.
    pub const WAIT_POOL_BASE_RVA: usize = 0x09FE_5BC0;
    pub const WAIT_EVENT_POOL_COUNT: usize = 40;
    pub const WAIT_EVENT_STRIDE: usize = 8;
    pub const WAIT_LOCK_POOL_OFFSET: usize = 0x140;
    pub const WAIT_LOCK_POOL_COUNT: usize = 16;
    pub const WAIT_LOCK_STRIDE: usize = 32;
    pub const WAIT_EVENT_MASK_RVA: usize = 0x09FE_5F00;
    pub const WAIT_LOCK_MASK_RVA: usize = 0x09FE_5F08;

    /// `WL3-A3`: record-set struct offsets (`0x4DA_2E30`).
    pub const RECSET_BUF_OFF: usize = 0x08;
    pub const RECSET_COUNT_OFF: usize = 0x24;
    pub const RECSET_USED_OFF: usize = 0x26;
    pub const RECSET_CAP_OFF: usize = 0x28;
    pub const RECSET_FLAGS_OFF: usize = 0x2B;
    pub const RECSET_MAX_USED_SAFE: u32 = 0xFEFF;

    /// `WL3-A4`: six mod-car wheel/lamp record-list globals and shared offset pool.
    pub const MOD_CAR_SHARED_POOL_RVA: usize = 0x0AB8_3EC0;
    pub const MOD_CAR_LIST_GLOBALS_RVA: [usize; 6] = [
        0x0856_8268,
        0x07C8_09F8,
        0x09A6_31E8,
        0x093F_35D0,
        0x0856_8208,
        0x0856_8200,
    ];
}

/// Summary of how a prologue mask matched actual instruction bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrologueMatch {
    pub bytes_checked: usize,
    pub wildcards_matched: usize,
    pub tls_original_matched: usize,
    pub tls_direct_matched: usize,
    pub tls_thunk_matched: usize,
}

/// Errors produced by [`TitleDb`] construction or prologue verification.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TitleDbError {
    #[error("duplicate symbol id {id:?} (first {first}, second {second})")]
    DuplicateSymbolId {
        id: SymbolId,
        first: &'static str,
        second: &'static str,
    },
    #[error("duplicate RVA {rva:#x} (first {first}, second {second})")]
    DuplicateRva {
        rva: u32,
        first: &'static str,
        second: &'static str,
    },
    #[error("symbol `{0}` has an empty prologue mask and cannot be verified")]
    EmptyPrologue(&'static str),
    #[error("image base is null for symbol `{0}`")]
    NullBase(&'static str),
    #[error("address overflow computing base + rva for symbol `{0}`")]
    AddressOverflow(&'static str),
    #[error("actual slice too short for symbol `{name}`: need {needed} bytes, got {got}")]
    TooShort {
        name: &'static str,
        needed: usize,
        got: usize,
    },
    #[error("prologue mismatch for symbol `{name}` at +{offset:#x}: expected {expected}, got {actual:#04x}")]
    PrologueMismatch {
        name: &'static str,
        offset: usize,
        expected: &'static str,
        actual: u8,
    },
    #[error("invalid TLS load sequence for symbol `{name}` at +{offset:#x}")]
    TlsMismatch { name: &'static str, offset: usize },
}

/// Validated registry of symbols for a single title build.
#[derive(Debug)]
pub struct TitleDb {
    build: BuildId,
    entries: &'static [SymbolEntry],
    stats: TitleDbStats,
}

impl TitleDb {
    /// Builds a validated [`TitleDb`], rejecting duplicate `SymbolId` or `rva` entries.
    pub fn new(build: BuildId, entries: &'static [SymbolEntry]) -> Result<Self, TitleDbError> {
        for (i, lhs) in entries.iter().enumerate() {
            for rhs in &entries[i + 1..] {
                if lhs.id == rhs.id {
                    return Err(TitleDbError::DuplicateSymbolId {
                        id: lhs.id,
                        first: lhs.name,
                        second: rhs.name,
                    });
                }
                if lhs.rva == rhs.rva {
                    return Err(TitleDbError::DuplicateRva {
                        rva: lhs.rva,
                        first: lhs.name,
                        second: rhs.name,
                    });
                }
            }
        }
        Ok(Self {
            build,
            entries,
            stats: TitleDbStats::new(),
        })
    }

    /// Returns the singleton validated registry for retail `1.0.2.1`.
    pub fn retail_1_0_2_1() -> &'static Self {
        static DB: OnceLock<TitleDb> = OnceLock::new();
        DB.get_or_init(|| {
            Self::new(BuildId::RETAIL_1_0_2_1, RETAIL_1_0_2_1_SYMBOLS)
                .expect("built-in retail 1.0.2.1 TitleDb must have unique ids and RVAs")
        })
    }

    #[inline]
    pub const fn build(&self) -> BuildId {
        self.build
    }

    #[inline]
    pub const fn entries(&self) -> &'static [SymbolEntry] {
        self.entries
    }

    #[inline]
    pub const fn stats(&self) -> &TitleDbStats {
        &self.stats
    }

    /// Looks up a symbol entry by typed [`SymbolId`].
    #[inline]
    pub fn get(&self, id: SymbolId) -> Option<&'static SymbolEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// Returns the registered RVA for `id`, or `None` if absent from this registry.
    #[inline]
    pub fn rva(&self, id: SymbolId) -> Option<u32> {
        self.get(id).map(|e| e.rva)
    }

    /// Resolves `base + rva(id)` with checked arithmetic, returning `None` if
    /// `base == 0`, `id` is absent, or the sum overflows `usize`.
    #[inline]
    pub fn resolve(&self, base: usize, id: SymbolId) -> Option<usize> {
        if base == 0 {
            return None;
        }
        base.checked_add(self.rva(id)? as usize)
    }

    /// Looks up a symbol entry by exact RVA.
    #[inline]
    pub fn find_by_rva(&self, rva: u32) -> Option<&'static SymbolEntry> {
        self.entries.iter().find(|e| e.rva == rva)
    }

    /// Verifies `entry`'s prologue mask against the mapped module at `base`.
    ///
    /// Accepts exact bytes, [`PrologueByte::Wildcard`], and [`PrologueByte::TlsMovGs`]
    /// (tolerating original `gs:[0x58]`, `LARP_TLS_DIRECT` inline `TEB->TlsSlots`
    /// loads, and legacy `call rel32; nop4` TLS thunks).
    ///
    /// # Safety
    /// If `base != 0` and `entry.prologue_mask` is non-empty, `[base + entry.rva,
    /// base + entry.rva + entry.mask_byte_len())` must be mapped readable memory.
    pub unsafe fn verify_prologue(
        &self,
        base: usize,
        entry: &SymbolEntry,
    ) -> Result<PrologueMatch, TitleDbError> {
        if base == 0 {
            self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            return Err(TitleDbError::NullBase(entry.name));
        }
        if entry.prologue_mask.is_empty() {
            self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            return Err(TitleDbError::EmptyPrologue(entry.name));
        }
        let needed = entry.mask_byte_len();
        let addr = base
            .checked_add(entry.rva as usize)
            .ok_or_else(|| {
                self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
                TitleDbError::AddressOverflow(entry.name)
            })?;
        // SAFETY: caller guarantees mapped readable memory at `base + entry.rva`.
        let actual = unsafe { std::slice::from_raw_parts(addr as *const u8, needed) };
        let res = verify_prologue_bytes(entry.name, actual, entry.prologue_mask, None);
        match &res {
            Ok(_) => {
                self.stats.prologue_ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    /// Follows a 5-byte `jmp rel32` (`0xE9`) BOLT `.texthot` trampoline at `addr`
    /// when the jump target and its `needed` bytes lie within `[base, base + mapped_len)`.
    ///
    /// # Safety
    /// `[base, base + mapped_len)` must be mapped readable memory.
    pub unsafe fn follow_bolt_trampoline(
        base: usize,
        mapped_len: usize,
        addr: usize,
        needed: usize,
    ) -> Option<usize> {
        let img_end = base.checked_add(mapped_len)?;
        if addr < base || addr.checked_add(5)? > img_end {
            return None;
        }
        // SAFETY: `[addr, addr + 5)` lies inside `[base, base + mapped_len)`.
        let stub = unsafe { std::slice::from_raw_parts(addr as *const u8, 5) };
        if stub[0] != 0xE9 {
            return None;
        }
        let rel = i32::from_le_bytes([stub[1], stub[2], stub[3], stub[4]]);
        let dest = addr.checked_add(5)?.checked_add_signed(rel as isize)?;
        if dest < base || dest.checked_add(needed)? > img_end {
            return None;
        }
        Some(dest)
    }

    /// Like [`Self::verify_prologue`], but when a cached BOLT guest PE relocated a
    /// function to `.texthot` leaving a 5-byte `0xE9 rel32` stub at `entry.rva`,
    /// verifies the exact prologue bytes at the in-image trampoline destination.
    ///
    /// # Safety
    /// `[base, base + mapped_len)` must be mapped readable memory.
    pub unsafe fn verify_prologue_in_image(
        &self,
        base: usize,
        mapped_len: usize,
        entry: &SymbolEntry,
    ) -> Result<PrologueMatch, TitleDbError> {
        if base == 0 {
            self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            return Err(TitleDbError::NullBase(entry.name));
        }
        if entry.prologue_mask.is_empty() {
            self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            return Err(TitleDbError::EmptyPrologue(entry.name));
        }
        let needed = entry.mask_byte_len();
        let addr = base.checked_add(entry.rva as usize).ok_or_else(|| {
            self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            TitleDbError::AddressOverflow(entry.name)
        })?;
        // SAFETY: caller guarantees `[base, base + mapped_len)` is mapped readable memory
        // and `entry.rva + needed <= mapped_len`.
        let actual = unsafe { std::slice::from_raw_parts(addr as *const u8, needed) };
        let mut res = verify_prologue_bytes(entry.name, actual, entry.prologue_mask, None);
        if res.is_err()
            && entry.prologue_mask.first() != Some(&PrologueByte::Exact(0xE9))
            && let Some(dest) = unsafe { Self::follow_bolt_trampoline(base, mapped_len, addr, needed) }
        {
            // SAFETY: `follow_bolt_trampoline` bounds-checked `[dest, dest + needed)`.
            let relocated = unsafe { std::slice::from_raw_parts(dest as *const u8, needed) };
            let reloc_res = verify_prologue_bytes(entry.name, relocated, entry.prologue_mask, None);
            if reloc_res.is_ok() {
                res = reloc_res;
            }
        }
        match &res {
            Ok(_) => {
                self.stats.prologue_ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    /// Pure slice-based variant of [`Self::verify_prologue`] with optional exact
    /// `LARP_TLS_DIRECT` TEB slot offset constraint (e.g. `larp_loader::direct_tls_block_offset()`).
    pub fn verify_prologue_slice(
        &self,
        actual: &[u8],
        entry: &SymbolEntry,
        direct_tls_offset: Option<u32>,
    ) -> Result<PrologueMatch, TitleDbError> {
        let res = verify_prologue_bytes(entry.name, actual, entry.prologue_mask, direct_tls_offset);
        match &res {
            Ok(_) => {
                self.stats.prologue_ok.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.stats.prologue_fail.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }
}

/// Classifies a 9-byte TLS slot matching original `gs:[0x58]`, `LARP_TLS_DIRECT`
/// `gs:[TEB->TlsSlots]`, or legacy `call rel32; nop4`.
fn match_tls_slot(slot: &[u8], direct_tls_offset: Option<u32>) -> Option<TlsMatchKind> {
    if slot.len() != TLS_LOAD_INSN_LEN {
        return None;
    }
    // Legacy TLS thunk emitted by `larp-loader::tls::patch`: `call rel32; nop dword ptr [rax+0]`.
    if slot[0] == 0xE8 && slot[5..9] == [0x0F, 0x1F, 0x40, 0x00] {
        return Some(TlsMatchKind::Thunk);
    }
    // `mov r64, gs:[disp32]` (excluding `rsp` as destination, matching `tls.rs`).
    let rex = slot[1];
    let reg = usize::from((slot[3] >> 3) & 7) | if (rex & 4) != 0 { 8 } else { 0 };
    if slot[0] == 0x65
        && (rex == 0x48 || rex == 0x4C)
        && slot[2] == 0x8B
        && (slot[3] & 0xC7) == 0x04
        && slot[4] == 0x25
        && reg != 4
    {
        let disp = u32::from_le_bytes([slot[5], slot[6], slot[7], slot[8]]);
        if disp == TEB_TLS_ARRAY_OFFSET {
            return Some(TlsMatchKind::Original);
        }
        let in_teb_slots = disp >= TEB_TLS_SLOTS_BEGIN && disp < TEB_TLS_SLOTS_END && (disp % 8) == 0;
        let matches_expected = direct_tls_offset.is_none_or(|want| want == disp);
        if in_teb_slots && matches_expected {
            return Some(TlsMatchKind::Direct);
        }
    }
    None
}

enum TlsMatchKind {
    Original,
    Direct,
    Thunk,
}

/// Validates `actual` against `mask` without dereferencing raw pointers.
pub fn verify_prologue_bytes(
    name: &'static str,
    actual: &[u8],
    mask: &[PrologueByte],
    direct_tls_offset: Option<u32>,
) -> Result<PrologueMatch, TitleDbError> {
    if mask.is_empty() {
        return Err(TitleDbError::EmptyPrologue(name));
    }
    let needed = mask_byte_len(mask);
    if actual.len() < needed {
        return Err(TitleDbError::TooShort {
            name,
            needed,
            got: actual.len(),
        });
    }
    let mut out = PrologueMatch::default();
    let mut offset = 0usize;
    for &item in mask {
        match item {
            PrologueByte::Exact(want) => {
                let got = actual[offset];
                if got != want {
                    return Err(TitleDbError::PrologueMismatch {
                        name,
                        offset,
                        expected: "exact byte",
                        actual: got,
                    });
                }
                offset += 1;
            }
            PrologueByte::Wildcard => {
                out.wildcards_matched += 1;
                offset += 1;
            }
            PrologueByte::TlsMovGs => {
                let slot = &actual[offset..offset + TLS_LOAD_INSN_LEN];
                match match_tls_slot(slot, direct_tls_offset) {
                    Some(TlsMatchKind::Original) => out.tls_original_matched += 1,
                    Some(TlsMatchKind::Direct) => out.tls_direct_matched += 1,
                    Some(TlsMatchKind::Thunk) => out.tls_thunk_matched += 1,
                    None => return Err(TitleDbError::TlsMismatch { name, offset }),
                }
                offset += TLS_LOAD_INSN_LEN;
            }
        }
    }
    out.bytes_checked = offset;
    Ok(out)
}

/// Runtime operating mode for an unwind-safe 8-byte atomic relay hook.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookMode {
    /// Original title implementation executes directly.
    Off = 0,
    /// Replacement implementation executes directly.
    Replace = 1,
    /// Lightweight probe counts invocations and callers before jumping to original.
    Probe = 2,
    /// Executes original and replacement side-by-side, counting mismatches while
    /// returning the original output safely.
    VerifyShadow = 3,
}

impl HookMode {
    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Off),
            1 => Some(Self::Replace),
            2 => Some(Self::Probe),
            3 => Some(Self::VerifyShadow),
            _ => None,
        }
    }
}

/// Atomic Stage 0 telemetry counters for [`TitleDb`].
#[derive(Debug, Default)]
pub struct TitleDbStats {
    pub prologue_ok: AtomicU64,
    pub prologue_fail: AtomicU64,
}

/// Copyable snapshot of [`TitleDbStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TitleDbStatsSnapshot {
    pub prologue_ok: u64,
    pub prologue_fail: u64,
}

impl TitleDbStats {
    pub const fn new() -> Self {
        Self {
            prologue_ok: AtomicU64::new(0),
            prologue_fail: AtomicU64::new(0),
        }
    }

    pub fn snapshot(&self) -> TitleDbStatsSnapshot {
        TitleDbStatsSnapshot {
            prologue_ok: self.prologue_ok.load(Ordering::Relaxed),
            prologue_fail: self.prologue_fail.load(Ordering::Relaxed),
        }
    }

    /// Emits a Stage 0 telemetry snapshot log line (`target: "larp_titledb::stats"`).
    pub fn log_snapshot(&self, context: &str) -> TitleDbStatsSnapshot {
        let s = self.snapshot();
        tracing::info!(
            target: "larp_titledb::stats",
            context,
            prologue_ok = s.prologue_ok,
            prologue_fail = s.prologue_fail,
            "titledb stage0 snapshot"
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retail_db_has_unique_ids_and_rvas_and_known_entries() {
        let db = TitleDb::retail_1_0_2_1();
        assert!(db.build().matches_hex(RETAIL_1_0_2_1_BLAKE3));
        assert!(db.build().matches_hex(&RETAIL_1_0_2_1_BLAKE3.to_uppercase()));
        assert!(!db.build().matches_hex("deadbeef"));

        assert_eq!(db.get(SymbolId::XmemSmallTex).unwrap().rva, 0x0193_E220);
        assert_eq!(db.get(SymbolId::P78RtVis).unwrap().rva, 0x0326_1FD0);
        assert_eq!(db.get(SymbolId::P78CallSite).unwrap().rva, 0x016E_FAB6);
        assert_eq!(db.get(SymbolId::RecorderCapMask).unwrap().rva, 0x0247_51D0);
        assert_eq!(db.get(SymbolId::GbufCreateResource).unwrap().rva, 0x0006_DC20);
        assert_eq!(db.get(SymbolId::GbufRingLockWrite).unwrap().rva, 0x0512_1550);
        assert_eq!(db.get(SymbolId::TexLock).unwrap().rva, 0x0512_1690);
        assert_eq!(db.get(SymbolId::TexUnlock).unwrap().rva, 0x04E8_ABE0);
        assert_eq!(db.get(SymbolId::LetterboxBlend).unwrap().rva, 0x098C_16CC);
        assert_eq!(db.get(SymbolId::CullAreaFar).unwrap().rva, 0x055C_A220);
        assert_eq!(db.get(SymbolId::LodScaleInit).unwrap().rva, 0x01DF_5040);

        assert_eq!(db.find_by_rva(0x0247_51D0).unwrap().id, SymbolId::RecorderCapMask);
        assert!(db.find_by_rva(0x0247_51CE).is_none(), "off-by-2 RVA must not resolve");
    }

    #[test]
    fn rejects_duplicate_rva_and_duplicate_symbol_id() {
        const DUP_RVA: &[SymbolEntry] = &[
            SymbolEntry {
                id: SymbolId::TexLock,
                name: "a",
                rva: 0x1000,
                prologue_mask: exact_bytes![0x90],
                subsystem: Subsystem::Memory,
            },
            SymbolEntry {
                id: SymbolId::TexUnlock,
                name: "b",
                rva: 0x1000,
                prologue_mask: exact_bytes![0x90],
                subsystem: Subsystem::Memory,
            },
        ];
        assert!(matches!(
            TitleDb::new(BuildId::RETAIL_1_0_2_1, DUP_RVA),
            Err(TitleDbError::DuplicateRva { rva: 0x1000, .. })
        ));

        const DUP_ID: &[SymbolEntry] = &[
            SymbolEntry {
                id: SymbolId::TexLock,
                name: "a",
                rva: 0x1000,
                prologue_mask: exact_bytes![0x90],
                subsystem: Subsystem::Memory,
            },
            SymbolEntry {
                id: SymbolId::TexLock,
                name: "b",
                rva: 0x2000,
                prologue_mask: exact_bytes![0x90],
                subsystem: Subsystem::Memory,
            },
        ];
        assert!(matches!(
            TitleDb::new(BuildId::RETAIL_1_0_2_1, DUP_ID),
            Err(TitleDbError::DuplicateSymbolId { id: SymbolId::TexLock, .. })
        ));
    }

    #[test]
    fn verify_prologue_exact_wildcard_and_tls_tolerance() {
        let db = TitleDb::retail_1_0_2_1();
        let entry = db.get(SymbolId::GbufCreateResource).unwrap();
        let ok_bytes = [0x41u8, 0x57, 0x41, 0x56, 0x56, 0xCC];
        let matched = unsafe { db.verify_prologue(ok_bytes.as_ptr() as usize - entry.rva as usize, entry) }
            .expect("exact prologue match");
        assert_eq!(matched.bytes_checked, 5);
        assert_eq!(matched.wildcards_matched, 0);

        let bad_bytes = [0x41u8, 0x57, 0x41, 0x56, 0x57];
        assert!(matches!(
            db.verify_prologue_slice(&bad_bytes, entry, None),
            Err(TitleDbError::PrologueMismatch { offset: 4, .. })
        ));

        // Empty prologue mask fails closed rather than passing vacuously.
        const EMPTY_ENTRY: SymbolEntry = SymbolEntry {
            id: SymbolId::XmemSmallTex,
            name: "synthetic_empty",
            rva: 0x1000,
            prologue_mask: &[],
            subsystem: Subsystem::Memory,
        };
        assert!(!EMPTY_ENTRY.has_verified_prologue());
        assert!(matches!(
            db.verify_prologue_slice(&ok_bytes, &EMPTY_ENTRY, None),
            Err(TitleDbError::EmptyPrologue("synthetic_empty"))
        ));

        // Wildcard + TLS tolerance (original gs:[0x58], LARP_TLS_DIRECT gs:[0x1490], legacy thunk).
        const MASK: &[PrologueByte] = &[
            PrologueByte::Exact(0x56),
            PrologueByte::Wildcard,
            PrologueByte::TlsMovGs,
            PrologueByte::Exact(0xC3),
        ];
        let orig_tls = [0x56, 0xAA, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00, 0xC3];
        let m1 = verify_prologue_bytes("tls_orig", &orig_tls, MASK, None).unwrap();
        assert_eq!((m1.bytes_checked, m1.wildcards_matched, m1.tls_original_matched), (12, 1, 1));

        let direct_tls = [0x56, 0xBB, 0x65, 0x4C, 0x8B, 0x24, 0x25, 0x90, 0x14, 0x00, 0x00, 0xC3];
        let m2 = verify_prologue_bytes("tls_direct", &direct_tls, MASK, Some(0x1490)).unwrap();
        assert_eq!(m2.tls_direct_matched, 1);
        assert!(matches!(
            verify_prologue_bytes("tls_direct_wrong_slot", &direct_tls, MASK, Some(0x14A0)),
            Err(TitleDbError::TlsMismatch { offset: 2, .. })
        ));

        let thunk_tls = [0x56, 0xCC, 0xE8, 0x12, 0x34, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00, 0xC3];
        let m3 = verify_prologue_bytes("tls_thunk", &thunk_tls, MASK, None).unwrap();
        assert_eq!(m3.tls_thunk_matched, 1);

        let bad_tls = [0x56, 0xCC, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x20, 0x00, 0x00, 0xC3];
        assert!(matches!(
            verify_prologue_bytes("tls_bad", &bad_tls, MASK, None),
            Err(TitleDbError::TlsMismatch { offset: 2, .. })
        ));
    }

    #[test]
    fn fn2_gfx3_table_fill_and_grc_flush_symbols_and_prologues() {
        let db = TitleDb::retail_1_0_2_1();

        let tf_gfx = db.get(SymbolId::TableFillGfx).unwrap();
        let tf_cmp = db.get(SymbolId::TableFillCompute).unwrap();
        let draw_state = db.get(SymbolId::GrcFlushDrawState).unwrap();
        let draw_bind = db.get(SymbolId::GrcFlushDrawBindings).unwrap();
        let cmp_wide = db.get(SymbolId::GrcFlushComputeWide).unwrap();
        let cmp_narrow = db.get(SymbolId::GrcFlushComputeNarrow).unwrap();

        assert_eq!(tf_gfx.rva, 0x04D9_EFD0);
        assert_eq!(tf_cmp.rva, 0x04EE_C8E0);
        assert_eq!(draw_state.rva, 0x0003_2520);
        assert_eq!(draw_bind.rva, 0x0003_2130);
        assert_eq!(cmp_wide.rva, 0x0248_C2A0);
        assert_eq!(cmp_narrow.rva, 0x0248_C6B0);

        for entry in [tf_gfx, tf_cmp, draw_state, draw_bind, cmp_wide, cmp_narrow] {
            assert_eq!(entry.subsystem, Subsystem::Graphics);
            assert_eq!(db.find_by_rva(entry.rva).unwrap().id, entry.id);
        }

        // `GrcFlushDrawState` retail 1.0.2.1 24-byte prologue (`push r15..rbx; sub rsp, 0x318; mov r14, [rcx+0x27c8]`).
        assert!(draw_state.has_verified_prologue());
        let state_bytes = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0x18, 0x03, 0x00, 0x00, 0x4C, 0x8B, 0xB1, 0xC8, 0x27,
        ];
        assert_eq!(db.verify_prologue_slice(&state_bytes, draw_state, None).unwrap().bytes_checked, 24);
        assert!(matches!(
            db.verify_prologue_slice(&[0x41; 24], draw_state, None),
            Err(TitleDbError::PrologueMismatch { name: "grc_flush_draw_state", offset: 1, .. })
        ));

        // Captured prologues verify exact bytes and reject mutations.
        let tf_bytes = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
        assert_eq!(db.verify_prologue_slice(&tf_bytes, tf_gfx, None).unwrap().bytes_checked, 8);
        assert_eq!(db.verify_prologue_slice(&tf_bytes, tf_cmp, None).unwrap().bytes_checked, 8);

        let bind_bytes = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xA9, 0x28, 0x23, 0x01, 0x00, 0x48,
        ];
        assert_eq!(db.verify_prologue_slice(&bind_bytes, draw_bind, None).unwrap().bytes_checked, 24);
        assert!(matches!(
            db.verify_prologue_slice(&bind_bytes, cmp_wide, None),
            Err(TitleDbError::PrologueMismatch { name: "grc_flush_compute_wide", offset: 18, .. })
        ));

        let wide_bytes = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xB9, 0xC8, 0x27, 0x01, 0x00, 0x48,
        ];
        assert_eq!(db.verify_prologue_slice(&wide_bytes, cmp_wide, None).unwrap().bytes_checked, 24);

        let narrow_bytes = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x83, 0xEC, 0x38, 0x48, 0x8B, 0xB9, 0x48, 0x23, 0x01, 0x00, 0x48,
        ];
        assert_eq!(db.verify_prologue_slice(&narrow_bytes, cmp_narrow, None).unwrap().bytes_checked, 24);
    }

    #[test]
    fn fn2_p07_symbols_and_constants_registered_uniquely() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32)] = &[
            (SymbolId::InstanceListAdd, 0x025E_6310),
            (SymbolId::InstanceListAddBatch, 0x04F2_AAD0),
            (SymbolId::ScriptListRead, 0x03DE_39F1),
            (SymbolId::ScriptAfterList, 0x03DE_82F7),
            (SymbolId::LoadingFrameUpdate, 0x04FD_1C39),
            (SymbolId::LoadingFrameApplyMarked, 0x04E3_0830),
            (SymbolId::WaitEventTake, 0x055D_43A0),
            (SymbolId::WaitEventGive, 0x0503_0CD0),
            (SymbolId::WaitLockTake, 0x00AD_5DB0),
            (SymbolId::WaitLockGive, 0x0044_8320),
            (SymbolId::RecordSetReserve, 0x04DA_2E30),
            (SymbolId::ModCarRecordList0, 0x00ED_1640),
            (SymbolId::ModCarRecordList1, 0x02E0_ED80),
            (SymbolId::ModCarRecordList2, 0x032D_3770),
            (SymbolId::ModCarRecordList3, 0x032D_3B00),
            (SymbolId::ModCarRecordList4, 0x032D_8650),
            (SymbolId::ModCarRecordList5, 0x032D_8910),
        ];
        for &(id, rva) in expected {
            let entry = db.get(id).expect("symbol present");
            assert_eq!(entry.rva, rva);
            assert!(entry.has_verified_prologue(), "{id:?} must carry verified prologue bytes");
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
        }
        assert_eq!(
            (fn2_p07::INSTANCE_LIST_NEXT_RVA - fn2_p07::INSTANCE_LIST_RECORDS_RVA)
                / fn2_p07::INSTANCE_LIST_RECORD_STRIDE,
            47_500
        );
        assert_eq!(
            (fn2_p07::INSTANCE_LIST_BATCHES_USED_RVA - fn2_p07::INSTANCE_LIST_BATCHES_RVA)
                / fn2_p07::INSTANCE_LIST_BATCH_STRIDE,
            5_500
        );
    }

    #[test]
    fn fn2_gfx1_baphomet_symbols_and_prologues_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let split = db.get(SymbolId::ListSplits).expect("ListSplits registered");
        let label = db.get(SymbolId::LabelWord).expect("LabelWord registered");
        assert_eq!(split.rva, 0x0504_03A0);
        assert_eq!(label.rva, 0x04ED_4670);
        assert_eq!(split.subsystem, Subsystem::Graphics);
        assert_eq!(label.subsystem, Subsystem::Graphics);
        assert_eq!(db.find_by_rva(0x0504_03A0).unwrap().id, SymbolId::ListSplits);
        assert_eq!(db.find_by_rva(0x04ED_4670).unwrap().id, SymbolId::LabelWord);

        let split_bytes = [
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x41, 0x08, 0x48, 0x89, 0xCE, 0x39, 0xD0,
            0x0F, 0x94,
        ];
        let label_bytes = [
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x79, 0x48, 0x89, 0xD6, 0x48, 0x85,
            0xFF, 0x74,
        ];
        assert_eq!(db.verify_prologue_slice(&split_bytes, split, None).unwrap().bytes_checked, 16);
        assert_eq!(db.verify_prologue_slice(&label_bytes, label, None).unwrap().bytes_checked, 16);
        assert!(matches!(
            db.verify_prologue_slice(&label_bytes, split, None),
            Err(TitleDbError::PrologueMismatch { name: "list_splits", offset: 6, .. })
        ));

        // NS3-3.1 aliases map uniquely onto the existing retail 1.0.2.1 entries (zero dup RVAs).
        assert_eq!(SymbolId::BAPHOMET_ROTATE, SymbolId::ListSplits);
        assert_eq!(SymbolId::BAPHOMET_PROGRESS, SymbolId::LabelWord);
        assert_eq!(
            &split_bytes[..12],
            &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x41, 0x08, 0x48, 0x89, 0xCE]
        );
        assert_eq!(
            &label_bytes[..12],
            &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x8B, 0x79, 0x48, 0x89, 0xD6]
        );
    }

    #[test]
    fn fn2_cpu1_job_pool_symbols_and_prologues_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let cases: &[(SymbolId, u32, [u8; 5], usize)] = &[
            (
                SymbolId::JobPoolAsks,
                0x0221_C25C,
                [0xE8, 0x8F, 0x17, 0xB8, 0x02],
                fn2_cpu1::JOB_POOL_ASKS_TARGET_RVA,
            ),
            (
                SymbolId::JobPoolSleeps,
                0x0221_C3BD,
                [0xE8, 0x0E, 0xC1, 0xF5, 0xFD],
                fn2_cpu1::JOB_POOL_SLEEPS_TARGET_RVA,
            ),
            (
                SymbolId::JobPoolWakes,
                0x04DA_42B1,
                [0xE8, 0x7A, 0x16, 0x26, 0xFB],
                fn2_cpu1::JOB_POOL_WAKES_TARGET_RVA,
            ),
        ];
        for &(id, rva, bytes, target) in cases {
            let entry = db.get(id).expect("job pool symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(entry.subsystem, Subsystem::Scheduler);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert_eq!(
                db.verify_prologue_slice(&bytes, entry, None).unwrap().bytes_checked,
                5
            );
            let disp = i32::from_le_bytes(bytes[1..].try_into().unwrap());
            assert_eq!((rva as usize + 5).wrapping_add_signed(disp as isize), target);
        }
        assert_eq!(fn2_cpu1::JOB_POOLS_RVA, 0x071B_FD00);
        assert_eq!(fn2_cpu1::JOB_POOL_SIZE, 0x40);
        assert_eq!(fn2_cpu1::JOB_QUEUE_SIZE, 0x6008);
    }

    #[test]
    fn ns3_1_1_xmem_helper_and_low_probes_symbols_verified() {
        let db = TitleDb::retail_1_0_2_1();

        let helper = db
            .get(SymbolId::XmemSmallTexHelper)
            .expect("XmemSmallTexHelper registered");
        assert_eq!(helper.rva, 0x04FB_0460);
        assert_eq!(helper.subsystem, Subsystem::Memory);
        assert_eq!(
            db.find_by_rva(0x04FB_0460).unwrap().id,
            SymbolId::XmemSmallTexHelper
        );
        let helper_bytes = [
            0x56, 0x48, 0x83, 0xEC, 0x40, 0xF6, 0x41, 0x44, 0x40, 0x48, 0x89, 0xCE,
        ];
        assert_eq!(
            db.verify_prologue_slice(&helper_bytes, helper, None)
                .unwrap()
                .bytes_checked,
            12
        );
        let mut helper_bad = helper_bytes;
        helper_bad[5] = 0x90;
        assert!(matches!(
            db.verify_prologue_slice(&helper_bad, helper, None),
            Err(TitleDbError::PrologueMismatch {
                name: "xmem_small_tex_helper",
                offset: 5,
                ..
            })
        ));

        let low_probes = db.get(SymbolId::LowProbes).expect("LowProbes registered");
        assert_eq!(low_probes.rva, 0x06B4_D760);
        assert_eq!(low_probes.subsystem, Subsystem::RayTracing);
        assert_eq!(db.find_by_rva(0x06B4_D760).unwrap().id, SymbolId::LowProbes);
        let low_probes_bytes = [
            0x20, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F, 0x00, 0x00,
            0x00, 0x40,
        ];
        assert_eq!(
            db.verify_prologue_slice(&low_probes_bytes, low_probes, None)
                .unwrap()
                .bytes_checked,
            16
        );
        let mut low_probes_bad = low_probes_bytes;
        low_probes_bad[4] = 0x04;
        assert!(matches!(
            db.verify_prologue_slice(&low_probes_bad, low_probes, None),
            Err(TitleDbError::PrologueMismatch {
                name: "low_probes",
                offset: 4,
                ..
            })
        ));
    }

    #[test]
    fn ns3_43_queue_put_and_spinlock_symbols_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let qp_entry = db.get(SymbolId::RageQueuePutEntry).unwrap();
        let qp_full = db.get(SymbolId::RageQueuePutFullTest).unwrap();
        let qp_wait = db.get(SymbolId::RageQueuePutWait).unwrap();
        let qp_epil = db.get(SymbolId::RageQueuePutEpilogue).unwrap();
        let sl_entry = db.get(SymbolId::RageSpinLockEntry).unwrap();
        let sl_loop = db.get(SymbolId::RageSpinLockLoop).unwrap();
        let sl_slow = db.get(SymbolId::RageSpinLockSlow).unwrap();
        let sl_acq = db.get(SymbolId::RageSpinLockAcquired).unwrap();
        let pause = db.get(SymbolId::RagePauseLeaf).unwrap();

        for entry in [
            qp_entry, qp_full, qp_wait, qp_epil, sl_entry, sl_loop, sl_slow, sl_acq, pause,
        ] {
            assert_eq!(entry.subsystem, Subsystem::Scheduler);
            assert!(entry.has_verified_prologue());
            assert_eq!(db.find_by_rva(entry.rva).unwrap().id, entry.id);
        }

        // Contiguous queue-put tail layout inside `.pdata` `[0x2425d0..0x2426d8]`.
        assert_eq!(qp_entry.rva, 0x0024_25D0);
        assert_eq!(qp_full.rva + qp_full.mask_byte_len() as u32, qp_wait.rva);
        assert_eq!(qp_wait.rva + qp_wait.mask_byte_len() as u32, qp_epil.rva);
        assert_eq!(
            qp_epil.rva + qp_epil.mask_byte_len() as u32,
            ns3_43::QUEUE_PUT_END_RVA as u32
        );
        let qp_wait_bytes = [0x89u8, 0xF8, 0x66, 0xF0, 0x0F, 0xB1, 0x56, 0x14, 0x75, 0xF6];
        assert_eq!(
            db.verify_prologue_slice(&qp_wait_bytes, qp_wait, None)
                .unwrap()
                .bytes_checked,
            10
        );
        // `jne rel8` at +8 loops back to `qp_wait.rva`.
        assert_eq!(
            (qp_wait.rva as isize + 10) + (qp_wait_bytes[9] as i8 as isize),
            qp_wait.rva as isize
        );
        let mut qp_wait_bad = qp_wait_bytes;
        qp_wait_bad[7] = 0x18;
        assert!(matches!(
            db.verify_prologue_slice(&qp_wait_bad, qp_wait, None),
            Err(TitleDbError::PrologueMismatch {
                name: "rage_queue_put_wait",
                offset: 7,
                ..
            })
        ));

        // Spinlock entry tolerates both original `gs:[0x58]` and `LARP_TLS_DIRECT` inline loads.
        let mut sl_entry_orig = [
            0x41u8, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x8B, 0x69,
            0x1C, 0x48, 0x8B, 0x19, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00,
        ];
        let m_orig = db
            .verify_prologue_slice(&sl_entry_orig, sl_entry, None)
            .unwrap();
        assert_eq!((m_orig.bytes_checked, m_orig.tls_original_matched), (27, 1));
        sl_entry_orig[23..27].copy_from_slice(&0x1490u32.to_le_bytes());
        let m_direct = db
            .verify_prologue_slice(&sl_entry_orig, sl_entry, Some(0x1490))
            .unwrap();
        assert_eq!((m_direct.bytes_checked, m_direct.tls_direct_matched), (27, 1));

        // Spinlock loop branches match `RageSpinLockSlow`, `RageSpinLockAcquired`, and `RagePauseLeaf`.
        let sl_loop_bytes = [
            0x85u8, 0xED, 0x74, 0x1D, 0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            0x4C, 0x89, 0xF0, 0xF0, 0x4C, 0x0F, 0xB1, 0x3E, 0x74, 0x3D, 0xE8, 0x79, 0x6A, 0xF4,
            0x04, 0xFF, 0xCD, 0x75, 0xED,
        ];
        assert_eq!(
            db.verify_prologue_slice(&sl_loop_bytes, sl_loop, None)
                .unwrap()
                .bytes_checked,
            33
        );
        assert_eq!(
            sl_loop.rva as usize + 4 + sl_loop_bytes[3] as usize,
            sl_slow.rva as usize
        );
        assert_eq!(
            sl_loop.rva as usize + 24 + sl_loop_bytes[23] as usize,
            sl_acq.rva as usize
        );
        let pause_disp = i32::from_le_bytes(sl_loop_bytes[25..29].try_into().unwrap());
        assert_eq!(
            (sl_loop.rva as usize + 29).wrapping_add_signed(pause_disp as isize),
            pause.rva as usize
        );
        assert!(sl_acq.rva < ns3_43::SPIN_LOCK_END_RVA as u32);
    }

    #[test]
    fn ns3_44_symbols_and_resolve_helpers_verified() {
        let db = TitleDb::retail_1_0_2_1();
        assert_eq!(db.resolve(0, SymbolId::P78CallSite), None);
        assert_eq!(db.resolve(usize::MAX, SymbolId::P78CallSite), None);
        assert_eq!(
            db.resolve(0x1000_0000, SymbolId::P78CallSite),
            Some(0x1000_0000 + 0x016E_FAB6)
        );
        assert_eq!(db.rva(SymbolId::ReverbBlocksFree), Some(0x0116_5F8F));
        assert_eq!(fn2_aud4::BLOCKS_CALLEE_RVA, 0x0116_6050);

        let expected: &[(SymbolId, u32)] = &[
            (SymbolId::HudSettingsGet, 0x0504_C1B0),
            (SymbolId::HudRecreateUiCompare, 0x0248_D829),
            (SymbolId::HudLegacyUiFlag, 0x0A94_38F4),
            (SymbolId::RageDiv4FormatCheck, 0x04D9_F28E),
            (SymbolId::RageDiv4PreWindow, 0x04D9_F2DA),
            (SymbolId::RageDiv4PostWindow, 0x04D9_F2FB),
            (SymbolId::RageDiv4Helper, 0x04D9_F3C0),
            (SymbolId::RageDiv4FmtStrideEntry, 0x061E_D650),
            (SymbolId::RageTanfThunk, 0x05F4_0840),
            (SymbolId::ZeroCtxClzero, 0x04E8_AA10),
            (SymbolId::P78SwissCurIdx, 0x0840_D8A8),
            (SymbolId::P78Items634c, 0x0840_634C),
            (SymbolId::P78Items635c, 0x0840_635C),
            (SymbolId::P78ScratchExt17244, 0x0841_7244),
            (SymbolId::RecguardPusher, 0x04E4_E010),
            (SymbolId::RecguardKill, 0x04E4_E790),
            (SymbolId::RecguardCompact, 0x0529_6600),
        ];
        for &(id, rva) in expected {
            let entry = db.get(id).expect("NS3-4.4 symbol registered");
            assert_eq!(db.rva(id), Some(rva));
            assert_eq!(db.resolve(0x2000_0000, id), Some(0x2000_0000 + rva as usize));
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }
    }

    #[test]
    fn ns3_14_pool_give_back_symbols_and_layout_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32)] = &[
            (SymbolId::PoolGiveBack, 0x000B_44B0),
            (SymbolId::PoolGiveBackLists, 0x08F2_3D30),
            (SymbolId::PoolGiveBackTurn, 0x08FC_0170),
            (SymbolId::PoolGiveBackListed, 0x08FC_0174),
        ];
        for &(id, rva) in expected {
            let entry = db.get(id).expect("NS3-1.4 symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(entry.subsystem, Subsystem::Memory);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }

        let give_back = db.get(SymbolId::PoolGiveBack).unwrap();
        assert_eq!(give_back.mask_byte_len(), ns3_14::GIVE_BACK_LEN);
        let code: [u8; 51] = [
            0xB8, 0x01, 0x00, 0x00, 0x00, 0x4C, 0x8D, 0x0D, 0x74, 0xF8, 0xE6, 0x08, 0x0F, 0xB6,
            0xC9, 0xC1, 0xE2, 0x08, 0xF0, 0x0F, 0xC1, 0x05, 0xAA, 0xBC, 0xF0, 0x08, 0x09, 0xCA,
            0x44, 0x8B, 0x05, 0x9D, 0xBC, 0xF0, 0x08, 0x4D, 0x69, 0xC0, 0x08, 0x71, 0x02, 0x00,
            0x4D, 0x01, 0xC1, 0x41, 0x89, 0x54, 0x81, 0x08, 0xC3,
        ];
        assert_eq!(
            db.verify_prologue_slice(&code, give_back, None)
                .unwrap()
                .bytes_checked,
            51
        );
        let mut mutated = code;
        mutated[50] = 0x90;
        assert!(matches!(
            db.verify_prologue_slice(&mutated, give_back, None),
            Err(TitleDbError::PrologueMismatch {
                name: "pool_give_back",
                offset: 50,
                ..
            })
        ));

        // Verify the three RIP-relative displacements inside `+0xB44B0` decode to the BSS symbols.
        let rva = give_back.rva as i64;
        let lists_disp = i32::from_le_bytes(code[8..12].try_into().unwrap()) as i64;
        let listed_disp = i32::from_le_bytes(code[22..26].try_into().unwrap()) as i64;
        let turn_disp = i32::from_le_bytes(code[31..35].try_into().unwrap()) as i64;
        assert_eq!((rva + 12 + lists_disp) as u32, db.rva(SymbolId::PoolGiveBackLists).unwrap());
        assert_eq!((rva + 26 + listed_disp) as u32, db.rva(SymbolId::PoolGiveBackListed).unwrap());
        assert_eq!((rva + 35 + turn_disp) as u32, db.rva(SymbolId::PoolGiveBackTurn).unwrap());

        assert_eq!(
            ns3_14::GIVE_BACK_RING_STEP,
            ns3_14::GIVE_BACK_RING_FIRST + 4 * ns3_14::GIVE_BACK_RING_CAP as usize
        );
        assert!(ns3_14::GIVE_BACK_RING_CAP < u32::from(u16::MAX));
        assert!(ns3_14::GIVE_BACK_RING_CAP < 0x1_FFFF);
    }

    #[test]
    fn ns3_15_entry_type_record_queue_and_pager_watch_registered() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32)] = &[
            (SymbolId::EntryTypeRead, 0x0056_EDAB),
            (SymbolId::EntryTypeResume, 0x0056_EDAE),
            (SymbolId::EntryTypeRegisters, 0x0258_E252),
            (SymbolId::EntryTypeWalk0, 0x01DE_F358),
            (SymbolId::EntryTypeWalk1, 0x01DE_F3D3),
            (SymbolId::EntryTypeReader0, 0x0258_FC01),
            (SymbolId::EntryTypeReader1, 0x0056_ECF2),
            (SymbolId::EntryTypeReader2, 0x0056_ED49),
            (SymbolId::EntryTypeReader3, 0x0056_F212),
            (SymbolId::EntryTypeReader4, 0x0056_F234),
            (SymbolId::EntryTypeReader5, 0x028C_D645),
            (SymbolId::RecordQueueCount, 0x09C3_BE50),
            (SymbolId::RecordQueueLock, 0x04E9_B640),
            (SymbolId::RecordQueuePut0, 0x043C_3C77),
            (SymbolId::RecordQueuePut1, 0x043C_3B41),
            (SymbolId::PagerWatch, 0x0745_5E68),
        ];
        for &(id, rva) in expected {
            let entry = db.get(id).expect("NS3-1.5 symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }
        let read = db.get(SymbolId::EntryTypeRead).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&ns3_15::ENTRY_TYPE_READ_BYTES, read, None)
                .unwrap()
                .bytes_checked,
            ns3_15::ENTRY_TYPE_READ_BYTES.len()
        );
        assert_eq!(ns3_15::RECORD_QUEUE_CAP, 128);
        assert_eq!(ns3_15::RECORD_QUEUE_MAX_WAIT_MS, 10_000);
        // Verify both 5-byte `call rel32` put-site masks decode cleanly to `RecordQueueLock`.
        for (id, expected_bytes) in [
            (SymbolId::RecordQueuePut0, [0xE8u8, 0xC4, 0x79, 0xAD, 0x00]),
            (SymbolId::RecordQueuePut1, [0xE8u8, 0xFA, 0x7A, 0xAD, 0x00]),
        ] {
            let entry = db.get(id).unwrap();
            assert_eq!(
                db.verify_prologue_slice(&expected_bytes, entry, None)
                    .unwrap()
                    .bytes_checked,
                5
            );
            let disp = i32::from_le_bytes(expected_bytes[1..5].try_into().unwrap());
            assert_eq!(
                (entry.rva as usize + 5).wrapping_add_signed(disp as isize),
                0x04E9_B640
            );
        }
    }

    #[test]
    fn w82_effects_shadow_and_arena4_symbols_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32, Subsystem)] = &[
            (SymbolId::EffectsDarkEdges, 0x025F_2A60, Subsystem::Graphics),
            (SymbolId::EffectsVignette, 0x0067_E110, Subsystem::Graphics),
            (SymbolId::EffectsHeatHaze, 0x00AA_1290, Subsystem::Graphics),
            (SymbolId::EffectsDofObject, 0x09E2_4E70, Subsystem::Graphics),
            (SymbolId::EffectsAimVignette, 0x0049_6AAF, Subsystem::Graphics),
            (SymbolId::EffectsFastVignette, 0x0049_6B47, Subsystem::Graphics),
            (SymbolId::ShadowByDrawingRange, 0x0106_534F, Subsystem::Graphics),
            (SymbolId::ShadowByDrawingSwitch, 0x00CB_FE81, Subsystem::Graphics),
            (SymbolId::Arena4Range0, 0x0618_6278, Subsystem::Memory),
            (SymbolId::Arena4Range1, 0x0618_62C8, Subsystem::Memory),
        ];
        for &(id, rva, subsystem) in expected {
            let entry = db.get(id).expect("Wave 8.2 symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(entry.subsystem, subsystem);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }
        // Reject mutated opcode byte on executable entries.
        let sw = db.get(SymbolId::ShadowByDrawingSwitch).unwrap();
        let sw_bytes = [0x40u8, 0x88, 0x2D, 0xF8, 0xFC, 0x7D, 0x07];
        assert_eq!(db.verify_prologue_slice(&sw_bytes, sw, None).unwrap().bytes_checked, 7);
        let mut sw_bad = sw_bytes;
        sw_bad[0] = 0x90;
        assert!(matches!(
            db.verify_prologue_slice(&sw_bad, sw, None),
            Err(TitleDbError::PrologueMismatch {
                name: "shadow_by_drawing_switch",
                offset: 0,
                ..
            })
        ));
        // Arena 4 `.rdata` size entries verify exact retail pair widths.
        let a0 = db.get(SymbolId::Arena4Range0).unwrap();
        let a0_bytes = [
            0x00u8, 0x00, 0x20, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x10, 0x00, 0x00,
            0x00, 0x00,
        ];
        assert_eq!(db.verify_prologue_slice(&a0_bytes, a0, None).unwrap().bytes_checked, 16);
        let a1 = db.get(SymbolId::Arena4Range1).unwrap();
        let a1_bytes = [
            0x00u8, 0x00, 0x30, 0x23, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x25, 0x00, 0x00,
            0x00, 0x00,
        ];
        assert_eq!(db.verify_prologue_slice(&a1_bytes, a1, None).unwrap().bytes_checked, 16);
        // Existing `VIGNETTE_TABLES` entry stays present in `rvadb::hle::screenfx`.
        assert_eq!(crate::rvadb::hle::screenfx::VIGNETTE_TABLES[0], 0x0765_9A80);
    }

    #[test]
    fn ns3_81_retail_symbols_and_targets_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32, Subsystem)] = &[
            (SymbolId::WorldObjectPoolCap, 0x05BB_10E0, Subsystem::Memory),
            (SymbolId::WorldObjectPoolPtr, 0x098F_1478, Subsystem::Memory),
            (SymbolId::SharedShaderFree, 0x0328_F9A1, Subsystem::Graphics),
            (SymbolId::RequestNullCheck, 0x01EC_8C2F, Subsystem::Streaming),
            (SymbolId::TreeBillboardDist, 0x0620_34C0, Subsystem::Graphics),
            (SymbolId::CountdownStep, 0x0222_6040, Subsystem::Other),
            (SymbolId::CountdownStoreMs, 0x0222_60F7, Subsystem::Other),
            (SymbolId::SaveTimeoutCheck, 0x0259_67D0, Subsystem::Streaming),
            (SymbolId::SaveWaitCall0, 0x0289_95BC, Subsystem::Streaming),
            (SymbolId::SaveWaitCall1, 0x0289_B653, Subsystem::Streaming),
            (SymbolId::SaveWaitCall2, 0x0289_CA9C, Subsystem::Streaming),
        ];
        for &(id, rva, subsystem) in expected {
            let entry = db.get(id).expect("NS3-8.1 symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(entry.subsystem, subsystem);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }

        // World-object pool lookup target and 17-bit handle headroom.
        let pool_bytes = [0xE8u8, 0x5B, 0xDE, 0x51, 0xFF];
        let pool_entry = db.get(SymbolId::WorldObjectPoolCap).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&pool_bytes, pool_entry, None)
                .unwrap()
                .bytes_checked,
            5
        );
        let pool_disp = i32::from_le_bytes(pool_bytes[1..5].try_into().unwrap());
        assert_eq!(
            (pool_entry.rva as usize + 5).wrapping_add_signed(pool_disp as isize),
            ns3_81::WORLD_OBJECT_POOL_LOOKUP_RVA
        );
        assert!(ns3_81::WORLD_OBJECT_POOL_NEW_CAP > ns3_81::WORLD_OBJECT_POOL_OLD_CAP);
        assert!(ns3_81::WORLD_OBJECT_POOL_NEW_CAP < 0x1_FFFE);

        // Shared shader free dtor/free call targets and mutation rejection.
        let sh_bytes = [
            0x48u8, 0x89, 0xF1, 0xE8, 0x87, 0x06, 0xD2, 0x01, 0xBA, 0x40, 0x00, 0x00, 0x00, 0x48,
            0x89, 0xF1, 0xE8, 0x7A, 0xC7, 0xB0, 0x01,
        ];
        let sh_entry = db.get(SymbolId::SharedShaderFree).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&sh_bytes, sh_entry, None)
                .unwrap()
                .bytes_checked,
            21
        );
        let dtor_disp = i32::from_le_bytes(sh_bytes[4..8].try_into().unwrap());
        let free_disp = i32::from_le_bytes(sh_bytes[17..21].try_into().unwrap());
        assert_eq!(
            (sh_entry.rva as usize + 8).wrapping_add_signed(dtor_disp as isize),
            ns3_81::SHARED_SHADER_DTOR_RVA
        );
        assert_eq!(
            (sh_entry.rva as usize + 21).wrapping_add_signed(free_disp as isize),
            ns3_81::SHARED_SHADER_FREE_RVA
        );
        let mut sh_bad = sh_bytes;
        sh_bad[9] = 0x41;
        assert!(matches!(
            db.verify_prologue_slice(&sh_bad, sh_entry, None),
            Err(TitleDbError::PrologueMismatch {
                name: "shared_shader_free",
                offset: 9,
                ..
            })
        ));

        // Request null-check jump target.
        let req_bytes = [
            0x48u8, 0x8B, 0x47, 0x10, 0x49, 0xBC, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
            0x80, 0x78, 0x28, 0x00, 0x0F, 0x88, 0x0C, 0x01, 0x00, 0x00,
        ];
        let req_entry = db.get(SymbolId::RequestNullCheck).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&req_bytes, req_entry, None)
                .unwrap()
                .bytes_checked,
            24
        );
        let req_disp = i32::from_le_bytes(req_bytes[20..24].try_into().unwrap());
        assert_eq!(
            (req_entry.rva as usize + 24).wrapping_add_signed(req_disp as isize),
            ns3_81::REQUEST_SKIP_TARGET_RVA
        );

        // Tree billboard distance `.rdata` table holds `[1.5f32, 2.0f32]`.
        let tree_bytes = [0x00u8, 0x00, 0xC0, 0x3F, 0x00, 0x00, 0x00, 0x40];
        let tree_entry = db.get(SymbolId::TreeBillboardDist).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&tree_bytes, tree_entry, None)
                .unwrap()
                .bytes_checked,
            8
        );
        assert_eq!(f32::from_le_bytes(tree_bytes[0..4].try_into().unwrap()), 1.5);
        assert_eq!(f32::from_le_bytes(tree_bytes[4..8].try_into().unwrap()), 2.0);

        // Countdown store instruction check.
        let cd_store = db.get(SymbolId::CountdownStoreMs).unwrap();
        assert_eq!(
            db.verify_prologue_slice(&[0x89, 0x51, 0x10], cd_store, None)
                .unwrap()
                .bytes_checked,
            3
        );
        assert!(matches!(
            db.verify_prologue_slice(&[0x89, 0x41, 0x10], cd_store, None),
            Err(TitleDbError::PrologueMismatch {
                name: "countdown_store_ms",
                offset: 1,
                ..
            })
        ));

        // All three save-wait call sites decode cleanly to `SaveTimeoutCheck`.
        let save_target = db.rva(SymbolId::SaveTimeoutCheck).unwrap() as usize;
        for (id, bytes) in [
            (SymbolId::SaveWaitCall0, [0xE8u8, 0x0F, 0xD2, 0xCF, 0xFF]),
            (SymbolId::SaveWaitCall1, [0xE8u8, 0x78, 0xB1, 0xCF, 0xFF]),
            (SymbolId::SaveWaitCall2, [0xE8u8, 0x2F, 0x9D, 0xCF, 0xFF]),
        ] {
            let entry = db.get(id).unwrap();
            assert_eq!(
                db.verify_prologue_slice(&bytes, entry, None)
                    .unwrap()
                    .bytes_checked,
                5
            );
            let disp = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
            assert_eq!(
                (entry.rva as usize + 5).wrapping_add_signed(disp as isize),
                save_target
            );
        }
        assert_eq!(ns3_81::SAVE_WAIT_FLOOR_MS, 3_300);
    }

    #[test]
    fn ns3_95_retail_symbols_and_prologues_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let expected: &[(SymbolId, u32, Subsystem)] = &[
            (SymbolId::AskedTexCreate, 0x0193_DE10, Subsystem::Memory),
            (SymbolId::AskedCallSite0, 0x0034_BFFC, Subsystem::Memory),
            (SymbolId::AskedCallSite1, 0x0131_A288, Subsystem::Memory),
            (SymbolId::TreeCrossfadeLoad, 0x035A_40D8, Subsystem::Graphics),
            (SymbolId::CsmRes, 0x01CE_8BB0, Subsystem::Graphics),
            (SymbolId::CsmHalfres, 0x0328_2450, Subsystem::Graphics),
            (SymbolId::CsmPssm, 0x00CC_1690, Subsystem::Graphics),
            (SymbolId::CsmTightC0Call, 0x0098_142E, Subsystem::Graphics),
            (SymbolId::FastStartupAccountUpdate, 0x027E_D280, Subsystem::Other),
            (SymbolId::FastStartupDeviceReady, 0x0041_E8C0, Subsystem::Input),
            (SymbolId::FastStartupHandOver, 0x04E3_10F0, Subsystem::Graphics),
            (SymbolId::FastStartupSearch, 0x055B_8B50, Subsystem::Streaming),
            (SymbolId::FastStartupFlightScenes, 0x03C1_9150, Subsystem::Streaming),
            (SymbolId::FastStartupFlightCreate, 0x04BF_3120, Subsystem::Streaming),
            (SymbolId::FastStartupShaderRead, 0x0031_4200, Subsystem::Streaming),
            (SymbolId::FastStartupPoll0, 0x01E1_011A, Subsystem::Streaming),
            (SymbolId::FastStartupPoll1, 0x01E1_018A, Subsystem::Streaming),
            (SymbolId::FastStartupPoll2, 0x01E1_01D2, Subsystem::Streaming),
            (SymbolId::FastStartupPoll3, 0x01E1_0282, Subsystem::Streaming),
            (SymbolId::FastStartupPoll4, 0x01C8_2B9E, Subsystem::Streaming),
            (SymbolId::FastStartupPoll5, 0x01C8_2BFB, Subsystem::Streaming),
            (SymbolId::FastStartupPoll6, 0x01DE_F278, Subsystem::Streaming),
            (SymbolId::FastStartupPoll7, 0x0576_1A66, Subsystem::Streaming),
        ];
        for &(id, rva, subsystem) in expected {
            let entry = db.get(id).expect("NS3-9.5 symbol registered");
            assert_eq!(entry.rva, rva);
            assert_eq!(entry.subsystem, subsystem);
            assert_eq!(db.find_by_rva(rva).unwrap().id, id);
            assert!(entry.has_verified_prologue());
        }
        assert_eq!(
            db.verify_prologue_slice(
                &crate::rvadb::ns3_95::tree_fade::LOAD_STOCK,
                db.get(SymbolId::TreeCrossfadeLoad).unwrap(),
                None,
            )
            .unwrap()
            .bytes_checked,
            9
        );
        assert_eq!(
            db.verify_prologue_slice(
                &crate::rvadb::ns3_95::asked::CREATE_CODE,
                db.get(SymbolId::AskedTexCreate).unwrap(),
                None,
            )
            .unwrap()
            .bytes_checked,
            60
        );
        assert_eq!(
            db.verify_prologue_slice(
                &crate::rvadb::ns3_95::csm_crisp::CSM_TIGHT_C0_CALL_ORIG,
                db.get(SymbolId::CsmTightC0Call).unwrap(),
                None,
            )
            .unwrap()
            .bytes_checked,
            5
        );
        for (i, &(site, ref code)) in crate::rvadb::ns3_95::faster_startup::POLL_CALL_SITES
            .iter()
            .enumerate()
        {
            let id = [
                SymbolId::FastStartupPoll0,
                SymbolId::FastStartupPoll1,
                SymbolId::FastStartupPoll2,
                SymbolId::FastStartupPoll3,
                SymbolId::FastStartupPoll4,
                SymbolId::FastStartupPoll5,
                SymbolId::FastStartupPoll6,
                SymbolId::FastStartupPoll7,
            ][i];
            let entry = db.get(id).unwrap();
            assert_eq!(entry.rva as usize, site);
            assert_eq!(
                db.verify_prologue_slice(code, entry, None)
                    .unwrap()
                    .bytes_checked,
                5
            );
        }
    }

    #[test]
    fn opt_w33_symbols_registered_and_verified() {
        let db = TitleDb::retail_1_0_2_1();
        let ext = db.get(SymbolId::ExtListFind).expect("ExtListFind registered");
        assert_eq!(ext.rva, 0x0507_05D0);
        assert_eq!(ext.subsystem, Subsystem::Other);
        assert_eq!(db.find_by_rva(0x0507_05D0).unwrap().id, SymbolId::ExtListFind);
        assert_eq!(
            db.verify_prologue_slice(rvadb::recomp::opt_w33::ext_find::PROLOGUE, ext, None)
                .unwrap()
                .bytes_checked,
            19
        );

        let bf = db
            .get(SymbolId::BucketFilterDispatch)
            .expect("BucketFilterDispatch registered");
        assert_eq!(bf.rva, 0x0013_9BB0);
        assert_eq!(bf.subsystem, Subsystem::Graphics);
        assert_eq!(
            db.find_by_rva(0x0013_9BB0).unwrap().id,
            SymbolId::BucketFilterDispatch
        );
        let bf_bytes: [u8; 26] = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
            0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00,
            0x8B, 0x84, 0x24, 0x08, 0x01, 0x00, 0x00,
        ];
        assert_eq!(
            db.verify_prologue_slice(&bf_bytes, bf, None)
                .unwrap()
                .bytes_checked,
            26
        );
    }

    #[test]
    fn all_retail_1_0_2_1_symbols_have_non_empty_prologues() {
        assert_eq!(RETAIL_1_0_2_1_SYMBOLS.len(), 183);
        assert!(
            RETAIL_1_0_2_1_SYMBOLS.iter().all(|s| !s.prologue_mask.is_empty()),
            "all 183 retail 1.0.2.1 TitleDB entries must carry a non-empty prologue_mask"
        );

        let db = TitleDb::retail_1_0_2_1();

        let xmem = db.get(SymbolId::XmemSmallTex).unwrap();
        let xmem_bytes = [0xE8, 0x9B, 0x1A, 0x60, 0x04, 0x4D, 0x89, 0xF8, 0x49, 0x89, 0xC7];
        assert_eq!(
            db.verify_prologue_slice(&xmem_bytes, xmem, None).unwrap().bytes_checked,
            11
        );
        let mut xmem_bad = xmem_bytes;
        xmem_bad[0] = 0x90;
        assert!(matches!(
            db.verify_prologue_slice(&xmem_bad, xmem, None),
            Err(TitleDbError::PrologueMismatch { name: "xmem_small_tex", offset: 0, .. })
        ));

        let p78 = db.get(SymbolId::P78RtVis).unwrap();
        let p78_bytes = [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53,
            0x48, 0x81, 0xEC, 0xF8,
        ];
        assert_eq!(
            db.verify_prologue_slice(&p78_bytes, p78, None).unwrap().bytes_checked,
            16
        );
        let mut p78_bad = p78_bytes;
        p78_bad[15] = 0x88;
        assert!(matches!(
            db.verify_prologue_slice(&p78_bad, p78, None),
            Err(TitleDbError::PrologueMismatch { name: "p78_rt_vis", offset: 15, .. })
        ));

        let cull = db.get(SymbolId::CullAreaFar).unwrap();
        let cull_bytes = [
            0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, 0xC5, 0x78, 0x29, 0x6C, 0x24, 0x70,
        ];
        assert_eq!(
            db.verify_prologue_slice(&cull_bytes, cull, None).unwrap().bytes_checked,
            13
        );
        let mut cull_bad = cull_bytes;
        cull_bad[7] = 0xC4;
        assert!(matches!(
            db.verify_prologue_slice(&cull_bad, cull, None),
            Err(TitleDbError::PrologueMismatch { name: "cull_area_far", offset: 7, .. })
        ));

        // `.data` BSS global `f32`: wildcard 4-byte span accepts any runtime float value,
        // and rejects shorter slices.
        let lb = db.get(SymbolId::LetterboxBlend).unwrap();
        let lb_match = db.verify_prologue_slice(&0.5f32.to_le_bytes(), lb, None).unwrap();
        assert_eq!((lb_match.bytes_checked, lb_match.wildcards_matched), (4, 4));
        assert!(matches!(
            db.verify_prologue_slice(&[0u8; 3], lb, None),
            Err(TitleDbError::TooShort { name: "letterbox_blend", needed: 4, got: 3 })
        ));
    }
}
