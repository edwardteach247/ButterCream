//! Typed build identity, retail `1.0.2.1` symbol registry, prologue
//! verification (with `LARP_TLS_DIRECT` and legacy TLS-thunk tolerance), and
//! shadow-verifier contracts (`FN2-ARC.1`).
//!
//! Architecture adapted cleanly in Rust from `OtherRepos/lowtide-vi`
//! (`src/titledb/` and `src/hook/`, `GPL-3.0-or-later`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Verified core retail `1.0.2.1` symbol registry.
///
/// Entries with `prologue_mask: &[]` record RVAs verified from live roadmap /
/// source anchors where exact prologue bytes have not yet been captured in-tree;
/// [`TitleDb::verify_prologue`] fails closed on empty masks rather than passing
/// vacuously.
pub const RETAIL_1_0_2_1_SYMBOLS: &[SymbolEntry] = &[
    SymbolEntry {
        id: SymbolId::XmemSmallTex,
        name: "xmem_small_tex",
        rva: 0x0193_E220,
        prologue_mask: &[],
        subsystem: Subsystem::Memory,
    },
    SymbolEntry {
        id: SymbolId::P78RtVis,
        name: "p78_rt_vis",
        rva: 0x0326_1FD0,
        prologue_mask: &[],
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
    SymbolEntry {
        id: SymbolId::LetterboxBlend,
        name: "letterbox_blend",
        rva: 0x098C_16CC,
        prologue_mask: &[],
        subsystem: Subsystem::Display,
    },
    SymbolEntry {
        id: SymbolId::CullAreaFar,
        name: "cull_area_far",
        rva: 0x055C_A220,
        prologue_mask: &[],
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
    // FN2-GFX.3: 4 `grcContext::Flush` entry points (RVAs & prologues verified against
    // `crates/larp-recomp/src/render.rs:34-36,57,99-112`; `GrcFlushDrawState` prologue
    // mask remains empty and fails closed until captured live).
    SymbolEntry {
        id: SymbolId::GrcFlushDrawState,
        name: "grc_flush_draw_state",
        rva: 0x0003_2520,
        prologue_mask: &[],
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
];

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

/// Outcome of a single [`ShadowVerifier`] check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadowOutcome {
    Match,
    Mismatch,
    Skipped,
}

/// Shadow-verification contract for engine replacement hooks (`--verify` parity).
pub trait ShadowVerifier: Send + Sync {
    type Input;
    type Output;

    fn symbol(&self) -> SymbolId;
    fn run_original(&self, input: &Self::Input) -> Self::Output;
    fn run_replacement(&self, input: &Self::Input) -> Self::Output;
    fn outputs_match(&self, original: &Self::Output, replacement: &Self::Output) -> bool;

    /// Optional hook invoked whenever `VerifyShadow` detects a divergence.
    fn on_mismatch(
        &self,
        _input: &Self::Input,
        _original: &Self::Output,
        _replacement: &Self::Output,
    ) {
    }
}

/// Atomic Stage 0 telemetry counters for [`TitleDb`] and [`ShadowVerifier`].
#[derive(Debug, Default)]
pub struct TitleDbStats {
    pub prologue_ok: AtomicU64,
    pub prologue_fail: AtomicU64,
    pub calls_off: AtomicU64,
    pub calls_replace: AtomicU64,
    pub calls_probe: AtomicU64,
    pub verify_calls: AtomicU64,
    pub verify_mismatches: AtomicU64,
}

/// Copyable snapshot of [`TitleDbStats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TitleDbStatsSnapshot {
    pub prologue_ok: u64,
    pub prologue_fail: u64,
    pub calls_off: u64,
    pub calls_replace: u64,
    pub calls_probe: u64,
    pub verify_calls: u64,
    pub verify_mismatches: u64,
}

impl TitleDbStats {
    pub const fn new() -> Self {
        Self {
            prologue_ok: AtomicU64::new(0),
            prologue_fail: AtomicU64::new(0),
            calls_off: AtomicU64::new(0),
            calls_replace: AtomicU64::new(0),
            calls_probe: AtomicU64::new(0),
            verify_calls: AtomicU64::new(0),
            verify_mismatches: AtomicU64::new(0),
        }
    }

    /// Runs `verifier` according to `mode`, updating call/mismatch counters.
    ///
    /// In [`HookMode::VerifyShadow`], both implementations execute and the
    /// **original** output is always returned so verification fails closed.
    pub fn execute_with_mode<V: ShadowVerifier>(
        &self,
        mode: HookMode,
        verifier: &V,
        input: &V::Input,
    ) -> (V::Output, ShadowOutcome) {
        match mode {
            HookMode::Off => {
                self.calls_off.fetch_add(1, Ordering::Relaxed);
                (verifier.run_original(input), ShadowOutcome::Skipped)
            }
            HookMode::Replace => {
                self.calls_replace.fetch_add(1, Ordering::Relaxed);
                (verifier.run_replacement(input), ShadowOutcome::Skipped)
            }
            HookMode::Probe => {
                self.calls_probe.fetch_add(1, Ordering::Relaxed);
                (verifier.run_original(input), ShadowOutcome::Skipped)
            }
            HookMode::VerifyShadow => {
                self.verify_calls.fetch_add(1, Ordering::Relaxed);
                let orig = verifier.run_original(input);
                let repl = verifier.run_replacement(input);
                if verifier.outputs_match(&orig, &repl) {
                    (orig, ShadowOutcome::Match)
                } else {
                    self.verify_mismatches.fetch_add(1, Ordering::Relaxed);
                    verifier.on_mismatch(input, &orig, &repl);
                    (orig, ShadowOutcome::Mismatch)
                }
            }
        }
    }

    pub fn snapshot(&self) -> TitleDbStatsSnapshot {
        TitleDbStatsSnapshot {
            prologue_ok: self.prologue_ok.load(Ordering::Relaxed),
            prologue_fail: self.prologue_fail.load(Ordering::Relaxed),
            calls_off: self.calls_off.load(Ordering::Relaxed),
            calls_replace: self.calls_replace.load(Ordering::Relaxed),
            calls_probe: self.calls_probe.load(Ordering::Relaxed),
            verify_calls: self.verify_calls.load(Ordering::Relaxed),
            verify_mismatches: self.verify_mismatches.load(Ordering::Relaxed),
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
            calls_off = s.calls_off,
            calls_replace = s.calls_replace,
            calls_probe = s.calls_probe,
            verify_calls = s.verify_calls,
            verify_mismatches = s.verify_mismatches,
            "titledb stage0 snapshot"
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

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
        let empty = db.get(SymbolId::XmemSmallTex).unwrap();
        assert!(!empty.has_verified_prologue());
        assert!(matches!(
            db.verify_prologue_slice(&ok_bytes, empty, None),
            Err(TitleDbError::EmptyPrologue("xmem_small_tex"))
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
    fn shadow_verifier_modes_and_stats() {
        struct AddVerifier {
            delta: i32,
            mismatches: AtomicUsize,
        }
        impl ShadowVerifier for AddVerifier {
            type Input = i32;
            type Output = i32;
            fn symbol(&self) -> SymbolId {
                SymbolId::CullAreaFar
            }
            fn run_original(&self, input: &i32) -> i32 {
                input + 10
            }
            fn run_replacement(&self, input: &i32) -> i32 {
                input + 10 + self.delta
            }
            fn outputs_match(&self, original: &i32, replacement: &i32) -> bool {
                original == replacement
            }
            fn on_mismatch(&self, _input: &i32, _original: &i32, _replacement: &i32) {
                self.mismatches.fetch_add(1, Ordering::Relaxed);
            }
        }

        let stats = TitleDbStats::new();
        let matching = AddVerifier { delta: 0, mismatches: AtomicUsize::new(0) };
        let diverging = AddVerifier { delta: 1, mismatches: AtomicUsize::new(0) };

        assert_eq!(stats.execute_with_mode(HookMode::Off, &diverging, &5), (15, ShadowOutcome::Skipped));
        assert_eq!(stats.execute_with_mode(HookMode::Replace, &diverging, &5), (16, ShadowOutcome::Skipped));
        assert_eq!(stats.execute_with_mode(HookMode::Probe, &diverging, &5), (15, ShadowOutcome::Skipped));
        assert_eq!(stats.execute_with_mode(HookMode::VerifyShadow, &matching, &5), (15, ShadowOutcome::Match));
        assert_eq!(stats.execute_with_mode(HookMode::VerifyShadow, &diverging, &5), (15, ShadowOutcome::Mismatch));
        assert_eq!(diverging.mismatches.load(Ordering::Relaxed), 1);

        let snap = stats.log_snapshot("unit-test");
        assert_eq!(snap.calls_off, 1);
        assert_eq!(snap.calls_replace, 1);
        assert_eq!(snap.calls_probe, 1);
        assert_eq!(snap.verify_calls, 2);
        assert_eq!(snap.verify_mismatches, 1);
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

        // `GrcFlushDrawState` has no captured prologue bytes yet -> must fail closed.
        assert!(!draw_state.has_verified_prologue());
        assert!(matches!(
            db.verify_prologue_slice(&[0x41; 24], draw_state, None),
            Err(TitleDbError::EmptyPrologue("grc_flush_draw_state"))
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
}
