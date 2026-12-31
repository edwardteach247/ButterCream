//! Option B pluggable `TitleProfile` cartridge seam (`NS4-5`).
//!
//! This crate isolates the title-agnostic Scarlett runtime from title-specific
//! RVAs, prologue masks, `larp-recomp` lifted loops, and `by_hash` shader rules.
//! Concrete cartridges (such as `larp-title-gtavi`) implement [`TitleProfile`]
//! and register themselves inside a [`TitleRegistry`]; any unmatched valid
//! Xbox Series X|S (Scarlett / GDK) PE32+ executable degrades cleanly to
//! [`DefaultScarlettProfile`].
//!
//! # Retail Binary Immutability (§7.0)
//!
//! Retail game executables on disk are **100% read-only forever**. Every
//! transform happens strictly on copy-on-write RAM mappings or inside separate,
//! hash-stamped `<cache_dir>/images/buttercream-<kind>-<source_blake3_16>.<ext>`
//! artifacts verified against `source_blake3`. See [`immutability`] and
//! [`TitleContext`].

pub mod default_profile;
pub mod hooks;
pub mod immutability;
pub mod registry;
pub mod shader;

use std::path::{Path, PathBuf};

use larp_pe::{ImageInfo, PeError};

pub use default_profile::DefaultScarlettProfile;
pub use hooks::{HleQuirkDescriptor, HookKind, MemoryHookSpec, QuirkCategory};
pub use immutability::{
    cache_artifact_path, ensure_artifact_dir_distinct, ensure_artifact_path_safe,
    verify_retail_file_blake3, verify_source_blake3,
};
pub use registry::TitleRegistry;
pub use shader::{
    NoopShaderPatchProvider, ShaderPatchAction, ShaderPatchDecision, ShaderPatchProvider,
    ShaderPatchQuery, ShaderStage,
};

/// Errors returned by title identification, immutability checks, and hook setup.
#[derive(Debug, thiserror::Error)]
pub enum TitleApiError {
    #[error("failed to parse PE32+ image: {0}")]
    Pe(#[from] PeError),
    #[error(
        "refusing mutable artifact path {candidate} violating §7.0 read-only retail exe contract ({retail_exe})"
    )]
    ImmutableRetailPath {
        candidate: PathBuf,
        retail_exe: PathBuf,
    },
    #[error("invalid cache artifact kind `{0}` (expected ASCII alphanumeric, `-`, or `_`)")]
    InvalidArtifactKind(String),
    #[error("invalid cache artifact extension `{0}` (expected ASCII alphanumeric without `.`)")]
    InvalidArtifactExtension(String),
    #[error("artifact source_blake3 mismatch: expected {expected}, got {actual}")]
    ArtifactHashMismatch { expected: String, actual: String },
    #[error("refusing to install memory hooks on a non-copy-on-write mapping (§7.0)")]
    NonCopyOnWriteMapping,
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// Immutable identity fingerprint of a retail title executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageIdentity {
    pub pe_timestamp: u32,
    pub size_of_image: u32,
    pub source_blake3: [u8; 32],
    pub image_name: String,
}

impl ImageIdentity {
    /// Constructs an [`ImageIdentity`] from precomputed metadata.
    pub fn new(
        pe_timestamp: u32,
        size_of_image: u32,
        source_blake3: [u8; 32],
        image_name: impl Into<String>,
    ) -> Self {
        Self {
            pe_timestamp,
            size_of_image,
            source_blake3,
            image_name: image_name.into(),
        }
    }

    /// Constructs an [`ImageIdentity`] from an already-parsed [`ImageInfo`] and hash.
    pub fn from_image_info(
        image_name: impl Into<String>,
        info: &ImageInfo,
        source_blake3: [u8; 32],
    ) -> Self {
        Self::new(info.timestamp, info.size_of_image, source_blake3, image_name)
    }

    /// Parses PE32+ metadata and computes the full BLAKE3 digest in one pass.
    pub fn from_pe_bytes(
        image_name: impl Into<String>,
        bytes: &[u8],
    ) -> Result<(ImageInfo, Self), TitleApiError> {
        let info = ImageInfo::parse(bytes)?;
        let digest = *blake3::hash(bytes).as_bytes();
        let identity = Self::from_image_info(image_name, &info, digest);
        Ok((info, identity))
    }

    /// Full 64-character lowercase hex encoding of `source_blake3`.
    pub fn blake3_hex(&self) -> String {
        blake3::Hash::from_bytes(self.source_blake3)
            .to_hex()
            .to_string()
    }

    /// Short 16-character lowercase hex prefix used in cache filenames.
    pub fn blake3_short_hex(&self) -> String {
        self.blake3_hex()[..16].to_owned()
    }

    /// Case-insensitive comparison against a 64-character BLAKE3 hex string.
    pub fn matches_blake3_hex(&self, hex: &str) -> bool {
        parse_blake3_hex(hex).is_some_and(|want| want == self.source_blake3)
    }
}

/// Parses a 64-character hex BLAKE3 digest (case-insensitive, surrounding whitespace ignored).
pub fn parse_blake3_hex(hex: &str) -> Option<[u8; 32]> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return None;
    }
    let bytes = trimmed.as_bytes();
    let mut out = [0u8; 32];
    for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        let hi = decode_hex_nibble(pair[0])?;
        let lo = decode_hex_nibble(pair[1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Confidence ranking returned by [`TitleProfile::match_executable`].
///
/// Higher variants take precedence in [`TitleRegistry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatchConfidence {
    /// Generic Scarlett PE32+ fallback with no title-specific hooks.
    Fallback = 0,
    /// Matched PE header signature / build metadata without full digest equality.
    BuildSignature = 1,
    /// Matched the full 256-bit `source_blake3` digest of the executable.
    ExactDigest = 2,
}

/// Successful match metadata identifying which cartridge owns an executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TitleMatch {
    pub profile_id: &'static str,
    pub title_name: &'static str,
    pub build_label: &'static str,
    pub confidence: MatchConfidence,
}

/// Per-title HLE and GPU runtime policy knobs configured by a [`TitleProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPolicy {
    /// Maximum frames allowed in flight ahead of presentation.
    pub frame_ahead_cap: u8,
    /// Whether DAG-proven async compute windows may be dispatched off-graphics.
    pub allow_async_compute: bool,
    /// Minimum audio submission slots exposed to the title.
    pub audio_slots_floor: u16,
    /// Whether camera/render ticks may decouple from heavier sim ticks.
    pub render_sim_decouple: bool,
    /// Whether direct SM 6.6 bindless descriptor paths are preferred when supported.
    pub prefer_direct_sm66_bindless: bool,
    /// Whether cross-frame tail/head overlap is permitted on this title.
    pub allow_cross_frame_overlap: bool,
}

impl HostPolicy {
    /// Conservative stock policy safe for unknown Scarlett executables.
    pub const fn stock() -> Self {
        Self {
            frame_ahead_cap: 1,
            allow_async_compute: false,
            audio_slots_floor: 2,
            render_sim_decouple: false,
            prefer_direct_sm66_bindless: true,
            allow_cross_frame_overlap: false,
        }
    }
}

impl Default for HostPolicy {
    fn default() -> Self {
        Self::stock()
    }
}

/// Summary returned by [`TitleProfile::install_memory_hooks`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HookInstallReport {
    pub installed: usize,
    pub skipped_mismatch: usize,
    pub failed: usize,
    pub notes: Vec<String>,
}

impl HookInstallReport {
    /// Empty report representing zero hooks attempted (e.g. generic fallback).
    pub const fn empty() -> Self {
        Self {
            installed: 0,
            skipped_mismatch: 0,
            failed: 0,
            notes: Vec::new(),
        }
    }

    /// Returns `true` when zero hook installations failed.
    #[inline]
    pub const fn is_clean(&self) -> bool {
        self.failed == 0
    }

    /// Total number of hook sites processed.
    #[inline]
    pub const fn total_attempted(&self) -> usize {
        self.installed + self.skipped_mismatch + self.failed
    }

    /// Merges another report into `self`.
    pub fn merge(&mut self, other: Self) {
        self.installed += other.installed;
        self.skipped_mismatch += other.skipped_mismatch;
        self.failed += other.failed;
        self.notes.extend(other.notes);
    }
}

/// Read-only runtime context supplied to [`TitleProfile::install_memory_hooks`].
///
/// Fields are private so callers cannot mutate `retail_exe_path` or bypass
/// [`ensure_artifact_dir_distinct`].
#[derive(Debug, Clone)]
pub struct TitleContext<'a> {
    identity: &'a ImageIdentity,
    retail_exe_path: &'a Path,
    cache_images_dir: &'a Path,
    mapped_base: usize,
    mapped_size: usize,
    copy_on_write_mapping: bool,
}

impl<'a> TitleContext<'a> {
    /// Creates a dry-run context with no mapped image memory (`mapped_base == 0`).
    ///
    /// Still enforces §7.0 separation between `retail_exe_path` and `cache_images_dir`.
    pub fn dry_run(
        identity: &'a ImageIdentity,
        retail_exe_path: &'a Path,
        cache_images_dir: &'a Path,
    ) -> Result<Self, TitleApiError> {
        ensure_artifact_dir_distinct(retail_exe_path, cache_images_dir)?;
        Ok(Self {
            identity,
            retail_exe_path,
            cache_images_dir,
            mapped_base: 0,
            mapped_size: 0,
            copy_on_write_mapping: false,
        })
    }

    /// Creates a context referencing an in-memory mapped image.
    ///
    /// Enforces §7.0 separation between `retail_exe_path` and `cache_images_dir`,
    /// and rejects non-copy-on-write mappings when `mapped_base != 0`.
    ///
    /// # Safety
    /// If `mapped_base != 0`, `[mapped_base, mapped_base + mapped_size)` must be
    /// valid mapped readable memory for the entire lifetime `'a` (and must not
    /// back the retail executable file via a shared writable mapping).
    pub unsafe fn with_mapped_image(
        identity: &'a ImageIdentity,
        retail_exe_path: &'a Path,
        cache_images_dir: &'a Path,
        mapped_base: usize,
        mapped_size: usize,
        copy_on_write_mapping: bool,
    ) -> Result<Self, TitleApiError> {
        ensure_artifact_dir_distinct(retail_exe_path, cache_images_dir)?;
        if mapped_base != 0 && !copy_on_write_mapping {
            return Err(TitleApiError::NonCopyOnWriteMapping);
        }
        Ok(Self {
            identity,
            retail_exe_path,
            cache_images_dir,
            mapped_base,
            mapped_size,
            copy_on_write_mapping,
        })
    }

    #[inline]
    pub const fn identity(&self) -> &ImageIdentity {
        self.identity
    }

    #[inline]
    pub const fn retail_exe_path(&self) -> &Path {
        self.retail_exe_path
    }

    #[inline]
    pub const fn cache_images_dir(&self) -> &Path {
        self.cache_images_dir
    }

    #[inline]
    pub const fn mapped_base(&self) -> usize {
        self.mapped_base
    }

    #[inline]
    pub const fn mapped_size(&self) -> usize {
        self.mapped_size
    }

    #[inline]
    pub const fn is_copy_on_write(&self) -> bool {
        self.copy_on_write_mapping
    }

    /// Computes a §7.0-validated cache artifact path
    /// `<cache_images_dir>/buttercream-<kind>-<source_blake3_16>.<ext>`.
    pub fn validate_artifact_output_path(
        &self,
        kind: &str,
        ext: &str,
    ) -> Result<PathBuf, TitleApiError> {
        cache_artifact_path(
            self.cache_images_dir,
            self.retail_exe_path,
            kind,
            self.identity.source_blake3,
            ext,
        )
    }
}

/// Pluggable title cartridge interface isolating title specifics from the core runtime.
pub trait TitleProfile: Send + Sync {
    /// Stable identifier for this cartridge (e.g. `"default-scarlett"`).
    fn id(&self) -> &'static str;

    /// Returns match metadata if this cartridge supports the supplied PE32+ executable.
    fn match_executable(
        &self,
        info: &ImageInfo,
        identity: &ImageIdentity,
    ) -> Option<TitleMatch>;

    /// Installs (or verifies) title-specific memory hooks strictly in copy-on-write RAM.
    fn install_memory_hooks(
        &self,
        ctx: &TitleContext<'_>,
    ) -> Result<HookInstallReport, TitleApiError>;

    /// Returns the abstract shader patch provider for this title.
    fn shader_patch_provider(&self) -> &dyn ShaderPatchProvider;

    /// Applies title-specific HLE/GPU policy overrides onto `policy`.
    fn configure_hle_quirks(&self, policy: &mut HostPolicy);

    /// Returns `true` when this cartridge owns the executable identified by
    /// `blake3_hex` (case-insensitive 64-character hex digest).
    ///
    /// Generic fallback profiles return `false` so title-specific hook sites
    /// never activate on unrelated Scarlett executables.
    fn matches_digest(&self, blake3_hex: &str) -> bool {
        let _ = blake3_hex;
        false
    }

    /// Declarative title-specific HLE/runtime quirks owned by this cartridge.
    fn hle_quirks(&self) -> &'static [HleQuirkDescriptor] {
        &[]
    }

    /// Declarative `.pdata`-verified memory hook and site specs owned by this cartridge.
    fn memory_hook_specs(&self) -> &'static [MemoryHookSpec] {
        &[]
    }

    /// Looks up a [`MemoryHookSpec`] owned by this cartridge for `blake3_hex`
    /// and logical `hook_id`, returning `None` if the digest does not belong to
    /// this cartridge.
    fn hook_spec(&self, blake3_hex: &str, hook_id: &str) -> Option<&'static MemoryHookSpec> {
        if !self.matches_digest(blake3_hex) {
            return None;
        }
        self.memory_hook_specs().iter().find(|s| s.id == hook_id)
    }

    /// Returns `true` only for generic fallback profiles (such as [`DefaultScarlettProfile`]).
    fn is_fallback(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a minimal valid x86-64 PE32+ executable with one `.text` section
    /// containing a single `ret` (`0xC3`) instruction.
    pub(crate) fn synthetic_pe64(
        pe_timestamp: u32,
        size_of_image: u32,
        subsystem: u16,
        characteristics: u16,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; 0x400];
        let e_lfanew: usize = 0x80;
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&(e_lfanew as u32).to_le_bytes());

        // PE\0\0 signature
        buf[e_lfanew..e_lfanew + 4].copy_from_slice(b"PE\0\0");

        // IMAGE_FILE_HEADER (20 bytes)
        let fh = e_lfanew + 4;
        buf[fh..fh + 2].copy_from_slice(&larp_pe::MACHINE_AMD64.to_le_bytes());
        buf[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        buf[fh + 4..fh + 8].copy_from_slice(&pe_timestamp.to_le_bytes());
        buf[fh + 16..fh + 18].copy_from_slice(&0xF0u16.to_le_bytes()); // SizeOfOptionalHeader
        buf[fh + 18..fh + 20].copy_from_slice(&characteristics.to_le_bytes());

        // IMAGE_OPTIONAL_HEADER64 (240 bytes)
        let opt = fh + 20;
        buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes()); // PE32+ magic
        buf[opt + 4..opt + 8].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfCode
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes()); // AddressOfEntryPoint
        buf[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes()); // BaseOfCode
        buf[opt + 24..opt + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
        buf[opt + 40..opt + 42].copy_from_slice(&10u16.to_le_bytes()); // MajorOSVersion
        buf[opt + 48..opt + 50].copy_from_slice(&10u16.to_le_bytes()); // MajorSubsystemVersion
        buf[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes()); // SizeOfImage
        buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfHeaders
        buf[opt + 68..opt + 70].copy_from_slice(&subsystem.to_le_bytes());
        buf[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes()); // DllCharacteristics
        buf[opt + 72..opt + 80].copy_from_slice(&0x10_0000u64.to_le_bytes()); // StackReserve
        buf[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes()); // StackCommit
        buf[opt + 88..opt + 96].copy_from_slice(&0x10_0000u64.to_le_bytes()); // HeapReserve
        buf[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes()); // HeapCommit
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        // IMAGE_SECTION_HEADER #0: `.text` (40 bytes)
        let sec = opt + 0xF0;
        buf[sec..sec + 8].copy_from_slice(b".text\0\0\0");
        buf[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualSize
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes()); // VirtualAddress
        buf[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes()); // SizeOfRawData
        buf[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // PointerToRawData
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CNT_CODE | RX

        // Single `ret` instruction in `.text`.
        buf[0x200] = 0xC3;
        buf
    }

    #[test]
    fn image_identity_round_trips_blake3_hex() {
        let pe = synthetic_pe64(0x1234_5678, 0x2000, larp_pe::layout::subsystem::XBOX, 0x0022);
        let (info, id) = ImageIdentity::from_pe_bytes("synthetic.exe", &pe).expect("parse PE64");
        assert_eq!(info.timestamp, 0x1234_5678);
        assert_eq!(id.pe_timestamp, 0x1234_5678);
        assert_eq!(id.size_of_image, 0x2000);
        let hex = id.blake3_hex();
        assert_eq!(hex.len(), 64);
        assert!(id.matches_blake3_hex(&hex));
        assert!(id.matches_blake3_hex(&hex.to_uppercase()));
        assert!(!id.matches_blake3_hex("deadbeef"));
        assert_eq!(id.blake3_short_hex(), &hex[..16]);
    }

    #[test]
    fn title_context_rejects_non_cow_mapping_and_retail_paths() {
        let pe = synthetic_pe64(1, 0x2000, larp_pe::layout::subsystem::XBOX, 0x0022);
        let (_, id) = ImageIdentity::from_pe_bytes("game.exe", &pe).expect("parse PE64");
        let retail = Path::new("C:/Games/SampleTitle/game.exe");
        let same_dir = Path::new("C:/Games/SampleTitle");
        let cache = Path::new("C:/ButterCreamCache/images");

        assert!(matches!(
            TitleContext::dry_run(&id, retail, retail),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            TitleContext::dry_run(&id, retail, same_dir),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        let err = unsafe { TitleContext::with_mapped_image(&id, retail, cache, 0x1000, 64, false) }
            .expect_err("non-COW mapping must be rejected");
        assert!(matches!(err, TitleApiError::NonCopyOnWriteMapping));

        let ctx = TitleContext::dry_run(&id, retail, cache).expect("distinct cache dir allowed");
        let out = ctx
            .validate_artifact_output_path("recomp-v2", "dll")
            .expect("valid buttercream artifact path");
        let name = out
            .file_name()
            .and_then(|n| n.to_str())
            .expect("utf-8 artifact filename");
        assert!(name.starts_with("buttercream-recomp-v2-"));
        assert!(name.ends_with(".dll"));
        assert!(name.contains(&id.blake3_short_hex()));
    }

    #[test]
    fn hook_spec_lookup_gates_strictly_on_matching_digest() {
        const SPEC: &[MemoryHookSpec] = &[MemoryHookSpec {
            id: "test_hook",
            subsystem: "scheduler",
            kind: HookKind::Detour,
            rva: 0x2000,
            expected_len: 8,
            pdata_verified: true,
            requires_cow: true,
        }];
        const QUIRKS: &[HleQuirkDescriptor] = &[HleQuirkDescriptor {
            id: "test-quirk",
            category: QuirkCategory::Scheduler,
            summary: "test",
            default_enabled: true,
            requires_cow_ram: true,
        }];
        const NOOP: NoopShaderPatchProvider = NoopShaderPatchProvider;
        const MATCH_HEX: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

        struct DigestGatedProfile;
        impl TitleProfile for DigestGatedProfile {
            fn id(&self) -> &'static str {
                "digest-gated"
            }

            fn match_executable(
                &self,
                _info: &ImageInfo,
                identity: &ImageIdentity,
            ) -> Option<TitleMatch> {
                self.matches_digest(&identity.blake3_hex()).then_some(TitleMatch {
                    profile_id: "digest-gated",
                    title_name: "Test Title",
                    build_label: "1.0",
                    confidence: MatchConfidence::ExactDigest,
                })
            }

            fn install_memory_hooks(
                &self,
                ctx: &TitleContext<'_>,
            ) -> Result<HookInstallReport, TitleApiError> {
                if ctx.mapped_base() != 0 && !ctx.is_copy_on_write() {
                    return Err(TitleApiError::NonCopyOnWriteMapping);
                }
                Ok(HookInstallReport::empty())
            }

            fn shader_patch_provider(&self) -> &dyn ShaderPatchProvider {
                &NOOP
            }

            fn configure_hle_quirks(&self, policy: &mut HostPolicy) {
                policy.audio_slots_floor = 8;
            }

            fn matches_digest(&self, blake3_hex: &str) -> bool {
                blake3_hex.eq_ignore_ascii_case(MATCH_HEX)
            }

            fn hle_quirks(&self) -> &'static [HleQuirkDescriptor] {
                QUIRKS
            }

            fn memory_hook_specs(&self) -> &'static [MemoryHookSpec] {
                SPEC
            }
        }

        let profile = DigestGatedProfile;
        assert!(profile.hook_spec(MATCH_HEX, "test_hook").is_some());
        assert!(profile.hook_spec(&MATCH_HEX.to_uppercase(), "test_hook").is_some());
        assert!(profile.hook_spec(MATCH_HEX, "missing").is_none());
        assert!(
            profile
                .hook_spec(
                    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    "test_hook"
                )
                .is_none()
        );
        assert_eq!(profile.hle_quirks().len(), 1);
    }
}
