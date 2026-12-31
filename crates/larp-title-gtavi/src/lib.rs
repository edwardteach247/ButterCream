//! Grand Theft Auto VI (`1.0.2.1`) Option B [`TitleProfile`] cartridge (`NS4-5`).
//!
//! Wraps the existing [`larp_titledb`] symbol registry and [`larp_game`] build /
//! hook tables without duplicating any raw RVAs or BLAKE3 constants. Unmatched
//! builds (such as a future `1.0.3` title update or another Xbox Series X|S
//! title) return `None` from [`GtaViRetailProfile::match_executable`] so
//! [`TitleRegistry`] degrades gracefully to [`larp_title_api::DefaultScarlettProfile`].

pub mod hooks;

use larp_pe::ImageInfo;
use larp_title_api::{
    HleQuirkDescriptor, HookInstallReport, HostPolicy, ImageIdentity, MatchConfidence,
    MemoryHookSpec, ShaderPatchDecision, ShaderPatchProvider, ShaderPatchQuery, TitleApiError,
    TitleContext, TitleMatch, TitleProfile, TitleRegistry, ensure_artifact_dir_distinct,
};
use larp_titledb::{BuildId, TitleDb};

/// Concise alias for [`GtaViRetailProfile`] matching NorthStar V4 `NS4-5` naming.
pub type GtaViProfile = GtaViRetailProfile;

/// Shader patch provider seam for GTA VI `1.0.2.1` scoped `by_hash` rules.
///
/// Rules still reside in `crates/larp-shader/src/emit/by_hash*` until the
/// dedicated `NS4-5` shader-extraction slice moves them into this cartridge.
#[derive(Debug, Default, Clone, Copy)]
pub struct GtaViShaderPatchProvider;

impl ShaderPatchProvider for GtaViShaderPatchProvider {
    fn provider_id(&self) -> &'static str {
        "gtavi-1.0.2.1-scoped"
    }

    fn decide(&self, _query: &ShaderPatchQuery) -> Option<ShaderPatchDecision> {
        None
    }

    fn scoped_rule_count(&self) -> usize {
        0
    }
}

/// Option B [`TitleProfile`] implementation for retail GTA VI `1.0.2.1`.
#[derive(Debug, Default, Clone, Copy)]
pub struct GtaViRetailProfile {
    shader_patches: GtaViShaderPatchProvider,
}

impl GtaViRetailProfile {
    pub const PROFILE_ID: &'static str = "gtavi-retail";
    pub const TITLE_NAME: &'static str = "Grand Theft Auto VI";

    pub const fn new() -> Self {
        Self {
            shader_patches: GtaViShaderPatchProvider,
        }
    }

    /// Returns the validated [`TitleDb`] backing retail `1.0.2.1`.
    #[inline]
    pub fn titledb(&self) -> &'static TitleDb {
        TitleDb::retail_1_0_2_1()
    }

    /// Looks up the legacy [`larp_game::hooks::Hooks`] descriptor table for `identity`.
    #[inline]
    pub fn game_hooks(&self, identity: &ImageIdentity) -> Option<&'static larp_game::hooks::Hooks> {
        self.game_hooks_by_digest(&identity.blake3_hex())
    }

    /// Looks up the legacy [`larp_game::hooks::Hooks`] descriptor table for a hex digest,
    /// returning `None` unless `blake3_hex` matches retail GTA VI `1.0.2.1`.
    #[inline]
    pub fn game_hooks_by_digest(&self, blake3_hex: &str) -> Option<&'static larp_game::hooks::Hooks> {
        if !BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex) {
            return None;
        }
        larp_game::hooks::hooks(blake3_hex)
    }

    /// Looks up the [`larp_game::KnownBuild`] record matching `identity`.
    #[inline]
    pub fn known_build(&self, identity: &ImageIdentity) -> Option<&'static larp_game::KnownBuild> {
        larp_game::identify(&identity.blake3_hex())
    }
}

impl TitleProfile for GtaViRetailProfile {
    fn id(&self) -> &'static str {
        Self::PROFILE_ID
    }

    fn match_executable(
        &self,
        _info: &ImageInfo,
        identity: &ImageIdentity,
    ) -> Option<TitleMatch> {
        let hex = identity.blake3_hex();
        if !BuildId::RETAIL_1_0_2_1.matches_hex(&hex) {
            return None;
        }
        Some(TitleMatch {
            profile_id: Self::PROFILE_ID,
            title_name: Self::TITLE_NAME,
            build_label: BuildId::RETAIL_1_0_2_1.version,
            confidence: MatchConfidence::ExactDigest,
        })
    }

    /// Verifies retail `1.0.2.1` symbol prologues and cartridge hook specs against
    /// a copy-on-write RAM mapping (§7.0).
    ///
    /// Returns without inspecting memory if `ctx.identity()` does not match
    /// `BuildId::RETAIL_1_0_2_1`, preventing GTA VI RVAs from ever touching a
    /// different executable. Concrete detour writes execute from
    /// `apps/larp/src/hooks.rs` gated through this cartridge seam.
    fn install_memory_hooks(
        &self,
        ctx: &TitleContext<'_>,
    ) -> Result<HookInstallReport, TitleApiError> {
        ensure_artifact_dir_distinct(ctx.retail_exe_path(), ctx.cache_images_dir())?;
        if ctx.mapped_base() != 0 && !ctx.is_copy_on_write() {
            return Err(TitleApiError::NonCopyOnWriteMapping);
        }

        let mut report = HookInstallReport::empty();
        let digest_hex = ctx.identity().blake3_hex();
        if !self.matches_digest(&digest_hex) {
            report.notes.push(format!(
                "skipped: digest {} does not match retail {}",
                ctx.identity().blake3_short_hex(),
                BuildId::RETAIL_1_0_2_1.version
            ));
            return Ok(report);
        }

        let db = self.titledb();
        let specs = self.memory_hook_specs();
        if ctx.mapped_base() == 0 || ctx.mapped_size() == 0 {
            report.notes.push(format!(
                "dry-run: {} retail {} symbols + {} hook specs registered (no mapped image supplied)",
                db.entries().len(),
                db.build().version,
                specs.len()
            ));
            return Ok(report);
        }

        let mut verified = 0usize;
        for entry in db.entries() {
            let needed = entry.mask_byte_len();
            let in_bounds = (entry.rva as usize)
                .checked_add(needed)
                .is_some_and(|end| end <= ctx.mapped_size());
            if !in_bounds {
                report.skipped_mismatch += 1;
                report.notes.push(format!("out of bounds: {}", entry.name));
                continue;
            }
            // SAFETY: `TitleContext::with_mapped_image` guarantees `[mapped_base,
            // mapped_base + mapped_size)` is mapped readable memory for this call,
            // and `in_bounds` verified `entry.rva + needed <= ctx.mapped_size()`.
            let res =
                unsafe { db.verify_prologue_in_image(ctx.mapped_base(), ctx.mapped_size(), entry) };
            match res {
                Ok(_) => {
                    verified += 1;
                }
                Err(err) => {
                    report.skipped_mismatch += 1;
                    report.notes.push(format!("mismatch {}: {err}", entry.name));
                }
            }
        }

        let mut specs_verified = 0usize;
        for spec in specs {
            if !spec.requires_cow || !spec.pdata_verified {
                report.failed += 1;
                report.notes.push(format!(
                    "policy violation: hook spec {} lacks requires_cow/pdata_verified",
                    spec.id
                ));
                continue;
            }
            if !spec.fits_in_image(ctx.mapped_size()) {
                report.skipped_mismatch += 1;
                report.notes.push(format!("out of bounds: spec {}", spec.id));
                continue;
            }
            if let Some(expected) = hooks::expected_bytes_for_spec(spec.id) {
                // SAFETY: `spec.fits_in_image(ctx.mapped_size())` and
                // `expected.len() == spec.expected_len` (verified by unit tests;
                // re-checked below for defense in depth).
                if expected.len() != spec.expected_len {
                    report.failed += 1;
                    report.notes.push(format!(
                        "policy violation: spec {} expected byte len mismatch",
                        spec.id
                    ));
                    continue;
                }
                let ptr = (ctx.mapped_base() + spec.rva as usize) as *const u8;
                let actual = unsafe { std::slice::from_raw_parts(ptr, expected.len()) };
                if actual != expected {
                    report.skipped_mismatch += 1;
                    report.notes.push(format!("mismatch spec {}", spec.id));
                    continue;
                }
            }
            specs_verified += 1;
        }

        report.notes.push(format!(
            "verified {verified}/{} retail {} symbol prologues and {specs_verified}/{} cartridge hook specs",
            db.entries().len(),
            db.build().version,
            specs.len()
        ));
        Ok(report)
    }

    fn shader_patch_provider(&self) -> &dyn ShaderPatchProvider {
        &self.shader_patches
    }

    fn configure_hle_quirks(&self, policy: &mut HostPolicy) {
        *policy = hooks::gtavi_1_0_2_1_policy();
    }

    fn matches_digest(&self, blake3_hex: &str) -> bool {
        BuildId::RETAIL_1_0_2_1.matches_hex(blake3_hex)
    }

    fn hle_quirks(&self) -> &'static [HleQuirkDescriptor] {
        hooks::GTAVI_1_0_2_1_QUIRKS
    }

    fn memory_hook_specs(&self) -> &'static [MemoryHookSpec] {
        hooks::GTAVI_1_0_2_1_HOOK_SPECS
    }
}

/// Builds a [`TitleRegistry`] populated with [`GtaViRetailProfile`] and the
/// default [`larp_title_api::DefaultScarlettProfile`] fallback.
pub fn default_registry() -> TitleRegistry {
    let mut registry = TitleRegistry::new();
    registry.register(Box::new(GtaViRetailProfile::new()));
    registry
}

/// Extension trait providing `TitleRegistry::with_defaults()` without introducing
/// a circular dependency from `larp-title-api` back into `larp-title-gtavi`.
pub trait TitleRegistryDefaultsExt {
    fn with_defaults() -> TitleRegistry;
}

impl TitleRegistryDefaultsExt for TitleRegistry {
    fn with_defaults() -> TitleRegistry {
        default_registry()
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use larp_title_api::{DefaultScarlettProfile, parse_blake3_hex, verify_retail_file_blake3};

    fn synthetic_scarlett_pe64(pe_timestamp: u32, size_of_image: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 0x400];
        let e_lfanew: usize = 0x80;
        buf[0..2].copy_from_slice(b"MZ");
        buf[0x3C..0x40].copy_from_slice(&(e_lfanew as u32).to_le_bytes());
        buf[e_lfanew..e_lfanew + 4].copy_from_slice(b"PE\0\0");

        let fh = e_lfanew + 4;
        buf[fh..fh + 2].copy_from_slice(&larp_pe::MACHINE_AMD64.to_le_bytes());
        buf[fh + 2..fh + 4].copy_from_slice(&1u16.to_le_bytes());
        buf[fh + 4..fh + 8].copy_from_slice(&pe_timestamp.to_le_bytes());
        buf[fh + 16..fh + 18].copy_from_slice(&0xF0u16.to_le_bytes());
        buf[fh + 18..fh + 20].copy_from_slice(&0x0022u16.to_le_bytes());

        let opt = fh + 20;
        buf[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        buf[opt + 4..opt + 8].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 20..opt + 24].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 24..opt + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 40..opt + 42].copy_from_slice(&10u16.to_le_bytes());
        buf[opt + 48..opt + 50].copy_from_slice(&10u16.to_le_bytes());
        buf[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
        buf[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        buf[opt + 68..opt + 70].copy_from_slice(&larp_pe::layout::subsystem::XBOX.to_le_bytes());
        buf[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes());
        buf[opt + 72..opt + 80].copy_from_slice(&0x10_0000u64.to_le_bytes());
        buf[opt + 80..opt + 88].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[opt + 88..opt + 96].copy_from_slice(&0x10_0000u64.to_le_bytes());
        buf[opt + 96..opt + 104].copy_from_slice(&0x1000u64.to_le_bytes());
        buf[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let sec = opt + 0xF0;
        buf[sec..sec + 8].copy_from_slice(b".text\0\0\0");
        buf[sec + 8..sec + 12].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        buf[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes());
        buf[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes());
        buf[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        buf[0x200] = 0xC3;
        buf
    }

    #[test]
    fn registry_selects_gtavi_on_1021_and_degrades_on_tu_or_other_title() {
        let registry = TitleRegistry::with_defaults();
        let pe = synthetic_scarlett_pe64(0x7952_987A, 0x2000);
        let info = ImageInfo::parse(&pe).expect("parse synthetic Scarlett PE64");

        let retail_digest =
            parse_blake3_hex(larp_titledb::RETAIL_1_0_2_1_BLAKE3).expect("valid retail digest");
        let retail_id = ImageIdentity::from_image_info("game_scarlett_master.exe", &info, retail_digest);
        let (profile, matched) = registry
            .match_executable(&info, &retail_id)
            .expect("retail 1.0.2.1 must match GtaViRetailProfile");
        assert_eq!(profile.id(), GtaViRetailProfile::PROFILE_ID);
        assert_eq!(matched.build_label, BuildId::RETAIL_1_0_2_1.version);
        assert_eq!(matched.confidence, MatchConfidence::ExactDigest);
        assert!(!profile.is_fallback());

        let gtavi = GtaViRetailProfile::new();
        assert_eq!(
            gtavi.titledb().entries().len(),
            larp_titledb::RETAIL_1_0_2_1_SYMBOLS.len()
        );
        assert!(gtavi.game_hooks(&retail_id).is_some());
        assert!(gtavi.known_build(&retail_id).is_some());
        assert!(profile.matches_digest(larp_titledb::RETAIL_1_0_2_1_BLAKE3));
        assert!(!profile.hle_quirks().is_empty());
        assert_eq!(profile.memory_hook_specs().len(), hooks::GTAVI_1_0_2_1_HOOK_SPECS.len());
        assert!(
            profile
                .hook_spec(larp_titledb::RETAIL_1_0_2_1_BLAKE3, "settings_copy_site")
                .is_some()
        );
        let mut gtavi_policy = HostPolicy::stock();
        profile.configure_hle_quirks(&mut gtavi_policy);
        assert_eq!(gtavi_policy, hooks::gtavi_1_0_2_1_policy());
        assert_ne!(gtavi_policy, HostPolicy::stock());
        assert_eq!(gtavi_policy.audio_slots_floor, 8);
        assert_eq!(gtavi_policy.frame_ahead_cap, 2);
        assert!(gtavi_policy.allow_async_compute);

        // Synthetic GTA VI 1.0.3 title update must degrade gracefully to fallback.
        let tu_digest = [0x33u8; 32];
        let tu_id = ImageIdentity::from_image_info("game_scarlett_master.exe", &info, tu_digest);
        let (tu_profile, tu_match) = registry
            .match_executable(&info, &tu_id)
            .expect("synthetic 1.0.3 TU must fall back cleanly");
        assert_eq!(tu_profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(tu_match.confidence, MatchConfidence::Fallback);
        assert!(tu_profile.is_fallback());
        assert!(gtavi.game_hooks(&tu_id).is_none());
        assert!(!tu_profile.matches_digest(&tu_id.blake3_hex()));
        assert!(tu_profile.hle_quirks().is_empty());
        assert!(tu_profile.memory_hook_specs().is_empty());
        assert!(tu_profile.hook_spec(&tu_id.blake3_hex(), "settings_copy_site").is_none());

        // Unrelated Scarlett PE32+ title must also route to DefaultScarlettProfile.
        let other_pe = synthetic_scarlett_pe64(0x6800_1234, 0x2000);
        let (other_info, other_id) =
            ImageIdentity::from_pe_bytes("other_scarlett_title.exe", &other_pe)
                .expect("parse other Scarlett PE64");
        let (other_profile, other_match) = registry
            .match_executable(&other_info, &other_id)
            .expect("other Scarlett PE32+ must match fallback");
        assert_eq!(other_profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(other_match.confidence, MatchConfidence::Fallback);
        assert!(other_profile.is_fallback());
        assert!(other_profile.memory_hook_specs().is_empty());
        assert!(other_profile.hle_quirks().is_empty());
    }

    #[test]
    fn retail_pe_immutability_and_bounds_checked_hook_verification() {
        let pe = synthetic_scarlett_pe64(0x7952_987A, 0x2000);
        let info = ImageInfo::parse(&pe).expect("parse PE64");
        let retail_digest =
            parse_blake3_hex(larp_titledb::RETAIL_1_0_2_1_BLAKE3).expect("valid retail digest");
        let id = ImageIdentity::from_image_info("game_scarlett_master.exe", &info, retail_digest);
        let retail_exe = Path::new("C:/Games/GTAVI/game_scarlett_master.exe");
        let cache_dir = Path::new("C:/Cache/ButterCream/images");
        let gtavi = GtaViRetailProfile::new();

        // Reject mutable output path pointing at the retail exe or its folder.
        assert!(matches!(
            TitleContext::dry_run(&id, retail_exe, retail_exe),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));
        assert!(matches!(
            TitleContext::dry_run(&id, retail_exe, Path::new("C:/Games/GTAVI")),
            Err(TitleApiError::ImmutableRetailPath { .. })
        ));

        // Dry-run succeeds with 0 hooks installed and no pointer dereference.
        let dry_ctx = TitleContext::dry_run(&id, retail_exe, cache_dir).expect("valid dry-run");
        let dry_report = gtavi
            .install_memory_hooks(&dry_ctx)
            .expect("dry-run hook report");
        assert_eq!(dry_report.installed, 0);
        assert_eq!(dry_report.failed, 0);
        assert!(!dry_report.notes.is_empty());

        // Tiny synthetic COW slice rejects out-of-bounds symbols without reading OOB.
        let mapped = [0u8; 64];
        let cow_ctx = unsafe {
            TitleContext::with_mapped_image(
                &id,
                retail_exe,
                cache_dir,
                mapped.as_ptr() as usize,
                mapped.len(),
                true,
            )
        }
        .expect("valid COW context");
        let report = gtavi
            .install_memory_hooks(&cow_ctx)
            .expect("bounds-checked hook report");
        assert_eq!(report.installed, 0);
        assert_eq!(
            report.skipped_mismatch,
            gtavi.titledb().entries().len() + hooks::GTAVI_1_0_2_1_HOOK_SPECS.len()
        );
        assert_eq!(report.failed, 0);

        // Non-COW mapping must fail closed before inspecting any guest bytes (§7.0).
        let non_cow_err = unsafe {
            TitleContext::with_mapped_image(
                &id,
                retail_exe,
                cache_dir,
                mapped.as_ptr() as usize,
                mapped.len(),
                false,
            )
        }
        .expect_err("non-COW mapping must be rejected");
        assert!(matches!(non_cow_err, TitleApiError::NonCopyOnWriteMapping));

        // Direct invocation with a non-matching digest installs/touches 0 hooks.
        let other_id = ImageIdentity::from_image_info("other.exe", &info, [0x77u8; 32]);
        let other_ctx = unsafe {
            TitleContext::with_mapped_image(
                &other_id,
                retail_exe,
                cache_dir,
                mapped.as_ptr() as usize,
                mapped.len(),
                true,
            )
        }
        .expect("valid COW context");
        let skipped = gtavi
            .install_memory_hooks(&other_ctx)
            .expect("mismatched digest must skip cleanly");
        assert_eq!(skipped.installed, 0);
        assert_eq!(skipped.skipped_mismatch, 0);
        assert_eq!(skipped.failed, 0);
        assert!(skipped.notes.iter().any(|n| n.starts_with("skipped: digest ")));
    }

    #[test]
    fn resolve_or_default_wires_gtavi_and_preserves_readonly_non_gtavi_scarlett() {
        let registry = TitleRegistry::with_defaults();

        // Retail GTA VI 1.0.2.1 resolves to GtaViRetailProfile (matched_known_title == true).
        let retail_pe = synthetic_scarlett_pe64(0x7952_987A, 0x2000);
        let retail_info = ImageInfo::parse(&retail_pe).expect("parse retail stub PE64");
        let retail_digest =
            parse_blake3_hex(larp_titledb::RETAIL_1_0_2_1_BLAKE3).expect("valid retail digest");
        let retail_id =
            ImageIdentity::from_image_info("game_scarlett_master.exe", &retail_info, retail_digest);
        let (retail_profile, retail_match) =
            registry.resolve_or_default(&retail_info, &retail_id);
        let retail_matched_known =
            !retail_profile.is_fallback() && retail_match.confidence != MatchConfidence::Fallback;
        assert!(retail_matched_known);
        assert_eq!(retail_profile.id(), GtaViRetailProfile::PROFILE_ID);
        assert_eq!(retail_match.build_label, BuildId::RETAIL_1_0_2_1.version);

        // Synthetic non-GTA-VI Scarlett PE32+ resolves to DefaultScarlettProfile with
        // zero hooks, zero GTA VI RVAs executed, and untouched on-disk bytes (§7.0).
        let other_pe = synthetic_scarlett_pe64(0x6900_CAFE, 0x2000);
        let (other_info, other_id) =
            ImageIdentity::from_pe_bytes("synthetic_other_scarlett.exe", &other_pe)
                .expect("parse synthetic non-GTA-VI Scarlett PE64");
        let (other_profile, other_match) = registry.resolve_or_default(&other_info, &other_id);
        let other_matched_known =
            !other_profile.is_fallback() && other_match.confidence != MatchConfidence::Fallback;
        assert!(!other_matched_known);
        assert_eq!(other_profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(other_match.confidence, MatchConfidence::Fallback);

        let retail_dir =
            std::env::temp_dir().join(format!("larp-gtavi-ro-retail-{}", std::process::id()));
        let cache_dir =
            std::env::temp_dir().join(format!("larp-gtavi-ro-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&retail_dir);
        std::fs::create_dir_all(&retail_dir).expect("create temp retail dir");
        let retail_path = retail_dir.join("synthetic_other_scarlett.exe");
        std::fs::write(&retail_path, &other_pe).expect("write temp retail PE");

        verify_retail_file_blake3(&retail_path, other_id.source_blake3)
            .expect("initial read-only BLAKE3 verification must succeed");
        let cow_ctx = unsafe {
            TitleContext::with_mapped_image(
                &other_id,
                &retail_path,
                &cache_dir,
                other_pe.as_ptr() as usize,
                other_pe.len(),
                true,
            )
        }
        .expect("valid COW context for synthetic Scarlett PE");
        let report = other_profile
            .install_memory_hooks(&cow_ctx)
            .expect("default fallback hooks must succeed as no-op");
        assert_eq!(report, HookInstallReport::empty());
        let mut policy = HostPolicy {
            frame_ahead_cap: 3,
            allow_async_compute: true,
            audio_slots_floor: 8,
            render_sim_decouple: true,
            prefer_direct_sm66_bindless: false,
            allow_cross_frame_overlap: true,
        };
        other_profile.configure_hle_quirks(&mut policy);
        assert_eq!(policy, HostPolicy::stock());
        assert_eq!(other_profile.shader_patch_provider().scoped_rule_count(), 0);
        assert!(other_profile.hle_quirks().is_empty());
        assert!(other_profile.memory_hook_specs().is_empty());
        assert!(!other_profile.matches_digest(larp_titledb::RETAIL_1_0_2_1_BLAKE3));
        verify_retail_file_blake3(&retail_path, other_id.source_blake3)
            .expect("retail PE must remain byte-identical on disk (§7.0)");
        let _ = std::fs::remove_dir_all(&retail_dir);
    }
}
