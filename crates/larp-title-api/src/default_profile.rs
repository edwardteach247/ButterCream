//! Generic fallback cartridge for any valid Xbox Series X|S (Scarlett / GDK)
//! PE32+ executable (`NS4-5`).
//!
//! Installs zero title-specific memory hooks, exposes [`NoopShaderPatchProvider`],
//! and configures conservative stock [`HostPolicy`] defaults so unknown titles
//! or future title updates degrade cleanly instead of applying mismatched RVAs.

use larp_pe::{ImageInfo, MACHINE_AMD64, layout};

use crate::{
    HookInstallReport, HostPolicy, ImageIdentity, MatchConfidence, NoopShaderPatchProvider,
    ShaderPatchProvider, TitleApiError, TitleContext, TitleMatch, TitleProfile,
};

const NOOP_SHADER_PATCHES: NoopShaderPatchProvider = NoopShaderPatchProvider;

/// Case-insensitive DLL import prefixes identifying Xbox Series X|S / GDK titles
/// built with a Windows GUI/CUI PE subsystem header instead of `SUBSYSTEM_XBOX`.
const SCARLETT_IMPORT_MARKERS: &[&str] = &[
    "d3d12_xs",
    "xg_xs",
    "xaudio2",
    "gameinput",
    "xgamesave",
    "dstorage",
    "xgame",
    "xbapp",
    "xsapi",
];

/// Generic fallback [`TitleProfile`] matching any valid Scarlett PE32+ executable.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultScarlettProfile;

impl DefaultScarlettProfile {
    pub const PROFILE_ID: &'static str = "default-scarlett";
    pub const TITLE_NAME: &'static str = "Generic Scarlett Title";
    pub const BUILD_LABEL: &'static str = "unknown";

    pub const fn new() -> Self {
        Self
    }
}

/// Returns `true` when `info` looks like a valid AMD64 Xbox Series X|S executable.
///
/// Accepts `IMAGE_SUBSYSTEM_XBOX` (14) and `IMAGE_SUBSYSTEM_XBOX_CODE_CATALOG` (17)
/// directly, plus non-DLL AMD64 executables importing GDK/Scarlett system DLLs.
pub fn is_scarlett_pe64(info: &ImageInfo) -> bool {
    if info.machine != MACHINE_AMD64
        || info.is_dll()
        || info.size_of_image == 0
        || info.sections.is_empty()
    {
        return false;
    }
    if matches!(
        info.subsystem,
        layout::subsystem::XBOX | layout::subsystem::XBOX_CODE_CATALOG
    ) {
        return true;
    }
    has_scarlett_import(info)
}

fn has_scarlett_import(info: &ImageInfo) -> bool {
    info.imports
        .iter()
        .chain(info.delay_imports.iter())
        .any(|module| {
            let lower = module.dll.to_ascii_lowercase();
            SCARLETT_IMPORT_MARKERS
                .iter()
                .any(|marker| lower.contains(marker))
        })
}

impl TitleProfile for DefaultScarlettProfile {
    fn id(&self) -> &'static str {
        Self::PROFILE_ID
    }

    fn match_executable(
        &self,
        info: &ImageInfo,
        _identity: &ImageIdentity,
    ) -> Option<TitleMatch> {
        if !is_scarlett_pe64(info) {
            return None;
        }
        Some(TitleMatch {
            profile_id: Self::PROFILE_ID,
            title_name: Self::TITLE_NAME,
            build_label: Self::BUILD_LABEL,
            confidence: MatchConfidence::Fallback,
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
        &NOOP_SHADER_PATCHES
    }

    fn configure_hle_quirks(&self, policy: &mut HostPolicy) {
        *policy = HostPolicy::stock();
    }

    fn is_fallback(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::tests::synthetic_pe64;
    use crate::{ShaderPatchQuery, ShaderStage};

    #[test]
    fn matches_synthetic_non_gtavi_scarlett_pe64_and_uses_stock_policy() {
        let pe = synthetic_pe64(
            0x6700_0001,
            0x2000,
            layout::subsystem::XBOX,
            0x0022,
        );
        let (info, id) =
            ImageIdentity::from_pe_bytes("synthetic_scarlett_app.exe", &pe).expect("parse PE64");
        let profile = DefaultScarlettProfile::new();

        let matched = profile
            .match_executable(&info, &id)
            .expect("XBOX subsystem PE32+ must match fallback");
        assert_eq!(matched.profile_id, DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(matched.confidence, MatchConfidence::Fallback);
        assert!(profile.is_fallback());
        assert!(!profile.matches_digest(&id.blake3_hex()));
        assert!(profile.hle_quirks().is_empty());
        assert!(profile.memory_hook_specs().is_empty());
        assert!(profile.hook_spec(&id.blake3_hex(), "settings_copy_site").is_none());

        let ctx = TitleContext::dry_run(
            &id,
            Path::new("C:/Games/Other/synthetic_scarlett_app.exe"),
            Path::new("C:/Cache/ButterCream/images"),
        )
        .expect("valid context");
        let report = profile.install_memory_hooks(&ctx).expect("install noop hooks");
        assert_eq!(report.installed, 0);
        assert_eq!(report.skipped_mismatch, 0);
        assert_eq!(report.failed, 0);
        assert!(report.is_clean());

        let mut policy = HostPolicy {
            frame_ahead_cap: 4,
            allow_async_compute: true,
            audio_slots_floor: 8,
            render_sim_decouple: true,
            prefer_direct_sm66_bindless: false,
            allow_cross_frame_overlap: true,
        };
        profile.configure_hle_quirks(&mut policy);
        assert_eq!(policy, HostPolicy::stock());

        let provider = profile.shader_patch_provider();
        assert_eq!(provider.provider_id(), "noop");
        assert_eq!(provider.scoped_rule_count(), 0);
        assert!(
            provider
                .decide(&ShaderPatchQuery {
                    container_hash: 0x1111_2222_3333_4444,
                    code_hash: 0x5555_6666_7777_8888,
                    gfx10_len: 128,
                    gfx10_fnv: 0x9999_AAAA_BBBB_CCCC,
                    stage: ShaderStage::Pixel,
                })
                .is_none()
        );
    }

    #[test]
    fn matches_xbox_code_catalog_and_rejects_dll_or_plain_win32_gui() {
        let catalog_pe = synthetic_pe64(
            1,
            0x2000,
            layout::subsystem::XBOX_CODE_CATALOG,
            0x0022,
        );
        let (catalog_info, catalog_id) =
            ImageIdentity::from_pe_bytes("catalog.exe", &catalog_pe).expect("parse catalog");
        assert!(
            DefaultScarlettProfile::new()
                .match_executable(&catalog_info, &catalog_id)
                .is_some()
        );

        let dll_pe = synthetic_pe64(
            1,
            0x2000,
            layout::subsystem::XBOX,
            layout::file_flags::DLL | 0x0022,
        );
        let (dll_info, dll_id) =
            ImageIdentity::from_pe_bytes("lib.dll", &dll_pe).expect("parse dll");
        assert!(
            DefaultScarlettProfile::new()
                .match_executable(&dll_info, &dll_id)
                .is_none()
        );

        let win32_pe = synthetic_pe64(
            1,
            0x2000,
            layout::subsystem::WINDOWS_GUI,
            0x0022,
        );
        let (win32_info, win32_id) =
            ImageIdentity::from_pe_bytes("notepad.exe", &win32_pe).expect("parse win32");
        assert!(
            DefaultScarlettProfile::new()
                .match_executable(&win32_info, &win32_id)
                .is_none()
        );
    }
}
