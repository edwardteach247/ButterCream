//! Ordered cartridge registry selecting the highest-confidence [`TitleProfile`]
//! and degrading cleanly to [`DefaultScarlettProfile`] (or a custom fallback).

use larp_pe::ImageInfo;

use crate::{
    DefaultScarlettProfile, ImageIdentity, MatchConfidence, TitleApiError, TitleMatch,
    TitleProfile,
};

/// Ordered collection of concrete [`TitleProfile`] cartridges plus a fallback profile.
pub struct TitleRegistry {
    profiles: Vec<Box<dyn TitleProfile>>,
    fallback: Box<dyn TitleProfile>,
}

impl TitleRegistry {
    /// Creates an empty registry backed by [`DefaultScarlettProfile`].
    pub fn new() -> Self {
        Self::with_fallback(Box::new(DefaultScarlettProfile::new()))
    }

    /// Creates an empty registry with a custom fallback profile.
    pub fn with_fallback(fallback: Box<dyn TitleProfile>) -> Self {
        Self {
            profiles: Vec::new(),
            fallback,
        }
    }

    /// Registers a concrete title cartridge.
    ///
    /// Profiles are evaluated in registration order; ties in [`crate::MatchConfidence`]
    /// are broken in favor of the earlier registration.
    pub fn register(&mut self, profile: Box<dyn TitleProfile>) {
        self.profiles.push(profile);
    }

    /// Replaces the fallback profile used when no concrete cartridge matches.
    pub fn set_fallback(&mut self, fallback: Box<dyn TitleProfile>) {
        self.fallback = fallback;
    }

    /// Returns the registered concrete cartridges.
    #[inline]
    pub fn profiles(&self) -> &[Box<dyn TitleProfile>] {
        &self.profiles
    }

    /// Returns the active fallback profile.
    #[inline]
    pub fn fallback(&self) -> &dyn TitleProfile {
        self.fallback.as_ref()
    }

    /// Matches a parsed PE32+ executable against concrete cartridges first,
    /// selecting the highest-confidence match, then falling back cleanly.
    pub fn match_executable(
        &self,
        info: &ImageInfo,
        identity: &ImageIdentity,
    ) -> Option<(&dyn TitleProfile, TitleMatch)> {
        let mut best: Option<(&dyn TitleProfile, TitleMatch)> = None;
        for profile in &self.profiles {
            if let Some(candidate) = profile.match_executable(info, identity) {
                let replace = best
                    .as_ref()
                    .is_none_or(|(_, cur)| candidate.confidence > cur.confidence);
                if replace {
                    best = Some((profile.as_ref(), candidate));
                }
            }
        }
        if best.is_some() {
            return best;
        }
        self.fallback
            .match_executable(info, identity)
            .map(|m| (self.fallback.as_ref(), m))
    }

    /// Matches a parsed PE32+ executable against concrete cartridges first,
    /// falling back unconditionally to [`Self::fallback`] when no concrete
    /// cartridge (or even `fallback.match_executable`) accepts the image.
    pub fn resolve_or_default<'a>(
        &'a self,
        info: &ImageInfo,
        identity: &ImageIdentity,
    ) -> (&'a dyn TitleProfile, TitleMatch) {
        if let Some(hit) = self.match_executable(info, identity) {
            return hit;
        }
        (
            self.fallback.as_ref(),
            TitleMatch {
                profile_id: self.fallback.id(),
                title_name: DefaultScarlettProfile::TITLE_NAME,
                build_label: DefaultScarlettProfile::BUILD_LABEL,
                confidence: MatchConfidence::Fallback,
            },
        )
    }

    /// Convenience helper parsing PE32+ bytes, computing BLAKE3, and matching.
    pub fn match_bytes(
        &self,
        image_name: impl Into<String>,
        pe_bytes: &[u8],
    ) -> Result<(ImageInfo, ImageIdentity, Option<(&dyn TitleProfile, TitleMatch)>), TitleApiError>
    {
        let (info, identity) = ImageIdentity::from_pe_bytes(image_name, pe_bytes)?;
        let matched = self.match_executable(&info, &identity);
        Ok((info, identity, matched))
    }
}

impl Default for TitleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::synthetic_pe64;
    use crate::{
        HookInstallReport, HostPolicy, MatchConfidence, NoopShaderPatchProvider,
        ShaderPatchProvider, TitleContext,
    };

    const NOOP: NoopShaderPatchProvider = NoopShaderPatchProvider;

    struct StubProfile {
        id: &'static str,
        match_name: &'static str,
        confidence: MatchConfidence,
    }

    impl TitleProfile for StubProfile {
        fn id(&self) -> &'static str {
            self.id
        }

        fn match_executable(
            &self,
            _info: &ImageInfo,
            identity: &ImageIdentity,
        ) -> Option<TitleMatch> {
            (identity.image_name == self.match_name).then_some(TitleMatch {
                profile_id: self.id,
                title_name: "Stub",
                build_label: "1.0",
                confidence: self.confidence,
            })
        }

        fn install_memory_hooks(
            &self,
            _ctx: &TitleContext<'_>,
        ) -> Result<HookInstallReport, TitleApiError> {
            Ok(HookInstallReport::empty())
        }

        fn shader_patch_provider(&self) -> &dyn ShaderPatchProvider {
            &NOOP
        }

        fn configure_hle_quirks(&self, _policy: &mut HostPolicy) {}
    }

    #[test]
    fn prefers_highest_confidence_cartridge_and_falls_back_cleanly() {
        let mut reg = TitleRegistry::new();
        reg.register(Box::new(StubProfile {
            id: "sig-stub",
            match_name: "demo.exe",
            confidence: MatchConfidence::BuildSignature,
        }));
        reg.register(Box::new(StubProfile {
            id: "exact-stub",
            match_name: "demo.exe",
            confidence: MatchConfidence::ExactDigest,
        }));

        let pe = synthetic_pe64(1, 0x2000, larp_pe::layout::subsystem::XBOX, 0x0022);
        let (_, _, hit) = reg.match_bytes("demo.exe", &pe).expect("match bytes");
        let (profile, m) = hit.expect("concrete cartridge must match");
        assert_eq!(profile.id(), "exact-stub");
        assert_eq!(m.confidence, MatchConfidence::ExactDigest);
        assert!(!profile.is_fallback());

        let (_, _, fb) = reg.match_bytes("unknown.exe", &pe).expect("match bytes");
        let (fb_profile, fb_match) = fb.expect("fallback must match unknown Scarlett PE");
        assert_eq!(fb_profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(fb_match.confidence, MatchConfidence::Fallback);
        assert!(fb_profile.is_fallback());

        let win32 = synthetic_pe64(1, 0x2000, larp_pe::layout::subsystem::WINDOWS_GUI, 0x0022);
        let (win32_info, win32_id) =
            ImageIdentity::from_pe_bytes("plain.exe", &win32).expect("parse plain PE64");
        assert!(reg.match_executable(&win32_info, &win32_id).is_none());
        let (def_profile, def_match) = reg.resolve_or_default(&win32_info, &win32_id);
        assert_eq!(def_profile.id(), DefaultScarlettProfile::PROFILE_ID);
        assert_eq!(def_match.confidence, MatchConfidence::Fallback);
        assert!(def_profile.is_fallback());
    }
}
