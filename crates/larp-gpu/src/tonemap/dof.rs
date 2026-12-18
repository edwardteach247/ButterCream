//! Depth of Field pipeline catalog and live runtime toggle (`LARP_DOF`, default `true`).
//!
//! Ported from `57-larp-more-better` (`af6892c`, `crates/larp-gpu/src/dof.rs`,
//! GPL-3.0-or-later). Purely runtime: never alters shader cache keys, PSO blob
//! keys, or `LARP_SKIP_PIPELINES`.

#![allow(dead_code)]

use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};

/// What a program of the depth-of-field effect does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Focus,
    Lens,
    Downsample,
    Classify,
    Args,
    Prefilter,
    SkipPrefilter,
    Blur,
    Composite,
    SkipComposite,
    /// Temporal resolve of a frame with DoF: never skipped.
    AwareResolve,
}

/// A program of the effect: first 16 hex digits of its container hash, stage,
/// title name, and role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Program {
    pub hash: &'static str,
    pub stage: &'static str,
    pub name: &'static str,
    pub role: Role,
}

const fn p(hash: &'static str, name: &'static str, role: Role) -> Program {
    let stage = match name.as_bytes()[0] {
        b'C' => "compute",
        _ => "pixel",
    };
    Program { hash, stage, name, role }
}

/// The DoF programs of build 1.0.2.1, in the order the title creates them.
pub const PROGRAMS: &[Program] = &[
    p("4996d173208d83eb", "CS_AutofocusSceneDepthScanInitialReduction_cac01a67", Role::Focus),
    p("c3ed1564a33b2649", "CS_AutofocusSceneDepthScanFinalReduction_a00a21f4", Role::Focus),
    p("2bfdc19dc1f25b3a", "CS_ComputeLensParameters_42442947", Role::Lens),
    p("317f9d22d946ff2e", "CS_TileClassificationDownsample8x8_3a39267b", Role::Classify),
    p("291822a279c07067", "CS_DOF2TileClassificationDownsample8x8_3a39267b", Role::Classify),
    p("6aa0d2e1c65940f3", "CS_TileClassificationDownsample3x3_202d41a7", Role::Classify),
    p("2b17036bf3a1d615", "CS_TileClassificationNeighborhood3x3_f310e022", Role::Classify),
    p(
        "f83f0ca30c60c3ac",
        "CS_TileClassificationNeighborhood3x3WithLookingGlassMask_f310e022",
        Role::Classify,
    ),
    p("f8a6133bfedc5759", "CS_TileClassificationNeighborhoodBoundary_38d976c4", Role::Classify),
    p("625d0224090f4914", "CS_PrefilterColor_ff3b9f16", Role::Prefilter),
    p(
        "445c61b3089eb8f0",
        "CS_TileClassificationNeighborhoodBoundaryWithLookingGlassMask_38d976c4",
        Role::Classify,
    ),
    p("44fdeb707f882b7d", "CS_PrefilterBoundaryColor_2f0c1193", Role::Prefilter),
    p("eeed5064d5ad1c77", "CS_PrefilterColorFullRes_ff3b9f16", Role::Prefilter),
    p("2d6aa72e59ad512f", "CS_PrefilterBoundaryColorFullRes_2f0c1193", Role::Prefilter),
    p("3e899614f7e93280", "CS_SkipPrefilterColor_396b0e7d", Role::SkipPrefilter),
    p("71a05a51672e23a0", "CS_SimpleMainBlur_84889d4c", Role::Blur),
    p("03c01507703d7449", "CS_MainBlur_446b3af2", Role::Blur),
    p("0e0a8a266fe79a4a", "CS_SkipComposite_a818a0ae", Role::SkipComposite),
    p("e080e6a7cfb63a5b", "CS_ResetIndirectArgsBuffer_6615455a", Role::Args),
    p("8bdf68156179f2a0", "CS_Composite_19260497", Role::Composite),
    p("83d6b67393c1aa6d", "CS_SceneColorTemporalResolveDOFAware_ecd3fb1f", Role::AwareResolve),
    p(
        "857144d087e8dbcb",
        "CS_SceneColorTemporalResolveWithLumaDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p(
        "c89f7bd38af4f529",
        "CS_SceneColorTemporalResolveDualOutputDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p(
        "b2b1ea29bc3987db",
        "CS_SceneColorTemporalResolveDualOutputWithLumaDOFAware_ecd3fb1f",
        Role::AwareResolve,
    ),
    p("2d4c9dc7640457e3", "PS_DownsampleDepth_03f5dec9", Role::Downsample),
    p("121bc9395ebef4c4", "PS_CopyDepth_03f5dec9", Role::Downsample),
    p("f987c56098b9faff", "PS_DownsampleColorAndCoC_2b2010b8", Role::Downsample),
    p("4786c6423491f17d", "PS_CopyColorAndCoC_c03c8b08", Role::Downsample),
    p("1dca253e4b0cc674", "PS_ClassificationTileDownsampleHorizontal_1ee0b30c", Role::Classify),
    p("6fb761d66618176d", "PS_ClassificationTileDownsampleVertical_48d51892", Role::Classify),
    p("d3a69677311a5eae", "PS_ClassificationTileNeighborhood_48d51892", Role::Classify),
    p("517d613c209f134e", "PS_PrefilterColor_dc42531a", Role::Prefilter),
    p("fa656998b7943391", "PS_PrefilterColorFullRes_dc42531a", Role::Prefilter),
    p("b8f550455b003db7", "PS_MainBlur_63780026", Role::Blur),
    p("fc1d3a0b71275bae", "PS_Composite_1c84c9be", Role::Composite),
    p("456f02b52910aabc", "PS_CompositeIndirectDrawBlend_b2bfd10d", Role::Composite),
];

/// Hash of the title's built-in `CS_SkipComposite` stand-in, which binds a
/// strict subset of `CS_Composite` (`8bdf68156179f2a0`) and copies unblurred
/// scene color to `u7`.
pub(crate) const SKIP_COMPOSITE_HASH: &str = "0e0a8a266fe79a4a";

/// Runtime action taken for a pipeline when Depth of Field is disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Keep,
    Skip,
    SkipWhenComputeCompositeReady,
    SubstituteSkipComposite,
}

static ENABLED: AtomicBool = AtomicBool::new(true);
static INIT: Once = Once::new();

fn parse_enabled(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn ensure_init() {
    INIT.call_once(|| {
        let on = parse_enabled(std::env::var("LARP_DOF").ok().as_deref());
        ENABLED.store(on, Ordering::Release);
        if !on {
            tracing::info!("depth of field: disabled at startup (LARP_DOF=0)");
        }
    });
}

/// Whether Depth of Field rendering is currently enabled (`LARP_DOF`, default `true`).
#[inline]
pub fn enabled() -> bool {
    ensure_init();
    ENABLED.load(Ordering::Acquire)
}

/// Enables or disables Depth of Field live at runtime (zero shader/PSO cache impact).
pub fn set_enabled(on: bool) {
    ensure_init();
    if ENABLED.swap(on, Ordering::AcqRel) != on {
        tracing::info!(enabled = on, "depth of field: toggled live");
    }
}

/// Looks up a DoF program by its 16-hex-digit hash.
pub fn program(hash: &str) -> Option<&'static Program> {
    PROGRAMS.iter().find(|p| p.hash == hash)
}

/// Classifies the runtime DoF-off action for a pipeline's shader hashes.
pub(crate) fn action_for_hashes<'a>(hashes: impl IntoIterator<Item = &'a str>, rt0_blend: bool) -> Action {
    let mut action = Action::Keep;
    for hash in hashes {
        let Some(prog) = program(hash) else {
            continue;
        };
        let next = match (prog.stage, prog.role, prog.hash) {
            ("compute", Role::Composite, _) => Action::SubstituteSkipComposite,
            ("compute", Role::Blur, _) => Action::SkipWhenComputeCompositeReady,
            ("pixel", Role::Composite, "456f02b52910aabc") => Action::Skip,
            ("pixel", Role::Composite, _) if rt0_blend => Action::Skip,
            _ => Action::Keep,
        };
        if next == Action::SubstituteSkipComposite {
            return Action::SubstituteSkipComposite;
        }
        if next != Action::Keep && action == Action::Keep {
            action = next;
        } else if next == Action::Skip {
            action = Action::Skip;
        }
    }
    action
}

/// Helper deciding whether a pipeline should be skipped given its classified `action`.
#[inline]
pub(crate) fn should_skip(action: Action, dof_enabled: bool, skip_composite_ready: bool) -> bool {
    if dof_enabled {
        return false;
    }
    match action {
        Action::Skip => true,
        Action::SkipWhenComputeCompositeReady => skip_composite_ready,
        Action::Keep | Action::SubstituteSkipComposite => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_program_is_unique_and_well_formed() {
        for (i, p) in PROGRAMS.iter().enumerate() {
            assert!(p.hash.len() == 16 && p.hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')), "{}", p.name);
            assert!(!PROGRAMS[..i].iter().any(|q| q.hash == p.hash || q.name == p.name), "{}", p.name);
            assert_eq!(program(p.hash), Some(p));
            assert_eq!(p.stage, if p.name.starts_with("CS_") { "compute" } else { "pixel" });
        }
    }

    #[test]
    fn parse_enabled_and_action_classification_match_upstream() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some(" no ")));

        assert_eq!(action_for_hashes(["456f02b52910aabc"], false), Action::Skip);
        assert_eq!(action_for_hashes(["03c01507703d7449"], false), Action::SkipWhenComputeCompositeReady);
        assert_eq!(action_for_hashes(["71a05a51672e23a0"], false), Action::SkipWhenComputeCompositeReady);
        assert_eq!(action_for_hashes(["b8f550455b003db7"], true), Action::Keep);
        assert_eq!(action_for_hashes(["fc1d3a0b71275bae"], false), Action::Keep);
        assert_eq!(action_for_hashes(["fc1d3a0b71275bae"], true), Action::Skip);
        assert_eq!(action_for_hashes(["8bdf68156179f2a0"], false), Action::SubstituteSkipComposite);
        assert_eq!(action_for_hashes([SKIP_COMPOSITE_HASH], false), Action::Keep);
        for prog in PROGRAMS.iter().filter(|p| p.role == Role::AwareResolve) {
            assert_eq!(action_for_hashes([prog.hash], true), Action::Keep);
        }
        assert!(should_skip(Action::SkipWhenComputeCompositeReady, false, true));
        assert!(!should_skip(Action::SkipWhenComputeCompositeReady, false, false));
        assert!(!should_skip(Action::Skip, true, true));

        let prev = enabled();
        set_enabled(false);
        assert!(!enabled());
        set_enabled(true);
        assert!(enabled());
        set_enabled(prev);
    }
}
