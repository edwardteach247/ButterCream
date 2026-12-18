//! Ordering around the far-structure ray-tracing gathers (`LARP_RT_GATHER_BARRIER`,
//! `LARP_RT_PRIMARY_ISOLATE`, W11A-11).
//!
//! The two V-buffer gathers that trace the far structure with host ray queries —
//! `CS_Primary_GatherVBuffer` (`3592426e3e9142d8`) and
//! `CS_IrradianceCache_GatherVBuffer` (`b58eb3ca6ee46427`) — are preclassified on
//! `HostPipeline` (`rt_gather_primary_far` / `rt_gather_irradiance_far`). On AMD
//! RDNA 2/3/3.5/4 and Intel Arc, omitting a full barrier around those dispatches
//! can hang or remove the device shortly after entering the world.
//!
//! Strictly OFF by default (zero barriers) on NVIDIA and AMD RDNA 1 (and unknown
//! adapters). Ported from `cuddlyblanket/larp-frontier` (`44bb4db`, after
//! `fablinoo/kelvaroq` `0.3.1-test.46`, GPL-3.0-or-later) and
//! `ka1qux/clancy-larp` (`de8f57a`, GPL-3.0-or-later).

use std::sync::OnceLock;

use crate::amdgen::AmdGen;
use crate::vendor::{AMD, INTEL};

/// Navi 48 (RX 9070 / 9070 XT): the RDNA 4 chip that isolates the primary gather after dispatch.
const NAVI_48: u32 = 0x7550;

/// Whether to emit a full barrier before and/or after a far-structure RT gather dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Around {
    pub(crate) before: bool,
    pub(crate) after: bool,
}

/// `[gather barriers, primary isolation]` by default for `vendor:device`.
///
/// - Intel: both on.
/// - AMD RDNA 2, RDNA 3, RDNA 3.5: both on.
/// - AMD RDNA 4: gather barriers on; primary isolation on Navi 48 (`0x7550`) only.
/// - AMD RDNA 1, unknown AMD, NVIDIA, and other vendors: strictly both off.
pub(crate) fn by_card(vendor: u32, device: u32) -> [bool; 2] {
    match vendor {
        INTEL => [true, true],
        AMD => match crate::amdgen::generation(device) {
            Some(AmdGen::Rdna2 | AmdGen::Rdna3 | AmdGen::Rdna35) => [true, true],
            Some(AmdGen::Rdna4) => [true, device == NAVI_48],
            Some(AmdGen::Rdna1) | None => [false, false],
        },
        _ => [false, false],
    }
}

fn asked(setting: Option<&str>, automatic: bool) -> bool {
    match setting.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "off" | "false" | "no") => false,
        Some("1" | "on" | "true" | "yes") => true,
        _ => automatic,
    }
}

/// `[gather barriers, primary isolation]` for the adapter and the two env overrides.
///
/// Primary isolation's default follows gather barriers: turning gather barriers off
/// also disables primary isolation unless `LARP_RT_PRIMARY_ISOLATE` explicitly opts in.
pub(crate) fn ordering(vendor: u32, device: u32, gather: Option<&str>, primary: Option<&str>) -> [bool; 2] {
    let [by_chip, isolated_chip] = by_card(vendor, device);
    let regular = asked(gather, by_chip);
    [regular, asked(primary, regular && isolated_chip)]
}

#[cold]
#[inline(never)]
fn requested() -> [bool; 2] {
    static ON: OnceLock<[bool; 2]> = OnceLock::new();
    *ON.get_or_init(|| {
        let vendor = crate::vendor::vendor();
        let device = crate::vendor::device();
        let gather = std::env::var("LARP_RT_GATHER_BARRIER").ok();
        let primary = std::env::var("LARP_RT_PRIMARY_ISOLATE").ok();
        let [regular, isolate] = ordering(vendor, device, gather.as_deref(), primary.as_deref());
        if regular || isolate || gather.is_some() || primary.is_some() {
            tracing::info!(
                barriers = regular,
                primary_isolated = isolate,
                "host ray tracing: full barriers around far-structure gathers on [{vendor:04x}:{device:04x}] \
                 (LARP_RT_GATHER_BARRIER, LARP_RT_PRIMARY_ISOLATE; default on for AMD RDNA 2/3/4 and Intel Arc)"
            );
        }
        [regular, isolate]
    })
}

/// Pure helper computing [`Around`] from precomputed `HostPipeline` gather flags.
#[inline]
pub(crate) fn around_flags_with(primary: bool, irradiance: bool, regular: bool, isolate: bool) -> Around {
    if !primary && !irradiance {
        return Around::default();
    }
    let mut out = Around::default();
    if primary {
        if isolate {
            out.before = true;
            out.after = true;
        } else if regular {
            out.before = true;
        }
    }
    if irradiance && regular {
        out.before = true;
        out.after = true;
    }
    out
}

/// Barrier placement for a dispatch given `HostPipeline`'s precomputed gather flags.
/// Zero string compares; reads the cached adapter/env policy only when a gather flag is set.
#[inline]
pub(crate) fn around_flags(primary: bool, irradiance: bool) -> Around {
    if !primary && !irradiance {
        return Around::default();
    }
    let [regular, isolate] = requested();
    around_flags_with(primary, irradiance, regular, isolate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vendor::NVIDIA;

    #[test]
    fn defaults_follow_vendor_and_generation() {
        // NVIDIA: strictly off.
        assert_eq!(by_card(NVIDIA, 0x2b85), [false, false]); // RTX 5090
        assert_eq!(by_card(NVIDIA, 0x2684), [false, false]); // RTX 4090
        // Intel Arc: both on.
        assert_eq!(by_card(INTEL, 0xe20b), [true, true]); // Arc B580
        // AMD RDNA 2 / 3 / 3.5: both on.
        assert_eq!(by_card(AMD, 0x73bf), [true, true]); // RX 6800 XT (RDNA 2)
        assert_eq!(by_card(AMD, 0x744c), [true, true]); // RX 7900 GRE (RDNA 3)
        assert_eq!(by_card(AMD, 0x1586), [true, true]); // Strix Halo (RDNA 3.5)
        // AMD RDNA 4: gather on; primary isolation on Navi 48 only.
        assert_eq!(by_card(AMD, 0x7550), [true, true]); // RX 9070 XT (Navi 48)
        assert_eq!(by_card(AMD, 0x7590), [true, false]); // RX 9060 XT
        // AMD RDNA 1 and unknown AMD: strictly off.
        assert_eq!(by_card(AMD, 0x731f), [false, false]); // RX 5700 XT (RDNA 1)
        assert_eq!(by_card(AMD, 0x164e), [false, false]); // unknown AMD iGPU
        // Unknown / software vendor: off.
        assert_eq!(by_card(0, 0), [false, false]);
        assert_eq!(by_card(0x1414, 0x008c), [false, false]);
    }

    #[test]
    fn env_overrides_follow_precedence() {
        assert_eq!(ordering(NVIDIA, 0x2b85, Some("1"), None), [true, false]);
        assert_eq!(ordering(NVIDIA, 0x2b85, None, Some("on")), [false, true]);
        assert_eq!(ordering(AMD, 0x731f, Some("true"), None), [true, false]);
        assert_eq!(ordering(AMD, 0x744c, Some("0"), None), [false, false]);
        assert_eq!(ordering(AMD, 0x744c, Some("off"), Some("1")), [false, true]);
        assert_eq!(ordering(INTEL, 0xe20b, None, Some("false")), [true, false]);
        assert_eq!(ordering(AMD, 0x7550, Some("no"), None), [false, false]);
    }

    #[test]
    fn around_flags_with_matches_gather_policy() {
        assert_eq!(around_flags_with(false, false, true, true), Around::default());
        assert_eq!(around_flags_with(true, false, true, true), Around { before: true, after: true });
        assert_eq!(around_flags_with(true, false, true, false), Around { before: true, after: false });
        assert_eq!(around_flags_with(true, false, false, true), Around { before: true, after: true });
        assert_eq!(around_flags_with(true, false, false, false), Around::default());
        assert_eq!(around_flags_with(false, true, true, false), Around { before: true, after: true });
        assert_eq!(around_flags_with(false, true, false, true), Around::default());
        assert_eq!(around_flags_with(false, true, false, false), Around::default());
    }
}
