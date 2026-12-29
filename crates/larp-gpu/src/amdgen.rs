//! AMD GPU generation lookup by PCI DeviceId (`17-revive` `15e0e1b`, `38-neon-tequila` `63fa2eb`,
//! `07-oceandrive` `d6a8f568` / `iceboerg00/larp-amd`, GPL-3.0-or-later).

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AmdGen {
    Rdna1,
    Rdna2,
    Rdna3,
    /// RDNA 3.5 APUs (Strix Halo, Strix Point, Krackan Point).
    Rdna35,
    Rdna4,
}

impl AmdGen {
    #[allow(dead_code)]
    pub(crate) fn name(self) -> &'static str {
        match self {
            AmdGen::Rdna1 => "RDNA 1 (RX 5000)",
            AmdGen::Rdna2 => "RDNA 2 (RX 6000)",
            AmdGen::Rdna3 => "RDNA 3 (RX 7000)",
            AmdGen::Rdna35 => "RDNA 3.5 (Strix Halo / Point)",
            AmdGen::Rdna4 => "RDNA 4 (RX 9000)",
        }
    }
}

pub(crate) fn generation(device_id: u32) -> Option<AmdGen> {
    match device_id {
        0x7310..=0x737f => Some(AmdGen::Rdna1),
        // RX 7600M XT (0x73F0, Navi 33) is an RDNA 3 exception inside the Navi 23 range (`17-revive 8e77947`).
        // Phoenix (0x15BF, 0x15C8, 0x164F) and Hawk Point (0x1900, 0x1901) are RDNA 3 APUs (`WL3-A5`, `WL-B04`, clean-room).
        0x73f0 | 0x7440..=0x749f | 0x15bf | 0x15c8 | 0x164f | 0x1900 | 0x1901 => Some(AmdGen::Rdna3),
        // RX 6000 discrete + Rembrandt RDNA 2 APU (`0x1681`, `gfx1035`, `L10-univied ff0ef27`).
        0x73a0..=0x73ff | 0x7420..=0x743f | 0x1681 => Some(AmdGen::Rdna2),
        // Strix Halo (0x1586: Radeon 8060S/8050S/8040S), Strix Point (0x150e: 890M/880M),
        // Krackan Point (0x1114, 0x1902: 860M/840M, `WL-B04`, clean-room).
        0x1586 | 0x150e | 0x1114 | 0x1902 => Some(AmdGen::Rdna35),
        0x7500..=0x75ff => Some(AmdGen::Rdna4),
        _ => None,
    }
}

/// The car-glass pixel shader gated on RX 9000 / unrecognized Radeon GPUs (`07-oceandrive` `d6a8f568`).
pub(crate) const CAR_GLASS_SHADER: &str = "b37565055f2f7d3b";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CarGlassMode {
    Auto,
    On,
    Off,
}

impl CarGlassMode {
    pub(crate) fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("1" | "on" | "true" | "yes") => Self::On,
            Some("0" | "off" | "false" | "no") => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// Car-glass shader (`b37565055f2f7d3b`) gating: allowed on non-AMD cards and
/// verified RX 6000 (`Rdna2`) / RX 7000 (`Rdna3`), disabled by default on RX 9000
/// (`Rdna4`) and unrecognized AMD adapters unless `LARP_AMD_CAR_GLASS=on`.
pub(crate) fn car_glass_allowed(is_amd: bool, generation: Option<AmdGen>, mode: CarGlassMode) -> bool {
    match mode {
        CarGlassMode::On => true,
        CarGlassMode::Off => false,
        CarGlassMode::Auto => !is_amd || matches!(generation, Some(AmdGen::Rdna2 | AmdGen::Rdna3)),
    }
}

pub(crate) fn car_glass_allowed_for_host() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| {
        let mode = CarGlassMode::parse(std::env::var("LARP_AMD_CAR_GLASS").ok().as_deref());
        let is_amd = crate::host::host().is_some_and(|h| h.is_amd());
        let amd_gen = crate::host::host().and_then(|h| h.amd_generation());
        let allowed = car_glass_allowed(is_amd, amd_gen, mode);
        if is_amd && !allowed {
            tracing::info!(
                shader = CAR_GLASS_SHADER,
                generation = ?amd_gen,
                "AMD: car-glass shader disabled on this Radeon generation (LARP_AMD_CAR_GLASS=on forces)"
            );
        }
        allowed
    })
}

/// Radeon texture remap synchronization policy (`LARP_AMD_REMAP_SYNC`):
/// defaults ON for AMD Radeon adapters, OFF otherwise (`=0` opt-out, `=1` force on).
pub(crate) fn remap_sync_enabled_for(is_amd: bool, raw: Option<&str>) -> bool {
    match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        Some("1" | "true" | "on" | "yes") => true,
        _ => is_amd,
    }
}

pub(crate) fn remap_sync_active() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let is_amd = crate::host::host().is_some_and(|h| h.is_amd());
        let on = remap_sync_enabled_for(is_amd, std::env::var("LARP_AMD_REMAP_SYNC").ok().as_deref());
        if on {
            tracing::info!("AMD: synchronized texture remap enabled (LARP_AMD_REMAP_SYNC)");
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use super::{AmdGen, CarGlassMode, car_glass_allowed, generation, remap_sync_enabled_for};

    #[test]
    fn pci_ids_map_to_expected_rdna_generations() {
        assert_eq!(generation(0x731F), Some(AmdGen::Rdna1));
        assert_eq!(generation(0x73BF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x73DF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x73FF), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x743F), Some(AmdGen::Rdna2));
        assert_eq!(generation(0x73F0), Some(AmdGen::Rdna3)); // RX 7600M XT (Navi 33)
        assert_eq!(generation(0x744C), Some(AmdGen::Rdna3));
        assert_eq!(generation(0x7480), Some(AmdGen::Rdna3));
        assert_eq!(generation(0x15BF), Some(AmdGen::Rdna3)); // Phoenix
        assert_eq!(generation(0x15C8), Some(AmdGen::Rdna3)); // Phoenix 2
        assert_eq!(generation(0x164F), Some(AmdGen::Rdna3)); // Phoenix APU (`WL-B04`)
        assert_eq!(generation(0x1900), Some(AmdGen::Rdna3)); // Hawk Point
        assert_eq!(generation(0x1901), Some(AmdGen::Rdna3)); // Hawk Point
        assert_eq!(generation(0x1586), Some(AmdGen::Rdna35));
        assert_eq!(generation(0x150E), Some(AmdGen::Rdna35));
        assert_eq!(generation(0x1114), Some(AmdGen::Rdna35));
        assert_eq!(generation(0x1902), Some(AmdGen::Rdna35)); // Krackan Point (`WL-B04`)
        assert_eq!(generation(0x7550), Some(AmdGen::Rdna4));
        assert_eq!(generation(0x7590), Some(AmdGen::Rdna4));
        assert_eq!(generation(0x164E), None);
    }

    #[test]
    fn car_glass_gating_respects_radeon_generation_and_overrides() {
        assert!(car_glass_allowed(false, None, CarGlassMode::Auto));
        assert!(car_glass_allowed(true, Some(AmdGen::Rdna2), CarGlassMode::Auto));
        assert!(car_glass_allowed(true, Some(AmdGen::Rdna3), CarGlassMode::Auto));
        assert!(!car_glass_allowed(true, Some(AmdGen::Rdna35), CarGlassMode::Auto));
        assert!(!car_glass_allowed(true, Some(AmdGen::Rdna4), CarGlassMode::Auto));
        assert!(!car_glass_allowed(true, Some(AmdGen::Rdna1), CarGlassMode::Auto));
        assert!(!car_glass_allowed(true, None, CarGlassMode::Auto));
        assert!(car_glass_allowed(true, Some(AmdGen::Rdna4), CarGlassMode::parse(Some("on"))));
        assert!(!car_glass_allowed(true, Some(AmdGen::Rdna2), CarGlassMode::parse(Some("off"))));
    }

    #[test]
    fn remap_sync_defaults_to_amd_and_honors_overrides() {
        assert!(!remap_sync_enabled_for(false, None));
        assert!(remap_sync_enabled_for(true, None));
        assert!(!remap_sync_enabled_for(true, Some("0")));
        assert!(remap_sync_enabled_for(false, Some("1")));
    }
}
