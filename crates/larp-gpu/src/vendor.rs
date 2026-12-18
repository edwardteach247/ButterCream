//! The host card's maker, and what the layer does differently by it. Decided
//! once, when the host device is made ([`at_device`], before Streamline and
//! before the first translation):
//!
//! - NVIDIA only: DLSS, DLSS Ray Reconstruction, DLSS frame generation,
//!   Streamline, Reflex and the driver profile ([`nvidia_only`]). On another
//!   card the upscaler and the frame generator fall back to AMD's FSR
//!   (`crate::dlss`, `crate::dlssfg`), whatever the settings say.
//! - Wave size: the console's wave64 compute programs run as they are on a
//!   card whose waves reach 64 lanes (AMD), in 32-lane forms elsewhere
//!   (NVIDIA, Intel). `LARP_HOST_MAX_WAVE=32` asks for the 32-lane forms on
//!   AMD too, for comparing ([`effective_max_wave`]).
//!
//! Under Wine the card's maker is what vkd3d-proton says, which may hide an
//! NVIDIA card as AMD's: there [`nvidia_only`] lets everything be tried, as
//! before.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

pub const NVIDIA: u32 = 0x10DE;
pub const AMD: u32 = 0x1002;
pub const INTEL: u32 = 0x8086;

/// The host card's PCI vendor id; 0 until the device is made or where it
/// cannot be asked.
static VENDOR: AtomicU32 = AtomicU32::new(0);
/// The host card's PCI device id; 0 until the device is made.
static DEVICE: AtomicU32 = AtomicU32::new(0);
/// The host card's dedicated video memory in MiB; 0 until the device is made.
static OWN_MB: AtomicU32 = AtomicU32::new(0);
/// The line [`at_device`] wrote.
static LINE: OnceLock<String> = OnceLock::new();

/// The maker's name for vendor id `id`.
pub fn name(id: u32) -> &'static str {
    match id {
        NVIDIA => "NVIDIA",
        AMD => "AMD",
        INTEL => "Intel",
        0x1414 => "Microsoft (software)",
        0 => "unknown",
        _ => "other",
    }
}

/// The host card's PCI vendor id (0: not known).
pub fn vendor() -> u32 {
    VENDOR.load(Relaxed)
}

/// The host card's PCI device id (0: not known).
pub fn device() -> u32 {
    DEVICE.load(Relaxed)
}

/// The host card's dedicated video memory in MiB (0: not known).
pub fn own_mb() -> u32 {
    OWN_MB.load(Relaxed)
}

/// An NVIDIA card with tensor cores (RTX 20 / Turing TU10x and newer, excluding
/// GTX 16 / MX chips TU116, TU117, and GTX 1660S/1650 on TU106).
pub(crate) fn rtx(device: u32) -> bool {
    device >= 0x1e00
        && !(0x1f80..=0x1fff).contains(&device)
        && !(0x2180..=0x21ff).contains(&device)
        && !matches!(device, 0x1f09 | 0x1f0a)
}

/// An NVIDIA RTX 20 (Turing) or RTX 30 (Ampere) card: tensor cores without
/// RTX 40/50 optical-flow multi-frame generation.
pub(crate) fn turing_or_ampere(vendor: u32, device: u32) -> bool {
    vendor == NVIDIA && rtx(device) && device < 0x2680
}

/// NVIDIA RTX architecture family (`26-mandy 2d66bb665`: name-first with PCI
/// device-ID fallback so spoofed/scrambled adapter descriptions still classify).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvidiaArch {
    Blackwell,
    Ada,
    AmpereTuring,
    Other,
}

/// Classify an NVIDIA GPU strictly by its PCI device ID range (excluding non-RTX GTX 16 chips).
pub fn classify_nvidia_device(id: u32) -> NvidiaArch {
    match id {
        // GB202 to GB207.
        0x2B80..=0x2DFF | 0x2F00..=0x2F7F => NvidiaArch::Blackwell,
        // AD102 to AD107.
        0x2680..=0x28FF => NvidiaArch::Ada,
        // TU102, TU104, TU106; GA102 to GA107 (excluding GTX 1660/1650).
        0x1E00..=0x1F7F | 0x2200..=0x227F | 0x2400..=0x25FF if rtx(id) => NvidiaArch::AmpereTuring,
        _ => NvidiaArch::Other,
    }
}

/// Workstation RTX family classifier (`03-gimzzy 9cde189`): recognizes RTX A-series,
/// RTX Ada Generation, and RTX PRO Blackwell Generation descriptions (even without
/// a leading `"NVIDIA"` prefix, rejecting ambiguous/non-NVIDIA strings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkstationRtx {
    Ampere,
    Ada,
    Blackwell,
}

pub fn classify_workstation_rtx(name: &str) -> Option<WorkstationRtx> {
    let cleaned = name.split('\0').next().unwrap_or("").trim();
    let tokens: Vec<String> = cleaned.split_whitespace().map(|t| t.to_ascii_lowercase()).collect();
    if tokens.is_empty() {
        return None;
    }
    let slice = if tokens[0] == "nvidia" { &tokens[1..] } else { &tokens[..] };
    if slice.first().map(String::as_str) != Some("rtx") || slice.len() < 2 {
        return None;
    }
    let allowed_suffix = |rest: &[String]| -> bool {
        let joined = rest.join(" ");
        matches!(
            joined.as_str(),
            "" | "laptop"
                | "laptop gpu"
                | "mobile"
                | "mobile gpu"
                | "sff"
                | "sff edition"
                | "workstation edition"
                | "max-q workstation edition"
                | "generation"
                | "generation laptop"
                | "generation laptop gpu"
                | "generation mobile"
                | "generation mobile gpu"
                | "generation sff"
                | "generation workstation edition"
                | "6gb laptop gpu"
                | "8gb"
                | "12gb"
                | "12gb mobile gpu"
                | "16gb"
                | "16gb laptop gpu"
                | "20gb"
                | "24gb"
                | "32gb"
                | "48gb"
        )
    };
    // RTX PRO <500|1000|2000|3000|4000|4500|5000|6000> Blackwell ...
    if slice[1] == "pro" {
        let model = slice.get(2)?.as_str();
        if !matches!(model, "500" | "1000" | "2000" | "3000" | "4000" | "4500" | "5000" | "6000") {
            return None;
        }
        if slice.get(3).map(String::as_str) != Some("blackwell") {
            return None;
        }
        return allowed_suffix(&slice[4..]).then_some(WorkstationRtx::Blackwell);
    }
    // RTX A400..A6000
    if let Some(digits) = slice[1].strip_prefix('a') {
        if !matches!(digits, "400" | "500" | "1000" | "2000" | "3000" | "4000" | "4500" | "5000" | "5500" | "6000") {
            return None;
        }
        if digits == "2000" && slice.get(2).map(String::as_str) == Some("6gb") {
            return None;
        }
        return allowed_suffix(&slice[2..]).then_some(WorkstationRtx::Ampere);
    }
    // RTX <2000|3000|3500|4000|4500|5000|6000> [SFF] Ada [Generation ...]
    let model = slice[1].as_str();
    if matches!(model, "2000" | "3000" | "3500" | "4000" | "4500" | "5000" | "6000") {
        let mut idx = 2;
        if slice.get(idx).map(String::as_str) == Some("sff") {
            if model != "4000" {
                return None;
            }
            idx += 1;
        }
        if slice.get(idx).map(String::as_str) == Some("ada") && allowed_suffix(&slice[idx + 1..]) {
            return Some(WorkstationRtx::Ada);
        }
    }
    None
}

/// Classify an NVIDIA adapter by description first, falling back to PCI device ID
/// (`26-mandy 2d66bb665` + `03-gimzzy 9cde189`).
pub fn classify_nvidia(name: &str, device_id: u32) -> NvidiaArch {
    let lower = name.to_ascii_lowercase();
    if let Some(ws) = classify_workstation_rtx(name) {
        return match ws {
            WorkstationRtx::Blackwell => NvidiaArch::Blackwell,
            WorkstationRtx::Ada => NvidiaArch::Ada,
            WorkstationRtx::Ampere => NvidiaArch::AmpereTuring,
        };
    }
    if lower.contains("rtx 50") || lower.contains("rtx pro") && lower.contains("blackwell") {
        return NvidiaArch::Blackwell;
    }
    if lower.contains("rtx 40") || lower.contains("ada") || lower.contains("l40") {
        return NvidiaArch::Ada;
    }
    if lower.contains("rtx 30") || lower.contains("rtx 20") || lower.contains("rtx a") {
        return NvidiaArch::AmpereTuring;
    }
    classify_nvidia_device(device_id)
}

/// Intel Arc discrete generation split (`51-larp-battlemage` / `52-larp-on-arc` W9C-9):
/// Alchemist (`0x56xx` DG2) vs Battlemage (`0xE2xx` BMG).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntelGen {
    Alchemist,
    Battlemage,
    Other,
}

pub fn intel_gen_of(vendor: u32, device: u32) -> IntelGen {
    if vendor != INTEL {
        return IntelGen::Other;
    }
    match device & 0xFF00 {
        0x5600 => IntelGen::Alchemist,
        0xE200 => IntelGen::Battlemage,
        _ => IntelGen::Other,
    }
}

/// Active Intel Arc generation for the host device.
pub(crate) fn intel_gen() -> IntelGen {
    intel_gen_of(vendor(), device())
}

/// True ONLY on native Windows with an Intel GPU (`is_intel() && !on_wine()`),
/// ensuring zero overhead or behavior change on NVIDIA/AMD/Wine (`W9C-9`).
#[inline]
pub(crate) fn is_intel_native() -> bool {
    vendor() == INTEL && !crate::host::on_wine()
}

/// Ok where NVIDIA's features may be tried: an NVIDIA card, a card not
/// known, or any card under Wine (module comment); else why not.
pub(crate) fn nvidia_only() -> Result<(), String> {
    nvidia_only_for(vendor(), crate::host::on_wine())
}

fn nvidia_only_for(vendor: u32, wine: bool) -> Result<(), String> {
    if wine || vendor == 0 || vendor == NVIDIA {
        Ok(())
    } else {
        Err(format!("the host card is {}'s, not NVIDIA's", name(vendor)))
    }
}

/// Installation & GPU manufacturer lock status for an upscaler or frame generator choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendStatus {
    /// Selectable and runnable (immediately or on next start if restart-gated).
    pub usable: bool,
    /// Required DLLs / runtime files are installed (even if vendor-locked out).
    pub installed: bool,
    /// Blocked by GPU manufacturer requirement (e.g. NVIDIA-only feature on AMD/Intel).
    pub vendor_locked: bool,
    /// Concise status badge shown in the F10 chooser.
    pub badge: &'static str,
    /// Immediate explanation shown in the F10 menu before selecting.
    pub reason: String,
}

/// The widest wave the translations are made for: the card's own
/// `WaveLaneCountMax`, or what `LARP_HOST_MAX_WAVE` asks where the card can
/// run it (a power of two within its range; 32 on AMD gives the 32-lane
/// forms NVIDIA and Intel get).
fn effective_max_wave(min: u32, max: u32, asked: Option<&str>) -> u32 {
    asked
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&w| w.is_power_of_two() && (min..=max).contains(&w))
        .unwrap_or(max)
}

/// The driver's version as its maker shows it: NVIDIA's as `572.42`,
/// others' as Windows' four numbers.
fn driver_text(vendor: u32, umd: u64) -> String {
    let [a, b, c, d] = [48, 32, 16, 0].map(|s| (umd >> s) as u16);
    if vendor == NVIDIA {
        let n = u32::from(c % 10) * 10_000 + u32::from(d);
        format!("{}.{:02}", n / 100, n % 100)
    } else {
        format!("{a}.{b}.{c}.{d}")
    }
}

/// What the layer does differently on a card of `vendor`, for the line.
fn plan(vendor: u32, native_wave64: bool) -> String {
    let nvidia = vendor == NVIDIA || vendor == 0;
    let mut said = vec![if nvidia {
        "upscaler DLSS where the driver has it, else FSR; DLSS-RR, DLSS-FG, Reflex, driver profile where present"
    } else {
        "upscaler and frame generation FSR (DLSS, DLSS-RR, DLSS-FG, Streamline, Reflex, driver profile: NVIDIA only)"
    }];
    said.push(if native_wave64 {
        "console wave64 compute at wave64"
    } else {
        "console wave64 compute in 32-lane forms"
    });
    said.join("; ")
}

/// The host device is made: finds its card's maker and features, tells the
/// translator its wave size, and says it all in one line (the log, and
/// [`line`] for the start's output).
pub(crate) fn at_device(device: &ID3D12Device) {
    // SAFETY: plain factory and adapter queries.
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()))
            .ok()
    };
    // SAFETY: as above.
    let desc = adapter
        .as_ref()
        .and_then(|a| unsafe { a.GetDesc1() }.ok())
        .unwrap_or_default();
    // SAFETY: the driver package version (as `host::windows_pipeline_identity` asks it).
    let umd = adapter
        .as_ref()
        .and_then(|a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok())
        .unwrap_or(0) as u64;
    VENDOR.store(desc.VendorId, Relaxed);
    DEVICE.store(desc.DeviceId, Relaxed);
    OWN_MB.store((desc.DedicatedVideoMemory >> 20).min(u32::MAX as usize) as u32, Relaxed);
    crate::pipeline::set_driver_version(umd);

    // The features, from the one query of `crate::hostcaps` (less what LARP_PRETEND_GPU hides).
    let caps = crate::hostcaps::of(device);
    let asked = std::env::var("LARP_HOST_MAX_WAVE").ok();
    let wave = effective_max_wave(caps.waves.0, caps.waves.1, asked.as_deref());
    larp_shader::emit::set_host_max_wave(wave);
    larp_shader::emit::set_host_vendor(desc.VendorId);
    larp_shader::emit::set_host_nvidia(desc.VendorId == NVIDIA);
    larp_shader::emit::set_host_amd(desc.VendorId == AMD);
    larp_shader::emit::amd::set_host_gpu(desc.VendorId, desc.DeviceId);
    larp_shader::emit::set_host_native_16bit(caps.native_16bit);
    larp_shader::emit::set_host_shader_model(caps.shader_model);
    larp_shader::emit::set_host_rt_tier(caps.rt_tier);
    larp_shader::emit::set_host_work_graphs_tier(caps.work_graphs_tier);
    // Wave E.3 (V2-Bug #005): DXR 1.2 Shader Execution Reordering requires
    // SM 6.9 + RT Tier 1.2 AND hardware `OPTIONS22.SERActuallyReorders` (false
    // on Ampere RTX 3080 Ti; true on Ada/Blackwell/RDNA4+).
    crate::shader_replace::set_dxr12_ser(
        caps.shader_model >= 0x69 && caps.rt_tier >= 12 && caps.ser_actually_reorders,
    );
    let ps_keep_waterfall_default = crate::host::ps_keep_waterfall_default_for(
        desc.VendorId == AMD,
        larp_shader::emit::on_wine(),
        crate::host::barycentrics_supported(device) == Some(false),
    );
    larp_shader::emit::set_ps_keep_waterfall_default(ps_keep_waterfall_default);
    if larp_shader::emit::ps_keep_waterfall_enabled() {
        tracing::info!(
            default = ps_keep_waterfall_default,
            "LARP_PS_KEEP_WATERFALL: pixel shaders keep console waterfall loops (RDNA 1 #5437)"
        );
    }
    let said = larp_shader::emit::no_live_quads_said();
    if !said.is_empty() {
        tracing::info!("LARP_NO_LIVE_QUADS: {said}");
    }
    let unread = larp_shader::emit::no_live_quads_unread();
    if !unread.is_empty() {
        tracing::warn!(unread = ?unread, "LARP_NO_LIVE_QUADS: unrecognized entries ignored");
    }
    let card = String::from_utf16_lossy(&desc.Description)
        .trim_end_matches('\0')
        .to_owned();
    let sm = caps.shader_model;
    let line = format!(
        "{} {card} (vendor {:#06x}, device {:#06x}), driver {}; SM {}.{}, waves {}-{} lanes{}, mesh shaders {}, ray \
         tracing tier {}.{}, render passes tier {}, work graphs tier {}.{}, int64 ops {}, GPU upload heaps (ReBAR) {}, {} MiB own memory; {}",
        name(desc.VendorId),
        desc.VendorId,
        desc.DeviceId,
        driver_text(desc.VendorId, umd),
        sm >> 4,
        sm & 0xf,
        caps.waves.0,
        caps.waves.1,
        if wave == caps.waves.1 {
            String::new()
        } else {
            format!(" (made for {wave}: LARP_HOST_MAX_WAVE)")
        },
        if caps.mesh { "yes" } else { "no" },
        caps.rt_tier / 10,
        caps.rt_tier % 10,
        caps.render_passes_tier,
        caps.work_graphs_tier / 10,
        caps.work_graphs_tier % 10,
        if caps.int64 { "yes" } else { "no" },
        if caps.upload_heaps { "yes" } else { "no" },
        desc.DedicatedVideoMemory >> 20,
        plan(desc.VendorId, wave >= 64),
    );
    let missing = caps.missing();
    let line = if missing.is_empty() {
        format!("{line}; has every device feature the translations use")
    } else {
        format!("{line}; lacks {}", missing.join(", "))
    };
    tracing::info!("host GPU: {line}");
    caps.warn_missing();
    let _ = LINE.set(line);
}

/// The host card's line (module comment), making the host device first;
/// `None` without one.
pub fn line() -> Option<&'static str> {
    crate::host::host()?;
    LINE.get().map(String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_features_only_on_nvidia_or_unknown_or_wine() {
        assert!(nvidia_only_for(NVIDIA, false).is_ok());
        assert!(nvidia_only_for(0, false).is_ok());
        assert!(nvidia_only_for(AMD, true).is_ok());
        assert_eq!(
            nvidia_only_for(AMD, false).unwrap_err(),
            "the host card is AMD's, not NVIDIA's"
        );
        assert!(nvidia_only_for(INTEL, false).is_err());
    }

    #[test]
    fn the_wave_override_takes_what_the_card_runs() {
        // AMD RDNA: 32..64; NVIDIA 32..32; Intel Arc 8..32 (or 16..32).
        assert_eq!(effective_max_wave(32, 64, None), 64);
        assert_eq!(effective_max_wave(32, 64, Some(" 32 ")), 32);
        assert_eq!(effective_max_wave(32, 32, Some("64")), 32);
        assert_eq!(effective_max_wave(8, 32, Some("16")), 16);
        assert_eq!(effective_max_wave(32, 64, Some("48")), 64);
        assert_eq!(effective_max_wave(32, 64, Some("x")), 64);
    }

    #[test]
    fn driver_versions_read_as_their_maker_shows_them() {
        let umd = |a: u64, b: u64, c: u64, d: u64| a << 48 | b << 32 | c << 16 | d;
        assert_eq!(driver_text(NVIDIA, umd(32, 0, 15, 7242)), "572.42");
        assert_eq!(driver_text(NVIDIA, umd(32, 0, 16, 1742)), "617.42");
        assert_eq!(driver_text(AMD, umd(32, 0, 21025, 1)), "32.0.21025.1");
    }

    #[test]
    fn the_plan_names_the_vendors_paths() {
        assert!(plan(NVIDIA, false).starts_with("upscaler DLSS"));
        assert!(plan(NVIDIA, false).contains("32-lane forms"));
        let amd = plan(AMD, true);
        assert!(amd.contains("FSR") && amd.contains("at wave64"));
        let intel = plan(INTEL, false);
        assert!(intel.contains("NVIDIA only"));
    }

    #[test]
    fn nvidia_pci_fallback_and_workstation_rtx_and_intel_gen_classify_accurately() {
        // Scrambled name falls back to PCI device ranges (`26-mandy 2d66bb665`).
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x2489), NvidiaArch::AmpereTuring);
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x1E07), NvidiaArch::AmpereTuring);
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x2820), NvidiaArch::Ada);
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x2B85), NvidiaArch::Blackwell);
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x2F04), NvidiaArch::Blackwell);
        // GTX 1660 / 1650 stay Other.
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x2184), NvidiaArch::Other);
        assert_eq!(classify_nvidia("1wtIRo5E UdiDAR", 0x1F82), NvidiaArch::Other);
        // Name takes precedence over bogus ID.
        assert_eq!(classify_nvidia("NVIDIA GeForce RTX 4090", 0x2489), NvidiaArch::Ada);

        // Workstation RTX classifier (`03-gimzzy 9cde189`).
        assert_eq!(classify_workstation_rtx("RTX A4500 Laptop GPU"), Some(WorkstationRtx::Ampere));
        assert_eq!(classify_workstation_rtx("RTX 4000 SFF Ada Generation"), Some(WorkstationRtx::Ada));
        assert_eq!(
            classify_workstation_rtx("NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
            Some(WorkstationRtx::Blackwell)
        );
        assert_eq!(classify_workstation_rtx("AMD RTX A4500"), None);
        assert_eq!(classify_workstation_rtx("RTX 5000"), None);
        assert_eq!(classify_workstation_rtx("RTX PRO 6000 Ada Generation"), None);

        // Intel Arc generation split (`W9C-9`).
        assert_eq!(intel_gen_of(INTEL, 0x56A0), IntelGen::Alchemist);
        assert_eq!(intel_gen_of(INTEL, 0xE20B), IntelGen::Battlemage);
        assert_eq!(intel_gen_of(NVIDIA, 0xE20B), IntelGen::Other);
    }
}
