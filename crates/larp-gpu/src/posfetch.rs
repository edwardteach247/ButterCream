//! Shader Model 6.10 `RayQuery::CommittedTriangleObjectPositions()` support:
//! - Opt-in preview bootstrap (`LARP_RT_POSITION_FETCH=1`): loads Agility SDK
//!   1.722.0-preview (`D3D12-sm610\D3D12Core.dll`) and enables experimental SM 6.10
//!   + RT preview features (requires Windows Developer Mode).
//! - Automatic GA support (Agility SDK 1.621+ / SM 6.10 native drivers): detects
//!   SM 6.10 (`0x6a`) + RT tier 1.1 unless disabled via `LARP_SM_6_10=0`.
//!
//! When active and all position-reading replacements have 6.10 variants, BLAS
//! builds add `ALLOW_DATA_ACCESS` (`0x100`) and skip writing redundant triangle
//! position pool copies (`crate::rt`).
//!
//! Verified toolchain matrix:
//! - Windows SDK `10.0.26100.0` `x64\dxc.exe` (`dxcompiler.dll 1.9.2602.17`): rejects
//!   `-T cs_6_10` (`invalid profile cs_6_10`); cannot emit `6_10` DXIL.
//! - Preview DXC (`%LOCALAPPDATA%\dilih\sm610-preview\dxc\bin\x64\dxc.exe`,
//!   `dxcompiler.dll 1.10.2611.19`): compiles `-T cs_6_10` cleanly.
//! - Runtime Agility SDK: `1.722.0-preview` (`SDK_VERSION = 722`, Developer Mode)
//!   or GA `1.621+` drivers reporting `SM >= 0x6a` and `RT Tier >= 1.1`.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, Interface};

/// The Agility SDK the preview features need (`D3D12_PREVIEW_SDK_VERSION` of 1.722.0-preview).
const SDK_VERSION: u32 = 722;
/// Where, from the executable, its `D3D12Core.dll` is loaded (the path must be relative).
const SDK_SUBDIR: &str = "D3D12-sm610";
/// `D3D12RaytracingPreview` (`d3d12.h` of 1.722.0-preview; not in the `windows` crate).
const RAYTRACING_PREVIEW: GUID = GUID::from_u128(0xb56e238b_e886_46d8_9be1_341030314509);
/// `D3D_SHADER_MODEL_6_10`.
const SM_6_10: i32 = 0x6a;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS`.
pub(crate) const ALLOW_DATA_ACCESS: u32 = 0x100;

static ON: AtomicBool = AtomicBool::new(false);
/// Every replacement that reads the copies has a 6.10 variant.
static COVERED: AtomicBool = AtomicBool::new(false);
/// Why [`before_device`] could not set up (said by [`after_device`]).
static SETUP: Mutex<Option<String>> = Mutex::new(None);
/// Bottom levels measured, their prebuild bytes with and without [`ALLOW_DATA_ACCESS`].
static MEASURED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
const MEASURE_MOST: u64 = 4096;
const SAY_AT: u64 = 512;
/// Copies not written since the last report: copies, bytes, triangles.
static SKIPPED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `LARP_RT_POSITION_FETCH=1`.
pub(crate) fn asked_preview() -> bool {
    std::env::var("LARP_RT_POSITION_FETCH").is_ok_and(|v| v.trim() == "1")
}

/// Parses `LARP_SM_6_10=0` (`0`/`off`/`false`/`no`) kill switch for GA SM 6.10 position fetch.
fn parse_sm_6_10_disabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `LARP_SM_6_10=0` kill switch for GA SM 6.10 position fetch.
fn disabled_by_env() -> bool {
    parse_sm_6_10_disabled(std::env::var("LARP_SM_6_10").ok().as_deref())
}

/// Native GA SM 6.10 position fetch activation predicate (Agility 1.621+ / RTX 5090 native drivers).
#[inline]
fn ga_active(disabled: bool, sm: i32, tier: i32) -> bool {
    !disabled && sm >= SM_6_10 && tier >= D3D12_RAYTRACING_TIER_1_1.0
}

fn sdk_dir() -> Option<PathBuf> {
    std::env::var_os("LARP_SM610_SDK").map(PathBuf::from).or_else(|| {
        std::env::var_os("LOCALAPPDATA")
            .map(|l| PathBuf::from(l).join(r"dilih\sm610-preview\agility\build\native\bin\x64"))
    })
}

fn place_runtime() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("no executable path: {e}"))?;
    let to = exe.parent().ok_or("no executable folder")?.join(SDK_SUBDIR);
    for dll in ["D3D12Core.dll", "d3d12SDKLayers.dll"] {
        if to.join(dll).exists() {
            continue;
        }
        let from = sdk_dir().ok_or("no LARP_SM610_SDK or LOCALAPPDATA")?.join(dll);
        std::fs::create_dir_all(&to).map_err(|e| format!("{}: {e}", to.display()))?;
        std::fs::copy(&from, to.join(dll))
            .map_err(|e| format!("{}: {e} (the preview package: LARP_SM610_SDK)", from.display()))?;
    }
    Ok(())
}

/// Before any D3D12 device of the process (`crate::host::create`): when
/// `LARP_RT_POSITION_FETCH=1`, load the preview runtime and enable experimental features.
pub(crate) fn before_device() {
    if !asked_preview() {
        return;
    }
    let setup = (|| -> Result<(), String> {
        place_runtime()?;
        // SAFETY: global D3D12 configuration before any device exists.
        unsafe {
            let mut config: Option<ID3D12SDKConfiguration> = None;
            D3D12GetInterface(&CLSID_D3D12SDKConfiguration, &mut config)
                .map_err(|e| format!("no SDK configuration: {e}"))?;
            let config = config.ok_or("no SDK configuration")?;
            let path = format!(".\\{SDK_SUBDIR}\\\0");
            config
                .SetSDKVersion(SDK_VERSION, windows::core::PCSTR(path.as_ptr()))
                .map_err(|e| format!("SetSDKVersion({SDK_VERSION}) refused (Developer Mode off?): {e}"))?;
            let features = [D3D12ExperimentalShaderModels, RAYTRACING_PREVIEW];
            D3D12EnableExperimentalFeatures(features.len() as u32, features.as_ptr(), None, None)
                .map_err(|e| format!("experimental features refused (Developer Mode off, or the driver has none): {e}"))?;
        }
        Ok(())
    })();
    *SETUP.lock().unwrap_or_else(|e| e.into_inner()) = setup.err();
}

/// With the device made: probe SM 6.10 + RT tier 1.1 and notify `shader_replace`.
pub(crate) fn after_device(device: &ID3D12Device) {
    let preview = asked_preview();
    let setup = SETUP.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: feature queries with correctly sized outputs.
    let (sdk, experimental, sm, tier) = unsafe {
        let desc = device.cast::<ID3D12DeviceConfiguration>().map(|c| c.GetDesc()).unwrap_or_default();
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL(SM_6_10) };
        if device
            .CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut sm).cast(), size_of_val(&sm) as u32)
            .is_err()
        {
            sm.HighestShaderModel = D3D_SHADER_MODEL(0);
        }
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        let _ = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32);
        (desc.SDKVersion, desc.NumEnabledExperimentalFeatures, sm.HighestShaderModel.0, o5.RaytracingTier.0)
    };
    let active = if preview {
        let why = verdict(setup.as_deref(), sdk, sm, tier);
        let sm_text = format!("{}.{}", sm >> 4, sm & 0xf);
        match why {
            None => {
                tracing::info!(
                    sdk,
                    experimental,
                    sm = sm_text,
                    tier,
                    "ray tracing position fetch: on (LARP_RT_POSITION_FETCH=1, preview runtime): bottom levels with \
                     ALLOW_DATA_ACCESS, replacements from the 6_10 folder"
                );
                true
            }
            Some(why) => {
                tracing::warn!(
                    sdk,
                    experimental,
                    sm = sm_text,
                    tier,
                    reason = why,
                    "LARP_RT_POSITION_FETCH=1 not supported here; falling back to 6.6 replacements and position copies"
                );
                false
            }
        }
    } else if ga_active(disabled_by_env(), sm, tier) {
        tracing::info!(
            sdk,
            sm = format!("{}.{}", sm >> 4, sm & 0xf),
            tier,
            "ray tracing position fetch: on (native SM 6.10, set LARP_SM_6_10=0 to disable)"
        );
        true
    } else {
        false
    };
    ON.store(active, Relaxed);
    crate::shader_replace::set_triangle_positions(active);
}

fn verdict(setup: Option<&str>, sdk: u32, sm: i32, tier: i32) -> Option<String> {
    if let Some(e) = setup {
        return Some(e.to_owned());
    }
    if sdk < SDK_VERSION {
        return Some(format!("the device runs D3D12 SDK {sdk}, not the preview {SDK_VERSION}"));
    }
    if sm < SM_6_10 {
        return Some(format!("no shader model 6.10 (highest {sm:#x}): driver or experimental shader models"));
    }
    (tier < D3D12_RAYTRACING_TIER_1_1.0).then(|| format!("ray tracing tier {tier} below 1.1"))
}

pub(crate) fn on() -> bool {
    ON.load(Relaxed)
}

pub(crate) fn blas_flag() -> u32 {
    if on() { ALLOW_DATA_ACCESS } else { 0 }
}

pub(crate) fn set_covered(covered: bool) {
    COVERED.store(covered, Relaxed);
}

pub(crate) fn skip_copies() -> bool {
    on() && COVERED.load(Relaxed)
}

pub(crate) fn skipped(bytes: u64, triangles: u64) {
    SKIPPED[0].fetch_add(1, Relaxed);
    SKIPPED[1].fetch_add(bytes, Relaxed);
    SKIPPED[2].fetch_add(triangles, Relaxed);
}

pub(crate) fn note_prebuild(
    device: &ID3D12Device5,
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    info: &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) {
    if !on() || MEASURED[0].load(Relaxed) >= MEASURE_MOST {
        return;
    }
    let mut plain = *inputs;
    plain.Flags.0 &= !(ALLOW_DATA_ACCESS as i32);
    let mut without = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: the caller's valid inputs, one flag less.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&plain, &mut without) };
    MEASURED[1].fetch_add(info.ResultDataMaxSizeInBytes, Relaxed);
    MEASURED[2].fetch_add(without.ResultDataMaxSizeInBytes, Relaxed);
    if MEASURED[0].fetch_add(1, Relaxed) + 1 == SAY_AT {
        tracing::info!(cost = %cost(), "ray tracing position fetch: BLAS size with ALLOW_DATA_ACCESS");
    }
}

fn cost() -> String {
    cost_text(MEASURED[0].load(Relaxed), MEASURED[1].load(Relaxed), MEASURED[2].load(Relaxed))
}

fn cost_text(n: u64, with: u64, without: u64) -> String {
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    let pct = if without == 0 { 0.0 } else { (with as f64 / without as f64 - 1.0) * 100.0 };
    format!(
        "{n} BLAS (prebuild max): {:.1} MiB with, {:.1} without, {:+.1} MiB ({pct:+.1}%)",
        mib(with),
        mib(without),
        mib(with) - mib(without)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_the_switch() {
        before_device();
        assert!(!on());
        assert_eq!(blas_flag(), 0);
        set_covered(true);
        assert!(!skip_copies());
        set_covered(false);
    }

    #[test]
    fn falls_back_with_a_reason() {
        assert_eq!(verdict(None, 722, SM_6_10, 11), None);
        assert!(verdict(Some("SetSDKVersion refused"), 722, SM_6_10, 11).is_some_and(|w| w.contains("SetSDKVersion")));
        assert!(verdict(None, 620, SM_6_10, 11).is_some_and(|w| w.contains("620")));
        assert!(verdict(None, 722, 0x69, 11).is_some_and(|w| w.contains("6.10")));
        assert!(verdict(None, 722, SM_6_10, 10).is_some_and(|w| w.contains("tier")));
    }

    #[test]
    fn the_cost_line_reads() {
        assert_eq!(
            cost_text(2, 3 << 20, 2 << 20),
            "2 BLAS (prebuild max): 3.0 MiB with, 2.0 without, +1.0 MiB (+50.0%)"
        );
        assert!(cost_text(0, 0, 0).contains("+0.0%"));
    }

    #[test]
    fn the_data_access_flag_is_its_own_bit() {
        assert_eq!(ALLOW_DATA_ACCESS & 0x3f, 0);
    }

    #[test]
    fn ga_sm_6_10_rtx_5090_path_and_kill_switch() {
        // Blackwell RTX 5090 (SM 6.10 `0x6a`, DXR Tier 1.2 = 12) activates natively without preview flag.
        assert!(ga_active(false, SM_6_10, 12));
        assert!(ga_active(false, SM_6_10, D3D12_RAYTRACING_TIER_1_1.0));
        // Below SM 6.10 or RT Tier 1.1 stays off.
        assert!(!ga_active(false, 0x69, 12));
        assert!(!ga_active(false, SM_6_10, 10));
        // Explicit `LARP_SM_6_10=0` disables GA path.
        assert!(!ga_active(true, SM_6_10, 12));
        assert!(!parse_sm_6_10_disabled(None));
        assert!(!parse_sm_6_10_disabled(Some("1")));
        assert!(parse_sm_6_10_disabled(Some("0")));
        assert!(parse_sm_6_10_disabled(Some("off")));
        assert!(parse_sm_6_10_disabled(Some("FALSE")));
    }
}
