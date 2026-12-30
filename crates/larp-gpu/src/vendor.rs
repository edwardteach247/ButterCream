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

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use windows::Win32::Foundation::LUID;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

pub const NVIDIA: u32 = 0x10DE;
pub const AMD: u32 = 0x1002;
pub const INTEL: u32 = 0x8086;

/// The host card's physical PCI vendor id; 0 until the device is made or where it
/// cannot be asked.
static VENDOR: AtomicU32 = AtomicU32::new(0);
/// The host card's physical PCI device id; 0 until the device is made.
static DEVICE: AtomicU32 = AtomicU32::new(0);
/// The DXGI-reported vendor id from `IDXGIAdapter1::GetDesc1()` (retained for UI/DLSS/Reflex
/// when a proxy `dxgi.dll` / OptiScaler spoofs the DXGI identity over real AMD/Intel silicon).
static REPORTED_VENDOR: AtomicU32 = AtomicU32::new(0);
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

/// The host card's physical PCI device id (0: not known).
pub fn device() -> u32 {
    DEVICE.load(Relaxed)
}

/// The DXGI-reported PCI vendor id (falls back to [`vendor`] when unset).
pub fn reported_vendor() -> u32 {
    let v = REPORTED_VENDOR.load(Relaxed);
    if v != 0 { v } else { vendor() }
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

/// AMD Navi 48 discrete GPUs: RX 9070 / 9070 XT (`0x7550`) and Radeon AI PRO
/// R9700 (`0x7551`) (`L9-flint-vi` parity).
pub(crate) fn is_rdna4_navi48(vendor: u32, device: u32) -> bool {
    vendor == AMD && matches!(device, 0x7550 | 0x7551)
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

/// Ok where NVIDIA's features may be tried: an NVIDIA card (or DXGI-reported
/// NVIDIA proxy such as OptiScaler), a card not known, or any card under Wine
/// (module comment); else why not.
pub(crate) fn nvidia_only() -> Result<(), String> {
    nvidia_only_for(reported_vendor(), crate::host::on_wine())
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

const KMTQAITYPE_PHYSICALADAPTERDEVICEIDS: i32 = 31;

#[repr(C)]
struct D3dkmtOpenAdapterFromLuid {
    adapter_luid: LUID,
    h_adapter: u32,
}

#[repr(C)]
struct D3dkmtQueryAdapterInfo {
    h_adapter: u32,
    r#type: i32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    h_adapter: u32,
}

#[repr(C)]
#[derive(Default)]
struct D3dkmtDeviceIds {
    vendor_id: u32,
    device_id: u32,
    sub_vendor_id: u32,
    sub_system_id: u32,
    revision_id: u32,
    bus_type: u32,
}

#[repr(C)]
#[derive(Default)]
struct D3dkmtQueryDeviceIds {
    physical_adapter_index: u32,
    device_ids: D3dkmtDeviceIds,
}

const _: () = {
    assert!(std::mem::size_of::<D3dkmtDeviceIds>() == 24);
    assert!(std::mem::size_of::<D3dkmtQueryDeviceIds>() == 28);
};

type OpenAdapterFromLuidFn = unsafe extern "system" fn(*mut D3dkmtOpenAdapterFromLuid) -> i32;
type QueryAdapterInfoFn = unsafe extern "system" fn(*mut D3dkmtQueryAdapterInfo) -> i32;
type CloseAdapterFn = unsafe extern "system" fn(*const D3dkmtCloseAdapter) -> i32;

struct D3dkmtFns {
    open_from_luid: OpenAdapterFromLuidFn,
    query_adapter_info: QueryAdapterInfoFn,
    close_adapter: CloseAdapterFn,
}

fn d3dkmt_fns() -> Option<&'static D3dkmtFns> {
    static FNS: OnceLock<Option<D3dkmtFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        };
        let dll: Vec<u16> = "gdi32.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated System32 DLL name; `gdi32.dll` stays loaded for process lifetime.
        unsafe {
            let module = LoadLibraryExW(dll.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let open = GetProcAddress(module, c"D3DKMTOpenAdapterFromLuid".as_ptr().cast())?;
            let query = GetProcAddress(module, c"D3DKMTQueryAdapterInfo".as_ptr().cast())?;
            let close = GetProcAddress(module, c"D3DKMTCloseAdapter".as_ptr().cast())?;
            Some(D3dkmtFns {
                open_from_luid: std::mem::transmute::<_, OpenAdapterFromLuidFn>(open),
                query_adapter_info: std::mem::transmute::<_, QueryAdapterInfoFn>(query),
                close_adapter: std::mem::transmute::<_, CloseAdapterFn>(close),
            })
        }
    })
    .as_ref()
}

/// Queries the kernel WDDM driver directly for the physical adapter's real PCI
/// `(VendorId, DeviceId)` by LUID (`47-clancy-larp fd336b3`, `ka1qux`,
/// GPL-3.0-or-later), defeating proxy `dxgi.dll`/OptiScaler spoofing on native
/// Windows. Returns `None` on Wine or error for safe fallback to `GetDesc1()`.
fn query_physical_pci_ids(luid: LUID) -> Option<(u32, u32)> {
    if crate::host::on_wine() {
        return None;
    }
    let fns = d3dkmt_fns()?;
    let mut open = D3dkmtOpenAdapterFromLuid {
        adapter_luid: luid,
        h_adapter: 0,
    };
    // SAFETY: valid `D3DKMT_OPENADAPTERFROMLUID` struct passed to `gdi32.dll`.
    if unsafe { (fns.open_from_luid)(&mut open) } < 0 || open.h_adapter == 0 {
        return None;
    }
    let mut ids = D3dkmtQueryDeviceIds::default();
    let mut query = D3dkmtQueryAdapterInfo {
        h_adapter: open.h_adapter,
        r#type: KMTQAITYPE_PHYSICALADAPTERDEVICEIDS,
        private_driver_data: (&raw mut ids).cast(),
        private_driver_data_size: std::mem::size_of::<D3dkmtQueryDeviceIds>() as u32,
    };
    // SAFETY: valid opened adapter handle and 28-byte `D3DKMT_QUERY_DEVICE_IDS` buffer.
    let status = unsafe { (fns.query_adapter_info)(&mut query) };
    // SAFETY: closes the handle obtained from `D3DKMTOpenAdapterFromLuid`.
    let _ = unsafe { (fns.close_adapter)(&D3dkmtCloseAdapter { h_adapter: open.h_adapter }) };
    (status >= 0 && ids.device_ids.vendor_id != 0)
        .then_some((ids.device_ids.vendor_id, ids.device_ids.device_id))
}

/// Resolves `(real_vendor, real_device, spoofed)` preferring WDDM kernel
/// physical PCI IDs over DXGI's `GetDesc1()` when available and non-zero.
fn resolve_pci_ids(
    reported_vendor: u32,
    reported_device: u32,
    physical: Option<(u32, u32)>,
) -> (u32, u32, bool) {
    match physical {
        Some((v, d)) if v != 0 => (v, d, v != reported_vendor || d != reported_device),
        _ => (reported_vendor, reported_device, false),
    }
}

fn parse_nvapi_op98_disabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Upgrades `TrianglePositions::Pool` to `TrianglePositions::NvapiOp98` on qualified
/// native NVIDIA DXR 1.1+ GPUs when `LARP_NVAPI_OP98!=0`, SM 6.10 position fetch is
/// inactive, hardware RT is enabled, and the 1-triangle 0-ULP boot self-test passes.
/// Must run after `at_device`, `posfetch::after_device`, and `rt::expected_on()`,
/// and strictly before shader profile keys or BLAS builds.
pub(crate) fn qualify_nvapi_op98(device: &ID3D12Device) {
    use larp_shader::emit::sites::{self, TrianglePositions};
    let is_nvidia = vendor() == NVIDIA;
    let on_wine = larp_shader::emit::on_wine();
    let rt_tier = crate::hostcaps::of(device).rt_tier;
    let disabled = parse_nvapi_op98_disabled(std::env::var("LARP_NVAPI_OP98").ok().as_deref());
    if disabled
        || !is_nvidia
        || on_wine
        || rt_tier < 11
        || !crate::rt::expected_on()
        || crate::posfetch::on()
        || !sites::host_ray_queries()
    {
        if disabled && is_nvidia && !on_wine && rt_tier >= 11 {
            tracing::info!("host RT mode: LARP_NVAPI_OP98=0, keeping portable Pool triangle positions");
        }
        return;
    }
    let probe_dxil = sites::op98_probe_dxil();
    if crate::nvapi::qualify_rt_positions_once(device, on_wine, is_nvidia, &probe_dxil) {
        sites::set_host_rt_mode(true, TrianglePositions::NvapiOp98, false);
        tracing::info!(
            rt_tier,
            "host RT mode: NVAPI op98 qualified (set LARP_NVAPI_OP98=0 to fall back to Pool)"
        );
    } else {
        tracing::info!(
            rt_tier,
            "host RT mode: NVAPI op98 probe unavailable or failed; keeping portable Pool triangle positions"
        );
    }
}

/// Computes `(queries, positions, committed_guard)` for `larp_shader::emit::sites::set_host_rt_mode`.
/// Keeps all vendors on portable `TrianglePositions::Pool` so default shader digests are unchanged,
/// and enables `committed_guard` on AMD (empty-TLAS guard).
fn host_rt_mode_for(
    rt_tier: i32,
    vendor_id: u32,
) -> (bool, larp_shader::emit::sites::TrianglePositions, bool) {
    let queries = rt_tier >= 11;
    let positions = larp_shader::emit::sites::TrianglePositions::Pool;
    let committed_guard = queries && vendor_id == AMD;
    (queries, positions, committed_guard)
}

/// The host device is made: finds its card's maker and features, tells the
/// translator its wave size, and says it all in one line (the log, and
/// [`line`] for the start's output).
pub(crate) fn at_device(device: &ID3D12Device) {
    // SAFETY: plain adapter LUID, factory, and adapter queries.
    let luid = unsafe { device.GetAdapterLuid() };
    let adapter = unsafe {
        CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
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
    let (real_vendor, real_device, spoofed) =
        resolve_pci_ids(desc.VendorId, desc.DeviceId, query_physical_pci_ids(luid));
    VENDOR.store(real_vendor, Relaxed);
    DEVICE.store(real_device, Relaxed);
    REPORTED_VENDOR.store(desc.VendorId, Relaxed);
    OWN_MB.store((desc.DedicatedVideoMemory >> 20).min(u32::MAX as usize) as u32, Relaxed);
    crate::pipeline::set_driver_version(umd);

    // The features, from the one query of `crate::hostcaps` (less what LARP_PRETEND_GPU hides).
    let caps = crate::hostcaps::of(device);
    let asked = std::env::var("LARP_HOST_MAX_WAVE").ok();
    let wave = effective_max_wave(caps.waves.0, caps.waves.1, asked.as_deref());
    larp_shader::emit::set_host_max_wave(wave);
    larp_shader::emit::set_host_vendor(real_vendor);
    larp_shader::emit::set_host_nvidia(real_vendor == NVIDIA);
    larp_shader::emit::set_host_amd(real_vendor == AMD);
    // W22D-6: Intel Alchemist (Xe-HPG, 0x56xx) only; explicitly excludes Battlemage (Xe2, 0xE2xx).
    let is_intel_alchemist_xe_hpg =
        real_vendor == INTEL && intel_gen_of(real_vendor, real_device) == IntelGen::Alchemist;
    larp_shader::emit::set_host_intel_xe_hpg(is_intel_alchemist_xe_hpg);
    larp_shader::emit::amd::set_host_gpu(real_vendor, real_device);
    larp_shader::emit::set_host_native_16bit(caps.native_16bit);
    larp_shader::emit::set_host_shader_model(caps.shader_model);
    larp_shader::emit::set_host_rt_tier(caps.rt_tier);
    let (rt_queries, rt_positions, rt_committed_guard) = host_rt_mode_for(caps.rt_tier, real_vendor);
    larp_shader::emit::sites::set_host_rt_mode(rt_queries, rt_positions, rt_committed_guard);
    tracing::info!(
        initialized = larp_shader::emit::sites::host_rt_initialized(),
        queries = rt_queries,
        positions = ?rt_positions,
        committed_guard = rt_committed_guard,
        rt_tier = caps.rt_tier,
        "host RT mode initialized"
    );
    larp_shader::emit::set_host_work_graphs_tier(caps.work_graphs_tier);
    // Wave E.3 (V2-Bug #005): DXR 1.2 Shader Execution Reordering requires
    // SM 6.9 + RT Tier 1.2 AND hardware `OPTIONS22.SERActuallyReorders` (false
    // on Ampere RTX 3080 Ti; true on Ada/Blackwell/RDNA4+).
    crate::shader_replace::set_dxr12_ser(
        caps.shader_model >= 0x69 && caps.rt_tier >= 12 && caps.ser_actually_reorders,
    );
    let ps_keep_waterfall_default = crate::host::ps_keep_waterfall_default_for(
        real_vendor == AMD,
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
    if spoofed {
        tracing::warn!(
            real_vendor = format_args!("{real_vendor:#06x}"),
            real_device = format_args!("{real_device:#06x}"),
            real_name = name(real_vendor),
            reported_vendor = format_args!("{:#06x}", desc.VendorId),
            reported_device = format_args!("{:#06x}", desc.DeviceId),
            reported_name = %card,
            "host GPU: DXGI adapter spoofing detected (proxy dxgi.dll / OptiScaler); using physical WDDM PCI IDs for hardware workarounds while keeping reported identity for UI/DLSS"
        );
    }
    let spoof_note = if spoofed {
        format!("; DXGI reported {} {:#06x}/{:#06x}", name(desc.VendorId), desc.VendorId, desc.DeviceId)
    } else {
        String::new()
    };
    let navi48_note = if is_rdna4_navi48(real_vendor, real_device) { ", RDNA 4 Navi 48" } else { "" };
    let sm = caps.shader_model;
    let line = format!(
        "{} {card} (vendor {:#06x}, device {:#06x}{navi48_note}{spoof_note}), driver {}; SM {}.{}, waves {}-{} lanes{}, mesh shaders {}, ray \
         tracing tier {}.{}, render passes tier {}, work graphs tier {}.{}, int64 ops {}, GPU upload heaps (ReBAR) {}, {} MiB own memory; {}",
        name(real_vendor),
        real_vendor,
        real_device,
        driver_text(real_vendor, umd),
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
        plan(real_vendor, wave >= 64),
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

        // AMD Navi 48 covers both RX 9070 XT (0x7550) and Radeon AI PRO R9700 (0x7551).
        assert!(is_rdna4_navi48(AMD, 0x7550));
        assert!(is_rdna4_navi48(AMD, 0x7551));
        assert!(!is_rdna4_navi48(AMD, 0x7590));
        assert!(!is_rdna4_navi48(NVIDIA, 0x7551));
    }

    #[test]
    fn resolve_pci_ids_prefers_physical_wddm_ids_and_detects_spoofing() {
        // Proxy dxgi.dll / OptiScaler spoofing AMD RX 9070 XT as NVIDIA RTX 5090.
        assert_eq!(resolve_pci_ids(NVIDIA, 0x2B85, Some((AMD, 0x7550))), (AMD, 0x7550, true));
        // Unspoofed native match.
        assert_eq!(resolve_pci_ids(NVIDIA, 0x2B85, Some((NVIDIA, 0x2B85))), (NVIDIA, 0x2B85, false));
        // Wine / query error / zero vendor safely falls back to DXGI GetDesc1().
        assert_eq!(resolve_pci_ids(INTEL, 0xE20B, None), (INTEL, 0xE20B, false));
        assert_eq!(resolve_pci_ids(AMD, 0x744C, Some((0, 0))), (AMD, 0x744C, false));
    }

    #[test]
    fn host_rt_mode_sets_amd_committed_guard_and_pool_positions() {
        use larp_shader::emit::sites::TrianglePositions;
        assert_eq!(host_rt_mode_for(11, NVIDIA), (true, TrianglePositions::Pool, false));
        assert_eq!(host_rt_mode_for(12, NVIDIA), (true, TrianglePositions::Pool, false));
        assert_eq!(host_rt_mode_for(11, AMD), (true, TrianglePositions::Pool, true));
        assert_eq!(host_rt_mode_for(10, AMD), (false, TrianglePositions::Pool, false));
        assert_eq!(host_rt_mode_for(0, INTEL), (false, TrianglePositions::Pool, false));
        let (q, pos, guard) = host_rt_mode_for(11, NVIDIA);
        larp_shader::emit::sites::set_host_rt_mode(q, pos, guard);
        assert!(larp_shader::emit::sites::host_rt_initialized());
    }

    #[test]
    fn nvapi_op98_kill_switch_parses_disable_tokens() {
        assert!(!parse_nvapi_op98_disabled(None));
        assert!(!parse_nvapi_op98_disabled(Some("")));
        assert!(!parse_nvapi_op98_disabled(Some("1")));
        assert!(!parse_nvapi_op98_disabled(Some("on")));
        assert!(parse_nvapi_op98_disabled(Some("0")));
        assert!(parse_nvapi_op98_disabled(Some(" off ")));
        assert!(parse_nvapi_op98_disabled(Some("false")));
        assert!(parse_nvapi_op98_disabled(Some("NO")));
    }
}
