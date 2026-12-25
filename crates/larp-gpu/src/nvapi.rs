//! NVIDIA NVAPI CPU-Visible VRAM (CVV) heaps for cards without D3D12 GPU upload heaps.
//!
//! `D3D12_FEATURE_DATA_D3D12_OPTIONS16::GPUUploadHeapSupported` requires WDDM 3.2 (Windows 11 24H2)
//! on Ampere+ (RTX 30/40/50) and is always reported as `false` on Turing (RTX 20), even when the
//! PCIe BAR1 / Resizable BAR aperture exceeds 256 MiB. NVAPI CVV (`NvAPI_D3D12_CreateHeap2` with
//! `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM = 1`, available since driver R465) provides an
//! independent CPU-visible VRAM path for those NVIDIA configurations.
//!
//! Opt-in via the F10 menu (`nvapi_cvv = on` in `settings.ini`, takes effect on next start) or
//! `LARP_CVV=1` (off by default; when off, `nvapi64.dll` is not loaded and default behaviour is
//! unchanged).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, D3D12_HEAP_DESC,
    D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, ID3D12Device, ID3D12Heap,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::core::{GUID, Interface, PCSTR, w};

/// Function IDs from NVIDIA's `nvapi_interface.h`.
const ID_INITIALIZE: u32 = 0x0150_E828;
const ID_QUERY_CPU_VISIBLE_VIDMEM: u32 = 0x2632_2BC3;
const ID_CREATE_HEAP2: u32 = 0x924B_E9D6;

/// `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` from `nvapi.h`.
const NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM: u32 = 1;

/// Stock non-ReBAR RTX 20/30 cards report 200-256 MiB of CVV; only treat CVV as a
/// Resizable-BAR-class mapped VRAM pool when the aperture exceeds 256 MiB.
pub(crate) const MIN_EXPANDED_BAR_BYTES: u64 = 256 << 20;

/// BAR1 headroom reserved for the driver and other processes (`02-larpcity 1c664e652`, `#1197`).
const BAR_RESERVE: u64 = 32 << 20;

/// Consecutive heaps placed in system RAM after which CVV is disabled for the run.
const MISPLACED_MOST: u32 = 4;

/// Bytes of CVV heaps allowed before re-querying NVAPI free BAR1 (saves ~0.2 ms/query).
struct Allowance(AtomicU64);

impl Allowance {
    fn take(&self, bytes: u64, free: impl FnOnce() -> Option<u64>) -> bool {
        if self.0.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(bytes)).is_ok() {
            return true;
        }
        let room = free().unwrap_or(0).saturating_sub(BAR_RESERVE);
        let fits = bytes <= room;
        self.0.store(if fits { (room / 2).saturating_sub(bytes) } else { 0 }, Ordering::Relaxed);
        fits
    }
}

static ALLOWANCE: Allowance = Allowance(AtomicU64::new(0));
static MISPLACED: AtomicU32 = AtomicU32::new(0);

/// Whether CVV has been stopped for this run after [`MISPLACED_MOST`] consecutive spills.
#[allow(dead_code)]
pub(crate) fn stopped() -> bool {
    MISPLACED.load(Ordering::Relaxed) >= MISPLACED_MOST
}

fn went_to_the_pc(bytes: u64, before: [u64; 2], after: [u64; 2]) -> bool {
    let card_delta = after[0].saturating_sub(before[0]);
    let pc_delta = after[1].saturating_sub(before[1]);
    card_delta < bytes && pc_delta >= bytes
}

fn check_placed(bytes: u64, before: Option<[u64; 2]>, after: Option<[u64; 2]>) -> windows::core::Result<()> {
    let (Some(before), Some(after)) = (before, after) else {
        return Ok(());
    };
    if !went_to_the_pc(bytes, before, after) {
        MISPLACED.store(0, Ordering::Relaxed);
        return Ok(());
    }
    let count = MISPLACED.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::warn!(
        bytes,
        count,
        max = MISPLACED_MOST,
        local_before = before[0],
        local_after = after[0],
        sys_before = before[1],
        sys_after = after[1],
        "NVAPI CVV heap landed in system RAM instead of VRAM; releasing"
    );
    if count == MISPLACED_MOST {
        tracing::warn!("NVAPI CVV disabled for this run after 4 consecutive system-RAM placements");
        note_status("stopped: driver placed CVV memory in system RAM (4 consecutive)");
    }
    Err(windows::core::Error::new(E_OUTOFMEMORY, "CVV heap landed in system RAM"))
}

/// Actionable diagnostic hint for NVAPI CVV failures (`FN2-P0.10 #5`, `50-larp-nerr 0bc68f8`).
pub(crate) fn cvv_failure_hint(stage: &str, status: i32) -> String {
    match stage {
        "QueryCpuVisibleVidmem" => format!(
            "NvAPI_D3D12_QueryCpuVisibleVidmem failed ({status}); falling back to 512 MiB CreateHeap2 trial probe (ensure Resizable BAR is enabled in BIOS and NVIDIA DRS `0x000F_00BA`/`0x000F_00BB`/`0x000F_00FF`)"
        ),
        "CreateHeap2" => format!(
            "NvAPI_D3D12_CreateHeap2 failed ({status}); check Resizable BAR in BIOS, driver R465+, and run `larp nv-profile --mb 1024` to apply DRS rBAR settings"
        ),
        "CreatePlacedResource" | "Map" => format!(
            "NVAPI CVV {stage} failed ({status}); verify BAR1 has >32 MiB free headroom or set LARP_CVV=0 to fall back to upload memory"
        ),
        _ => format!("NVAPI CVV {stage} failed ({status}); set LARP_CVV=0 to fall back to upload memory"),
    }
}

/// Whether CVV was requested via `settings.ini` / F10 (`nvapi_cvv = on`) at boot.
static ASKED: AtomicBool = AtomicBool::new(false);

/// Live status line for the F10 settings menu.
static STATUS: Mutex<Option<String>> = Mutex::new(None);

/// Sets whether NVAPI CVV is requested for this run (called by `larp-hle::settings::load`
/// before D3D12 device initialization). Off by default.
pub fn ask(on: bool) {
    ASKED.store(on, Ordering::Relaxed);
}

/// Records the probed mapped-card-memory backend status for the F10 menu.
pub(crate) fn note_status(text: impl Into<String>) {
    *STATUS.lock().unwrap_or_else(|e| e.into_inner()) = Some(text.into());
}

/// Current CVV status line shown in the F10 menu.
pub fn status() -> String {
    if let Some(s) = STATUS.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return s.clone();
    }
    if cvv_asked() {
        "enabled (awaiting GPU probe)".to_owned()
    } else {
        "off (default)".to_owned()
    }
}

/// `NV_HEAP_PARAMS_V1` from `nvapi.h`.
#[repr(C)]
struct NvHeapParams {
    version: u32,
    nv_heap_flags: u32,
}

/// `MAKE_NVAPI_VERSION(NV_HEAP_PARAMS_V1, 1)`.
const NV_HEAP_PARAMS_VER1: u32 = (size_of::<NvHeapParams>() as u32) | (1 << 16);

const _: () = assert!(size_of::<NvHeapParams>() == 8);
const _: () = assert!(NV_HEAP_PARAMS_VER1 == 0x0001_0008);

type QueryInterfaceFn = unsafe extern "C" fn(u32) -> *mut c_void;
type InitializeFn = unsafe extern "C" fn() -> i32;
type QueryCvvFn = unsafe extern "C" fn(*mut c_void, *mut u64, *mut u64) -> i32;
type CreateHeap2Fn =
    unsafe extern "C" fn(*mut c_void, *const D3D12_HEAP_DESC, *const NvHeapParams, *const GUID, *mut *mut c_void) -> i32;

/// Trial heap size used when `NvAPI_D3D12_QueryCpuVisibleVidmem` is unsupported
/// (e.g., Win10 22H2 + RTX 5060 Ti driver 621.47, `FN2-P0.6` / `121-cointosser`).
/// Exceeds `MIN_EXPANDED_BAR_BYTES` (`256 MiB`) so a successful local-VRAM
/// placement empirically proves expanded BAR1 / ReBAR support.
const CVV_TRIAL_HEAP_BYTES: u64 = 512 << 20;
const CVV_TRIAL_MIN_LOCAL_DELTA: u64 = CVV_TRIAL_HEAP_BYTES / 2;

struct NvApi {
    query_cvv: Option<QueryCvvFn>,
    create_heap2: CreateHeap2Fn,
}

fn parse_env_bool(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn cvv_explicitly_disabled() -> bool {
    std::env::var("LARP_CVV")
        .ok()
        .and_then(|v| parse_env_bool(&v))
        == Some(false)
}

fn cvv_asked() -> bool {
    if let Ok(v) = std::env::var("LARP_CVV")
        && let Some(parsed) = parse_env_bool(&v)
    {
        return parsed;
    }
    ASKED.load(Ordering::Relaxed)
}

/// Dynamically load `nvapi64.dll` from `System32`, initialise NVAPI once, and resolve the CVV
/// entry points. `NvAPI_D3D12_QueryCpuVisibleVidmem` is optional (`FN2-P0.6`): when absent or
/// unsupported (Win10 22H2 + newer drivers), [`probe_cvv_trial`] verifies `CreateHeap2` directly.
fn api() -> Option<&'static NvApi> {
    static API: OnceLock<Option<NvApi>> = OnceLock::new();
    API.get_or_init(|| {
        // SAFETY: `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_SYSTEM32` and a NUL-terminated static
        // wide literal; `GetProcAddress` with a NUL-terminated ASCII literal. Function pointers are
        // checked for null before transmuting to the exact signatures published in `nvapi.h`.
        unsafe {
            let dll = LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let qi_raw = GetProcAddress(dll, PCSTR::from_raw(c"nvapi_QueryInterface".as_ptr().cast()))?;
            let qi = std::mem::transmute::<unsafe extern "system" fn() -> isize, QueryInterfaceFn>(qi_raw);

            let init_raw = qi(ID_INITIALIZE);
            let query_raw = qi(ID_QUERY_CPU_VISIBLE_VIDMEM);
            let heap2_raw = qi(ID_CREATE_HEAP2);
            if init_raw.is_null() || heap2_raw.is_null() {
                tracing::warn!("nvapi64.dll is missing required CreateHeap2 entry point");
                return None;
            }
            let init = std::mem::transmute::<*mut c_void, InitializeFn>(init_raw);
            let init_status = init();
            if init_status != 0 {
                tracing::warn!(status = init_status, "NvAPI_Initialize failed");
                return None;
            }
            Some(NvApi {
                query_cvv: (!query_raw.is_null())
                    .then(|| std::mem::transmute::<*mut c_void, QueryCvvFn>(query_raw)),
                create_heap2: std::mem::transmute::<*mut c_void, CreateHeap2Fn>(heap2_raw),
            })
        }
    })
    .as_ref()
}

/// Align a requested byte size up to D3D12's 64 KiB placement alignment (at least one alignment unit).
fn heap_size_bytes(size: u64) -> Option<u64> {
    let align = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    size.max(1).checked_next_multiple_of(align)
}

/// Whether a reported CVV total represents an expanded BAR1 aperture (> 256 MiB).
pub(crate) fn has_expanded_bar(total: u64) -> bool {
    total > MIN_EXPANDED_BAR_BYTES
}

fn trial_delta_proves_local_vram(before: u64, after: u64) -> bool {
    after >= before.saturating_add(CVV_TRIAL_MIN_LOCAL_DELTA)
}

fn query_local_vram_usage(device: &ID3D12Device) -> Option<u64> {
    query_video_memory_groups(device).map(|[local, _]| local)
}

fn query_video_memory_groups(device: &ID3D12Device) -> Option<[u64; 2]> {
    // SAFETY: plain DXGI adapter query for the device's adapter LUID.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter3 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).ok()?;
        let mut local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut non_local = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut local)
            .ok()?;
        adapter
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut non_local)
            .ok()?;
        Some([local.CurrentUsage, non_local.CurrentUsage])
    }
}

fn query_free_bar1(device: &ID3D12Device) -> Option<u64> {
    let query = api()?.query_cvv?;
    let mut total = 0u64;
    let mut free = 0u64;
    // SAFETY: valid device pointer and writable out-parameters matching `nvapi.h`.
    let status = unsafe { query(device.as_raw(), &raw mut total, &raw mut free) };
    (status == 0 && total > 0).then_some(free)
}

/// Empirically probes whether `NvAPI_D3D12_CreateHeap2` places a `512 MiB`
/// `CREATE_NOT_ZEROED` heap in local GPU VRAM (`FN2-P0.6`, `121-cointosser`),
/// immediately dropping the trial heap before returning.
fn probe_cvv_trial(device: &ID3D12Device) -> bool {
    let Some(before) = query_local_vram_usage(device) else {
        return false;
    };
    let Ok(trial_heap) = create_cpu_visible_heap_raw(
        device,
        CVV_TRIAL_HEAP_BYTES,
        D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    ) else {
        return false;
    };
    let after = query_local_vram_usage(device);
    drop(trial_heap);
    let ok = after.is_some_and(|now| trial_delta_proves_local_vram(before, now));
    tracing::info!(
        nvapi_cvv_trial_ok = ok,
        trial_mib = CVV_TRIAL_HEAP_BYTES >> 20,
        local_before_mib = before >> 20,
        local_after_mib = after.unwrap_or(0) >> 20,
        "NVAPI CreateHeap2 empirical 512 MiB local-VRAM trial probe"
    );
    ok
}

/// Total bytes of NVAPI CPU-visible video memory reported or empirically probed
/// for `device`, cached once per process.
///
/// Called only on discrete NVIDIA cards when D3D12 `GPUUploadHeapSupported` is
/// false (e.g., Win10 22H2 / pre-24H2 or Turing), unless explicitly disabled
/// via `LARP_CVV=0`. Tries `NvAPI_D3D12_QueryCpuVisibleVidmem` first; if
/// unavailable or `NVAPI_NOT_SUPPORTED`, falls back to [`probe_cvv_trial`]
/// (`FN2-P0.6`, `121-cointosser`).
pub(crate) fn cpu_visible_vidmem(device: &ID3D12Device) -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        if cvv_explicitly_disabled() {
            return None;
        }
        let api = api()?;
        if let Some(query_cvv) = api.query_cvv {
            let mut total = 0u64;
            let mut free = 0u64;
            // SAFETY: `device.as_raw()` is a live `ID3D12Device` pointer and `total`/`free` are
            // valid writable out-parameters matching `NvAPI_D3D12_QueryCpuVisibleVidmem`.
            let status = unsafe { query_cvv(device.as_raw(), &raw mut total, &raw mut free) };
            if status == 0 && total > 0 {
                tracing::info!(
                    total_mib = total >> 20,
                    free_mib = free >> 20,
                    "NVAPI CPU-visible vidmem"
                );
                return Some(total);
            }
            tracing::info!(
                status,
                total,
                asked = cvv_asked(),
                hint = %cvv_failure_hint("QueryCpuVisibleVidmem", status),
                "NvAPI_D3D12_QueryCpuVisibleVidmem unavailable; running 512 MiB CreateHeap2 trial probe"
            );
        }
        if probe_cvv_trial(device) {
            return Some(CVV_TRIAL_HEAP_BYTES);
        }
        None
    })
}

/// Create a CPU-visible VRAM heap via `NvAPI_D3D12_CreateHeap2` (`CUSTOM` + `WRITE_COMBINE` + `L0`,
/// which honours `NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM` while permitting UAV + `COMMON`).
pub(crate) fn create_cpu_visible_heap(device: &ID3D12Device, size: u64) -> windows::core::Result<ID3D12Heap> {
    create_cpu_visible_heap_with_flags(device, size, D3D12_HEAP_FLAGS(0))
}

fn create_cpu_visible_heap_with_flags(
    device: &ID3D12Device,
    size: u64,
    extra_flags: D3D12_HEAP_FLAGS,
) -> windows::core::Result<ID3D12Heap> {
    if stopped() {
        return Err(windows::core::Error::new(E_OUTOFMEMORY, "NVAPI CVV stopped after system-RAM spills"));
    }
    let bytes = heap_size_bytes(size).ok_or_else(|| windows::core::Error::from(E_INVALIDARG))?;
    // Enforce 32 MiB BAR1 headroom whenever `QueryCpuVisibleVidmem` is supported on this driver.
    if api().and_then(|a| a.query_cvv).is_some() {
        let mut queried = false;
        let mut supported = true;
        let fits = ALLOWANCE.take(bytes, || {
            queried = true;
            let free = query_free_bar1(device);
            supported = free.is_some();
            free
        });
        if queried && supported && !fits {
            tracing::warn!(
                bytes,
                reserve = BAR_RESERVE,
                hint = %cvv_failure_hint("CreatePlacedResource", E_OUTOFMEMORY.0),
                "NVAPI CVV skipped: insufficient BAR1 headroom above 32 MiB reserve"
            );
            return Err(windows::core::Error::new(E_OUTOFMEMORY, "insufficient BAR1 headroom"));
        }
        if !fits && !queried {
            return Err(windows::core::Error::new(E_OUTOFMEMORY, "insufficient BAR1 headroom"));
        }
    }
    let before = query_video_memory_groups(device);
    let heap = create_cpu_visible_heap_raw(device, bytes, extra_flags)?;
    let after = query_video_memory_groups(device);
    if let Err(err) = check_placed(bytes, before, after) {
        drop(heap);
        return Err(err);
    }
    Ok(heap)
}

fn create_cpu_visible_heap_raw(
    device: &ID3D12Device,
    size: u64,
    extra_flags: D3D12_HEAP_FLAGS,
) -> windows::core::Result<ID3D12Heap> {
    let api = api().ok_or_else(|| windows::core::Error::from(E_FAIL))?;
    let bytes = heap_size_bytes(size).ok_or_else(|| windows::core::Error::from(E_INVALIDARG))?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: bytes,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        },
        Alignment: u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | extra_flags,
    };
    let params = NvHeapParams {
        version: NV_HEAP_PARAMS_VER1,
        nv_heap_flags: NV_D3D12_HEAP_FLAG_CPUVISIBLE_VIDMEM,
    };
    let iid = ID3D12Heap::IID;
    let mut raw: *mut c_void = std::ptr::null_mut();
    // SAFETY: `device.as_raw()` is a live `ID3D12Device`; `desc`, `params` and `iid` point to valid
    // structures for the duration of the call. On success (`status == 0` and non-null `raw`), NVAPI
    // returns an owning COM reference to `ID3D12Heap`, which `from_raw` adopts.
    let status = unsafe { (api.create_heap2)(device.as_raw(), &raw const desc, &raw const params, &raw const iid, &raw mut raw) };
    if status != 0 || raw.is_null() {
        tracing::warn!(status, bytes, hint = %cvv_failure_hint("CreateHeap2", status), "NvAPI_D3D12_CreateHeap2 failed");
        return Err(windows::core::Error::from(E_FAIL));
    }
    // SAFETY: `raw` is a non-null owning `ID3D12Heap` COM pointer returned by `CreateHeap2`.
    Ok(unsafe { ID3D12Heap::from_raw(raw) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_params_layout_and_version_match_nvapi() {
        assert_eq!(size_of::<NvHeapParams>(), 8);
        assert_eq!(NV_HEAP_PARAMS_VER1, 0x0001_0008);
    }

    #[test]
    fn expanded_bar_requires_more_than_256_mib() {
        assert!(!has_expanded_bar(0));
        assert!(!has_expanded_bar(200 << 20));
        assert!(!has_expanded_bar(256 << 20));
        assert!(has_expanded_bar((256 << 20) + 1));
        assert!(has_expanded_bar(16 << 30));
    }

    #[test]
    fn heap_size_rounds_up_to_placement_alignment() {
        let align = u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        assert_eq!(heap_size_bytes(0), Some(align));
        assert_eq!(heap_size_bytes(1), Some(align));
        assert_eq!(heap_size_bytes(4096), Some(align));
        assert_eq!(heap_size_bytes(align), Some(align));
        assert_eq!(heap_size_bytes(align + 1), Some(2 * align));
        assert_eq!(heap_size_bytes(u64::MAX), None);
    }

    #[test]
    fn env_bool_parses_standard_tokens() {
        assert_eq!(parse_env_bool("1"), Some(true));
        assert_eq!(parse_env_bool("on"), Some(true));
        assert_eq!(parse_env_bool("0"), Some(false));
        assert_eq!(parse_env_bool("off"), Some(false));
        assert_eq!(parse_env_bool(""), None);
    }

    #[test]
    fn trial_probe_delta_requires_half_trial_heap_in_local_vram() {
        assert!(has_expanded_bar(CVV_TRIAL_HEAP_BYTES));
        assert!(!trial_delta_proves_local_vram(1 << 30, (1 << 30) + (256 << 20) - 1));
        assert!(trial_delta_proves_local_vram(1 << 30, (1 << 30) + (256 << 20)));
        assert!(trial_delta_proves_local_vram(1 << 30, (1 << 30) + (512 << 20)));
    }

    const MIB: u64 = 1 << 20;

    #[test]
    fn heap_needs_room_beyond_bar_reserve() {
        let ask = |free: Option<u64>, bytes: u64| Allowance(AtomicU64::new(0)).take(bytes, || free);
        assert!(ask(Some(BAR_RESERVE + MIB), MIB));
        assert!(!ask(Some(BAR_RESERVE + MIB - 1), MIB));
        assert!(!ask(Some(MIB), MIB));
        assert!(!ask(Some(0), MIB));
        assert!(!ask(None, MIB));
    }

    #[test]
    fn allowance_requeries_after_half_free_bar1() {
        let allowance = Allowance(AtomicU64::new(0));
        let asked = std::cell::Cell::new(0u32);
        let free = std::cell::Cell::new(BAR_RESERVE + 64 * MIB);
        let mut made = 0u32;
        while allowance.take(4 * MIB, || {
            asked.set(asked.get() + 1);
            Some(free.get())
        }) {
            free.set(free.get() - 4 * MIB);
            made += 1;
            assert!(free.get() >= BAR_RESERVE);
        }
        assert_eq!(made, 16);
        assert!((3..=8).contains(&asked.get()), "queries={}", asked.get());
        free.set(BAR_RESERVE + 4 * MIB);
        assert!(allowance.take(4 * MIB, || Some(free.get())));
    }

    #[test]
    fn only_heap_in_system_memory_is_misplaced() {
        const HEAP: u64 = 4 * MIB;
        let before = [1000 * MIB, 200 * MIB];
        assert!(went_to_the_pc(HEAP, before, [before[0], before[1] + HEAP]));
        assert!(!went_to_the_pc(HEAP, before, [before[0] + HEAP, before[1]]));
        assert!(!went_to_the_pc(HEAP, before, [before[0] + HEAP, before[1] + HEAP]));
        assert!(!went_to_the_pc(HEAP, before, before));
        assert!(!went_to_the_pc(HEAP, before, [before[0] - HEAP, before[1]]));
    }

    #[test]
    fn four_consecutive_spills_disable_cvv() {
        static TEST_LOCK: Mutex<()> = Mutex::new(());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        MISPLACED.store(0, Ordering::Relaxed);
        let (before, pc, card) = (Some([0, 0]), Some([0, 4 * MIB]), Some([4 * MIB, 0]));
        for _ in 1..MISPLACED_MOST {
            assert!(check_placed(4 * MIB, before, pc).is_err());
        }
        assert!(check_placed(4 * MIB, before, card).is_ok());
        assert!(check_placed(4 * MIB, None, pc).is_ok());
        for _ in 0..MISPLACED_MOST {
            assert!(!stopped());
            assert!(check_placed(4 * MIB, before, pc).is_err());
        }
        assert!(stopped());
        MISPLACED.store(0, Ordering::Relaxed);
    }

    #[test]
    fn cvv_failure_hint_names_stage_and_rebar() {
        assert!(cvv_failure_hint("QueryCpuVisibleVidmem", -104).contains("0x000F_00BA"));
        assert!(cvv_failure_hint("CreateHeap2", -1).contains("Resizable BAR"));
        assert!(cvv_failure_hint("CreatePlacedResource", -2147024882).contains("32 MiB"));
        assert!(cvv_failure_hint("Map", -2147467259).contains("LARP_CVV=0"));
    }
}
