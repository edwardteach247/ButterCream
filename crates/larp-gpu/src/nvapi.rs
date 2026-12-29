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
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_BUFFER_UAV, D3D12_BUFFER_UAV_FLAG_NONE,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0, D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
    D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
    D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_DESCRIPTOR_RANGE1, D3D12_ELEMENTS_LAYOUT_ARRAY,
    D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS, D3D12_FEATURE_D3D12_OPTIONS5,
    D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_FENCE_FLAG_NONE,
    D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_L0, D3D12_RANGE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, D3D12_RAYTRACING_GEOMETRY_AABBS_DESC,
    D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_DESC_0,
    D3D12_RAYTRACING_GEOMETRY_FLAG_NONE, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
    D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, D3D12_RAYTRACING_TIER_1_1, D3D12_RESOURCE_BARRIER,
    D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
    D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_FLAGS,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATES,
    D3D12_RESOURCE_TRANSITION_BARRIER, D3D12_RESOURCE_UAV_BARRIER, D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
    D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_DESCRIPTOR1,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER_TYPE_SRV,
    D3D12_ROOT_PARAMETER_TYPE_UAV, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0,
    D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAG_NONE, D3D12_SHADER_BYTECODE,
    D3D12_SHADER_VISIBILITY_ALL, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_UAV_DIMENSION_BUFFER,
    D3D12_UNORDERED_ACCESS_VIEW_DESC, D3D12_UNORDERED_ACCESS_VIEW_DESC_0,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
    D3D12SerializeVersionedRootSignature, ID3D12CommandAllocator, ID3D12CommandList,
    ID3D12CommandQueue, ID3D12DescriptorHeap, ID3D12Device, ID3D12Device5, ID3D12Fence,
    ID3D12GraphicsCommandList4, ID3D12Heap, ID3D12PipelineState, ID3D12Resource,
    ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory4,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{GUID, Interface, PCSTR, w};

/// NVAPI shader extension UAV slot (`u127, space99`) used by `op98` RT triangle-vertex fetch
/// (`S-19`, `84-victory-ma @ 5202b23f6`, `GPL-3.0-or-later`).
pub(crate) use larp_shader::emit::sites::{
    NVAPI_REGISTER as NVAPI_EXTN_REGISTER, NVAPI_SPACE as NVAPI_EXTN_SPACE,
};

/// `NV_D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DATA_ACCESS_EX`.
#[allow(dead_code)]
pub(crate) const NVAPI_BUILD_FLAG_ALLOW_DATA_ACCESS_EX: u32 = 0x200;

/// Bounded wait timeout for the `op98` startup self-test fence (ms, never `INFINITE`).
const OP98_PROBE_TIMEOUT_MS: u32 = 2_000;

/// Function IDs from NVIDIA's `nvapi_interface.h`.
const ID_INITIALIZE: u32 = 0x0150_E828;
const ID_QUERY_CPU_VISIBLE_VIDMEM: u32 = 0x2632_2BC3;
const ID_CREATE_HEAP2: u32 = 0x924B_E9D6;
const ID_SET_EXTN_SLOT_LOCAL_THREAD: u32 = 0x43D8_67C0;
const ID_IS_EXTN_OP_SUPPORTED: u32 = 0x3DFA_CEC8;
const ID_GET_RTAS_PREBUILD_EX: u32 = 0x8D02_5B77;
const ID_BUILD_RTAS_EX: u32 = 0xE24E_AD45;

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

/// Dynamically load `nvapi64.dll` from `System32` and initialize NVAPI once.
fn load_nvapi_qi() -> Option<QueryInterfaceFn> {
    static QI: OnceLock<Option<QueryInterfaceFn>> = OnceLock::new();
    *QI.get_or_init(|| {
        // SAFETY: `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_SYSTEM32` and a NUL-terminated static
        // wide literal; `GetProcAddress` with a NUL-terminated ASCII literal. Function pointers are
        // checked for null before transmuting to the exact signatures published in `nvapi.h`.
        unsafe {
            let dll = LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32).ok()?;
            let qi_raw = GetProcAddress(dll, PCSTR::from_raw(c"nvapi_QueryInterface".as_ptr().cast()))?;
            let qi = std::mem::transmute::<unsafe extern "system" fn() -> isize, QueryInterfaceFn>(qi_raw);
            let init_raw = qi(ID_INITIALIZE);
            if init_raw.is_null() {
                tracing::warn!("nvapi64.dll is missing NvAPI_Initialize entry point");
                return None;
            }
            let init = std::mem::transmute::<*mut c_void, InitializeFn>(init_raw);
            let init_status = init();
            if init_status != 0 {
                tracing::warn!(status = init_status, "NvAPI_Initialize failed");
                return None;
            }
            Some(qi)
        }
    })
}

/// Resolves an NVAPI function pointer by interface ID via `System32\nvapi64.dll`.
pub(crate) fn query_interface(id: u32) -> Option<*const c_void> {
    let qi = load_nvapi_qi()?;
    // SAFETY: `nvapi_QueryInterface` returns a static function pointer or null.
    let ptr = unsafe { qi(id) };
    (!ptr.is_null()).then_some(ptr.cast_const())
}

/// Resolve CVV entry points via the shared NVAPI loader.
/// `NvAPI_D3D12_QueryCpuVisibleVidmem` is optional (`FN2-P0.6`): when absent or
/// unsupported (Win10 22H2 + newer drivers), [`probe_cvv_trial`] verifies `CreateHeap2` directly.
fn api() -> Option<&'static NvApi> {
    static API: OnceLock<Option<NvApi>> = OnceLock::new();
    API.get_or_init(|| {
        let qi = load_nvapi_qi()?;
        // SAFETY: pointers are checked for null before transmuting to published `nvapi.h` signatures.
        unsafe {
            let query_raw = qi(ID_QUERY_CPU_VISIBLE_VIDMEM);
            let heap2_raw = qi(ID_CREATE_HEAP2);
            if heap2_raw.is_null() {
                tracing::warn!("nvapi64.dll is missing required CreateHeap2 entry point");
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

// ---------------------------------------------------------------------------
// Native NVAPI `op98` RT triangle-vertex fetch (`S-19`, `84-victory-ma @ 5202b23f6`,
// `GPL-3.0-or-later`).
//
// Integrator wire-ups outside this file (all fail-closed until landed):
// - `larp-shader/src/emit/sites.rs`: flip `nvapi_op98()` to read `HOST_NVAPI_OP98`.
// - `larp-shader/src/emit/shader.rs`: add `nvapi_handles()` + `dx_op()` + `u127, space99` UAV metadata.
// - `larp-shader/src/emit/rayquery.rs`: invoke `nvapi_op98_triangle_positions` at `:855`/`:2462`.
// - `larp-gpu/src/rt.rs`: route BLAS prebuild/build through `prebuild_blas_ex` / `build_blas_ex`.
// - `larp-gpu/src/draw.rs`: bind cached null 256-byte structured UAV via `null_extn_view`.
// - `larp-gpu/src/host.rs` + `vendor.rs`: call `qualify_rt_positions_once` before shader keys/BLAS builds.
// ---------------------------------------------------------------------------

type IsOpSupportedFn = unsafe extern "C" fn(*mut c_void, u32, *mut u8) -> i32;
type SetSlotSpaceFn = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
type GetPrebuildExFn = unsafe extern "C" fn(*mut c_void, *mut NvGetPrebuildExParams) -> i32;
type BuildRtasExFn = unsafe extern "C" fn(*mut c_void, *const NvBuildRtasExParams) -> i32;

#[repr(C)]
#[derive(Clone, Copy)]
union NvGeometryDescExData {
    triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    aabbs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC,
    raw: [u8; 240],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvGeometryDescEx {
    geom_type: u32,
    flags: u32,
    data: NvGeometryDescExData,
}

const _: () = assert!(size_of::<NvGeometryDescEx>() == 248);

#[repr(C)]
#[derive(Clone, Copy)]
struct NvBuildRtasInputsEx {
    ty: i32,
    flags: u32,
    num_descs: u32,
    descs_layout: i32,
    geometry_desc_stride_in_bytes: u32,
    descs_or_instances: u64,
}

#[repr(C)]
struct NvGetPrebuildExParams {
    version: u32,
    p_desc: *const NvBuildRtasInputsEx,
    p_info: *mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
}

const NV_GET_PREBUILD_EX_VER1: u32 = (size_of::<NvGetPrebuildExParams>() as u32) | (1 << 16);
const _: () = assert!(size_of::<NvBuildRtasInputsEx>() == 32);
const _: () = assert!(size_of::<NvGetPrebuildExParams>() == 24);
const _: () = assert!(NV_GET_PREBUILD_EX_VER1 == 0x0001_0018);

#[repr(C)]
#[derive(Clone, Copy)]
struct NvBuildRtasDescEx {
    dest: u64,
    inputs: NvBuildRtasInputsEx,
    source: u64,
    scratch: u64,
}

const _: () = assert!(size_of::<NvBuildRtasDescEx>() == 56);

#[repr(C)]
struct NvBuildRtasExParams {
    version: u32,
    p_desc: *const NvBuildRtasDescEx,
    num_postbuild_info_descs: u32,
    p_postbuild_info_descs: *const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC,
}

const NV_BUILD_RTAS_EX_VER1: u32 = (size_of::<NvBuildRtasExParams>() as u32) | (1 << 16);
const _: () = assert!(size_of::<NvBuildRtasExParams>() == 32);
const _: () = assert!(NV_BUILD_RTAS_EX_VER1 == 0x0001_0020);

#[repr(C)]
#[derive(Clone, Copy)]
struct RtInstanceDesc {
    transform: [[f32; 4]; 3],
    id_and_mask: u32,
    contrib_and_flags: u32,
    accel: u64,
}

const _: () = assert!(size_of::<RtInstanceDesc>() == 64);

struct RtApi {
    local: SetSlotSpaceFn,
    op_supported: Option<IsOpSupportedFn>,
    prebuild: GetPrebuildExFn,
    build: BuildRtasExFn,
}

fn rt_api() -> Option<&'static RtApi> {
    static RT: OnceLock<Option<RtApi>> = OnceLock::new();
    RT.get_or_init(|| {
        // SAFETY: IDs match NVIDIA's published D3D12 NVAPI signatures and
        // `query_interface` rejects null pointers while keeping the DLL loaded.
        unsafe {
            Some(RtApi {
                local: std::mem::transmute::<*const c_void, SetSlotSpaceFn>(query_interface(
                    ID_SET_EXTN_SLOT_LOCAL_THREAD,
                )?),
                op_supported: query_interface(ID_IS_EXTN_OP_SUPPORTED)
                    .map(|p| std::mem::transmute::<*const c_void, IsOpSupportedFn>(p)),
                prebuild: std::mem::transmute::<*const c_void, GetPrebuildExFn>(query_interface(
                    ID_GET_RTAS_PREBUILD_EX,
                )?),
                build: std::mem::transmute::<*const c_void, BuildRtasExFn>(query_interface(
                    ID_BUILD_RTAS_EX,
                )?),
            })
        }
    })
    .as_ref()
}

/// RAII thread-local NVAPI shader-extension slot guard: enters `(reg, space)` and
/// unconditionally resets to `(u32::MAX, 0)` on drop on the exact creating thread.
pub(crate) struct ExtnSlotGuard<'a> {
    device: &'a ID3D12Device,
    local: SetSlotSpaceFn,
    // Slot registration is thread-local and must be reset on the creating thread.
    _thread: PhantomData<std::rc::Rc<()>>,
}

impl Drop for ExtnSlotGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: registration and device remain live on this thread.
        let _ = unsafe { (self.local)(self.device.as_raw(), u32::MAX, 0) };
    }
}

/// Registers `(reg, space)` via `NvAPI_D3D12_SetNvShaderExtnSlotSpaceLocalThread`,
/// returning an RAII guard that resets `(u32::MAX, 0)` on drop.
pub(crate) fn enter_extn_slot_space(
    device: &ID3D12Device,
    reg: u32,
    space: u32,
) -> windows::core::Result<ExtnSlotGuard<'_>> {
    let local = rt_api().ok_or(E_FAIL)?.local;
    // SAFETY: caller keeps `device` alive across PSO creation on this thread.
    if unsafe { local(device.as_raw(), reg, space) } != 0 {
        return Err(E_FAIL.into());
    }
    Ok(ExtnSlotGuard {
        device,
        local,
        _thread: PhantomData,
    })
}

fn convert_geometry_desc(g: &D3D12_RAYTRACING_GEOMETRY_DESC) -> NvGeometryDescEx {
    let mut entry = NvGeometryDescEx {
        geom_type: g.Type.0 as u32,
        flags: g.Flags.0 as u32,
        data: NvGeometryDescExData { raw: [0; 240] },
    };
    if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
        // SAFETY: checked `Type == TRIANGLES`.
        entry.data.triangles = unsafe { g.Anonymous.Triangles };
    } else if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
        // SAFETY: checked `Type == PROCEDURAL_PRIMITIVE_AABBS`.
        entry.data.aabbs = unsafe { g.Anonymous.AABBs };
    }
    entry
}

fn with_nv_geometries<R>(
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    f: impl FnOnce(&[NvGeometryDescEx]) -> R,
) -> R {
    if geometries.len() <= 4 {
        let mut stack = [NvGeometryDescEx {
            geom_type: 0,
            flags: 0,
            data: NvGeometryDescExData { raw: [0; 240] },
        }; 4];
        for (dst, src) in stack.iter_mut().zip(geometries) {
            *dst = convert_geometry_desc(src);
        }
        f(&stack[..geometries.len()])
    } else {
        let heap: Vec<NvGeometryDescEx> = geometries.iter().map(convert_geometry_desc).collect();
        f(&heap)
    }
}

/// Queries bottom-level AS prebuild info via `NvAPI_D3D12_GetRaytracingAccelerationStructurePrebuildInfoEx`
/// with `ALLOW_DATA_ACCESS_EX` (`0x200`). Wired by `rt.rs` integrator hook (`S-19`).
#[allow(dead_code)]
pub(crate) fn prebuild_blas_ex(
    device: &ID3D12Device5,
    flags: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    info: &mut D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
) -> bool {
    if geometries.is_empty()
        || geometries
            .iter()
            .any(|g| g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES)
    {
        return false;
    }
    let Some(prebuild_ex) = rt_api().map(|nv| nv.prebuild) else {
        return false;
    };
    with_nv_geometries(geometries, |nv_geoms| {
        let nv_inputs = NvBuildRtasInputsEx {
            ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL.0,
            flags: flags | NVAPI_BUILD_FLAG_ALLOW_DATA_ACCESS_EX,
            num_descs: nv_geoms.len() as u32,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY.0,
            geometry_desc_stride_in_bytes: size_of::<NvGeometryDescEx>() as u32,
            descs_or_instances: if nv_geoms.is_empty() {
                0
            } else {
                nv_geoms.as_ptr() as u64
            },
        };
        let mut params = NvGetPrebuildExParams {
            version: NV_GET_PREBUILD_EX_VER1,
            p_desc: &raw const nv_inputs,
            p_info: info as *mut _,
        };
        // SAFETY: `device`, `nv_geoms`, `nv_inputs`, `params`, and `info` outlive the call.
        unsafe { prebuild_ex(device.as_raw(), &raw mut params) == 0 }
    })
}

/// Records a bottom-level AS build via `NvAPI_D3D12_BuildRaytracingAccelerationStructureEx`
/// with `ALLOW_DATA_ACCESS_EX` (`0x200`). Wired by `rt.rs` integrator hook (`S-19`).
#[allow(dead_code)]
pub(crate) fn build_blas_ex(
    list: &ID3D12GraphicsCommandList4,
    desc: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    postbuild: Option<&D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC>,
) -> bool {
    let Some(build_ex) = rt_api().map(|nv| nv.build) else {
        return false;
    };
    if desc.Inputs.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL {
        return false;
    }
    let count = desc.Inputs.NumDescs as usize;
    let invoke = |nv_geoms: &[NvGeometryDescEx]| -> bool {
        if nv_geoms.is_empty()
            || nv_geoms
                .iter()
                .any(|g| g.geom_type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES.0 as u32)
        {
            return false;
        }
        let nv_inputs = NvBuildRtasInputsEx {
            ty: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL.0,
            flags: (desc.Inputs.Flags.0 as u32) | NVAPI_BUILD_FLAG_ALLOW_DATA_ACCESS_EX,
            num_descs: nv_geoms.len() as u32,
            descs_layout: D3D12_ELEMENTS_LAYOUT_ARRAY.0,
            geometry_desc_stride_in_bytes: size_of::<NvGeometryDescEx>() as u32,
            descs_or_instances: if nv_geoms.is_empty() {
                0
            } else {
                nv_geoms.as_ptr() as u64
            },
        };
        let desc_ex = NvBuildRtasDescEx {
            dest: desc.DestAccelerationStructureData,
            inputs: nv_inputs,
            source: desc.SourceAccelerationStructureData,
            scratch: desc.ScratchAccelerationStructureData,
        };
        let (num_post, p_post) = match postbuild {
            Some(p) => (1u32, p as *const _),
            None => (0u32, null()),
        };
        let params = NvBuildRtasExParams {
            version: NV_BUILD_RTAS_EX_VER1,
            p_desc: &raw const desc_ex,
            num_postbuild_info_descs: num_post,
            p_postbuild_info_descs: p_post,
        };
        // SAFETY: `list` is open and all referenced descriptors outlive the call.
        unsafe { build_ex(list.as_raw(), &raw const params) == 0 }
    };
    if count == 0 {
        return invoke(&[]);
    }
    if desc.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY {
        // SAFETY: `Inputs` is a valid bottom-level ARRAY description of `count` elements.
        let ptr = unsafe { desc.Inputs.Anonymous.pGeometryDescs };
        if ptr.is_null() {
            return false;
        }
        // SAFETY: caller guarantees `pGeometryDescs` points to `count` valid geometry descs.
        let geoms = unsafe { std::slice::from_raw_parts(ptr, count) };
        with_nv_geometries(geoms, invoke)
    } else if desc.Inputs.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS {
        // SAFETY: `Inputs` is a valid bottom-level ARRAY_OF_POINTERS description.
        let ptrs = unsafe { desc.Inputs.Anonymous.ppGeometryDescs };
        if ptrs.is_null() {
            return false;
        }
        // SAFETY: caller guarantees `ppGeometryDescs` points to `count` valid pointers.
        let slice = unsafe { std::slice::from_raw_parts(ptrs, count) };
        let mut heap = Vec::with_capacity(count);
        for &p in slice {
            if p.is_null() {
                return false;
            }
            // SAFETY: non-null entry in `ppGeometryDescs`.
            heap.push(convert_geometry_desc(unsafe { &*p }));
        }
        invoke(&heap)
    } else {
        false
    }
}

struct EventGuard(HANDLE);

impl Drop for EventGuard {
    fn drop(&mut self) {
        // SAFETY: owns a live Win32 event handle returned by `CreateEventW`.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

fn wait_probe_fence(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    event: HANDLE,
) -> Result<(), String> {
    // SAFETY: caller guarantees `device`, `queue`, `fence`, and `event` are live handles.
    unsafe {
        queue.Signal(fence, 1).map_err(|e| format!("Signal: {e}"))?;
        let completed = fence.GetCompletedValue();
        if completed == u64::MAX {
            let why = device
                .GetDeviceRemovedReason()
                .map_or_else(|e| e.to_string(), |()| String::new());
            return Err(format!("device removed: {why}"));
        }
        if completed >= 1 {
            return Ok(());
        }
        if fence.SetEventOnCompletion(1, event).is_ok() {
            if WaitForSingleObject(event, OP98_PROBE_TIMEOUT_MS) != WAIT_OBJECT_0 {
                return Err(format!("op98 probe fence timed out after {OP98_PROBE_TIMEOUT_MS} ms"));
            }
            if fence.GetCompletedValue() == u64::MAX {
                let why = device
                    .GetDeviceRemovedReason()
                    .map_or_else(|e| e.to_string(), |()| String::new());
                return Err(format!("device removed: {why}"));
            }
            return Ok(());
        }
        let deadline = std::time::Instant::now()
            + std::time::Duration::from_millis(u64::from(OP98_PROBE_TIMEOUT_MS));
        while std::time::Instant::now() < deadline {
            let val = fence.GetCompletedValue();
            if val == u64::MAX {
                let why = device
                    .GetDeviceRemovedReason()
                    .map_or_else(|e| e.to_string(), |()| String::new());
                return Err(format!("device removed: {why}"));
            }
            if val >= 1 {
                return Ok(());
            }
            std::thread::yield_now();
        }
        Err(format!("op98 probe fence timed out after {OP98_PROBE_TIMEOUT_MS} ms"))
    }
}

fn create_probe_buffer(
    device: &ID3D12Device,
    heap_type: D3D12_HEAP_TYPE,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size.max(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: `heap`, `desc`, and `res` are valid locals for the duration of the call.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res)
    }
    .map_err(|e| format!("CreateCommittedResource: {e}"))?;
    res.ok_or_else(|| "CreateCommittedResource returned null".to_owned())
}

fn create_probe_pso(
    device: &ID3D12Device,
    dxil: &[u8],
) -> Result<(ID3D12RootSignature, ID3D12PipelineState), String> {
    let space = larp_shader::emit::ROOT_CBV_SPACE;
    let range = [D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        NumDescriptors: 1,
        BaseShaderRegister: NVAPI_EXTN_REGISTER,
        RegisterSpace: NVAPI_EXTN_SPACE,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: 0,
    }];
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: u32::from(larp_shader::emit::sites::SLOT_RTAS),
                    RegisterSpace: space,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: space,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: range.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let ver = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: `ver` and referenced parameter arrays outlive serialization.
    unsafe { D3D12SerializeVersionedRootSignature(&ver, &mut blob, None) }
        .map_err(|e| format!("D3D12SerializeVersionedRootSignature: {e}"))?;
    let blob = blob.ok_or_else(|| "serialized root signature blob missing".to_owned())?;
    // SAFETY: `blob` owns the serialized bytes until dropped.
    let rs_bytes =
        unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
    // SAFETY: valid serialized root signature.
    let root: ID3D12RootSignature =
        unsafe { device.CreateRootSignature(0, rs_bytes) }.map_err(|e| format!("CreateRootSignature: {e}"))?;

    let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        // SAFETY: borrowed COM pointer; `root` outlives `CreateComputePipelineState`.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        ..Default::default()
    };
    let _guard = enter_extn_slot_space(device, NVAPI_EXTN_REGISTER, NVAPI_EXTN_SPACE)
        .map_err(|e| format!("enter_extn_slot_space: {e}"))?;
    // SAFETY: `pso_desc`, `root`, and `dxil` outlive PSO creation; `_guard` resets `(u32::MAX, 0)`.
    let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&pso_desc) }
        .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
    Ok((root, pso))
}

/// Validates a 1-triangle BLAS + 1-ray `op98` fetch with exact 0-ULP `[1, 0, 2]` corner order.
fn verify_op98_probe_words(words: &[u32; 10], tri: &[[f32; 3]; 3]) -> bool {
    let hit = (words[0] & 0x8000_0000) != 0;
    if !hit {
        return false;
    }
    let expected = [tri[1], tri[0], tri[2]];
    for v in 0..3 {
        for c in 0..3 {
            if words[1 + v * 3 + c] != expected[v][c].to_bits() {
                return false;
            }
        }
    }
    true
}

/// Runs the mandatory 1-triangle BLAS + 1-ray NVAPI `op98` startup self-test probe.
/// Fails closed if NVAPI `op86`, DXR Tier 1.1, `prebuild_blas_ex`/`build_blas_ex`,
/// fence completion (2 s cap), device health, or 0-ULP `[1, 0, 2]` corner readback fails.
#[allow(dead_code)]
pub(crate) fn boot_self_test_rt_positions(device: &ID3D12Device, probe_dxil: &[u8]) -> bool {
    if probe_dxil.is_empty() {
        return false;
    }
    let Some(nv) = rt_api() else { return false };
    if let Some(is_op) = nv.op_supported {
        let mut op86_ok = 0u8;
        // SAFETY: `device.as_raw()` is a live `ID3D12Device`; `op86_ok` is a valid out byte.
        let status = unsafe { is_op(device.as_raw(), 86, &raw mut op86_ok) };
        if status != 0 || op86_ok == 0 {
            tracing::info!(status, op86_ok, "host device: NVAPI shader extension op86 unavailable");
            return false;
        }
    }
    let mut rt_opts = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: `rt_opts` matches `D3D12_FEATURE_D3D12_OPTIONS5`.
    let has_rt11 = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut rt_opts).cast(),
                size_of_val(&rt_opts) as u32,
            )
            .is_ok()
    } && rt_opts.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !has_rt11 {
        return false;
    }
    let Ok(device5) = device.cast::<ID3D12Device5>() else {
        return false;
    };

    let tri: [[f32; 3]; 3] = [
        [2.1234567_f32, 0.11111111_f32, std::f32::consts::SQRT_2],
        [2.9876542_f32, 0.22222222_f32, 1.7320508_f32],
        [2.5555556_f32, 0.9191919_f32, 1.618034_f32],
    ];

    let ok = (|| -> Result<bool, String> {
        let (root, pso) = create_probe_pso(device, probe_dxil)?;

        let vb = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let inst_up = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let blas = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            65536,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let tlas = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            65536,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            131072,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let out_uav = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_DEFAULT,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let out_rb = create_probe_buffer(
            device,
            D3D12_HEAP_TYPE_READBACK,
            256,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )?;

        // SAFETY: temporary upload buffers, 1-tri BLAS/TLAS build, 1-thread probe dispatch, and readback.
        unsafe {
            let mut p = null_mut();
            vb.Map(0, None, Some(&mut p)).map_err(|e| format!("Map vb: {e}"))?;
            std::ptr::copy_nonoverlapping(tri.as_ptr().cast::<f32>(), p.cast::<f32>(), 9);
            vb.Unmap(0, None);

            let inst = RtInstanceDesc {
                transform: [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                ],
                id_and_mask: 0xFF << 24,
                contrib_and_flags: 0,
                accel: blas.GetGPUVirtualAddress(),
            };
            let mut ip = null_mut();
            inst_up
                .Map(0, None, Some(&mut ip))
                .map_err(|e| format!("Map inst_up: {e}"))?;
            std::ptr::write(ip.cast::<RtInstanceDesc>(), inst);
            inst_up.Unmap(0, None);

            let geom = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vb.GetGPUVirtualAddress(),
                            StrideInBytes: 12,
                        },
                    },
                },
            };
            let build_flags =
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            if !prebuild_blas_ex(&device5, build_flags, std::slice::from_ref(&geom), &mut info)
                || info.ResultDataMaxSizeInBytes > 65536
                || info.ScratchDataSizeInBytes > 65536
            {
                return Ok(false);
            }

            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })
                .map_err(|e| format!("CreateCommandQueue: {e}"))?;
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                .map_err(|e| format!("CreateCommandAllocator: {e}"))?;
            let list: ID3D12GraphicsCommandList4 = device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &alloc,
                    None::<&ID3D12PipelineState>,
                )
                .map_err(|e| format!("CreateCommandList: {e}"))?;
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .map_err(|e| format!("CreateFence: {e}"))?;
            let event = EventGuard(
                CreateEventW(None, false, false, None).map_err(|e| format!("CreateEventW: {e}"))?,
            );

            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("CreateDescriptorHeap: {e}"))?;
            device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 256,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                        },
                    },
                }),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );

            let blas_desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: blas.GetGPUVirtualAddress(),
                Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                    Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                    Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                    NumDescs: 1,
                    DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                    Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                        pGeometryDescs: &raw const geom,
                    },
                },
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
            };
            let tlas_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: inst_up.GetGPUVirtualAddress(),
                },
            };
            let mut tlas_info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            device5.GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, &mut tlas_info);
            if tlas_info.ResultDataMaxSizeInBytes > 65536
                || tlas_info.ScratchDataSizeInBytes > 65536
            {
                return Ok(false);
            }

            if !build_blas_ex(&list, &blas_desc, None) {
                return Ok(false);
            }

            let uav_blas = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::transmute_copy(&blas),
                    }),
                },
            };
            list.ResourceBarrier(&[uav_blas]);

            let tdesc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: tlas.GetGPUVirtualAddress(),
                Inputs: tlas_inputs,
                SourceAccelerationStructureData: 0,
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress() + 65536,
            };
            list.BuildRaytracingAccelerationStructure(&tdesc, None);

            let uav_tlas = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::transmute_copy(&tlas),
                    }),
                },
            };
            list.ResourceBarrier(&[uav_tlas]);

            list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.SetComputeRootSignature(&root);
            list.SetPipelineState(&pso);
            list.SetComputeRootShaderResourceView(0, tlas.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, out_uav.GetGPUVirtualAddress());
            list.SetComputeRootDescriptorTable(2, heap.GetGPUDescriptorHandleForHeapStart());
            list.Dispatch(1, 1, 1);

            let to_copy = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&out_uav),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            list.ResourceBarrier(&[to_copy]);
            list.CopyBufferRegion(&out_rb, 0, &out_uav, 0, 40);
            list.Close().map_err(|e| format!("Close: {e}"))?;

            let cmd: ID3D12CommandList = list.cast().map_err(|e| format!("cast CommandList: {e}"))?;
            queue.ExecuteCommandLists(&[Some(cmd)]);
            if let Err(why) = wait_probe_fence(device, &queue, &fence, event.0) {
                // Keep GPU resources leaked once on timeout/device-loss so the driver never touches freed memory.
                std::mem::forget((
                    root, pso, vb, inst_up, blas, tlas, scratch, out_uav, out_rb, heap, queue,
                    alloc, list, fence, event,
                ));
                return Err(why);
            }

            let mut rp = null_mut();
            out_rb
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 40 }), Some(&mut rp))
                .map_err(|e| format!("Map out_rb: {e}"))?;
            let slice = std::slice::from_raw_parts(rp.cast::<u32>(), 10);
            let mut words = [0u32; 10];
            words.copy_from_slice(slice);
            out_rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));

            if !verify_op98_probe_words(&words, &tri) {
                return Ok(false);
            }
            if device.GetDeviceRemovedReason().is_err() {
                return Ok(false);
            }
            Ok(true)
        }
    })()
    .unwrap_or_else(|e| {
        tracing::warn!(error = %e, "host device: NVAPI op98 RT self-test failed");
        false
    });

    tracing::info!(
        self_test_0ulp = ok,
        "host device: NVAPI op98 RT triangle-vertex fetch boot probe"
    );
    ok
}

fn can_qualify_rt_positions(
    host_ray_queries: bool,
    triangle_positions_6_10: bool,
    on_wine: bool,
    is_nvidia: bool,
) -> bool {
    host_ray_queries && !triangle_positions_6_10 && !on_wine && is_nvidia
}

/// Qualifies native NVAPI `op98` RT triangle-vertex fetch once per process using a
/// caller-supplied pure-Rust probe DXIL container (wired by `host.rs` + `vendor.rs`).
#[allow(dead_code)]
pub(crate) fn qualify_rt_positions_once(
    device: &ID3D12Device,
    on_wine: bool,
    is_nvidia: bool,
    probe_dxil: &[u8],
) -> bool {
    static QUALIFIED: OnceLock<bool> = OnceLock::new();
    *QUALIFIED.get_or_init(|| {
        use larp_shader::emit::sites;
        can_qualify_rt_positions(
            sites::host_ray_queries(),
            sites::triangle_positions_6_10(),
            on_wine,
            is_nvidia,
        ) && boot_self_test_rt_positions(device, probe_dxil)
    })
}

/// Writes the null 256-byte structured UAV descriptor required by NVAPI's
/// `u127, space99` extension slot into `heap` at `index`. Wired by `draw.rs` (`S-19`).
#[allow(dead_code)]
pub(crate) fn null_extn_view(heap: &crate::descriptor::host::HostHeap, index: u32) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                NumElements: 1,
                StructureByteStride: 256,
                ..Default::default()
            },
        },
    };
    let Some(host) = crate::host::host() else {
        return;
    };
    // SAFETY: caller allocated this unused descriptor slot on `heap`.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            heap.cpu(index),
        );
    }
    heap.set_shift(index, 0);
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

    #[test]
    fn op98_abi_layouts_and_qualification_gate() {
        assert_eq!(NVAPI_EXTN_REGISTER, 127);
        assert_eq!(NVAPI_EXTN_SPACE, 99);
        assert_eq!(NVAPI_BUILD_FLAG_ALLOW_DATA_ACCESS_EX, 0x200);
        assert_eq!(size_of::<NvGeometryDescEx>(), 248);
        assert_eq!(size_of::<NvBuildRtasInputsEx>(), 32);
        assert_eq!(size_of::<NvGetPrebuildExParams>(), 24);
        assert_eq!(NV_GET_PREBUILD_EX_VER1, 0x0001_0018);
        assert_eq!(size_of::<NvBuildRtasDescEx>(), 56);
        assert_eq!(size_of::<NvBuildRtasExParams>(), 32);
        assert_eq!(NV_BUILD_RTAS_EX_VER1, 0x0001_0020);
        assert_eq!(size_of::<RtInstanceDesc>(), 64);

        assert!(can_qualify_rt_positions(true, false, false, true));
        assert!(!can_qualify_rt_positions(false, false, false, true));
        assert!(!can_qualify_rt_positions(true, true, false, true));
        assert!(!can_qualify_rt_positions(true, false, true, true));
        assert!(!can_qualify_rt_positions(true, false, false, false));
    }

    #[test]
    fn op98_probe_words_require_hit_and_exact_102_corners() {
        let tri: [[f32; 3]; 3] = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ];
        let mut good = [0u32; 10];
        good[0] = 0x8000_0000;
        let expected = [tri[1], tri[0], tri[2]];
        for v in 0..3 {
            for c in 0..3 {
                good[1 + v * 3 + c] = expected[v][c].to_bits();
            }
        }
        assert!(verify_op98_probe_words(&good, &tri));

        let mut miss = good;
        miss[0] = 0;
        assert!(!verify_op98_probe_words(&miss, &tri));

        let mut unswizzled = good;
        for v in 0..3 {
            for c in 0..3 {
                unswizzled[1 + v * 3 + c] = tri[v][c].to_bits();
            }
        }
        assert!(!verify_op98_probe_words(&unswizzled, &tri));

        let mut one_ulp = good;
        one_ulp[1] = one_ulp[1].wrapping_add(1);
        assert!(!verify_op98_probe_words(&one_ulp, &tri));
    }
}
