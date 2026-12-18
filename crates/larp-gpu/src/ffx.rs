//! AMD's FidelityFX runtime on the host: the loader
//! `amd_fidelityfx_loader_dx12.dll` and the effect libraries beside it
//! (`amd_fidelityfx_upscaler_dx12.dll`, `amd_fidelityfx_framegeneration_dx12.dll`),
//! from the folder `LARP_FSR_PATH` names. FSR upscaling ([`crate::dlss`])
//! and FSR frame generation ([`crate::dlssfg`]) call it through [`api`].
//!
//! The runtime is loaded and called by function pointer, not linked:
//! nothing of AMD's is part of this program. Its API is the public one of
//! the SDK's headers (`ffx_api.h`, `dx12/ffx_api_dx12.h`, `ffx_upscale.h`,
//! `ffx_framegeneration.h`): five calls taking chains of descriptions, each
//! headed by its type and the next in the chain. The loader picks, for each
//! effect, the newest version the device has (FSR 4 on the AMD cards that
//! have it, else FSR 3.1); [`prepare`] says which versions it offers.
//!
//! A second runtime of the same API is DittoSR ([`Library::Ditto`]): one
//! DLL, `amd_fidelityfx_dx12.dll` of its build, from the folder
//! `LARP_DITTOSR_PATH` names, else `dittosr\` beside `larp.exe`. It answers
//! the upscaler itself and, with `frame_gen=1` in the `dittosr.ini` beside
//! it, frame generation with a context of its own (prepare and dispatch
//! alone, as [`crate::fsrfg`] drives it). Without AMD's DLL beside it (as
//! `amd_fidelityfx_dx12.orig.dll`) it is DittoSR alone. Its menu and its
//! keys are left off in that ini (`menu_key=0`: no hook of the swap chain or
//! the queues; `reload_key=0`, `toggle_key=0`: F9 and F10 are the layer's).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::core::Interface;

/// `ffxReturnCode_t` values (`FfxApiReturnCodes`).
pub const OK: u32 = 0;
pub const ERROR: u32 = 1;
pub const UNKNOWN_DESCTYPE: u32 = 2;
pub const PARAMETER: u32 = 6;

/// Description types (`ffx_api.h`, `ffx_api_dx12.h`, `ffx_upscale.h`,
/// `ffx_framegeneration.h`).
pub const QUERY_GET_VERSIONS: u64 = 4;
/// `FFX_API_DESC_TYPE_OVERRIDE_VERSION`: chained to an effect's creation, pins it to one version id of [`versions`].
pub const OVERRIDE_VERSION: u64 = 5;
pub const QUERY_GET_PROVIDER_VERSION: u64 = 6;
/// `FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG` (`ffxConfigureDescGlobalDebug`).
pub const CONFIGURE_GLOBALDEBUG: u64 = 7;
pub const EFFECT_ID_DENOISER: u64 = 0x0005_0000;
pub const GLOBALDEBUG_LEVEL_WARNINGS: u32 = 2;
pub const GLOBALDEBUG_LEVEL_VERBOSE: u32 = 0x0fff_ffff;
pub const CREATE_BACKEND_DX12: u64 = 0x0000_0002;
pub const CREATE_UPSCALE: u64 = 0x0001_0000;
pub const DISPATCH_UPSCALE: u64 = 0x0001_0001;
pub const QUERY_UPSCALE_JITTER_PHASE_COUNT: u64 = 0x0001_0004;
pub const QUERY_UPSCALE_JITTER_OFFSET: u64 = 0x0001_0005;
pub const QUERY_UPSCALE_GPU_MEMORY: u64 = 0x0001_0008;
pub const CREATE_UPSCALE_VERSION: u64 = 0x0001_000B;
pub const CREATE_FRAMEGENERATION: u64 = 0x0002_0001;
pub const CONFIGURE_FRAMEGENERATION: u64 = 0x0002_0002;
pub const DISPATCH_FRAMEGENERATION: u64 = 0x0002_0003;
pub const DISPATCH_FRAMEGENERATION_PREPARE: u64 = 0x0002_0004;
pub const DISPATCH_FRAMEGENERATION_PREPARE_CAMERAINFO: u64 = 0x0002_000A;
pub const QUERY_FRAMEGENERATION_GPU_MEMORY_USAGE: u64 = 0x0002_0007;
pub const DISPATCH_FRAMEGENERATION_PREPARE_V2: u64 = 0x0002_000C;
pub const CREATE_FRAMEGENERATION_VERSION: u64 = 0x0002_000E;
/// AMD FidelityFX Denoiser / Ray Regeneration (`ffx_denoiser.h`, `FFX_API_EFFECT_ID_DENOISER = 0x00050000`).
pub const CREATE_DENOISER: u64 = 0x0005_0001;
pub const CONFIGURE_DENOISER_KEYVALUE: u64 = 0x0005_0021;
pub const DISPATCH_DENOISER: u64 = 0x0005_0041;
pub const DISPATCH_DENOISER_INDIRECT_DIFFUSE: u64 = 0x0005_0047;
pub const DISPATCH_DENOISER_INDIRECT_SPECULAR: u64 = 0x0005_0048;
pub const QUERY_DENOISER_GPU_MEMORY_USAGE: u64 = 0x0005_0082;

/// `FfxApiResourceState`: the state a resource named in a description is
/// in, and is left in, around the call that records with it.
pub const STATE_COMMON: u32 = 1 << 0;
pub const STATE_UNORDERED_ACCESS: u32 = 1 << 1;
pub const STATE_COMPUTE_READ: u32 = 1 << 2;
pub const STATE_PIXEL_COMPUTE_READ: u32 = (1 << 3) | (1 << 2);

/// `FfxApiResourceState` bits as the legacy D3D12 states the runtime's
/// barriers give them (`ffxGetDX12StateFromResourceState`).
pub(crate) fn legacy_state(state: u32) -> u32 {
    const MAP: [(u32, u32); 9] = [
        (STATE_UNORDERED_ACCESS, 0x8),
        (STATE_COMPUTE_READ, 0x40),
        (1 << 3, 0x80),  // pixel read
        (1 << 4, 0x800), // copy source
        (1 << 5, 0x400), // copy destination
        (1 << 6, 0x200), // indirect argument
        (1 << 8, 0x4),   // render target
        (1 << 9, 0x10),  // depth attachment
        (1 << 0, 0),     // common
    ];
    MAP.iter().filter(|(bit, _)| state & bit != 0).fold(0, |s, (_, legacy)| s | legacy)
}

/// The legacy D3D12 state of a texture the title names in `state`, where that
/// state is one a texture can hold: an unsupported bit, or no state, is `None`
/// rather than silently mapping to `COMMON` (`47-clancy-larp 42c7341`).
///
/// A texture may combine read states, but a write layout stands alone.
pub(crate) fn texture_legacy_state(state: u32) -> Option<u32> {
    const READS: u32 = STATE_PIXEL_COMPUTE_READ | (1 << 4);
    const SINGLE: u32 = STATE_COMMON | STATE_UNORDERED_ACCESS | (1 << 5) | (1 << 8) | (1 << 9);
    let readable = state != 0 && state & !READS == 0;
    (readable || (state.is_power_of_two() && state & SINGLE != 0)).then(|| legacy_state(state))
}

/// Pre-exposure clamped into the valid domain (finite and strictly positive),
/// else `1.0` (`0` is the title's unset value, so `odd` is true only for
/// non-finite or negative inputs; `02-larpcity 3e602471`).
pub(crate) fn sanitize_pre_exposure(v: f32) -> (f32, bool) {
    let odd = !v.is_finite() || v < 0.0;
    (if v.is_finite() && v > 0.0 { v } else { 1.0 }, odd)
}

/// `ffxOverrideVersion`: chained to context creation to select a specific provider version id.
#[repr(C)]
pub struct OverrideVersion {
    pub header: Header,
    pub version_id: u64,
}

/// `ffxConfigureDescGlobalDebug`: installs a per-effect message callback.
#[repr(C)]
pub struct ConfigureGlobalDebug {
    pub header: Header,
    pub effect_id: u64,
    pub message: Option<unsafe extern "C" fn(u32, *const u16)>,
    pub debug_level: u32,
}

/// `FfxApiResourceDescription`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ResourceDescription {
    pub kind: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_count: u32,
    pub flags: u32,
    pub usage: u32,
}

/// `FfxApiResource`: a resource named in a description.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Resource {
    pub resource: *mut c_void,
    pub description: ResourceDescription,
    pub state: u32,
}

impl Resource {
    /// None named.
    pub const NONE: Resource = Resource {
        resource: std::ptr::null_mut(),
        description: ResourceDescription { kind: 0, format: 0, width: 0, height: 0, depth: 0, mip_count: 0, flags: 0, usage: 0 },
        state: 0,
    };
}

/// `ffxApiGetSurfaceFormatDX12`: a DXGI format as the runtime names it
/// (0, unknown, for the ones it has none for).
pub fn surface_format(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => 1,
        DXGI_FORMAT_R32G32B32A32_UINT => 2,
        DXGI_FORMAT_R32G32B32A32_FLOAT => 3,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 4,
        DXGI_FORMAT_R32G32B32_FLOAT => 5,
        DXGI_FORMAT_R32G32_FLOAT => 6,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT | DXGI_FORMAT_R8_UINT => 7,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24_UNORM_X8_TYPELESS | DXGI_FORMAT_R32_UINT => 8,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => 9,
        DXGI_FORMAT_R8G8B8A8_UNORM => 10,
        DXGI_FORMAT_R8G8B8A8_SNORM => 11,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => 12,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => 13,
        DXGI_FORMAT_B8G8R8A8_UNORM => 14,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => 15,
        DXGI_FORMAT_R11G11B10_FLOAT => 16,
        DXGI_FORMAT_R10G10B10A2_UNORM => 17,
        DXGI_FORMAT_R16G16_FLOAT => 18,
        DXGI_FORMAT_R16G16_UINT => 19,
        DXGI_FORMAT_R16G16_SINT => 20,
        DXGI_FORMAT_R16_FLOAT => 21,
        DXGI_FORMAT_R16_UINT => 22,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_UNORM => 23,
        DXGI_FORMAT_R16_SNORM => 24,
        DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_A8_UNORM => 25,
        DXGI_FORMAT_R8G8_UNORM => 26,
        DXGI_FORMAT_R8G8_UINT => 27,
        DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
        | DXGI_FORMAT_D32_FLOAT
        | DXGI_FORMAT_R32_FLOAT => 28,
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => 29,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => 30,
        DXGI_FORMAT_R32G32_TYPELESS => 31,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => 32,
        DXGI_FORMAT_R16G16_TYPELESS => 33,
        DXGI_FORMAT_R16_TYPELESS => 34,
        DXGI_FORMAT_R8_TYPELESS => 35,
        DXGI_FORMAT_R8G8_TYPELESS => 36,
        DXGI_FORMAT_R32_TYPELESS => 37,
        DXGI_FORMAT_R8_SNORM => 39,
        _ => 0,
    }
}

/// What a dispatch reads a resource as; chooses how a typeless texture's bits
/// are named (especially which plane of a depth-stencil texture; `02-larpcity 3e602471`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// Colour, a mask, the exposure or an output.
    Color,
    Depth,
    MotionVectors,
}

/// Typed `FfxApiSurfaceFormat`s that can view a texture of the typeless
/// `format`, with the runtime's default view first (float for 16/32-bit
/// channels, depth for depth-stencil families).
fn typed_views(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> &'static [u32] {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => &[3, 2],
        DXGI_FORMAT_R16G16B16A16_TYPELESS => &[4],
        DXGI_FORMAT_R32G32_TYPELESS => &[6],
        DXGI_FORMAT_R32G8X24_TYPELESS => &[28, 7],
        DXGI_FORMAT_R24G8_TYPELESS => &[8, 7],
        DXGI_FORMAT_R8G8B8A8_TYPELESS => &[10, 11, 12],
        DXGI_FORMAT_B8G8R8A8_TYPELESS => &[14, 15],
        DXGI_FORMAT_R10G10B10A2_TYPELESS => &[17],
        DXGI_FORMAT_R16G16_TYPELESS => &[18, 19, 20],
        DXGI_FORMAT_R16_TYPELESS => &[21, 22, 23, 24],
        DXGI_FORMAT_R8_TYPELESS => &[25, 7, 39],
        DXGI_FORMAT_R8G8_TYPELESS => &[26, 27],
        DXGI_FORMAT_R32_TYPELESS => &[28, 8],
        _ => &[],
    }
}

/// Resolves the `FfxApiSurfaceFormat` for a host texture of `host_format` that
/// the title described as `title_ffx_format` (`0`: none) when read in `slot`.
///
/// Typed host formats are preserved as-is. Typeless depth/motion-vector inputs
/// never stay typeless, and depth slots always pick the depth plane rather than
/// a stencil-only view (`02-larpcity 3e602471`).
pub(crate) fn resolve_typeless_format(
    host_format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    title_ffx_format: u32,
    slot: Slot,
) -> u32 {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const R32_UINT: u32 = 8;
    const R16_FLOAT: u32 = 21;
    const R16_UNORM: u32 = 23;
    const R32_FLOAT: u32 = 28;
    if slot == Slot::Depth {
        match host_format {
            DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_R32_TYPELESS => {
                return R32_FLOAT;
            }
            DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_X24_TYPELESS_G8_UINT => return R32_UINT,
            DXGI_FORMAT_R16_TYPELESS => {
                return if title_ffx_format == R16_FLOAT { R16_FLOAT } else { R16_UNORM };
            }
            _ => {}
        }
    }
    let views = typed_views(host_format);
    if views.contains(&title_ffx_format) {
        return title_ffx_format;
    }
    match (slot, views) {
        (Slot::Depth | Slot::MotionVectors, [first, ..]) => *first,
        _ => surface_format(host_format),
    }
}

/// `FfxApiResourceUsage` of a host texture of `format` created with `flags`.
/// Typeless depth-stencil resources with `ALLOW_DEPTH_STENCIL` receive
/// `DEPTH_TARGET` (plus `STENCIL_TARGET` for packed stencil families;
/// `47-clancy-larp 62e5fb2`, `02-larpcity 3e602471`).
pub(crate) fn resource_usage(
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    flags: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
) -> u32 {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    use windows::Win32::Graphics::Dxgi::Common::*;
    const UAV: u32 = 1 << 1;
    const DEPTH_TARGET: u32 = 1 << 2;
    const STENCIL_TARGET: u32 = 1 << 5;
    let is_depth = flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let mut usage = match format {
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_D32_FLOAT => DEPTH_TARGET,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => DEPTH_TARGET | STENCIL_TARGET,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R32_TYPELESS if is_depth => DEPTH_TARGET,
        DXGI_FORMAT_R24G8_TYPELESS | DXGI_FORMAT_R32G8X24_TYPELESS if is_depth => DEPTH_TARGET | STENCIL_TARGET,
        _ if is_depth => DEPTH_TARGET,
        _ => 0,
    };
    if flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        usage |= UAV;
    }
    usage
}

/// `ffxApiGetResourceDX12`: a texture of the host device in `state`, as a
/// description names it.
pub fn resource(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, state: u32) -> Resource {
    resource_with_format(texture, state, 0, Slot::Color)
}

/// [`resource`], resolved for `slot` with the title's stated
/// `FfxApiSurfaceFormat` (`0`: none).
pub(crate) fn resource_with_format(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    title_ffx_format: u32,
    slot: Slot,
) -> Resource {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
    };
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    // `FfxApiResourceType` (`ffxApiGetResourceDX12`): buffer 0, 1D 1, 2D 2,
    // cube 3 (a 2D texture of six layers), 3D 4.
    let kind = match (desc.Dimension, desc.DepthOrArraySize) {
        (D3D12_RESOURCE_DIMENSION_TEXTURE1D, _) => 1,
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6) => 3,
        (D3D12_RESOURCE_DIMENSION_TEXTURE2D, _) => 2,
        (D3D12_RESOURCE_DIMENSION_TEXTURE3D, _) => 4,
        _ => 0,
    };
    Resource {
        resource: texture.as_raw(),
        description: ResourceDescription {
            kind,
            format: resolve_typeless_format(desc.Format, title_ffx_format, slot),
            width: desc.Width as u32,
            height: desc.Height,
            depth: u32::from(desc.DepthOrArraySize),
            mip_count: u32::from(desc.MipLevels),
            flags: 0,
            usage: resource_usage(desc.Format, desc.Flags),
        },
        state,
    }
}

/// `ffxApiHeader`: every description starts with one.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub kind: u64,
    pub next: *mut Header,
}

impl Header {
    pub const fn new(kind: u64) -> Self {
        Self { kind, next: std::ptr::null_mut() }
    }
}

/// `ffxCreateBackendDX12Desc`: chained to an effect's creation, the device
/// it runs on.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BackendDx12 {
    pub header: Header,
    pub device: *mut c_void,
}

/// `ffxQueryDescGetVersions`.
#[repr(C)]
struct GetVersions {
    header: Header,
    create_desc_type: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const u8,
}

/// `ffxQueryGetProviderVersion`.
#[repr(C)]
pub struct ProviderVersion {
    pub header: Header,
    pub id: u64,
    pub name: *const u8,
}

pub type Context = *mut c_void;
type Create = unsafe extern "C" fn(*mut Context, *mut Header, *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
type Configure = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
type Query = unsafe extern "C" fn(*mut Context, *mut Header) -> u32;
type Dispatch = unsafe extern "C" fn(*mut Context, *const Header) -> u32;

/// The runtime's five calls. A context is not thread-safe
/// (`frame-interpolation-api.md`, "Thread safety"): each is used under a
/// lock of its own.
pub struct Api {
    pub create: Create,
    pub destroy: Destroy,
    pub configure: Configure,
    pub query: Query,
    pub dispatch: Dispatch,
}

/// The FidelityFX runtimes the layer can load: AMD's, and DittoSR's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Library {
    Amd,
    Ditto,
}

impl Library {
    fn index(self) -> usize {
        self as usize
    }

    /// The upscaler's name in lines and the menu.
    pub fn name(self) -> &'static str {
        match self {
            Library::Amd => "FSR",
            Library::Ditto => "DittoSR",
        }
    }
}

/// The Cyboman FSR 4 upscaler variants (`fsr4-shader-performance-overrides`,
/// adapted from `extraSousacy/extraSousacy` `ea73170d`, `jojo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CybomanVariant {
    Exact,
    LiteExact,
}

impl CybomanVariant {
    pub const ALL: [Self; 2] = [Self::Exact, Self::LiteExact];

    pub const fn index(self) -> usize {
        match self {
            Self::Exact => 0,
            Self::LiteExact => 1,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Exact => "Cyboman Exact",
            Self::LiteExact => "Cyboman Lite Exact",
        }
    }

    pub const fn filename(self) -> &'static str {
        match self {
            Self::Exact => "amd_fidelityfx_upscaler_cyboman_exact.dll",
            Self::LiteExact => "amd_fidelityfx_upscaler_cyboman_lite_exact.dll",
        }
    }
}

static API: [OnceLock<Api>; 2] = [const { OnceLock::new() }; 2];
static CYBOMAN_APIS: [OnceLock<Result<Api, String>>; 2] = [const { OnceLock::new() }; 2];

/// The runtime, once [`prepare`] loaded it.
pub fn api(library: Library) -> Option<&'static Api> {
    API[library.index()].get()
}

/// The optional Cyboman FSR 4 upscaler runtime for `variant`, once [`prepare`] probed it.
pub fn cyboman_api(variant: CybomanVariant) -> Result<&'static Api, &'static str> {
    CYBOMAN_APIS[variant.index()]
        .get()
        .ok_or("Cyboman FSR 4 not readied")?
        .as_ref()
        .map_err(String::as_str)
}

/// A [`BackendDx12`] for the host device; `None` before the device is made.
pub fn backend() -> Option<BackendDx12> {
    let host = crate::host::host()?;
    Some(BackendDx12 { header: Header::new(CREATE_BACKEND_DX12), device: host.device.as_raw() })
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the FidelityFX library has no {}", name.to_string_lossy())),
    }
}

/// Whether the host D3D12 device has already been removed (`01-vodka` `a99e7d9`).
pub fn device_removed() -> bool {
    crate::host::host().is_some_and(|h| {
        // SAFETY: plain status query on the live host device.
        unsafe { h.device.GetDeviceRemovedReason() }.is_err()
    })
}

/// The versions `api` offers on the host device for an effect,
/// newest first as the runtime lists them: (id, name).
pub fn versions_with(api: &Api, create_desc_type: u64) -> Vec<(u64, String)> {
    let Some(host) = crate::host::host() else { return Vec::new() };
    // Discovery enters the provider twice; device loss can occur before or between queries.
    if device_removed() {
        return Vec::new();
    }
    let mut count = 0u64;
    let mut q = GetVersions {
        header: Header::new(QUERY_GET_VERSIONS),
        create_desc_type,
        device: host.device.as_raw(),
        count: &mut count,
        ids: std::ptr::null_mut(),
        names: std::ptr::null_mut(),
    };
    // SAFETY: the runtime's query with no context; it writes the count.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut q.header) } != OK || count == 0 || device_removed() {
        return Vec::new();
    }
    let mut ids = vec![0u64; count as usize];
    let mut names = vec![std::ptr::null::<u8>(); count as usize];
    q.ids = ids.as_mut_ptr();
    q.names = names.as_mut_ptr();
    // SAFETY: arrays of `count` entries, as the first call said.
    if unsafe { (api.query)(std::ptr::null_mut(), &mut q.header) } != OK {
        return Vec::new();
    }
    ids.iter()
        .zip(&names)
        .take(count as usize)
        .map(|(&id, &name)| {
            let text = if name.is_null() {
                String::from("?")
            } else {
                // SAFETY: a terminated string the runtime keeps.
                unsafe { std::ffi::CStr::from_ptr(name.cast()) }.to_string_lossy().into_owned()
            };
            (id, text)
        })
        .collect()
}

/// The versions the runtime offers on the host device for an effect,
/// newest first as the runtime lists them: (id, name).
pub fn versions(library: Library, create_desc_type: u64) -> Vec<(u64, String)> {
    let Some(api) = api(library) else { return Vec::new() };
    versions_with(api, create_desc_type)
}

/// The version a made context runs, as `api` names it.
pub fn provider_with(api: &Api, context: &mut Context) -> Option<String> {
    let mut q = ProviderVersion { header: Header::new(QUERY_GET_PROVIDER_VERSION), id: 0, name: std::ptr::null() };
    // SAFETY: a context the runtime made; it writes the name's pointer.
    if unsafe { (api.query)(context, &mut q.header) } != OK || q.name.is_null() {
        return None;
    }
    // SAFETY: a terminated string the runtime keeps.
    Some(unsafe { std::ffi::CStr::from_ptr(q.name.cast()) }.to_string_lossy().into_owned())
}

/// The version a made context runs, as the runtime names it.
pub fn provider(library: Library, context: &mut Context) -> Option<String> {
    provider_with(api(library)?, context)
}

/// Bounded distinct-ID provider creation order: `pinned` first (if any), then
/// the runtime's default (`None`, no override), then every remaining offered
/// provider ID once in the order listed (`02-larpcity 3e602471`).
pub(crate) fn provider_fallback_order(pinned: Option<u64>, offered: &[(u64, String)]) -> Vec<Option<u64>> {
    let mut order = Vec::with_capacity(offered.len().saturating_add(2));
    if let Some(id) = pinned {
        order.push(Some(id));
    }
    order.push(None);
    for &(id, _) in offered {
        if !order.contains(&Some(id)) {
            order.push(Some(id));
        }
    }
    order
}

/// Attempts context creation across [`provider_fallback_order`] on AMD's
/// runtime until one succeeds (DittoSR is tried once with `None`).
pub(crate) fn create_context_with_fallback<T, F>(
    label: &str,
    env_var: &str,
    library: Library,
    pinned: Option<&(u64, String)>,
    offered: &[(u64, String)],
    mut try_create: F,
) -> Result<T, String>
where
    F: FnMut(Option<u64>) -> Result<T, String>,
{
    if library != Library::Amd {
        return try_create(None);
    }
    let name = |attempt: Option<u64>| {
        attempt.map_or("the runtime's default", |id| {
            offered
                .iter()
                .chain(pinned)
                .find(|(offered_id, _)| *offered_id == id)
                .map_or("?", |(_, name)| name.as_str())
        })
    };
    let order = provider_fallback_order(pinned.map(|(id, _)| *id), offered);
    let mut why = String::new();
    for (i, &attempt) in order.iter().enumerate() {
        match try_create(attempt) {
            Ok(context) => {
                if i > 0 {
                    tracing::info!(provider = name(attempt), "{label}: fallback provider succeeded");
                }
                return Ok(context);
            }
            Err(err) => {
                if let Some(&next) = order.get(i + 1) {
                    tracing::warn!(
                        provider = name(attempt),
                        pinned_by = pinned.filter(|(id, _)| attempt == Some(*id)).map(|_| env_var),
                        next = name(next),
                        %err,
                        "{label}: a provider failed context creation; trying the next one"
                    );
                }
                why = err;
            }
        }
    }
    Err(why)
}

/// Loads a runtime once the host device is made: AMD's from
/// `LARP_FSR_PATH`, DittoSR's from `LARP_DITTOSR_PATH` (else `dittosr\`
/// beside `larp.exe`). Ok: the line to print, with the versions offered on
/// this device; Err: why it is not there. Calling again returns the first
/// answer.
pub fn prepare(library: Library) -> Result<String, String> {
    static ANSWER: [OnceLock<Result<String, String>>; 2] = [const { OnceLock::new() }; 2];
    ANSWER[library.index()].get_or_init(|| load(library)).clone()
}

/// Opt-in FSR 4 INT8 model loader (`LARP_FSR4_INT8=1` or F10 `fsr4_int8 = on`,
/// off by default; Darner a7ad1ec). Never downloads or ships a DLL; stages a
/// player-supplied `amd_fidelityfx_upscaler_dx12.dll` from `LARP_FSR4_INT8_PATH`
/// or `<exe_dir>/fsr4-int8/` alongside AMD's stock FidelityFX loader.
static FSR4_INT8_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_fsr4_int8(on: bool) {
    FSR4_INT8_ASKED.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn fsr4_int8_enabled() -> bool {
    if FSR4_INT8_ASKED.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    std::env::var("LARP_FSR4_INT8")
        .or_else(|_| std::env::var("DARNER_FSR4_INT8"))
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn stage_fsr4_int8(amd_folder: &str) -> Option<String> {
    use std::path::{Path, PathBuf};
    const UPSCALER_DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";
    let amd = Path::new(amd_folder);
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(custom) = std::env::var("LARP_FSR4_INT8_PATH") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            candidates.push(if p.is_file() { p } else { p.join(UPSCALER_DLL) });
        }
    }
    if let Some(dir) = &exe_dir {
        candidates.push(dir.join("fsr4-int8").join(UPSCALER_DLL));
    }
    let Some(theirs) = candidates.into_iter().find(|p| p.is_file()) else {
        tracing::warn!(
            "FSR 4 INT8 enabled (LARP_FSR4_INT8=1), but {UPSCALER_DLL} was not found in LARP_FSR4_INT8_PATH or <exe_dir>\\fsr4-int8\\; falling back to stock FSR"
        );
        return None;
    };
    let stage_root = std::env::var("LARP_CACHE_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .or(exe_dir)?;
    let made = stage_root.join("amd-fidelityfx-int8");
    let fill = || -> std::io::Result<()> {
        std::fs::create_dir_all(&made)?;
        for entry in std::fs::read_dir(amd)? {
            let entry = entry?;
            let name = entry.file_name();
            if !entry.file_type()?.is_file() || name.to_string_lossy().eq_ignore_ascii_case(UPSCALER_DLL) {
                continue;
            }
            let to = made.join(&name);
            if std::fs::metadata(&to).map(|m| m.len()).ok() != Some(entry.metadata()?.len()) {
                std::fs::copy(entry.path(), &to)?;
            }
        }
        let to = made.join(UPSCALER_DLL);
        if std::fs::metadata(&to).map(|m| m.len()).ok() != std::fs::metadata(&theirs).map(|m| m.len()).ok() {
            std::fs::copy(&theirs, &to)?;
        }
        Ok(())
    };
    match fill() {
        Ok(()) => {
            tracing::info!(
                upscaler = %theirs.display(),
                staged = %made.display(),
                "FSR 4 INT8 model staged (LARP_FSR4_INT8=1)"
            );
            Some(made.join("amd_fidelityfx_loader_dx12.dll").display().to_string())
        }
        Err(e) => {
            tracing::warn!(error = %e, staged = %made.display(), "FSR 4 INT8 staging failed; falling back to stock FSR");
            None
        }
    }
}

fn default_fsr_folder() -> Option<String> {
    let exe = std::env::current_exe().ok()?;
    let at = exe.parent()?;
    [Some(at), at.parent().and_then(std::path::Path::parent)]
        .into_iter()
        .flatten()
        .map(|d| d.join("fsr"))
        .find(|d| d.join("amd_fidelityfx_loader_dx12.dll").is_file())
        .map(|d| d.to_string_lossy().into_owned())
}

/// Returns the configured/auto-discovered folder for `library` if its loader DLL is present.
pub(crate) fn folder_for(library: Library) -> Option<String> {
    let named = |var: &str| std::env::var(var).ok().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty());
    match library {
        Library::Amd => named("LARP_FSR_PATH").or_else(default_fsr_folder),
        Library::Ditto => named("LARP_DITTOSR_PATH").or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let beside = exe.parent()?.join("dittosr");
            beside.join("amd_fidelityfx_dx12.dll").is_file().then(|| beside.display().to_string())
        }),
    }
}

pub(crate) fn fsr_upscaler_files_present() -> bool {
    let Some(dir) = folder_for(Library::Amd) else {
        return false;
    };
    let root = std::path::Path::new(&dir);
    root.join("amd_fidelityfx_loader_dx12.dll").is_file()
        && root.join("amd_fidelityfx_upscaler_dx12.dll").is_file()
}

pub(crate) fn fsr_fg_files_present() -> bool {
    let Some(dir) = folder_for(Library::Amd) else {
        return false;
    };
    let root = std::path::Path::new(&dir);
    root.join("amd_fidelityfx_loader_dx12.dll").is_file()
        && root.join("amd_fidelityfx_framegeneration_dx12.dll").is_file()
}

pub(crate) fn ditto_files_present() -> bool {
    let Some(dir) = folder_for(Library::Ditto) else {
        return false;
    };
    std::path::Path::new(&dir).join("amd_fidelityfx_dx12.dll").is_file()
}

/// The DLL to load for `library`, or why there is none to look for.
fn library_path(library: Library) -> Result<String, String> {
    let named = |var: &str| std::env::var(var).ok().map(|p| p.trim().to_owned()).filter(|p| !p.is_empty());
    match library {
        Library::Amd => {
            let folder = named("LARP_FSR_PATH")
                .or_else(default_fsr_folder)
                .ok_or("LARP_FSR_PATH unset and no fsr\\amd_fidelityfx_loader_dx12.dll found beside the executable")?;
            let trimmed = folder.trim_end_matches(['\\', '/']);
            if fsr4_int8_enabled()
                && let Some(staged) = stage_fsr4_int8(trimmed)
            {
                return Ok(staged);
            }
            Ok(format!(r"{trimmed}\amd_fidelityfx_loader_dx12.dll"))
        }
        Library::Ditto => {
            let folder = match named("LARP_DITTOSR_PATH") {
                Some(folder) => folder,
                None => {
                    let exe = std::env::current_exe().map_err(|e| format!("the executable's folder is not known ({e})"))?;
                    let beside = exe.parent().map(|d| d.join("dittosr")).ok_or("the executable has no folder")?;
                    beside.display().to_string()
                }
            };
            Ok(format!(r"{}\amd_fidelityfx_dx12.dll", folder.trim_end_matches(['\\', '/'])))
        }
    }
}

fn paths_match(requested: &std::path::Path, actual: &std::path::Path) -> bool {
    match (std::fs::canonicalize(requested), std::fs::canonicalize(actual)) {
        (Ok(a), Ok(b)) => a == b,
        _ => requested.eq_ignore_ascii_case_or_exact(actual),
    }
}

trait PathEqExt {
    fn eq_ignore_ascii_case_or_exact(&self, other: &std::path::Path) -> bool;
}

impl PathEqExt for std::path::Path {
    fn eq_ignore_ascii_case_or_exact(&self, other: &std::path::Path) -> bool {
        match (self.to_str(), other.to_str()) {
            (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
            _ => self == other,
        }
    }
}

/// Loads a FidelityFX loader or upscaler DLL and resolves its five `ffx*` exports.
/// When `verify_distinct` is set, verifies via `GetModuleFileNameW` that Windows
/// did not hand back an already-loaded stock DLL from a different directory.
fn load_api(path: &std::path::Path, verify_distinct: bool) -> Result<Api, String> {
    use std::path::PathBuf;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{
        GetModuleFileNameW, LOAD_WITH_ALTERED_SEARCH_PATH, LoadLibraryExW,
    };

    let w = wide(&path.to_string_lossy());
    // SAFETY: a terminated path. The altered search finds companion DLLs in the same folder.
    let module = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if module.is_null() {
        return Err(format!("{} could not be loaded", path.display()));
    }
    if verify_distinct {
        let mut actual_buf = vec![0u16; 1024];
        // SAFETY: `module` is a live HMODULE and `actual_buf` holds its UTF-16 length.
        let len = unsafe { GetModuleFileNameW(module, actual_buf.as_mut_ptr(), actual_buf.len() as u32) } as usize;
        if len == 0 || len >= actual_buf.len() {
            // SAFETY: undo the refcount added by `LoadLibraryExW`.
            unsafe { FreeLibrary(module) };
            return Err(format!("could not verify loaded module path for {}", path.display()));
        }
        let actual = PathBuf::from(String::from_utf16_lossy(&actual_buf[..len]));
        if !paths_match(path, &actual) {
            // SAFETY: undo the refcount added by `LoadLibraryExW`.
            unsafe { FreeLibrary(module) };
            return Err(format!(
                "{} collided with already-loaded {}; rename Cyboman's DLL to {}",
                path.display(),
                actual.display(),
                CybomanVariant::Exact.filename(),
            ));
        }
    }
    let handle = module as usize;
    let exports = (|| {
        Ok((
            export(handle, c"ffxCreateContext")?,
            export(handle, c"ffxDestroyContext")?,
            export(handle, c"ffxConfigure")?,
            export(handle, c"ffxQuery")?,
            export(handle, c"ffxDispatch")?,
        ))
    })();
    let (create, destroy, configure, query, dispatch) = match exports {
        Ok(exports) => exports,
        Err(err) => {
            // SAFETY: module was loaded above and lacked required exports.
            unsafe { FreeLibrary(module) };
            return Err(err);
        }
    };
    // SAFETY: the library's exports, of these signatures (`ffx_api.h`).
    Ok(unsafe {
        Api {
            create: std::mem::transmute::<usize, Create>(create),
            destroy: std::mem::transmute::<usize, Destroy>(destroy),
            configure: std::mem::transmute::<usize, Configure>(configure),
            query: std::mem::transmute::<usize, Query>(query),
            dispatch: std::mem::transmute::<usize, Dispatch>(dispatch),
        }
    })
}

fn cyboman_path_override() -> Option<String> {
    std::env::var("LARP_FSR_CYBOMAN_PATH")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn cyboman_candidate_with(
    fsr_folder: &std::path::Path,
    override_path: Option<&str>,
    variant: CybomanVariant,
) -> Result<std::path::PathBuf, String> {
    let base_dir = match override_path {
        Some(configured) => {
            let path = std::path::PathBuf::from(configured);
            if path.is_dir() {
                path
            } else if variant == CybomanVariant::Exact {
                return Ok(path);
            } else {
                path.parent().unwrap_or(fsr_folder).to_path_buf()
            }
        }
        None => fsr_folder.to_path_buf(),
    };
    let named = base_dir.join(variant.filename());
    if named.is_file() {
        return Ok(named);
    }
    if variant == CybomanVariant::Exact {
        for legacy in [
            base_dir.join("amd_fidelityfx_upscaler_cyboman.dll"),
            base_dir.join("cyboman").join("amd_fidelityfx_upscaler_dx12.dll"),
        ] {
            if legacy.is_file() {
                return Ok(legacy);
            }
        }
    }
    Err(format!("place {} in {}", variant.filename(), base_dir.display()))
}

fn load_cyboman(fsr_folder: &std::path::Path, variant: CybomanVariant) -> Result<Api, String> {
    let override_path = cyboman_path_override();
    let path = cyboman_candidate_with(fsr_folder, override_path.as_deref(), variant)?;
    if !path.is_file() {
        return Err(format!("no {} DLL at {}", variant.label(), path.display()));
    }
    load_api(&path, true)
}

fn load(library: Library) -> Result<String, String> {
    crate::host::host().ok_or("no host D3D12 device")?;
    let path = library_path(library)?;
    let path_ref = std::path::Path::new(&path);
    if !path_ref.is_file() {
        return Err(format!("no {path}"));
    }
    let api = load_api(path_ref, false)?;
    let _ = API[library.index()].set(api);
    let names = |api, kind| {
        let v: Vec<String> = versions_with(api, kind).into_iter().map(|(_, name)| name).collect();
        if v.is_empty() { "none".to_owned() } else { v.join(", ") }
    };
    let loaded = API[library.index()].get().expect("API just initialized");
    let upscaler = names(loaded, CREATE_UPSCALE);
    match library {
        Library::Amd => {
            let framegeneration = names(loaded, CREATE_FRAMEGENERATION);
            let denoiser = names(loaded, CREATE_DENOISER);
            let folder = folder_for(Library::Amd)
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| path_ref.parent().unwrap_or_else(|| std::path::Path::new(".")).to_path_buf());
            let mut cyboman_notes = Vec::new();
            for variant in CybomanVariant::ALL {
                match CYBOMAN_APIS[variant.index()].get_or_init(|| load_cyboman(&folder, variant)) {
                    Ok(cyboman) => {
                        cyboman_notes.push(format!("{}: {}", variant.label(), names(cyboman, CREATE_UPSCALE)));
                    }
                    Err(why) => {
                        if variant == CybomanVariant::Exact && cyboman_path_override().is_some() {
                            tracing::warn!(%why, "Cyboman FSR 4 DLL could not be loaded");
                        }
                    }
                }
            }
            let cyboman_note = if cyboman_notes.is_empty() {
                String::new()
            } else {
                format!("; Cyboman [{}]", cyboman_notes.join("; "))
            };
            Ok(format!(
                "FidelityFX loader {path}; upscaler versions {upscaler}; frame generation versions {framegeneration}; denoiser versions {denoiser}{cyboman_note}"
            ))
        }
        // (DittoSR lists no frame generation versions: its own context is
        // made where its ini has `frame_gen=1`.)
        Library::Ditto => Ok(format!("DittoSR {path}; upscaler versions {upscaler}")),
    }
}

#[cfg(test)]
mod cyboman_tests {
    use super::*;

    #[test]
    fn cyboman_variants_and_candidate_resolution() {
        assert_eq!(CybomanVariant::Exact.index(), 0);
        assert_eq!(CybomanVariant::LiteExact.index(), 1);
        let dir = std::env::temp_dir().join(format!("larp-ffx-cyboman-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(cyboman_candidate_with(&dir, None, CybomanVariant::Exact).is_err());
        let lite = dir.join(CybomanVariant::LiteExact.filename());
        std::fs::write(&lite, b"stub").unwrap();
        assert_eq!(cyboman_candidate_with(&dir, None, CybomanVariant::LiteExact).unwrap(), lite);
        let explicit = dir.join("custom_exact.dll");
        assert_eq!(
            cyboman_candidate_with(&dir, Some(&explicit.to_string_lossy()), CybomanVariant::Exact).unwrap(),
            explicit
        );
        assert_eq!(
            cyboman_candidate_with(&dir, Some(&explicit.to_string_lossy()), CybomanVariant::LiteExact).unwrap(),
            lite
        );
        assert!(!paths_match(&dir.join("a\\x.dll"), &dir.join("b\\x.dll")));
        assert!(paths_match(&dir.join("a\\X.DLL"), &dir.join("a\\x.dll")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod format_and_fallback_tests {
    use super::{
        Library, Slot, create_context_with_fallback, legacy_state, provider_fallback_order, resolve_typeless_format,
        resource_usage, sanitize_pre_exposure, surface_format, texture_legacy_state,
    };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_NONE,
    };
    use windows::Win32::Graphics::Dxgi::Common::*;

    #[test]
    fn typeless_depth_usage_and_slot_resolution() {
        let ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        const DEPTH_TARGET: u32 = 1 << 2;
        const STENCIL_TARGET: u32 = 1 << 5;
        const UAV: u32 = 1 << 1;
        assert_eq!(resource_usage(DXGI_FORMAT_R32_TYPELESS, ds), DEPTH_TARGET);
        assert_eq!(resource_usage(DXGI_FORMAT_R16_TYPELESS, ds), DEPTH_TARGET);
        assert_eq!(resource_usage(DXGI_FORMAT_R24G8_TYPELESS, ds), DEPTH_TARGET | STENCIL_TARGET);
        assert_eq!(resource_usage(DXGI_FORMAT_R32G8X24_TYPELESS, ds), DEPTH_TARGET | STENCIL_TARGET);
        assert_eq!(resource_usage(DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_NONE), 0);
        assert_eq!(resource_usage(DXGI_FORMAT_R16G16B16A16_FLOAT, uav), UAV);
        // Missing formats added for 3e602471.
        assert_eq!(surface_format(DXGI_FORMAT_R32G32B32_FLOAT), 5);
        assert_eq!(surface_format(DXGI_FORMAT_R16G16_SINT), 20);
        // Depth slot refuses stencil-only views (R8_UINT = 7) and resolves depth planes.
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R32G8X24_TYPELESS, 7, Slot::Depth), 28);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R24G8_TYPELESS, 7, Slot::Depth), 8);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R32_TYPELESS, 0, Slot::Depth), 28);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R16_TYPELESS, 0, Slot::Depth), 23);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R16_TYPELESS, 21, Slot::Depth), 21);
        // Color slot retains stencil view if title asked for it; MV defaults to float.
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R24G8_TYPELESS, 7, Slot::Color), 7);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R16G16_TYPELESS, 0, Slot::MotionVectors), 18);
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R16G16_TYPELESS, 20, Slot::MotionVectors), 20);
        // Typed host format is preserved regardless of title hint.
        assert_eq!(resolve_typeless_format(DXGI_FORMAT_R16G16B16A16_FLOAT, 29, Slot::Color), 4);
    }

    #[test]
    fn texture_legacy_state_rejects_invalid_and_mixed_writes() {
        assert_eq!(texture_legacy_state(0), None);
        assert_eq!(texture_legacy_state(1 << 6), None);
        assert_eq!(texture_legacy_state((1 << 1) | (1 << 2)), None);
        assert_eq!(texture_legacy_state(1 << 0), Some(0));
        assert_eq!(texture_legacy_state(1 << 1), Some(0x8));
        assert_eq!(texture_legacy_state((1 << 2) | (1 << 3)), Some(legacy_state((1 << 2) | (1 << 3))));
    }

    #[test]
    fn sanitize_pre_exposure_and_provider_fallback_order() {
        assert_eq!(sanitize_pre_exposure(0.5), (0.5, false));
        assert_eq!(sanitize_pre_exposure(0.0), (1.0, false));
        assert_eq!(sanitize_pre_exposure(-1.0), (1.0, true));
        assert_eq!(sanitize_pre_exposure(f32::NAN), (1.0, true));
        assert_eq!(sanitize_pre_exposure(f32::INFINITY), (1.0, true));
        let offered = vec![
            (10, "4.0.0".to_owned()),
            (20, "3.1.6".to_owned()),
            (10, "4.0.0-dup".to_owned()),
        ];
        assert_eq!(provider_fallback_order(Some(20), &offered), vec![Some(20), None, Some(10)]);
        let mut tried = Vec::new();
        let res = create_context_with_fallback("FSR", "LARP_FSR_VERSION", Library::Amd, Some(&(20, "3.1.6".to_owned())), &offered, |id| {
            tried.push(id);
            if id == Some(10) { Ok(42u32) } else { Err("no".to_owned()) }
        });
        assert_eq!(res, Ok(42));
        assert_eq!(tried, vec![Some(20), None, Some(10)]);
        // DittoSR tries only None once.
        let mut ditto = Vec::new();
        let dres: Result<u32, _> = create_context_with_fallback("DittoSR", "LARP_FSR_VERSION", Library::Ditto, None, &offered, |id| {
            ditto.push(id);
            Err("no".to_owned())
        });
        assert!(dres.is_err());
        assert_eq!(ditto, vec![None]);
    }
}
