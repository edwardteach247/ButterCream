//! Opacity micromaps (OMM; DXR 1.2, `D3D12_RAYTRACING_TIER_1_2`): the device
//! side, bake shader, and GPU bake pass for hardware alpha-tested traversal,
//! ported from clancy-larp 1.8.3 (`rt_hw.rs`, `rt_omm_bake.rs`, `emit/omm.rs`,
//! `emit/omm_bake.rs`).
//!
//! An OMM gives each of a triangle's 4^level micro-triangles an opacity state,
//! so that the card's traversal skips the transparent parts of an alpha-tested
//! triangle (leaves, fences) and accepts the opaque ones by itself. In the
//! 4-state format a micro-triangle whose state is not known for sure still
//! reaches the shader's own alpha test, so the picture is the same as without.
//!
//! Sources (public only): `d3d12.idl`/`d3d12.h` of the Microsoft.Direct3D.D3D12
//! 1.620 package, and the DirectX Raytracing spec (`d3d/Raytracing.md`,
//! "Opacity micromaps").

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4};
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::Interface;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_OC1_MAX_SUBDIVISION_LEVEL`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const MAX_LEVEL: u32 = 12;
/// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_BYTE_ALIGNMENT`: the array's
/// destination and its input buffer.
pub(crate) const ARRAY_ALIGNMENT: u64 = 128;
/// `D3D12_RAYTRACING_OPACITY_MICROMAP_DESCS_BYTE_ALIGNMENT`.
#[allow(dead_code)]
pub(crate) const DESCS_ALIGNMENT: u64 = 4;

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_STATE`.
#[allow(dead_code)]
pub(crate) mod state {
    pub(crate) const TRANSPARENT: u8 = 0;
    pub(crate) const OPAQUE: u8 = 1;
    pub(crate) const UNKNOWN_TRANSPARENT: u8 = 2;
    pub(crate) const UNKNOWN_OPAQUE: u8 = 3;
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_SPECIAL_INDEX`: an index-buffer entry
/// that stands for a whole triangle of one state.
#[allow(dead_code)]
pub(crate) mod special {
    pub(crate) const FULLY_TRANSPARENT: i32 = -1;
    pub(crate) const FULLY_OPAQUE: i32 = -2;
    pub(crate) const FULLY_UNKNOWN_TRANSPARENT: i32 = -3;
    pub(crate) const FULLY_UNKNOWN_OPAQUE: i32 = -4;
}

/// `D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub(crate) enum Format {
    /// `OC1_2_STATE`: one bit a micro-triangle, transparent or opaque.
    TwoState = 1,
    /// `OC1_4_STATE`: two bits, with the two unknown states (the shader's
    /// own alpha test decides those: what keeps the picture the same).
    FourState = 2,
}

/// The `d3d12.h` (Agility 1.620) values this feature uses that the
/// `windows` crate does not define.
#[allow(dead_code)]
pub(crate) mod d3d12 {
    /// `D3D12_RAYTRACING_TIER_1_2`.
    pub(crate) const RAYTRACING_TIER_1_2: i32 = 12;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY`.
    pub(crate) const TYPE_OPACITY_MICROMAP_ARRAY: i32 = 2;
    /// `D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES`.
    pub(crate) const GEOMETRY_TYPE_OMM_TRIANGLES: i32 = 2;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_OMM_UPDATE`.
    pub(crate) const BUILD_FLAG_ALLOW_OMM_UPDATE: i32 = 0x40;
    /// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DISABLE_OMMS`.
    pub(crate) const BUILD_FLAG_ALLOW_DISABLE_OMMS: i32 = 0x80;
    /// `D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OMM_2_STATE`.
    pub(crate) const INSTANCE_FLAG_FORCE_OMM_2_STATE: u32 = 0x10;
    /// `D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS`.
    pub(crate) const INSTANCE_FLAG_DISABLE_OMMS: u32 = 0x20;
    /// `D3D12_RAY_FLAG_FORCE_OMM_2_STATE`.
    pub(crate) const RAY_FLAG_FORCE_OMM_2_STATE: u32 = 0x400;
    /// `D3D12_PIPELINE_STATE_FLAG_RAYQUERY_ALLOW_OPACITY_MICROMAPS_ON_PRE_SM69_SHADERS`:
    /// a compute or graphics pipeline whose shaders are below SM 6.9 (ours
    /// are 6.6) lets their `RayQuery` objects see OMMs, as if each had
    /// `RAYQUERY_FLAG_ALLOW_OPACITY_MICROMAPS`. Without it, a query that
    /// meets an OMM is undefined.
    pub(crate) const PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69: i32 = 0x80;
    /// `D3D12_RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS` (Agility 1.620 / DXR 1.2):
    /// required on `D3D12_RAYTRACING_PIPELINE_CONFIG1::Flags` for DXR state objects
    /// that may traverse BLAS geometries linked with opacity micromaps. Never set on
    /// devices below `RAYTRACING_TIER_1_2` (they fail `CreateStateObject`).
    pub(crate) const RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS: i32 = 0x400;

    /// `D3D12_RAYTRACING_OPACITY_MICROMAP_DESC` (`UINT ByteOffset;
    /// UINT SubdivisionLevel : 16; D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT
    /// Format : 16;`: the two bit fields share one 32-bit unit, level low).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct OmmDesc {
        pub(crate) byte_offset: u32,
        pub(crate) level: u16,
        pub(crate) format: u16,
    }

    /// `D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct HistogramEntry {
        pub(crate) count: u32,
        pub(crate) level: u32,
        pub(crate) format: u32,
    }

    /// `D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC`: what an OMM array
    /// build's inputs point at (`pOpacityMicromapArrayDesc`, in the union
    /// where a BLAS build has `pGeometryDescs`).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct ArrayDesc {
        pub(crate) histogram_entries: u32,
        pub(crate) histogram: *const HistogramEntry,
        /// 128-byte aligned, `NON_PIXEL_SHADER_RESOURCE`.
        pub(crate) input: u64,
        /// One [`OmmDesc`] each; 4-byte aligned address and stride.
        pub(crate) per_omm: u64,
        pub(crate) per_omm_stride: u64,
    }

    /// `D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub(crate) struct Linkage {
        /// One index a triangle (or a special index); 0 is 1:1.
        pub(crate) index_buffer: u64,
        pub(crate) index_stride: u64,
        /// `DXGI_FORMAT`: R32_UINT, R16_UINT, R8_UINT or UNKNOWN.
        pub(crate) index_format: i32,
        pub(crate) base_location: u32,
        /// The built array (`RAYTRACING_ACCELERATION_STRUCTURE` state); read
        /// during traversal, so it must stay alive with the BLAS.
        pub(crate) array: u64,
    }

    /// `D3D12_RAYTRACING_GEOMETRY_OMM_TRIANGLES_DESC`: two pointers, in the
    /// geometry description's union where `Triangles` is.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct OmmTriangles {
        /// A `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC`.
        pub(crate) triangles: *const core::ffi::c_void,
        pub(crate) linkage: *const Linkage,
    }
}

fn env_var(larp_name: &str, clancy_name: &str) -> Option<String> {
    std::env::var(larp_name).ok().or_else(|| std::env::var(clancy_name).ok())
}

fn env_os(larp_name: &str, clancy_name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(larp_name).or_else(|| std::env::var_os(clancy_name))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OmmMode {
    Off,
    Bake,
    Experimental,
}

fn parse_omm_mode(raw: Option<&str>) -> OmmMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("experimental") => OmmMode::Experimental,
        Some("0" | "off" | "false" | "no") => OmmMode::Off,
        _ => OmmMode::Bake,
    }
}

fn parse_omm_explicitly_asked(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes" | "bake" | "experimental")
    )
}

fn omm_mode() -> OmmMode {
    static MODE: OnceLock<OmmMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_omm_mode(env_var("LARP_RT_OMM", "CLANCY_RT_OMM").as_deref()))
}

fn omm_explicitly_asked() -> bool {
    parse_omm_explicitly_asked(env_var("LARP_RT_OMM", "CLANCY_RT_OMM").as_deref())
}

/// Bytes of one OMM's states.
pub(crate) fn omm_bytes(level: u32, format: Format) -> usize {
    ((1usize << (2 * level)) * format as usize).div_ceil(8)
}

/// Whether opacity micromaps are on by default on the card `vendor`:`device`
/// (PCI ids): not on NVIDIA's before the GeForce RTX 40 (Ada's ids start at
/// 0x2600): the RTX 30 reports tier 1.2 with a recent driver but has no
/// micromap hardware, and with them on its GPU time grew.
pub(crate) fn on_by_default(vendor: u32, device: u32) -> bool {
    !(vendor == 0x10de && device < 0x2600)
}

/// Whether a device of ray tracing tier `tier` on card `ids` takes micromaps.
fn device_takes(tier: Option<i32>, ids: Option<(u32, u32)>) -> bool {
    tier.is_some_and(|t| t >= d3d12::RAYTRACING_TIER_1_2) && ids.is_none_or(|(vendor, device)| on_by_default(vendor, device))
}

/// Pure policy check for [`note_device`]: combines `hostcaps::Caps::rt_tier`
/// (`D3D12_RAYTRACING_TIER_1_2 == 12`), adapter PCI ids, `LARP_RT_OMM` mode,
/// and whether the user explicitly opted in (allowing `tier >= 12` override on
/// pre-Ada NVIDIA).
fn device_ok_for(tier: Option<i32>, ids: Option<(u32, u32)>, mode: OmmMode, asked: bool) -> bool {
    let tier_ok = tier.is_some_and(|t| t >= d3d12::RAYTRACING_TIER_1_2);
    mode != OmmMode::Off && (device_takes(tier, ids) || (tier_ok && asked))
}

/// Pure policy check for Tier-0 `100%-opaque` -> `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE`
/// promotion (0 B OMM VRAM). Decoupled from Ada+ 4-state `device_ok()` / `omm_enabled`:
/// works on DXR 1.1+ GPUs (Ampere, Ada, Blackwell, RDNA 2+) whenever `LARP_OMM_TIER0_OPAQUE`
/// (or legacy `LARP_RT_OMM_TIER0`) and global `LARP_RT_OMM` are not disabled.
fn tier0_allowed_for(tier: Option<i32>, mode: OmmMode, tier0_env_on: bool) -> bool {
    tier0_env_on && mode != OmmMode::Off && tier.is_some_and(|t| t >= D3D12_RAYTRACING_TIER_1_1.0)
}

fn tier0_env_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = env_var("LARP_OMM_TIER0_OPAQUE", "LARP_RT_OMM_TIER0")
            .or_else(|| std::env::var("CLANCY_RT_OMM_TIER0").ok());
        !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Whether the host device takes micromaps ([`note_device`]).
static DEVICE_OK: AtomicBool = AtomicBool::new(false);
/// Whether Tier-0 `100%-opaque` -> `FLAG_OPAQUE` promotion is allowed on this device
/// (DXR 1.1+ including Ampere RTX 30 when hardware OMM is disabled).
static TIER0_OK: AtomicBool = AtomicBool::new(false);
/// Single-atomic-load mirror of `DEVICE_OK && !PIPELINES_REFUSED` for zero-cost
/// draw-time capture gating (`is_capture_active`).
static CAPTURE_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Whether every ray-query pipeline is made with
/// [`d3d12::PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69`] ([`set_pipelines_allow`]).
static PIPELINES_ALLOW: AtomicBool = AtomicBool::new(false);
/// Whether D3D12 refused that flag on a ray-query pipeline (old or missing
/// Agility SDK). Once refused, no BLAS may be built with micromaps linked: an
/// OMM that a pipeline without the flag meets is undefined. Unlike
/// [`PIPELINES_ALLOW`], linkage does not wait for the first flagged pipeline:
/// bottom-level BLASes are usually (re)built before any ray-query pipeline is
/// made, and a BLAS built without OMMs would never get them.
static PIPELINES_REFUSED: AtomicBool = AtomicBool::new(false);
/// Total OMM arrays linked onto BLAS geometries since process start.
static LINKED: AtomicU64 = AtomicU64::new(0);

/// Records one linked OMM array.
pub(crate) fn note_linked() {
    LINKED.fetch_add(1, Ordering::Relaxed);
}

/// How many OMM arrays have been baked and linked.
pub(crate) fn linked() -> u64 {
    LINKED.load(Ordering::Relaxed)
}

/// The PCI ids of `device`'s adapter.
fn adapter_ids(device: &ID3D12Device) -> Option<(u32, u32)> {
    // SAFETY: plain queries of the device's adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter1 = factory.EnumAdapterByLuid(device.GetAdapterLuid()).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        Some((desc.VendorId, desc.DeviceId))
    }
}

/// Returns whether the device supports DXR 1.2 (`D3D12_RAYTRACING_TIER_1_2`).
pub(crate) fn tier_1_2_supported(device: &ID3D12Device) -> bool {
    static ON: OnceLock<(usize, bool)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let &(saved, ok) = ON.get_or_init(|| {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: OPTIONS5 writes the structure it is given.
        let res = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32)
        };
        (raw, res.is_ok() && o5.RaytracingTier.0 >= d3d12::RAYTRACING_TIER_1_2)
    });
    if saved == raw {
        ok
    } else {
        let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: OPTIONS5 writes the structure it is given.
        let res = unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut o5).cast(), size_of_val(&o5) as u32)
        };
        res.is_ok() && o5.RaytracingTier.0 >= d3d12::RAYTRACING_TIER_1_2
    }
}

/// Told by the host when its device is made, with its ray tracing tier
/// (`crate::hostcaps::of(device).rt_tier`, where `12` is `D3D12_RAYTRACING_TIER_1_2`):
/// whether micromaps can be used there, said once.
pub(crate) fn note_device(device: &ID3D12Device, tier: Option<i32>) {
    static SAID: OnceLock<()> = OnceLock::new();
    let ids = adapter_ids(device);
    let mode = omm_mode();
    let asked = omm_explicitly_asked();
    let disabled = mode == OmmMode::Off;
    let ok = device_ok_for(tier, ids, mode, asked);
    let tier0_ok = tier0_allowed_for(tier, mode, tier0_env_enabled());
    DEVICE_OK.store(ok, Ordering::Relaxed);
    TIER0_OK.store(tier0_ok, Ordering::Relaxed);
    CAPTURE_ACTIVE.store(ok && !PIPELINES_REFUSED.load(Ordering::Relaxed), Ordering::Relaxed);
    SAID.get_or_init(|| {
        let card = ids.map(|(v, d)| format!("{v:04x}:{d:04x}")).unwrap_or_default();
        if disabled {
            tracing::info!(card, tier0_opaque = tier0_ok, "opacity micromaps: off (LARP_RT_OMM=0)");
            return;
        }
        match tier {
            Some(t) if t >= d3d12::RAYTRACING_TIER_1_2 && !ok => tracing::info!(
                card,
                tier0_opaque = tier0_ok,
                "opacity micromaps: 4-state hardware OMM off by default on this card (NVIDIA before GeForce RTX 40); Tier-0 FLAG_OPAQUE active on DXR 1.1+ (LARP_OMM_TIER0_OPAQUE=0 disables); LARP_RT_OMM=1 enables 4-state OMM"
            ),
            Some(t) if t >= d3d12::RAYTRACING_TIER_1_2 => tracing::info!(
                card,
                tier0_opaque = tier0_ok,
                "opacity micromaps: the device takes them (ray tracing tier 1.2); none are linked until ray-query \
                 pipelines carry the pre-SM 6.9 micromap flag"
            ),
            Some(t) if t >= D3D12_RAYTRACING_TIER_1_1.0 => tracing::info!(
                card,
                tier0_opaque = tier0_ok,
                "opacity micromaps: ray tracing tier 1.1 (4-state OMM off; Tier-0 FLAG_OPAQUE decoupled and governed by LARP_OMM_TIER0_OPAQUE)"
            ),
            _ => tracing::debug!(card, tier0_opaque = tier0_ok, "opacity micromaps: ray tracing tier below 1.1, off"),
        }
    });
}

/// Whether the host device takes micromaps (tier 1.2, and a card they are on
/// by default on or explicitly enabled via `LARP_RT_OMM=1`).
#[inline]
pub(crate) fn device_ok() -> bool {
    DEVICE_OK.load(Ordering::Relaxed)
}

/// Whether runtime OMM baking is enabled (`LARP_RT_OMM` not `0|off` on a supported device).
/// Checks `device_ok()` first so unsupported cards (e.g. Ampere) pay a single relaxed atomic load.
#[inline]
pub(crate) fn bake_enabled() -> bool {
    device_ok() && omm_mode() != OmmMode::Off
}

/// Whether Tier-0 `100%-opaque` -> `FLAG_OPAQUE` promotion is enabled on this device
/// (DXR 1.1+ including Ampere RTX 30, with 0 B OMM VRAM).
#[inline]
pub(crate) fn tier0_enabled() -> bool {
    TIER0_OK.load(Ordering::Relaxed)
}

/// Whether ray-query compute pipelines should request `PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69` (`0x80`).
pub(crate) fn pipelines_want_flag() -> bool {
    bake_enabled()
}

/// Returns `PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69` (`0x80`) when OMMs are
/// active on this device and the runtime has not refused the flag, else `0`.
/// Cross-lane hook for `pipeline/host.rs` compute PSO creation (0% shader cache bump).
pub(crate) fn pipeline_flag() -> i32 {
    if pipelines_want_flag() && !PIPELINES_REFUSED.load(Ordering::Relaxed) {
        d3d12::PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69
    } else {
        0
    }
}

/// Single-atomic-load fast-path gate for draw-time OMM capture (`draw.rs`) and
/// DXR 1.2 `ALLOW_OPACITY_MICROMAPS` state-object gating (`shader_replace.rs`).
/// `false` on devices below DXR 1.2, pre-Ada NVIDIA (unless `LARP_RT_OMM=1`),
/// when `LARP_RT_OMM=0|off`, or after D3D12 refuses the `0x80` pre-SM 6.9 flag,
/// so unsupported hardware pays one predicted-not-taken branch and zero calls,
/// allocations, or locks per draw.
#[inline(always)]
pub(crate) fn is_capture_active() -> bool {
    CAPTURE_ACTIVE.load(Ordering::Relaxed)
}

/// Runs `f` only when [`is_capture_active`] is true (single `Relaxed` atomic
/// branch out when inactive — zero calls, allocations, or locks on RTX 30 / AMD /
/// disabled hosts).
#[inline(always)]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn capture_if_active<F: FnOnce()>(f: F) -> bool {
    if is_capture_active() {
        f();
        true
    } else {
        false
    }
}

/// Whether draw-time alpha-source capture should run (`LARP_RT_OMM` active on a supported device).
#[inline(always)]
pub(crate) fn active() -> bool {
    is_capture_active()
}

/// Said by the pipeline side once every ray-query pipeline it makes carries
/// [`d3d12::PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69`] (and false again if the
/// runtime refused the flag and pipelines are made without it). A refusal is
/// remembered ([`PIPELINES_REFUSED`]) so BLAS linkage stops for good.
pub(crate) fn set_pipelines_allow(on: bool) {
    if !on {
        PIPELINES_REFUSED.store(true, Ordering::Relaxed);
        CAPTURE_ACTIVE.store(false, Ordering::Relaxed);
    }
    let prev = PIPELINES_ALLOW.swap(on, Ordering::Relaxed);
    if on && !prev {
        static SAID: OnceLock<()> = OnceLock::new();
        SAID.get_or_init(|| {
            tracing::info!(
                "opacity micromaps: ray-query compute pipelines carry 0x80; OMM bake and BLAS linkage active"
            );
        });
    }
}

/// Whether a BLAS may be built with micromaps linked: the device takes them
/// and D3D12 has not refused the pre-SM 6.9 micromap pipeline flag. True as
/// soon as the device takes micromaps — a BLAS is often built before the first
/// ray-query pipeline is made, and a BLAS built without OMMs would never get
/// them — and only turned off when the runtime actually refuses the flag
/// ([`set_pipelines_allow(false)`]).
#[inline]
pub(crate) fn linkable() -> bool {
    bake_enabled() && linkable_with(true, PIPELINES_REFUSED.load(Ordering::Relaxed))
}

fn linkable_with(device: bool, refused: bool) -> bool {
    device && !refused
}

/// GPU opacity-micromap (OMM) alpha-slice bake shader generator (`cs_6_6`).
pub(crate) mod bake {
    use std::sync::OnceLock;

    use super::{Format, env_var, omm_bytes};

    /// Threadgroup width of the OMM bake compute shader.
    pub(crate) const OMM_BAKE_THREADS: u32 = 64;

    /// Default subdivision level when `LARP_RT_OMM_LEVEL` is unset (2 -> 16
    /// micro-triangles/triangle, 4 bytes/tri in 2-state or 4-state).
    pub(crate) const DEFAULT_OMM_LEVEL: u32 = 2;

    /// Maximum subdivision level supported by the single-thread-per-triangle bake
    /// kernel (`level <= 6` => at most 4,096 micro-triangles per triangle).
    pub(crate) const MAX_GPU_BAKE_LEVEL: u32 = 6;

    /// Packed UV vertex input encoding for [`BakeConstants::uv_format`].
    #[repr(u32)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub(crate) enum UvFormat {
        /// Two 32-bit floats (`R32G32_FLOAT`, `R32G32B32*_FLOAT`).
        #[default]
        F32x2 = 0,
        /// Two IEEE 754 binary16 floats (`R16G16_FLOAT`, `R16G16B16A16_FLOAT`).
        F16x2 = 1,
        /// Two normalized unsigned 16-bit ints (`R16G16_UNORM`, `R16G16B16A16_UNORM`).
        U16Unorm2 = 2,
        /// Two normalized signed 16-bit ints (`R16G16_SNORM`, `R16G16B16A16_SNORM`).
        I16Snorm2 = 3,
    }

    /// Root-constant payload bound at `b0` (`register(b0, space0)`) for the bake
    /// compute dispatch. Every field is 32-bit so it binds directly via
    /// `SetComputeRoot32BitConstants`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) struct BakeConstants {
        pub(crate) tri_count: u32,
        pub(crate) vertex_count: u32,
        pub(crate) index_width: u32,
        pub(crate) index_byte_offset: u32,
        pub(crate) uv_stride: u32,
        pub(crate) uv_offset: u32,
        pub(crate) level: u32,
        pub(crate) format: u32,
        pub(crate) omm_stride_bytes: u32,
        pub(crate) cutoff: f32,
        pub(crate) alpha_channel: u32,
        pub(crate) flags: u32,
        pub(crate) uv_format: u32,
        pub(crate) uv_buf_bytes: u32,
    }

    impl BakeConstants {
        /// Number of 32-bit root constants in [`BakeConstants`].
        pub(crate) const NUM_32BIT_VALUES: u32 = (std::mem::size_of::<Self>() / 4) as u32;

        /// Builds constants for a geometry bake, clamping `level` to
        /// [`MAX_GPU_BAKE_LEVEL`].
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn new(
            tri_count: u32,
            vertex_count: u32,
            index_width: u32,
            index_byte_offset: u32,
            uv_stride: u32,
            uv_offset: u32,
            level: u32,
            format: Format,
            cutoff: f32,
        ) -> Self {
            let level = level.min(MAX_GPU_BAKE_LEVEL);
            let omm_stride_bytes = omm_bytes(level, format).next_multiple_of(4) as u32;
            Self {
                tri_count,
                vertex_count: vertex_count.max(1),
                index_width,
                index_byte_offset,
                uv_stride,
                uv_offset,
                level,
                format: format as u32,
                omm_stride_bytes,
                cutoff,
                alpha_channel: 3,
                flags: 0,
                uv_format: UvFormat::F32x2 as u32,
                uv_buf_bytes: 0,
            }
        }

        /// Reinterprets the constants as a slice of `u32` for
        /// `SetComputeRoot32BitConstants`.
        pub(crate) fn as_u32_slice(&self) -> [u32; 14] {
            [
                self.tri_count,
                self.vertex_count,
                self.index_width,
                self.index_byte_offset,
                self.uv_stride,
                self.uv_offset,
                self.level,
                self.format,
                self.omm_stride_bytes,
                self.cutoff.to_bits(),
                self.alpha_channel,
                self.flags,
                self.uv_format,
                self.uv_buf_bytes,
            ]
        }
    }

    /// Default `eval_opaque` HLSL body: samples `AlphaTex` at `uv` (mip 0) using
    /// `AlphaSamp`, selects the configured channel, and compares against `Cutoff`.
    pub(crate) const DEFAULT_ALPHA_EVAL_HLSL: &str = r#"
bool eval_opaque(float2 uv) {
    float4 texel = AlphaTex.SampleLevel(AlphaSamp, uv, 0.0f);
    float a = (AlphaChannel == 0u) ? texel.r
            : (AlphaChannel == 1u) ? texel.g
            : (AlphaChannel == 2u) ? texel.b
            : texel.a;
    bool pass = (a >= Cutoff);
    return ((Flags & 1u) != 0u) ? !pass : pass;
}
"#;

    /// `BakeConstants::flags` bit 1: RAGE `grcRtHitRecord` Class-3 transparent
    /// guard (`(flags0 & 7) == 3 && (flags1 & 0x20) == 0`). Forces
    /// `STATE_UNKNOWN_TRANSPARENT (2)` and forbids opaque promotion.
    pub(crate) const BAKE_FLAG_FORCE_UNKNOWN_TRANSPARENT: u32 = 1 << 1;
    /// `BakeConstants::flags` bit 2: RAGE `grcRtHitRecord` projected shadow-card
    /// guard (`(flags1 & 0x20) != 0 || (flags0 & 0x3DA00) != 0`). Forces
    /// `STATE_UNKNOWN_TRANSPARENT (2)` and forbids opaque baking/promotion.
    pub(crate) const BAKE_FLAG_PROJECTED_SHADOW_CARD: u32 = 1 << 2;

    /// HLSL parity guard snippet matching [`super::classify_hit_record`].
    pub(crate) const HIT_RECORD_GUARD_HLSL: &str = r#"
uint apply_hit_record_guard(uint raw_state, uint flags) {
    if ((flags & 6u) != 0u) {
        return STATE_UNKNOWN_TRANSPARENT;
    }
    return raw_state;
}
"#;

    /// Emits a guarded SM 6.6 bake shader that enforces RAGE `grcRtHitRecord`
    /// Class-3 transparent and projected shadow-card flags on the GPU (kept
    /// separate from [`emit_bake_hlsl`] so `SHIPPED_BAKE` stays byte-matched).
    pub(crate) fn emit_bake_hlsl_with_hit_guards(alpha_eval_hlsl: Option<&str>) -> String {
        let base = emit_bake_hlsl(alpha_eval_hlsl);
        let with_helper = base.replace(
            "static const int  SPECIAL_FULLY_OPAQUE      = -2;",
            &format!(
                "static const int  SPECIAL_FULLY_OPAQUE      = -2;\n{HIT_RECORD_GUARD_HLSL}"
            ),
        );
        let guarded = with_helper.replace(
            "        all_opaque = all_opaque && (s == STATE_OPAQUE);",
            "        s = apply_hit_record_guard(s, Flags);\n        all_opaque = all_opaque && (s == STATE_OPAQUE);",
        );
        guarded.replace(
            "    if (all_opaque) {",
            "    if ((Flags & 6u) != 0u) {\n        OutIndices[tri] = (int)tri;\n    } else if (all_opaque) {",
        )
    }

    /// Emits the complete SM 6.6 HLSL compute shader for the OMM alpha-slice bake
    /// pass.
    pub(crate) fn emit_bake_hlsl(alpha_eval_hlsl: Option<&str>) -> String {
        let eval_fn = alpha_eval_hlsl.unwrap_or(DEFAULT_ALPHA_EVAL_HLSL);
        format!(
            r#"// Auto-generated OMM alpha-slice bake compute shader (SM 6.6).
// Matches `clancy_shader::emit::omm::micro_triangle` and `omm::bake`.

cbuffer BakeConstants : register(b0, space0) {{
    uint  TriCount;
    uint  VertexCount;
    uint  IndexWidth;
    uint  IndexByteOffset;
    uint  UvStride;
    uint  UvOffset;
    uint  Level;
    uint  Format;           // 1 = OC1_2_STATE, 2 = OC1_4_STATE
    uint  OmmStrideBytes;   // 4-byte aligned bytes per triangle OMM
    float Cutoff;
    uint  AlphaChannel;
    uint  Flags;
    uint  UvFormat;         // 0 = F32x2, 1 = F16x2, 2 = U16Unorm2, 3 = I16Snorm2
    uint  UvBufBytes;       // Valid byte length of UvBuf from its bound base
}};

ByteAddressBuffer              IndexBuf   : register(t0, space0);
ByteAddressBuffer              UvBuf      : register(t1, space0);
Texture2D<float4>              AlphaTex   : register(t2, space0);
SamplerState                   AlphaSamp  : register(s0, space0);

RWByteAddressBuffer            OutData    : register(u0, space0);
RWStructuredBuffer<uint2>      OutDescs   : register(u1, space0);
RWStructuredBuffer<int>        OutIndices : register(u2, space0);

static const uint STATE_TRANSPARENT         = 0u;
static const uint STATE_OPAQUE              = 1u;
static const uint STATE_UNKNOWN_TRANSPARENT = 2u;
static const uint STATE_UNKNOWN_OPAQUE      = 3u;

static const int  SPECIAL_FULLY_TRANSPARENT = -1;
static const int  SPECIAL_FULLY_OPAQUE      = -2;

uint extract_even_bits(uint x) {{
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    x = (x | (x >> 8)) & 0x0000ffffu;
    return x;
}}

uint prefix_eor(uint x) {{
    x ^= x >> 1;
    x ^= x >> 2;
    x ^= x >> 4;
    x ^= x >> 8;
    return x;
}}

void index_to_dbary(uint index, out uint u, out uint v, out uint w) {{
    uint b0 = extract_even_bits(index);
    uint b1 = extract_even_bits(index >> 1);
    uint fx = prefix_eor(b0);
    uint fy = prefix_eor(b0 & ~b1);
    uint t  = fy ^ b1;
    u = (fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t);
    v = fy ^ b0;
    w = (~fx & ~t) | (b0 & ~t) | (~b0 & fx & t);
}}

void micro_triangle(uint index, uint mask, float scale, out float2 p0, out float2 p1, out float2 p2) {{
    if (mask == 0u) {{
        p0 = float2(0.0f, 0.0f);
        p1 = float2(1.0f, 0.0f);
        p2 = float2(0.0f, 1.0f);
        return;
    }}
    uint u, v, w;
    index_to_dbary(index, u, v, w);
    uint iu = u & mask;
    uint iv = v & mask;
    uint iw = w & mask;
    bool upright = (((iu & 1u) ^ (iv & 1u) ^ (iw & 1u)) != 0u);
    if (!upright) {{
        iu += 1u;
        iv += 1u;
    }}
    float d = upright ? scale : -scale;
    float fu = (float)iu * scale;
    float fv = (float)iv * scale;
    p0 = float2(fu, fv);
    p1 = float2(fu + d, fv);
    p2 = float2(fu, fv + d);
}}

uint load_vertex_index(uint elem) {{
    uint idx = elem;
    if (IndexWidth == 4u) {{
        idx = IndexBuf.Load(IndexByteOffset + elem * 4u);
    }} else if (IndexWidth == 2u) {{
        uint byte_pos = IndexByteOffset + elem * 2u;
        uint word = IndexBuf.Load(byte_pos & ~3u);
        idx = ((byte_pos & 2u) != 0u) ? (word >> 16) : (word & 0xffffu);
    }}
    return min(idx, VertexCount - 1u);
}}

float2 load_uv(uint vertex_idx) {{
    uint elem_bytes = (UvFormat == 0u) ? 8u : 4u;
    if (UvStride == 0u || UvOffset > UvBufBytes || elem_bytes > (UvBufBytes - UvOffset)) {{
        return float2(0.0f, 0.0f);
    }}
    uint max_vert = (UvBufBytes - UvOffset - elem_bytes) / UvStride;
    uint clamped_idx = min(vertex_idx, max_vert);
    uint off = clamped_idx * UvStride + UvOffset;
    uint aligned = off & ~3u;
    bool odd = (off & 2u) != 0u;
    uint read_end = aligned + elem_bytes + (odd ? 4u : 0u);
    if (read_end < aligned || read_end > UvBufBytes) {{
        return float2(0.0f, 0.0f);
    }}
    if (UvFormat == 0u) {{
        uint2 raw = UvBuf.Load2(aligned);
        if (odd) {{
            uint tail = UvBuf.Load(aligned + 8u);
            raw = uint2((raw.x >> 16) | (raw.y << 16), (raw.y >> 16) | (tail << 16));
        }}
        return asfloat(raw);
    }}
    uint w0 = UvBuf.Load(aligned);
    uint packed = odd ? ((w0 >> 16) | (UvBuf.Load(aligned + 4u) << 16)) : w0;
    uint u0 = packed & 0xffffu;
    uint u1 = packed >> 16;
    if (UvFormat == 1u) {{
        return float2(f16tof32(u0), f16tof32(u1));
    }}
    if (UvFormat == 2u) {{
        return float2(u0, u1) * (1.0f / 65535.0f);
    }}
    int s0 = ((int)(u0 << 16)) >> 16;
    int s1 = ((int)(u1 << 16)) >> 16;
    return clamp(float2(s0, s1) * (1.0f / 32767.0f), -1.0f, 1.0f);
}}

{eval_fn}

[numthreads({threads}, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint tri = dtid.x;
    if (tri >= TriCount) {{
        return;
    }}

    uint i0 = load_vertex_index(tri * 3u + 0u);
    uint i1 = load_vertex_index(tri * 3u + 1u);
    uint i2 = load_vertex_index(tri * 3u + 2u);

    float2 uv0 = load_uv(i0);
    float2 uv1 = load_uv(i1);
    float2 uv2 = load_uv(i2);
    float2 e1 = uv1 - uv0;
    float2 e2 = uv2 - uv0;

    uint  count          = 1u << (2u * Level);
    uint  mask           = (1u << Level) - 1u;
    float scale          = rcp((float)(1u << Level));
    bool  four_state     = (Format == 2u);
    uint  bits_per_state = four_state ? 2u : 1u;
    uint  base_byte      = tri * OmmStrideBytes;

    bool all_opaque = true;
    bool all_clear  = true;

    uint cur_word     = 0u;
    uint cur_word_idx = 0u;

    for (uint m = 0u; m < count; ++m) {{
        float2 b0, b1, b2;
        micro_triangle(m, mask, scale, b0, b1, b2);
        float2 bc = (b0 + b1 + b2) * (1.0f / 3.0f);

        bool oc = eval_opaque(uv0 + e1 * bc.x + e2 * bc.y);
        bool o0 = eval_opaque(uv0 + e1 * b0.x + e2 * b0.y);
        bool o1 = eval_opaque(uv0 + e1 * b1.x + e2 * b1.y);
        bool o2 = eval_opaque(uv0 + e1 * b2.x + e2 * b2.y);

        uint s;
        if (oc && o0 && o1 && o2) {{
            s = STATE_OPAQUE;
        }} else if (!oc && !o0 && !o1 && !o2) {{
            s = STATE_TRANSPARENT;
        }} else if (four_state) {{
            s = oc ? STATE_UNKNOWN_OPAQUE : STATE_UNKNOWN_TRANSPARENT;
        }} else {{
            s = oc ? STATE_OPAQUE : STATE_TRANSPARENT;
        }}

        all_opaque = all_opaque && (s == STATE_OPAQUE);
        all_clear  = all_clear  && (s == STATE_TRANSPARENT);

        uint bit_pos  = m * bits_per_state;
        uint word_idx = bit_pos >> 5;
        uint bit_off  = bit_pos & 31u;

        if (word_idx != cur_word_idx) {{
            OutData.Store(base_byte + cur_word_idx * 4u, cur_word);
            cur_word = 0u;
            cur_word_idx = word_idx;
        }}
        cur_word |= (s << bit_off);
    }}
    OutData.Store(base_byte + cur_word_idx * 4u, cur_word);

    uint level_and_format = (Level & 0xffffu) | ((Format & 0xffffu) << 16);
    OutDescs[tri] = uint2(base_byte, level_and_format);

    if (all_opaque) {{
        OutIndices[tri] = SPECIAL_FULLY_OPAQUE;
    }} else if (all_clear) {{
        OutIndices[tri] = SPECIAL_FULLY_TRANSPARENT;
    }} else {{
        OutIndices[tri] = (int)tri;
    }}
}}
"#,
            eval_fn = eval_fn,
            threads = OMM_BAKE_THREADS,
        )
    }

    /// Reads the optional `LARP_RT_OMM_LEVEL` (`CLANCY_RT_OMM_LEVEL`) override once and caches it.
    pub(crate) fn configured_level() -> u32 {
        static LEVEL: OnceLock<u32> = OnceLock::new();
        *LEVEL.get_or_init(|| {
            env_var("LARP_RT_OMM_LEVEL", "CLANCY_RT_OMM_LEVEL")
                .and_then(|v| v.parse::<u32>().ok())
                .map_or(DEFAULT_OMM_LEVEL, |l| l.min(MAX_GPU_BAKE_LEVEL))
        })
    }

    /// Pure parser for `LARP_RT_OMM_FORMAT` (`"2"`/`"2state"`/`"two"` => `Format::TwoState`,
    /// default `Format::FourState` preserving exact shader alpha tests on uncertain texels).
    pub(crate) fn parse_omm_format(raw: Option<&str>) -> Format {
        match raw.map(str::trim) {
            Some("2" | "2state" | "two") => Format::TwoState,
            _ => Format::FourState,
        }
    }

    /// Reads the optional `LARP_RT_OMM_FORMAT` (`CLANCY_RT_OMM_FORMAT`) override once and caches it
    /// (`"2"` / `"2state"` => `Format::TwoState`, default `Format::FourState`).
    pub(crate) fn configured_format() -> Format {
        static FORMAT: OnceLock<Format> = OnceLock::new();
        *FORMAT.get_or_init(|| {
            parse_omm_format(env_var("LARP_RT_OMM_FORMAT", "CLANCY_RT_OMM_FORMAT").as_deref())
        })
    }
}

use bake::{BakeConstants, OMM_BAKE_THREADS};

// ---- RAGE `grcRtHitRecord` parity guards & Tier-0 `100%-opaque` promotion (`PEG-5`) ----

/// `grcRtHitRecord::flags0` low 3-bit material class mask.
pub(crate) const HIT_RECORD_CLASS_MASK: u32 = 0x7;
/// `grcRtHitRecord::flags0` class 3: transparent/alpha-tested record.
pub(crate) const HIT_RECORD_CLASS_TRANSPARENT: u32 = 3;
/// `grcRtHitRecord::flags0` mask identifying projected shadow-card features.
pub(crate) const HIT_RECORD_SHADOW_CARD_FLAGS0_MASK: u32 = 0x3DA00;
/// `grcRtHitRecord::flags1` bit identifying projected shadow-card override.
pub(crate) const HIT_RECORD_SHADOW_CARD_FLAGS1_BIT: u32 = 0x20;

/// RAGE `grcRtHitRecord` flag pair governing OMM baking and Tier-0 opaque promotion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct HitRecordFlags {
    pub(crate) flags0: u32,
    pub(crate) flags1: u32,
}

impl HitRecordFlags {
    pub(crate) const fn new(flags0: u32, flags1: u32) -> Self {
        Self { flags0, flags1 }
    }
}

/// Result of applying RAGE `grcRtHitRecord` parity guards to a geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OmmHitRecordPolicy {
    /// No parity guard triggered; normal Tier-0 opaque analysis and OMM bake allowed.
    Allow,
    /// Class-3 transparent (`(flags0 & 7) == 3 && (flags1 & 0x20) == 0`):
    /// classify as `state::UNKNOWN_TRANSPARENT (2)` and never bake/promote as opaque.
    ForceUnknownTransparent,
    /// Projected shadow card (`(flags1 & 0x20) != 0 || (flags0 & 0x3DA00) != 0`):
    /// never lose alpha-test/transparency or mis-bake as opaque.
    ProjectedShadowCard,
}

/// True when `flags` matches the Class-3 transparent guard:
/// `(flags0 & 7) == 3 && (flags1 & 0x20) == 0`.
#[inline]
pub(crate) const fn is_class3_transparent(flags: HitRecordFlags) -> bool {
    (flags.flags0 & HIT_RECORD_CLASS_MASK) == HIT_RECORD_CLASS_TRANSPARENT
        && (flags.flags1 & HIT_RECORD_SHADOW_CARD_FLAGS1_BIT) == 0
}

/// True when `flags` matches the projected shadow-card guard:
/// `(flags1 & 0x20) != 0 || (flags0 & 0x3DA00) != 0`.
#[inline]
pub(crate) const fn is_projected_shadow_card(flags: HitRecordFlags) -> bool {
    (flags.flags1 & HIT_RECORD_SHADOW_CARD_FLAGS1_BIT) != 0
        || (flags.flags0 & HIT_RECORD_SHADOW_CARD_FLAGS0_MASK) != 0
}

/// Classifies a geometry's `grcRtHitRecord` parity flags. Projected shadow cards
/// take precedence over Class-3 transparent; both forbid opaque baking/promotion.
#[inline]
pub(crate) const fn classify_hit_record(flags: HitRecordFlags) -> OmmHitRecordPolicy {
    if is_projected_shadow_card(flags) {
        OmmHitRecordPolicy::ProjectedShadowCard
    } else if is_class3_transparent(flags) {
        OmmHitRecordPolicy::ForceUnknownTransparent
    } else {
        OmmHitRecordPolicy::Allow
    }
}

/// Returns the forced OMM micro-triangle state when a parity guard applies, or `None`.
#[inline]
pub(crate) const fn forced_omm_state(flags: HitRecordFlags) -> Option<u8> {
    match classify_hit_record(flags) {
        OmmHitRecordPolicy::Allow => None,
        OmmHitRecordPolicy::ForceUnknownTransparent | OmmHitRecordPolicy::ProjectedShadowCard => {
            Some(state::UNKNOWN_TRANSPARENT)
        }
    }
}

/// Applies `grcRtHitRecord` parity guards to a candidate micro-triangle state.
#[inline]
pub(crate) const fn guarded_bake_state(raw_state: u8, flags: HitRecordFlags) -> u8 {
    match forced_omm_state(flags) {
        Some(forced) => forced,
        None => raw_state,
    }
}

/// Encodes parity guard bits into `BakeConstants::flags` (preserving bit 0 invert flag).
#[inline]
pub(crate) const fn encode_hit_record_bake_flags(base_flags: u32, flags: HitRecordFlags) -> u32 {
    let mut out = base_flags & 1;
    match classify_hit_record(flags) {
        OmmHitRecordPolicy::Allow => {}
        OmmHitRecordPolicy::ForceUnknownTransparent => {
            out |= bake::BAKE_FLAG_FORCE_UNKNOWN_TRANSPARENT;
        }
        OmmHitRecordPolicy::ProjectedShadowCard => {
            out |= bake::BAKE_FLAG_PROJECTED_SHADOW_CARD;
        }
    }
    out
}

/// Side-table storing optional `grcRtHitRecord` parity flags per `(dest, geometry)`
/// or `vertex_va` without altering `AlphaSource` literals in other modules.
static HIT_RECORD_BY_GEOM: Mutex<Option<HashMap<(u64, u32), HitRecordFlags>>> = Mutex::new(None);
static HIT_RECORD_BY_VERTEX: Mutex<Option<HashMap<u64, HitRecordFlags>>> = Mutex::new(None);
/// Lock-free entry count backing `HIT_RECORD_BY_GEOM` + `HIT_RECORD_BY_VERTEX` so
/// Tier-0-only DXR 1.1 hosts (Ampere) skip mutex locking when no parity flags exist.
static HIT_RECORD_ENTRIES: AtomicU64 = AtomicU64::new(0);

/// Build-time `grcRtHitRecord` / geometry opacity metadata extracted without touching `draw.rs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GeomOpacityMeta {
    pub(crate) guest_geom_flags: u32,
    pub(crate) is_opaque: bool,
    pub(crate) no_duplicate_anyhit: bool,
    pub(crate) is_dynamic_or_updatable: bool,
    /// Tri-state leaf scan result from `rt::promote_opaque_from_leaves`:
    /// `Some(true)` = 100% opaque leaves, `Some(false)` = saw non-opaque leaf, `None` = unscanned.
    pub(crate) leaves_all_opaque: Option<bool>,
}

/// Derives conservative `grcRtHitRecord` parity flags from live build/geometry metadata
/// (`V7-A5`). Never invents opaque flags: any dynamic/updatable BLAS (`ALLOW_UPDATE` /
/// `PERFORM_UPDATE`) or caller-flagged non-opaque record is forced to
/// `HIT_RECORD_CLASS_TRANSPARENT`, while existing Class-3 and projected shadow-card
/// guards are preserved conservatively.
#[inline]
pub(crate) const fn derive_hit_record_flags(
    existing: HitRecordFlags,
    is_dynamic_or_updatable: bool,
    force_non_opaque: bool,
) -> HitRecordFlags {
    let mut flags0 = existing.flags0;
    let flags1 = existing.flags1;
    if (is_dynamic_or_updatable || force_non_opaque) && !is_projected_shadow_card(existing) {
        flags0 = (flags0 & !HIT_RECORD_CLASS_MASK) | HIT_RECORD_CLASS_TRANSPARENT;
    }
    HitRecordFlags { flags0, flags1 }
}

/// Derives table-stored `grcRtHitRecord` parity flags from [`GeomOpacityMeta`] without
/// blocking Ada+ 4-state hardware OMM baking on static cutout foliage.
#[inline]
pub(crate) const fn derive_hit_record_flags_for_geom(
    existing: HitRecordFlags,
    meta: GeomOpacityMeta,
) -> HitRecordFlags {
    if meta.is_opaque {
        return existing;
    }
    derive_hit_record_flags(existing, meta.is_dynamic_or_updatable, false)
}

/// Derives Tier-0 `FLAG_OPAQUE` promotion parity flags from [`GeomOpacityMeta`].
/// Keeps non-opaque `NO_DUPLICATE_ANYHIT_INVOCATION` (double-sided/alpha-test cutout
/// contract) and non-opaque leaf geometries strictly non-opaque at `0 B` VRAM.
#[inline]
pub(crate) const fn derive_tier0_flags_for_geom(
    hit_flags: HitRecordFlags,
    meta: GeomOpacityMeta,
) -> HitRecordFlags {
    if meta.is_opaque {
        return hit_flags;
    }
    let keep_non_opaque = meta.no_duplicate_anyhit || matches!(meta.leaves_all_opaque, Some(false));
    derive_hit_record_flags(hit_flags, meta.is_dynamic_or_updatable, keep_non_opaque)
}

/// Records one synced hit record without taking any mutex when flags are unchanged.
#[inline]
pub(crate) fn note_hit_record_synced() {
    BAKE_COUNTS.tier0_hit_records_synced.fetch_add(1, Ordering::Relaxed);
}

/// Applies `hit_record_flags_for` parity guard registration for `(dest, geometry)`
/// from an [`AlphaSource`] (syncing both geom and vertex tables when non-default)
/// and returns the resolved [`HitRecordFlags`] (`V7-A5`, `PEG-5`).
pub(crate) fn sync_hit_record_flags(dest: u64, geometry: u32, vertex_va: u64, flags: HitRecordFlags) -> HitRecordFlags {
    BAKE_COUNTS.tier0_hit_records_synced.fetch_add(1, Ordering::Relaxed);
    if flags.flags0 != 0 || flags.flags1 != 0 {
        register_hit_record_flags_for_geom(dest, geometry, flags);
        register_hit_record_flags_for_vertex(vertex_va, flags);
    }
    hit_record_flags_for(dest, geometry, vertex_va)
}

/// Evaluates Tier-0 `100%-opaque -> FLAG_OPAQUE` promotion from cached special indices
/// for `(dest, geometry, vertex_va)` (`V7-A5`, `PEG-5`, `0 B OMM VRAM`, DXR 1.1+ including Ampere).
pub(crate) fn try_tier0_promote_from_indices(
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_GEOMETRY_DESC,
    indices: &[i32],
    dest: u64,
    geometry: u32,
    vertex_va: u64,
) -> tier0::Tier0Outcome {
    let flags = hit_record_flags_for(dest, geometry, vertex_va);
    let stats = tier0::stats_from_special_indices(indices, flags);
    tier0::apply_promotion(desc, stats, flags, tier0_enabled()).0
}

/// Records `grcRtHitRecord` parity flags for `(dest, geometry)`.
pub(crate) fn register_hit_record_flags_for_geom(dest: u64, geometry: u32, flags: HitRecordFlags) {
    let mut guard = HIT_RECORD_BY_GEOM.lock().unwrap_or_else(|e| e.into_inner());
    let prev = guard.get_or_insert_with(HashMap::new).insert((dest, geometry), flags);
    if prev.is_none() {
        HIT_RECORD_ENTRIES.fetch_add(1, Ordering::Release);
    }
}

/// Records `grcRtHitRecord` parity flags for vertex buffer VA `vertex_va`.
pub(crate) fn register_hit_record_flags_for_vertex(vertex_va: u64, flags: HitRecordFlags) {
    if vertex_va == 0 {
        return;
    }
    let mut guard = HIT_RECORD_BY_VERTEX.lock().unwrap_or_else(|e| e.into_inner());
    let prev = guard.get_or_insert_with(HashMap::new).insert(vertex_va, flags);
    if prev.is_none() {
        HIT_RECORD_ENTRIES.fetch_add(1, Ordering::Release);
    }
}

/// Resolves registered `grcRtHitRecord` parity flags for `(dest, geometry)` or `vertex_va`
/// (OR-combining conservatively if both exist so any active guard wins).
pub(crate) fn hit_record_flags_for(dest: u64, geometry: u32, vertex_va: u64) -> HitRecordFlags {
    if HIT_RECORD_ENTRIES.load(Ordering::Acquire) == 0 {
        return HitRecordFlags::default();
    }
    let g_flags = {
        let guard = HIT_RECORD_BY_GEOM.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|m| m.get(&(dest, geometry)).copied())
    };
    let v_flags = if vertex_va != 0 {
        let guard = HIT_RECORD_BY_VERTEX.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().and_then(|m| m.get(&vertex_va).copied())
    } else {
        None
    };
    match (g_flags, v_flags) {
        (Some(a), Some(b)) => HitRecordFlags {
            flags0: a.flags0 | b.flags0,
            flags1: a.flags1 | b.flags1,
        },
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => HitRecordFlags::default(),
    }
}

/// Clears stored `grcRtHitRecord` parity flags for an evicted BLAS `dest`.
fn clear_hit_record_flags_for_blas(dest: u64) {
    let mut guard = HIT_RECORD_BY_GEOM.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = guard.as_mut() {
        let before = m.len();
        m.retain(|&(d, _), _| d != dest);
        let removed = before.saturating_sub(m.len()) as u64;
        if removed != 0 {
            HIT_RECORD_ENTRIES.fetch_sub(removed, Ordering::Release);
        }
    }
}

/// Wave-summed Tier-0 `100%-opaque` analysis and `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE`
/// promotion helpers (`0 B OMM VRAM`, compatible with DXR 1.1 Ampere RTX 30 as well as
/// DXR 1.2 Ada+ GPUs).
pub(crate) mod tier0 {
    use super::{
        HitRecordFlags, OmmHitRecordPolicy, bake, classify_hit_record,
        guarded_bake_state, special, state,
    };
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RAYTRACING_GEOMETRY_DESC, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
        D3D12_RAYTRACING_GEOMETRY_FLAGS,
    };

    /// Aggregated triangle opacity counters written by the wave-summed Tier-0
    /// analyze compute shader (`[total_tris, opaque_tris, transparent_tris, unknown_tris]`).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Tier0Stats {
        pub(crate) total_tris: u32,
        pub(crate) opaque_tris: u32,
        pub(crate) transparent_tris: u32,
        pub(crate) unknown_tris: u32,
    }

    impl Tier0Stats {
        /// True strictly when at least one triangle was analyzed and 100% are fully opaque.
        #[inline]
        pub(crate) const fn is_all_opaque(self) -> bool {
            self.total_tris > 0
                && self.opaque_tris == self.total_tris
                && self.transparent_tris == 0
                && self.unknown_tris == 0
        }
    }

    /// Decision produced by [`classify`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Tier0Outcome {
        /// Promote geometry to `D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE` with 0 B OMM VRAM.
        PromoteFlagOpaque,
        /// Geometry contains transparent or unknown triangles; keep non-opaque.
        KeepNonOpaque,
        /// Blocked by RAGE Class-3 transparent parity guard.
        SkipClass3Transparent,
        /// Blocked by RAGE projected shadow-card parity guard.
        SkipShadowCard,
        /// Tier-0 promotion disabled by device cap or switch.
        Disabled,
    }

    /// Classifies Tier-0 promotion eligibility from wave-summed `stats` and
    /// `grcRtHitRecord` parity flags.
    #[inline]
    pub(crate) const fn classify(
        stats: Tier0Stats,
        hit_flags: HitRecordFlags,
        allow_tier0: bool,
    ) -> Tier0Outcome {
        if !allow_tier0 {
            return Tier0Outcome::Disabled;
        }
        match classify_hit_record(hit_flags) {
            OmmHitRecordPolicy::ProjectedShadowCard => Tier0Outcome::SkipShadowCard,
            OmmHitRecordPolicy::ForceUnknownTransparent => Tier0Outcome::SkipClass3Transparent,
            OmmHitRecordPolicy::Allow => {
                if stats.is_all_opaque() {
                    Tier0Outcome::PromoteFlagOpaque
                } else {
                    Tier0Outcome::KeepNonOpaque
                }
            }
        }
    }

    /// Applies Tier-0 `100%-opaque` promotion to `desc` (`0 B OMM VRAM`) when
    /// `classify(stats, hit_flags, allow_tier0) == Tier0Outcome::PromoteFlagOpaque`.
    /// Returns the outcome and the OMM VRAM bytes required by the Tier-0 fast path (always `0`).
    pub(crate) fn apply_promotion(
        desc: &mut D3D12_RAYTRACING_GEOMETRY_DESC,
        stats: Tier0Stats,
        hit_flags: HitRecordFlags,
        allow_tier0: bool,
    ) -> (Tier0Outcome, u64) {
        let outcome = classify(stats, hit_flags, allow_tier0);
        if outcome != Tier0Outcome::Disabled {
            super::BAKE_COUNTS.tier0_checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match outcome {
            Tier0Outcome::PromoteFlagOpaque => {
                if (desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0) == 0 {
                    desc.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(
                        desc.Flags.0 | D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0,
                    );
                    super::BAKE_COUNTS
                        .tier0_opaque_promoted
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            Tier0Outcome::KeepNonOpaque => {
                super::BAKE_COUNTS
                    .tier0_kept_non_opaque
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Tier0Outcome::SkipClass3Transparent | Tier0Outcome::SkipShadowCard => {
                super::BAKE_COUNTS
                    .tier0_guard_blocked
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let policy = match outcome {
                    Tier0Outcome::SkipShadowCard => OmmHitRecordPolicy::ProjectedShadowCard,
                    _ => OmmHitRecordPolicy::ForceUnknownTransparent,
                };
                super::log_tier0_guard_blocked_once(
                    &super::TIER0_PROMO_GUARD_SAMPLES,
                    "apply_promotion",
                    0,
                    0,
                    hit_flags,
                    policy,
                );
            }
            Tier0Outcome::Disabled => {}
        }
        (outcome, 0)
    }

    /// CPU reference reduction of per-triangle micro-triangle state slices, applying
    /// `grcRtHitRecord` parity guards before counting.
    pub(crate) fn stats_from_triangle_states(
        triangles: &[&[u8]],
        hit_flags: HitRecordFlags,
    ) -> Tier0Stats {
        let mut out = Tier0Stats { total_tris: triangles.len() as u32, ..Tier0Stats::default() };
        for tris in triangles {
            if tris.is_empty() {
                out.unknown_tris = out.unknown_tris.saturating_add(1);
                continue;
            }
            let mut all_opaque = true;
            let mut all_transparent = true;
            for &raw in *tris {
                let s = guarded_bake_state(raw, hit_flags);
                all_opaque &= s == state::OPAQUE;
                all_transparent &= s == state::TRANSPARENT;
            }
            if all_opaque {
                out.opaque_tris = out.opaque_tris.saturating_add(1);
            } else if all_transparent {
                out.transparent_tris = out.transparent_tris.saturating_add(1);
            } else {
                out.unknown_tris = out.unknown_tris.saturating_add(1);
            }
        }
        out
    }

    /// Builds [`Tier0Stats`] from OMM bake special-index output (`OutIndices`),
    /// honoring `grcRtHitRecord` parity guards so guarded geometries never report opaque.
    pub(crate) fn stats_from_special_indices(
        indices: &[i32],
        hit_flags: HitRecordFlags,
    ) -> Tier0Stats {
        let mut out = Tier0Stats { total_tris: indices.len() as u32, ..Tier0Stats::default() };
        if classify_hit_record(hit_flags) != OmmHitRecordPolicy::Allow {
            out.unknown_tris = out.total_tris;
            return out;
        }
        for &idx in indices {
            if idx == special::FULLY_OPAQUE {
                out.opaque_tris = out.opaque_tris.saturating_add(1);
            } else if idx == special::FULLY_TRANSPARENT {
                out.transparent_tris = out.transparent_tris.saturating_add(1);
            } else {
                out.unknown_tris = out.unknown_tris.saturating_add(1);
            }
        }
        out
    }

    /// Emits an SM 6.6 wave-summed Tier-0 alpha analysis compute shader that writes
    /// 4 `u32` counters (`total, opaque, transparent, unknown`) using `WaveActiveSum`
    /// + `WaveIsFirstLane` + `InterlockedAdd` with zero OMM array VRAM allocation.
    pub(crate) fn emit_tier0_analyze_hlsl(alpha_eval_hlsl: Option<&str>) -> String {
        let eval_fn = alpha_eval_hlsl.unwrap_or(bake::DEFAULT_ALPHA_EVAL_HLSL);
        let threads = bake::OMM_BAKE_THREADS;
        format!(
            r#"// Auto-generated Tier-0 wave-summed alpha opacity analyzer (SM 6.6).
// Zero OMM VRAM: reduces 100%-opaque geometries to D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE
// on both DXR 1.1 (Ampere RTX 30) and DXR 1.2 (Ada+) GPUs.

cbuffer BakeConstants : register(b0, space0) {{
    uint  TriCount;
    uint  VertexCount;
    uint  IndexWidth;
    uint  IndexByteOffset;
    uint  UvStride;
    uint  UvOffset;
    uint  Level;
    uint  Format;
    uint  OmmStrideBytes;
    float Cutoff;
    uint  AlphaChannel;
    uint  Flags;            // bit 0: invert, bit 1: class-3 transparent, bit 2: shadow card
    uint  UvFormat;
    uint  UvBufBytes;
}};

ByteAddressBuffer   IndexBuf  : register(t0, space0);
ByteAddressBuffer   UvBuf     : register(t1, space0);
Texture2D<float4>   AlphaTex  : register(t2, space0);
SamplerState        AlphaSamp : register(s0, space0);

// uint4 counters: [0]=total_tris, [1]=opaque_tris, [2]=transparent_tris, [3]=unknown_tris
RWByteAddressBuffer OutStats  : register(u0, space0);

static const uint STATE_OPAQUE              = 1u;
static const uint STATE_UNKNOWN_TRANSPARENT = 2u;

uint load_vertex_index(uint elem) {{
    uint idx = elem;
    if (IndexWidth == 4u) {{
        idx = IndexBuf.Load(IndexByteOffset + elem * 4u);
    }} else if (IndexWidth == 2u) {{
        uint byte_pos = IndexByteOffset + elem * 2u;
        uint word = IndexBuf.Load(byte_pos & ~3u);
        idx = ((byte_pos & 2u) != 0u) ? (word >> 16) : (word & 0xffffu);
    }}
    return min(idx, VertexCount - 1u);
}}

float2 load_uv(uint vertex_idx) {{
    uint elem_bytes = (UvFormat == 0u) ? 8u : 4u;
    if (UvStride == 0u || UvOffset > UvBufBytes || elem_bytes > (UvBufBytes - UvOffset)) {{
        return float2(0.0f, 0.0f);
    }}
    uint max_vert = (UvBufBytes - UvOffset - elem_bytes) / UvStride;
    uint off = min(vertex_idx, max_vert) * UvStride + UvOffset;
    uint aligned = off & ~3u;
    bool odd = (off & 2u) != 0u;
    uint read_end = aligned + elem_bytes + (odd ? 4u : 0u);
    if (read_end < aligned || read_end > UvBufBytes) {{
        return float2(0.0f, 0.0f);
    }}
    if (UvFormat == 0u) {{
        uint2 raw = UvBuf.Load2(aligned);
        if (odd) {{
            uint tail = UvBuf.Load(aligned + 8u);
            raw = uint2((raw.x >> 16) | (raw.y << 16), (raw.y >> 16) | (tail << 16));
        }}
        return asfloat(raw);
    }}
    uint w0 = UvBuf.Load(aligned);
    uint packed = odd ? ((w0 >> 16) | (UvBuf.Load(aligned + 4u) << 16)) : w0;
    uint u0 = packed & 0xffffu;
    uint u1 = packed >> 16;
    if (UvFormat == 1u) {{
        return float2(f16tof32(u0), f16tof32(u1));
    }}
    if (UvFormat == 2u) {{
        return float2(u0, u1) * (1.0f / 65535.0f);
    }}
    int s0 = ((int)(u0 << 16)) >> 16;
    int s1 = ((int)(u1 << 16)) >> 16;
    return clamp(float2(s0, s1) * (1.0f / 32767.0f), -1.0f, 1.0f);
}}

{eval_fn}

[numthreads({threads}, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {{
    uint tri = dtid.x;
    bool active = (tri < TriCount);
    uint is_opaque = 0u;
    uint is_clear  = 0u;
    uint is_unk    = 0u;

    if (active) {{
        if ((Flags & 6u) != 0u) {{
            // Class-3 transparent or projected shadow card: never count as opaque.
            is_unk = 1u;
        }} else {{
            float2 uv0 = load_uv(load_vertex_index(tri * 3u + 0u));
            float2 uv1 = load_uv(load_vertex_index(tri * 3u + 1u));
            float2 uv2 = load_uv(load_vertex_index(tri * 3u + 2u));
            float2 uvc = (uv0 + uv1 + uv2) * (1.0f / 3.0f);
            bool o0 = eval_opaque(uv0);
            bool o1 = eval_opaque(uv1);
            bool o2 = eval_opaque(uv2);
            bool oc = eval_opaque(uvc);
            if (o0 && o1 && o2 && oc) {{
                is_opaque = 1u;
            }} else if (!o0 && !o1 && !o2 && !oc) {{
                is_clear = 1u;
            }} else {{
                is_unk = 1u;
            }}
        }}
    }}

    uint w_total  = WaveActiveSum(active ? 1u : 0u);
    uint w_opaque = WaveActiveSum(is_opaque);
    uint w_clear  = WaveActiveSum(is_clear);
    uint w_unk    = WaveActiveSum(is_unk);

    if (WaveIsFirstLane()) {{
        if (w_total  != 0u) OutStats.InterlockedAdd(0u,  w_total);
        if (w_opaque != 0u) OutStats.InterlockedAdd(4u,  w_opaque);
        if (w_clear  != 0u) OutStats.InterlockedAdd(8u,  w_clear);
        if (w_unk    != 0u) OutStats.InterlockedAdd(12u, w_unk);
    }}
}}
"#,
            eval_fn = eval_fn,
            threads = threads,
        )
    }
}

/// Maximum per-vertex-VA alpha sources retained in `VERTEX_SOURCES`.
const MAX_VERTEX_SOURCES: usize = 16384;

/// Default maximum deferred BLAS rebuilds drained per frame.
const DEFAULT_REBUILD_BUDGET: usize = 4;

/// Maximum entries retained in the diagnostic draw-buffer span tracker.
const MAX_OBSERVED_DRAW_BUFFERS: usize = 4096;

/// What a BLAS geometry linked with a baked opacity micromap array retains.
#[derive(Clone)]
pub(crate) struct OmmLink {
    pub(crate) array: ID3D12Resource,
    pub(crate) linkage: d3d12::Linkage,
    #[allow(dead_code)]
    keep: Vec<ID3D12Resource>,
}

impl OmmLink {
    pub(crate) fn new(array: ID3D12Resource, linkage: d3d12::Linkage, keep: Vec<ID3D12Resource>) -> Self {
        Self { array, linkage, keep }
    }
}

// SAFETY: COM resources are free-threaded; `Linkage` contains GPU VAs and POD fields only.
unsafe impl Send for OmmLink {}
// SAFETY: same as `Send`.
unsafe impl Sync for OmmLink {}

static OMMS: Mutex<Option<HashMap<(u64, u32), OmmLink>>> = Mutex::new(None);
static OMMS_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Links (or clears) a baked `OmmLink` for `(dest, geometry)`.
pub(crate) fn link_omm(dest: u64, geometry: u32, link: Option<OmmLink>) {
    let mut guard = OMMS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    match link {
        Some(l) => {
            map.insert((dest, geometry), l);
            note_linked();
        }
        None => {
            map.remove(&(dest, geometry));
        }
    }
    OMMS_LEN.store(map.len(), Ordering::Release);
}

/// Returns a cloned `OmmLink` linked to `(dest, geometry)`, if any.
pub(crate) fn omm_of(dest: u64, geometry: u32) -> Option<OmmLink> {
    if OMMS_LEN.load(Ordering::Acquire) == 0 {
        return None;
    }
    let guard = OMMS.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&(dest, geometry)).cloned()
}

/// Returns whether `(dest, geometry)` currently has a linked `OmmLink`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_omm(dest: u64, geometry: u32) -> bool {
    omm_of(dest, geometry).is_some()
}

/// Clears all linked OMM entries for evicted/destroyed BLAS `dest` (keeping
/// retired links alive inside `retired` until GPU work finishes if needed).
pub(crate) fn take_blas_omms(dest: u64, retired: &mut Vec<OmmLink>) {
    if OMMS_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = OMMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let keys: Vec<(u64, u32)> = map.keys().copied().filter(|&(d, _)| d == dest).collect();
    for k in keys {
        if let Some(l) = map.remove(&k) {
            retired.push(l);
        }
    }
    OMMS_LEN.store(map.len(), Ordering::Release);
}

/// Moves linked OMM entries when a BLAS is copied/compacted from `from` to `to`.
pub(crate) fn move_blas_omms(from: u64, to: u64) {
    if from == to || OMMS_LEN.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = OMMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else { return };
    let geoms: Vec<u32> = map.keys().filter(|&&(d, _)| d == from).map(|&(_, g)| g).collect();
    for g in geoms {
        if let Some(v) = map.get(&(from, g)).cloned() {
            map.insert((to, g), v);
        }
    }
    OMMS_LEN.store(map.len(), Ordering::Release);
}

/// Where an [`AlphaSource`] capture originated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SourceKind {
    #[default]
    Ia,
    Mesh,
    Bindless,
}

/// Per-geometry alpha inputs captured from the title's draw/material state.
#[derive(Clone)]
pub(crate) struct AlphaSource {
    /// Host GPU virtual address of the vertex buffer containing UVs.
    pub(crate) uv_gpu_va: u64,
    /// Remaining valid byte length of the backing UV buffer starting at `uv_gpu_va`.
    pub(crate) uv_buf_bytes: u64,
    /// Stride in bytes between consecutive vertices in the UV stream.
    pub(crate) uv_stride: u32,
    /// Byte offset of the UV attribute inside each vertex.
    pub(crate) uv_offset: u32,
    /// UV element encoding (`bake::UvFormat as u32`).
    pub(crate) uv_format: u32,
    /// Descriptor heap holding `alpha_srv`.
    #[allow(dead_code)]
    pub(crate) srv_heap: ID3D12DescriptorHeap,
    /// GPU descriptor handle for the alpha `Texture2D<float4>` SRV (`t2`).
    pub(crate) alpha_srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// Alpha cutoff threshold (opaque when `alpha >= cutoff`).
    pub(crate) cutoff: f32,
    /// Channel index (`0=r, 1=g, 2=b, 3=a`).
    pub(crate) alpha_channel: u32,
    /// Bit 0: invert comparison (`alpha < cutoff` is opaque).
    pub(crate) flags: u32,
    /// Subdivision level (`0..=6`).
    pub(crate) level: u32,
    /// 2-state or 4-state OMM format.
    pub(crate) format: Format,
    /// Monotonic generation bumped whenever the source's texture/UVs change.
    pub(crate) generation: u64,
    /// Capture path that discovered this source (`Ia`, `Mesh`, or `Bindless`).
    pub(crate) source_kind: SourceKind,
    /// Whether the pixel shader's foliage sampler prefers `CLAMP` over `WRAP`.
    pub(crate) sampler_clamp: bool,
    /// Optional `(shadow, title_va)` for refreshing the UV backing buffer before dispatch.
    pub(crate) uv_refresh: Option<(Arc<crate::shadow::Shadow>, u64)>,
    /// Optional tracked host texture copy for `alpha_srv`.
    pub(crate) alpha_host_tex: Option<Arc<crate::resource::HostTexture>>,
    /// Finest resident/mapped mip level to bind on the bake `Texture2D` SRV
    /// (critical for streamed/virtual `texevents::Hosted` textures).
    pub(crate) alpha_most_detailed_mip: u32,
    /// Optional validated `D3D12_SHADER_4_COMPONENT_MAPPING` (`0` = default).
    pub(crate) alpha_component_mapping: u32,
    /// Backing resources to keep alive during the bake pass.
    pub(crate) keep: Vec<ID3D12Resource>,
}

impl std::fmt::Debug for AlphaSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlphaSource")
            .field("uv_gpu_va", &format_args!("{:#x}", self.uv_gpu_va))
            .field("uv_buf_bytes", &self.uv_buf_bytes)
            .field("uv_stride", &self.uv_stride)
            .field("uv_offset", &self.uv_offset)
            .field("srv_heap", &format_args!("{:#x}", self.srv_heap.as_raw() as usize))
            .field("alpha_srv", &format_args!("{:#x}", self.alpha_srv.ptr))
            .field("generation", &self.generation)
            .field("source_kind", &self.source_kind)
            .field("sampler_clamp", &self.sampler_clamp)
            .field("keep_len", &self.keep.len())
            .finish()
    }
}

/// Geometry/vertex/index buffer span extracted from a mesh-shader or bindless
/// graphics draw (`V5-B1`, adapted from `47-clancy-larp`, GPL-3.0-or-later).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MeshGeomSpan {
    pub(crate) title_va: u64,
    pub(crate) len_bytes: u64,
    pub(crate) dxgi_fmt: u32,
    pub(crate) stride: u32,
    pub(crate) is_raw: bool,
}

/// Unambiguous 2-component UV buffer SRV formats.
pub(crate) fn is_two_comp_uv_format(dxgi_fmt: u32) -> bool {
    matches!(
        DXGI_FORMAT(dxgi_fmt as i32),
        DXGI_FORMAT_R32G32_FLOAT
            | DXGI_FORMAT_R16G16_FLOAT
            | DXGI_FORMAT_R16G16_UNORM
            | DXGI_FORMAT_R16G16_SNORM
    )
}

/// Maps 2-component and packed 4-component DXGI UV formats to [`bake::UvFormat`].
pub(crate) fn uv_format_of_dxgi(dxgi_fmt: u32) -> Option<bake::UvFormat> {
    match DXGI_FORMAT(dxgi_fmt as i32) {
        DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32B32A32_FLOAT => {
            Some(bake::UvFormat::F32x2)
        }
        DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16B16A16_FLOAT => Some(bake::UvFormat::F16x2),
        DXGI_FORMAT_R16G16_UNORM | DXGI_FORMAT_R16G16B16A16_UNORM => Some(bake::UvFormat::U16Unorm2),
        DXGI_FORMAT_R16G16_SNORM | DXGI_FORMAT_R16G16B16A16_SNORM => Some(bake::UvFormat::I16Snorm2),
        _ => None,
    }
}

/// Typed integer index-only buffer formats excluded from vertex-position span
/// registration (BLAS geometries match by vertex buffer VA, never index VA).
pub(crate) fn is_index_only_format(dxgi_fmt: u32) -> bool {
    matches!(
        DXGI_FORMAT(dxgi_fmt as i32),
        DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R8_UINT | DXGI_FORMAT_R8G8B8A8_UINT
    )
}

/// Selects the UV stream index and [`bake::UvFormat`] among a mesh-shader or
/// bindless draw's observed SRV geometry spans: prefers unambiguous 2-component
/// UV buffers first, falling back to packed 4-component `R16G16B16A16` float/norm
/// buffers only when another non-index geometry candidate is present.
///
/// Raw (`is_raw`) and untyped structured (`DXGI_FORMAT_UNKNOWN`) spans are kept
/// fail-closed unless paired with an explicit known UV DXGI format so normals,
/// tangents, or meshlet headers are never misread as UVs.
pub(crate) fn pick_mesh_uv_index(spans: &[MeshGeomSpan]) -> Option<(usize, bake::UvFormat)> {
    let valid_uv = |s: &MeshGeomSpan, fmt: bake::UvFormat| {
        let elem_bytes: u64 = if fmt == bake::UvFormat::F32x2 { 8 } else { 4 };
        s.title_va != 0
            && !s.is_raw
            && u64::from(s.stride) >= elem_bytes
            && s.len_bytes >= u64::from(s.stride)
    };
    if let Some((idx, fmt)) = spans.iter().enumerate().find_map(|(i, s)| {
        is_two_comp_uv_format(s.dxgi_fmt)
            .then(|| uv_format_of_dxgi(s.dxgi_fmt))
            .flatten()
            .filter(|&f| valid_uv(s, f))
            .map(|f| (i, f))
    }) {
        return Some((idx, fmt));
    }
    // Packed 4-component fallback (`R16G16B16A16_{FLOAT,UNORM,SNORM}`): require at
    // least one other non-index geometry buffer so a lone 4-comp position stream is
    // never mistaken for UVs.
    let non_index_count = spans
        .iter()
        .filter(|s| s.title_va != 0 && s.len_bytes > 0 && !is_index_only_format(s.dxgi_fmt))
        .count();
    if non_index_count < 2 {
        return None;
    }
    let is_packed_uv4 = |fmt: u32| {
        matches!(
            DXGI_FORMAT(fmt as i32),
            DXGI_FORMAT_R16G16B16A16_FLOAT
                | DXGI_FORMAT_R16G16B16A16_UNORM
                | DXGI_FORMAT_R16G16B16A16_SNORM
        )
    };
    spans
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            is_packed_uv4(s.dxgi_fmt)
                .then(|| uv_format_of_dxgi(s.dxgi_fmt))
                .flatten()
                .filter(|&f| valid_uv(s, f))
                .map(|f| (i, s, f))
        })
        .min_by_key(|&(i, s, f)| (i == 0, f == bake::UvFormat::I16Snorm2, s.stride))
        .map(|(i, _, f)| (i, f))
}

/// Whether `spans[idx]` should be registered as a BLAS vertex-position span
/// key for a mesh/bindless draw whose UV stream is `spans[uv_idx]`.
pub(crate) fn is_mesh_position_span(spans: &[MeshGeomSpan], idx: usize, uv_idx: usize) -> bool {
    let Some(span) = spans.get(idx) else {
        return false;
    };
    if span.title_va == 0 || span.len_bytes == 0 || is_index_only_format(span.dxgi_fmt) {
        return false;
    }
    let uv_va = spans.get(uv_idx).map_or(0, |u| u.title_va);
    let has_distinct_pos = spans.iter().enumerate().any(|(i, s)| {
        i != uv_idx
            && s.title_va != 0
            && s.title_va != uv_va
            && s.len_bytes > 0
            && !is_index_only_format(s.dxgi_fmt)
    });
    if has_distinct_pos && (idx == uv_idx || span.title_va == uv_va) {
        return false;
    }
    true
}

/// Maps a `Texture2D` resource's DXGI format to a concrete SRV format valid for
/// `Texture2D<float4>` sampling (`SampleLevel`).
pub(crate) fn valid_texture2d_srv_format(fmt: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match fmt {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_B8G8R8X8_TYPELESS => DXGI_FORMAT_B8G8R8X8_UNORM,
        DXGI_FORMAT_R16G16_TYPELESS => DXGI_FORMAT_R16G16_UNORM,
        DXGI_FORMAT_R8G8_TYPELESS => DXGI_FORMAT_R8G8_UNORM,
        DXGI_FORMAT_R8_TYPELESS => DXGI_FORMAT_R8_UNORM,
        DXGI_FORMAT_BC1_TYPELESS => DXGI_FORMAT_BC1_UNORM,
        DXGI_FORMAT_BC2_TYPELESS => DXGI_FORMAT_BC2_UNORM,
        DXGI_FORMAT_BC3_TYPELESS => DXGI_FORMAT_BC3_UNORM,
        DXGI_FORMAT_BC4_TYPELESS => DXGI_FORMAT_BC4_UNORM,
        DXGI_FORMAT_BC5_TYPELESS => DXGI_FORMAT_BC5_UNORM,
        DXGI_FORMAT_BC6H_TYPELESS => DXGI_FORMAT_BC6H_UF16,
        DXGI_FORMAT_BC7_TYPELESS => DXGI_FORMAT_BC7_UNORM,
        DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_A8_UNORM
        | DXGI_FORMAT_B5G6R5_UNORM
        | DXGI_FORMAT_B5G5R5A1_UNORM
        | DXGI_FORMAT_B4G4R4A4_UNORM
        | DXGI_FORMAT_R9G9B9E5_SHAREDEXP
        | DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => fmt,
        _ => return None,
    })
}

/// Validates that `desc` can safely back a `D3D12_SRV_DIMENSION_TEXTURE2D`
/// `Texture2D<float4>` SRV (non-array, non-MSAA, shader-readable, valid format).
pub(crate) fn validate_texture2d_srv_desc(desc: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.DepthOrArraySize != 1
        || desc.SampleDesc.Count != 1
        || (desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0) != 0
        || (desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0) != 0
    {
        return None;
    }
    valid_texture2d_srv_format(desc.Format)
}

/// Computes clamped `(most_detailed_mip, mip_levels, shader_4_component_mapping)`
/// for creating a bake `Texture2D` SRV from an [`AlphaSource`].
pub(crate) fn alpha_tex_srv_params(total_mips: u32, requested_mip: u32, mapping: u32) -> (u32, u32, u32) {
    let total = total_mips.max(1);
    let mip = requested_mip.min(total - 1);
    let levels = total - mip;
    let valid_mapping = mapping != 0
        && (mapping & !0x1fff) == 0
        && (mapping & 0x1000) != 0
        && (0..4).all(|c| ((mapping >> (c * 3)) & 7) <= 5);
    let swizzle = if valid_mapping {
        mapping
    } else {
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING
    };
    (mip, levels, swizzle)
}

struct RegisteredSource {
    source: AlphaSource,
    baked_generation: u64,
}

static SOURCES: Mutex<Option<HashMap<(u64, u32), RegisteredSource>>> = Mutex::new(None);

const SPAN_CHUNK_MAX: usize = 128;

struct SpanChunk {
    min_start: u64,
    max_end: u64,
    prefix_max_end: u64,
    /// Sorted by `start`: `(start, end, key, pos_stride)`.
    entries: Vec<(u64, u64, u64, u32)>,
}

struct VertexRegistry {
    map: HashMap<u64, AlphaSource>,
    spans: BTreeMap<u64, (u64, u64, u32)>,
    /// Chunked sorted span index with per-chunk `prefix_max_end`.
    /// Updates touch one <=128-entry chunk (~100 ns) with zero full 16k-entry rebuilds.
    span_chunks: Vec<SpanChunk>,
    order: VecDeque<u64>,
    pending_rebuilds: VecDeque<u64>,
    pending_set: HashSet<u64>,
}

impl VertexRegistry {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            spans: BTreeMap::new(),
            span_chunks: Vec::new(),
            order: VecDeque::new(),
            pending_rebuilds: VecDeque::new(),
            pending_set: HashSet::new(),
        }
    }

    #[inline]
    fn recompute_chunk_prefixes(&mut self, from: usize) {
        let mut running = if from == 0 {
            0
        } else {
            self.span_chunks[from - 1].prefix_max_end
        };
        for chunk in &mut self.span_chunks[from..] {
            if chunk.max_end > running {
                running = chunk.max_end;
            }
            chunk.prefix_max_end = running;
        }
    }

    fn span_index_upsert(&mut self, start: u64, end: u64, key: u64, pos_stride: u32) {
        if self.span_chunks.is_empty() {
            self.span_chunks.push(SpanChunk {
                min_start: start,
                max_end: end,
                prefix_max_end: end,
                entries: vec![(start, end, key, pos_stride)],
            });
            return;
        }
        let ci = self
            .span_chunks
            .partition_point(|c| c.min_start <= start)
            .saturating_sub(1);
        let chunk = &mut self.span_chunks[ci];
        let old_max = chunk.max_end;
        match chunk.entries.binary_search_by_key(&start, |e| e.0) {
            Ok(ei) => {
                let prev = chunk.entries[ei];
                if prev == (start, end, key, pos_stride) {
                    return;
                }
                chunk.entries[ei] = (start, end, key, pos_stride);
                if end >= chunk.max_end {
                    chunk.max_end = end;
                } else if prev.1 == old_max {
                    chunk.max_end = chunk.entries.iter().map(|e| e.1).max().unwrap_or(0);
                }
            }
            Err(ei) => {
                chunk.entries.insert(ei, (start, end, key, pos_stride));
                if start < chunk.min_start {
                    chunk.min_start = start;
                }
                if end > chunk.max_end {
                    chunk.max_end = end;
                }
            }
        }
        let new_max = chunk.max_end;
        if chunk.entries.len() > SPAN_CHUNK_MAX {
            let mid = chunk.entries.len() / 2;
            let right_entries = chunk.entries.split_off(mid);
            let left_max = chunk.entries.iter().map(|e| e.1).max().unwrap_or(0);
            let right_min = right_entries[0].0;
            let right_max = right_entries.iter().map(|e| e.1).max().unwrap_or(0);
            chunk.max_end = left_max;
            let right = SpanChunk {
                min_start: right_min,
                max_end: right_max,
                prefix_max_end: 0,
                entries: right_entries,
            };
            self.span_chunks.insert(ci + 1, right);
            self.recompute_chunk_prefixes(ci);
        } else if new_max != old_max {
            self.recompute_chunk_prefixes(ci);
        }
    }

    fn span_index_remove(&mut self, start: u64) {
        if self.span_chunks.is_empty() {
            return;
        }
        let ci = self
            .span_chunks
            .partition_point(|c| c.min_start <= start)
            .saturating_sub(1);
        let (removed_empty, max_changed) = {
            let chunk = &mut self.span_chunks[ci];
            let Ok(ei) = chunk.entries.binary_search_by_key(&start, |e| e.0) else {
                return;
            };
            let prev = chunk.entries.remove(ei);
            if chunk.entries.is_empty() {
                (true, true)
            } else {
                if ei == 0 {
                    chunk.min_start = chunk.entries[0].0;
                }
                let old_max = chunk.max_end;
                if prev.1 == old_max {
                    chunk.max_end = chunk.entries.iter().map(|e| e.1).max().unwrap_or(0);
                }
                (false, chunk.max_end != old_max)
            }
        };
        if removed_empty {
            self.span_chunks.remove(ci);
            if ci < self.span_chunks.len() {
                self.recompute_chunk_prefixes(ci);
            }
        } else if max_changed {
            self.recompute_chunk_prefixes(ci);
        }
    }

    #[inline]
    fn find_first_span(&self, va: u64) -> Option<(u64, u64)> {
        let upper = self.span_chunks.partition_point(|c| c.min_start <= va);
        for chunk in self.span_chunks[..upper].iter().rev() {
            if chunk.prefix_max_end <= va {
                break;
            }
            if chunk.max_end <= va {
                continue;
            }
            let e_upper = chunk.entries.partition_point(|e| e.0 <= va);
            for &(start, end, _, _) in chunk.entries[..e_upper].iter().rev() {
                if va < end {
                    return Some((start, end));
                }
            }
        }
        None
    }
}

static OMM_SPAN_CHUNKS_WALKED: AtomicU64 = AtomicU64::new(0);
static VERTEX_SOURCES: Mutex<Option<VertexRegistry>> = Mutex::new(None);

pub(super) fn p78_omm_prof_summary() -> u64 {
    OMM_SPAN_CHUNKS_WALKED.load(Ordering::Relaxed)
}

struct BakeCounts {
    dispatched: AtomicU64,
    skipped_cached: AtomicU64,
    failed: AtomicU64,
    deferred_rebuilds: AtomicU64,
    tier0_checked: AtomicU64,
    tier0_opaque_promoted: AtomicU64,
    tier0_kept_non_opaque: AtomicU64,
    tier0_guard_blocked: AtomicU64,
    tier0_hit_records_synced: AtomicU64,
    tier0_leaf_scanned: AtomicU64,
    tier0_leaf_bit_hist: [AtomicU64; 8],
    tier0_leaf_zero_geoms: AtomicU64,
    tier0_leaf_all_opaque: AtomicU64,
    tier0_leaf_all_non_opaque: AtomicU64,
    tier0_leaf_mixed: AtomicU64,
    tier0_leaf_oob_gi: AtomicU64,
    /// Ada+ (`omm_enabled`) per-triangle OMM arrays committed via `commit_prepared`.
    /// Decoupled from RTX 3080 Ti Tier-0 whole-geometry `FLAG_OPAQUE` promotion.
    per_tri_omm_built: AtomicU64,
    /// Stage-0 match & deferred-rehydrate diagnostics (`NS3-4.2`).
    match_checked: AtomicU64,
    match_hit: AtomicU64,
    match_miss_no_source: AtomicU64,
    match_miss_span_uv: AtomicU64,
    match_miss_guard: AtomicU64,
    match_miss_fit: AtomicU64,
    rehydrate_enrolled: AtomicU64,
    /// Stage-0 `grcRtHitRecord` direct-registration diagnostics (`NS3-4.2` Option A).
    hitrec_table_captured: AtomicU64,
    hitrec_resolved: AtomicU64,
    hitrec_rejected_flags: AtomicU64,
    hitrec_rej_flags0: AtomicU64,
    hitrec_rej_flags1: AtomicU64,
    hitrec_rej_thresh: AtomicU64,
    hitrec_rej_classify: AtomicU64,
    hitrec_missing_view: AtomicU64,
    hitrec_gpu_owned: AtomicU64,
    hitrec_needs_uv_xform: AtomicU64,
}

static BAKE_COUNTS: BakeCounts = BakeCounts {
    dispatched: AtomicU64::new(0),
    skipped_cached: AtomicU64::new(0),
    failed: AtomicU64::new(0),
    deferred_rebuilds: AtomicU64::new(0),
    tier0_checked: AtomicU64::new(0),
    tier0_opaque_promoted: AtomicU64::new(0),
    tier0_kept_non_opaque: AtomicU64::new(0),
    tier0_guard_blocked: AtomicU64::new(0),
    tier0_hit_records_synced: AtomicU64::new(0),
    tier0_leaf_scanned: AtomicU64::new(0),
    tier0_leaf_bit_hist: [const { AtomicU64::new(0) }; 8],
    tier0_leaf_zero_geoms: AtomicU64::new(0),
    tier0_leaf_all_opaque: AtomicU64::new(0),
    tier0_leaf_all_non_opaque: AtomicU64::new(0),
    tier0_leaf_mixed: AtomicU64::new(0),
    tier0_leaf_oob_gi: AtomicU64::new(0),
    per_tri_omm_built: AtomicU64::new(0),
    match_checked: AtomicU64::new(0),
    match_hit: AtomicU64::new(0),
    match_miss_no_source: AtomicU64::new(0),
    match_miss_span_uv: AtomicU64::new(0),
    match_miss_guard: AtomicU64::new(0),
    match_miss_fit: AtomicU64::new(0),
    rehydrate_enrolled: AtomicU64::new(0),
    hitrec_table_captured: AtomicU64::new(0),
    hitrec_resolved: AtomicU64::new(0),
    hitrec_rejected_flags: AtomicU64::new(0),
    hitrec_rej_flags0: AtomicU64::new(0),
    hitrec_rej_flags1: AtomicU64::new(0),
    hitrec_rej_thresh: AtomicU64::new(0),
    hitrec_rej_classify: AtomicU64::new(0),
    hitrec_missing_view: AtomicU64::new(0),
    hitrec_gpu_owned: AtomicU64::new(0),
    hitrec_needs_uv_xform: AtomicU64::new(0),
};

/// Snapshot of dehydrated leaf-flag histogram counters collected by
/// `rt::promote_opaque_from_leaves` (Stage 0 `V7-A5` / `GPU-1` diagnostic).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tier0LeafDiag {
    pub(crate) leaves_scanned: u64,
    pub(crate) bit_hist: [u64; 8],
    pub(crate) zero_geoms: u64,
    pub(crate) all_opaque_geoms: u64,
    pub(crate) all_non_opaque_geoms: u64,
    pub(crate) mixed_geoms: u64,
    pub(crate) oob_gi: u64,
}

/// Flushes batch-local dehydrated leaf-flag histogram deltas in one relaxed pass
/// per rehydrated BLAS (zero atomic contention per leaf).
pub(crate) fn record_tier0_leaf_diag(diag: Tier0LeafDiag) {
    if diag.leaves_scanned != 0 {
        BAKE_COUNTS.tier0_leaf_scanned.fetch_add(diag.leaves_scanned, Ordering::Relaxed);
        for (slot, &count) in BAKE_COUNTS.tier0_leaf_bit_hist.iter().zip(&diag.bit_hist) {
            if count != 0 {
                slot.fetch_add(count, Ordering::Relaxed);
            }
        }
    }
    if diag.zero_geoms != 0 {
        BAKE_COUNTS.tier0_leaf_zero_geoms.fetch_add(diag.zero_geoms, Ordering::Relaxed);
    }
    if diag.all_opaque_geoms != 0 {
        BAKE_COUNTS.tier0_leaf_all_opaque.fetch_add(diag.all_opaque_geoms, Ordering::Relaxed);
    }
    if diag.all_non_opaque_geoms != 0 {
        BAKE_COUNTS.tier0_leaf_all_non_opaque.fetch_add(diag.all_non_opaque_geoms, Ordering::Relaxed);
    }
    if diag.mixed_geoms != 0 {
        BAKE_COUNTS.tier0_leaf_mixed.fetch_add(diag.mixed_geoms, Ordering::Relaxed);
    }
    if diag.oob_gi != 0 {
        BAKE_COUNTS.tier0_leaf_oob_gi.fetch_add(diag.oob_gi, Ordering::Relaxed);
    }
}

/// Snapshot of live dehydrated leaf-flag histogram counters.
pub(crate) fn tier0_leaf_diag() -> Tier0LeafDiag {
    Tier0LeafDiag {
        leaves_scanned: BAKE_COUNTS.tier0_leaf_scanned.load(Ordering::Relaxed),
        bit_hist: std::array::from_fn(|i| BAKE_COUNTS.tier0_leaf_bit_hist[i].load(Ordering::Relaxed)),
        zero_geoms: BAKE_COUNTS.tier0_leaf_zero_geoms.load(Ordering::Relaxed),
        all_opaque_geoms: BAKE_COUNTS.tier0_leaf_all_opaque.load(Ordering::Relaxed),
        all_non_opaque_geoms: BAKE_COUNTS.tier0_leaf_all_non_opaque.load(Ordering::Relaxed),
        mixed_geoms: BAKE_COUNTS.tier0_leaf_mixed.load(Ordering::Relaxed),
        oob_gi: BAKE_COUNTS.tier0_leaf_oob_gi.load(Ordering::Relaxed),
    }
}

/// Snapshot of live Tier-0 Stage 0 counters:
/// `(tier0_checked, tier0_promoted, tier0_kept_non_opaque, tier0_guard_blocked)`.
pub(crate) fn tier0_counts() -> (u64, u64, u64, u64) {
    (
        BAKE_COUNTS.tier0_checked.load(Ordering::Relaxed),
        BAKE_COUNTS.tier0_opaque_promoted.load(Ordering::Relaxed),
        BAKE_COUNTS.tier0_kept_non_opaque.load(Ordering::Relaxed),
        BAKE_COUNTS.tier0_guard_blocked.load(Ordering::Relaxed),
    )
}

/// Snapshot of live Tier-0 `grcRtHitRecord` sync counter (`FN2-GFX.5`).
#[inline]
pub(crate) fn tier0_hit_records_synced() -> u64 {
    BAKE_COUNTS.tier0_hit_records_synced.load(Ordering::Relaxed)
}

/// Always-on Stage 0 Tier-0 counter tuple:
/// `(tier0_promoted, tier0_hit_records_synced, tier0_non_opaque_kept)`.
#[inline]
pub(crate) fn tier0_stage0_counts() -> (u64, u64, u64) {
    (
        BAKE_COUNTS.tier0_opaque_promoted.load(Ordering::Relaxed),
        BAKE_COUNTS.tier0_hit_records_synced.load(Ordering::Relaxed),
        BAKE_COUNTS.tier0_kept_non_opaque.load(Ordering::Relaxed),
    )
}

/// Ada+ (`omm_enabled`) per-triangle OMM arrays built and committed since start.
/// Returns `0` on Tier-0-only hosts (e.g., Ampere RTX 3080 Ti) where 4-state OMM is off.
#[inline]
pub(crate) fn per_tri_omm_built() -> u64 {
    BAKE_COUNTS.per_tri_omm_built.load(Ordering::Relaxed)
}

/// Result of resolving an [`AlphaSource`] for a BLAS geometry vertex buffer (`NS3-4.2`).
pub(crate) enum MatchResult {
    Hit(AlphaSource),
    MissNoSource,
    MissSpanUv,
}

#[inline]
pub(crate) fn note_match_guard() {
    BAKE_COUNTS.match_miss_guard.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_match_fit() {
    BAKE_COUNTS.match_miss_fit.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_rehydrate_enrolled() {
    BAKE_COUNTS.rehydrate_enrolled.fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of Stage-0 OMM match & enrollment counters:
/// `(checked, hit, miss_no_source, miss_span_uv, miss_guard, miss_fit, rehydrate_enrolled)`.
#[inline]
pub(crate) fn match_stage0_counts() -> (u64, u64, u64, u64, u64, u64, u64) {
    (
        BAKE_COUNTS.match_checked.load(Ordering::Relaxed),
        BAKE_COUNTS.match_hit.load(Ordering::Relaxed),
        BAKE_COUNTS.match_miss_no_source.load(Ordering::Relaxed),
        BAKE_COUNTS.match_miss_span_uv.load(Ordering::Relaxed),
        BAKE_COUNTS.match_miss_guard.load(Ordering::Relaxed),
        BAKE_COUNTS.match_miss_fit.load(Ordering::Relaxed),
        BAKE_COUNTS.rehydrate_enrolled.load(Ordering::Relaxed),
    )
}

/// Snapshot of Stage-0 `grcRtHitRecord` direct-registration counters:
/// `(table_captured, resolved, rejected_flags, missing_view, needs_uv_xform)`.
#[inline]
pub(crate) fn hitrec_stage0_counts() -> (u64, u64, u64, u64, u64) {
    (
        BAKE_COUNTS.hitrec_table_captured.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_resolved.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_rejected_flags.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_missing_view.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_needs_uv_xform.load(Ordering::Relaxed),
    )
}

/// Snapshot of the 4 mutually-exclusive `omm_hitrec_rejected_flags` sub-counters:
/// `(rej_flags0, rej_flags1, rej_thresh, rej_classify)`.
#[inline]
pub(crate) fn hitrec_reject_split_counts() -> (u64, u64, u64, u64) {
    (
        BAKE_COUNTS.hitrec_rej_flags0.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_rej_flags1.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_rej_thresh.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_rej_classify.load(Ordering::Relaxed),
    )
}

// ---- `NS3-4.2` Option A: RAGE 116-byte `grcRtHitRecord` direct registration ----

/// Stride in bytes of one RAGE `grcRtHitRecord` entry (`6d7fe7745ab9c6d8` & `RTShadowTrace32*`).
pub(crate) const HIT_RECORD_BYTES: usize = 116;
/// `grcRtHitRecord::flags1` (`+4`) bit 5: shadow-card / console decision override.
pub(crate) const HIT_RECORD_FLAG1_SHADOW_CARD: u32 = HIT_RECORD_SHADOW_CARD_FLAGS1_BIT;
/// `grcRtHitRecord::flags1` (`+4`) bit 6: swap triangle corners `0 <-> 2`.
pub(crate) const HIT_RECORD_FLAG1_SWAP_CORNERS: u32 = 1 << 6;
/// `grcRtHitRecord::flags0` (`+0`) non-standard / reject mask (`0x3DA00 | 0x200`).
pub(crate) const HIT_RECORD_REJECT_FLAGS0_MASK: u32 = HIT_RECORD_SHADOW_CARD_FLAGS0_MASK | 0x200;
/// `InstanceContributionToHitGroupIndex` low 14-bit mask matching `rayquery.rs`.
pub(crate) const HIT_RECORD_CONTRIB_MASK: u32 = 0x3FFF;
/// 27-bit virtual view-heap slot mask matching `sun_resolve_virt_slot` in `rayquery.rs`.
pub(crate) const HIT_RECORD_SLOT_MASK: u32 = 0x07FF_FFFF;
/// Fixed mip level associated with Class-3 (`(flags0 & 7) == 3`) records.
pub(crate) const HIT_RECORD_FIXED_MIP_CLASS3: u32 = 3;

const AMBIGUOUS_CONTRIB: u32 = u32::MAX;
const MAX_HITREC_CONTRIB_ENTRIES: usize = 65_536;
const MAX_HITREC_WAKE_QUEUE: usize = 4_096;

/// Parsed fields of one 116-byte RAGE `grcRtHitRecord` (`rayquery.rs:2045-2295`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HitRecord {
    pub(crate) flags0: u32,
    pub(crate) flags1: u32,
    pub(crate) mesh_slot: u32,
    pub(crate) uv_slot: u32,
    pub(crate) tex_slot: u32,
    /// `(scale_x, scale_y, offset_x, offset_y)` at `+68..+84`.
    pub(crate) uv_fit: [f32; 4],
    /// Alpha test threshold at `+84` (`alpha >= threshold` is opaque).
    pub(crate) alpha_threshold: f32,
}

#[inline]
fn read_le_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let s = bytes.get(off..end)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
fn read_le_f32(bytes: &[u8], off: usize) -> Option<f32> {
    read_le_u32(bytes, off).map(f32::from_bits)
}

/// Pure bitwise IEEE-754 check for strictly finite, non-zero `f32` (zero `isfinite()`).
#[inline]
const fn f32_bits_finite_nonzero(bits: u32) -> bool {
    (bits & 0x7F80_0000) != 0x7F80_0000 && (bits & 0x7FFF_FFFF) != 0
}

/// Pure bitwise IEEE-754 check for `0.0 < value < 1.0` (rejects NaN, Inf, `<= 0.0`, `>= 1.0`).
#[inline]
const fn f32_bits_in_open_unit_interval(bits: u32) -> bool {
    bits.wrapping_sub(1) < 0x3F80_0000u32.wrapping_sub(1)
}

/// Pure bitwise IEEE-754 check for `0.0 < value` (matches `rayquery.rs:2065`).
#[inline]
const fn f32_bits_strictly_positive(bits: u32) -> bool {
    bits.wrapping_sub(1) < 0x7F80_0000
}

/// Parses a single 116-byte `grcRtHitRecord` with strict bounds checks and zero panics.
pub(crate) fn parse_hit_record(bytes: &[u8]) -> Option<HitRecord> {
    if bytes.len() < HIT_RECORD_BYTES {
        return None;
    }
    Some(HitRecord {
        flags0: read_le_u32(bytes, 0)?,
        flags1: read_le_u32(bytes, 4)?,
        mesh_slot: read_le_u32(bytes, 12)? & HIT_RECORD_SLOT_MASK,
        uv_slot: read_le_u32(bytes, 16)? & HIT_RECORD_SLOT_MASK,
        tex_slot: read_le_u32(bytes, 52)? & HIT_RECORD_SLOT_MASK,
        uv_fit: [
            read_le_f32(bytes, 68)?,
            read_le_f32(bytes, 72)?,
            read_le_f32(bytes, 76)?,
            read_le_f32(bytes, 80)?,
        ],
        alpha_threshold: read_le_f32(bytes, 84)?,
    })
}

impl HitRecord {
    #[inline]
    pub(crate) const fn flags(&self) -> HitRecordFlags {
        HitRecordFlags::new(self.flags0, self.flags1)
    }

    #[inline]
    pub(crate) const fn swap_corners(&self) -> bool {
        (self.flags1 & HIT_RECORD_FLAG1_SWAP_CORNERS) != 0
    }

    #[inline]
    pub(crate) const fn is_class3(&self) -> bool {
        (self.flags0 & HIT_RECORD_CLASS_MASK) == HIT_RECORD_CLASS_TRANSPARENT
    }

    #[inline]
    pub(crate) const fn is_rejected_flags(&self) -> bool {
        (self.flags0 & HIT_RECORD_REJECT_FLAGS0_MASK) != 0
            || (self.flags1 & HIT_RECORD_FLAG1_SHADOW_CARD) != 0
    }

    #[inline]
    pub(crate) const fn fixed_mip(&self) -> u32 {
        if self.is_class3() && (self.flags1 & HIT_RECORD_FLAG1_SHADOW_CARD) == 0 {
            HIT_RECORD_FIXED_MIP_CLASS3
        } else {
            0
        }
    }

    #[inline]
    pub(crate) const fn has_positive_threshold(&self) -> bool {
        f32_bits_strictly_positive(self.alpha_threshold.to_bits())
    }

    #[inline]
    pub(crate) const fn has_unit_interval_threshold(&self) -> bool {
        f32_bits_in_open_unit_interval(self.alpha_threshold.to_bits())
    }

    /// True iff `uv_fit` is identity `(1, 1, 0, 0)`, which the unmodified shipped
    /// OMM bake shader (`SHIPPED_BAKE`) reproduces identically.
    #[inline]
    pub(crate) fn is_identity_uv_fit(&self) -> bool {
        const EPS: f32 = 1e-6;
        (self.uv_fit[0] - 1.0).abs() <= EPS
            && (self.uv_fit[1] - 1.0).abs() <= EPS
            && self.uv_fit[2].abs() <= EPS
            && self.uv_fit[3].abs() <= EPS
    }
}

/// Parsed raw `uv_slot` stream header (`+12` descriptor word + optional `+124` snorm16 scale).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RawUvStreamHeader {
    pub(crate) fmt: u32,
    pub(crate) uv_format: bake::UvFormat,
    pub(crate) elem_bytes: u32,
    pub(crate) stride: u32,
    pub(crate) ubase: u32,
    pub(crate) snorm16_scale: f32,
}

impl RawUvStreamHeader {
    #[inline]
    pub(crate) fn has_unit_snorm_scale(&self) -> bool {
        if self.uv_format != bake::UvFormat::I16Snorm2 {
            return true;
        }
        (self.snorm16_scale - 1.0).abs() <= 1e-6
    }

    /// Minimum byte span required inside the raw `uv_slot` buffer for `vertex_count` vertices.
    #[inline]
    pub(crate) fn required_data_bytes(&self, vertex_count: u32) -> Option<u64> {
        if vertex_count == 0 || self.stride == 0 {
            return None;
        }
        let last = u64::from(vertex_count - 1);
        last.checked_mul(u64::from(self.stride))
            .and_then(|v| v.checked_add(u64::from(self.elem_bytes)))
    }
}

/// Parses raw `uv_slot` stream header dword at `+12` (and `f32` scale at `+124` for
/// `snorm16x2` streams when `fmt != 2`), matching `rayquery.rs:2190-2240`.
pub(crate) fn parse_raw_uv_header(bytes: &[u8]) -> Option<RawUvStreamHeader> {
    let w = read_le_u32(bytes, 12)?;
    let fmt = w & 15;
    let stride = (w >> 3) & 60;
    let ubase = (w >> 7) & 0x01FF_FFFC;
    let (uv_format, elem_bytes, snorm16_scale) = if fmt == 2 {
        (bake::UvFormat::F32x2, 8u32, 1.0f32)
    } else {
        let scale_bits = read_le_u32(bytes, 124)?;
        if !f32_bits_finite_nonzero(scale_bits) {
            return None;
        }
        (bake::UvFormat::I16Snorm2, 4u32, f32::from_bits(scale_bits))
    };
    if stride == 0 || stride < elem_bytes || !stride.is_multiple_of(4) {
        return None;
    }
    Some(RawUvStreamHeader {
        fmt,
        uv_format,
        elem_bytes,
        stride,
        ubase,
        snorm16_scale,
    })
}

/// Locates the `(table_slot, table_offset_dwords)` of RAGE's 116-byte `grcRtHitRecord`
/// SRV table inside a ray-hit lookup shader's `table_used` list (requires both
/// a 68-byte and a 116-byte `Srv`, matching `pipeline/host.rs::ended_entries`).
/// Keeps raw `table_offset_dwords` so callers compute `table_va + offset * 4`
/// accurately even when `table_offset_dwords` is not a multiple of 8.
pub(crate) fn find_hit_record_table_entry(table_used: &[larp_shader::UsedResource]) -> Option<(u8, u32)> {
    let has_68 = table_used
        .iter()
        .any(|u| u.kind == larp_shader::ResourceType::Srv && u.stride == 68);
    if !has_68 {
        return None;
    }
    table_used
        .iter()
        .find(|u| u.kind == larp_shader::ResourceType::Srv && u.stride == HIT_RECORD_BYTES as u32)
        .map(|u| (u.slot, u.table_offset_dwords))
}

#[derive(Clone)]
struct HitRecordTableSnapshot {
    table_va: u64,
    table_len: u64,
    heap_start: u64,
    heap_shift: u32,
    heap_span: u64,
    srv_heap: ID3D12DescriptorHeap,
}

// SAFETY: `ID3D12DescriptorHeap` is free-threaded; all other fields are POD values.
unsafe impl Send for HitRecordTableSnapshot {}
// SAFETY: same as `Send`.
unsafe impl Sync for HitRecordTableSnapshot {}

impl HitRecordTableSnapshot {
    #[inline]
    fn slot_to_handle(&self, slot: u32) -> Option<u64> {
        let off = u64::from(slot).checked_shl(self.heap_shift)?;
        (off < self.heap_span)
            .then(|| self.heap_start.checked_add(off))
            .flatten()
    }

    #[inline]
    fn record_va(&self, index: u32) -> Option<u64> {
        let byte_off = u64::from(index).checked_mul(HIT_RECORD_BYTES as u64)?;
        let end = byte_off.checked_add(HIT_RECORD_BYTES as u64)?;
        (end <= self.table_len)
            .then(|| self.table_va.checked_add(byte_off))
            .flatten()
    }
}

struct HitRecRegistry {
    table: Option<HitRecordTableSnapshot>,
    contrib_by_blas: HashMap<u64, u32>,
    wake_dests: VecDeque<u64>,
    wake_seen: HashSet<u64>,
}

impl HitRecRegistry {
    fn new() -> Self {
        Self {
            table: None,
            contrib_by_blas: HashMap::new(),
            wake_dests: VecDeque::new(),
            wake_seen: HashSet::new(),
        }
    }
}

static HITREC_STATE: Mutex<Option<HitRecRegistry>> = Mutex::new(None);
static HITREC_TABLE_READY: AtomicBool = AtomicBool::new(false);
static HITREC_CONTRIB_COUNT: AtomicUsize = AtomicUsize::new(0);
static HITREC_WAKE_COUNT: AtomicUsize = AtomicUsize::new(0);
static HITREC_LAST_TABLE_VA: AtomicU64 = AtomicU64::new(0);
static HITREC_LAST_TABLE_LEN: AtomicU64 = AtomicU64::new(0);
static HITREC_LAST_HEAP_START: AtomicU64 = AtomicU64::new(0);
static HITREC_XFORM_SAMPLES: AtomicUsize = AtomicUsize::new(0);
static HITREC_REJ_SAMPLES: AtomicU32 = AtomicU32::new(0);
static TIER0_GUARD_SAMPLES: AtomicU32 = AtomicU32::new(0);
static TIER0_PROMO_GUARD_SAMPLES: AtomicU32 = AtomicU32::new(0);

/// Captures RAGE's 116-byte `grcRtHitRecord` table SRV range and the bound title
/// view-heap geometry (pure value + COM ref — never retains a raw `Heap` pointer).
pub(crate) fn capture_hit_record_table(
    table_va: u64,
    table_len: u64,
    heap_start: u64,
    heap_shift: u32,
    heap_span: u64,
    srv_heap: ID3D12DescriptorHeap,
) -> bool {
    if table_va == 0
        || table_len < HIT_RECORD_BYTES as u64
        || heap_start == 0
        || heap_span == 0
        || heap_shift >= 32
    {
        return false;
    }
    if HITREC_LAST_TABLE_VA.load(Ordering::Relaxed) == table_va
        && HITREC_LAST_TABLE_LEN.load(Ordering::Relaxed) == table_len
        && HITREC_LAST_HEAP_START.load(Ordering::Relaxed) == heap_start
    {
        return false;
    }
    let mut guard = HITREC_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(HitRecRegistry::new);
    let was_none = reg.table.is_none();
    reg.table = Some(HitRecordTableSnapshot {
        table_va,
        table_len,
        heap_start,
        heap_shift,
        heap_span,
        srv_heap,
    });
    HITREC_LAST_TABLE_VA.store(table_va, Ordering::Relaxed);
    HITREC_LAST_TABLE_LEN.store(table_len, Ordering::Relaxed);
    HITREC_LAST_HEAP_START.store(heap_start, Ordering::Relaxed);
    HITREC_TABLE_READY.store(true, Ordering::Release);
    BAKE_COUNTS.hitrec_table_captured.fetch_add(1, Ordering::Relaxed);
    if was_none && !reg.contrib_by_blas.is_empty() {
        let existing: Vec<u64> = reg
            .contrib_by_blas
            .iter()
            .filter_map(|(&d, &c)| (c != AMBIGUOUS_CONTRIB).then_some(d))
            .take(MAX_HITREC_WAKE_QUEUE)
            .collect();
        for d in existing {
            if reg.wake_dests.len() >= MAX_HITREC_WAKE_QUEUE {
                break;
            }
            if reg.wake_seen.insert(d) {
                reg.wake_dests.push_back(d);
            }
        }
        HITREC_WAKE_COUNT.store(reg.wake_dests.len(), Ordering::Relaxed);
    }
    true
}

fn record_blas_contrib_into(reg: &mut HitRecRegistry, entries: &[(u64, u32)]) -> usize {
    let mut added = 0usize;
    let table_ready = reg.table.is_some();
    for &(blas_dest, raw_contrib) in entries {
        if blas_dest == 0 {
            continue;
        }
        let contrib = raw_contrib & HIT_RECORD_CONTRIB_MASK;
        match reg.contrib_by_blas.get_mut(&blas_dest) {
            Some(cur) => {
                if *cur != contrib && *cur != AMBIGUOUS_CONTRIB {
                    *cur = AMBIGUOUS_CONTRIB;
                }
            }
            None => {
                if reg.contrib_by_blas.len() >= MAX_HITREC_CONTRIB_ENTRIES {
                    break;
                }
                reg.contrib_by_blas.insert(blas_dest, contrib);
                added += 1;
                if table_ready
                    && reg.wake_dests.len() < MAX_HITREC_WAKE_QUEUE
                    && reg.wake_seen.insert(blas_dest)
                {
                    reg.wake_dests.push_back(blas_dest);
                }
            }
        }
    }
    added
}

/// Records TLAS `(blas_dest, InstanceContributionToHitGroupIndex)` pairs.
/// Conflicting contributions for the same shared BLAS are marked ambiguous
/// (fail-closed) so the wrong material record is never applied.
pub(crate) fn record_blas_contrib_batch(entries: &[(u64, u32)]) {
    if entries.is_empty() {
        return;
    }
    let mut guard = HITREC_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(HitRecRegistry::new);
    if record_blas_contrib_into(reg, entries) != 0 {
        HITREC_CONTRIB_COUNT.store(reg.contrib_by_blas.len(), Ordering::Relaxed);
        HITREC_WAKE_COUNT.store(reg.wake_dests.len(), Ordering::Relaxed);
    }
}

/// Lock-free check for whether a hit-record table and any TLAS contrib mapping exist.
#[inline(always)]
pub(crate) fn has_hitrec_ready() -> bool {
    HITREC_TABLE_READY.load(Ordering::Acquire) && HITREC_CONTRIB_COUNT.load(Ordering::Relaxed) > 0
}

/// Lock-free check for whether `drain_hitrec_wake_dests` has pending BLAS wakes.
#[inline(always)]
pub(crate) fn hitrec_wake_count() -> usize {
    HITREC_WAKE_COUNT.load(Ordering::Relaxed)
}

/// Drains up to `max` BLAS destinations that just gained both a hit-record table
/// and a TLAS `contrib_lo` mapping (each destination is woken at most once).
pub(crate) fn drain_hitrec_wake_dests(max: usize) -> Vec<u64> {
    if max == 0 || hitrec_wake_count() == 0 {
        return Vec::new();
    }
    let mut guard = HITREC_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_mut() else {
        return Vec::new();
    };
    let n = max.min(reg.wake_dests.len());
    let out: Vec<u64> = reg.wake_dests.drain(..n).collect();
    HITREC_WAKE_COUNT.store(reg.wake_dests.len(), Ordering::Relaxed);
    out
}

/// Snapshot check for whether `dest` currently has an unambiguous `contrib_lo`.
pub(crate) fn has_hitrec_for_blas(dest: u64) -> bool {
    if !has_hitrec_ready() || dest == 0 {
        return false;
    }
    let guard = HITREC_STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .and_then(|r| r.contrib_by_blas.get(&dest).copied())
        .is_some_and(|c| c != AMBIGUOUS_CONTRIB)
}

/// Outcome of resolving `(dest, geometry_index)` directly against RAGE's captured
/// 116-byte `grcRtHitRecord` table.
pub(crate) enum HitRecResolve {
    /// No table bound yet or no unambiguous TLAS contribution for `dest`:
    /// fall back cleanly to `source_for_vertex_checked`.
    Unavailable,
    /// Valid, bake-compatible `AlphaSource` ready for `register_alpha_source`.
    Hit(AlphaSource, HitRecord),
    /// Record carries reject/guard flags (`0x3DA00 | 0x200`, `flags1 & 0x20`,
    /// Class-3 unguarded under `SHIPPED_BAKE`, or non-unit-interval threshold).
    RejectedFlags(HitRecordFlags),
    /// Valid record whose `uv_fit != (1,1,0,0)` or `snorm16_scale != 1.0` requires
    /// extending `BakeConstants` / the bake shader before baking faithfully.
    NeedsUvXform(HitRecordFlags),
    /// Record read failed/OOB or referenced UV/texture view was unbacked/unready.
    MissingView,
}

#[cold]
#[inline(never)]
fn log_hitrec_xform_sample_once(dest: u64, geom: u32, rec: &HitRecord, hdr: &RawUvStreamHeader) {
    let sample = HITREC_XFORM_SAMPLES.fetch_add(1, Ordering::Relaxed);
    if sample >= 4 {
        return;
    }
    tracing::info!(
        sample,
        dest = format_args!("{dest:#x}"),
        geom,
        flags0 = format_args!("{:#x}", rec.flags0),
        flags1 = format_args!("{:#x}", rec.flags1),
        swap = rec.swap_corners(),
        uv_fmt = hdr.fmt,
        uv_stride = hdr.stride,
        uv_ubase = hdr.ubase,
        snorm16_scale = hdr.snorm16_scale,
        uv_fit = ?rec.uv_fit,
        threshold = rec.alpha_threshold,
        "rt::omm: grcRtHitRecord requires UV scale/offset support beyond SHIPPED_BAKE (fail-closed)"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitRecRejectReason {
    Flags0,
    Flags1,
    Threshold,
    Classify,
}

impl HitRecRejectReason {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Flags0 => "rej_flags0",
            Self::Flags1 => "rej_flags1",
            Self::Threshold => "rej_thresh",
            Self::Classify => "rej_classify",
        }
    }
}

/// Evaluates the 4 mutually-exclusive `resolve_hit_record_alpha_source` reject
/// conditions in priority order so `rej_flags0 + rej_flags1 + rej_thresh +
/// rej_classify == hitrec_rejected_flags`.
#[inline]
const fn classify_hitrec_reject(rec: &HitRecord) -> Option<HitRecRejectReason> {
    if (rec.flags0 & HIT_RECORD_REJECT_FLAGS0_MASK) != 0 {
        Some(HitRecRejectReason::Flags0)
    } else if (rec.flags1 & HIT_RECORD_FLAG1_SHADOW_CARD) != 0 {
        Some(HitRecRejectReason::Flags1)
    } else if !rec.has_unit_interval_threshold() {
        Some(HitRecRejectReason::Threshold)
    } else if !matches!(classify_hit_record(rec.flags()), OmmHitRecordPolicy::Allow) {
        Some(HitRecRejectReason::Classify)
    } else {
        None
    }
}

#[inline]
fn record_hitrec_reject(reason: HitRecRejectReason) {
    BAKE_COUNTS.hitrec_rejected_flags.fetch_add(1, Ordering::Relaxed);
    match reason {
        HitRecRejectReason::Flags0 => BAKE_COUNTS.hitrec_rej_flags0.fetch_add(1, Ordering::Relaxed),
        HitRecRejectReason::Flags1 => BAKE_COUNTS.hitrec_rej_flags1.fetch_add(1, Ordering::Relaxed),
        HitRecRejectReason::Threshold => BAKE_COUNTS.hitrec_rej_thresh.fetch_add(1, Ordering::Relaxed),
        HitRecRejectReason::Classify => BAKE_COUNTS.hitrec_rej_classify.fetch_add(1, Ordering::Relaxed),
    };
}

#[cold]
#[inline(never)]
fn log_hitrec_reject_sample_once(
    dest: u64,
    geom: u32,
    contrib: u32,
    rec_idx: u32,
    rec: &HitRecord,
    reason: HitRecRejectReason,
) {
    if HITREC_REJ_SAMPLES.load(Ordering::Relaxed) >= 8 {
        return;
    }
    let sample = HITREC_REJ_SAMPLES.fetch_add(1, Ordering::Relaxed);
    if sample >= 8 {
        return;
    }
    tracing::info!(
        sample,
        dest = format_args!("{dest:#x}"),
        geom,
        contrib,
        rec_idx,
        flags0 = format_args!("{:#x}", rec.flags0),
        flags1 = format_args!("{:#x}", rec.flags1),
        thresh = rec.alpha_threshold,
        uv_slot = rec.uv_slot,
        tex_slot = rec.tex_slot,
        mask_reason = reason.as_str(),
        "rt::omm: grcRtHitRecord rejected (fail-closed)"
    );
}

#[inline]
const fn tier0_guard_reason(flags: HitRecordFlags) -> &'static str {
    if (flags.flags1 & HIT_RECORD_SHADOW_CARD_FLAGS1_BIT) != 0 {
        "flags1_shadow_card"
    } else if (flags.flags0 & HIT_RECORD_SHADOW_CARD_FLAGS0_MASK) != 0 {
        "flags0_shadow_card"
    } else if is_class3_transparent(flags) {
        "class3_transparent"
    } else {
        "allow"
    }
}

#[cold]
#[inline(never)]
fn log_tier0_guard_blocked_once(
    counter: &AtomicU32,
    site: &'static str,
    dest: u64,
    geom: u32,
    flags: HitRecordFlags,
    classify: OmmHitRecordPolicy,
) {
    if counter.load(Ordering::Relaxed) >= 4 {
        return;
    }
    let sample = counter.fetch_add(1, Ordering::Relaxed);
    if sample >= 4 {
        return;
    }
    tracing::info!(
        sample,
        site,
        dest = format_args!("{dest:#x}"),
        geom,
        flags0 = format_args!("{:#x}", flags.flags0),
        flags1 = format_args!("{:#x}", flags.flags1),
        classify = ?classify,
        reason = tier0_guard_reason(flags),
        "rt::omm: tier0_guard_blocked"
    );
}

#[allow(clippy::too_many_arguments)]
fn hitrec_source_generation(
    uv_gpu_va: u64,
    uv_buf_bytes: u64,
    uv_stride: u32,
    uv_format: u32,
    alpha_key: usize,
    alpha_tex_ptr: usize,
    most_detailed_mip: u32,
    component_mapping: u32,
    cutoff_bits: u32,
    flags: u32,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ 0x4849_5452_4543_3136;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    mix(&mut h, uv_gpu_va);
    mix(&mut h, uv_buf_bytes);
    mix(&mut h, u64::from(uv_stride) | (u64::from(uv_format) << 32));
    mix(&mut h, alpha_key as u64);
    mix(&mut h, alpha_tex_ptr as u64);
    mix(&mut h, u64::from(most_detailed_mip) | (u64::from(component_mapping) << 32));
    mix(&mut h, u64::from(cutoff_bits) | (u64::from(flags) << 32));
    if h == 0 { 1 } else { h }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HitRecRead {
    Ok,
    GpuOwned,
    Unreadable,
}

/// Reads CPU-readable title bytes into `dst`, refusing any span overlapping a
/// GPU-owned (`Owner::Taken`) WC-heap allocation so callers never invoke
/// `host::read_into` (which emits `regions::stale_read` and may read stale CPU
/// bytes while the GPU holds authoritative contents).
#[inline]
fn read_hitrec_cpu_bytes_checked(
    addr: u64,
    dst: &mut [u8],
    touches_taken: impl FnOnce(usize, usize) -> bool,
    read_into: impl FnOnce(*const u8, &mut [u8]) -> bool,
) -> HitRecRead {
    let len = dst.len();
    if addr == 0 || len == 0 {
        return HitRecRead::Unreadable;
    }
    if touches_taken(addr as usize, len) {
        return HitRecRead::GpuOwned;
    }
    if read_into(addr as *const u8, dst) {
        HitRecRead::Ok
    } else {
        HitRecRead::Unreadable
    }
}

#[inline]
fn read_hitrec_cpu_bytes(addr: u64, dst: &mut [u8]) -> HitRecRead {
    read_hitrec_cpu_bytes_checked(
        addr,
        dst,
        crate::regions::touches_taken,
        crate::host::read_into,
    )
}

#[inline]
fn note_hitrec_read_miss(res: HitRecRead) {
    if res == HitRecRead::GpuOwned {
        BAKE_COUNTS.hitrec_gpu_owned.fetch_add(1, Ordering::Relaxed);
    }
    BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
}

/// Resolves an [`AlphaSource`] directly from RAGE's captured 116-byte
/// `grcRtHitRecord` table for `(dest, geometry_index)`.
/// Fail-closed: never panics on short/unmapped reads and never bakes with wrong
/// UV scale/offset or unguarded Class-3 / shadow-card flags on `SHIPPED_BAKE`.
pub(crate) fn resolve_hit_record_alpha_source(
    dest: u64,
    geometry_index: u32,
    vertex_count: u32,
) -> HitRecResolve {
    if !has_hitrec_ready() || dest == 0 || vertex_count == 0 {
        return HitRecResolve::Unavailable;
    }
    let (snap, contrib) = {
        let guard = HITREC_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(reg) = guard.as_ref() else {
            return HitRecResolve::Unavailable;
        };
        let Some(ref table) = reg.table else {
            return HitRecResolve::Unavailable;
        };
        let Some(&contrib) = reg.contrib_by_blas.get(&dest) else {
            return HitRecResolve::Unavailable;
        };
        if contrib == AMBIGUOUS_CONTRIB {
            return HitRecResolve::Unavailable;
        }
        (table.clone(), contrib)
    };
    let Some(rec_idx) = contrib.checked_add(geometry_index) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let Some(rec_va) = snap.record_va(rec_idx) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let mut rec_bytes = [0u8; HIT_RECORD_BYTES];
    let rec_read = read_hitrec_cpu_bytes(rec_va, &mut rec_bytes);
    if rec_read != HitRecRead::Ok {
        note_hitrec_read_miss(rec_read);
        return HitRecResolve::MissingView;
    }
    let Some(rec) = parse_hit_record(&rec_bytes) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let rec_flags = rec.flags();
    if let Some(reason) = classify_hitrec_reject(&rec) {
        record_hitrec_reject(reason);
        log_hitrec_reject_sample_once(dest, geometry_index, contrib, rec_idx, &rec, reason);
        return HitRecResolve::RejectedFlags(rec_flags);
    }
    if rec.uv_slot == 0 || rec.tex_slot == 0 {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    }
    let Some(uv_handle) = snap.slot_to_handle(rec.uv_slot) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let Some(uv_view) = crate::descriptor::view(uv_handle) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let Some((uv_title_va, uv_view_len)) = crate::descriptor::host::buffer_range(&uv_view) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    if uv_title_va == 0 || uv_view_len < 16 {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    }
    let mut hdr_bytes = [0u8; 128];
    let hdr_read_len = usize::try_from(uv_view_len.min(128)).unwrap_or(128);
    let hdr_read = read_hitrec_cpu_bytes(uv_title_va, &mut hdr_bytes[..hdr_read_len]);
    if hdr_read != HitRecRead::Ok {
        note_hitrec_read_miss(hdr_read);
        return HitRecResolve::MissingView;
    }
    let Some(uv_hdr) = parse_raw_uv_header(&hdr_bytes[..hdr_read_len]) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    if !rec.is_identity_uv_fit() || !uv_hdr.has_unit_snorm_scale() {
        BAKE_COUNTS.hitrec_needs_uv_xform.fetch_add(1, Ordering::Relaxed);
        log_hitrec_xform_sample_once(dest, geometry_index, &rec, &uv_hdr);
        return HitRecResolve::NeedsUvXform(rec_flags);
    }
    let Some(uv_data_len) = uv_view_len.checked_sub(u64::from(uv_hdr.ubase)) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let Some(needed_uv_bytes) = uv_hdr.required_data_bytes(vertex_count) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    if uv_data_len < needed_uv_bytes {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    }
    let Some((uv_found, _, _)) = crate::descriptor::host::buffer_copy(&uv_view) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let uv_shadow = uv_found.shared();
    let Some(uv_data_title_va) = uv_title_va.checked_add(u64::from(uv_hdr.ubase)) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let (s_start, s_len) = uv_shadow.span();
    if uv_data_title_va < s_start || uv_data_title_va >= s_start.saturating_add(s_len) {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    }
    let uv_backed = uv_data_len.min(uv_shadow.left(uv_data_title_va));
    let uv_gpu_va = uv_shadow.gpu(uv_data_title_va);
    if uv_gpu_va == 0 || uv_backed < needed_uv_bytes {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    }
    let Some(tex_handle) = snap.slot_to_handle(rec.tex_slot) else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let Some((alpha_key, alpha_res, alpha_host_tex, base_mip, component_mapping)) =
        crate::draw::omm::resolve_omm_alpha_handle(tex_handle, &[], 0)
    else {
        BAKE_COUNTS.hitrec_missing_view.fetch_add(1, Ordering::Relaxed);
        return HitRecResolve::MissingView;
    };
    let effective_mip = base_mip.max(rec.fixed_mip());
    let generation = hitrec_source_generation(
        uv_gpu_va,
        uv_backed,
        uv_hdr.stride,
        uv_hdr.uv_format as u32,
        alpha_key,
        alpha_res.as_raw() as usize,
        effective_mip,
        component_mapping,
        rec.alpha_threshold.to_bits(),
        0,
    );
    let source = AlphaSource {
        uv_gpu_va,
        uv_buf_bytes: uv_backed,
        uv_stride: uv_hdr.stride,
        uv_offset: 0,
        uv_format: uv_hdr.uv_format as u32,
        srv_heap: snap.srv_heap,
        alpha_srv: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 },
        cutoff: rec.alpha_threshold,
        alpha_channel: 3,
        flags: 0,
        level: bake::configured_level(),
        format: bake::configured_format(),
        generation,
        source_kind: SourceKind::Bindless,
        sampler_clamp: false,
        uv_refresh: Some((Arc::clone(&uv_shadow), uv_data_title_va)),
        alpha_host_tex,
        alpha_most_detailed_mip: effective_mip,
        alpha_component_mapping: component_mapping,
        keep: vec![uv_shadow.buffer.clone(), alpha_res],
    };
    BAKE_COUNTS.hitrec_resolved.fetch_add(1, Ordering::Relaxed);
    BAKE_COUNTS.match_checked.fetch_add(1, Ordering::Relaxed);
    BAKE_COUNTS.match_hit.fetch_add(1, Ordering::Relaxed);
    HitRecResolve::Hit(source, rec)
}

/// Records `n` committed Ada+ per-triangle OMM array builds.
#[cfg(test)]
fn note_per_tri_omm_built_for_test(n: u64) {
    if n != 0 {
        BAKE_COUNTS.per_tri_omm_built.fetch_add(n, Ordering::Relaxed);
    }
}

/// Default fallback alpha-test cutoff when no CBV hint or env override applies.
pub(crate) const DEFAULT_ALPHA_CUTOFF: f32 = 0.5;

/// Parses `LARP_RT_OMM_CUTOFF` (strictly finite float in `(0.0, 1.0)`).
pub(crate) fn parse_alpha_cutoff(raw: Option<&str>) -> f32 {
    raw.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|&v| v.is_finite() && v > 0.0 && v < 1.0)
        .unwrap_or(DEFAULT_ALPHA_CUTOFF)
}

/// Global fallback alpha cutoff (`LARP_RT_OMM_CUTOFF`, default `0.5`).
pub(crate) fn configured_cutoff() -> f32 {
    static CUTOFF: OnceLock<f32> = OnceLock::new();
    *CUTOFF.get_or_init(|| {
        parse_alpha_cutoff(env_var("LARP_RT_OMM_CUTOFF", "CLANCY_RT_OMM_CUTOFF").as_deref())
    })
}

/// Optional per-pixel-shader CBV layout describing where alpha-test parameters live.
/// Never guesses arbitrary offsets inside unannotated constant buffers: `FourState`
/// (`OC1_4_STATE`) preserves exact shader alpha tests on uncertain micro-triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CbvAlphaHints {
    /// Byte offset of a scalar `float` alpha-cutoff value inside the bound CBV.
    pub(crate) cutoff_byte_offset: Option<usize>,
    /// Byte offset of a scalar `uint` per-vertex UV byte offset inside the bound CBV.
    pub(crate) uv_offset_byte_offset: Option<usize>,
    /// Texture channel (`0=r, 1=g, 2=b, 3=a`; defaults to `3` when out of range).
    pub(crate) alpha_channel: u32,
    /// Bit 0: invert comparison (`alpha < cutoff` is opaque).
    pub(crate) flags: u32,
}

/// Validated alpha-material parameters extracted from CBV bytes / draw descriptors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AlphaMaterialParams {
    pub(crate) cutoff: f32,
    pub(crate) uv_offset: u32,
    pub(crate) alpha_channel: u32,
    pub(crate) flags: u32,
    pub(crate) cutoff_from_cbv: bool,
    pub(crate) uv_offset_from_cbv: bool,
}

impl Default for AlphaMaterialParams {
    fn default() -> Self {
        Self {
            cutoff: DEFAULT_ALPHA_CUTOFF,
            uv_offset: 0,
            alpha_channel: 3,
            flags: 0,
            cutoff_from_cbv: false,
            uv_offset_from_cbv: false,
        }
    }
}

static CBV_ALPHA_HINTS: Mutex<Option<HashMap<u64, CbvAlphaHints>>> = Mutex::new(None);

/// Registers verified CBV field offsets for pixel shader `ps_hash_lo`.
pub(crate) fn register_cbv_alpha_hint(ps_hash_lo: u64, hints: CbvAlphaHints) {
    let mut guard = CBV_ALPHA_HINTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.get_or_insert_with(HashMap::new).insert(ps_hash_lo, hints);
}

/// Looks up registered CBV field offsets for pixel shader `ps_hash_lo`.
pub(crate) fn cbv_alpha_hint(ps_hash_lo: u64) -> Option<CbvAlphaHints> {
    let guard = CBV_ALPHA_HINTS.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref()?.get(&ps_hash_lo).copied()
}

/// Validates a candidate per-vertex UV byte offset against element size,
/// natural alignment (`4` for `F32x2`, `2` for packed 16-bit formats), and stride.
pub(crate) fn extract_uv_offset_checked(
    candidate_offset: u32,
    uv_elem_bytes: u32,
    uv_stride: u32,
) -> Option<u32> {
    if uv_stride == 0 || (uv_elem_bytes != 4 && uv_elem_bytes != 8) {
        return None;
    }
    let align = if uv_elem_bytes == 8 { 4 } else { 2 };
    if !candidate_offset.is_multiple_of(align) {
        return None;
    }
    let end = candidate_offset.checked_add(uv_elem_bytes)?;
    (end <= uv_stride).then_some(candidate_offset)
}

/// Extracts validated alpha cutoff, channel, comparison flags, and optional UV
/// byte offset from raw CBV bytes using explicit `hints` (falling back safely to
/// `fallback_cutoff` and `fallback_uv_offset` without guessing arbitrary matrix/color floats).
pub(crate) fn extract_cbv_alpha_params_with(
    cbv_bytes: &[u8],
    hints: Option<CbvAlphaHints>,
    fallback_cutoff: f32,
    fallback_uv_offset: u32,
    uv_elem_bytes: u32,
    uv_stride: u32,
) -> AlphaMaterialParams {
    let mut out = AlphaMaterialParams {
        cutoff: if fallback_cutoff.is_finite() && fallback_cutoff > 0.0 && fallback_cutoff < 1.0 {
            fallback_cutoff
        } else {
            DEFAULT_ALPHA_CUTOFF
        },
        uv_offset: extract_uv_offset_checked(fallback_uv_offset, uv_elem_bytes, uv_stride).unwrap_or(0),
        alpha_channel: 3,
        flags: 0,
        cutoff_from_cbv: false,
        uv_offset_from_cbv: false,
    };
    let Some(h) = hints else {
        return out;
    };
    if h.alpha_channel <= 3 {
        out.alpha_channel = h.alpha_channel;
    }
    out.flags = h.flags & 1;
    if let Some(off) = h.cutoff_byte_offset
        && let Some(end) = off.checked_add(4)
        && let Some(slice) = cbv_bytes.get(off..end)
    {
        let cand = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        if cand.is_finite() && cand > 0.0 && cand < 1.0 {
            out.cutoff = cand;
            out.cutoff_from_cbv = true;
        }
    }
    if let Some(off) = h.uv_offset_byte_offset
        && let Some(end) = off.checked_add(4)
        && let Some(slice) = cbv_bytes.get(off..end)
    {
        let cand = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
        if let Some(valid) = extract_uv_offset_checked(cand, uv_elem_bytes, uv_stride) {
            out.uv_offset = valid;
            out.uv_offset_from_cbv = true;
        }
    }
    out
}

/// Convenience wrapper over [`extract_cbv_alpha_params_with`] using registered
/// shader hints for `ps_hash_lo` and [`configured_cutoff`].
pub(crate) fn extract_cbv_alpha_params(
    ps_hash_lo: u64,
    cbv_bytes: &[u8],
    fallback_uv_offset: u32,
    uv_elem_bytes: u32,
    uv_stride: u32,
) -> AlphaMaterialParams {
    extract_cbv_alpha_params_with(
        cbv_bytes,
        cbv_alpha_hint(ps_hash_lo),
        configured_cutoff(),
        fallback_uv_offset,
        uv_elem_bytes,
        uv_stride,
    )
}

/// Mixes `AlphaMaterialParams` (`cutoff`, `alpha_channel`, `flags`, `uv_offset`)
/// into a draw's OMM source `generation` hash so material cutoff/UV changes
/// invalidate stale baked micromaps cleanly.
#[inline]
pub(crate) fn mix_material_params_into_generation(mut generation: u64, params: &AlphaMaterialParams) -> u64 {
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    };
    if generation == 0 {
        generation = 0xcbf2_9ce4_8422_2325;
    }
    mix(&mut generation, u64::from(params.cutoff.to_bits()));
    mix(
        &mut generation,
        u64::from(params.uv_offset)
            | (u64::from(params.alpha_channel & 3) << 32)
            | (u64::from(params.flags & 1) << 34),
    );
    if generation == 0 { 1 } else { generation }
}

/// Decoupled descriptor for a table view promoted to a `SLOT_DIRECT_BASE + k`
/// root SRV (`t<128..144>`) or root CBV (`b<128..144>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectRootBinding {
    pub(crate) slot: u8,
    pub(crate) table_param: u8,
    pub(crate) entry: u32,
    pub(crate) is_cbv: bool,
}

impl DirectRootBinding {
    /// Builds a binding descriptor from `larp_shader::emit::DirectConstant`.
    #[inline]
    pub(crate) const fn from_direct_constant(d: larp_shader::emit::DirectConstant, is_cbv: bool) -> Self {
        Self {
            slot: d.root_slot,
            table_param: d.table_param,
            entry: d.entry,
            is_cbv,
        }
    }
}

/// Deduplicated scan lists extracted from promoted `SLOT_DIRECT_BASE` bindings.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirectBaseScanPlan {
    /// Promoted buffer SRVs (`t<128..144>`) that may carry vertex/index geometry.
    pub(crate) geometry_srvs: Vec<DirectRootBinding>,
    /// Promoted constant views (`b<128..144>` or constant-view SRVs) for alpha-param reads.
    pub(crate) alpha_cbvs: Vec<DirectRootBinding>,
}

/// Returns `true` strictly for promoted table-view root slots
/// (`SLOT_DIRECT_BASE .. SLOT_DIRECT_BASE + MAX_DIRECT_SLOTS`), never matching
/// system slots such as `SLOT_RTAS` (`248+`), `SLOT_TABLES` (`252`), or `SLOT_MEMORY` (`254`).
#[inline]
pub(crate) const fn is_direct_base_slot(slot: u8) -> bool {
    larp_shader::emit::is_direct_constant_slot(slot)
}

/// Partitions a stage's `root_srvs` into `(regular_root_srvs, direct_base_srvs)`,
/// excluding system slots (`>= SLOT_DIRECT_BASE + MAX_DIRECT_SLOTS`).
pub(crate) fn partition_direct_root_slots(root_srvs: &[(u8, u32)]) -> (Vec<(u8, u32)>, Vec<(u8, u32)>) {
    let mut regular = Vec::new();
    let mut direct = Vec::new();
    for &(slot, param) in root_srvs {
        if slot < larp_shader::emit::SLOT_DIRECT_BASE {
            regular.push((slot, param));
        } else if is_direct_base_slot(slot) {
            direct.push((slot, param));
        }
    }
    (regular, direct)
}

/// Filters and deduplicates promoted `SLOT_DIRECT_BASE` bindings into geometry
/// SRV scan candidates vs CBV alpha-parameter candidates.
pub(crate) fn collect_direct_base_scan_targets(bindings: &[DirectRootBinding]) -> DirectBaseScanPlan {
    let mut plan = DirectBaseScanPlan::default();
    for &b in bindings {
        if !is_direct_base_slot(b.slot) {
            continue;
        }
        let target = if b.is_cbv { &mut plan.alpha_cbvs } else { &mut plan.geometry_srvs };
        if !target
            .iter()
            .any(|cur| cur.table_param == b.table_param && cur.entry == b.entry)
        {
            target.push(b);
        }
    }
    plan
}

/// Enriched pending BLAS rebuild request returned by [`drain_pending_vertex_rebuilds`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PendingVertexRebuild {
    pub(crate) vertex_va: u64,
    pub(crate) span_end: u64,
    pub(crate) generation: u64,
    pub(crate) cutoff: f32,
    pub(crate) uv_offset: u32,
    pub(crate) source_kind: SourceKind,
}

static PENDING_REBUILD_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Fast 1-load check letting `rt.rs` skip locking `VERTEX_SOURCES` on frames
/// with no queued OMM vertex rebuilds.
#[inline(always)]
pub(crate) fn pending_vertex_rebuild_count() -> usize {
    PENDING_REBUILD_COUNT.load(Ordering::Relaxed)
}

fn drain_pending_from_registry(reg: &mut VertexRegistry, max: usize) -> (Vec<PendingVertexRebuild>, usize) {
    if max == 0 {
        return (Vec::new(), 0);
    }
    let mut out = Vec::with_capacity(max.min(reg.pending_rebuilds.len()));
    let mut popped = 0usize;
    while out.len() < max {
        let Some(va) = reg.pending_rebuilds.pop_front() else {
            break;
        };
        popped += 1;
        reg.pending_set.remove(&va);
        let Some(src) = reg.map.get(&va) else {
            continue;
        };
        let span_end = reg.spans.get(&va).map_or(va, |s| s.0);
        out.push(PendingVertexRebuild {
            vertex_va: va,
            span_end,
            generation: src.generation,
            cutoff: src.cutoff,
            uv_offset: src.uv_offset,
            source_kind: src.source_kind,
        });
    }
    (out, popped)
}

fn requeue_pending_into_registry(reg: &mut VertexRegistry, vertex_va: u64) -> bool {
    if vertex_va == 0 || !reg.map.contains_key(&vertex_va) {
        return false;
    }
    if reg.pending_set.insert(vertex_va) {
        reg.pending_rebuilds.push_back(vertex_va);
        true
    } else {
        false
    }
}

/// Drains up to `max` enriched pending vertex-buffer rebuild entries for `rt.rs`.
/// Returns an empty `Vec` without taking any lock when [`pending_vertex_rebuild_count`] is `0`.
pub(crate) fn drain_pending_vertex_rebuilds(max: usize) -> Vec<PendingVertexRebuild> {
    if max == 0 || pending_vertex_rebuild_count() == 0 {
        return Vec::new();
    }
    let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_mut() else {
        return Vec::new();
    };
    let (out, popped) = drain_pending_from_registry(reg, max);
    if popped > 0 {
        PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
    }
    out
}

/// Re-queues `vertex_va` when `rt.rs` defers a rebuild due to per-frame throttling.
/// Increments `deferred_rebuilds` only when newly re-queued and still live in `VERTEX_SOURCES`.
pub(crate) fn requeue_pending_vertex_rebuild(vertex_va: u64) -> bool {
    if vertex_va == 0 {
        return false;
    }
    let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_mut() else {
        return false;
    };
    if requeue_pending_into_registry(reg, vertex_va) {
        PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
        note_deferred_rebuild();
        true
    } else {
        false
    }
}

/// Maximum deferred BLAS rebuilds to drain per frame (`LARP_RT_OMM_REBUILD_BUDGET`).
pub(crate) fn rebuild_budget() -> usize {
    static BUDGET: OnceLock<usize> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        env_var("LARP_RT_OMM_REBUILD_BUDGET", "CLANCY_RT_OMM_REBUILD_BUDGET")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_REBUILD_BUDGET)
    })
}

/// Registers (or updates) the alpha source for geometry `geometry` of BLAS `dest`.
pub(crate) fn register_alpha_source(dest: u64, geometry: u32, source: AlphaSource) {
    let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    match map.get_mut(&(dest, geometry)) {
        Some(entry) => {
            if source.generation != entry.source.generation {
                entry.source = source;
            }
        }
        None => {
            map.insert((dest, geometry), RegisteredSource { source, baked_generation: 0 });
        }
    }
}

/// Removes any registered alpha source for `(dest, geometry)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn clear_alpha_source(dest: u64, geometry: u32) {
    let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.remove(&(dest, geometry));
    }
}

/// Removes all registered alpha sources belonging to evicted BLAS `dest`.
pub(crate) fn clear_blas_sources(dest: u64) {
    let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        map.retain(|&(d, _), _| d != dest);
    }
    drop(guard);
    clear_hit_record_flags_for_blas(dest);
}

/// Rekeys registered alpha sources when a BLAS moves from `from` to `to`.
pub(crate) fn move_blas_sources(from: u64, to: u64) {
    if from == to {
        return;
    }
    let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = guard.as_mut() {
        let geoms: Vec<u32> = map
            .keys()
            .filter(|&&(d, _)| d == from)
            .map(|&(_, g)| g)
            .collect();
        for g in geoms {
            if let Some(v) = map.get(&(from, g)).map(|r| RegisteredSource {
                source: r.source.clone(),
                baked_generation: r.baked_generation,
            }) {
                map.entry((to, g)).or_insert(v);
            }
        }
    }
}

/// Fast-path check used before cloning COM heaps or building an [`AlphaSource`].
pub(crate) fn has_vertex_source(vertex_va: u64, generation: u64) -> bool {
    let key_va = crate::pieces::system_va(vertex_va);
    let guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .as_ref()
        .and_then(|r| r.map.get(&key_va))
        .is_some_and(|s| s.generation == generation)
}

fn insert_vertex_span_locked(
    reg: &mut VertexRegistry,
    vertex_va: u64,
    span_bytes: u64,
    pos_stride: u32,
    source: AlphaSource,
) -> bool {
    if vertex_va == 0 {
        return false;
    }
    let key_va = crate::pieces::system_va(vertex_va);
    if key_va == 0 {
        return false;
    }
    let span_end = key_va.saturating_add(span_bytes);
    if reg.map.get(&key_va).is_some_and(|cur| cur.generation == source.generation) {
        if span_bytes > 0 {
            let mut updated = None;
            reg.spans
                .entry(key_va)
                .and_modify(|cur| {
                    let next_end = cur.0.max(span_end);
                    let next_stride = if cur.2 == 0 && pos_stride > 0 { pos_stride } else { cur.2 };
                    if next_end != cur.0 || next_stride != cur.2 {
                        cur.0 = next_end;
                        cur.2 = next_stride;
                        updated = Some(*cur);
                    }
                })
                .or_insert_with(|| {
                    let v = (span_end, key_va, pos_stride);
                    updated = Some(v);
                    v
                });
            if let Some((end, key, stride)) = updated {
                reg.span_index_upsert(key_va, end, key, stride);
            }
        }
        return false;
    }
    let is_new = !reg.map.contains_key(&key_va);
    reg.map.insert(key_va, source);
    if span_bytes > 0 {
        let next = (span_end, key_va, pos_stride);
        if reg.spans.insert(key_va, next) != Some(next) {
            reg.span_index_upsert(key_va, span_end, key_va, pos_stride);
        }
    }
    if is_new {
        reg.order.push_back(key_va);
        while reg.map.len() > MAX_VERTEX_SOURCES {
            if let Some(old) = reg.order.pop_front() {
                reg.map.remove(&old);
                if reg.spans.remove(&old).is_some() {
                    reg.span_index_remove(old);
                }
            } else {
                break;
            }
        }
    }
    if reg.pending_set.insert(key_va) {
        reg.pending_rebuilds.push_back(key_va);
        PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
    }
    true
}

/// Registers an alpha source with an optional enclosing vertex buffer span
/// (`[vertex_va .. vertex_va + span_bytes)`).
pub(crate) fn register_vertex_span(
    vertex_va: u64,
    span_bytes: u64,
    pos_stride: u32,
    source: AlphaSource,
) -> bool {
    if vertex_va == 0 {
        return false;
    }
    let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(VertexRegistry::new);
    insert_vertex_span_locked(reg, vertex_va, span_bytes, pos_stride, source)
}

/// Registers all position-buffer spans extracted from a mesh-shader or bindless
/// foliage draw under a single `VERTEX_SOURCES` lock acquisition (`V5-B1`).
/// Returns the number of newly inserted or updated spans.
pub(crate) fn register_mesh_spans(
    spans: &[MeshGeomSpan],
    uv_idx: usize,
    source: AlphaSource,
) -> usize {
    let mut targets: [usize; 16] = [0; 16];
    let mut target_len = 0usize;
    for idx in 0..spans.len() {
        if is_mesh_position_span(spans, idx, uv_idx) && target_len < targets.len() {
            let va = spans[idx].title_va;
            if !targets[..target_len].iter().any(|&prev| spans[prev].title_va == va) {
                targets[target_len] = idx;
                target_len += 1;
            }
        }
    }
    if target_len == 0 {
        return 0;
    }
    let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.get_or_insert_with(VertexRegistry::new);
    let mut inserted = 0usize;
    let mut source = Some(source);
    for (n, &idx) in targets[..target_len].iter().enumerate() {
        let span = spans[idx];
        let pos_stride = if span.is_raw { 0 } else { span.stride };
        let src = if n + 1 == target_len {
            source.take().expect("last mesh span consumes source")
        } else {
            source.as_ref().expect("source live for mesh spans").clone()
        };
        if insert_vertex_span_locked(reg, span.title_va, span.len_bytes, pos_stride, src) {
            inserted += 1;
        }
    }
    inserted
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn source_for_vertex(vertex_va: u64) -> Option<AlphaSource> {
    source_for_vertex_with_header(vertex_va, 0, 0)
}

/// Resolves an alpha source for BLAS geometry at `vertex_va`.
pub(crate) fn source_for_vertex_with_header(
    vertex_va: u64,
    header_bytes: u64,
    blas_pos_stride: u32,
) -> Option<AlphaSource> {
    match source_for_vertex_checked(vertex_va, header_bytes, blas_pos_stride) {
        MatchResult::Hit(src) => Some(src),
        MatchResult::MissNoSource | MatchResult::MissSpanUv => None,
    }
}

static MISS_DIAG_SAMPLES: AtomicUsize = AtomicUsize::new(0);

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn log_miss_diag_once(
    misses: u64,
    reason: &str,
    title_vb: u64,
    sys_vb: u64,
    header_bytes: u64,
    blas_pos_stride: u32,
    source_count: usize,
    sample_span: Option<(u64, u64, u32)>,
) {
    if misses < 100 || BAKE_COUNTS.match_hit.load(Ordering::Relaxed) != 0 {
        return;
    }
    let sample = MISS_DIAG_SAMPLES.fetch_add(1, Ordering::Relaxed);
    if sample >= 4 {
        return;
    }
    let sample_registered_span = sample_span.map_or_else(
        || "none".to_string(),
        |(s, e, stride)| format!("[{s:#x}..{e:#x}) stride={stride}"),
    );
    tracing::info!(
        sample,
        misses,
        reason,
        title_vb = format_args!("{title_vb:#x}"),
        sys_vb = format_args!("{sys_vb:#x}"),
        in_pieces = crate::pieces::holds(title_vb, 1),
        header_bytes,
        blas_pos_stride,
        sources = source_count,
        %sample_registered_span,
        "rt::omm: Stage-0 miss diagnostic (omm_match_hit=0)"
    );
}

/// Resolves an alpha source for BLAS geometry at `vertex_va` while recording
/// lightweight Stage-0 match/miss diagnostics (`NS3-4.2`).
pub(crate) fn source_for_vertex_checked(
    vertex_va: u64,
    header_bytes: u64,
    blas_pos_stride: u32,
) -> MatchResult {
    BAKE_COUNTS.match_checked.fetch_add(1, Ordering::Relaxed);
    let sys_vb = crate::pieces::system_va(vertex_va);
    let guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_ref() else {
        let no_src = BAKE_COUNTS.match_miss_no_source.fetch_add(1, Ordering::Relaxed) + 1;
        let misses = no_src + BAKE_COUNTS.match_miss_span_uv.load(Ordering::Relaxed);
        drop(guard);
        if misses >= 100
            && BAKE_COUNTS.match_hit.load(Ordering::Relaxed) == 0
            && MISS_DIAG_SAMPLES.load(Ordering::Relaxed) < 4
        {
            log_miss_diag_once(misses, "empty_registry", vertex_va, sys_vb, header_bytes, blas_pos_stride, 0, None);
        }
        return MatchResult::MissNoSource;
    };
    if let Some(exact) = reg.map.get(&sys_vb) {
        BAKE_COUNTS.match_hit.fetch_add(1, Ordering::Relaxed);
        return MatchResult::Hit(exact.clone());
    }
    let header_va = (header_bytes > 0)
        .then(|| sys_vb.checked_sub(header_bytes))
        .flatten();
    if let Some(hva) = header_va
        && let Some(exact) = reg.map.get(&hva)
    {
        BAKE_COUNTS.match_hit.fetch_add(1, Ordering::Relaxed);
        return MatchResult::Hit(exact.clone());
    }
    let mut saw_covering_span = false;
    let p78_omm = super::p78_prof_enabled();
    let mut chunks_walked = 0u64;
    let upper = reg.span_chunks.partition_point(|c| c.min_start <= sys_vb);
    for chunk in reg.span_chunks[..upper].iter().rev() {
        if chunk.prefix_max_end <= sys_vb {
            break;
        }
        if p78_omm {
            chunks_walked += 1;
        }
        if chunk.max_end <= sys_vb {
            continue;
        }
        let e_upper = chunk.entries.partition_point(|e| e.0 <= sys_vb);
        for &(start, end, key, pos_stride) in chunk.entries[..e_upper].iter().rev() {
            if sys_vb >= end {
                continue;
            }
            let Some(mut src) = reg.map.get(&key).cloned() else {
                continue;
            };
            saw_covering_span = true;
            let eff_pos_stride = if pos_stride > 0 { pos_stride } else { blas_pos_stride };
            if header_va != Some(start) && eff_pos_stride > 0 && src.uv_stride > 0 {
                let vertex_delta = (sys_vb - start) / u64::from(eff_pos_stride);
                let Some(uv_byte_delta) = vertex_delta.checked_mul(u64::from(src.uv_stride)) else {
                    continue;
                };
                let Some(remaining) = src.uv_buf_bytes.checked_sub(uv_byte_delta) else {
                    continue;
                };
                if remaining < u64::from(src.uv_stride) {
                    continue;
                }
                let Some(new_uv_va) = src.uv_gpu_va.checked_add(uv_byte_delta) else {
                    continue;
                };
                if let Some((_, ref mut title_va)) = src.uv_refresh {
                    let Some(new_title_va) = title_va.checked_add(uv_byte_delta) else {
                        continue;
                    };
                    *title_va = new_title_va;
                }
                src.uv_gpu_va = new_uv_va;
                src.uv_buf_bytes = remaining;
            }
            BAKE_COUNTS.match_hit.fetch_add(1, Ordering::Relaxed);
            return MatchResult::Hit(src);
        }
    }
    if p78_omm && chunks_walked != 0 {
        OMM_SPAN_CHUNKS_WALKED.fetch_add(chunks_walked, Ordering::Relaxed);
    }
    let (misses, reason) = if saw_covering_span {
        let span_uv = BAKE_COUNTS.match_miss_span_uv.fetch_add(1, Ordering::Relaxed) + 1;
        (span_uv + BAKE_COUNTS.match_miss_no_source.load(Ordering::Relaxed), "span_uv")
    } else {
        let no_src = BAKE_COUNTS.match_miss_no_source.fetch_add(1, Ordering::Relaxed) + 1;
        (no_src + BAKE_COUNTS.match_miss_span_uv.load(Ordering::Relaxed), "no_source")
    };
    let sample = if misses >= 100
        && BAKE_COUNTS.match_hit.load(Ordering::Relaxed) == 0
        && MISS_DIAG_SAMPLES.load(Ordering::Relaxed) < 4
    {
        let nearest = reg
            .spans
            .range(..=sys_vb)
            .next_back()
            .or_else(|| reg.spans.iter().next())
            .map(|(&s, &(e, _, stride))| (s, e, stride))
            .or_else(|| reg.map.keys().next().map(|&k| (k, k, 0)));
        Some((reg.map.len(), nearest))
    } else {
        None
    };
    drop(guard);
    if let Some((source_count, sample_span)) = sample {
        log_miss_diag_once(
            misses,
            reason,
            vertex_va,
            sys_vb,
            header_bytes,
            blas_pos_stride,
            source_count,
            sample_span,
        );
    }
    if saw_covering_span {
        MatchResult::MissSpanUv
    } else {
        MatchResult::MissNoSource
    }
}

pub(crate) fn vertex_span_for(vertex_va: u64) -> Option<(u64, u64)> {
    let key_va = crate::pieces::system_va(vertex_va);
    let guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let reg = guard.as_ref()?;
    reg.find_first_span(key_va)
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ObservedDrawBuf {
    end: u64,
    dxgi_fmt: u32,
    stride: u32,
    mesh: bool,
}

static OBSERVED_DRAW_BUFFERS: Mutex<Option<BTreeMap<u64, ObservedDrawBuf>>> = Mutex::new(None);

pub(crate) fn note_observed_draw_buffer(va: u64, len: u64, dxgi_fmt: u32, stride: u32, mesh: bool) {
    if va == 0 || len == 0 {
        return;
    }
    let end = va.saturating_add(len);
    let mut guard = OBSERVED_DRAW_BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(BTreeMap::new);
    if let Some(cur) = map.get_mut(&va) {
        cur.end = cur.end.max(end);
        if cur.stride == 0 && stride > 0 {
            cur.stride = stride;
        }
        if cur.dxgi_fmt == 0 && dxgi_fmt > 0 {
            cur.dxgi_fmt = dxgi_fmt;
        }
        cur.mesh |= mesh;
        return;
    }
    if map.len() >= MAX_OBSERVED_DRAW_BUFFERS {
        return;
    }
    map.insert(va, ObservedDrawBuf { end, dxgi_fmt, stride, mesh });
}

#[allow(dead_code)]
pub(crate) fn observed_draw_buffer_for(va: u64) -> Option<(u64, u64, u32, u32, bool)> {
    let guard = OBSERVED_DRAW_BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_ref()?;
    map.range(..=va)
        .rev()
        .find(|(_, b)| va < b.end)
        .map(|(&start, b)| (start, b.end, b.dxgi_fmt, b.stride, b.mesh))
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn vertex_source_counts() -> (usize, usize, usize, usize) {
    let guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_ref() else {
        return (0, 0, 0, 0);
    };
    let (mut ia, mut mesh, mut bindless) = (0usize, 0usize, 0usize);
    for s in reg.map.values() {
        match s.source_kind {
            SourceKind::Ia => ia += 1,
            SourceKind::Mesh => mesh += 1,
            SourceKind::Bindless => bindless += 1,
        }
    }
    (reg.map.len(), ia, mesh, bindless)
}

pub(crate) fn take_pending_vertex_rebuilds(max: usize) -> Vec<u64> {
    if max == 0 {
        return Vec::new();
    }
    let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(reg) = guard.as_mut() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(max.min(reg.pending_rebuilds.len()));
    while out.len() < max {
        let Some(va) = reg.pending_rebuilds.pop_front() else {
            break;
        };
        reg.pending_set.remove(&va);
        out.push(va);
    }
    PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
    out
}

/// Invalidates cached `baked_generation` markers in `SOURCES` for entries driven
/// by `vertex_va` (drained via [`take_pending_vertex_rebuilds`]), forcing the next
/// eligible BLAS build to re-prepare and rebake fresh OMM data without nested locks.
pub(crate) fn invalidate_baked_for_vertex(vertex_va: u64) -> usize {
    if vertex_va == 0 {
        return 0;
    }
    let uv_va = {
        let guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .and_then(|reg| reg.map.get(&vertex_va))
            .map(|src| src.uv_gpu_va)
    };
    let match_uv = uv_va.unwrap_or(vertex_va);
    if match_uv == 0 {
        return 0;
    }
    let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = guard.as_mut() else {
        return 0;
    };
    let mut invalidated = 0usize;
    for entry in map.values_mut() {
        if (entry.source.uv_gpu_va == match_uv || entry.source.uv_gpu_va == vertex_va)
            && entry.baked_generation != 0
        {
            entry.baked_generation = 0;
            invalidated += 1;
        }
    }
    invalidated
}

pub(crate) fn note_deferred_rebuild() {
    BAKE_COUNTS.deferred_rebuilds.fetch_add(1, Ordering::Relaxed);
}

struct BakePipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

static PIPELINE: OnceLock<Option<BakePipeline>> = OnceLock::new();

pub(crate) fn init_pipeline(device: &ID3D12Device, dxil_bytecode: &[u8]) -> bool {
    PIPELINE
        .get_or_init(|| create_pipeline(device, dxil_bytecode))
        .is_some()
}

fn create_pipeline(device: &ID3D12Device, dxil: &[u8]) -> Option<BakePipeline> {
    let srv_range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 2,
        BaseShaderRegister: 1,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let samp_range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };

    let root_srv = |reg| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_SRV,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: reg,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
    };
    let root_uav = |reg| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: reg,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
    };

    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: BakeConstants::NUM_32BIT_VALUES,
                },
            },
        },
        root_srv(0),
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &srv_range,
                },
            },
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &samp_range,
                },
            },
        },
        root_uav(0),
        root_uav(1),
        root_uav(2),
    ];

    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };

    let mut blob = None;
    // SAFETY: valid versioned root signature description.
    unsafe { D3D12SerializeVersionedRootSignature(&versioned, &mut blob, None).ok()? };
    let blob = blob?;

    // SAFETY: serialized root signature blob and DXIL compute shader bytes.
    unsafe {
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()),
            )
            .ok()?;

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            },
            NodeMask: 0,
            CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
            Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        };
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&pso_desc).ok()?;
        let _ = std::mem::ManuallyDrop::into_inner(pso_desc.pRootSignature);
        Some(BakePipeline { root, pso })
    }
}

#[cfg_attr(not(test), allow(dead_code))]
struct BakeWorker {
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList4,
    fence: ID3D12Fence,
    event: HANDLE,
    fence_value: u64,
}

unsafe impl Send for BakeWorker {}

impl Drop for BakeWorker {
    fn drop(&mut self) {
        if !self.event.is_invalid() {
            // SAFETY: owned Win32 event handle.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl BakeWorker {
    fn create(device: &ID3D12Device) -> Option<Self> {
        // SAFETY: plain D3D12 object creation + Win32 auto-reset event.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let raw_list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None::<&ID3D12PipelineState>)
                .ok()?;
            let list: ID3D12GraphicsCommandList4 = raw_list.cast().ok()?;
            list.Close().ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(Self { queue, alloc, list, fence, event, fence_value: 0 })
        }
    }

    fn wait_for_fence(&mut self, device: &ID3D12Device) -> bool {
        self.fence_value += 1;
        let target = self.fence_value;
        // SAFETY: live queue, fence, and Win32 event handle.
        // `W11A++-2` (`63-sixseven 5b1a1ac`, `fabionfsc`, GPL-3.0-or-later): route
        // `GetCompletedValue` through `fence_completed_value` so `u64::MAX` device
        // removal never masquerades as fence completion (never calls `fail()` under locks).
        unsafe {
            if self.queue.Signal(&self.fence, target).is_err() {
                return false;
            }
            let completed = crate::host::fence_completed_value(&self.fence);
            if completed >= target {
                return true;
            }
            if completed == 0 && device.GetDeviceRemovedReason().is_err() {
                return false;
            }
            if self.fence.SetEventOnCompletion(target, self.event).is_err() {
                while crate::host::fence_completed_value(&self.fence) < target {
                    if device.GetDeviceRemovedReason().is_err() {
                        return false;
                    }
                    std::thread::yield_now();
                }
                return true;
            }
            WaitForSingleObject(self.event, INFINITE);
            device.GetDeviceRemovedReason().is_ok()
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
static WORKER: Mutex<Option<BakeWorker>> = Mutex::new(None);

fn default_uav_buffer(
    device: &ID3D12Device,
    size: u64,
    initial_state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let width = size.max(ARRAY_ALIGNMENT).next_multiple_of(ARRAY_ALIGNMENT);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let (use_enhanced_rtas, rtas_flags) = super::rtas_buffer_flags(initial_state, super::enhanced_barriers());
    if use_enhanced_rtas
        && let Ok(device10) = device.cast::<ID3D12Device10>()
    {
        let desc1 = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: 0,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: rtas_flags,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain enhanced-barrier RTAS buffer creation (`V4-A14b`); fails closed to legacy below.
        let r = unsafe {
            device10.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                None,
                None,
                &mut made,
            )
        };
        if let Some(buf) = r.ok().and(made) {
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &buf);
            return Some(buf);
        }
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain default-heap buffer creation.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                initial_state,
                None,
                &mut r,
            )
            .ok()?;
    }
    let buf = r?;
    crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, &buf);
    Some(buf)
}

/// Geometry descriptor subset passed from `rt` for each triangle geometry.
#[derive(Clone, Copy)]
pub(crate) struct BakeGeometryInput {
    pub(crate) geometry_index: u32,
    pub(crate) tri_count: u32,
    pub(crate) vertex_count: u32,
    /// Host GPU VA of the index buffer (`0` if non-indexed or deferred to `decoded_first`).
    pub(crate) index_gpu_va: u64,
    /// `0` (non-indexed), `2` (`R16_UINT`), or `4` (`R32_UINT`).
    pub(crate) index_width: u32,
    /// When `Some(first)`, indices come from the BLAS's decoded 32-bit index buffer.
    pub(crate) decoded_first: Option<u64>,
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Finds the PC `dxc.exe` for tests (`LARP_PC_DXC` / `CLANCY_PC_DXC` / `DXC`, else newest Windows SDK).
#[cfg(test)]
fn dxc() -> Option<PathBuf> {
    for var in ["LARP_PC_DXC", "CLANCY_PC_DXC", "DXC"] {
        if let Some(p) = std::env::var_os(var) {
            let p = PathBuf::from(p);
            if p.exists() {
                return Some(p);
            }
        }
    }
    let kits = std::env::var_os("ProgramFiles(x86)")?;
    let kits = PathBuf::from(kits).join("Windows Kits").join("10").join("bin");
    let mut best: Option<(u64, PathBuf)> = None;
    for e in std::fs::read_dir(kits).ok()? {
        let p = e.ok()?.path();
        let Some(v) = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split('.').next())
            .and_then(|n| n.parse::<u64>().ok())
        else {
            continue;
        };
        let d = p.join("x64").join("dxc.exe");
        if d.exists() && best.as_ref().is_none_or(|(b, _)| v > *b) {
            best = Some((v, d));
        }
    }
    best.map(|(_, p)| p)
}

/// The bake shader compiled ahead (`dxc -T cs_6_6 -E main -O3` on `bake::emit_bake_hlsl(None)`),
/// so runtime needs zero `dxc.exe`; a mismatched source fails closed cleanly.
const SHIPPED_BAKE: &[u8] = &[
    0x44, 0x58, 0x42, 0x43, 0x14, 0x74, 0xef, 0x79, 0xd5, 0x71, 0x6e, 0x7a, 0xfb, 0xb6, 0xcf, 0x75,
    0x62, 0x88, 0x5e, 0xbf, 0x01, 0x00, 0x00, 0x00, 0xf0, 0x23, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
    0x3c, 0x00, 0x00, 0x00, 0x4c, 0x00, 0x00, 0x00, 0x5c, 0x00, 0x00, 0x00, 0x6c, 0x00, 0x00, 0x00,
    0x84, 0x01, 0x00, 0x00, 0xe8, 0x0c, 0x00, 0x00, 0x04, 0x0d, 0x00, 0x00, 0x53, 0x46, 0x49, 0x30,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x49, 0x53, 0x47, 0x31,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x4f, 0x53, 0x47, 0x31,
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x50, 0x53, 0x56, 0x30,
    0x10, 0x01, 0x00, 0x00, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
    0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x18, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0e, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
    0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x0c, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x6d, 0x61, 0x69, 0x6e, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x53, 0x54, 0x41, 0x54, 0x5c, 0x0b, 0x00, 0x00, 0x66, 0x00, 0x05, 0x00,
    0xd7, 0x02, 0x00, 0x00, 0x44, 0x58, 0x49, 0x4c, 0x06, 0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x44, 0x0b, 0x00, 0x00, 0x42, 0x43, 0xc0, 0xde, 0x21, 0x0c, 0x00, 0x00, 0xce, 0x02, 0x00, 0x00,
    0x0b, 0x82, 0x20, 0x00, 0x02, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x07, 0x81, 0x23, 0x91,
    0x41, 0xc8, 0x04, 0x49, 0x06, 0x10, 0x32, 0x39, 0x92, 0x01, 0x84, 0x0c, 0x25, 0x05, 0x08, 0x19,
    0x1e, 0x04, 0x8b, 0x62, 0x80, 0x18, 0x45, 0x02, 0x42, 0x92, 0x0b, 0x42, 0xc4, 0x10, 0x32, 0x14,
    0x38, 0x08, 0x18, 0x4b, 0x0a, 0x32, 0x62, 0x88, 0x48, 0x90, 0x14, 0x20, 0x43, 0x46, 0x88, 0xa5,
    0x00, 0x19, 0x32, 0x42, 0xe4, 0x48, 0x0e, 0x90, 0x11, 0x23, 0xc4, 0x50, 0x41, 0x51, 0x81, 0x8c,
    0xe1, 0x83, 0xe5, 0x8a, 0x04, 0x31, 0x46, 0x06, 0x51, 0x18, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x1b, 0x8c, 0xe0, 0xff, 0xff, 0xff, 0xff, 0x07, 0x40, 0x02, 0xa8, 0x0d, 0x84, 0xf0, 0xff, 0xff,
    0xff, 0xff, 0x03, 0x20, 0x6d, 0x30, 0x86, 0xff, 0xff, 0xff, 0xff, 0x1f, 0x00, 0x09, 0xa8, 0x00,
    0x49, 0x18, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x13, 0x82, 0x60, 0x42, 0x20, 0x4c, 0x08, 0x06,
    0x00, 0x00, 0x00, 0x00, 0x89, 0x20, 0x00, 0x00, 0x9d, 0x00, 0x00, 0x00, 0x32, 0x22, 0x88, 0x09,
    0x20, 0x64, 0x85, 0x04, 0x13, 0x23, 0xa4, 0x84, 0x04, 0x13, 0x23, 0xe3, 0x84, 0xa1, 0x90, 0x14,
    0x12, 0x4c, 0x8c, 0x8c, 0x0b, 0x84, 0xc4, 0x4c, 0x10, 0xe0, 0xc1, 0x08, 0x40, 0x09, 0x00, 0x0a,
    0xe6, 0x08, 0xc0, 0xa0, 0x0c, 0xc3, 0x30, 0x10, 0x31, 0x47, 0x80, 0x90, 0x71, 0xcf, 0x70, 0xf9,
    0x13, 0xf6, 0x10, 0x92, 0x1f, 0x02, 0xcd, 0xb0, 0x10, 0x28, 0x38, 0xca, 0x02, 0x0c, 0xc8, 0x30,
    0x0c, 0xc3, 0x30, 0x18, 0x03, 0x25, 0x37, 0x0d, 0x97, 0x3f, 0x61, 0x0f, 0x21, 0xf9, 0x2b, 0x21,
    0xad, 0xc4, 0xe4, 0x23, 0xb7, 0x8d, 0x8a, 0x61, 0x18, 0x86, 0xa1, 0x1c, 0xcb, 0x80, 0x0c, 0x83,
    0x31, 0x10, 0x53, 0x88, 0x61, 0x18, 0x06, 0x72, 0x66, 0x00, 0xca, 0x00, 0x0d, 0x03, 0x45, 0x85,
    0x80, 0x06, 0x08, 0xa2, 0xe9, 0xa6, 0xe1, 0xf2, 0x27, 0xec, 0x21, 0x24, 0x7f, 0x25, 0xa4, 0x95,
    0x98, 0xfc, 0xe2, 0xb6, 0x51, 0x01, 0x41, 0x10, 0x34, 0x14, 0xa6, 0x1a, 0x10, 0x04, 0x82, 0x20,
    0x68, 0x18, 0x06, 0x88, 0xac, 0xa3, 0x86, 0xcb, 0x9f, 0xb0, 0x87, 0x90, 0x7c, 0x6e, 0xa3, 0x8a,
    0x95, 0x98, 0x7c, 0xe4, 0xb6, 0x11, 0x31, 0x0c, 0xc3, 0x50, 0x08, 0x6c, 0x40, 0x06, 0xca, 0x8e,
    0x1a, 0x2e, 0x7f, 0xc2, 0x1e, 0x42, 0xf2, 0xb9, 0x8d, 0x2a, 0x56, 0x62, 0xf2, 0x8b, 0xdb, 0x46,
    0x04, 0x04, 0x41, 0x50, 0x21, 0xb6, 0x01, 0x19, 0x88, 0xbb, 0x6d, 0xb8, 0xfc, 0x09, 0x7b, 0x08,
    0xc9, 0x5f, 0x09, 0xc9, 0xa1, 0x22, 0x81, 0x48, 0x23, 0xe7, 0x21, 0xa2, 0x09, 0x21, 0x24, 0x24,
    0x0c, 0x43, 0x21, 0x90, 0x01, 0xf1, 0xe8, 0x3b, 0x68, 0xb8, 0xfc, 0x09, 0x7b, 0x08, 0xc9, 0x5f,
    0x09, 0x69, 0x43, 0x9a, 0x01, 0x11, 0xc3, 0x30, 0x18, 0x73, 0x04, 0x41, 0x29, 0x90, 0x21, 0x1c,
    0x44, 0x1a, 0x07, 0x02, 0x0e, 0x93, 0xa6, 0x88, 0x12, 0x26, 0x7f, 0xc3, 0x26, 0x42, 0x1b, 0x86,
    0x88, 0x90, 0xa4, 0x8d, 0x2a, 0x0a, 0x22, 0x42, 0xc1, 0x40, 0xe6, 0x30, 0x02, 0x01, 0xcd, 0xd4,
    0x06, 0xe3, 0xc0, 0x0e, 0xe1, 0x30, 0x0f, 0xf3, 0xe0, 0x06, 0xb4, 0x50, 0x0e, 0xf8, 0x40, 0x0f,
    0xf5, 0x20, 0x0f, 0xe5, 0x20, 0x07, 0xa4, 0xc0, 0x07, 0xf6, 0x50, 0x0e, 0xe3, 0x40, 0x0f, 0xef,
    0x20, 0x0f, 0x7c, 0x60, 0x0e, 0xec, 0xf0, 0x0e, 0xe1, 0x40, 0x0f, 0x6c, 0x00, 0x06, 0x74, 0xe0,
    0x07, 0x60, 0xe0, 0x07, 0x7a, 0xa0, 0x07, 0xed, 0x90, 0x0e, 0xf0, 0x30, 0x0f, 0xbf, 0x40, 0x0f,
    0xf9, 0x00, 0x0f, 0xe5, 0x80, 0x82, 0x61, 0x26, 0x31, 0x18, 0x07, 0x76, 0x08, 0x87, 0x79, 0x98,
    0x07, 0x37, 0xa0, 0x85, 0x72, 0xc0, 0x07, 0x7a, 0xa8, 0x07, 0x79, 0x28, 0x07, 0x39, 0x20, 0x05,
    0x3e, 0xb0, 0x87, 0x72, 0x18, 0x07, 0x7a, 0x78, 0x07, 0x79, 0xe0, 0x03, 0x73, 0x60, 0x87, 0x77,
    0x08, 0x07, 0x7a, 0x60, 0x03, 0x30, 0xa0, 0x03, 0x3f, 0x00, 0x03, 0x3f, 0x40, 0x02, 0x9a, 0x92,
    0x7a, 0x9a, 0x34, 0x45, 0x94, 0x30, 0xf9, 0x2b, 0xbc, 0x61, 0x13, 0xa1, 0x0d, 0x43, 0x44, 0x48,
    0xd2, 0x46, 0x15, 0x05, 0x11, 0xa1, 0x60, 0x20, 0x76, 0x18, 0x41, 0x18, 0x66, 0x92, 0x83, 0x71,
    0x60, 0x87, 0x70, 0x98, 0x87, 0x79, 0x70, 0x03, 0x59, 0xb8, 0x85, 0x59, 0xa0, 0x07, 0x79, 0xa8,
    0x87, 0x71, 0xa0, 0x87, 0x7a, 0x90, 0x87, 0x72, 0x20, 0x07, 0x51, 0xa8, 0x07, 0x73, 0x30, 0x87,
    0x72, 0x90, 0x07, 0x3e, 0xb0, 0x87, 0x72, 0x18, 0x07, 0x7a, 0x78, 0x07, 0x79, 0xe0, 0x83, 0x7a,
    0x70, 0x87, 0x79, 0x48, 0x87, 0x73, 0x70, 0x87, 0x72, 0x20, 0x07, 0x30, 0x48, 0x07, 0x77, 0xa0,
    0x07, 0x36, 0x00, 0x03, 0x39, 0xf0, 0x03, 0x30, 0xf0, 0x03, 0x14, 0xb8, 0xf4, 0xce, 0xd4, 0x8d,
    0x03, 0x3b, 0x84, 0xc3, 0x3c, 0xcc, 0x83, 0x1b, 0xc8, 0xc2, 0x2d, 0xcc, 0x02, 0x3d, 0xc8, 0x43,
    0x3d, 0x8c, 0x03, 0x3d, 0xd4, 0x83, 0x3c, 0x94, 0x03, 0x39, 0x88, 0x42, 0x3d, 0x98, 0x83, 0x39,
    0x94, 0x83, 0x3c, 0xf0, 0x41, 0x3a, 0xb8, 0x03, 0x3d, 0xf8, 0x01, 0x0a, 0x06, 0x8a, 0xaf, 0xd9,
    0x00, 0x85, 0xe0, 0x9c, 0x46, 0x9a, 0x80, 0x66, 0x92, 0x90, 0x33, 0x0c, 0xc3, 0x30, 0x0c, 0xc3,
    0x30, 0x40, 0xc3, 0x30, 0x0c, 0x34, 0xdf, 0x24, 0x4d, 0x11, 0x25, 0x4c, 0x3e, 0x0b, 0x30, 0xcf,
    0x42, 0x44, 0xec, 0x04, 0x4c, 0x04, 0x0a, 0x06, 0xaa, 0xe7, 0x08, 0x40, 0x01, 0x00, 0x00, 0x00,
    0x13, 0x14, 0x72, 0xc0, 0x87, 0x74, 0x60, 0x87, 0x36, 0x68, 0x87, 0x79, 0x68, 0x03, 0x72, 0xc0,
    0x87, 0x0d, 0xaf, 0x50, 0x0e, 0x6d, 0xd0, 0x0e, 0x7a, 0x50, 0x0e, 0x6d, 0x00, 0x0f, 0x7a, 0x30,
    0x07, 0x72, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90, 0x0e, 0x71, 0xa0, 0x07, 0x73, 0x20, 0x07,
    0x6d, 0x90, 0x0e, 0x78, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90, 0x0e, 0x71, 0x60, 0x07, 0x7a,
    0x30, 0x07, 0x72, 0xd0, 0x06, 0xe9, 0x30, 0x07, 0x72, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90,
    0x0e, 0x76, 0x40, 0x07, 0x7a, 0x60, 0x07, 0x74, 0xd0, 0x06, 0xe6, 0x10, 0x07, 0x76, 0xa0, 0x07,
    0x73, 0x20, 0x07, 0x6d, 0x60, 0x0e, 0x73, 0x20, 0x07, 0x7a, 0x30, 0x07, 0x72, 0xd0, 0x06, 0xe6,
    0x60, 0x07, 0x74, 0xa0, 0x07, 0x76, 0x40, 0x07, 0x6d, 0xe0, 0x0e, 0x78, 0xa0, 0x07, 0x71, 0x60,
    0x07, 0x7a, 0x30, 0x07, 0x72, 0xa0, 0x07, 0x76, 0x40, 0x07, 0x43, 0x9e, 0x00, 0x08, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x86, 0x3c, 0x04, 0x10, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0c, 0x79, 0x12, 0x20, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x18, 0xf2, 0x30, 0x40, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0xe4,
    0x71, 0x80, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60, 0xc8, 0x13, 0x01, 0x01,
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x90, 0x67, 0x02, 0x02, 0x20, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x21, 0x8f, 0x05, 0x04, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x43, 0x9e, 0x0c, 0x08, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x86, 0x3c, 0x1c, 0x10, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x79, 0x3e,
    0x20, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0xf2, 0x8c, 0x01, 0x10, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x64, 0x81, 0x00, 0x00, 0x1d, 0x00, 0x00, 0x00,
    0x32, 0x1e, 0x98, 0x18, 0x19, 0x11, 0x4c, 0x90, 0x8c, 0x09, 0x26, 0x47, 0xc6, 0x04, 0x43, 0x1a,
    0x4a, 0xa0, 0x18, 0x46, 0x00, 0xca, 0xa2, 0x08, 0x4a, 0xa2, 0x30, 0x0a, 0xa2, 0x10, 0x0a, 0xae,
    0x0c, 0xca, 0xa1, 0x14, 0x4a, 0x63, 0x06, 0xa0, 0x40, 0x0a, 0xa5, 0x60, 0x0a, 0xa7, 0x80, 0x0a,
    0xa9, 0xa0, 0x0a, 0xab, 0xc0, 0x0a, 0xad, 0x00, 0x03, 0xca, 0xab, 0x54, 0x03, 0xca, 0x3c, 0xa1,
    0x9c, 0x03, 0x8a, 0xa4, 0xc0, 0x05, 0x48, 0x1c, 0x01, 0xa8, 0x01, 0xba, 0x0b, 0x84, 0xdc, 0x19,
    0x00, 0x6a, 0x67, 0x00, 0x68, 0x9d, 0x01, 0xa0, 0x77, 0x06, 0x80, 0xe0, 0x19, 0x00, 0x8a, 0x67,
    0x00, 0x48, 0x9e, 0x01, 0xa0, 0x79, 0x06, 0x80, 0xe8, 0x19, 0x00, 0xb2, 0x67, 0x00, 0xe8, 0x9c,
    0x01, 0x00, 0x00, 0x00, 0x79, 0x18, 0x00, 0x00, 0x14, 0x01, 0x00, 0x00, 0x1a, 0x03, 0x4c, 0x90,
    0x46, 0x02, 0x13, 0x44, 0x8f, 0x0c, 0x6f, 0xec, 0xed, 0x4d, 0x0c, 0x24, 0xc6, 0x25, 0xc7, 0x45,
    0xc6, 0x06, 0x46, 0xc6, 0x25, 0xe6, 0x06, 0x04, 0x45, 0x26, 0x86, 0x4c, 0x06, 0xc7, 0xec, 0x46,
    0xe6, 0x26, 0x65, 0x43, 0x10, 0x4c, 0x10, 0x06, 0x66, 0x82, 0x30, 0x34, 0x1b, 0x84, 0x81, 0x98,
    0x20, 0x0c, 0xce, 0x06, 0xc1, 0x30, 0x28, 0x8c, 0xcd, 0x6d, 0x18, 0x10, 0x82, 0x98, 0x20, 0x9c,
    0x41, 0x1e, 0x10, 0x49, 0x72, 0x23, 0x2b, 0xc3, 0x13, 0xaa, 0x33, 0x9b, 0x20, 0x0c, 0xcf, 0x86,
    0xc4, 0x50, 0x16, 0xc3, 0x18, 0x18, 0x03, 0x60, 0x51, 0x65, 0x27, 0x54, 0x67, 0xb6, 0x21, 0x19,
    0x14, 0xc7, 0x18, 0x06, 0xc6, 0x00, 0x26, 0x08, 0x03, 0x34, 0x41, 0x58, 0x83, 0x38, 0x20, 0x12,
    0xc4, 0x06, 0x87, 0x16, 0x46, 0x55, 0x86, 0x37, 0x41, 0x18, 0xa2, 0x0d, 0x82, 0x31, 0x6d, 0x48,
    0xa0, 0x48, 0x32, 0xa0, 0x01, 0x32, 0xa8, 0x0d, 0x43, 0xf3, 0x54, 0x13, 0x84, 0x36, 0x80, 0x03,
    0x1e, 0x4f, 0x75, 0x74, 0x44, 0x61, 0x74, 0x61, 0x13, 0x04, 0x31, 0x60, 0x83, 0x0d, 0x8b, 0x71,
    0x61, 0x86, 0x31, 0x30, 0x59, 0x96, 0x01, 0x13, 0x04, 0x38, 0x98, 0x03, 0x22, 0x4f, 0x75, 0x74,
    0x44, 0x65, 0x73, 0x63, 0x73, 0x13, 0x84, 0x41, 0x9a, 0x20, 0x0c, 0xd3, 0x06, 0x61, 0xf0, 0x36,
    0x2c, 0xc3, 0xc6, 0x19, 0xc3, 0xd0, 0x65, 0x59, 0xf6, 0x4d, 0x10, 0xe4, 0xa0, 0x0e, 0xa8, 0x3c,
    0xd5, 0xd1, 0x25, 0xb9, 0x91, 0xa5, 0x8d, 0x95, 0xcd, 0x4d, 0x10, 0x06, 0x6a, 0x83, 0x30, 0x8c,
    0xc1, 0x86, 0x05, 0x0a, 0x03, 0x31, 0x30, 0xa0, 0xa1, 0xcb, 0xb2, 0x8c, 0x0c, 0x36, 0x0c, 0x1a,
    0x18, 0x94, 0xc1, 0x04, 0x81, 0x0e, 0xee, 0x80, 0x8d, 0x50, 0xd8, 0x5a, 0xd9, 0xd0, 0x9b, 0xdb,
    0x1c, 0x5d, 0x98, 0x1b, 0xdd, 0xdc, 0x04, 0x61, 0xa8, 0x36, 0x20, 0xc6, 0x19, 0xa0, 0x81, 0x61,
    0x0c, 0x69, 0x00, 0x6c, 0x08, 0xd4, 0x60, 0x82, 0x60, 0x07, 0x78, 0xc0, 0x24, 0x88, 0x0d, 0x0e,
    0x2d, 0x6c, 0x2a, 0xac, 0x0d, 0x6e, 0x03, 0x62, 0xb0, 0x41, 0x1b, 0x18, 0xc6, 0x60, 0x00, 0x1b,
    0x02, 0x37, 0xd8, 0x40, 0x58, 0x66, 0xb0, 0x06, 0x6f, 0x30, 0x41, 0x78, 0x03, 0x39, 0x60, 0x80,
    0x36, 0x41, 0x18, 0xac, 0x09, 0xc2, 0x70, 0x4d, 0x10, 0x06, 0x6c, 0x82, 0x30, 0x64, 0x1b, 0x10,
    0x42, 0x0e, 0xe6, 0xc0, 0xa0, 0x83, 0x3a, 0xb0, 0x03, 0x68, 0x82, 0xe0, 0x06, 0x6f, 0xb0, 0x41,
    0x30, 0xf0, 0x60, 0x43, 0x90, 0x07, 0x1b, 0x04, 0x43, 0x0f, 0x36, 0x0c, 0xde, 0x1d, 0xec, 0xc1,
    0x04, 0x21, 0x0e, 0xe8, 0x60, 0x83, 0x41, 0xc8, 0xc1, 0x1c, 0x18, 0x74, 0x30, 0x06, 0x13, 0x84,
    0x41, 0xdb, 0x20, 0x18, 0x7f, 0xb0, 0x21, 0x00, 0x85, 0x0d, 0x82, 0x11, 0x0a, 0x1b, 0x86, 0x31,
    0xf0, 0x03, 0x51, 0x98, 0x20, 0xcc, 0x81, 0x1d, 0x10, 0xa1, 0x92, 0x4b, 0x1b, 0x7a, 0xab, 0x73,
    0xa3, 0x9b, 0x20, 0x88, 0x41, 0x1b, 0x6c, 0x40, 0x88, 0x52, 0x98, 0x03, 0x83, 0x0e, 0xea, 0x60,
    0x32, 0x05, 0x2e, 0x56, 0x65, 0x72, 0x74, 0x65, 0x78, 0x43, 0x6f, 0x75, 0x6e, 0x74, 0x1b, 0x10,
    0x02, 0x15, 0xe6, 0x60, 0x0c, 0xe8, 0xa0, 0x0e, 0x26, 0x53, 0xa0, 0x92, 0xe4, 0x46, 0x56, 0x86,
    0x77, 0x95, 0x46, 0x46, 0x87, 0xb6, 0x01, 0x21, 0x54, 0x61, 0x0e, 0x3c, 0x3a, 0xa8, 0x83, 0xc9,
    0x14, 0xf8, 0x24, 0xb9, 0x91, 0x95, 0xe1, 0x09, 0xe5, 0xd1, 0x95, 0x3d, 0x99, 0x99, 0xcd, 0x95,
    0xd1, 0x6d, 0x40, 0x08, 0x56, 0x98, 0x83, 0x8e, 0x0e, 0xea, 0x60, 0x32, 0x05, 0x22, 0x55, 0x76,
    0x53, 0x74, 0x72, 0x69, 0x64, 0x65, 0x13, 0x84, 0x61, 0xdb, 0x80, 0x10, 0xae, 0x30, 0x07, 0xaf,
    0x40, 0x07, 0x75, 0x30, 0x99, 0x02, 0x91, 0x2a, 0xbb, 0x27, 0x33, 0xb3, 0xb9, 0x32, 0xba, 0x09,
    0xc2, 0xc0, 0x6d, 0x40, 0x88, 0x58, 0x98, 0x03, 0x59, 0xa0, 0x83, 0x3a, 0x98, 0x4c, 0x81, 0x05,
    0x53, 0x99, 0x5d, 0x19, 0xdb, 0x04, 0x61, 0xe8, 0x36, 0x20, 0x04, 0x2d, 0xcc, 0x41, 0x2d, 0xd0,
    0x41, 0x1d, 0x4c, 0xa6, 0x40, 0xc3, 0xe8, 0x4d, 0xae, 0x2d, 0x8c, 0x6e, 0x82, 0x30, 0x78, 0x1b,
    0x10, 0xe2, 0x16, 0xe6, 0x00, 0x17, 0xe8, 0xa0, 0x0e, 0x26, 0x53, 0xa0, 0xf3, 0xd4, 0xd6, 0x36,
    0x45, 0x27, 0x97, 0x46, 0x56, 0x26, 0x94, 0x47, 0x57, 0x36, 0x37, 0x41, 0x18, 0xbe, 0x0d, 0x08,
    0xa1, 0x0b, 0x73, 0xb0, 0x0b, 0x74, 0x50, 0x07, 0x93, 0x29, 0xd0, 0x18, 0xaa, 0xa3, 0x7b, 0x33,
    0x33, 0x9b, 0x20, 0x0c, 0x60, 0xb0, 0x01, 0x21, 0x7a, 0x61, 0x0e, 0x7c, 0x81, 0x0e, 0xa6, 0xc9,
    0x14, 0xc8, 0x04, 0xb1, 0xc1, 0xa1, 0x85, 0x0d, 0xa1, 0x85, 0xb9, 0xb9, 0x95, 0xb1, 0x4d, 0x10,
    0x86, 0x30, 0xd8, 0x80, 0x10, 0xe0, 0x30, 0x07, 0xe1, 0x40, 0x07, 0x75, 0x30, 0x99, 0x02, 0x0b,
    0x23, 0xb6, 0xb0, 0xb3, 0xb9, 0x09, 0xc2, 0x20, 0x06, 0x1b, 0x10, 0x62, 0x1c, 0xe6, 0x80, 0x1c,
    0xe8, 0xa0, 0x0e, 0x26, 0x53, 0x20, 0x52, 0x65, 0x67, 0xf4, 0x26, 0xd7, 0x16, 0x46, 0x37, 0x41,
    0x18, 0xc6, 0x60, 0x03, 0x42, 0x98, 0xc3, 0x1c, 0x9c, 0x03, 0x1d, 0xd4, 0xc1, 0x64, 0x0a, 0x54,
    0xaa, 0xec, 0x84, 0xea, 0xcc, 0x84, 0xf2, 0xe8, 0xca, 0xe6, 0x26, 0x08, 0x03, 0x19, 0x6c, 0x40,
    0x88, 0x74, 0x98, 0x03, 0x75, 0xa0, 0x83, 0x3a, 0x98, 0x4c, 0x61, 0xc3, 0x93, 0x06, 0xa7, 0x90,
    0x0a, 0xab, 0xd0, 0x0a, 0xb0, 0x30, 0x0b, 0xb6, 0x90, 0x0b, 0xbc, 0xf0, 0x0b, 0xe2, 0x50, 0x0e,
    0xe8, 0xb0, 0x0e, 0x1b, 0x0e, 0x23, 0x0e, 0xf8, 0xa0, 0x0f, 0x46, 0x81, 0x14, 0xd8, 0x61, 0x82,
    0x20, 0x00, 0x1b, 0x80, 0x0d, 0x83, 0xf1, 0x0e, 0xef, 0xb0, 0x21, 0x80, 0x87, 0x0d, 0xc3, 0xe0,
    0x0e, 0xf1, 0x40, 0xa2, 0x2d, 0x2c, 0xcd, 0x6d, 0x82, 0x70, 0x07, 0x6e, 0x30, 0x41, 0x18, 0xca,
    0x60, 0xc3, 0x50, 0x0f, 0xc3, 0xb0, 0x81, 0x30, 0xe8, 0x61, 0x0c, 0xec, 0x61, 0x43, 0xe1, 0x0e,
    0xf3, 0x00, 0xc0, 0xc1, 0x3d, 0x10, 0x11, 0x93, 0x0b, 0x73, 0x1b, 0x43, 0x2b, 0x9b, 0x9b, 0x20,
    0x0c, 0x66, 0x40, 0xc3, 0x8c, 0xed, 0x2d, 0x8c, 0x6e, 0x6e, 0x82, 0x30, 0x9c, 0x01, 0x8b, 0x34,
    0xb7, 0x39, 0xba, 0xb9, 0x09, 0xc2, 0x80, 0x06, 0x24, 0xd2, 0xdc, 0xe8, 0xe6, 0x26, 0x08, 0x43,
    0x1a, 0x10, 0xa1, 0x2b, 0xc3, 0xfb, 0x62, 0x7b, 0x0b, 0x23, 0x9b, 0x20, 0x0c, 0x6a, 0x40, 0x84,
    0xae, 0x0c, 0xef, 0xcb, 0xed, 0x4d, 0xae, 0x8d, 0x09, 0x5d, 0x19, 0xde, 0xd7, 0x1c, 0xdd, 0x9b,
    0x5c, 0x19, 0x8b, 0xba, 0x34, 0x37, 0xba, 0xb9, 0x09, 0xc2, 0xb0, 0x06, 0x1b, 0xa0, 0x7c, 0xd0,
    0x87, 0x7d, 0xe0, 0x87, 0x7e, 0xf0, 0x87, 0x7f, 0x00, 0x89, 0x90, 0x10, 0x89, 0x91, 0x18, 0x03,
    0x92, 0x20, 0x4a, 0xc2, 0x24, 0xaa, 0xb0, 0xb1, 0xd9, 0xb5, 0xb9, 0xa4, 0x91, 0x95, 0xb9, 0xd1,
    0x4d, 0x09, 0x82, 0x2a, 0x64, 0x78, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x53, 0x02,
    0xa2, 0x09, 0x19, 0x9e, 0x8b, 0x5d, 0x18, 0x9b, 0x5d, 0x99, 0xdc, 0x94, 0xc0, 0xa8, 0x43, 0x86,
    0xe7, 0x32, 0x87, 0x16, 0x46, 0x56, 0x26, 0xd7, 0xf4, 0x46, 0x56, 0xc6, 0x36, 0x25, 0x40, 0xca,
    0x90, 0xe1, 0xb9, 0xc8, 0x95, 0xcd, 0xbd, 0xd5, 0xc9, 0x8d, 0x95, 0xcd, 0x4d, 0x09, 0xde, 0xa0,
    0x12, 0x19, 0x9e, 0x0b, 0x5d, 0x1e, 0x5c, 0x59, 0x90, 0x9b, 0xdb, 0x1b, 0x5d, 0x18, 0x5d, 0xda,
    0x9b, 0xdb, 0xdc, 0x14, 0x81, 0x1d, 0xe2, 0xa1, 0x0e, 0x19, 0x9e, 0x4b, 0x99, 0x1b, 0x9d, 0x5c,
    0x1e, 0xd4, 0x5b, 0x9a, 0x1b, 0xdd, 0xdc, 0x94, 0xe0, 0x1e, 0xba, 0x90, 0xe1, 0xb9, 0x8c, 0xbd,
    0xd5, 0xb9, 0xd1, 0x95, 0xc9, 0xcd, 0x4d, 0x09, 0x4c, 0x02, 0x00, 0x00, 0x79, 0x18, 0x00, 0x00,
    0x51, 0x00, 0x00, 0x00, 0x33, 0x08, 0x80, 0x1c, 0xc4, 0xe1, 0x1c, 0x66, 0x14, 0x01, 0x3d, 0x88,
    0x43, 0x38, 0x84, 0xc3, 0x8c, 0x42, 0x80, 0x07, 0x79, 0x78, 0x07, 0x73, 0x98, 0x71, 0x0c, 0xe6,
    0x00, 0x0f, 0xed, 0x10, 0x0e, 0xf4, 0x80, 0x0e, 0x33, 0x0c, 0x42, 0x1e, 0xc2, 0xc1, 0x1d, 0xce,
    0xa1, 0x1c, 0x66, 0x30, 0x05, 0x3d, 0x88, 0x43, 0x38, 0x84, 0x83, 0x1b, 0xcc, 0x03, 0x3d, 0xc8,
    0x43, 0x3d, 0x8c, 0x03, 0x3d, 0xcc, 0x78, 0x8c, 0x74, 0x70, 0x07, 0x7b, 0x08, 0x07, 0x79, 0x48,
    0x87, 0x70, 0x70, 0x07, 0x7a, 0x70, 0x03, 0x76, 0x78, 0x87, 0x70, 0x20, 0x87, 0x19, 0xcc, 0x11,
    0x0e, 0xec, 0x90, 0x0e, 0xe1, 0x30, 0x0f, 0x6e, 0x30, 0x0f, 0xe3, 0xf0, 0x0e, 0xf0, 0x50, 0x0e,
    0x33, 0x10, 0xc4, 0x1d, 0xde, 0x21, 0x1c, 0xd8, 0x21, 0x1d, 0xc2, 0x61, 0x1e, 0x66, 0x30, 0x89,
    0x3b, 0xbc, 0x83, 0x3b, 0xd0, 0x43, 0x39, 0xb4, 0x03, 0x3c, 0xbc, 0x83, 0x3c, 0x84, 0x03, 0x3b,
    0xcc, 0xf0, 0x14, 0x76, 0x60, 0x07, 0x7b, 0x68, 0x07, 0x37, 0x68, 0x87, 0x72, 0x68, 0x07, 0x37,
    0x80, 0x87, 0x70, 0x90, 0x87, 0x70, 0x60, 0x07, 0x76, 0x28, 0x07, 0x76, 0xf8, 0x05, 0x76, 0x78,
    0x87, 0x77, 0x80, 0x87, 0x5f, 0x08, 0x87, 0x71, 0x18, 0x87, 0x72, 0x98, 0x87, 0x79, 0x98, 0x81,
    0x2c, 0xee, 0xf0, 0x0e, 0xee, 0xe0, 0x0e, 0xf5, 0xc0, 0x0e, 0xec, 0x30, 0x03, 0x62, 0xc8, 0xa1,
    0x1c, 0xe4, 0xa1, 0x1c, 0xcc, 0xa1, 0x1c, 0xe4, 0xa1, 0x1c, 0xdc, 0x61, 0x1c, 0xca, 0x21, 0x1c,
    0xc4, 0x81, 0x1d, 0xca, 0x61, 0x06, 0xd6, 0x90, 0x43, 0x39, 0xc8, 0x43, 0x39, 0x98, 0x43, 0x39,
    0xc8, 0x43, 0x39, 0xb8, 0xc3, 0x38, 0x94, 0x43, 0x38, 0x88, 0x03, 0x3b, 0x94, 0xc3, 0x2f, 0xbc,
    0x83, 0x3c, 0xfc, 0x82, 0x3b, 0xd4, 0x03, 0x3b, 0xb0, 0xc3, 0x0c, 0xc4, 0x21, 0x07, 0x7c, 0x70,
    0x03, 0x7a, 0x28, 0x87, 0x76, 0x80, 0x87, 0x19, 0xd1, 0x43, 0x0e, 0xf8, 0xe0, 0x06, 0xe4, 0x20,
    0x0e, 0xe7, 0xe0, 0x06, 0xf6, 0x10, 0x0e, 0xf2, 0xc0, 0x0e, 0xe1, 0x90, 0x0f, 0xef, 0x50, 0x0f,
    0xf4, 0x30, 0x83, 0x81, 0xc8, 0x01, 0x1f, 0xdc, 0x40, 0x1c, 0xe4, 0xa1, 0x1c, 0xc2, 0x61, 0x1d,
    0xdc, 0x40, 0x1c, 0xe4, 0x01, 0x00, 0x00, 0x00, 0x71, 0x20, 0x00, 0x00, 0x35, 0x00, 0x00, 0x00,
    0xa6, 0x40, 0x0d, 0x97, 0xef, 0x3c, 0x3e, 0xd0, 0x34, 0xce, 0x04, 0x4c, 0x44, 0x08, 0x34, 0xc3,
    0x42, 0x98, 0x01, 0x34, 0x5c, 0xbe, 0xf3, 0xf8, 0x01, 0xd2, 0x00, 0x11, 0xe6, 0x17, 0xb7, 0x6d,
    0x04, 0xd0, 0x70, 0xf9, 0xce, 0xe3, 0x07, 0x48, 0x03, 0x44, 0x98, 0x8f, 0xdc, 0xb6, 0x25, 0x6c,
    0xc3, 0xe5, 0x3b, 0x8f, 0x2f, 0x04, 0x54, 0x51, 0x10, 0x51, 0xe9, 0x00, 0x43, 0x49, 0x18, 0x80,
    0x80, 0xf9, 0xc5, 0x6d, 0x1b, 0xc2, 0x36, 0x5c, 0xbe, 0xf3, 0xf8, 0x42, 0x40, 0x15, 0x05, 0x11,
    0x95, 0x0e, 0x30, 0x94, 0x84, 0x01, 0x08, 0x98, 0x8f, 0xdc, 0xb6, 0x2d, 0x74, 0xc3, 0xe5, 0x3b,
    0x8f, 0x2f, 0x44, 0x04, 0x30, 0x11, 0x21, 0xd0, 0x0c, 0x0b, 0xf1, 0x45, 0x0e, 0xb3, 0x21, 0xcd,
    0x80, 0x34, 0x86, 0x15, 0x50, 0xc3, 0xe5, 0x3b, 0x8f, 0xbf, 0x10, 0x06, 0x20, 0x60, 0x5f, 0xad,
    0xb7, 0xce, 0x77, 0xdb, 0x36, 0x70, 0x0d, 0x97, 0xef, 0x3c, 0x7e, 0x04, 0x58, 0x1b, 0x55, 0x14,
    0x44, 0x54, 0x3a, 0xc0, 0xe0, 0x23, 0xb7, 0x6d, 0x02, 0xd8, 0x70, 0xf9, 0xce, 0xe3, 0x47, 0x80,
    0xb5, 0x51, 0x45, 0x41, 0x44, 0xec, 0xe4, 0x44, 0x84, 0x8f, 0xdc, 0xb6, 0x1d, 0x54, 0xc3, 0xe5,
    0x3b, 0x8f, 0x2f, 0x01, 0xcc, 0xb3, 0x10, 0x25, 0x51, 0x11, 0x8b, 0x5f, 0xdc, 0xb6, 0x05, 0x48,
    0xc3, 0xe5, 0x3b, 0x8f, 0x3f, 0x1d, 0x11, 0x01, 0x0c, 0xe2, 0xe0, 0x23, 0xb7, 0x6d, 0x00, 0x04,
    0x03, 0x20, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x48, 0x41, 0x53, 0x48, 0x14, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xac, 0x8c, 0x04, 0x1c, 0xbf, 0xae, 0xd6, 0x94, 0x30, 0x41, 0x5c, 0x59,
    0x1b, 0x17, 0x89, 0x58, 0x44, 0x58, 0x49, 0x4c, 0xe4, 0x16, 0x00, 0x00, 0x66, 0x00, 0x05, 0x00,
    0xb9, 0x05, 0x00, 0x00, 0x44, 0x58, 0x49, 0x4c, 0x06, 0x01, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0xcc, 0x16, 0x00, 0x00, 0x42, 0x43, 0xc0, 0xde, 0x21, 0x0c, 0x00, 0x00, 0xb0, 0x05, 0x00, 0x00,
    0x0b, 0x82, 0x20, 0x00, 0x02, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x07, 0x81, 0x23, 0x91,
    0x41, 0xc8, 0x04, 0x49, 0x06, 0x10, 0x32, 0x39, 0x92, 0x01, 0x84, 0x0c, 0x25, 0x05, 0x08, 0x19,
    0x1e, 0x04, 0x8b, 0x62, 0x80, 0x18, 0x45, 0x02, 0x42, 0x92, 0x0b, 0x42, 0xc4, 0x10, 0x32, 0x14,
    0x38, 0x08, 0x18, 0x4b, 0x0a, 0x32, 0x62, 0x88, 0x48, 0x90, 0x14, 0x20, 0x43, 0x46, 0x88, 0xa5,
    0x00, 0x19, 0x32, 0x42, 0xe4, 0x48, 0x0e, 0x90, 0x11, 0x23, 0xc4, 0x50, 0x41, 0x51, 0x81, 0x8c,
    0xe1, 0x83, 0xe5, 0x8a, 0x04, 0x31, 0x46, 0x06, 0x51, 0x18, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,
    0x1b, 0x8c, 0xe0, 0xff, 0xff, 0xff, 0xff, 0x07, 0x40, 0x02, 0xa8, 0x0d, 0x84, 0xf0, 0xff, 0xff,
    0xff, 0xff, 0x03, 0x20, 0x6d, 0x30, 0x86, 0xff, 0xff, 0xff, 0xff, 0x1f, 0x00, 0x09, 0xa8, 0x00,
    0x49, 0x18, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x13, 0x82, 0x60, 0x42, 0x20, 0x4c, 0x08, 0x06,
    0x00, 0x00, 0x00, 0x00, 0x89, 0x20, 0x00, 0x00, 0x9d, 0x00, 0x00, 0x00, 0x32, 0x22, 0x88, 0x09,
    0x20, 0x64, 0x85, 0x04, 0x13, 0x23, 0xa4, 0x84, 0x04, 0x13, 0x23, 0xe3, 0x84, 0xa1, 0x90, 0x14,
    0x12, 0x4c, 0x8c, 0x8c, 0x0b, 0x84, 0xc4, 0x4c, 0x10, 0xe4, 0xc1, 0x08, 0x40, 0x09, 0x00, 0x0a,
    0xe6, 0x08, 0xc0, 0xa0, 0x0c, 0xc3, 0x30, 0x10, 0x31, 0x47, 0x80, 0x90, 0x71, 0xcf, 0x70, 0xf9,
    0x13, 0xf6, 0x10, 0x92, 0x1f, 0x02, 0xcd, 0xb0, 0x10, 0x28, 0x38, 0xca, 0x02, 0x0c, 0xc8, 0x30,
    0x0c, 0xc3, 0x30, 0x18, 0x03, 0x25, 0x37, 0x0d, 0x97, 0x3f, 0x61, 0x0f, 0x21, 0xf9, 0x2b, 0x21,
    0xad, 0xc4, 0xe4, 0x23, 0xb7, 0x8d, 0x8a, 0x61, 0x18, 0x86, 0xa1, 0x1c, 0xcb, 0x80, 0x0c, 0x83,
    0x31, 0x10, 0x53, 0x88, 0x61, 0x18, 0x06, 0x72, 0x66, 0x00, 0xca, 0x00, 0x0d, 0x03, 0x45, 0x85,
    0x80, 0x06, 0x08, 0xa2, 0xe9, 0xa6, 0xe1, 0xf2, 0x27, 0xec, 0x21, 0x24, 0x7f, 0x25, 0xa4, 0x95,
    0x98, 0xfc, 0xe2, 0xb6, 0x51, 0x01, 0x41, 0x10, 0x34, 0x14, 0xa6, 0x1a, 0x10, 0x04, 0x82, 0x20,
    0x68, 0x18, 0x06, 0x88, 0xac, 0xa3, 0x86, 0xcb, 0x9f, 0xb0, 0x87, 0x90, 0x7c, 0x6e, 0xa3, 0x8a,
    0x95, 0x98, 0x7c, 0xe4, 0xb6, 0x11, 0x31, 0x0c, 0xc3, 0x50, 0x08, 0x6c, 0x40, 0x06, 0xca, 0x8e,
    0x1a, 0x2e, 0x7f, 0xc2, 0x1e, 0x42, 0xf2, 0xb9, 0x8d, 0x2a, 0x56, 0x62, 0xf2, 0x8b, 0xdb, 0x46,
    0x04, 0x04, 0x41, 0x50, 0x21, 0xb6, 0x01, 0x19, 0x88, 0xbb, 0x6d, 0xb8, 0xfc, 0x09, 0x7b, 0x08,
    0xc9, 0x5f, 0x09, 0xc9, 0xa1, 0x22, 0x81, 0x48, 0x23, 0xe7, 0x21, 0xa2, 0x09, 0x21, 0x24, 0x24,
    0x0c, 0x43, 0x21, 0x90, 0x01, 0xf1, 0xe8, 0x3b, 0x68, 0xb8, 0xfc, 0x09, 0x7b, 0x08, 0xc9, 0x5f,
    0x09, 0x69, 0x43, 0x9a, 0x01, 0x11, 0xc3, 0x30, 0x18, 0x73, 0x04, 0x41, 0x29, 0x90, 0x21, 0x1c,
    0x44, 0x1a, 0x07, 0x02, 0x0e, 0x93, 0xa6, 0x88, 0x12, 0x26, 0x7f, 0xc3, 0x26, 0x42, 0x1b, 0x86,
    0x88, 0x90, 0xa4, 0x8d, 0x2a, 0x0a, 0x22, 0x42, 0xc1, 0x40, 0xe6, 0x30, 0x02, 0x01, 0xcd, 0xd4,
    0x06, 0xe3, 0xc0, 0x0e, 0xe1, 0x30, 0x0f, 0xf3, 0xe0, 0x06, 0xb4, 0x50, 0x0e, 0xf8, 0x40, 0x0f,
    0xf5, 0x20, 0x0f, 0xe5, 0x20, 0x07, 0xa4, 0xc0, 0x07, 0xf6, 0x50, 0x0e, 0xe3, 0x40, 0x0f, 0xef,
    0x20, 0x0f, 0x7c, 0x60, 0x0e, 0xec, 0xf0, 0x0e, 0xe1, 0x40, 0x0f, 0x6c, 0x00, 0x06, 0x74, 0xe0,
    0x07, 0x60, 0xe0, 0x07, 0x7a, 0xa0, 0x07, 0xed, 0x90, 0x0e, 0xf0, 0x30, 0x0f, 0xbf, 0x40, 0x0f,
    0xf9, 0x00, 0x0f, 0xe5, 0x80, 0x82, 0x61, 0x26, 0x31, 0x18, 0x07, 0x76, 0x08, 0x87, 0x79, 0x98,
    0x07, 0x37, 0xa0, 0x85, 0x72, 0xc0, 0x07, 0x7a, 0xa8, 0x07, 0x79, 0x28, 0x07, 0x39, 0x20, 0x05,
    0x3e, 0xb0, 0x87, 0x72, 0x18, 0x07, 0x7a, 0x78, 0x07, 0x79, 0xe0, 0x03, 0x73, 0x60, 0x87, 0x77,
    0x08, 0x07, 0x7a, 0x60, 0x03, 0x30, 0xa0, 0x03, 0x3f, 0x00, 0x03, 0x3f, 0x40, 0x02, 0x9a, 0x92,
    0x7a, 0x9a, 0x34, 0x45, 0x94, 0x30, 0xf9, 0x2b, 0xbc, 0x61, 0x13, 0xa1, 0x0d, 0x43, 0x44, 0x48,
    0xd2, 0x46, 0x15, 0x05, 0x11, 0xa1, 0x60, 0x20, 0x76, 0x18, 0x41, 0x18, 0x66, 0x92, 0x83, 0x71,
    0x60, 0x87, 0x70, 0x98, 0x87, 0x79, 0x70, 0x03, 0x59, 0xb8, 0x85, 0x59, 0xa0, 0x07, 0x79, 0xa8,
    0x87, 0x71, 0xa0, 0x87, 0x7a, 0x90, 0x87, 0x72, 0x20, 0x07, 0x51, 0xa8, 0x07, 0x73, 0x30, 0x87,
    0x72, 0x90, 0x07, 0x3e, 0xb0, 0x87, 0x72, 0x18, 0x07, 0x7a, 0x78, 0x07, 0x79, 0xe0, 0x83, 0x7a,
    0x70, 0x87, 0x79, 0x48, 0x87, 0x73, 0x70, 0x87, 0x72, 0x20, 0x07, 0x30, 0x48, 0x07, 0x77, 0xa0,
    0x07, 0x36, 0x00, 0x03, 0x39, 0xf0, 0x03, 0x30, 0xf0, 0x03, 0x14, 0xb8, 0xf4, 0xce, 0xd4, 0x8d,
    0x03, 0x3b, 0x84, 0xc3, 0x3c, 0xcc, 0x83, 0x1b, 0xc8, 0xc2, 0x2d, 0xcc, 0x02, 0x3d, 0xc8, 0x43,
    0x3d, 0x8c, 0x03, 0x3d, 0xd4, 0x83, 0x3c, 0x94, 0x03, 0x39, 0x88, 0x42, 0x3d, 0x98, 0x83, 0x39,
    0x94, 0x83, 0x3c, 0xf0, 0x41, 0x3a, 0xb8, 0x03, 0x3d, 0xf8, 0x01, 0x0a, 0x06, 0x8a, 0xaf, 0xd9,
    0x00, 0x85, 0xe0, 0x9c, 0x46, 0x9a, 0x80, 0x66, 0x92, 0x90, 0x33, 0x0c, 0xc3, 0x30, 0x0c, 0xc3,
    0x30, 0x40, 0xc3, 0x30, 0x0c, 0x34, 0xdf, 0x24, 0x4d, 0x11, 0x25, 0x4c, 0x3e, 0x0b, 0x30, 0xcf,
    0x42, 0x44, 0xec, 0x04, 0x4c, 0x04, 0x0a, 0x06, 0xaa, 0xe7, 0x08, 0x40, 0x61, 0x0a, 0x00, 0x00,
    0x13, 0x14, 0x72, 0xc0, 0x87, 0x74, 0x60, 0x87, 0x36, 0x68, 0x87, 0x79, 0x68, 0x03, 0x72, 0xc0,
    0x87, 0x0d, 0xaf, 0x50, 0x0e, 0x6d, 0xd0, 0x0e, 0x7a, 0x50, 0x0e, 0x6d, 0x00, 0x0f, 0x7a, 0x30,
    0x07, 0x72, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90, 0x0e, 0x71, 0xa0, 0x07, 0x73, 0x20, 0x07,
    0x6d, 0x90, 0x0e, 0x78, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90, 0x0e, 0x71, 0x60, 0x07, 0x7a,
    0x30, 0x07, 0x72, 0xd0, 0x06, 0xe9, 0x30, 0x07, 0x72, 0xa0, 0x07, 0x73, 0x20, 0x07, 0x6d, 0x90,
    0x0e, 0x76, 0x40, 0x07, 0x7a, 0x60, 0x07, 0x74, 0xd0, 0x06, 0xe6, 0x10, 0x07, 0x76, 0xa0, 0x07,
    0x73, 0x20, 0x07, 0x6d, 0x60, 0x0e, 0x73, 0x20, 0x07, 0x7a, 0x30, 0x07, 0x72, 0xd0, 0x06, 0xe6,
    0x60, 0x07, 0x74, 0xa0, 0x07, 0x76, 0x40, 0x07, 0x6d, 0xe0, 0x0e, 0x78, 0xa0, 0x07, 0x71, 0x60,
    0x07, 0x7a, 0x30, 0x07, 0x72, 0xa0, 0x07, 0x76, 0x40, 0x07, 0x43, 0x9e, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x86, 0x3c, 0x04, 0x10, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x0c, 0x79, 0x12, 0x20, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x18, 0xf2, 0x30, 0x40, 0x00, 0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0xe4,
    0x71, 0x80, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60, 0xc8, 0x13, 0x01, 0x01,
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0x90, 0x67, 0x02, 0x02, 0x20, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x21, 0x8f, 0x05, 0x04, 0xc0, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x43, 0x9e, 0x0c, 0x08, 0x80, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x86, 0x3c, 0x1c, 0x10, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0c, 0x79, 0x3e,
    0x20, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0xf2, 0x8c, 0x01, 0x10, 0x00,
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x64, 0x81, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
    0x32, 0x1e, 0x98, 0x18, 0x19, 0x11, 0x4c, 0x90, 0x8c, 0x09, 0x26, 0x47, 0xc6, 0x04, 0x43, 0x1a,
    0x4a, 0xa0, 0x18, 0x4a, 0x62, 0x04, 0xa0, 0x2c, 0x8a, 0xa0, 0x30, 0x0a, 0xa2, 0x10, 0x0a, 0xae,
    0x00, 0x03, 0x48, 0x1c, 0x01, 0xa0, 0xbb, 0x40, 0x68, 0x9d, 0x01, 0xa0, 0x76, 0x06, 0x80, 0xe0,
    0x19, 0x00, 0x92, 0x67, 0x00, 0x88, 0x9e, 0x01, 0x20, 0x7b, 0x06, 0x80, 0xce, 0x19, 0x00, 0x00,
    0x79, 0x18, 0x00, 0x00, 0x5a, 0x00, 0x00, 0x00, 0x1a, 0x03, 0x4c, 0x90, 0x46, 0x02, 0x13, 0x44,
    0x8f, 0x0c, 0x6f, 0xec, 0xed, 0x4d, 0x0c, 0x24, 0xc6, 0x25, 0xc7, 0x45, 0xc6, 0x06, 0x46, 0xc6,
    0x25, 0xe6, 0x06, 0x04, 0x45, 0x26, 0x86, 0x4c, 0x06, 0xc7, 0xec, 0x46, 0xe6, 0x26, 0x65, 0x43,
    0x10, 0x4c, 0x10, 0x06, 0x66, 0x82, 0x30, 0x34, 0x1b, 0x84, 0x81, 0x98, 0x20, 0x0c, 0xce, 0x06,
    0x61, 0x30, 0x28, 0x8c, 0xcd, 0x6d, 0x18, 0x10, 0x82, 0x98, 0x20, 0x0c, 0xcf, 0x04, 0xe1, 0x0c,
    0x3e, 0x02, 0x13, 0x84, 0x01, 0xda, 0x90, 0x28, 0x0b, 0xa3, 0x28, 0x43, 0xa3, 0x00, 0x1b, 0x92,
    0x61, 0x61, 0x94, 0x61, 0x68, 0x14, 0x60, 0x82, 0x30, 0x44, 0x13, 0x84, 0x35, 0xc8, 0x36, 0x08,
    0x8a, 0xb1, 0x21, 0x81, 0x22, 0x46, 0x81, 0x06, 0x48, 0x91, 0x36, 0x0c, 0xce, 0x33, 0x4d, 0x10,
    0xda, 0x40, 0x9b, 0x20, 0x88, 0xc1, 0xb5, 0x61, 0x51, 0x2a, 0x46, 0x51, 0x86, 0xc6, 0xb2, 0x2c,
    0x60, 0x82, 0x00, 0x07, 0xdb, 0x04, 0x61, 0x90, 0x26, 0x08, 0xc3, 0xb4, 0x41, 0x18, 0xb4, 0x0d,
    0xcb, 0x80, 0x31, 0xca, 0x30, 0x64, 0x96, 0x65, 0x6d, 0x13, 0x04, 0x39, 0xe0, 0x26, 0x08, 0x03,
    0xb5, 0x41, 0x18, 0xbc, 0x0d, 0x0b, 0xd4, 0x31, 0x0a, 0x34, 0x64, 0x96, 0x65, 0x7d, 0x1b, 0x86,
    0x8b, 0x03, 0x83, 0x09, 0x02, 0x1d, 0x74, 0x13, 0x84, 0xa1, 0xda, 0x80, 0x28, 0x62, 0xc0, 0x28,
    0xca, 0x30, 0x06, 0xc0, 0x86, 0x80, 0x0c, 0x26, 0x08, 0x76, 0xe0, 0x6d, 0x40, 0x14, 0x33, 0x60,
    0x14, 0x65, 0x50, 0x80, 0x0d, 0xc1, 0x19, 0x6c, 0x20, 0xa8, 0x30, 0x28, 0x03, 0x34, 0x98, 0x20,
    0x08, 0x00, 0x89, 0xb6, 0xb0, 0x34, 0xb7, 0x09, 0xc2, 0x1d, 0x60, 0x13, 0x84, 0xc1, 0xda, 0x30,
    0xb4, 0xc1, 0x30, 0x6c, 0x20, 0x14, 0x36, 0xf0, 0xdc, 0x60, 0x43, 0xa1, 0x06, 0x6b, 0x00, 0xa4,
    0xc1, 0x1b, 0x54, 0x61, 0x63, 0xb3, 0x6b, 0x73, 0x49, 0x23, 0x2b, 0x73, 0xa3, 0x9b, 0x12, 0x04,
    0x55, 0xc8, 0xf0, 0x5c, 0xec, 0xca, 0xe4, 0xe6, 0xd2, 0xde, 0xdc, 0xa6, 0x04, 0x44, 0x13, 0x32,
    0x3c, 0x17, 0xbb, 0x30, 0x36, 0xbb, 0x32, 0xb9, 0x29, 0x81, 0x51, 0x87, 0x0c, 0xcf, 0x65, 0x0e,
    0x2d, 0x8c, 0xac, 0x4c, 0xae, 0xe9, 0x8d, 0xac, 0x8c, 0x6d, 0x4a, 0x80, 0x94, 0x21, 0xc3, 0x73,
    0x91, 0x2b, 0x9b, 0x7b, 0xab, 0x93, 0x1b, 0x2b, 0x9b, 0x9b, 0x12, 0xa0, 0x41, 0x1d, 0x32, 0x3c,
    0x97, 0x32, 0x37, 0x3a, 0xb9, 0x3c, 0xa8, 0xb7, 0x34, 0x37, 0xba, 0xb9, 0x29, 0xc1, 0x1b, 0x00,
    0x79, 0x18, 0x00, 0x00, 0x51, 0x00, 0x00, 0x00, 0x33, 0x08, 0x80, 0x1c, 0xc4, 0xe1, 0x1c, 0x66,
    0x14, 0x01, 0x3d, 0x88, 0x43, 0x38, 0x84, 0xc3, 0x8c, 0x42, 0x80, 0x07, 0x79, 0x78, 0x07, 0x73,
    0x98, 0x71, 0x0c, 0xe6, 0x00, 0x0f, 0xed, 0x10, 0x0e, 0xf4, 0x80, 0x0e, 0x33, 0x0c, 0x42, 0x1e,
    0xc2, 0xc1, 0x1d, 0xce, 0xa1, 0x1c, 0x66, 0x30, 0x05, 0x3d, 0x88, 0x43, 0x38, 0x84, 0x83, 0x1b,
    0xcc, 0x03, 0x3d, 0xc8, 0x43, 0x3d, 0x8c, 0x03, 0x3d, 0xcc, 0x78, 0x8c, 0x74, 0x70, 0x07, 0x7b,
    0x08, 0x07, 0x79, 0x48, 0x87, 0x70, 0x70, 0x07, 0x7a, 0x70, 0x03, 0x76, 0x78, 0x87, 0x70, 0x20,
    0x87, 0x19, 0xcc, 0x11, 0x0e, 0xec, 0x90, 0x0e, 0xe1, 0x30, 0x0f, 0x6e, 0x30, 0x0f, 0xe3, 0xf0,
    0x0e, 0xf0, 0x50, 0x0e, 0x33, 0x10, 0xc4, 0x1d, 0xde, 0x21, 0x1c, 0xd8, 0x21, 0x1d, 0xc2, 0x61,
    0x1e, 0x66, 0x30, 0x89, 0x3b, 0xbc, 0x83, 0x3b, 0xd0, 0x43, 0x39, 0xb4, 0x03, 0x3c, 0xbc, 0x83,
    0x3c, 0x84, 0x03, 0x3b, 0xcc, 0xf0, 0x14, 0x76, 0x60, 0x07, 0x7b, 0x68, 0x07, 0x37, 0x68, 0x87,
    0x72, 0x68, 0x07, 0x37, 0x80, 0x87, 0x70, 0x90, 0x87, 0x70, 0x60, 0x07, 0x76, 0x28, 0x07, 0x76,
    0xf8, 0x05, 0x76, 0x78, 0x87, 0x77, 0x80, 0x87, 0x5f, 0x08, 0x87, 0x71, 0x18, 0x87, 0x72, 0x98,
    0x87, 0x79, 0x98, 0x81, 0x2c, 0xee, 0xf0, 0x0e, 0xee, 0xe0, 0x0e, 0xf5, 0xc0, 0x0e, 0xec, 0x30,
    0x03, 0x62, 0xc8, 0xa1, 0x1c, 0xe4, 0xa1, 0x1c, 0xcc, 0xa1, 0x1c, 0xe4, 0xa1, 0x1c, 0xdc, 0x61,
    0x1c, 0xca, 0x21, 0x1c, 0xc4, 0x81, 0x1d, 0xca, 0x61, 0x06, 0xd6, 0x90, 0x43, 0x39, 0xc8, 0x43,
    0x39, 0x98, 0x43, 0x39, 0xc8, 0x43, 0x39, 0xb8, 0xc3, 0x38, 0x94, 0x43, 0x38, 0x88, 0x03, 0x3b,
    0x94, 0xc3, 0x2f, 0xbc, 0x83, 0x3c, 0xfc, 0x82, 0x3b, 0xd4, 0x03, 0x3b, 0xb0, 0xc3, 0x0c, 0xc4,
    0x21, 0x07, 0x7c, 0x70, 0x03, 0x7a, 0x28, 0x87, 0x76, 0x80, 0x87, 0x19, 0xd1, 0x43, 0x0e, 0xf8,
    0xe0, 0x06, 0xe4, 0x20, 0x0e, 0xe7, 0xe0, 0x06, 0xf6, 0x10, 0x0e, 0xf2, 0xc0, 0x0e, 0xe1, 0x90,
    0x0f, 0xef, 0x50, 0x0f, 0xf4, 0x30, 0x83, 0x81, 0xc8, 0x01, 0x1f, 0xdc, 0x40, 0x1c, 0xe4, 0xa1,
    0x1c, 0xc2, 0x61, 0x1d, 0xdc, 0x40, 0x1c, 0xe4, 0x01, 0x00, 0x00, 0x00, 0x71, 0x20, 0x00, 0x00,
    0x35, 0x00, 0x00, 0x00, 0xa6, 0x40, 0x0d, 0x97, 0xef, 0x3c, 0x3e, 0xd0, 0x34, 0xce, 0x04, 0x4c,
    0x44, 0x08, 0x34, 0xc3, 0x42, 0x98, 0x01, 0x34, 0x5c, 0xbe, 0xf3, 0xf8, 0x01, 0xd2, 0x00, 0x11,
    0xe6, 0x17, 0xb7, 0x6d, 0x04, 0xd0, 0x70, 0xf9, 0xce, 0xe3, 0x07, 0x48, 0x03, 0x44, 0x98, 0x8f,
    0xdc, 0xb6, 0x25, 0x6c, 0xc3, 0xe5, 0x3b, 0x8f, 0x2f, 0x04, 0x54, 0x51, 0x10, 0x51, 0xe9, 0x00,
    0x43, 0x49, 0x18, 0x80, 0x80, 0xf9, 0xc5, 0x6d, 0x1b, 0xc2, 0x36, 0x5c, 0xbe, 0xf3, 0xf8, 0x42,
    0x40, 0x15, 0x05, 0x11, 0x95, 0x0e, 0x30, 0x94, 0x84, 0x01, 0x08, 0x98, 0x8f, 0xdc, 0xb6, 0x2d,
    0x74, 0xc3, 0xe5, 0x3b, 0x8f, 0x2f, 0x44, 0x04, 0x30, 0x11, 0x21, 0xd0, 0x0c, 0x0b, 0xf1, 0x45,
    0x0e, 0xb3, 0x21, 0xcd, 0x80, 0x34, 0x86, 0x15, 0x50, 0xc3, 0xe5, 0x3b, 0x8f, 0xbf, 0x10, 0x06,
    0x20, 0x60, 0x5f, 0xad, 0xb7, 0xce, 0x77, 0xdb, 0x36, 0x70, 0x0d, 0x97, 0xef, 0x3c, 0x7e, 0x04,
    0x58, 0x1b, 0x55, 0x14, 0x44, 0x54, 0x3a, 0xc0, 0xe0, 0x23, 0xb7, 0x6d, 0x02, 0xd8, 0x70, 0xf9,
    0xce, 0xe3, 0x47, 0x80, 0xb5, 0x51, 0x45, 0x41, 0x44, 0xec, 0xe4, 0x44, 0x84, 0x8f, 0xdc, 0xb6,
    0x1d, 0x54, 0xc3, 0xe5, 0x3b, 0x8f, 0x2f, 0x01, 0xcc, 0xb3, 0x10, 0x25, 0x51, 0x11, 0x8b, 0x5f,
    0xdc, 0xb6, 0x05, 0x48, 0xc3, 0xe5, 0x3b, 0x8f, 0x3f, 0x1d, 0x11, 0x01, 0x0c, 0xe2, 0xe0, 0x23,
    0xb7, 0x6d, 0x00, 0x04, 0x03, 0x20, 0x0d, 0x00, 0x61, 0x20, 0x00, 0x00, 0xa7, 0x03, 0x00, 0x00,
    0x13, 0x04, 0xb4, 0x10, 0x0b, 0x04, 0x00, 0x00, 0x35, 0x00, 0x00, 0x00, 0x34, 0xcc, 0x00, 0x14,
    0x48, 0x59, 0x0a, 0x14, 0xec, 0x40, 0xc9, 0x0e, 0x94, 0x5d, 0xf9, 0xff, 0x1f, 0x54, 0x42, 0x0d,
    0x14, 0x54, 0x19, 0x0a, 0x94, 0x51, 0x21, 0x15, 0xa6, 0x40, 0xf1, 0x95, 0x41, 0xf9, 0x14, 0x26,
    0x50, 0xa9, 0x56, 0xab, 0x56, 0x2b, 0x94, 0x39, 0x73, 0xe6, 0xac, 0x41, 0x79, 0xf2, 0xe2, 0xc3,
    0x07, 0x14, 0x20, 0xff, 0x41, 0xf9, 0x0f, 0x94, 0x46, 0xe9, 0x06, 0x14, 0x4f, 0x59, 0x02, 0x95,
    0x24, 0x44, 0x71, 0x94, 0x42, 0x15, 0x90, 0x51, 0x02, 0x65, 0x30, 0x02, 0x50, 0x04, 0x04, 0x8d,
    0x00, 0x8c, 0x11, 0x80, 0x20, 0x08, 0xe2, 0xdf, 0x0c, 0xc0, 0x18, 0x01, 0x48, 0x82, 0x20, 0xbe,
    0x8d, 0x11, 0x80, 0x28, 0x08, 0x82, 0xdc, 0x18, 0x01, 0x08, 0x82, 0x20, 0xfe, 0x0b, 0x63, 0x04,
    0x20, 0x08, 0x82, 0x20, 0x18, 0x8c, 0x11, 0xac, 0xb5, 0x5a, 0xab, 0xdf, 0x18, 0x01, 0x08, 0x82,
    0x20, 0x08, 0x0a, 0xe4, 0xcd, 0x21, 0x40, 0xcf, 0x1c, 0x82, 0x1e, 0x3c, 0x73, 0x08, 0x77, 0x50,
    0xcd, 0x21, 0xc4, 0xc1, 0x34, 0x87, 0x10, 0x07, 0xd4, 0x1c, 0x42, 0xb4, 0x07, 0x73, 0x08, 0x7c,
    0xf0, 0x50, 0x38, 0x07, 0x11, 0x45, 0xcf, 0x1f, 0xcc, 0x41, 0x30, 0xcc, 0xf3, 0x07, 0x73, 0x10,
    0xcf, 0xf3, 0xfc, 0xc1, 0x1c, 0x44, 0x14, 0x3d, 0xa1, 0x30, 0x07, 0xc1, 0x30, 0x4f, 0x28, 0x8c,
    0x00, 0xcc, 0x41, 0x3c, 0xcf, 0x03, 0x0a, 0x73, 0x10, 0xcf, 0xf3, 0x88, 0x02, 0x00, 0x00, 0x00,
    0x23, 0x06, 0x08, 0x00, 0x82, 0x60, 0x30, 0x06, 0xb0, 0x70, 0x07, 0x88, 0x2a, 0x90, 0xc2, 0x88,
    0x01, 0x02, 0x80, 0x20, 0x18, 0x8c, 0x41, 0x2c, 0xe0, 0x01, 0x02, 0x0b, 0xa5, 0x30, 0x62, 0x80,
    0x00, 0x20, 0x08, 0x06, 0x63, 0x20, 0x0b, 0x79, 0x80, 0xb8, 0x82, 0x29, 0x8c, 0x18, 0x20, 0x00,
    0x08, 0x82, 0xc1, 0x18, 0xcc, 0x82, 0x1e, 0x20, 0xad, 0x70, 0x0a, 0x23, 0x06, 0x08, 0x00, 0x82,
    0x60, 0x30, 0x06, 0xb4, 0xb0, 0x07, 0xc8, 0x2c, 0xa0, 0xc2, 0x88, 0x01, 0x02, 0x80, 0x20, 0x18,
    0x8c, 0x41, 0x2d, 0xf0, 0x01, 0x12, 0x0b, 0xa9, 0x30, 0x62, 0x80, 0x00, 0x20, 0x08, 0x06, 0x63,
    0x60, 0x0b, 0x7d, 0x80, 0xc8, 0x82, 0x2a, 0x8c, 0x18, 0x20, 0x00, 0x08, 0x82, 0xc1, 0x18, 0xdc,
    0x82, 0x1f, 0x20, 0xb3, 0xb0, 0x0a, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0xf0, 0xe5, 0x02, 0x28,
    0x04, 0xd5, 0x88, 0x81, 0x01, 0x80, 0x20, 0x18, 0x10, 0xe3, 0xc0, 0x06, 0xb5, 0x30, 0x62, 0x70,
    0x00, 0x20, 0x08, 0x06, 0x59, 0x2f, 0x80, 0x82, 0x60, 0x0b, 0xa3, 0x09, 0x01, 0x30, 0xdc, 0x30,
    0x04, 0x64, 0x30, 0xcb, 0x10, 0xcc, 0x42, 0x30, 0x9a, 0x30, 0x08, 0xc3, 0x0d, 0x41, 0x2d, 0x80,
    0x41, 0x19, 0x7b, 0x20, 0xb3, 0x0c, 0xc2, 0x20, 0x8c, 0x26, 0x18, 0x43, 0x21, 0xba, 0x20, 0x25,
    0x04, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x1f, 0x39, 0xac, 0x82, 0x23, 0x06, 0x23, 0x06,
    0x0a, 0x00, 0x82, 0x60, 0xc0, 0xb0, 0x43, 0x2b, 0x04, 0xc2, 0x2b, 0xc0, 0xc1, 0x2e, 0x8c, 0x26,
    0x04, 0xc0, 0x2c, 0x41, 0x31, 0xdc, 0x90, 0x80, 0x03, 0x18, 0xcc, 0x32, 0x10, 0x45, 0x30, 0x9a,
    0xd0, 0x0c, 0xf5, 0x98, 0x83, 0x94, 0x10, 0x40, 0x05, 0xae, 0xa0, 0x23, 0x06, 0x07, 0x00, 0x82,
    0x60, 0xf0, 0xb1, 0xc3, 0x2c, 0x58, 0x6a, 0x30, 0x62, 0xa0, 0x00, 0x20, 0x08, 0x06, 0x0c, 0x3d,
    0xd4, 0x42, 0x20, 0xdc, 0x02, 0x1e, 0x8c, 0xc3, 0x68, 0x42, 0x00, 0x54, 0x81, 0x0e, 0x3a, 0xdc,
    0x10, 0xac, 0x43, 0x18, 0xd4, 0xa0, 0x0b, 0x58, 0x84, 0x2d, 0xe8, 0x74, 0x83, 0x10, 0x0c, 0xb3,
    0x04, 0xc5, 0x40, 0xc7, 0xc0, 0x09, 0x02, 0x81, 0x06, 0xc3, 0x68, 0x82, 0x16, 0x54, 0x80, 0x0b,
    0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x4e, 0x3f, 0xe0, 0xc2, 0x10, 0x14, 0x66, 0x0f, 0x30,
    0xcb, 0x60, 0x1c, 0xda, 0x68, 0x82, 0x37, 0x94, 0x30, 0x0f, 0x57, 0x81, 0x00, 0x23, 0x06, 0x07,
    0x00, 0x82, 0x60, 0xf0, 0xf1, 0xc3, 0x38, 0x98, 0x81, 0x1e, 0x8c, 0x18, 0x28, 0x00, 0x08, 0x82,
    0x01, 0x43, 0x12, 0xe5, 0x10, 0x08, 0xe7, 0x80, 0x0a, 0xf3, 0x30, 0x9a, 0x10, 0x00, 0xb3, 0x04,
    0xc9, 0x70, 0x43, 0x18, 0xe0, 0x03, 0x18, 0xcc, 0x32, 0x20, 0x49, 0x30, 0x9a, 0x50, 0x06, 0x43,
    0x25, 0xff, 0x70, 0x15, 0x08, 0x50, 0x81, 0x39, 0xe8, 0x88, 0xc1, 0x01, 0x80, 0x20, 0x18, 0x7c,
    0x24, 0xb1, 0x0e, 0x6e, 0x20, 0x0a, 0x23, 0x06, 0x0a, 0x00, 0x82, 0x60, 0xc0, 0xb0, 0x44, 0x3b,
    0x04, 0xc2, 0x3b, 0xc0, 0xc2, 0x3e, 0x8c, 0x26, 0x04, 0x40, 0x15, 0x20, 0xa1, 0xc3, 0x0d, 0xc1,
    0x48, 0x84, 0x41, 0x0d, 0xf2, 0x80, 0x45, 0xb8, 0x83, 0x4e, 0x37, 0x08, 0xc1, 0x30, 0x4b, 0x90,
    0x0c, 0x74, 0x0c, 0x9c, 0x21, 0x20, 0x68, 0x70, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0x81, 0x33,
    0x13, 0xee, 0x10, 0x5c, 0xe5, 0x06, 0x27, 0x01, 0xb3, 0x0c, 0xca, 0x02, 0x07, 0xa3, 0x09, 0x74,
    0x30, 0x94, 0x90, 0x12, 0x57, 0x81, 0x00, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0xf0, 0xc9, 0x44,
    0x3e, 0xf0, 0x01, 0x2c, 0x8c, 0x18, 0x28, 0x00, 0x08, 0x82, 0x01, 0xa3, 0x13, 0xfb, 0x10, 0x08,
    0xfd, 0xe0, 0x0b, 0x29, 0x31, 0x9a, 0x10, 0x00, 0xb3, 0x04, 0xcd, 0x70, 0xc3, 0x1d, 0xb8, 0x04,
    0x18, 0xcc, 0x32, 0x30, 0x4d, 0x30, 0x9a, 0xb0, 0x07, 0x43, 0x25, 0x35, 0x71, 0x15, 0x08, 0x50,
    0x01, 0x3f, 0xe8, 0x88, 0xc1, 0x01, 0x80, 0x20, 0x18, 0x7c, 0x3a, 0x11, 0x12, 0xa4, 0x80, 0x0b,
    0x23, 0x06, 0x0a, 0x00, 0x82, 0x60, 0xc0, 0x88, 0xc5, 0x48, 0x04, 0x42, 0x49, 0x98, 0x43, 0x4c,
    0x8c, 0x26, 0x04, 0x40, 0x15, 0x36, 0xa1, 0xc3, 0x0d, 0x41, 0x4e, 0x84, 0x41, 0x0d, 0x28, 0x81,
    0x45, 0x90, 0x84, 0x4e, 0x37, 0x08, 0xc1, 0x30, 0x4b, 0xd0, 0x0c, 0x74, 0x0c, 0x9c, 0x22, 0x30,
    0x68, 0xb0, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0x81, 0x93, 0x16, 0x24, 0x11, 0xb4, 0xc1, 0x88,
    0xc1, 0x01, 0x80, 0x20, 0x18, 0x64, 0x66, 0x91, 0x12, 0xab, 0xf0, 0x0f, 0xa3, 0x09, 0x01, 0x30,
    0xdc, 0x10, 0x84, 0x05, 0x18, 0x4c, 0x37, 0xf8, 0x44, 0x4f, 0x04, 0x23, 0x06, 0x07, 0x00, 0x82,
    0x60, 0x90, 0xa9, 0x45, 0x4b, 0xbc, 0x82, 0x59, 0x8c, 0x26, 0x04, 0xc0, 0x70, 0x43, 0x50, 0x16,
    0x60, 0x30, 0xcb, 0xb0, 0x39, 0xc1, 0x68, 0xc2, 0x10, 0x8c, 0x26, 0x20, 0xc1, 0x70, 0x43, 0x20,
    0x90, 0x41, 0x09, 0x43, 0x0c, 0x37, 0x20, 0x81, 0x18, 0xd4, 0x10, 0xec, 0x2c, 0xc3, 0xf6, 0x04,
    0x55, 0x18, 0x51, 0xc1, 0x12, 0x15, 0x28, 0x33, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x8e, 0x5e,
    0xd4, 0x44, 0x1f, 0x04, 0x15, 0x30, 0x52, 0xc1, 0x02, 0x15, 0xe8, 0x84, 0x96, 0x10, 0x17, 0x3a,
    0xdc, 0x10, 0xd0, 0x45, 0x18, 0xd4, 0x30, 0x81, 0x0d, 0x79, 0x71, 0x83, 0x12, 0x02, 0x18, 0x6e,
    0x08, 0x0c, 0x32, 0x18, 0x6e, 0x10, 0x24, 0x31, 0x28, 0x21, 0xd8, 0x59, 0x86, 0x0d, 0x0a, 0x46,
    0x0c, 0x0e, 0x00, 0x04, 0xc1, 0xe0, 0x03, 0x8d, 0xb3, 0x58, 0x07, 0x7f, 0x98, 0x65, 0x88, 0xa8,
    0x6d, 0xc4, 0x40, 0x01, 0x40, 0x10, 0x0c, 0x18, 0xd4, 0x48, 0x8b, 0x40, 0x59, 0x8b, 0x95, 0xb8,
    0x8b, 0xd1, 0x84, 0x00, 0x18, 0x4d, 0x10, 0x82, 0x59, 0x06, 0x69, 0x5a, 0xaa, 0xd9, 0x0b, 0x18,
    0x31, 0x50, 0x00, 0x10, 0x04, 0x03, 0x86, 0x35, 0xda, 0xa2, 0x08, 0xde, 0x02, 0x26, 0xf6, 0x62,
    0x34, 0x21, 0x00, 0xaa, 0x80, 0x0b, 0xac, 0x22, 0x2e, 0xae, 0x84, 0x60, 0xeb, 0x98, 0x0b, 0xac,
    0x82, 0x2e, 0xae, 0x02, 0x61, 0x67, 0x09, 0xa6, 0x81, 0x8a, 0x01, 0x91, 0xac, 0x68, 0xa0, 0x62,
    0x20, 0x24, 0x2b, 0x3a, 0x01, 0xda, 0x13, 0xa0, 0x9d, 0x25, 0xd8, 0x46, 0x0c, 0x14, 0x00, 0x04,
    0xc1, 0x80, 0xc1, 0x8d, 0xbc, 0x88, 0xb4, 0xbd, 0xe0, 0x89, 0xd3, 0x18, 0x4d, 0x08, 0x80, 0x59,
    0x86, 0xca, 0xd2, 0x2a, 0xe0, 0x0b, 0xac, 0x4e, 0x35, 0x60, 0xc4, 0x40, 0x01, 0x40, 0x10, 0x0c,
    0x18, 0xde, 0xe8, 0x8b, 0x2a, 0xf8, 0x0b, 0xb0, 0x58, 0x8d, 0xd1, 0x84, 0x00, 0xa8, 0x00, 0x34,
    0xae, 0x82, 0x62, 0x67, 0x09, 0xac, 0x81, 0x8a, 0x41, 0xa8, 0x1c, 0xaa, 0x02, 0xbf, 0xd0, 0x12,
    0x48, 0x03, 0x87, 0x1b, 0xee, 0x40, 0x37, 0xc0, 0x60, 0x96, 0xe1, 0xc2, 0x82, 0x11, 0x03, 0x03,
    0x00, 0x41, 0x30, 0x88, 0xc4, 0xa3, 0x2f, 0x86, 0x11, 0x03, 0x03, 0x00, 0x41, 0x30, 0x88, 0xc6,
    0xc3, 0x2f, 0x86, 0x59, 0x82, 0x6d, 0xb8, 0x41, 0x0f, 0x70, 0x03, 0x0c, 0x66, 0x19, 0x32, 0x2d,
    0x38, 0x03, 0xaa, 0x33, 0xa0, 0x32, 0xc1, 0x2c, 0xe4, 0x63, 0xc2, 0x59, 0xc8, 0x67, 0x96, 0x60,
    0xab, 0xa5, 0x35, 0xce, 0x02, 0xd7, 0xc8, 0x40, 0x35, 0xaf, 0x91, 0x27, 0x40, 0x76, 0x02, 0x64,
    0x26, 0xb0, 0x85, 0x7c, 0x4c, 0x68, 0x0b, 0xf9, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0xc1, 0xf4,
    0x1e, 0xaa, 0x21, 0xb4, 0xc5, 0x88, 0xc1, 0x01, 0x80, 0x20, 0x18, 0x4c, 0xf0, 0xb1, 0x1a, 0x82,
    0x5b, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0xc1, 0x14, 0x1f, 0xab, 0x21, 0xcc, 0xc5, 0x88, 0xc1,
    0x01, 0x80, 0x20, 0x18, 0x4c, 0xf2, 0xc1, 0x1a, 0x02, 0x5d, 0xcc, 0x12, 0x6c, 0x03, 0x3d, 0x10,
    0xbb, 0x38, 0xec, 0xd2, 0x80, 0xc2, 0xc4, 0x2e, 0x0f, 0x19, 0x5c, 0x5a, 0x46, 0x68, 0x03, 0x3d,
    0x90, 0xbb, 0x38, 0xee, 0xd2, 0x80, 0xc2, 0xe4, 0x2e, 0x0f, 0x19, 0x5c, 0x5a, 0x46, 0x68, 0xb3,
    0x0c, 0x69, 0xc0, 0x9d, 0xc2, 0x68, 0x42, 0x2a, 0x04, 0xa3, 0x09, 0xae, 0x10, 0x0c, 0x37, 0x04,
    0x02, 0x19, 0x94, 0x30, 0xc4, 0x70, 0x83, 0x2b, 0x04, 0x62, 0x50, 0x43, 0xb0, 0xb3, 0x0c, 0x69,
    0xd0, 0x05, 0x55, 0x18, 0x51, 0x41, 0x2c, 0x44, 0x05, 0xb0, 0x30, 0x23, 0x06, 0x07, 0x00, 0x82,
    0x60, 0xe0, 0x80, 0xc8, 0x6e, 0xb4, 0x43, 0x50, 0x81, 0x2c, 0x48, 0x05, 0x0b, 0x54, 0x00, 0x1e,
    0x5a, 0xc2, 0x7d, 0xe8, 0x70, 0x43, 0xa0, 0x1f, 0x61, 0x50, 0x43, 0x2e, 0x80, 0x0d, 0xff, 0x71,
    0x83, 0x12, 0x02, 0x18, 0x6e, 0x08, 0x0c, 0x32, 0x18, 0x6e, 0x10, 0x24, 0x31, 0x28, 0x21, 0xd8,
    0x59, 0x86, 0x34, 0xf0, 0x82, 0x11, 0x83, 0x03, 0x00, 0x41, 0x30, 0xf8, 0x4c, 0xa4, 0x3d, 0xe2,
    0x82, 0x34, 0x66, 0x19, 0x3e, 0x31, 0x08, 0x87, 0x11, 0x03, 0x05, 0x00, 0x41, 0x30, 0x60, 0x5c,
    0xe4, 0x3d, 0x02, 0x25, 0x3e, 0x62, 0xa3, 0x3f, 0x46, 0x13, 0x02, 0x60, 0x34, 0x41, 0x08, 0x66,
    0x19, 0xc0, 0x20, 0x0c, 0x96, 0x6a, 0x42, 0x04, 0x46, 0x0c, 0x14, 0x00, 0x04, 0xc1, 0x80, 0x91,
    0x91, 0xf9, 0x28, 0x82, 0xfa, 0xb0, 0x8d, 0x10, 0x19, 0x4d, 0x08, 0x80, 0x2a, 0xec, 0x03, 0xab,
    0xb8, 0x8f, 0x2b, 0x21, 0xd8, 0x3a, 0xf2, 0x03, 0xab, 0xd0, 0x8f, 0xab, 0x40, 0xd8, 0x59, 0x82,
    0x30, 0x18, 0xa8, 0x18, 0x10, 0x30, 0xb0, 0xbe, 0x81, 0x8a, 0x81, 0x00, 0x03, 0xeb, 0x3b, 0x01,
    0xda, 0x13, 0xa0, 0x9d, 0x25, 0x48, 0x83, 0x11, 0x03, 0x05, 0x00, 0x41, 0x30, 0x60, 0x7c, 0xe4,
    0x3f, 0x22, 0x2d, 0x44, 0xc4, 0xa3, 0x45, 0x46, 0x13, 0x02, 0x60, 0x96, 0x61, 0x0c, 0xc8, 0x40,
    0xab, 0x40, 0x44, 0xb0, 0x3a, 0x18, 0x81, 0x11, 0x03, 0x05, 0x00, 0x41, 0x30, 0x60, 0xc4, 0x64,
    0x44, 0xaa, 0xa0, 0x44, 0xcc, 0x23, 0x46, 0x46, 0x13, 0x02, 0xa0, 0x02, 0x13, 0xb9, 0x0a, 0x8a,
    0x9d, 0x25, 0x20, 0x83, 0x81, 0x8a, 0x41, 0x18, 0x03, 0x47, 0x0c, 0x2a, 0x20, 0x11, 0x2d, 0x41,
    0x45, 0x70, 0xb8, 0xa1, 0x1f, 0xc0, 0x04, 0x0c, 0x66, 0x19, 0xca, 0xc0, 0x0c, 0x82, 0x11, 0x03,
    0x03, 0x00, 0x41, 0x30, 0x88, 0xd0, 0x64, 0x44, 0x86, 0x11, 0x03, 0x03, 0x00, 0x41, 0x30, 0x88,
    0xd2, 0x84, 0x44, 0x86, 0x59, 0x82, 0x34, 0x18, 0x6e, 0x00, 0x09, 0x1f, 0x01, 0x83, 0x59, 0x86,
    0x33, 0x40, 0x83, 0xe0, 0x0c, 0xa8, 0xce, 0x80, 0xca, 0x04, 0xf6, 0x90, 0x8f, 0x09, 0xed, 0x21,
    0x9f, 0x59, 0x82, 0x34, 0xa8, 0x65, 0x46, 0xce, 0x02, 0x1a, 0xc9, 0x40, 0x35, 0x35, 0x92, 0x27,
    0x40, 0x76, 0x02, 0x64, 0x26, 0xc8, 0x87, 0x7c, 0x4c, 0x98, 0x0f, 0xf9, 0x8c, 0x18, 0x1c, 0x00,
    0x08, 0x82, 0xc1, 0x54, 0x27, 0x30, 0x22, 0xcc, 0xc7, 0x88, 0xc1, 0x01, 0x80, 0x20, 0x18, 0x4c,
    0x76, 0x12, 0x23, 0x02, 0x7d, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0xc1, 0x74, 0x27, 0x31, 0x22,
    0xe4, 0xc7, 0x88, 0xc1, 0x01, 0x80, 0x20, 0x18, 0x4c, 0x78, 0x22, 0x23, 0x82, 0x7e, 0xcc, 0x12,
    0xa4, 0xc1, 0x40, 0x0f, 0x84, 0x3f, 0x1c, 0xfe, 0x6c, 0xa0, 0x10, 0x06, 0xf8, 0xd3, 0x91, 0x41,
    0x19, 0x68, 0x67, 0x40, 0xa0, 0xc1, 0x40, 0x0f, 0xa4, 0x3f, 0x9c, 0xfe, 0x6c, 0xa0, 0x10, 0x06,
    0xfa, 0xd3, 0x91, 0x41, 0x19, 0x68, 0x67, 0x40, 0xa0, 0xc1, 0x2c, 0xc3, 0x1d, 0xa8, 0x41, 0x4b,
    0x8c, 0x26, 0xbc, 0x44, 0x30, 0x9a, 0x40, 0x13, 0xc1, 0x70, 0x43, 0x20, 0x90, 0x41, 0x09, 0x43,
    0x0c, 0x37, 0xd0, 0x44, 0x20, 0x06, 0x35, 0x04, 0x3b, 0xcb, 0x70, 0x07, 0x6b, 0x10, 0x54, 0x61,
    0x44, 0x05, 0x37, 0x11, 0x15, 0xd8, 0xc4, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0x81, 0x63, 0x2a,
    0x61, 0xd2, 0x13, 0x41, 0x05, 0x38, 0x21, 0x15, 0x2c, 0x50, 0x81, 0x99, 0x68, 0x09, 0x7d, 0xa2,
    0xc3, 0x0d, 0x01, 0xa8, 0x84, 0x41, 0x0d, 0x3f, 0x01, 0x36, 0x94, 0xca, 0x0d, 0x4a, 0x08, 0x60,
    0xb8, 0x21, 0x30, 0xc8, 0x60, 0xb8, 0x41, 0x90, 0xc4, 0xa0, 0x84, 0x60, 0x67, 0x19, 0xee, 0x80,
    0x0d, 0x82, 0x11, 0x83, 0x03, 0x00, 0x41, 0x30, 0xf8, 0x58, 0x65, 0x4e, 0xee, 0x43, 0x45, 0x66,
    0x19, 0xda, 0x00, 0x0e, 0xce, 0x62, 0xc4, 0x40, 0x01, 0x40, 0x10, 0x0c, 0x18, 0x5a, 0xa9, 0x93,
    0x40, 0xb9, 0x93, 0x1b, 0x19, 0x95, 0xd1, 0x84, 0x00, 0x18, 0x4d, 0x10, 0x82, 0x59, 0x06, 0x37,
    0x78, 0x83, 0xa5, 0x9a, 0x53, 0x81, 0x11, 0x03, 0x05, 0x00, 0x41, 0x30, 0x60, 0x70, 0x25, 0x4f,
    0x8a, 0x60, 0x4f, 0x78, 0xe4, 0x54, 0x46, 0x13, 0x02, 0xa0, 0x0a, 0x3e, 0xc1, 0x2a, 0xfa, 0xe4,
    0x4a, 0x08, 0xb6, 0x8e, 0x3f, 0xc1, 0x2a, 0x40, 0xe5, 0x2a, 0x10, 0x76, 0x96, 0xe0, 0x0d, 0x06,
    0x2a, 0x06, 0xc4, 0x0d, 0xac, 0x36, 0x18, 0xa8, 0x18, 0x08, 0x37, 0xb0, 0xda, 0xe0, 0x04, 0x68,
    0x4f, 0x80, 0x76, 0x96, 0xe0, 0x0e, 0x46, 0x0c, 0x14, 0x00, 0x04, 0xc1, 0x80, 0x21, 0x97, 0x52,
    0x89, 0xb4, 0x53, 0x41, 0x93, 0x59, 0x19, 0x4d, 0x08, 0x80, 0x59, 0x86, 0x38, 0x90, 0x03, 0xad,
    0x02, 0x54, 0xc1, 0xea, 0x6c, 0x05, 0x46, 0x0c, 0x14, 0x00, 0x04, 0xc1, 0x80, 0x41, 0x97, 0x54,
    0xa9, 0x82, 0x55, 0x61, 0x93, 0x5b, 0x19, 0x4d, 0x08, 0x80, 0x0a, 0x58, 0xe5, 0x2a, 0x28, 0x76,
    0x96, 0x40, 0x0e, 0x06, 0x2a, 0x06, 0x21, 0x0e, 0x1c, 0x38, 0xa8, 0x40, 0x55, 0xb4, 0x04, 0x58,
    0xc1, 0xe1, 0x86, 0xd1, 0x30, 0x17, 0x30, 0x98, 0x65, 0x98, 0x03, 0x3a, 0x08, 0x46, 0x0c, 0x0c,
    0x00, 0x04, 0xc1, 0x20, 0x72, 0x97, 0x54, 0x19, 0x46, 0x0c, 0x0c, 0x00, 0x04, 0xc1, 0x20, 0x7a,
    0x17, 0x55, 0x19, 0x66, 0x09, 0xee, 0x60, 0xb8, 0xc1, 0x34, 0xc8, 0x05, 0x0c, 0x66, 0x19, 0xea,
    0xc0, 0x0e, 0x82, 0x33, 0xa0, 0x3a, 0x03, 0x2a, 0x13, 0xe4, 0x44, 0x3e, 0x26, 0xcc, 0x89, 0x7c,
    0x66, 0x09, 0xee, 0xa0, 0x96, 0x5c, 0x39, 0x0b, 0x74, 0x25, 0x03, 0xd5, 0xec, 0x4a, 0x9e, 0x00,
    0xd9, 0x09, 0x90, 0x99, 0x80, 0x27, 0xf2, 0x31, 0x21, 0x4f, 0xe4, 0x33, 0x62, 0x70, 0x00, 0x20,
    0x08, 0x06, 0xd3, 0xbe, 0xd8, 0x8a, 0x90, 0x27, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x30, 0xf1,
    0xcb, 0xad, 0x08, 0x7a, 0x32, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0x53, 0xbf, 0xdc, 0x8a, 0xf0,
    0x27, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60, 0x30, 0xf9, 0x0b, 0xae, 0x08, 0xa0, 0x32, 0x4b, 0x70,
    0x07, 0x03, 0x3d, 0x10, 0x49, 0xa9, 0x01, 0x49, 0xa5, 0x01, 0x28, 0xbc, 0x01, 0x49, 0xad, 0x01,
    0x19, 0xcc, 0x81, 0x56, 0x07, 0x84, 0x1d, 0x0c, 0xf4, 0x40, 0x26, 0xa5, 0x06, 0x26, 0x95, 0x06,
    0xa0, 0xf0, 0x06, 0x26, 0xb5, 0x06, 0x64, 0x30, 0x07, 0x5a, 0x1d, 0x10, 0x76, 0x60, 0xa8, 0xe0,
    0x12, 0xf1, 0x31, 0x54, 0x70, 0x89, 0xf8, 0x18, 0x01, 0x13, 0xf1, 0x31, 0x02, 0x26, 0xe2, 0x33,
    0x9a, 0x90, 0x1b, 0x42, 0x05, 0x20, 0x73, 0x15, 0xd0, 0x8a, 0x96, 0xc8, 0x04, 0x57, 0xc4, 0xaf,
    0x68, 0x91, 0x4c, 0x70, 0x15, 0xa4, 0x0b, 0x9c, 0x00, 0x95, 0xbd, 0x4a, 0x40, 0x9f, 0xd1, 0x04,
    0xf1, 0x18, 0x86, 0x1b, 0x02, 0x92, 0x01, 0x83, 0xe9, 0x86, 0x92, 0x51, 0x99, 0x60, 0xc4, 0xe0,
    0x00, 0x40, 0x10, 0x0c, 0xb2, 0x97, 0x91, 0x17, 0x3a, 0x31, 0x99, 0xd1, 0x84, 0x00, 0xa8, 0xa0,
    0x4e, 0x64, 0x96, 0x20, 0x0f, 0x46, 0x20, 0xd6, 0xfc, 0xff, 0xff, 0x7f, 0x18, 0x52, 0xe6, 0xa8,
    0x40, 0x80, 0x11, 0x83, 0x03, 0x00, 0x41, 0x30, 0xf8, 0x64, 0x26, 0x5f, 0xfe, 0xe4, 0x55, 0x46,
    0x0c, 0x1c, 0x00, 0x04, 0xc1, 0x20, 0xd9, 0x19, 0x78, 0x09, 0x84, 0x7e, 0x61, 0xf3, 0xff, 0xff,
    0xff, 0xa1, 0x5f, 0xfa, 0xa5, 0x5f, 0x7c, 0x25, 0x65, 0x46, 0x0c, 0x0e, 0x00, 0x04, 0xc1, 0x20,
    0xab, 0x19, 0x7c, 0xd1, 0x93, 0x98, 0x19, 0x4d, 0x08, 0x84, 0x0a, 0xf2, 0x45, 0x47, 0x13, 0x86,
    0xa1, 0x02, 0x90, 0xb9, 0x0a, 0x86, 0x1d, 0x31, 0x38, 0x00, 0x10, 0x04, 0x83, 0x2f, 0x67, 0x40,
    0xe6, 0x54, 0x68, 0x65, 0xc4, 0xc0, 0x01, 0x40, 0x10, 0x0c, 0x12, 0xb1, 0xb9, 0x97, 0x00, 0x54,
    0x6a, 0x66, 0x11, 0x48, 0x86, 0x64, 0xc8, 0x05, 0x66, 0x46, 0x0c, 0x0e, 0x00, 0x04, 0xc1, 0xe0,
    0xd3, 0x99, 0x90, 0x49, 0x15, 0x5a, 0x99, 0x65, 0x78, 0x05, 0x58, 0x20, 0xf5, 0xff, 0xff, 0xff,
    0x61, 0xa0, 0x62, 0x90, 0xb3, 0x3b, 0xd8, 0x17, 0x57, 0x18, 0xa8, 0x18, 0xe8, 0xec, 0x0e, 0x42,
    0xc6, 0x15, 0x06, 0x2a, 0x06, 0x38, 0xbb, 0x83, 0x9a, 0x71, 0x85, 0x81, 0x8a, 0x41, 0xce, 0xee,
    0xe0, 0x65, 0x5c, 0x61, 0xa0, 0x62, 0xa0, 0xb3, 0x3b, 0x98, 0x19, 0x57, 0x18, 0x6e, 0xc8, 0x76,
    0x06, 0x0c, 0x66, 0x19, 0xf6, 0x40, 0x0f, 0x82, 0x12, 0xf2, 0x45, 0x2b, 0x00, 0x1b, 0xac, 0x40,
    0xd8, 0x0a, 0xf6, 0x45, 0x2b, 0xf0, 0x19, 0xac, 0x40, 0xd8, 0x0a, 0xfa, 0x45, 0x2b, 0xf0, 0x19,
    0xac, 0x40, 0xd8, 0x0a, 0xc2, 0x06, 0x2b, 0x00, 0x19, 0xad, 0x01, 0x64, 0xb4, 0x84, 0x60, 0xeb,
    0x61, 0x1b, 0xac, 0xe0, 0x64, 0xb4, 0x02, 0xb7, 0xc1, 0x0a, 0x84, 0xad, 0x20, 0x65, 0xb4, 0x02,
    0xb6, 0xc1, 0x0a, 0x84, 0xad, 0x60, 0x65, 0xb4, 0x02, 0xb6, 0xc1, 0x0a, 0x84, 0xad, 0xe0, 0x6d,
    0xb0, 0x02, 0x97, 0xd1, 0x1a, 0x5c, 0x46, 0x4b, 0x08, 0xb6, 0x1e, 0xbd, 0xc1, 0x0a, 0x20, 0xae,
    0xe0, 0x6e, 0xb0, 0x02, 0x81, 0x2b, 0xb0, 0x1b, 0xac, 0x40, 0xe0, 0x0a, 0xf2, 0x06, 0x2b, 0x10,
    0xb8, 0x12, 0xb3, 0xe1, 0xc2, 0x02, 0xad, 0x80, 0x74, 0xb0, 0x02, 0x81, 0x2b, 0x08, 0x1d, 0xac,
    0x40, 0xe0, 0x0a, 0x40, 0x07, 0x2b, 0x10, 0xb8, 0x82, 0xd1, 0xc1, 0x0a, 0x04, 0xae, 0x60, 0xe2,
    0x0a, 0xe2, 0x86, 0xab, 0x19, 0x83, 0xad, 0x40, 0xd0, 0x7a, 0xca, 0x60, 0x2b, 0xa8, 0x1b, 0x2e,
    0x23, 0xd0, 0x22, 0x82, 0xad, 0x24, 0x0d, 0xb8, 0x12, 0x6a, 0x2b, 0xb0, 0x1d, 0xae, 0xe5, 0x76,
    0xb8, 0x82, 0x36, 0xd0, 0x72, 0x83, 0xdc, 0xe1, 0xca, 0x02, 0xad, 0xe0, 0xd1, 0x32, 0x82, 0xad,
    0xa0, 0xd8, 0x5a, 0x72, 0x41, 0x6b, 0xd1, 0x05, 0xad, 0x61, 0x17, 0xb4, 0x06, 0x81, 0x2b, 0x10,
    0xb8, 0x82, 0xf1, 0xd1, 0xe1, 0x86, 0x20, 0x7c, 0xc2, 0xa0, 0x84, 0xf2, 0xe1, 0x0a, 0x10, 0x28,
    0x01, 0x01, 0x4b, 0x9b, 0x70, 0x88, 0xcf, 0x74, 0x83, 0x38, 0x04, 0xc5, 0x11, 0x50, 0x59, 0x40,
    0x0e, 0xf2, 0xb9, 0x02, 0x2a, 0x0b, 0xcc, 0x41, 0x3e, 0x36, 0x14, 0xf0, 0x31, 0xc1, 0x80, 0xcf,
    0x2c, 0xc1, 0x1e, 0x0c, 0x54, 0x40, 0x8a, 0x1e, 0xc8, 0x5b, 0x1e, 0x0c, 0x54, 0x40, 0x88, 0x1e,
    0xd0, 0x5b, 0x1e, 0x0c, 0x54, 0x40, 0x88, 0x1e, 0xd0, 0x5b, 0x1e, 0x0c, 0x54, 0x40, 0x88, 0x1e,
    0xd8, 0x5b, 0x1e, 0x18, 0x71, 0x37, 0xf2, 0xb1, 0x21, 0x80, 0x8f, 0x15, 0x79, 0x23, 0x1f, 0x23,
    0x02, 0xf8, 0xd8, 0xa0, 0x37, 0xf2, 0x31, 0x61, 0x6f, 0xe4, 0x63, 0xc2, 0x3f, 0xc8, 0xc7, 0x86,
    0x7f, 0x90, 0x8f, 0x09, 0x2f, 0x02, 0x1f, 0x13, 0x5e, 0x04, 0x3e, 0x56, 0x84, 0x84, 0x7c, 0xcc,
    0x08, 0x09, 0xf9, 0x18, 0x21, 0xc0, 0xc7, 0x08, 0x01, 0x3e, 0x23, 0x06, 0x07, 0x00, 0x82, 0x60,
    0xf0, 0x91, 0xd0, 0xfa, 0xc0, 0x4d, 0xdf, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0xc1, 0x57, 0x42,
    0xec, 0xe3, 0x36, 0x7d, 0x33, 0x62, 0xf0, 0x00, 0x20, 0x08, 0x06, 0x56, 0x0a, 0x89, 0x8f, 0x10,
    0x10, 0xc3, 0xea, 0xac, 0x4e, 0x08, 0x85, 0x10, 0xfc, 0xb4, 0xce, 0x68, 0x42, 0x00, 0x8c, 0x26,
    0x08, 0xc2, 0x68, 0xc2, 0x30, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0x41, 0xc6, 0x42, 0xef, 0x13,
    0x37, 0x23, 0x34, 0x9a, 0x10, 0x08, 0xc3, 0x0d, 0xc1, 0x09, 0x81, 0xc1, 0x2c, 0x83, 0x1f, 0xf0,
    0x41, 0x30, 0x9a, 0x70, 0x04, 0xc3, 0x0d, 0x03, 0x0b, 0x81, 0xc1, 0x2c, 0x83, 0x1f, 0xf4, 0x41,
    0x30, 0xdc, 0x40, 0xa0, 0x10, 0x18, 0x4c, 0x37, 0x20, 0x47, 0x30, 0x4b, 0xe0, 0x07, 0x03, 0x1d,
    0x90, 0xd0, 0x07, 0xd4, 0x1e, 0x20, 0x7c, 0x30, 0x62, 0x70, 0x00, 0x20, 0x08, 0x06, 0xdc, 0x0c,
    0xdd, 0x4f, 0xde, 0xac, 0xd0, 0x68, 0x42, 0x10, 0x0c, 0x47, 0x0c, 0xc1, 0xf0, 0x8d, 0x26, 0x2c,
    0x43, 0x05, 0x34, 0xa4, 0xc3, 0x0d, 0x81, 0x0c, 0x85, 0x41, 0x05, 0x04, 0xdb, 0x19, 0xf0, 0x84,
    0x7c, 0x0c, 0x0d, 0x78, 0x42, 0x3e, 0x26, 0xb0, 0x09, 0x7c, 0x4c, 0x60, 0x13, 0xf8, 0x98, 0x1a,
    0xf8, 0x84, 0x7c, 0x6c, 0x0d, 0x7c, 0x42, 0x3e, 0x46, 0x08, 0xf0, 0x31, 0x42, 0x80, 0xcf, 0x88,
    0xc1, 0x03, 0x80, 0x20, 0x18, 0x58, 0x64, 0xd4, 0x3f, 0x1d, 0x27, 0x04, 0xe6, 0x63, 0x3e, 0x3c,
    0xc4, 0x43, 0x2b, 0x84, 0x3e, 0xa3, 0x09, 0x01, 0x30, 0x9a, 0x20, 0x08, 0xa3, 0x09, 0xc3, 0x30,
    0xcb, 0x10, 0x0a, 0x7f, 0x90, 0x8d, 0x26, 0x10, 0xc1, 0x70, 0xc3, 0x46, 0x46, 0x60, 0x30, 0xcb,
    0x10, 0x0a, 0xa0, 0x10, 0x0c, 0x37, 0x70, 0x60, 0x04, 0x06, 0xd3, 0x0d, 0x05, 0x11, 0xcc, 0x12,
    0x84, 0xc2, 0x40, 0x07, 0x24, 0x80, 0x82, 0xe3, 0x07, 0xc8, 0x1f, 0x0c, 0x47, 0x04, 0xd7, 0xf0,
    0x15, 0x15, 0xb0, 0xe1, 0xc1, 0x5b, 0xc8, 0xc7, 0xf2, 0xe0, 0x2d, 0xe4, 0x63, 0xd1, 0x9f, 0xc0,
    0xc7, 0x82, 0x01, 0x3e, 0x26, 0x81, 0x0a, 0x7c, 0x2c, 0x20, 0xe0, 0x33, 0x62, 0xf0, 0x00, 0x20,
    0x08, 0x06, 0x56, 0x1d, 0xb9, 0x90, 0x1b, 0xb4, 0xc1, 0x10, 0xdc, 0xcf, 0xfd, 0xb4, 0x51, 0x1b,
    0xf1, 0x50, 0xfe, 0x8c, 0x26, 0x04, 0xc0, 0x68, 0x82, 0x20, 0x8c, 0x26, 0x0c, 0xc3, 0x2c, 0x03,
    0x29, 0x88, 0x82, 0x1a, 0x8c, 0x26, 0x10, 0xc1, 0x70, 0x03, 0x1b, 0xd4, 0x11, 0x18, 0xcc, 0x32,
    0x90, 0xc2, 0x28, 0x04, 0xc3, 0x0d, 0x6d, 0x10, 0x47, 0x60, 0x30, 0xdd, 0x50, 0x10, 0xc1, 0x2c,
    0x01, 0x29, 0x0c, 0x74, 0x40, 0xc2, 0x28, 0x38, 0xa1, 0x80, 0x88, 0xc2, 0x70, 0x44, 0x80, 0x06,
    0xc3, 0x57, 0x65, 0x10, 0xb0, 0xa1, 0x82, 0x5f, 0xc8, 0xc7, 0x52, 0xc1, 0x2f, 0xe4, 0x63, 0x02,
    0x19, 0xc0, 0xc7, 0x04, 0x32, 0x80, 0xcf, 0x88, 0xc1, 0x03, 0x80, 0x20, 0x18, 0x58, 0xa4, 0xd4,
    0x43, 0x7d, 0xc0, 0x07, 0x42, 0x60, 0x42, 0x26, 0xc4, 0x47, 0x7c, 0xb4, 0x46, 0x28, 0x34, 0x9a,
    0x10, 0x00, 0xa3, 0x09, 0x82, 0x30, 0x9a, 0x30, 0x0c, 0xb3, 0x0c, 0xa7, 0x50, 0x0a, 0x79, 0x30,
    0x9a, 0x40, 0x04, 0xc3, 0x0d, 0x7b, 0x40, 0x4a, 0x60, 0x30, 0xcb, 0x70, 0x0a, 0xa6, 0x10, 0x0c,
    0x37, 0xf0, 0x01, 0x28, 0x81, 0xc1, 0x74, 0x43, 0x41, 0x04, 0xb3, 0x04, 0xa7, 0x30, 0xd0, 0x01,
    0x09, 0xa6, 0xe0, 0x90, 0x02, 0x52, 0x0a, 0xc3, 0x11, 0xc1, 0x1d, 0x0c, 0x5f, 0xd1, 0x41, 0xc0,
    0x45, 0x07, 0x61, 0xa0, 0x15, 0x44, 0x5a, 0xc1, 0xa0, 0xb3, 0x0c, 0xac, 0x80, 0x0a, 0x41, 0xdd,
    0x01, 0x19, 0x6c, 0x05, 0xd4, 0x56, 0x60, 0xec, 0x2c, 0x43, 0x2a, 0xb0, 0x42, 0x30, 0xcb, 0xa0,
    0x0a, 0xab, 0x70, 0x1a, 0xd3, 0x0d, 0x6d, 0xb4, 0x4a, 0x7a, 0x30, 0x4b, 0xc0, 0x0a, 0xb7, 0x07,
    0x43, 0xcc, 0x12, 0xb0, 0xc2, 0x40, 0xc9, 0x40, 0xa8, 0x82, 0xb0, 0x0a, 0x64, 0x19, 0x9c, 0x82,
    0x4f, 0x06, 0xa8, 0x30, 0xdc, 0xa0, 0x17, 0xb0, 0x14, 0x06, 0xc3, 0x0d, 0x02, 0x2d, 0x81, 0x41,
    0x09, 0x81, 0x5e, 0x30, 0xc4, 0x70, 0x43, 0x5f, 0xd0, 0x52, 0x18, 0x0c, 0x37, 0x18, 0xb5, 0x04,
    0x06, 0x25, 0x04, 0x7a, 0xc1, 0x10, 0xe5, 0x17, 0xb1, 0x21, 0x15, 0xac, 0x11, 0x96, 0x90, 0x47,
    0x3a, 0xdc, 0x20, 0x88, 0x06, 0x18, 0xcc, 0x32, 0xb8, 0x42, 0x2b, 0x04, 0x35, 0x1a, 0xba, 0x74,
    0x15, 0xcc, 0x06, 0x8c, 0x18, 0x1c, 0x00, 0x08, 0x82, 0xc1, 0x37, 0x4e, 0xaa, 0x04, 0x43, 0x60,
    0x34, 0x62, 0xe0, 0x00, 0x20, 0x08, 0x06, 0x09, 0x3b, 0x85, 0x52, 0x20, 0xb8, 0xd2, 0x69, 0xb8,
    0x92, 0x2b, 0xb9, 0xd2, 0x1b, 0xe9, 0xd2, 0x2c, 0x81, 0x2b, 0x0c, 0x54, 0x0c, 0x7e, 0x19, 0xb4,
    0x82, 0xcb, 0xb0, 0xc2, 0x40, 0xc5, 0xe0, 0xb4, 0x82, 0xcb, 0xb0, 0x42, 0x49, 0xc7, 0xd5, 0x10,
    0xac, 0xa5, 0x86, 0x39, 0x41, 0x60, 0xb8, 0x21, 0x28, 0x0f, 0x32, 0x98, 0x65, 0xc8, 0x03, 0x3c,
    0x08, 0x46, 0x0c, 0x1c, 0x00, 0x04, 0xc1, 0x20, 0x91, 0xa7, 0x53, 0x82, 0x0d, 0x18, 0x2a, 0x27,
    0x3b, 0xa2, 0x25, 0x5a, 0xa2, 0xa5, 0x3a, 0x02, 0xa7, 0x59, 0x82, 0x59, 0x98, 0x65, 0x88, 0x05,
    0x59, 0x78, 0x46, 0x0c, 0x1c, 0x00, 0x04, 0xc1, 0x20, 0x91, 0xa7, 0x53, 0x82, 0x0d, 0x18, 0x2a,
    0x27, 0x56, 0xa2, 0x25, 0x5a, 0xa2, 0xa5, 0x3a, 0x02, 0xa7, 0x59, 0x82, 0x59, 0x18, 0x31, 0x70,
    0x00, 0x10, 0x04, 0x83, 0x44, 0x9e, 0x4e, 0x09, 0x36, 0x60, 0xa8, 0x9c, 0x60, 0x88, 0x96, 0x68,
    0x89, 0x96, 0xea, 0x08, 0x9c, 0x66, 0x09, 0x66, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];
/// `fnv1a64` of the source [`SHIPPED_BAKE`] was compiled from.
const SHIPPED_BAKE_SOURCE: u64 = 0x7741_70b9_eb5b_5c87;

fn load_bake_pipeline(device: &ID3D12Device) -> Result<&'static str, &'static str> {
    let src = bake::emit_bake_hlsl(None);
    let hash = fnv1a64(src.as_bytes());
    if hash == SHIPPED_BAKE_SOURCE && init_pipeline(device, SHIPPED_BAKE) {
        return Ok("shipped");
    }
    let dir = env_os("LARP_CACHE", "CLANCY_CACHE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("larp-omm-bake");
    let cached = dir.join(format!("bake_{hash:016x}.dxil"));
    if let Ok(bytes) = std::fs::read(&cached)
        && !bytes.is_empty()
        && init_pipeline(device, &bytes)
    {
        return Ok("cached");
    }
    Err("SHIPPED_BAKE source mismatch and no cached bake DXIL; runtime dxc.exe removed (fail-closed)")
}

fn ensure_pipeline(device: &ID3D12Device) {
    static TRIED: OnceLock<()> = OnceLock::new();
    if PIPELINE.get().is_some() {
        return;
    }
    TRIED.get_or_init(|| match load_bake_pipeline(device) {
        Ok("shipped") => {
            tracing::info!(bytes = SHIPPED_BAKE.len(), "LARP_RT_OMM_BAKE: shipped bake pipeline loaded");
        }
        Ok(source) => {
            tracing::info!(source, "LARP_RT_OMM_BAKE: loaded cached bake pipeline");
        }
        Err(why) => {
            tracing::warn!("LARP_RT_OMM_BAKE: {why}; GPU OMM bake is off");
        }
    });
}

struct BakeSamplers {
    heap: ID3D12DescriptorHeap,
    wrap_gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    clamp_gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    force_clamp: bool,
}

// SAFETY: COM descriptor heap is free-threaded; GPU handles are POD values.
unsafe impl Send for BakeSamplers {}
// SAFETY: same as `Send`.
unsafe impl Sync for BakeSamplers {}

impl BakeSamplers {
    #[inline]
    fn pick(&self, source_clamp: bool) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        if choose_sampler_clamp(self.force_clamp, source_clamp) {
            self.clamp_gpu
        } else {
            self.wrap_gpu
        }
    }
}

#[inline]
const fn choose_sampler_clamp(force_clamp: bool, source_clamp: bool) -> bool {
    force_clamp || source_clamp
}

static SAMPLER: OnceLock<Option<BakeSamplers>> = OnceLock::new();

fn sampler(device: &ID3D12Device) -> Option<&'static BakeSamplers> {
    SAMPLER
        .get_or_init(|| {
            let force_clamp = env_os("LARP_RT_OMM_CLAMP", "CLANCY_RT_OMM_CLAMP")
                .is_some_and(|v| v == "1");
            // SAFETY: valid 2-slot sampler heap (slot 0 = WRAP, slot 1 = CLAMP).
            unsafe {
                let heap: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                        NumDescriptors: 2,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
                    .ok()?;
                let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
                let cpu0 = heap.GetCPUDescriptorHandleForHeapStart();
                let gpu0 = heap.GetGPUDescriptorHandleForHeapStart();
                let make_desc = |addr| D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                    AddressU: addr,
                    AddressV: addr,
                    AddressW: addr,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                    MaxLOD: f32::MAX,
                    ..Default::default()
                };
                device.CreateSampler(&make_desc(D3D12_TEXTURE_ADDRESS_MODE_WRAP), cpu0);
                device.CreateSampler(
                    &make_desc(D3D12_TEXTURE_ADDRESS_MODE_CLAMP),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step },
                );
                let wrap_gpu = gpu0;
                let clamp_gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu0.ptr + step as u64 };
                Some(BakeSamplers { heap, wrap_gpu, clamp_gpu, force_clamp })
            }
        })
        .as_ref()
}

pub(crate) struct PreparedItem {
    pub(crate) geometry_index: u32,
    pub(crate) generation: u64,
    tri_count: u32,
    constants: BakeConstants,
    idx_srv: u64,
    #[allow(dead_code)]
    decoded_first: Option<u64>,
    #[allow(dead_code)]
    uv_gpu_va: u64,
    srv_table: D3D12_GPU_DESCRIPTOR_HANDLE,
    sampler_gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
    data_va: u64,
    descs_va: u64,
    scratch_va: u64,
    out_indices: ID3D12Resource,
    array: ID3D12Resource,
    linkage: d3d12::Linkage,
    histogram: [d3d12::HistogramEntry; 1],
    uv_refresh: Option<(Arc<crate::shadow::Shadow>, u64, u64)>,
    alpha_host_tex: Option<Arc<crate::resource::HostTexture>>,
    source_keep: Vec<ID3D12Resource>,
}

pub(crate) struct PreparedBake {
    dest: u64,
    pipe: &'static BakePipeline,
    bake_heap: ID3D12DescriptorHeap,
    sampler_heap: &'static ID3D12DescriptorHeap,
    inputs_slab: ID3D12Resource,
    scratch_slab: ID3D12Resource,
    pub(crate) items: Vec<PreparedItem>,
}

impl PreparedBake {
    pub(crate) fn link_for(&self, geometry_index: u32) -> Option<(OmmLink, u64)> {
        let item = self.items.iter().find(|i| i.geometry_index == geometry_index)?;
        Some((OmmLink::new(item.array.clone(), item.linkage, vec![item.out_indices.clone()]), item.generation))
    }

    #[allow(dead_code)]
    pub(crate) fn patch_decoded_index_vas(&mut self, indices_va: u64) {
        if indices_va == 0 {
            return;
        }
        for item in &mut self.items {
            if let Some(first) = item.decoded_first {
                item.idx_srv = indices_va + 4 * first;
            }
        }
    }

    pub(crate) fn note_aborted(&self) {
        BAKE_COUNTS.failed.fetch_add(self.items.len() as u64, Ordering::Relaxed);
    }
}

/// Allocates buffers and builds D3D12 descriptors for pending `(dest, geometry)`
/// alpha sources without touching any command queue yet.
pub(crate) fn prepare_pending(
    device: &ID3D12Device,
    dest: u64,
    geometries: &[BakeGeometryInput],
) -> Option<PreparedBake> {
    let pending: Vec<(BakeGeometryInput, AlphaSource)> = {
        let guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.as_ref()?;
        geometries
            .iter()
            .filter(|g| g.tri_count > 0)
            .filter_map(|g| {
                let entry = map.get(&(dest, g.geometry_index))?;
                if entry.baked_generation == entry.source.generation && entry.baked_generation != 0 {
                    BAKE_COUNTS.skipped_cached.fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                Some((*g, entry.source.clone()))
            })
            .collect()
    };
    if pending.is_empty() {
        return None;
    }
    ensure_pipeline(device);
    let pipe = PIPELINE.get()?.as_ref()?;
    let device5: ID3D12Device5 = device.cast().ok()?;
    let samplers = sampler(device)?;

    struct StagedGeom {
        geom: BakeGeometryInput,
        source: AlphaSource,
        constants: BakeConstants,
        uv_res: ID3D12Resource,
        uv_byte_offset: u64,
        bound_uv_bytes: u64,
        uv_refresh_len: u64,
        validated_alpha: Option<(ID3D12Resource, DXGI_FORMAT, u32, u32, u32)>,
        data_offset: u64,
        descs_offset: u64,
        scratch_offset: u64,
        array_bytes: u64,
        out_indices: ID3D12Resource,
        histogram: [d3d12::HistogramEntry; 1],
    }

    let align = ARRAY_ALIGNMENT.max(256);
    let mut staged: Vec<StagedGeom> = Vec::with_capacity(pending.len());
    let mut total_inputs_bytes: u64 = 0;
    let mut total_scratch_bytes: u64 = 0;

    for (geom, source) in pending {
        if geom.vertex_count == 0 || source.uv_stride == 0 || source.uv_gpu_va == 0 {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let uv_align_bias = (source.uv_gpu_va & 3) as u32;
        let aligned_uv_va = source.uv_gpu_va & !3;
        let Some(aligned_uv_offset) = source.uv_offset.checked_add(uv_align_bias) else {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let uv_res_match = source.keep.iter().find_map(|r| {
            // SAFETY: live COM resource pinned in `keep`.
            let desc = unsafe { r.GetDesc() };
            if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || desc.Width == 0 {
                return None;
            }
            // SAFETY: live buffer resource.
            let base = unsafe { r.GetGPUVirtualAddress() };
            let byte_off = aligned_uv_va.checked_sub(base)?;
            let remaining = desc.Width.checked_sub(byte_off)?;
            (remaining >= 4).then(|| (r.clone(), byte_off, remaining))
        });
        let Some((uv_res, uv_byte_offset, uv_res_remaining)) = uv_res_match else {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let declared_uv_bytes = source.uv_buf_bytes.saturating_add(u64::from(uv_align_bias));
        let avail_uv_bytes = declared_uv_bytes.min(uv_res_remaining);
        let bound_uv_bytes = (avail_uv_bytes & !3).min(u64::from(u32::MAX) & !3);
        let uv_elem_bytes: u64 = if source.uv_format == bake::UvFormat::F32x2 as u32 { 8 } else { 4 };
        let last_vertex = u64::from(geom.vertex_count.saturating_sub(1));
        let Some(last_off) = last_vertex
            .checked_mul(u64::from(source.uv_stride))
            .and_then(|v| v.checked_add(u64::from(aligned_uv_offset)))
            .and_then(|v| v.checked_add(uv_elem_bytes))
        else {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        };
        let needed_uv_bytes = last_off.next_multiple_of(4);
        if bound_uv_bytes < 4 || needed_uv_bytes > bound_uv_bytes {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        }

        let alpha_tex_res: Option<ID3D12Resource> = source
            .alpha_host_tex
            .as_ref()
            .map(|h| h.texture.clone())
            .or_else(|| {
                source
                    .keep
                    .iter()
                    .find(|r| unsafe { r.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER)
                    .cloned()
            });
        let validated_alpha = match alpha_tex_res {
            Some(tex) => {
                // SAFETY: live COM resource.
                let tdesc = unsafe { tex.GetDesc() };
                let Some(srv_fmt) = validate_texture2d_srv_desc(&tdesc) else {
                    BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                let (most_detailed_mip, mip_levels, swizzle) = alpha_tex_srv_params(
                    u32::from(tdesc.MipLevels.max(1)),
                    source.alpha_most_detailed_mip,
                    source.alpha_component_mapping,
                );
                Some((tex, srv_fmt, most_detailed_mip, mip_levels, swizzle))
            }
            None => {
                if source.alpha_srv.ptr == 0 {
                    BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                None
            }
        };

        let mut aligned_source = source;
        let hit_flags = hit_record_flags_for(dest, geom.geometry_index, aligned_source.uv_gpu_va);
        let hit_policy = classify_hit_record(hit_flags);
        if hit_policy != OmmHitRecordPolicy::Allow {
            // Fail closed: Class-3 transparent and projected shadow cards must never
            // be falsely baked as opaque by the shipped unguarded bake shader.
            // Leaving the geometry non-opaque keeps hardware alpha-test evaluation exact.
            BAKE_COUNTS.tier0_guard_blocked.fetch_add(1, Ordering::Relaxed);
            log_tier0_guard_blocked_once(
                &TIER0_GUARD_SAMPLES,
                "bake_dispatch",
                dest,
                geom.geometry_index,
                hit_flags,
                hit_policy,
            );
            continue;
        }
        aligned_source.uv_gpu_va = aligned_uv_va;
        aligned_source.uv_offset = aligned_uv_offset;
        let mut constants = BakeConstants::new(
            geom.tri_count,
            geom.vertex_count,
            geom.index_width,
            (geom.index_gpu_va & 3) as u32,
            aligned_source.uv_stride,
            aligned_source.uv_offset,
            aligned_source.level,
            aligned_source.format,
            aligned_source.cutoff,
        );
        constants.alpha_channel = aligned_source.alpha_channel;
        constants.flags = encode_hit_record_bake_flags(aligned_source.flags, hit_flags);
        constants.uv_format = aligned_source.uv_format;
        constants.uv_buf_bytes = bound_uv_bytes as u32;

        let data_bytes = u64::from(geom.tri_count) * u64::from(constants.omm_stride_bytes);
        let desc_bytes = u64::from(geom.tri_count) * (std::mem::size_of::<d3d12::OmmDesc>() as u64);
        let idx_bytes = u64::from(geom.tri_count) * 4;

        let histogram = [d3d12::HistogramEntry {
            count: geom.tri_count,
            level: constants.level,
            format: constants.format,
        }];
        let array_desc = d3d12::ArrayDesc {
            histogram_entries: 1,
            histogram: histogram.as_ptr(),
            input: 0,
            per_omm: 0,
            per_omm_stride: std::mem::size_of::<d3d12::OmmDesc>() as u64,
        };
        let array_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(d3d12::TYPE_OPACITY_MICROMAP_ARRAY),
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 1,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: (&raw const array_desc).cast(),
            },
        };
        let mut sizes = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: CPU-only prebuild query.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&array_inputs, &mut sizes) };
        if sizes.ResultDataMaxSizeInBytes == 0 {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let Some(out_indices) = default_uav_buffer(device, idx_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        };

        let data_offset = total_inputs_bytes;
        total_inputs_bytes += data_bytes.max(align).next_multiple_of(align);
        let descs_offset = total_inputs_bytes;
        total_inputs_bytes += desc_bytes.max(align).next_multiple_of(align);
        let scratch_offset = total_scratch_bytes;
        total_scratch_bytes += sizes.ScratchDataSizeInBytes.max(align).next_multiple_of(align);
        let uv_refresh_len = needed_uv_bytes.min(aligned_source.uv_buf_bytes);

        staged.push(StagedGeom {
            geom,
            source: aligned_source,
            constants,
            uv_res,
            uv_byte_offset,
            bound_uv_bytes,
            uv_refresh_len,
            validated_alpha,
            data_offset,
            descs_offset,
            scratch_offset,
            array_bytes: sizes.ResultDataMaxSizeInBytes,
            out_indices,
            histogram,
        });
    }

    if staged.is_empty() {
        return None;
    }

    let (Some(inputs_slab), Some(scratch_slab)) = (
        default_uav_buffer(device, total_inputs_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        default_uav_buffer(device, total_scratch_bytes, D3D12_RESOURCE_STATE_COMMON),
    ) else {
        BAKE_COUNTS.failed.fetch_add(staged.len() as u64, Ordering::Relaxed);
        return None;
    };

    // SAFETY: plain shader-visible CBV/SRV/UAV descriptor heap creation.
    let made_heap: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: (staged.len() * 2) as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    };
    let Ok(bake_heap) = made_heap else {
        BAKE_COUNTS.failed.fetch_add(staged.len() as u64, Ordering::Relaxed);
        return None;
    };
    // SAFETY: live descriptor heap and plain descriptor increment query.
    let (heap_cpu0, heap_gpu0, desc_step) = unsafe {
        (
            bake_heap.GetCPUDescriptorHandleForHeapStart(),
            bake_heap.GetGPUDescriptorHandleForHeapStart(),
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize,
        )
    };
    let mut pair_idx = 0usize;

    // SAFETY: live default-heap slab buffers.
    let (inputs_base, scratch_base) =
        unsafe { (inputs_slab.GetGPUVirtualAddress(), scratch_slab.GetGPUVirtualAddress()) };

    let mut items = Vec::with_capacity(staged.len());
    for g in staged {
        let Some(array) = default_uav_buffer(
            device,
            g.array_bytes,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        ) else {
            BAKE_COUNTS.failed.fetch_add(1, Ordering::Relaxed);
            continue;
        };

        let base_off = pair_idx * 2 * desc_step;
        let uv_cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap_cpu0.ptr + base_off };
        let tex_cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap_cpu0.ptr + base_off + desc_step };
        let srv_table = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap_gpu0.ptr + base_off as u64 };
        pair_idx += 1;

        let uv_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: g.uv_byte_offset / 4,
                    NumElements: (g.bound_uv_bytes / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: live UV buffer resource, validated byte range, and CPU descriptor in `bake_heap`.
        unsafe { device.CreateShaderResourceView(&g.uv_res, Some(&uv_srv_desc), uv_cpu) };

        match &g.validated_alpha {
            Some((tex, fmt, most_detailed_mip, mips, swizzle)) => {
                let tex_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: *fmt,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: *swizzle,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MostDetailedMip: *most_detailed_mip,
                            MipLevels: *mips,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                };
                // SAFETY: validated Texture2D resource and CPU descriptor in `bake_heap`.
                unsafe { device.CreateShaderResourceView(tex, Some(&tex_srv_desc), tex_cpu) };
            }
            None => {
                let null_tex_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                            PlaneSlice: 0,
                            ResourceMinLODClamp: 0.0,
                        },
                    },
                };
                // SAFETY: null Texture2D SRV for custom-eval tests.
                unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&null_tex_desc), tex_cpu) };
            }
        }

        // SAFETY: live default-heap buffers.
        let (indices_va, array_va) = unsafe { (g.out_indices.GetGPUVirtualAddress(), array.GetGPUVirtualAddress()) };
        let data_va = inputs_base + g.data_offset;
        let descs_va = inputs_base + g.descs_offset;
        let scratch_va = scratch_base + g.scratch_offset;
        let idx_srv = if g.geom.index_width > 0 { g.geom.index_gpu_va & !3 } else { g.source.uv_gpu_va };
        let linkage = d3d12::Linkage {
            index_buffer: indices_va,
            index_stride: 4,
            index_format: DXGI_FORMAT_R32_UINT.0,
            base_location: 0,
            array: array_va,
        };
        let uv_refresh = g
            .source
            .uv_refresh
            .map(|(shadow, title_va)| (shadow, title_va, g.uv_refresh_len));
        let sampler_gpu = samplers.pick(g.source.sampler_clamp);
        items.push(PreparedItem {
            geometry_index: g.geom.geometry_index,
            generation: g.source.generation,
            tri_count: g.geom.tri_count,
            constants: g.constants,
            idx_srv,
            decoded_first: g.geom.decoded_first,
            uv_gpu_va: g.source.uv_gpu_va,
            srv_table,
            sampler_gpu,
            data_va,
            descs_va,
            scratch_va,
            out_indices: g.out_indices,
            array,
            linkage,
            histogram: g.histogram,
            uv_refresh,
            alpha_host_tex: g.source.alpha_host_tex,
            source_keep: g.source.keep,
        });
    }

    if items.is_empty() {
        return None;
    }

    Some(PreparedBake {
        dest,
        pipe,
        bake_heap,
        sampler_heap: &samplers.heap,
        inputs_slab,
        scratch_slab,
        items,
    })
}

/// Records all compute alpha-eval dispatches, Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`),
/// and OMM array builds in `prepared` onto `list4`. Returns `false` if `list7` is unavailable.
///
/// # Safety
/// Caller must ensure `list4` is open for recording, every resource in `prepared`
/// outlives GPU execution of `list4`, and all sampled alpha textures are in a
/// compute-readable SRV layout/state.
unsafe fn record_prepared_commands(list4: &ID3D12GraphicsCommandList4, prepared: &PreparedBake) -> bool {
    let Ok(l7) = list4.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    // SAFETY: caller upholds list state, resource lifetimes, and SRV states.
    unsafe {
        list4.SetComputeRootSignature(&prepared.pipe.root);
        list4.SetPipelineState(&prepared.pipe.pso);
        let heaps = [Some(prepared.bake_heap.clone()), Some(prepared.sampler_heap.clone())];
        list4.SetDescriptorHeaps(&heaps);
        let mut last_sampler = 0u64;
        for item in &prepared.items {
            if item.sampler_gpu.ptr != last_sampler {
                list4.SetComputeRootDescriptorTable(3, item.sampler_gpu);
                last_sampler = item.sampler_gpu.ptr;
            }
            let raw_consts = item.constants.as_u32_slice();
            list4.SetComputeRoot32BitConstants(0, BakeConstants::NUM_32BIT_VALUES, raw_consts.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, item.idx_srv);
            list4.SetComputeRootDescriptorTable(2, item.srv_table);
            list4.SetComputeRootUnorderedAccessView(4, item.data_va);
            list4.SetComputeRootUnorderedAccessView(5, item.descs_va);
            list4.SetComputeRootUnorderedAccessView(6, item.linkage.index_buffer);
            list4.Dispatch(item.tri_count.div_ceil(OMM_BAKE_THREADS), 1, 1);
        }

        let mut buf_barriers = Vec::with_capacity(1 + prepared.items.len());
        buf_barriers.push(D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            pResource: std::mem::ManuallyDrop::new(Some(prepared.inputs_slab.clone())),
            Offset: 0,
            Size: u64::MAX,
        });
        for item in &prepared.items {
            buf_barriers.push(D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                pResource: std::mem::ManuallyDrop::new(Some(item.out_indices.clone())),
                Offset: 0,
                Size: u64::MAX,
            });
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buf_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf_barriers.as_ptr(),
            },
        };
        l7.Barrier(&[group]);
        for b in &mut buf_barriers {
            std::mem::ManuallyDrop::drop(&mut b.pResource);
        }

        for item in &prepared.items {
            let array_desc = d3d12::ArrayDesc {
                histogram_entries: 1,
                histogram: item.histogram.as_ptr(),
                input: item.data_va,
                per_omm: item.descs_va,
                per_omm_stride: std::mem::size_of::<d3d12::OmmDesc>() as u64,
            };
            let array_inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE(d3d12::TYPE_OPACITY_MICROMAP_ARRAY),
                Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
                NumDescs: 1,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: (&raw const array_desc).cast(),
                },
            };
            list4.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: item.linkage.array,
                    Inputs: array_inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: item.scratch_va,
                },
                None,
            );
        }

        let mut buf_barriers = Vec::with_capacity(prepared.items.len());
        for item in &prepared.items {
            buf_barriers.push(D3D12_BUFFER_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
                SyncAfter: D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                    | D3D12_BARRIER_SYNC_COMPUTE_SHADING
                    | D3D12_BARRIER_SYNC_RAYTRACING,
                AccessBefore: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                AccessAfter: D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ
                    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
                pResource: std::mem::ManuallyDrop::new(Some(item.array.clone())),
                Offset: 0,
                Size: u64::MAX,
            });
        }
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buf_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: buf_barriers.as_ptr(),
            },
        };
        l7.Barrier(&[group]);
        for b in &mut buf_barriers {
            std::mem::ManuallyDrop::drop(&mut b.pResource);
        }
    }
    true
}

/// Records `prepared` inline on `host.list` before the BLAS build.
pub(crate) fn record_prepared_on_host(
    host: &crate::host::HostList,
    prepared: &PreparedBake,
) -> bool {
    let Ok(list4) = host.list.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    for item in &prepared.items {
        if let Some((ref shadow, title_va, len)) = item.uv_refresh {
            let (start, span) = shadow.span();
            if title_va >= start && title_va < start.saturating_add(span) {
                let refresh_len = len.min(shadow.left(title_va));
                if refresh_len > 0 {
                    shadow.refresh(
                        host,
                        title_va,
                        refresh_len,
                        crate::askwhy::Ask::sized(crate::askwhy::Who::RtRange, refresh_len),
                    );
                }
            }
        }
    }
    let mut there_all: Vec<crate::barriers::Texture> = Vec::new();
    let mut back_all: Vec<crate::barriers::Texture> = Vec::new();
    let mut seen_tex: HashSet<usize> = HashSet::new();
    for item in &prepared.items {
        let Some(ref copy) = item.alpha_host_tex else { continue };
        let key = Arc::as_ptr(copy) as usize;
        if !seen_tex.insert(key) {
            continue;
        }
        if let Some(layout_now) = host.layout_now(copy) {
            if !crate::barriers::holds(layout_now, crate::barriers::ACCESS_SHADER_RESOURCE) {
                let [to, from] = crate::barriers::around(
                    &copy.texture,
                    [0, 0, 0, 0, 0, 0],
                    layout_now,
                    crate::barriers::ACCESS_SHADER_RESOURCE,
                );
                there_all.push(to);
                back_all.push(from);
            }
        } else {
            let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_SHADER_RESOURCE);
            there_all.extend(there);
            back_all.extend(back);
        }
    }
    if !there_all.is_empty() {
        crate::barriers::record_textures(&host.list, &there_all);
    }
    // SAFETY: `host.list` is open, `host.mark_heaps_and_compute_lost()` invalidates cached
    // compute PSO/root and heaps for subsequent draws, sampled alpha textures were transitioned,
    // and all resources below are pinned via `host.keep`.
    if !unsafe { record_prepared_commands(&list4, prepared) } {
        if !back_all.is_empty() {
            crate::barriers::record_textures(&host.list, &back_all);
        }
        host.mark_heaps_and_compute_lost();
        return false;
    }
    if !back_all.is_empty() {
        crate::barriers::record_textures(&host.list, &back_all);
    }
    host.mark_heaps_and_compute_lost();
    host.keep(&prepared.bake_heap);
    host.keep(&prepared.inputs_slab);
    host.keep(&prepared.scratch_slab);
    for item in &prepared.items {
        host.keep(&item.array);
        host.keep(&item.out_indices);
        for r in &item.source_keep {
            host.keep(r);
        }
    }
    true
}

/// Commits `prepared`'s `OmmLink`s and `baked_generation` after recording succeeded.
///
/// Only runs on Ada+ / DXR 1.2 hosts where `omm_enabled` (`linkable() && is_capture_active()
/// && tier_1_2_supported`) is true; Ampere RTX 3080 Ti stays on the Tier-0 path above and
/// leaves `mixed_geoms` non-opaque because RAGE mixes opaque and alpha-cutout triangles inside
/// the same BLAS geometry.
pub(crate) fn commit_prepared(prepared: &PreparedBake) {
    for item in &prepared.items {
        let keep = vec![item.out_indices.clone()];
        link_omm(
            prepared.dest,
            item.geometry_index,
            Some(OmmLink::new(item.array.clone(), item.linkage, keep)),
        );
        {
            let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = guard
                .as_mut()
                .and_then(|m| m.get_mut(&(prepared.dest, item.geometry_index)))
            {
                entry.baked_generation = item.generation;
            }
        }
        BAKE_COUNTS.dispatched.fetch_add(1, Ordering::Relaxed);
        BAKE_COUNTS.per_tri_omm_built.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn bake_pending(device: &ID3D12Device, dest: u64, geometries: &[BakeGeometryInput]) -> bool {
    let Some(prepared) = prepare_pending(device, dest, geometries) else {
        return false;
    };
    let mut worker_guard = WORKER.lock().unwrap_or_else(|e| e.into_inner());
    if worker_guard.is_none() {
        *worker_guard = BakeWorker::create(device);
    }
    let Some(worker) = worker_guard.as_mut() else {
        prepared.note_aborted();
        return false;
    };
    // SAFETY: worker fence completed before the previous return.
    let ok = unsafe {
        if worker.alloc.Reset().is_err() || worker.list.Reset(&worker.alloc, None).is_err() {
            false
        } else {
            if !record_prepared_commands(&worker.list, &prepared) {
                false
            } else if worker.list.Close().is_err() {
                false
            } else if let Ok(command) = worker.list.cast::<ID3D12CommandList>() {
                crate::host::queue_execute(&worker.queue, &[Some(command)]);
                worker.wait_for_fence(device)
            } else {
                false
            }
        }
    };
    if !ok {
        prepared.note_aborted();
        return false;
    }
    commit_prepared(&prepared);
    true
}

/// Human-readable active OMM format (`"4-state"` default, `"2-state"` when overridden
/// via `LARP_RT_OMM_FORMAT=2state`) for Stage 0 activation telemetry.
#[inline]
pub(crate) fn omm_format_name() -> &'static str {
    match bake::configured_format() {
        Format::FourState => "4-state",
        Format::TwoState => "2-state",
    }
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn summary() -> String {
    let (total, ia, mesh, bindless) = vertex_source_counts();
    let (tier0_checked, tier0_promoted, tier0_kept_non_opaque, tier0_guard_blocked) = tier0_counts();
    let tier0_hit_records_synced = tier0_hit_records_synced();
    let (m_chk, m_hit, m_no_src, m_span_uv, m_guard, m_fit, m_enrolled) = match_stage0_counts();
    let (hr_cap, hr_res, hr_rej, hr_miss, hr_xform) = hitrec_stage0_counts();
    let (rej_flags0, rej_flags1, rej_thresh, rej_classify) = hitrec_reject_split_counts();
    let ld = tier0_leaf_diag();
    format!(
        "omm_format={} omm_sources={total} (ia={ia} mesh={mesh} bindless={bindless}) omm_linked={} omm_bake_dispatched={} omm_bake_cached={} omm_bake_failed={} omm_deferred_rebuilds={} omm_hitrec_table_captured={hr_cap} omm_hitrec_resolved={hr_res} omm_hitrec_rejected_flags={hr_rej} (rej_flags0={rej_flags0} rej_flags1={rej_flags1} rej_thresh={rej_thresh} rej_classify={rej_classify}) omm_hitrec_missing_view={hr_miss} omm_hitrec_gpu_owned={} omm_hitrec_needs_uv_xform={hr_xform} omm_match_checked={m_chk} omm_match_hit={m_hit} omm_match_miss_no_source={m_no_src} omm_match_miss_span_uv={m_span_uv} omm_match_miss_guard={m_guard} omm_match_miss_fit={m_fit} omm_rehydrate_enrolled={m_enrolled} mixed_geoms={} per_tri_omm_built={} tier0_checked={tier0_checked} tier0_promoted={tier0_promoted} tier0_geom_promoted={tier0_promoted} tier0_hit_records_synced={tier0_hit_records_synced} tier0_non_opaque_kept={tier0_kept_non_opaque} tier0_kept_non_opaque={tier0_kept_non_opaque} tier0_guard_blocked={tier0_guard_blocked} tier0_leaf_scanned={} tier0_leaf_bits={:?} tier0_leaf_geoms=(zero={},all_op={},all_non={},mixed={},oob_gi={})",
        omm_format_name(),
        linked(),
        BAKE_COUNTS.dispatched.load(Ordering::Relaxed),
        BAKE_COUNTS.skipped_cached.load(Ordering::Relaxed),
        BAKE_COUNTS.failed.load(Ordering::Relaxed),
        BAKE_COUNTS.deferred_rebuilds.load(Ordering::Relaxed),
        BAKE_COUNTS.hitrec_gpu_owned.load(Ordering::Relaxed),
        ld.mixed_geoms,
        per_tri_omm_built(),
        ld.leaves_scanned,
        ld.bit_hist,
        ld.zero_geoms,
        ld.all_opaque_geoms,
        ld.all_non_opaque_geoms,
        ld.mixed_geoms,
        ld.oob_gi,
    )
}

#[cfg(test)]
mod tests {
    use super::bake::*;
    use super::*;

    #[test]
    fn micromaps_are_off_by_default_on_nvidia_cards_before_the_rtx_40() {
        // RTX 3060 Ti (GA104), RTX 3090 (GA102), RTX 3050 laptop (GA107): off.
        assert!(!on_by_default(0x10de, 0x2489));
        assert!(!on_by_default(0x10de, 0x2204));
        assert!(!on_by_default(0x10de, 0x25a2));
        // RTX 4090 (AD102), RTX 4060 (AD107), RTX 5090 (GB202): on.
        assert!(on_by_default(0x10de, 0x2684));
        assert!(on_by_default(0x10de, 0x2882));
        assert!(on_by_default(0x10de, 0x2b85));
        // Other vendors: as the device says.
        assert!(on_by_default(0x1002, 0x744c));
        assert!(on_by_default(0x8086, 0xe20b));
    }

    #[test]
    fn a_device_takes_micromaps_only_at_tier_1_2_on_a_card_they_are_on_by_default() {
        assert!(device_takes(Some(12), Some((0x10de, 0x2684))));
        assert!(!device_takes(Some(12), Some((0x10de, 0x2204))), "RTX 30 at tier 1.2: off");
        assert!(!device_takes(Some(11), Some((0x10de, 0x2684))), "tier 1.1: off");
        assert!(!device_takes(None, Some((0x10de, 0x2684))), "tier not read: off");
        assert!(device_takes(Some(12), None), "ids not read: the tier decides");
    }

    #[test]
    fn note_device_policy_and_is_capture_active_gate_tier_and_refusal() {
        // Matches `hostcaps::Caps::rt_tier` encoding (`D3D12_RAYTRACING_TIER_1_1 = 11`, `1_2 = 12`).
        assert_eq!(d3d12::RAYTRACING_TIER_1_2, D3D12_RAYTRACING_TIER_1_1.0 + 1);
        assert_eq!(d3d12::RAYTRACING_PIPELINE_FLAG_ALLOW_OPACITY_MICROMAPS, 0x400);

        let rtx30 = Some((0x10de, 0x2204));
        let rtx50 = Some((0x10de, 0x2b85));
        let amd = Some((0x1002, 0x744c));

        assert!(!device_ok_for(None, rtx50, OmmMode::Bake, false));
        assert!(!device_ok_for(Some(10), rtx50, OmmMode::Bake, true));
        assert!(!device_ok_for(Some(11), rtx50, OmmMode::Bake, true));
        assert!(!device_ok_for(Some(11), amd, OmmMode::Bake, true));
        assert!(!device_ok_for(Some(12), rtx30, OmmMode::Bake, false));
        assert!(device_ok_for(Some(12), rtx30, OmmMode::Bake, true));
        assert!(device_ok_for(Some(12), rtx50, OmmMode::Bake, false));
        assert!(device_ok_for(Some(12), amd, OmmMode::Bake, false));
        assert!(!device_ok_for(Some(12), rtx50, OmmMode::Off, true));
        assert!(!device_ok_for(Some(12), rtx50, OmmMode::Off, false));
        assert_eq!(parse_omm_mode(Some("OFF")), OmmMode::Off);
        assert_eq!(parse_omm_mode(Some(" false ")), OmmMode::Off);
        assert_eq!(parse_omm_mode(Some("0")), OmmMode::Off);
        assert_eq!(parse_omm_mode(Some("experimental")), OmmMode::Experimental);
        assert_eq!(parse_omm_mode(None), OmmMode::Bake);
        assert!(parse_omm_explicitly_asked(Some("1")));
        assert!(parse_omm_explicitly_asked(Some("BAKE")));
        assert!(!parse_omm_explicitly_asked(Some("0")));
        assert!(!parse_omm_explicitly_asked(None));

        // Verify live `is_capture_active()` atomic mirror and refusal latch, restoring state after.
        let prev_dev = DEVICE_OK.load(Ordering::Relaxed);
        let prev_cap = CAPTURE_ACTIVE.load(Ordering::Relaxed);
        let prev_allow = PIPELINES_ALLOW.load(Ordering::Relaxed);
        let prev_ref = PIPELINES_REFUSED.load(Ordering::Relaxed);
        DEVICE_OK.store(false, Ordering::Relaxed);
        CAPTURE_ACTIVE.store(false, Ordering::Relaxed);
        PIPELINES_ALLOW.store(false, Ordering::Relaxed);
        PIPELINES_REFUSED.store(false, Ordering::Relaxed);
        assert!(!is_capture_active());
        assert!(!active());

        if let Some(host) = crate::host::host() {
            note_device(&host.device, None);
            assert!(!is_capture_active(), "None tier must keep capture off");
            assert!(!device_ok());
            note_device(&host.device, Some(D3D12_RAYTRACING_TIER_1_1.0));
            assert!(!is_capture_active(), "DXR 1.1 must keep capture off");
            assert!(!device_ok());
            note_device(&host.device, Some(d3d12::RAYTRACING_TIER_1_2));
            assert_eq!(is_capture_active(), device_ok());
        } else {
            CAPTURE_ACTIVE.store(true, Ordering::Relaxed);
            assert!(is_capture_active());
        }
        CAPTURE_ACTIVE.store(true, Ordering::Relaxed);
        set_pipelines_allow(false);
        assert!(!is_capture_active(), "refusal must immediately disable is_capture_active()");

        DEVICE_OK.store(prev_dev, Ordering::Relaxed);
        CAPTURE_ACTIVE.store(prev_cap, Ordering::Relaxed);
        PIPELINES_ALLOW.store(prev_allow, Ordering::Relaxed);
        PIPELINES_REFUSED.store(prev_ref, Ordering::Relaxed);
    }

    #[test]
    fn blases_link_before_pipelines_confirm_but_not_once_the_flag_is_refused() {
        // A BLAS may be built with OMMs linked before any ray-query pipeline
        // has been made (the flag is not yet confirmed), so the first BLAS
        // build of a level still bakes and links OMMs.
        assert!(linkable_with(true, false));
        // A device that does not take micromaps links nothing.
        assert!(!linkable_with(false, false));
        // Once D3D12 refuses the pre-SM 6.9 flag, no BLAS may be linked: an
        // OMM that a pipeline without the flag meets is undefined.
        assert!(!linkable_with(true, true));
        assert!(!linkable_with(false, true));
    }

    #[test]
    fn states_take_their_bits() {
        assert_eq!(omm_bytes(0, Format::TwoState), 1);
        assert_eq!(omm_bytes(3, Format::TwoState), 8);
        assert_eq!(omm_bytes(2, Format::FourState), 4);
        assert_eq!(omm_bytes(MAX_LEVEL, Format::FourState), 1 << 22);
        assert_eq!((state::UNKNOWN_OPAQUE, special::FULLY_UNKNOWN_OPAQUE), (3, -4));
        assert_eq!((ARRAY_ALIGNMENT, DESCS_ALIGNMENT), (128, 4));
    }

    #[test]
    fn ns3_4_2_four_state_omm_default_and_ada_blackwell_rdna4_matrix() {
        assert_eq!(bake::parse_omm_format(None), Format::FourState);
        assert_eq!(bake::parse_omm_format(Some("4")), Format::FourState);
        assert_eq!(bake::parse_omm_format(Some("2state")), Format::TwoState);
        assert_eq!(parse_omm_mode(None), OmmMode::Bake);
        // Ada (RTX 4090), Blackwell (RTX 5090), and RDNA4 (RX 9070 XT) default ON at DXR Tier 1.2.
        assert!(on_by_default(0x10de, 0x2684));
        assert!(on_by_default(0x10de, 0x2B85));
        assert!(on_by_default(0x1002, 0x7550));
        assert!(device_ok_for(Some(d3d12::RAYTRACING_TIER_1_2), Some((0x10de, 0x2684)), OmmMode::Bake, false));
        assert!(device_ok_for(Some(d3d12::RAYTRACING_TIER_1_2), Some((0x10de, 0x2B85)), OmmMode::Bake, false));
        assert!(device_ok_for(Some(d3d12::RAYTRACING_TIER_1_2), Some((0x1002, 0x7550)), OmmMode::Bake, false));
        // Pre-Ada Ampere (RTX 3080 Ti) stays off by default without explicit opt-in.
        assert!(!on_by_default(0x10de, 0x2208));
        assert!(!device_ok_for(Some(d3d12::RAYTRACING_TIER_1_2), Some((0x10de, 0x2208)), OmmMode::Bake, false));
    }

    #[test]
    fn the_structures_are_the_header_sizes() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<d3d12::OmmDesc>(), 8);
        assert_eq!(size_of::<d3d12::HistogramEntry>(), 12);
        assert_eq!(size_of::<d3d12::ArrayDesc>(), 40);
        assert_eq!(offset_of!(d3d12::ArrayDesc, input), 16);
        assert_eq!(size_of::<d3d12::Linkage>(), 32);
        assert_eq!(offset_of!(d3d12::Linkage, array), 24);
        assert_eq!(size_of::<d3d12::OmmTriangles>(), 16);
    }

    #[test]
    fn bake_constants_match_root_constant_count() {
        assert_eq!(DEFAULT_OMM_LEVEL, 2);
        assert_eq!(std::mem::size_of::<BakeConstants>(), 56);
        assert_eq!(BakeConstants::NUM_32BIT_VALUES, 14);
        let mut c = BakeConstants::new(100, 300, 2, 0, 32, 12, DEFAULT_OMM_LEVEL, Format::TwoState, 0.5);
        c.uv_buf_bytes = 9600;
        assert_eq!(c.omm_stride_bytes, 4);
        assert_eq!(c.as_u32_slice()[9], 0.5f32.to_bits());
        assert_eq!(c.as_u32_slice()[12], UvFormat::F32x2 as u32);
        assert_eq!(c.as_u32_slice()[13], 9600);
    }

    #[test]
    fn emitted_hlsl_supports_packed_uv_formats() {
        let src = emit_bake_hlsl(None);
        assert!(src.contains("uint  UvFormat;"));
        assert!(src.contains("uint  UvBufBytes;"));
        assert!(src.contains("read_end > UvBufBytes"));
        assert!(src.contains("f16tof32"));
    }

    #[test]
    fn emitted_hlsl_contains_bird_curve_and_entry_point() {
        let src = emit_bake_hlsl(None);
        assert!(src.contains("void index_to_dbary"));
        assert!(src.contains("void micro_triangle"));
        assert!(src.contains("void main(uint3 dtid : SV_DispatchThreadID)"));
        assert!(src.contains("SPECIAL_FULLY_OPAQUE"));
        assert!(src.contains("SPECIAL_FULLY_TRANSPARENT"));
    }

    #[test]
    fn two_state_never_emits_unknown_states() {
        let src = emit_bake_hlsl(None);
        let four_idx = src.find("} else if (four_state) {").expect("four_state branch");
        let else_idx = src[four_idx..].find("} else {").expect("two_state branch") + four_idx;
        let end_idx = src[else_idx..].find("all_opaque").expect("end of state match") + else_idx;
        assert!(src[four_idx..else_idx].contains("STATE_UNKNOWN_OPAQUE"));
        assert!(src[else_idx..end_idx].contains("STATE_OPAQUE : STATE_TRANSPARENT"));
        assert!(!src[else_idx..end_idx].contains("STATE_UNKNOWN"));
    }

    #[test]
    fn custom_alpha_slice_hook_is_inlined() {
        let custom = "bool eval_opaque(float2 uv) { return uv.x < Cutoff; }";
        let src = emit_bake_hlsl(Some(custom));
        assert!(src.contains("return uv.x < Cutoff;"));
        assert!(!src.contains("AlphaTex.SampleLevel"));
    }

    /// The shipped bake shader is compiled from today's source: after a change to
    /// `emit_bake_hlsl`, compile it again into `SHIPPED_BAKE` and update
    /// `SHIPPED_BAKE_SOURCE` (players have no dxc.exe).
    #[test]
    fn the_shipped_bake_is_this_source() {
        let src = emit_bake_hlsl(None);
        assert_eq!(super::fnv1a64(src.as_bytes()), super::SHIPPED_BAKE_SOURCE, "SHIPPED_BAKE is stale");
        assert_eq!(&super::SHIPPED_BAKE[..4], b"DXBC");
    }

    fn upload(device: &ID3D12Device, bytes: &[u8]) -> Option<ID3D12Resource> {
        let size = (bytes.len() as u64).max(256).next_multiple_of(256);
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer; an upload heap.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut r,
                )
                .ok()?;
        }
        let r = r?;
        let mut at: *mut core::ffi::c_void = std::ptr::null_mut();
        // SAFETY: an upload buffer mapped for its whole extent.
        unsafe {
            r.Map(0, None, Some(&mut at)).ok()?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.cast::<u8>(), bytes.len());
            r.Unmap(0, None);
        }
        Some(r)
    }

    fn compile(src: &str) -> Option<Vec<u8>> {
        let dxc = dxc()?;
        let dir = std::env::temp_dir().join("larp-omm-bake-test");
        std::fs::create_dir_all(&dir).ok()?;
        let (hlsl, out) = (dir.join("t.hlsl"), dir.join("t.dxil"));
        std::fs::write(&hlsl, src).ok()?;
        let ok = std::process::Command::new(dxc)
            .args(["-nologo", "-T", "cs_6_6", "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .ok()?
            .success();
        ok.then(|| std::fs::read(out).ok()).flatten()
    }

    fn heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE) -> Option<ID3D12DescriptorHeap> {
        // SAFETY: a valid heap description and out pointer.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()
        }
    }

    #[test]
    fn a_registered_source_bakes_and_links() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        if !tier_1_2_supported(device) {
            eprintln!("no ray tracing tier 1.2; skipped");
            return;
        }
        let src = emit_bake_hlsl(Some("bool eval_opaque(float2 uv) { return uv.x < Cutoff; }"));
        let Some(bytes) = compile(&src) else {
            eprintln!("no dxc; skipped");
            return;
        };
        if !init_pipeline(device, &bytes) {
            eprintln!("no bake pipeline; skipped");
            return;
        }
        let uvs: [f32; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        // SAFETY: the array's bytes.
        let Some(uv_buf) = upload(device, unsafe {
            std::slice::from_raw_parts(uvs.as_ptr().cast::<u8>(), std::mem::size_of_val(&uvs))
        }) else {
            return;
        };
        let Some(srv_heap) = heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else { return };
        // SAFETY: live buffer and heap.
        let (uv_gpu_va, alpha_srv) =
            unsafe { (uv_buf.GetGPUVirtualAddress(), srv_heap.GetGPUDescriptorHandleForHeapStart()) };
        let source = AlphaSource {
            uv_gpu_va,
            uv_buf_bytes: std::mem::size_of_val(&uvs) as u64,
            uv_stride: 8,
            uv_offset: 0,
            uv_format: 0,
            srv_heap,
            alpha_srv,
            cutoff: 0.5,
            alpha_channel: 0,
            flags: 0,
            level: DEFAULT_OMM_LEVEL,
            format: Format::TwoState,
            generation: 1,
            source_kind: SourceKind::Ia,
            sampler_clamp: false,
            uv_refresh: None,
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
            keep: vec![uv_buf],
        };
        let dest = 0x7E_0000_2000;
        register_alpha_source(dest, 0, source);
        let input = BakeGeometryInput { geometry_index: 0, tri_count: 2, vertex_count: 6, index_gpu_va: 0, index_width: 0, decoded_first: None };
        let before = linked();
        assert!(bake_pending(device, dest, &[input]), "the bake should have linked");
        assert!(has_omm(dest, 0));
        assert!(linked() > before);
        clear_alpha_source(dest, 0);
    }

    #[test]
    fn span_lookup_matches_sub_allocated_vertex_slices() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let Some(srv_heap) = heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else { return };
        let Some(buf) = upload(device, &[0u8; 64]) else { return };
        // SAFETY: live heap.
        let alpha_srv = unsafe { srv_heap.GetGPUDescriptorHandleForHeapStart() };
        let base_va = 0x7A_0000_1000u64;
        let src = AlphaSource {
            uv_gpu_va: 0x9000_0000,
            uv_buf_bytes: 8 * 100,
            uv_stride: 8,
            uv_offset: 0,
            uv_format: 1,
            srv_heap,
            alpha_srv,
            cutoff: 0.5,
            alpha_channel: 3,
            flags: 0,
            level: 2,
            format: Format::TwoState,
            generation: 42,
            source_kind: SourceKind::Ia,
            sampler_clamp: false,
            uv_refresh: None,
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
            keep: vec![buf],
        };
        assert!(register_vertex_span(base_va, 16 * 100, 16, src));
        assert_eq!(vertex_span_for(base_va), Some((base_va, base_va + 16 * 100)));
        assert_eq!(vertex_span_for(base_va + 80), Some((base_va, base_va + 16 * 100)));
        let hit = source_for_vertex(base_va + 80).expect("sub-slice inside span should resolve");
        assert_eq!(hit.uv_gpu_va, 0x9000_0000 + 40);
        assert_eq!(hit.uv_buf_bytes, 8 * 100 - 40);
        assert!(source_for_vertex(base_va + 16 * 100).is_none());
    }

    #[test]
    fn validate_texture2d_srv_desc_rejects_arrays_msaa_depth_and_int() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_BC7_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        assert_eq!(validate_texture2d_srv_desc(&desc), Some(DXGI_FORMAT_BC7_UNORM));
        let mut array_desc = desc;
        array_desc.DepthOrArraySize = 6;
        assert_eq!(validate_texture2d_srv_desc(&array_desc), None);
        let mut msaa_desc = desc;
        msaa_desc.SampleDesc.Count = 4;
        assert_eq!(validate_texture2d_srv_desc(&msaa_desc), None);
        let mut tex3d_desc = desc;
        tex3d_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert_eq!(validate_texture2d_srv_desc(&tex3d_desc), None);
        let mut deny_desc = desc;
        deny_desc.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert_eq!(validate_texture2d_srv_desc(&deny_desc), None);
        let mut depth_desc = desc;
        depth_desc.Format = DXGI_FORMAT_D32_FLOAT;
        assert_eq!(validate_texture2d_srv_desc(&depth_desc), None);
        let mut uint_desc = desc;
        uint_desc.Format = DXGI_FORMAT_R32_UINT;
        assert_eq!(validate_texture2d_srv_desc(&uint_desc), None);
        desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        assert_eq!(validate_texture2d_srv_desc(&desc), Some(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB));
    }

    #[test]
    fn omm_rtas_buffer_flags_match_rt_helper() {
        assert_eq!(
            crate::rt::rtas_buffer_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true),
            (
                true,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            )
        );
        assert_eq!(
            crate::rt::rtas_buffer_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, false),
            (
                true,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            )
        );
        assert_eq!(
            crate::rt::rtas_buffer_flags(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert_eq!(
            crate::rt::rtas_buffer_flags(D3D12_RESOURCE_STATE_COMMON, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
    }

    #[test]
    fn mesh_span_uv_and_position_selection_covers_separate_packed_and_interleaved_layouts() {
        // Standard mesh-shader foliage layout: raw/structured positions + 2-comp UV + R16 index buffer.
        let separate = [
            MeshGeomSpan {
                title_va: 0x10_0000,
                len_bytes: 4096,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
            MeshGeomSpan {
                title_va: 0x20_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R16G16_UNORM.0 as u32,
                stride: 4,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0x30_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16_UINT.0 as u32,
                stride: 2,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&separate), Some((1, UvFormat::U16Unorm2)));
        assert!(is_mesh_position_span(&separate, 0, 1));
        assert!(!is_mesh_position_span(&separate, 1, 1), "separate UV buffer must not be registered as position");
        assert!(!is_mesh_position_span(&separate, 2, 1), "index-only buffer must be excluded");

        // Packed 4-component UV fallback when no 2-comp UV exists but another non-index geometry stream exists.
        let packed = [
            MeshGeomSpan {
                title_va: 0x40_0000,
                len_bytes: 3072,
                dxgi_fmt: DXGI_FORMAT_UNKNOWN.0 as u32,
                stride: 12,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0x50_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32,
                stride: 8,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0x60_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R32_UINT.0 as u32,
                stride: 4,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&packed), Some((1, UvFormat::F16x2)));
        assert!(is_mesh_position_span(&packed, 0, 1));
        assert!(!is_mesh_position_span(&packed, 1, 1));
        assert!(!is_mesh_position_span(&packed, 2, 1));

        // Lone 4-comp buffer + index buffer must NOT be misclassified as packed UV.
        let lone_pos4 = [
            MeshGeomSpan {
                title_va: 0x70_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32,
                stride: 8,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0x80_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R16_UINT.0 as u32,
                stride: 2,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&lone_pos4), None);

        // Interleaved single UV-typed stream + index buffer keeps slot 0 as position span fallback.
        let interleaved = [
            MeshGeomSpan {
                title_va: 0x90_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R32G32_FLOAT.0 as u32,
                stride: 8,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0x91_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R16_UINT.0 as u32,
                stride: 2,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&interleaved), Some((0, UvFormat::F32x2)));
        assert!(is_mesh_position_span(&interleaved, 0, 0));
        assert!(!is_mesh_position_span(&interleaved, 1, 0));

        // Sampler clamp selection policy.
        assert!(!choose_sampler_clamp(false, false));
        assert!(choose_sampler_clamp(false, true));
        assert!(choose_sampler_clamp(true, false));
        assert!(choose_sampler_clamp(true, true));

        // Bad-stride 2-comp span must NOT shadow a valid subsequent UV span.
        let bad_then_good = [
            MeshGeomSpan {
                title_va: 0xA0_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R32G32_FLOAT.0 as u32,
                stride: 4, // too small for F32x2 (needs 8 B)
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0xA1_0000,
                len_bytes: 1024,
                dxgi_fmt: DXGI_FORMAT_R16G16_UNORM.0 as u32,
                stride: 4,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&bad_then_good), Some((1, UvFormat::U16Unorm2)));

        // Raw spans (`is_raw = true`) and untyped structured SRVs (`DXGI_FORMAT_UNKNOWN`)
        // stay fail-closed (never guess UV encoding without format metadata).
        let raw_and_untyped_structured = [
            MeshGeomSpan {
                title_va: 0xB0_0000,
                len_bytes: 4096,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
            MeshGeomSpan {
                title_va: 0xB1_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_UNKNOWN.0 as u32,
                stride: 8,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&raw_and_untyped_structured), None);

        // Raw span carrying a 2-comp format tag is still rejected fail-closed.
        let raw_tagged = [MeshGeomSpan {
            title_va: 0xB2_0000,
            len_bytes: 1024,
            dxgi_fmt: DXGI_FORMAT_R16G16_UNORM.0 as u32,
            stride: 4,
            is_raw: true,
        }];
        assert_eq!(pick_mesh_uv_index(&raw_tagged), None);

        // Packed 4-component fallback prefers FLOAT/UNORM UV over SNORM tangent/normal.
        let snorm_and_float_uv4 = [
            MeshGeomSpan {
                title_va: 0xC0_0000,
                len_bytes: 3072,
                dxgi_fmt: DXGI_FORMAT_UNKNOWN.0 as u32,
                stride: 12,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0xC1_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16G16B16A16_SNORM.0 as u32,
                stride: 8,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: 0xC2_0000,
                len_bytes: 2048,
                dxgi_fmt: DXGI_FORMAT_R16G16B16A16_FLOAT.0 as u32,
                stride: 8,
                is_raw: false,
            },
        ];
        assert_eq!(pick_mesh_uv_index(&snorm_and_float_uv4), Some((2, UvFormat::F16x2)));

        // Bake SRV mip clamping + component mapping validation.
        assert_eq!(
            alpha_tex_srv_params(8, 2, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING),
            (2, 6, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
        );
        assert_eq!(
            alpha_tex_srv_params(4, 10, 0),
            (3, 1, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
        );
        let custom_swizzle = 0x1000 | (0) | (1 << 3) | (2 << 6) | (0 << 9); // (R,G,B,R)
        assert_eq!(alpha_tex_srv_params(5, 1, custom_swizzle), (1, 4, custom_swizzle));
        // Invalid component value (6) or missing always-set bit falls back to default.
        assert_eq!(
            alpha_tex_srv_params(5, 0, 0x1000 | (6 << 9)),
            (0, 5, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
        );
        assert_eq!(
            alpha_tex_srv_params(5, 0, 0x0688),
            (0, 5, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING)
        );
    }

    #[test]
    fn mesh_span_capture_registers_dedups_updates_and_resolves_quantized_headers() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let Some(srv_heap) = heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else { return };
        let Some(buf) = upload(device, &[0u8; 64]) else { return };
        // SAFETY: live heap.
        let alpha_srv = unsafe { srv_heap.GetGPUDescriptorHandleForHeapStart() };

        let pos_raw_va = 0x7C_0001_0000u64;
        let pos_struct_va = 0x7C_0002_0000u64;
        let uv_va = 0x7C_0003_0000u64;
        let idx_va = 0x7C_0004_0000u64;

        let spans = [
            MeshGeomSpan {
                title_va: pos_raw_va,
                len_bytes: 4096,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
            MeshGeomSpan {
                title_va: pos_struct_va,
                len_bytes: 12 * 100,
                dxgi_fmt: DXGI_FORMAT_UNKNOWN.0 as u32,
                stride: 12,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: uv_va,
                len_bytes: 4 * 100,
                dxgi_fmt: DXGI_FORMAT_R16G16_UNORM.0 as u32,
                stride: 4,
                is_raw: false,
            },
            MeshGeomSpan {
                title_va: idx_va,
                len_bytes: 2 * 300,
                dxgi_fmt: DXGI_FORMAT_R16_UINT.0 as u32,
                stride: 2,
                is_raw: false,
            },
            // Duplicate VA must deduplicate cleanly in one batch.
            MeshGeomSpan {
                title_va: pos_raw_va,
                len_bytes: 4096,
                dxgi_fmt: DXGI_FORMAT_R32_TYPELESS.0 as u32,
                stride: 4,
                is_raw: true,
            },
        ];

        let make_src = |generation: u64, clamp: bool| AlphaSource {
            uv_gpu_va: 0xA000_0000,
            uv_buf_bytes: 4 * 100,
            uv_stride: 4,
            uv_offset: 0,
            uv_format: UvFormat::U16Unorm2 as u32,
            srv_heap: srv_heap.clone(),
            alpha_srv,
            cutoff: 0.5,
            alpha_channel: 3,
            flags: 0,
            level: 2,
            format: Format::FourState,
            generation,
            source_kind: SourceKind::Mesh,
            sampler_clamp: clamp,
            uv_refresh: None,
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
            keep: vec![buf.clone()],
        };

        let (uv_idx, uv_fmt) = pick_mesh_uv_index(&spans).expect("mesh UV picked");
        assert_eq!((uv_idx, uv_fmt), (2, UvFormat::U16Unorm2));

        let before_mesh = vertex_source_counts().2;
        assert_eq!(register_mesh_spans(&spans, uv_idx, make_src(101, true)), 2);
        assert!(vertex_source_counts().2 >= before_mesh + 2);

        // Re-registering with identical generation deduplicates (0 new inserts) and extends span end.
        let mut wider = spans;
        wider[0].len_bytes = 8192;
        assert_eq!(register_mesh_spans(&wider, uv_idx, make_src(101, true)), 0);
        assert_eq!(vertex_span_for(pos_raw_va), Some((pos_raw_va, pos_raw_va + 8192)));

        // Index and separate UV buffers must not be registered as position keys.
        assert!(source_for_vertex(idx_va).is_none());
        assert!(source_for_vertex(uv_va).is_none());

        // Quantized format-16 header resolution (`title_vb - 32 == pos_raw_va`) keeps UVs unshifted.
        let q_hit = source_for_vertex_with_header(pos_raw_va + 32, 32, 8).expect("quantized header match");
        assert_eq!(q_hit.source_kind, SourceKind::Mesh);
        assert!(q_hit.sampler_clamp);
        assert_eq!(q_hit.uv_gpu_va, 0xA000_0000);
        assert_eq!(q_hit.generation, 101);

        // Sub-allocated structured vertex slice shifts UV VA proportionally (`10` verts * 4 B = 40 B).
        let s_hit = source_for_vertex_with_header(pos_struct_va + 12 * 10, 0, 12).expect("structured sub-slice");
        assert_eq!(s_hit.uv_gpu_va, 0xA000_0000 + 40);
        assert_eq!(s_hit.uv_buf_bytes, 4 * 100 - 40);

        // Generation update re-registers both spans and updates sampler_clamp.
        assert_eq!(register_mesh_spans(&spans, uv_idx, make_src(202, false)), 2);
        let updated = source_for_vertex(pos_raw_va).expect("updated mesh span");
        assert_eq!(updated.generation, 202);
        assert!(!updated.sampler_clamp);

        // Zero VA is always rejected safely.
        assert!(!register_vertex_span(0, 1024, 12, make_src(303, false)));
    }

    #[test]
    fn capture_inactive_gate_is_zero_work_when_disabled() {
        let prev_cap = CAPTURE_ACTIVE.load(Ordering::Relaxed);
        CAPTURE_ACTIVE.store(false, Ordering::Relaxed);

        let mut called = 0usize;
        assert!(!is_capture_active());
        assert!(!capture_if_active(|| called += 1));
        assert_eq!(called, 0, "inactive capture gate must not execute slow path");

        CAPTURE_ACTIVE.store(true, Ordering::Relaxed);
        assert!(is_capture_active());
        assert!(capture_if_active(|| called += 1));
        assert_eq!(called, 1);

        CAPTURE_ACTIVE.store(prev_cap, Ordering::Relaxed);
    }

    #[test]
    fn cbv_alpha_cutoff_uv_offset_and_generation_mixing() {
        assert_eq!(parse_alpha_cutoff(None), 0.5);
        assert_eq!(parse_alpha_cutoff(Some("0.33")), 0.33);
        for bad in ["0", "0.0", "1.0", "-0.5", "NaN", "inf", "abc", ""] {
            assert_eq!(parse_alpha_cutoff(Some(bad)), 0.5, "bad cutoff {bad:?}");
        }

        // Alignment & stride validation for UV offsets.
        assert_eq!(extract_uv_offset_checked(12, 8, 32), Some(12));
        assert_eq!(extract_uv_offset_checked(10, 8, 32), None, "F32x2 requires 4B align");
        assert_eq!(extract_uv_offset_checked(10, 4, 32), Some(10));
        assert_eq!(extract_uv_offset_checked(9, 4, 32), None, "16-bit UV requires 2B align");
        assert_eq!(extract_uv_offset_checked(28, 8, 32), None, "overflows stride");
        assert_eq!(extract_uv_offset_checked(0, 8, 0), None, "zero stride");

        let mut cbv = [0u8; 32];
        cbv[4..8].copy_from_slice(&0.42f32.to_le_bytes());
        cbv[12..16].copy_from_slice(&16u32.to_le_bytes());

        // Unhinted CBV preserves conservative fallback cutoff & validated IA UV offset.
        let unhinted = extract_cbv_alpha_params_with(&cbv, None, 0.5, 12, 8, 32);
        assert_eq!(unhinted.cutoff, 0.5);
        assert_eq!(unhinted.uv_offset, 12);
        assert!(!unhinted.cutoff_from_cbv);
        assert!(!unhinted.uv_offset_from_cbv);

        // Registered/explicit CBV hint extracts exact cutoff, UV offset, channel, and invert bit.
        let hint = CbvAlphaHints {
            cutoff_byte_offset: Some(4),
            uv_offset_byte_offset: Some(12),
            alpha_channel: 0,
            flags: 3, // masked to bit 0
        };
        let extracted = extract_cbv_alpha_params_with(&cbv, Some(hint), 0.5, 0, 8, 32);
        assert_eq!(extracted.cutoff, 0.42);
        assert_eq!(extracted.uv_offset, 16);
        assert_eq!(extracted.alpha_channel, 0);
        assert_eq!(extracted.flags, 1);
        assert!(extracted.cutoff_from_cbv);
        assert!(extracted.uv_offset_from_cbv);

        // NaN cutoff in CBV falls back safely while valid UV offset still applies.
        cbv[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        let bad_cbv = extract_cbv_alpha_params_with(&cbv, Some(hint), 0.35, 0, 8, 32);
        assert_eq!(bad_cbv.cutoff, 0.35);
        assert!(!bad_cbv.cutoff_from_cbv);
        assert!(bad_cbv.uv_offset_from_cbv);

        // Material changes must perturb source generation hash.
        let g0 = mix_material_params_into_generation(0x1234, &unhinted);
        let g1 = mix_material_params_into_generation(0x1234, &extracted);
        assert_ne!(g0, 0);
        assert_ne!(g0, g1);
    }

    #[test]
    fn slot_direct_base_partition_and_dedup() {
        let base = larp_shader::emit::SLOT_DIRECT_BASE;
        let top = base + larp_shader::emit::MAX_DIRECT_SLOTS;
        assert!(!is_direct_base_slot(base - 1));
        assert!(is_direct_base_slot(base));
        assert!(is_direct_base_slot(top - 1));
        assert!(!is_direct_base_slot(top));
        assert!(!is_direct_base_slot(248)); // SLOT_RTAS
        assert!(!is_direct_base_slot(252)); // SLOT_TABLES
        assert!(!is_direct_base_slot(254)); // SLOT_MEMORY

        let (regular, direct) = partition_direct_root_slots(&[
            (3, 1),
            (base, 2),
            (base + 5, 4),
            (252, 6),
            (254, 7),
        ]);
        assert_eq!(regular, vec![(3, 1)]);
        assert_eq!(direct, vec![(base, 2), (base + 5, 4)]);

        let plan = collect_direct_base_scan_targets(&[
            DirectRootBinding { slot: base, table_param: 1, entry: 4, is_cbv: false },
            DirectRootBinding { slot: base + 1, table_param: 1, entry: 4, is_cbv: false }, // dup
            DirectRootBinding { slot: base + 2, table_param: 1, entry: 8, is_cbv: true },
            DirectRootBinding { slot: base + 3, table_param: 1, entry: 8, is_cbv: true }, // dup
            DirectRootBinding { slot: 252, table_param: 0, entry: 0, is_cbv: false }, // system slot
            DirectRootBinding { slot: 4, table_param: 0, entry: 1, is_cbv: true }, // non-direct
        ]);
        assert_eq!(plan.geometry_srvs.len(), 1);
        assert_eq!(plan.geometry_srvs[0].entry, 4);
        assert_eq!(plan.alpha_cbvs.len(), 1);
        assert_eq!(plan.alpha_cbvs[0].entry, 8);
    }

    #[test]
    fn pending_vertex_rebuild_drain_and_requeue_on_isolated_registry() {
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let Some(srv_heap) = heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else { return };
        let mk = |generation: u64, cutoff: f32, uv_offset: u32, kind: SourceKind| AlphaSource {
            uv_gpu_va: 0x5000_0000,
            uv_buf_bytes: 4096,
            uv_stride: 32,
            uv_offset,
            uv_format: UvFormat::F32x2 as u32,
            srv_heap: srv_heap.clone(),
            alpha_srv: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0 },
            cutoff,
            alpha_channel: 3,
            flags: 0,
            level: DEFAULT_OMM_LEVEL,
            format: Format::FourState,
            generation,
            source_kind: kind,
            sampler_clamp: false,
            uv_refresh: None,
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
            keep: Vec::new(),
        };

        let mut reg = VertexRegistry::new();
        reg.map.insert(0x1000, mk(11, 0.4, 8, SourceKind::Ia));
        reg.spans.insert(0x1000, (0x2000, 0x1000, 12));
        reg.pending_set.insert(0x1000);
        reg.pending_rebuilds.push_back(0x1000);

        // Stale evicted VA in queue is skipped cleanly while counting as popped.
        reg.pending_set.insert(0xDEAD);
        reg.pending_rebuilds.push_back(0xDEAD);

        reg.map.insert(0x3000, mk(22, 0.65, 16, SourceKind::Mesh));
        reg.spans.insert(0x3000, (0x4000, 0x3000, 16));
        reg.pending_set.insert(0x3000);
        reg.pending_rebuilds.push_back(0x3000);

        let (batch1, popped1) = drain_pending_from_registry(&mut reg, 1);
        assert_eq!(popped1, 1);
        assert_eq!(batch1.len(), 1);
        assert_eq!(batch1[0].vertex_va, 0x1000);
        assert_eq!(batch1[0].span_end, 0x2000);
        assert_eq!(batch1[0].cutoff, 0.4);
        assert_eq!(batch1[0].uv_offset, 8);
        assert_eq!(batch1[0].source_kind, SourceKind::Ia);

        // Next drain pops the evicted 0xDEAD and the live 0x3000.
        let (batch2, popped2) = drain_pending_from_registry(&mut reg, 4);
        assert_eq!(popped2, 2);
        assert_eq!(batch2.len(), 1);
        assert_eq!(batch2[0].vertex_va, 0x3000);
        assert_eq!(batch2[0].cutoff, 0.65);

        // Requeue deduplicates and rejects unknown/evicted VAs.
        assert!(!requeue_pending_into_registry(&mut reg, 0xDEAD));
        assert!(requeue_pending_into_registry(&mut reg, 0x1000));
        assert!(!requeue_pending_into_registry(&mut reg, 0x1000));
    }

    #[test]
    fn take_and_invalidate_pending_vertex_rebuild_resets_baked_generation() {
        let Some(host) = crate::host::host() else { return };
        let Some(srv_heap) = heap(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else {
            return;
        };
        let va = 0xDEAD_BEEF_1000u64;
        let uv_va = 0xDEAD_BEEF_2000u64;
        let dest = 0xDEAD_BEEF_3000u64;
        let mk_src = |generation: u64| AlphaSource {
            uv_gpu_va: uv_va,
            uv_buf_bytes: 256,
            uv_stride: 32,
            uv_offset: 12,
            uv_format: UvFormat::F32x2 as u32,
            srv_heap: srv_heap.clone(),
            alpha_srv: D3D12_GPU_DESCRIPTOR_HANDLE { ptr: 0x100 },
            cutoff: 0.35,
            alpha_channel: 3,
            flags: 0,
            level: DEFAULT_OMM_LEVEL,
            format: Format::FourState,
            generation,
            source_kind: SourceKind::Ia,
            sampler_clamp: false,
            uv_refresh: None,
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
            keep: Vec::new(),
        };
        {
            let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
            let reg = guard.get_or_insert_with(VertexRegistry::new);
            reg.pending_set.clear();
            reg.pending_rebuilds.clear();
            reg.map.insert(va, mk_src(7));
            reg.pending_set.insert(va);
            reg.pending_rebuilds.push_back(va);
            PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
        }
        {
            let mut guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
            guard.get_or_insert_with(HashMap::new).insert(
                (dest, 0),
                RegisteredSource { source: mk_src(7), baked_generation: 7 },
            );
        }
        let taken = take_pending_vertex_rebuilds(4);
        assert!(taken.contains(&va));
        assert_eq!(invalidate_baked_for_vertex(va), 1);
        {
            let guard = SOURCES.lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.as_ref().unwrap().get(&(dest, 0)).unwrap();
            assert_eq!(entry.baked_generation, 0);
        }
        clear_blas_sources(dest);
        let mut guard = VERTEX_SOURCES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reg) = guard.as_mut() {
            reg.map.remove(&va);
            reg.pending_set.remove(&va);
            reg.pending_rebuilds.retain(|&v| v != va);
            PENDING_REBUILD_COUNT.store(reg.pending_rebuilds.len(), Ordering::Relaxed);
        }
    }

    #[test]
    fn rage_hit_record_class3_and_shadow_card_guards() {
        // Normal geometry passes both guards.
        let normal = HitRecordFlags::new(0, 0);
        assert!(!is_class3_transparent(normal));
        assert!(!is_projected_shadow_card(normal));
        assert_eq!(classify_hit_record(normal), OmmHitRecordPolicy::Allow);
        assert_eq!(forced_omm_state(normal), None);
        assert_eq!(guarded_bake_state(state::OPAQUE, normal), state::OPAQUE);
        assert_eq!(encode_hit_record_bake_flags(1, normal), 1);

        // Class-3 transparent guard: (flags0 & 7) == 3 && (flags1 & 0x20) == 0 -> UNKNOWN_TRANSPARENT (2).
        let class3 = HitRecordFlags::new(3, 0);
        assert!(is_class3_transparent(class3));
        assert!(!is_projected_shadow_card(class3));
        assert_eq!(classify_hit_record(class3), OmmHitRecordPolicy::ForceUnknownTransparent);
        assert_eq!(forced_omm_state(class3), Some(state::UNKNOWN_TRANSPARENT));
        assert_eq!(state::UNKNOWN_TRANSPARENT, 2);
        assert_eq!(guarded_bake_state(state::OPAQUE, class3), state::UNKNOWN_TRANSPARENT);
        assert_eq!(guarded_bake_state(state::UNKNOWN_OPAQUE, class3), state::UNKNOWN_TRANSPARENT);
        assert_eq!(guarded_bake_state(state::TRANSPARENT, class3), state::UNKNOWN_TRANSPARENT);
        assert_eq!(
            encode_hit_record_bake_flags(1, class3),
            1 | bake::BAKE_FLAG_FORCE_UNKNOWN_TRANSPARENT
        );

        // High bits unrelated to shadow-card mask keep class-3 classification (`0x2000 & 0x3DA00 == 0`).
        let class3_other = HitRecordFlags::new(0x2003, 0x04);
        assert_eq!(classify_hit_record(class3_other), OmmHitRecordPolicy::ForceUnknownTransparent);

        // Projected shadow-card guard: (flags1 & 0x20) != 0 || (flags0 & 0x3DA00) != 0.
        let sc_f1 = HitRecordFlags::new(3, 0x20);
        assert!(!is_class3_transparent(sc_f1));
        assert!(is_projected_shadow_card(sc_f1));
        assert_eq!(classify_hit_record(sc_f1), OmmHitRecordPolicy::ProjectedShadowCard);
        assert_eq!(forced_omm_state(sc_f1), Some(state::UNKNOWN_TRANSPARENT));
        assert_eq!(guarded_bake_state(state::OPAQUE, sc_f1), state::UNKNOWN_TRANSPARENT);
        assert_eq!(
            encode_hit_record_bake_flags(0, sc_f1),
            bake::BAKE_FLAG_PROJECTED_SHADOW_CARD
        );

        // Every bit in 0x3DA00 triggers projected shadow-card protection.
        for bit in [0x00200u32, 0x00800, 0x01000, 0x04000, 0x08000, 0x10000, 0x20000] {
            assert_ne!(HIT_RECORD_SHADOW_CARD_FLAGS0_MASK & bit, 0);
            let f = HitRecordFlags::new(bit, 0);
            assert!(is_projected_shadow_card(f), "bit {bit:#x} must trigger shadow-card guard");
            assert_eq!(classify_hit_record(f), OmmHitRecordPolicy::ProjectedShadowCard);
            assert_eq!(guarded_bake_state(state::OPAQUE, f), state::UNKNOWN_TRANSPARENT);
        }

        // Guarded HLSL variants carry `apply_hit_record_guard` and preserve shipped source hash.
        let guarded_hlsl = emit_bake_hlsl_with_hit_guards(None);
        assert!(guarded_hlsl.contains("apply_hit_record_guard"));
        assert!(guarded_hlsl.contains("(flags & 6u) != 0u"));
        let tier0_hlsl = tier0::emit_tier0_analyze_hlsl(None);
        assert!(tier0_hlsl.contains("WaveActiveSum"));
        assert!(tier0_hlsl.contains("WaveIsFirstLane"));
        assert!(tier0_hlsl.contains("InterlockedAdd"));
        assert!(tier0_hlsl.contains("(Flags & 6u) != 0u"));

        // Side-table registration & OR-merge keeps guards active conservatively.
        let dest = 0xCAFE_0001_0000u64;
        let vva = 0xCAFE_0002_0000u64;
        register_hit_record_flags_for_geom(dest, 1, HitRecordFlags::new(3, 0));
        register_hit_record_flags_for_vertex(vva, HitRecordFlags::new(0, 0x20));
        let merged = hit_record_flags_for(dest, 1, vva);
        assert_eq!(classify_hit_record(merged), OmmHitRecordPolicy::ProjectedShadowCard);
        clear_hit_record_flags_for_blas(dest);
        let mut vguard = HIT_RECORD_BY_VERTEX.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = vguard.as_mut() {
            m.remove(&vva);
        }
    }

    #[test]
    fn tier0_opaque_promotion_helps_dxr11_ampere_while_hw_omm_stays_ada_plus() {
        let rtx3080ti = Some((0x10de, 0x2208));
        let rtx4090 = Some((0x10de, 0x2684));
        let dxr11 = Some(D3D12_RAYTRACING_TIER_1_1.0);
        let dxr12 = Some(d3d12::RAYTRACING_TIER_1_2);

        // Hardware OMM stays strictly DXR 1.2 + Ada+ (>= 0x2600), and 0x80 pre-SM6.9 flag intact.
        assert!(!on_by_default(0x10de, 0x2208));
        assert!(!device_ok_for(dxr11, rtx3080ti, OmmMode::Bake, false));
        assert!(!device_ok_for(dxr12, rtx3080ti, OmmMode::Bake, false));
        assert!(device_ok_for(dxr12, rtx4090, OmmMode::Bake, false));
        assert_eq!(d3d12::PIPELINE_FLAG_RAYQUERY_ALLOW_OMM_PRE_SM69, 0x80);

        // Tier-0 100%-opaque -> FLAG_OPAQUE promotion is enabled on DXR 1.1 AND RTX 3080 Ti!
        assert!(tier0_allowed_for(dxr11, OmmMode::Bake, true));
        assert!(tier0_allowed_for(dxr12, OmmMode::Bake, true));
        assert!(!tier0_allowed_for(Some(D3D12_RAYTRACING_TIER_1_0.0), OmmMode::Bake, true));
        assert!(!tier0_allowed_for(dxr12, OmmMode::Off, true));
        assert!(!tier0_allowed_for(dxr12, OmmMode::Bake, false));

        // 100% opaque + unguarded -> promote to FLAG_OPAQUE with 0 B OMM VRAM.
        let mut desc = D3D12_RAYTRACING_GEOMETRY_DESC {
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_NONE,
            ..Default::default()
        };
        let all_opaque = tier0::stats_from_triangle_states(
            &[&[state::OPAQUE, state::OPAQUE], &[state::OPAQUE]],
            HitRecordFlags::default(),
        );
        assert!(all_opaque.is_all_opaque());
        let (outcome, vram) = tier0::apply_promotion(
            &mut desc,
            all_opaque,
            HitRecordFlags::default(),
            tier0_allowed_for(dxr11, OmmMode::Bake, true),
        );
        assert_eq!(outcome, tier0::Tier0Outcome::PromoteFlagOpaque);
        assert_eq!(vram, 0);
        assert_ne!(desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Mixed / unknown / empty geometries must NOT promote.
        let mixed = tier0::stats_from_special_indices(
            &[special::FULLY_OPAQUE, special::FULLY_TRANSPARENT],
            HitRecordFlags::default(),
        );
        let mut mixed_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        assert_eq!(
            tier0::apply_promotion(&mut mixed_desc, mixed, HitRecordFlags::default(), true),
            (tier0::Tier0Outcome::KeepNonOpaque, 0)
        );
        assert_eq!(mixed_desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Class-3 transparent guard blocks promotion even when samples look opaque.
        let class3 = HitRecordFlags::new(3, 0);
        let class3_stats = tier0::stats_from_triangle_states(&[&[state::OPAQUE]], class3);
        assert!(!class3_stats.is_all_opaque());
        let mut c3_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        assert_eq!(
            tier0::apply_promotion(&mut c3_desc, all_opaque, class3, true),
            (tier0::Tier0Outcome::SkipClass3Transparent, 0)
        );
        assert_eq!(c3_desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Projected shadow-card guard blocks promotion even when samples look opaque.
        let shadow_card = HitRecordFlags::new(0x00200, 0);
        let mut sc_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        assert_eq!(
            tier0::apply_promotion(&mut sc_desc, all_opaque, shadow_card, true),
            (tier0::Tier0Outcome::SkipShadowCard, 0)
        );
        assert_eq!(sc_desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);
    }

    #[test]
    fn tier0_derive_hit_record_blocks_dynamic_and_cutout_without_overwriting_shadow_cards() {
        let normal = HitRecordFlags::default();
        assert_eq!(classify_hit_record(derive_hit_record_flags(normal, false, false)), OmmHitRecordPolicy::Allow);

        // Dynamic/updatable BLASes must never be falsely promoted opaque.
        let dyn_flags = derive_hit_record_flags(normal, true, false);
        assert_eq!(classify_hit_record(dyn_flags), OmmHitRecordPolicy::ForceUnknownTransparent);
        let mut dyn_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        let all_opaque = tier0::stats_from_special_indices(&[special::FULLY_OPAQUE], normal);
        assert_eq!(
            tier0::apply_promotion(&mut dyn_desc, all_opaque, dyn_flags, true),
            (tier0::Tier0Outcome::SkipClass3Transparent, 0)
        );
        assert_eq!(dyn_desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Cutout / non-opaque geometry forced non-opaque stays non-opaque.
        let cutout_flags = derive_hit_record_flags(normal, false, true);
        assert_eq!(classify_hit_record(cutout_flags), OmmHitRecordPolicy::ForceUnknownTransparent);
        let mut cutout_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        let stats = tier0::stats_from_special_indices(&[special::FULLY_OPAQUE], cutout_flags);
        assert!(!stats.is_all_opaque());
        assert_eq!(
            tier0::apply_promotion(&mut cutout_desc, stats, cutout_flags, true),
            (tier0::Tier0Outcome::SkipClass3Transparent, 0)
        );
        assert_eq!(cutout_desc.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Empty or mixed special indices keep geometry non-opaque and bump counters.
        let (c0, p0, k0, g0) = tier0_counts();
        let mut empty_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        let empty_stats = tier0::stats_from_special_indices(&[], normal);
        assert_eq!(
            tier0::apply_promotion(&mut empty_desc, empty_stats, normal, true),
            (tier0::Tier0Outcome::KeepNonOpaque, 0)
        );
        let mut ok_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        assert_eq!(
            tier0::apply_promotion(&mut ok_desc, all_opaque, normal, true),
            (tier0::Tier0Outcome::PromoteFlagOpaque, 0)
        );
        let mut blk_desc = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        assert_eq!(
            tier0::apply_promotion(&mut blk_desc, all_opaque, dyn_flags, true),
            (tier0::Tier0Outcome::SkipClass3Transparent, 0)
        );
        let (c1, p1, k1, g1) = tier0_counts();
        assert!(c1 >= c0 + 3 && p1 >= p0 + 1 && k1 >= k0 + 1 && g1 >= g0 + 1);

        // Existing projected shadow-card flags are never clobbered to class-3.
        let sc = HitRecordFlags::new(0x00200, 0x20);
        let derived_sc = derive_hit_record_flags(sc, true, true);
        assert_eq!(derived_sc, sc);
        assert_eq!(classify_hit_record(derived_sc), OmmHitRecordPolicy::ProjectedShadowCard);

        // Leaf histogram counters accumulate cleanly and surface in `summary()`.
        let d0 = tier0_leaf_diag();
        record_tier0_leaf_diag(Tier0LeafDiag {
            leaves_scanned: 5,
            bit_hist: [2, 1, 0, 3, 0, 0, 0, 1],
            zero_geoms: 1,
            all_opaque_geoms: 2,
            all_non_opaque_geoms: 3,
            mixed_geoms: 4,
            oob_gi: 1,
        });
        let d1 = tier0_leaf_diag();
        assert!(d1.leaves_scanned >= d0.leaves_scanned + 5);
        assert!(d1.bit_hist[0] >= d0.bit_hist[0] + 2);
        assert!(d1.bit_hist[3] >= d0.bit_hist[3] + 3);
        assert!(d1.bit_hist[7] >= d0.bit_hist[7] + 1);
        assert!(d1.zero_geoms >= d0.zero_geoms + 1);
        assert!(d1.all_opaque_geoms >= d0.all_opaque_geoms + 2);
        assert!(d1.all_non_opaque_geoms >= d0.all_non_opaque_geoms + 3);
        assert!(d1.mixed_geoms >= d0.mixed_geoms + 4);
        let b0 = per_tri_omm_built();
        note_per_tri_omm_built_for_test(2);
        let b1 = per_tri_omm_built();
        assert_eq!(b1, b0 + 2);
        let line = summary();
        assert!(line.contains(&format!("mixed_geoms={}", d1.mixed_geoms)));
        assert!(line.contains(&format!("per_tri_omm_built={b1}")));
        assert!(d1.oob_gi >= d0.oob_gi + 1);
        let s = summary();
        assert!(s.contains("tier0_geom_promoted="));
        assert!(s.contains("tier0_leaf_scanned="));
        assert!(s.contains("tier0_leaf_bits="));
        assert!(s.contains("tier0_leaf_geoms="));
        assert!(s.contains("tier0_hit_records_synced="));
        assert!(s.contains("tier0_non_opaque_kept="));
    }

    #[test]
    fn fn2_gfx5_hit_record_extraction_opaque_vs_alpha_test_vs_double_sided() {
        let base = HitRecordFlags::default();

        // Already-opaque geometry keeps existing flags untouched.
        let op_meta = GeomOpacityMeta {
            guest_geom_flags: 0x1,
            is_opaque: true,
            no_duplicate_anyhit: false,
            is_dynamic_or_updatable: false,
            leaves_all_opaque: None,
        };
        assert_eq!(derive_hit_record_flags_for_geom(base, op_meta), base);
        assert_eq!(derive_tier0_flags_for_geom(base, op_meta), base);

        // Non-opaque static geometry with 100%-opaque leaves stays Allow for Tier-0 promotion.
        let leaf_op = GeomOpacityMeta {
            guest_geom_flags: 0x0,
            is_opaque: false,
            no_duplicate_anyhit: false,
            is_dynamic_or_updatable: false,
            leaves_all_opaque: Some(true),
        };
        let t_leaf = derive_hit_record_flags_for_geom(base, leaf_op);
        let t0_leaf = derive_tier0_flags_for_geom(t_leaf, leaf_op);
        assert_eq!(classify_hit_record(t0_leaf), OmmHitRecordPolicy::Allow);
        let mut d_ok = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        let all_op = tier0::stats_from_special_indices(&[special::FULLY_OPAQUE], t0_leaf);
        assert_eq!(
            tier0::apply_promotion(&mut d_ok, all_op, t0_leaf, true),
            (tier0::Tier0Outcome::PromoteFlagOpaque, 0)
        );
        assert_ne!(d_ok.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Double-sided / alpha-test (`NO_DUPLICATE_ANYHIT_INVOCATION`, bit 1):
        // table flags remain Allow (so Ada+ 4-state OMM still bakes cutout foliage),
        // while Tier-0 flags block FLAG_OPAQUE promotion!
        let ds_meta = GeomOpacityMeta {
            guest_geom_flags: 0x2,
            is_opaque: false,
            no_duplicate_anyhit: true,
            is_dynamic_or_updatable: false,
            leaves_all_opaque: Some(true),
        };
        let ds_table = derive_hit_record_flags_for_geom(base, ds_meta);
        assert_eq!(classify_hit_record(ds_table), OmmHitRecordPolicy::Allow);
        let ds_tier0 = derive_tier0_flags_for_geom(ds_table, ds_meta);
        assert_eq!(classify_hit_record(ds_tier0), OmmHitRecordPolicy::ForceUnknownTransparent);
        let mut d_ds = D3D12_RAYTRACING_GEOMETRY_DESC::default();
        let ds_stats = tier0::stats_from_special_indices(&[special::FULLY_OPAQUE], ds_tier0);
        assert_eq!(
            tier0::apply_promotion(&mut d_ds, ds_stats, ds_tier0, true),
            (tier0::Tier0Outcome::SkipClass3Transparent, 0)
        );
        assert_eq!(d_ds.Flags.0 & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0, 0);

        // Alpha-test non-opaque leaves block Tier-0 without poisoning Ada+ OMM table flags.
        let alpha_meta = GeomOpacityMeta {
            guest_geom_flags: 0x0,
            is_opaque: false,
            no_duplicate_anyhit: false,
            is_dynamic_or_updatable: false,
            leaves_all_opaque: Some(false),
        };
        let alpha_table = derive_hit_record_flags_for_geom(base, alpha_meta);
        assert_eq!(classify_hit_record(alpha_table), OmmHitRecordPolicy::Allow);
        let alpha_tier0 = derive_tier0_flags_for_geom(alpha_table, alpha_meta);
        assert_eq!(classify_hit_record(alpha_tier0), OmmHitRecordPolicy::ForceUnknownTransparent);

        // Projected shadow card is preserved even under dynamic + double-sided metadata.
        let sc = HitRecordFlags::new(0x00200, 0x20);
        let sc_dyn = GeomOpacityMeta {
            guest_geom_flags: 0x2,
            is_opaque: false,
            no_duplicate_anyhit: true,
            is_dynamic_or_updatable: true,
            leaves_all_opaque: Some(false),
        };
        let sc_out = derive_tier0_flags_for_geom(derive_hit_record_flags_for_geom(sc, sc_dyn), sc_dyn);
        assert_eq!(sc_out, sc);
        assert_eq!(classify_hit_record(sc_out), OmmHitRecordPolicy::ProjectedShadowCard);

        // `sync_hit_record_flags` + `note_hit_record_synced` advance Stage 0 counters and lock-free clear.
        let (p0, s0, k0) = tier0_stage0_counts();
        let dest = 0xDEAD_BEEF_1234_0000u64;
        let synced = sync_hit_record_flags(dest, 0, 0, HitRecordFlags::new(HIT_RECORD_CLASS_TRANSPARENT, 0));
        assert_eq!(classify_hit_record(synced), OmmHitRecordPolicy::ForceUnknownTransparent);
        note_hit_record_synced();
        clear_hit_record_flags_for_blas(dest);
        let (p1, s1, k1) = tier0_stage0_counts();
        assert!(p1 >= p0);
        assert!(s1 >= s0 + 2);
        assert!(k1 >= k0);
    }

    #[test]
    fn ns3_4_2_four_state_omm_bake_hlsl_zero_isfinite_and_tier_matrix() {
        // Default OMM format is 4-state (`OC1_4_STATE`, 2 bits/micro-tri) with zero `isfinite()` in bake HLSL.
        assert_eq!(bake::parse_omm_format(None), Format::FourState);
        assert_eq!(omm_format_name(), "4-state");
        assert!(summary().contains("omm_format="));
        let hlsl = bake::emit_bake_hlsl_with_hit_guards(None);
        assert!(!hlsl.contains("isfinite("), "OMM bake HLSL must never emit SM6 isfinite()");

        let dxr12 = Some(d3d12::RAYTRACING_TIER_1_2);
        let dxr11 = Some(D3D12_RAYTRACING_TIER_1_1.0);
        // Ada (RTX 4090 `0x2684`), Blackwell (`0x2b85` RTX 5090, `0x2d04` RTX 5060 Ti, `0x2d59` Laptop RTX 5060),
        // and AMD RDNA 4 (`0x1002:0x7550`) all enable 4-state OMM by default at DXR 1.2.
        for card in [
            (0x10de, 0x2684),
            (0x10de, 0x2b85),
            (0x10de, 0x2d04),
            (0x10de, 0x2d59),
            (0x1002, 0x7550),
        ] {
            assert!(device_ok_for(dxr12, Some(card), OmmMode::Bake, false), "card {card:04x?} must enable 4-state OMM");
            assert!(!device_ok_for(dxr11, Some(card), OmmMode::Bake, false), "tier 1.1 must never enable 4-state OMM");
        }
        // Ampere (RTX 3090 `0x2204`) stays OFF by default (no HW OMM) unless explicitly opted in.
        assert!(!device_ok_for(dxr12, Some((0x10de, 0x2204)), OmmMode::Bake, false));
        assert!(device_ok_for(dxr12, Some((0x10de, 0x2204)), OmmMode::Bake, true));
    }

    #[test]
    fn ns3_4_2_match_stage0_counters_distinguish_hit_no_source_span_uv_and_guards() {
        let base_va = 0x7777_0000_0000u64;
        let uv_va = 0x8888_0000_0000u64;
        let (c0, _h0, ns0, _su0, g0, f0, e0) = match_stage0_counts();
        assert!(matches!(source_for_vertex_checked(base_va + 0x1000, 0, 12), MatchResult::MissNoSource));
        note_match_guard();
        note_match_fit();
        note_rehydrate_enrolled();
        let (c1, h1, ns1, su1, g1, f1, e1) = match_stage0_counts();
        assert!(c1 >= c0 + 1);
        assert!(ns1 >= ns0 + 1);
        assert!(g1 >= g0 + 1);
        assert!(f1 >= f0 + 1);
        assert!(e1 >= e0 + 1);
        let text = summary();
        for key in [
            "omm_match_checked=",
            "omm_match_hit=",
            "omm_match_miss_no_source=",
            "omm_match_miss_span_uv=",
            "omm_match_miss_guard=",
            "omm_match_miss_fit=",
            "omm_rehydrate_enrolled=",
        ] {
            assert!(text.contains(key), "missing {key} in summary: {text}");
        }
        let Some(host) = crate::host::host() else { return };
        let Some(srv_heap) = heap(&host.device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) else { return };
        // SAFETY: live heap.
        let alpha_srv = unsafe { srv_heap.GetGPUDescriptorHandleForHeapStart() };
        let src = AlphaSource {
            uv_gpu_va: uv_va,
            uv_buf_bytes: 8, // single 8-byte UV entry -> sub-slice delta > 0 overflows remaining
            uv_stride: 8,
            uv_offset: 0,
            uv_format: bake::UvFormat::F32x2 as u32,
            srv_heap,
            alpha_srv,
            cutoff: 0.5,
            alpha_channel: 3,
            flags: 0,
            level: 2,
            format: Format::FourState,
            generation: 1,
            source_kind: SourceKind::Bindless,
            sampler_clamp: false,
            uv_refresh: None,
            keep: Vec::new(),
            alpha_host_tex: None,
            alpha_most_detailed_mip: 0,
            alpha_component_mapping: 0,
        };
        assert!(register_vertex_span(base_va, 12 * 16, 12, src));
        assert!(matches!(source_for_vertex_checked(base_va, 0, 12), MatchResult::Hit(_)));
        assert!(matches!(source_for_vertex_checked(base_va + 12 * 4, 0, 12), MatchResult::MissSpanUv));
        let (c2, h2, _, su2, _, _, _) = match_stage0_counts();
        assert!(c2 >= c1 + 2);
        assert!(h2 >= h1 + 1);
        assert!(su2 >= su1 + 1);
    }

    fn make_hitrec_bytes(
        flags0: u32,
        flags1: u32,
        mesh_slot: u32,
        uv_slot: u32,
        tex_slot: u32,
        uv_fit: [f32; 4],
        threshold: f32,
    ) -> [u8; HIT_RECORD_BYTES] {
        let mut buf = [0u8; HIT_RECORD_BYTES];
        buf[0..4].copy_from_slice(&flags0.to_le_bytes());
        buf[4..8].copy_from_slice(&flags1.to_le_bytes());
        buf[12..16].copy_from_slice(&mesh_slot.to_le_bytes());
        buf[16..20].copy_from_slice(&uv_slot.to_le_bytes());
        buf[52..56].copy_from_slice(&tex_slot.to_le_bytes());
        for (i, &f) in uv_fit.iter().enumerate() {
            let off = 68 + i * 4;
            buf[off..off + 4].copy_from_slice(&f.to_le_bytes());
        }
        buf[84..88].copy_from_slice(&threshold.to_le_bytes());
        buf
    }

    fn make_uv_header_bytes(fmt: u32, stride: u32, ubase: u32, snorm_scale: f32) -> [u8; 128] {
        let mut buf = [0u8; 128];
        // Matches `rayquery.rs:2193-2201`: fmt = w & 15, stride = (w >> 3) & 60, ubase = (w >> 7) & 0x01FFFFFC.
        let word = (fmt & 15) | ((stride & 60) << 3) | ((ubase & 0x01FF_FFFC) << 7);
        buf[12..16].copy_from_slice(&word.to_le_bytes());
        buf[124..128].copy_from_slice(&snorm_scale.to_le_bytes());
        buf
    }

    #[test]
    fn ns3_4_2_hitrec_parse_synthetic_formats_flags_and_bounds_safety() {
        // 1. Short slices fail closed (zero panic).
        for len in [0usize, 4, 52, 84, 115] {
            assert_eq!(parse_hit_record(&vec![0u8; len]), None, "len={len} must fail");
        }

        // 2. Normal f32x2 / snorm16 cutout record with high bits on slot words masked to 27 bits.
        let raw = make_hitrec_bytes(
            0x0100, // two-sided bit (allowed)
            HIT_RECORD_FLAG1_SWAP_CORNERS,
            0x8000_1234,
            0xF000_5678,
            0xA000_9ABC,
            [1.0, 1.0, 0.0, 0.0],
            0.5,
        );
        let rec = parse_hit_record(&raw).expect("valid 116-byte record");
        assert_eq!(rec.flags0, 0x0100);
        assert_eq!(rec.flags1, 0x40);
        assert_eq!(rec.mesh_slot, 0x1234);
        assert_eq!(rec.uv_slot, 0x5678);
        assert_eq!(rec.tex_slot, 0x9ABC);
        assert!(rec.swap_corners());
        assert!(!rec.is_class3());
        assert!(!rec.is_rejected_flags());
        assert_eq!(rec.fixed_mip(), 0);
        assert!(rec.has_positive_threshold());
        assert!(rec.has_unit_interval_threshold());
        assert!(rec.is_identity_uv_fit());
        assert_eq!(classify_hit_record(rec.flags()), OmmHitRecordPolicy::Allow);

        // 3. Class-3 record (`flags0 & 7 == 3`): fixed mip 3, kept ForceUnknownTransparent under PEG-5.
        let c3_raw = make_hitrec_bytes(3, 0, 1, 2, 3, [1.0, 1.0, 0.0, 0.0], 0.33);
        let c3 = parse_hit_record(&c3_raw).unwrap();
        assert!(c3.is_class3());
        assert!(!c3.is_rejected_flags());
        assert_eq!(c3.fixed_mip(), 3);
        assert_eq!(classify_hit_record(c3.flags()), OmmHitRecordPolicy::ForceUnknownTransparent);

        // 4. Reject mask `0x3DA00 | 0x200` and `flags1 & 0x20` always reject.
        for bit in [0x00200u32, 0x00800, 0x01000, 0x04000, 0x08000, 0x10000, 0x20000] {
            let b = make_hitrec_bytes(bit | 3, 0, 1, 2, 3, [1.0, 1.0, 0.0, 0.0], 0.5);
            let r = parse_hit_record(&b).unwrap();
            assert!(r.is_rejected_flags(), "flags0 bit {bit:#x} must reject");
            assert_eq!(r.fixed_mip(), 3);
            assert_eq!(classify_hit_record(r.flags()), OmmHitRecordPolicy::ProjectedShadowCard);
        }
        let f1_rej = parse_hit_record(&make_hitrec_bytes(
            3,
            HIT_RECORD_FLAG1_SHADOW_CARD,
            1,
            2,
            3,
            [1.0, 1.0, 0.0, 0.0],
            0.5,
        ))
        .unwrap();
        assert!(f1_rej.is_rejected_flags());
        assert_eq!(f1_rej.fixed_mip(), 0);

        // 5. Non-identity UV fit rejected from unmodified `SHIPPED_BAKE`.
        for bad_fit in [
            [2.0, 1.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.0],
            [1.0, 1.0, 0.25, 0.0],
            [1.0, 1.0, 0.0, -0.1],
            [f32::NAN, 1.0, 0.0, 0.0],
            [1.0, f32::INFINITY, 0.0, 0.0],
        ] {
            let r = parse_hit_record(&make_hitrec_bytes(0, 0, 1, 2, 3, bad_fit, 0.5)).unwrap();
            assert!(!r.is_identity_uv_fit(), "uv_fit {bad_fit:?} must not be identity");
        }

        // 6. Bitwise IEEE-754 threshold checks (zero `isfinite()`).
        for bad_t in [0.0f32, -0.0, -0.5, 1.0, 1.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let r = parse_hit_record(&make_hitrec_bytes(0, 0, 1, 2, 3, [1.0, 1.0, 0.0, 0.0], bad_t)).unwrap();
            assert!(!r.has_unit_interval_threshold(), "threshold {bad_t:?} must fail (0, 1)");
        }
        for ok_t in [f32::MIN_POSITIVE, 0.001, 0.5, 0.999] {
            let r = parse_hit_record(&make_hitrec_bytes(0, 0, 1, 2, 3, [1.0, 1.0, 0.0, 0.0], ok_t)).unwrap();
            assert!(r.has_positive_threshold());
            assert!(r.has_unit_interval_threshold());
        }

        // 7. Raw UV header parsing: f32x2 (fmt=2), quantised/snorm16 (fmt=1 / fmt=0), scale & bounds.
        let f32_hdr_bytes = make_uv_header_bytes(2, 16, 256, 0.0);
        let f32_hdr = parse_raw_uv_header(&f32_hdr_bytes[..16]).expect("f32x2 needs only 16 bytes");
        assert_eq!(f32_hdr.fmt, 2);
        assert_eq!(f32_hdr.uv_format, bake::UvFormat::F32x2);
        assert_eq!(f32_hdr.elem_bytes, 8);
        assert_eq!(f32_hdr.stride, 16);
        assert_eq!(f32_hdr.ubase, 256);
        assert!(f32_hdr.has_unit_snorm_scale());
        assert_eq!(f32_hdr.required_data_bytes(4), Some(3 * 16 + 8));

        let snorm_unit_bytes = make_uv_header_bytes(1, 8, 128, 1.0);
        assert_eq!(parse_raw_uv_header(&snorm_unit_bytes[..127]), None, "snorm16 needs 128 bytes");
        let snorm_unit = parse_raw_uv_header(&snorm_unit_bytes).expect("valid snorm16 unit scale");
        assert_eq!(snorm_unit.uv_format, bake::UvFormat::I16Snorm2);
        assert_eq!(snorm_unit.elem_bytes, 4);
        assert_eq!(snorm_unit.stride, 8);
        assert_eq!(snorm_unit.ubase, 128);
        assert!(snorm_unit.has_unit_snorm_scale());
        assert_eq!(snorm_unit.required_data_bytes(4), Some(3 * 8 + 4));

        // Format 16 (`16 & 15 == 0`) snorm16 with non-unit scale fails `has_unit_snorm_scale()`.
        let snorm_scaled_bytes = make_uv_header_bytes(0, 8, 64, 4.0);
        let snorm_scaled = parse_raw_uv_header(&snorm_scaled_bytes).expect("finite non-unit scale parses");
        assert!(!snorm_scaled.has_unit_snorm_scale());

        // Invalid headers fail closed.
        assert_eq!(parse_raw_uv_header(&[0u8; 15]), None);
        assert_eq!(parse_raw_uv_header(&make_uv_header_bytes(2, 0, 0, 1.0)), None);
        assert_eq!(parse_raw_uv_header(&make_uv_header_bytes(2, 4, 0, 1.0)), None); // stride 4 < f32x2 8
        assert_eq!(parse_raw_uv_header(&make_uv_header_bytes(1, 8, 0, 0.0)), None);
        assert_eq!(parse_raw_uv_header(&make_uv_header_bytes(1, 8, 0, f32::NAN)), None);
        assert_eq!(parse_raw_uv_header(&make_uv_header_bytes(1, 8, 0, f32::INFINITY)), None);
        assert_eq!(f32_hdr.required_data_bytes(0), None);
    }

    #[test]
    fn ns3_4_2_hitrec_table_finder_contrib_conflicts_and_summary_fields() {
        let mk = |kind, slot, off_dwords, stride| larp_shader::UsedResource {
            kind,
            root: larp_shader::RootType::Table,
            table_offset_dwords: off_dwords,
            lower_bound: off_dwords / 8,
            stride,
            dwords: 8,
            user_data: 0,
            slot,
        };
        let lookup = [
            mk(larp_shader::ResourceType::Srv, 2, 16, 68),
            mk(larp_shader::ResourceType::Srv, 3, 24, 116),
        ];
        assert_eq!(find_hit_record_table_entry(&lookup), Some((3, 24)));
        assert_eq!(find_hit_record_table_entry(&lookup[..1]), None);
        assert_eq!(find_hit_record_table_entry(&lookup[1..]), None);
        let non_aligned = [
            mk(larp_shader::ResourceType::Srv, 2, 16, 68),
            mk(larp_shader::ResourceType::Srv, 3, 25, 116),
        ];
        assert_eq!(find_hit_record_table_entry(&non_aligned), Some((3, 25)));
        let uav_only = [
            mk(larp_shader::ResourceType::Srv, 2, 16, 68),
            mk(larp_shader::ResourceType::Uav, 3, 24, 116),
        ];
        assert_eq!(find_hit_record_table_entry(&uav_only), None);

        // Contrib tracking: duplicate identical contrib stays valid; conflicting contrib poisons to AMBIGUOUS.
        let mut reg = HitRecRegistry::new();
        assert_eq!(record_blas_contrib_into(&mut reg, &[(0, 5), (0x1000, 0x1_0007)]), 1);
        assert_eq!(reg.contrib_by_blas.get(&0x1000), Some(&7)); // masked to 14 bits
        assert_eq!(record_blas_contrib_into(&mut reg, &[(0x1000, 7)]), 0);
        assert_eq!(reg.contrib_by_blas.get(&0x1000), Some(&7));
        assert_eq!(record_blas_contrib_into(&mut reg, &[(0x1000, 9)]), 0);
        assert_eq!(reg.contrib_by_blas.get(&0x1000), Some(&AMBIGUOUS_CONTRIB));

        let text = summary();
        for key in [
            "omm_hitrec_table_captured=",
            "omm_hitrec_resolved=",
            "omm_hitrec_rejected_flags=",
            "rej_flags0=",
            "rej_flags1=",
            "rej_thresh=",
            "rej_classify=",
            "omm_hitrec_missing_view=",
            "omm_hitrec_needs_uv_xform=",
            "omm_linked=",
        ] {
            assert!(text.contains(key), "missing {key} in summary: {text}");
        }
    }

    #[test]
    fn ns3_4_2_hitrec_reject_split_counters_and_guard_reasons() {
        let mk = |flags0, flags1, thresh| {
            parse_hit_record(&make_hitrec_bytes(
                flags0,
                flags1,
                1,
                2,
                3,
                [1.0, 1.0, 0.0, 0.0],
                thresh,
            ))
            .unwrap()
        };

        assert_eq!(classify_hitrec_reject(&mk(0, 0, 0.5)), None);
        assert_eq!(classify_hitrec_reject(&mk(0x0200, HIT_RECORD_FLAG1_SHADOW_CARD, 0.0)), Some(HitRecRejectReason::Flags0));
        assert_eq!(classify_hitrec_reject(&mk(0x3C000, 0, 0.5)), Some(HitRecRejectReason::Flags0));
        assert_eq!(classify_hitrec_reject(&mk(0x0800, 0, 0.5)), Some(HitRecRejectReason::Flags0));
        assert_eq!(classify_hitrec_reject(&mk(3, HIT_RECORD_FLAG1_SHADOW_CARD, 0.0)), Some(HitRecRejectReason::Flags1));
        assert_eq!(classify_hitrec_reject(&mk(3, 0, 1.0)), Some(HitRecRejectReason::Threshold));
        assert_eq!(classify_hitrec_reject(&mk(0, 0, 0.0)), Some(HitRecRejectReason::Threshold));
        assert_eq!(classify_hitrec_reject(&mk(3, 0, 0.5)), Some(HitRecRejectReason::Classify));

        assert_eq!(tier0_guard_reason(HitRecordFlags::new(3, HIT_RECORD_FLAG1_SHADOW_CARD)), "flags1_shadow_card");
        assert_eq!(tier0_guard_reason(HitRecordFlags::new(0x0800 | 3, 0)), "flags0_shadow_card");
        assert_eq!(tier0_guard_reason(HitRecordFlags::new(3, 0)), "class3_transparent");
        assert_eq!(tier0_guard_reason(HitRecordFlags::new(0, 0)), "allow");

        let before_total = hitrec_stage0_counts().2;
        let (before_f0, before_f1, before_t, before_c) = hitrec_reject_split_counts();

        let cases = [
            (mk(0x0200, 0, 0.5), 1usize),
            (mk(0, HIT_RECORD_FLAG1_SHADOW_CARD, 0.5), 2),
            (mk(0, 0, 1.0), 3),
            (mk(3, 0, 0.5), 4),
        ];
        for (rec, count) in cases {
            let reason = classify_hitrec_reject(&rec).expect("case must reject");
            for _ in 0..count {
                record_hitrec_reject(reason);
            }
        }

        let after_total = hitrec_stage0_counts().2;
        let (after_f0, after_f1, after_t, after_c) = hitrec_reject_split_counts();
        let d_f0 = after_f0 - before_f0;
        let d_f1 = after_f1 - before_f1;
        let d_t = after_t - before_t;
        let d_c = after_c - before_c;
        let d_total = after_total - before_total;
        assert_eq!((d_f0, d_f1, d_t, d_c), (1, 2, 3, 4));
        assert_eq!(d_f0 + d_f1 + d_t + d_c, d_total);
        assert_eq!(after_f0 + after_f1 + after_t + after_c, after_total);
    }

    #[test]
    fn read_hitrec_cpu_bytes_checked_guards_taken_and_preserves_short_f32x2_header() {
        // Null address and empty buffer fail closed before querying region ownership.
        let mut empty = [];
        let mut buf = [0u8; 128];
        assert_eq!(
            read_hitrec_cpu_bytes_checked(
                0,
                &mut buf,
                |_, _| unreachable!("null addr skips touches_taken"),
                |_, _| unreachable!("null addr skips read_into"),
            ),
            HitRecRead::Unreadable
        );
        assert_eq!(
            read_hitrec_cpu_bytes_checked(
                0x15bc6ff00,
                &mut empty,
                |_, _| unreachable!("empty dst skips touches_taken"),
                |_, _| unreachable!("empty dst skips read_into"),
            ),
            HitRecRead::Unreadable
        );

        // GPU-owned (`Owner::Taken`) overlap refuses `read_into` cleanly (BNT-142).
        let mut seen = None;
        let res = read_hitrec_cpu_bytes_checked(
            0x15bc6ff00,
            &mut buf,
            |at, len| {
                seen = Some((at, len));
                true
            },
            |_, _| unreachable!("must not call host::read_into inside Owner::Taken"),
        );
        assert_eq!(res, HitRecRead::GpuOwned);
        assert_eq!(seen, Some((0x15bc6ff00, 128)));

        // Unreadable non-taken span returns `Unreadable`.
        let res = read_hitrec_cpu_bytes_checked(0x2000_0000, &mut buf[..16], |_, _| false, |_, _| false);
        assert_eq!(res, HitRecRead::Unreadable);

        // Short 16-byte `fmt == 2` (`F32x2`) UV header still reads and parses identically.
        let mut src_hdr = [0u8; 16];
        src_hdr[12..16].copy_from_slice(&0x42u32.to_le_bytes()); // fmt=2, stride=8, ubase=0
        let mut dst_hdr = [0u8; 16];
        let res = read_hitrec_cpu_bytes_checked(
            src_hdr.as_ptr() as u64,
            &mut dst_hdr,
            |_, _| false,
            |src, dst| {
                // SAFETY: valid test slice of identical length.
                unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
                true
            },
        );
        assert_eq!(res, HitRecRead::Ok);
        let parsed = parse_raw_uv_header(&dst_hdr).expect("16B F32x2 header parses");
        assert_eq!(parsed.fmt, 2);
        assert_eq!(parsed.uv_format, UvFormat::F32x2);
        assert_eq!(parsed.elem_bytes, 8);
        assert_eq!(parsed.stride, 8);
        assert_eq!(parsed.ubase, 0);
    }
}
