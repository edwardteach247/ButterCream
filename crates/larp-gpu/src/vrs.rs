//! Variable rate shading (D3D12 Tier 1 & Tier 2, with conservative GPU 16x16
//! tile downsampling for NVIDIA Tier 2 VRS — `P13B`, adapted from DILIH `#2120`).
//!
//! The console's `ID3D12GraphicsCommandList5` has `RSSetShadingRate` and
//! `RSSetShadingRateImage` with the same `D3D12_SHADING_RATE` and
//! `D3D12_SHADING_RATE_COMBINER` encodings as PC D3D12, and a screen-space rate
//! image authored for 8x8 pixel tiles:
//! - On AMD (`tile_size == 8`), Tier 2 screen-space rate images bind 1:1 with
//!   zero extra passes (same default-on behavior ButterCream already uses).
//! - On NVIDIA (`tile_size == 16`), a tiny `cs_5_1` pass conservatively
//!   downsamples each `2x2` block of console 8x8 tiles into one 16x16 host tile
//!   (keeping the finest rate per axis so no detail is shaded coarser than the
//!   title asked), gated by `LARP_VRS_DOWNSAMPLE` (default on; `=0` disables
//!   NVIDIA rate-image downsampling without affecting AMD native 8x8).
//! - Setting `LARP_VRS=0` disables VRS forwarding on all GPUs.

use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT};
use windows::core::Interface;

use crate::host::{Host, HostList};
use crate::resource::HostTexture;

/// The console's screen-space shading-rate image tile size, in pixels.
pub(crate) const CONSOLE_TILE_SIZE: u32 = 8;

/// Whether VRS forwarding is enabled (`LARP_VRS`, default on; `0|off|false|no` disables).
fn vrs_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_default_on(std::env::var_os("LARP_VRS").as_deref());
        tracing::info!(on, "vrs: variable rate shading (LARP_VRS)");
        on
    })
}

/// Whether 8x8 -> 16x16/32x32 compute downsampling is enabled on larger-tile
/// GPUs such as NVIDIA (`LARP_VRS_DOWNSAMPLE`, default on; `0|off|false|no` disables).
pub(crate) fn downsample_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_default_on(std::env::var_os("LARP_VRS_DOWNSAMPLE").as_deref());
        tracing::info!(on, "vrs: 8x8->host-tile downsample (LARP_VRS_DOWNSAMPLE)");
        on
    })
}

fn parse_default_on(value: Option<&std::ffi::OsStr>) -> bool {
    !value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| {
            v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("no")
        })
}

/// Valid `D3D12_SHADING_RATE` bit patterns: `(log2(x) << 2) | log2(y)`.
pub(crate) const SHADING_RATE_1X1: u32 = 0x0;
pub(crate) const SHADING_RATE_1X2: u32 = 0x1;
pub(crate) const SHADING_RATE_2X1: u32 = 0x4;
pub(crate) const SHADING_RATE_2X2: u32 = 0x5;
pub(crate) const SHADING_RATE_2X4: u32 = 0x6;
pub(crate) const SHADING_RATE_4X2: u32 = 0x9;
pub(crate) const SHADING_RATE_4X4: u32 = 0xA;

/// Host device VRS capabilities queried from `Host::vrs_caps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VrsCaps {
    /// `D3D12_VARIABLE_SHADING_RATE_TIER` raw value (0 = unsupported, 1 = Tier 1, 2 = Tier 2).
    pub(crate) tier: u32,
    /// `ShadingRateImageTileSize` in pixels (8 on AMD, 16 on NVIDIA, 0 if unsupported).
    pub(crate) tile_size: u32,
    /// `AdditionalShadingRatesSupported` (enables 2x4, 4x2, 4x4).
    pub(crate) additional_rates: bool,
}

impl VrsCaps {
    pub(crate) fn from_host(host: &Host) -> Self {
        let (tier, tile_size, additional_rates) = host.vrs_caps();
        Self { tier: tier.0 as u32, tile_size, additional_rates }
    }

    #[inline]
    pub(crate) const fn tier1(self) -> bool {
        self.tier >= D3D12_VARIABLE_SHADING_RATE_TIER_1.0 as u32
    }

    #[inline]
    pub(crate) const fn tier2(self) -> bool {
        self.tier >= D3D12_VARIABLE_SHADING_RATE_TIER_2.0 as u32
    }

    /// Whether screen-space VRS rate images are active on this host given
    /// `downsample_on`: direct 1:1 for 8x8 tiles (AMD), or downsampled for
    /// power-of-two multiples of 8x8 (NVIDIA 16x16) when `downsample_on`.
    #[inline]
    pub(crate) const fn screen_space_active(self, downsample_on: bool) -> bool {
        if !self.tier2() {
            return false;
        }
        if self.tile_size == CONSOLE_TILE_SIZE {
            return true;
        }
        downsample_on
            && self.tile_size > CONSOLE_TILE_SIZE
            && self.tile_size.is_multiple_of(CONSOLE_TILE_SIZE)
    }
}

/// Whether screen-space VRS rate images are currently active on this host.
pub(crate) fn image_active() -> bool {
    vrs_enabled()
        && crate::host::host()
            .is_some_and(|h| VrsCaps::from_host(h).screen_space_active(downsample_enabled()))
}

/// Decodes a console/D3D12 shading rate enum value, clamping 4x axes down to 2x
/// when `additional_rates` is false, and falling back to 1x1 on unknown encodings.
pub(crate) const fn decode_shading_rate(raw: u32, additional_rates: bool) -> D3D12_SHADING_RATE {
    match raw {
        SHADING_RATE_1X1 => D3D12_SHADING_RATE_1X1,
        SHADING_RATE_1X2 => D3D12_SHADING_RATE_1X2,
        SHADING_RATE_2X1 => D3D12_SHADING_RATE_2X1,
        SHADING_RATE_2X2 => D3D12_SHADING_RATE_2X2,
        SHADING_RATE_2X4 => {
            if additional_rates {
                D3D12_SHADING_RATE_2X4
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        SHADING_RATE_4X2 => {
            if additional_rates {
                D3D12_SHADING_RATE_4X2
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        SHADING_RATE_4X4 => {
            if additional_rates {
                D3D12_SHADING_RATE_4X4
            } else {
                D3D12_SHADING_RATE_2X2
            }
        }
        _ => D3D12_SHADING_RATE_1X1,
    }
}

/// Decodes a single `D3D12_SHADING_RATE_COMBINER` enum value, defaulting unknown
/// values safely to `D3D12_SHADING_RATE_COMBINER_PASSTHROUGH`.
pub(crate) const fn decode_combiner(raw: u32) -> D3D12_SHADING_RATE_COMBINER {
    match raw {
        0 => D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
        1 => D3D12_SHADING_RATE_COMBINER_OVERRIDE,
        2 => D3D12_SHADING_RATE_COMBINER_MIN,
        3 => D3D12_SHADING_RATE_COMBINER_MAX,
        4 => D3D12_SHADING_RATE_COMBINER_SUM,
        _ => D3D12_SHADING_RATE_COMBINER_PASSTHROUGH,
    }
}

/// Decodes the optional 2-element combiner array for `RSSetShadingRate`.
/// Combiner 1 (screen-space rate image) is forced to `PASSTHROUGH` whenever
/// screen-space rate images are not active on this host.
pub(crate) fn decode_combiners(
    raw: Option<[u32; 2]>,
    caps: VrsCaps,
    downsample_on: bool,
) -> Option<[D3D12_SHADING_RATE_COMBINER; 2]> {
    if !caps.tier2() {
        return None;
    }
    let screen_ok = caps.screen_space_active(downsample_on);
    raw.map(|[c0, c1]| {
        [
            decode_combiner(c0),
            if screen_ok {
                decode_combiner(c1)
            } else {
                D3D12_SHADING_RATE_COMBINER_PASSTHROUGH
            },
        ]
    })
}

/// Validates that a host texture satisfies the D3D12 Tier 2 screen-space shading-rate
/// image contract (`2D`, `R8_UINT`, 1 mip, 1 slice, 1 sample, unknown layout, no
/// RT/DS/simultaneous/cross-adapter flags).
#[cfg(test)]
pub(crate) fn validate_rate_image_desc(
    desc: &D3D12_RESOURCE_DESC,
) -> Result<(u32, u32), &'static str> {
    validate_rate_image_desc_for(desc, false)
}

/// As [`validate_rate_image_desc`], additionally accepting `DXGI_FORMAT_R8_TYPELESS`
/// when `allow_typeless` is true (e.g. when the host downsamples via an explicit
/// `R8_UINT` SRV into an `R8_UINT` host shading-rate texture).
pub(crate) fn validate_rate_image_desc_for(
    desc: &D3D12_RESOURCE_DESC,
    allow_typeless: bool,
) -> Result<(u32, u32), &'static str> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
        return Err("shading rate image is not a 2D texture");
    }
    let fmt_ok = desc.Format == DXGI_FORMAT_R8_UINT
        || (allow_typeless && desc.Format == DXGI_FORMAT_R8_TYPELESS);
    if !fmt_ok {
        return Err("shading rate image format is not R8_UINT");
    }
    if desc.MipLevels != 1 {
        return Err("shading rate image must have a single mip level");
    }
    if desc.DepthOrArraySize != 1 {
        return Err("shading rate image must have array size 1");
    }
    if desc.SampleDesc.Count != 1 {
        return Err("shading rate image cannot be multisampled");
    }
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN {
        return Err("shading rate image must use D3D12_TEXTURE_LAYOUT_UNKNOWN");
    }
    if desc.Width == 0 || desc.Height == 0 || desc.Width > u64::from(u32::MAX) {
        return Err("shading rate image has invalid dimensions");
    }
    let forbidden = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0
        | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0
        | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0
        | D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER.0;
    if desc.Flags.0 & forbidden != 0 {
        return Err("shading rate image has forbidden resource flags");
    }
    Ok((desc.Width as u32, desc.Height))
}

/// Whether the downsample pass may read the image through an SRV.
fn shader_readable(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
}

/// Determines the integer downsample factor from console VRS tiles (8x8) to host
/// VRS tiles (e.g. 16x16 -> factor 2). Returns 1 when a direct 1:1 bind is valid.
pub(crate) const fn tile_downsample_factor(
    console_tile: u32,
    host_tile: u32,
    img_w: u32,
    img_h: u32,
    rt_size: Option<(u32, u32)>,
) -> u32 {
    if console_tile == 0 || host_tile == 0 || host_tile <= console_tile {
        return 1;
    }
    if let Some((rt_w, rt_h)) = rt_size
        && rt_w > 0
        && rt_h > 0
    {
        let host_w = rt_w.div_ceil(host_tile);
        let host_h = rt_h.div_ceil(host_tile);
        if img_w <= host_w.saturating_add(1) && img_h <= host_h.saturating_add(1) {
            return 1;
        }
    }
    if host_tile.is_multiple_of(console_tile) {
        host_tile / console_tile
    } else {
        1
    }
}

/// Conservatively combines a block of console `R8_UINT` shading-rate bytes into
/// one host tile byte by selecting the finest (minimum coarse shift) rate along
/// each axis, clamping to supported rates and guaranteeing a valid D3D12 encoding.
#[cfg(test)]
pub(crate) fn conservative_combine_rates(rates: &[u8], additional_rates: bool) -> u8 {
    if rates.is_empty() {
        return SHADING_RATE_1X1 as u8;
    }
    let max_shift: u8 = if additional_rates { 2 } else { 1 };
    let mut min_x = max_shift;
    let mut min_y = max_shift;
    for &raw in rates {
        let decoded = decode_shading_rate(u32::from(raw), additional_rates).0 as u8;
        let sx = (decoded >> 2) & 3;
        let sy = decoded & 3;
        if sx < min_x {
            min_x = sx;
        }
        if sy < min_y {
            min_y = sy;
        }
    }
    if min_x == 2 && min_y == 0 {
        min_x = 1;
    } else if min_y == 2 && min_x == 0 {
        min_y = 1;
    }
    (min_x << 2) | min_y
}

/// Forwards `RSSetShadingRate` onto `list`.
pub(crate) fn set_shading_rate(list: &HostList, base_rate: u32, combiners: Option<[u32; 2]>) {
    if !vrs_enabled() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let caps = VrsCaps::from_host(host);
    if !caps.tier1() {
        return;
    }
    let rate = decode_shading_rate(base_rate, caps.additional_rates);
    let decoded = decode_combiners(combiners, caps, downsample_enabled());
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!(
            "VRS RATE {:#x} combiners {:?}",
            rate.0,
            decoded.map(|[a, b]| [a.0, b.0])
        )
    });
    // SAFETY: `list.list7` inherits `ID3D12GraphicsCommandList5`; `decoded` lives across the call.
    unsafe {
        list.list7.RSSetShadingRate(rate, decoded.as_ref().map(|c| c.as_ptr()));
    }
}

/// Re-binds an already validated (and downsampled, if needed) host shading-rate
/// image onto `list` without re-running the downsample compute pass or switching
/// descriptor heaps (`draw::State::set_again`).
pub(crate) fn rebind_shading_rate_image(list: &HostList, dst: &ID3D12Resource) {
    if !image_active() {
        return;
    }
    crate::host::frame_compiler::mark_pod_fallback_reason(
        list.id(),
        crate::host::frame_compiler::PodFallbackReason::Other,
    );
    list.keep(dst);
    // SAFETY: `dst` is a validated `R8_UINT` host shading-rate image kept alive until list finishes.
    unsafe { list.list7.RSSetShadingRateImage(Some(dst)) };
}

/// Forwards `RSSetShadingRateImage` onto `list`. On 16x16-tile GPUs (NVIDIA),
/// conservatively downsamples the console's 8x8 tile rate image on the GPU when
/// `LARP_VRS_DOWNSAMPLE` is enabled.
///
/// Returns `(downsampled, bound_resource)`: when `downsampled == true`, the
/// caller MUST invalidate its staged descriptor heap, compute root signature,
/// and pipeline state on `list`!
pub(crate) fn set_shading_rate_image(
    list: &HostList,
    image: Option<&Arc<HostTexture>>,
    rt_size: Option<(u32, u32)>,
) -> (bool, bool, Option<ID3D12Resource>) {
    if !vrs_enabled() {
        return (false, false, None);
    }
    let Some(host) = crate::host::host() else {
        return (false, false, None);
    };
    let caps = VrsCaps::from_host(host);
    if !caps.screen_space_active(downsample_enabled()) {
        if image.is_some() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::debug!(
                    tier = caps.tier,
                    tile_size = caps.tile_size,
                    downsample = downsample_enabled(),
                    "vrs: skipping screen-space shading-rate image on this host"
                );
            });
        }
        return (false, false, None);
    }
    let Some(tex) = image else {
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            "VRS IMAGE null".to_owned()
        });
        // SAFETY: clearing the shading-rate image on an open Tier-2 list.
        unsafe { list.list7.RSSetShadingRateImage(None) };
        return (false, false, None);
    };
    // SAFETY: plain query on a live D3D12 resource.
    let desc = unsafe { tex.texture.GetDesc() };
    let allow_typeless =
        caps.tile_size > CONSOLE_TILE_SIZE && caps.tile_size.is_multiple_of(CONSOLE_TILE_SIZE);
    let (img_w, img_h) = match validate_rate_image_desc_for(&desc, allow_typeless) {
        Ok(dims) => dims,
        Err(why) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    width = desc.Width,
                    height = desc.Height,
                    format = desc.Format.0,
                    mips = desc.MipLevels,
                    flags = desc.Flags.0,
                    why,
                    "vrs: ignoring incompatible shading rate image (said once)"
                );
            });
            unsafe { list.list7.RSSetShadingRateImage(None) };
            return (false, false, None);
        }
    };
    let scale = tile_downsample_factor(CONSOLE_TILE_SIZE, caps.tile_size, img_w, img_h, rt_size);
    if scale == 1 {
        if desc.Format != DXGI_FORMAT_R8_UINT {
            unsafe { list.list7.RSSetShadingRateImage(None) };
            return (false, false, None);
        }
        list.keep(&tex.texture);
        crate::host::frame_compiler::mark_pod_fallback_reason(
            list.id(),
            crate::host::frame_compiler::PodFallbackReason::Other,
        );
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            format!("VRS IMAGE {img_w}x{img_h} (direct 1:1)")
        });
        // SAFETY: validated `R8_UINT` 2D shading-rate image kept alive until list finishes.
        unsafe { list.list7.RSSetShadingRateImage(Some(&tex.texture)) };
        return (false, false, Some(tex.texture.clone()));
    }
    if !shader_readable(&desc) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                width = img_w,
                height = img_h,
                "vrs: rate image denies shader reads and cannot be downsampled; unbound (said once)"
            );
        });
        unsafe { list.list7.RSSetShadingRateImage(None) };
        return (false, false, None);
    }

    match downsample_rate_image(
        host,
        list,
        tex,
        img_w,
        img_h,
        scale,
        caps.additional_rates,
    ) {
        Some((ran_dispatch, kept_heaps, dst)) => (ran_dispatch, kept_heaps, Some(dst)),
        None => {
            unsafe { list.list7.RSSetShadingRateImage(None) };
            (false, false, None)
        }
    }
}

// ----- GPU Conservative Tile Downsample (8x8 -> 16x16 / 32x32) -----

const DOWNSAMPLE_HLSL: &str = r#"
Texture2D<uint> Src : register(t0);
RWTexture2D<uint> Dst : register(u0);
cbuffer Params : register(b0) {
    uint SrcW;
    uint SrcH;
    uint DstW;
    uint DstH;
    uint Scale;
    uint MaxShift;
};

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= DstW || tid.y >= DstH) return;
    uint minX = MaxShift;
    uint minY = MaxShift;
    uint baseX = tid.x * Scale;
    uint baseY = tid.y * Scale;
    for (uint dy = 0; dy < Scale; ++dy) {
        uint sy = min(baseY + dy, SrcH - 1);
        for (uint dx = 0; dx < Scale; ++dx) {
            uint sx = min(baseX + dx, SrcW - 1);
            uint raw = Src.Load(int3((int)sx, (int)sy, 0));
            uint rx = (raw >> 2) & 3u;
            uint ry = raw & 3u;
            bool valid = (raw == 0u || raw == 1u || raw == 4u || raw == 5u ||
                          raw == 6u || raw == 9u || raw == 10u);
            if (!valid) { rx = 0u; ry = 0u; }
            rx = min(rx, MaxShift);
            ry = min(ry, MaxShift);
            minX = min(minX, rx);
            minY = min(minY, ry);
        }
    }
    if (minX == 2u && minY == 0u) minX = 1u;
    if (minY == 2u && minX == 0u) minY = 1u;
    Dst[tid.xy] = (minX << 2) | minY;
}
"#;

const DOWNSAMPLE_SLOTS: u32 = 1024;
const DOWNSAMPLE_TARGETS: usize = 16;

struct DownsamplePass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    inc: u32,
    next: std::sync::atomic::AtomicU32,
    targets: Mutex<Vec<DownsampleTarget>>,
}

/// `LARP_VRS_CACHE` (on by default, `=0` disables; Atlas Loom C57): a rate image
/// bound again on the same command list with unchanged `write_epoch` and scale
/// reuses its already-downsampled target in `SHADING_RATE_SOURCE` with zero
/// barriers, descriptor heap switches, or compute dispatches.
pub(crate) fn cache_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_VRS_CACHE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "vrs: per-list rate-image downsample cache (LARP_VRS_CACHE, Atlas Loom C57)"
        );
        on
    })
}

/// `[calls, downsamples, same_list_hits, cross_list_same_frame]`.
static VRS_CACHE_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Periodic 30 s telemetry summary (called from `Meter`).
pub(crate) fn cache_report(frames: f64) {
    if !cache_on() {
        return;
    }
    static SPAN: Mutex<Option<(std::time::Instant, f64)>> = Mutex::new(None);
    let mut span = SPAN.lock().unwrap_or_else(|e| e.into_inner());
    let (since, total) = span.get_or_insert_with(|| (std::time::Instant::now(), 0.0));
    *total += frames;
    if since.elapsed().as_secs() < 30 {
        return;
    }
    let f = total.max(1.0);
    let [calls, made, kept, other_list] =
        VRS_CACHE_STATS.each_ref().map(|v| v.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / f);
    if calls > 0.0 {
        tracing::info!(
            "vrs: LARP_VRS_CACHE per frame over the last 30 s: binds {calls:.1}, downsampled {made:.1}, same-list hits {kept:.1}, cross-list {other_list:.1}"
        );
    }
    *span = None;
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct VrsCacheTag {
    list_id: u64,
    frame: u64,
    epoch: u64,
    scale: u32,
    additional_rates: bool,
}

impl VrsCacheTag {
    #[inline]
    fn same_list_hit(&self, list_id: u64, epoch: u64, scale: u32, additional_rates: bool) -> bool {
        self.list_id != 0
            && self.list_id == list_id
            && self.epoch == epoch
            && self.scale == scale
            && self.additional_rates == additional_rates
    }
}

struct DownsampleTarget {
    source: usize,
    width: u32,
    height: u32,
    texture: ID3D12Resource,
    cache: VrsCacheTag,
}

// SAFETY: D3D12 objects are free-threaded; mutable `targets` is guarded by a `Mutex`.
unsafe impl Send for DownsamplePass {}
// SAFETY: as above.
unsafe impl Sync for DownsamplePass {}

fn downsample_pass(host: &Host) -> Option<&'static DownsamplePass> {
    static PASS: OnceLock<Option<DownsamplePass>> = OnceLock::new();
    PASS.get_or_init(|| make_downsample_pass(&host.device).ok())
        .as_ref()
}

fn compile_downsample_shader() -> windows::core::Result<windows::Win32::Graphics::Direct3D::ID3DBlob> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;

    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: valid UTF-8 HLSL source buffer and entry point strings.
    let compiled = unsafe {
        D3DCompile(
            DOWNSAMPLE_HLSL.as_ptr().cast(),
            DOWNSAMPLE_HLSL.len(),
            None,
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(err) = errors {
            let text = unsafe {
                std::slice::from_raw_parts(err.GetBufferPointer().cast::<u8>(), err.GetBufferSize())
            };
            tracing::warn!(
                "vrs: downsample compute shader failed to compile: {}",
                String::from_utf8_lossy(text)
            );
        }
        return Err(e);
    }
    code.ok_or_else(windows::core::Error::empty)
}

fn make_downsample_pass(device: &ID3D12Device) -> windows::core::Result<DownsamplePass> {
    use windows::Win32::Graphics::Direct3D::ID3DBlob;

    let code = compile_downsample_shader()?;

    let ranges = [
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 0,
        },
        D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
            NumDescriptors: 1,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: 1,
        },
    ];
    let params = [
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 6,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        ..Default::default()
    };
    let mut sig_blob: Option<ID3DBlob> = None;
    let mut sig_err: Option<ID3DBlob> = None;
    // SAFETY: valid root signature descriptor on stack.
    unsafe {
        D3D12SerializeRootSignature(
            &desc,
            D3D_ROOT_SIGNATURE_VERSION_1_0,
            &mut sig_blob,
            Some(&mut sig_err),
        )?;
    }
    let sig_blob = sig_blob.ok_or_else(windows::core::Error::empty)?;
    let root: ID3D12RootSignature = unsafe {
        let bytes = std::slice::from_raw_parts(
            sig_blob.GetBufferPointer().cast::<u8>(),
            sig_blob.GetBufferSize(),
        );
        device.CreateRootSignature(0, bytes)?
    };
    let pso: ID3D12PipelineState = unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?
    };
    let heap: ID3D12DescriptorHeap = unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: DOWNSAMPLE_SLOTS * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?
    };
    let inc =
        unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    Ok(DownsamplePass {
        root,
        pso,
        heap,
        inc,
        next: std::sync::atomic::AtomicU32::new(0),
        targets: Mutex::new(Vec::new()),
    })
}

fn target_texture(
    host: &Host,
    pass: &DownsamplePass,
    source: usize,
    width: u32,
    height: u32,
    tag: VrsCacheTag,
) -> Option<(bool, ID3D12Resource)> {
    let VrsCacheTag { list_id, frame, epoch, scale, additional_rates } = tag;
    let mut targets = pass.targets.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(found) = targets
        .iter_mut()
        .find(|t| t.source == source && t.width == width && t.height == height)
    {
        if cache_on() && found.cache.same_list_hit(list_id, epoch, scale, additional_rates) {
            VRS_CACHE_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some((true, found.texture.clone()));
        }
        if found.cache.frame != 0
            && found.cache.frame == frame
            && found.cache.epoch == epoch
            && found.cache.list_id != list_id
        {
            VRS_CACHE_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        found.cache = tag;
        return Some((false, found.texture.clone()));
    }
    let device10 = host.device10()?;
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8_UINT,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        SamplerFeedbackMipRegion: Default::default(),
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: valid device10 creation in `SHADING_RATE_SOURCE` resting layout.
    let res = unsafe {
        device10.CreateCommittedResource3(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
            None,
            None,
            None,
            &mut texture,
        )
    };
    let texture = res.ok().and(texture)?;
    crate::residency::set_resource(&host.device, &texture, crate::residency::Priority::Critical);
    crate::host::name(&texture, || format!("vrs downsample {width}x{height}"));
    if targets.len() >= DOWNSAMPLE_TARGETS {
        targets.remove(0);
    }
    targets.push(DownsampleTarget {
        source,
        width,
        height,
        texture: texture.clone(),
        cache: tag,
    });
    Some((false, texture))
}

/// Builds the batched before/after `D3D12_TEXTURE_BARRIER` arrays for a VRS
/// compute downsample pass, avoiding `SYNC_ALL` whenever possible and skipping
/// redundant transitions when `src_layout` already allows shader reads.
fn build_downsample_barriers(
    src_raw: *mut core::ffi::c_void,
    src_layout: u32,
    dst_raw: *mut core::ffi::c_void,
) -> (Vec<D3D12_TEXTURE_BARRIER>, Vec<D3D12_TEXTURE_BARRIER>) {
    let sub = D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: u32::MAX,
        ..Default::default()
    };
    let mut before = Vec::with_capacity(2);
    let mut after = Vec::with_capacity(2);
    // Layouts a direct list may read as `SHADER_RESOURCE` without a change
    // (COMMON, GENERIC_READ, SHADER_RESOURCE, DIRECT_QUEUE_COMMON /
    // GENERIC_READ / SHADER_RESOURCE).
    let src_already_srv = matches!(src_layout, 0 | 1 | 6 | 18 | 19 | 21);
    if !src_already_srv {
        let is_undef = src_layout == crate::barriers::LAYOUT_UNDEFINED;
        let (orig_sync, orig_access) = if is_undef {
            (D3D12_BARRIER_SYNC_NONE, D3D12_BARRIER_ACCESS_NO_ACCESS)
        } else if src_layout == D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32 {
            (
                D3D12_BARRIER_SYNC_PIXEL_SHADING,
                D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
            )
        } else {
            (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON)
        };
        before.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: orig_sync,
            SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: orig_access,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            LayoutBefore: D3D12_BARRIER_LAYOUT(src_layout as i32),
            LayoutAfter: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            // SAFETY: caller keeps `src` alive across the barrier call.
            pResource: unsafe { std::mem::transmute_copy(&src_raw) },
            Subresources: sub,
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
        if !is_undef {
            after.push(D3D12_TEXTURE_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                SyncAfter: orig_sync,
                AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                AccessAfter: orig_access,
                LayoutBefore: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                LayoutAfter: D3D12_BARRIER_LAYOUT(src_layout as i32),
                // SAFETY: caller keeps `src` alive across the barrier call.
                pResource: unsafe { std::mem::transmute_copy(&src_raw) },
                Subresources: sub,
                Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
            });
        }
    }
    before.push(D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_PIXEL_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        LayoutBefore: D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        // SAFETY: caller keeps `dst` alive across the barrier call.
        pResource: unsafe { std::mem::transmute_copy(&dst_raw) },
        Subresources: sub,
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    });
    after.push(D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE,
        LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        LayoutAfter: D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE,
        // SAFETY: caller keeps `dst` alive across the barrier call.
        pResource: unsafe { std::mem::transmute_copy(&dst_raw) },
        Subresources: sub,
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    });
    (before, after)
}

#[allow(clippy::too_many_arguments)]
fn downsample_rate_image(
    host: &Host,
    list: &HostList,
    src: &Arc<HostTexture>,
    src_w: u32,
    src_h: u32,
    scale: u32,
    additional_rates: bool,
) -> Option<(bool, bool, ID3D12Resource)> {
    VRS_CACHE_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    src.mark_vrs_watched();
    let pass = downsample_pass(host)?;
    let dst_w = src_w.div_ceil(scale);
    let dst_h = src_h.div_ceil(scale);
    let (cached, dst) = target_texture(
        host,
        pass,
        Arc::as_ptr(src) as usize,
        dst_w,
        dst_h,
        VrsCacheTag {
            list_id: list.id(),
            frame: crate::frame::current(),
            epoch: src.write_epoch(),
            scale,
            additional_rates,
        },
    )?;
    if cached {
        crate::host::frame_compiler::mark_pod_fallback_reason(
            list.id(),
            crate::host::frame_compiler::PodFallbackReason::Other,
        );
        // SAFETY: `dst` was already downsampled earlier on this command list with
        // the exact same `write_epoch`, resting in `SHADING_RATE_SOURCE`.
        unsafe { list.list7.RSSetShadingRateImage(Some(&dst)) };
        list.keep(&dst);
        return Some((false, true, dst));
    }
    VRS_CACHE_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::barriers::loom_work(list);

    let pair = pass.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % DOWNSAMPLE_SLOTS;
    let base_idx = pair * 2;
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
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
    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R8_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: 0,
                PlaneSlice: 0,
            },
        },
    };

    let src_layout = list
        .layout_now(src)
        .unwrap_or(D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32);
    let (before_barriers, after_barriers) =
        build_downsample_barriers(src.texture.as_raw(), src_layout, dst.as_raw());

    list.mark_gpu_work();
    crate::host::frame_compiler::mark_pod_fallback_reason(
        list.id(),
        crate::host::frame_compiler::PodFallbackReason::Other,
    );
    // Reuse the list's already-bound title descriptor heap (`alloc_bound_heap_slots(2)`)
    // whenever available to eliminate mid-frame `SetDescriptorHeaps` GPU pipeline flushes!
    let bound_slots = list.alloc_bound_heap_slots(2);
    let kept_heaps = bound_slots.is_some();
    // SAFETY: live device, heap, and textures; descriptor indices lie within allocated slots.
    unsafe {
        let (srv_cpu, uav_cpu, table_gpu) = if let Some((cpu0, gpu0, step)) = bound_slots {
            (
                cpu0,
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + step as usize },
                gpu0,
            )
        } else {
            let cpu_start = pass.heap.GetCPUDescriptorHandleForHeapStart();
            let gpu_start = pass.heap.GetGPUDescriptorHandleForHeapStart();
            (
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu_start.ptr + (base_idx * pass.inc) as usize,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu_start.ptr + ((base_idx + 1) * pass.inc) as usize,
                },
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: gpu_start.ptr + u64::from(base_idx * pass.inc),
                },
            )
        };
        host.device
            .CreateShaderResourceView(&src.texture, Some(&srv_desc), srv_cpu);
        host.device
            .CreateUnorderedAccessView(&dst, None, Some(&uav_desc), uav_cpu);

        let before_group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: before_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: before_barriers.as_ptr(),
            },
        };
        list.list7.Barrier(&[before_group]);

        let params: [u32; 6] = [
            src_w,
            src_h,
            dst_w,
            dst_h,
            scale,
            if additional_rates { 2 } else { 1 },
        ];
        if !kept_heaps {
            list.list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
            list.set_bound_view_heap(0);
        }
        list.list.SetComputeRootSignature(&pass.root);
        list.list.SetPipelineState(&pass.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 6, params.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, table_gpu);
        list.list.Dispatch(dst_w.div_ceil(8), dst_h.div_ceil(8), 1);

        let after_group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: after_barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: after_barriers.as_ptr(),
            },
        };
        list.list7.Barrier(&[after_group]);

        list.list7.RSSetShadingRateImage(Some(&dst));
    }
    list.keep(&src.texture);
    list.keep(&dst);
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("VRS IMAGE {src_w}x{src_h} -> {dst_w}x{dst_h} (conservative {scale}x downsample)")
    });
    Some((true, kept_heaps, dst))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    fn valid_vrs_desc(width: u64, height: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: width,
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        }
    }

    #[test]
    fn parse_default_on_respects_kill_switches() {
        use std::ffi::OsStr;
        assert!(parse_default_on(None));
        for on in ["1", "on", "true", "yes", ""] {
            assert!(parse_default_on(Some(OsStr::new(on))), "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!parse_default_on(Some(OsStr::new(off))), "{off:?}");
        }
    }

    #[test]
    fn shading_rate_decode_and_clamp() {
        assert_eq!(decode_shading_rate(SHADING_RATE_1X1, false), D3D12_SHADING_RATE_1X1);
        assert_eq!(decode_shading_rate(SHADING_RATE_1X2, false), D3D12_SHADING_RATE_1X2);
        assert_eq!(decode_shading_rate(SHADING_RATE_2X1, false), D3D12_SHADING_RATE_2X1);
        assert_eq!(decode_shading_rate(SHADING_RATE_2X2, false), D3D12_SHADING_RATE_2X2);
        assert_eq!(decode_shading_rate(SHADING_RATE_2X4, true), D3D12_SHADING_RATE_2X4);
        assert_eq!(decode_shading_rate(SHADING_RATE_4X2, true), D3D12_SHADING_RATE_4X2);
        assert_eq!(decode_shading_rate(SHADING_RATE_4X4, true), D3D12_SHADING_RATE_4X4);
        assert_eq!(decode_shading_rate(SHADING_RATE_2X4, false), D3D12_SHADING_RATE_2X2);
        assert_eq!(decode_shading_rate(SHADING_RATE_4X2, false), D3D12_SHADING_RATE_2X2);
        assert_eq!(decode_shading_rate(SHADING_RATE_4X4, false), D3D12_SHADING_RATE_2X2);
        for bogus in [0x2, 0x3, 0x7, 0x8, 0xB, 0xFF, u32::MAX] {
            assert_eq!(decode_shading_rate(bogus, true), D3D12_SHADING_RATE_1X1);
        }
    }

    #[test]
    fn combiner_decode_gates_screen_space_combiner_on_downsample_toggle() {
        let nv = VrsCaps { tier: 2, tile_size: 16, additional_rates: true };
        let amd = VrsCaps { tier: 2, tile_size: 8, additional_rates: true };
        let tier1 = VrsCaps { tier: 1, tile_size: 0, additional_rates: false };

        assert_eq!(
            decode_combiners(Some([1, 3]), nv, true),
            Some([D3D12_SHADING_RATE_COMBINER_OVERRIDE, D3D12_SHADING_RATE_COMBINER_MAX])
        );
        // With downsample disabled on NVIDIA 16x16, combiner[1] becomes PASSTHROUGH.
        assert_eq!(
            decode_combiners(Some([1, 3]), nv, false),
            Some([D3D12_SHADING_RATE_COMBINER_OVERRIDE, D3D12_SHADING_RATE_COMBINER_PASSTHROUGH])
        );
        // AMD 8x8 stays active even when downsample is disabled.
        assert_eq!(
            decode_combiners(Some([1, 3]), amd, false),
            Some([D3D12_SHADING_RATE_COMBINER_OVERRIDE, D3D12_SHADING_RATE_COMBINER_MAX])
        );
        assert_eq!(decode_combiners(Some([1, 3]), tier1, true), None);
    }

    #[test]
    fn rate_image_desc_validation() {
        assert_eq!(validate_rate_image_desc(&valid_vrs_desc(240, 135)), Ok((240, 135)));
        let mut bad_fmt = valid_vrs_desc(240, 135);
        bad_fmt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(validate_rate_image_desc(&bad_fmt).is_err());

        let mut typeless = valid_vrs_desc(240, 135);
        typeless.Format = DXGI_FORMAT_R8_TYPELESS;
        assert!(validate_rate_image_desc(&typeless).is_err());
        assert_eq!(validate_rate_image_desc_for(&typeless, true), Ok((240, 135)));

        let mut deny_srv = valid_vrs_desc(240, 135);
        deny_srv.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert_eq!(validate_rate_image_desc(&deny_srv), Ok((240, 135)));
        assert!(!shader_readable(&deny_srv));
    }

    #[test]
    fn tile_downsample_factor_matches_amd_and_nvidia() {
        assert_eq!(tile_downsample_factor(8, 8, 240, 135, Some((1920, 1080))), 1);
        assert_eq!(tile_downsample_factor(8, 16, 240, 135, Some((1920, 1080))), 2);
        assert_eq!(tile_downsample_factor(8, 16, 120, 68, Some((1920, 1080))), 1);
        assert_eq!(tile_downsample_factor(8, 16, 240, 135, None), 2);
    }

    #[test]
    fn conservative_tile_combine_preserves_finest_detail_and_validity() {
        assert_eq!(
            conservative_combine_rates(
                &[
                    SHADING_RATE_2X2 as u8,
                    SHADING_RATE_1X1 as u8,
                    SHADING_RATE_4X4 as u8,
                    SHADING_RATE_2X2 as u8
                ],
                true
            ),
            SHADING_RATE_1X1 as u8
        );
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_2X1 as u8, SHADING_RATE_1X2 as u8], true),
            SHADING_RATE_1X1 as u8
        );
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X2 as u8, SHADING_RATE_2X4 as u8], true),
            SHADING_RATE_2X2 as u8
        );
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X4 as u8; 4], true),
            SHADING_RATE_4X4 as u8
        );
        assert_eq!(
            conservative_combine_rates(&[SHADING_RATE_4X4 as u8; 4], false),
            SHADING_RATE_2X2 as u8
        );
    }

    #[test]
    fn downsample_barriers_are_batched_and_avoid_sync_all() {
        let src_ptr = 0x1000usize as *mut core::ffi::c_void;
        let dst_ptr = 0x2000usize as *mut core::ffi::c_void;
        let (before, after) = build_downsample_barriers(
            src_ptr,
            D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE.0 as u32,
            dst_ptr,
        );
        assert_eq!(before.len(), 2);
        assert_eq!(after.len(), 2);
        assert_eq!(before[0].SyncBefore, D3D12_BARRIER_SYNC_PIXEL_SHADING);
        assert_eq!(before[0].SyncAfter, D3D12_BARRIER_SYNC_COMPUTE_SHADING);
        assert_eq!(after[1].SyncAfter, D3D12_BARRIER_SYNC_PIXEL_SHADING);

        let (before2, after2) = build_downsample_barriers(
            src_ptr,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32,
            dst_ptr,
        );
        assert_eq!(before2.len(), 1);
        assert_eq!(after2.len(), 1);
    }

    #[test]
    fn downsample_barriers_never_emit_layout_undefined_as_layout_after() {
        let src_ptr = 0x1000usize as *mut core::ffi::c_void;
        let dst_ptr = 0x2000usize as *mut core::ffi::c_void;
        let (before, after) = build_downsample_barriers(
            src_ptr,
            crate::barriers::LAYOUT_UNDEFINED,
            dst_ptr,
        );
        // `src` transitions UNDEFINED -> SHADER_RESOURCE before dispatch, but is
        // never transitioned back to LAYOUT_UNDEFINED afterward (`W12A-11`).
        assert_eq!(before.len(), 2);
        assert_eq!(before[0].LayoutBefore, D3D12_BARRIER_LAYOUT_UNDEFINED);
        assert_eq!(before[0].LayoutAfter, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
        assert_eq!(before[0].SyncBefore, D3D12_BARRIER_SYNC_NONE);
        assert_eq!(before[0].AccessBefore, D3D12_BARRIER_ACCESS_NO_ACCESS);
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].LayoutAfter, D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE);
        for b in before.iter().chain(after.iter()) {
            assert_ne!(
                b.LayoutAfter, D3D12_BARRIER_LAYOUT_UNDEFINED,
                "D3D12 Enhanced Barriers forbid LAYOUT_UNDEFINED as LayoutAfter"
            );
        }
    }

    #[test]
    fn downsample_hlsl_compiles_cs_5_1() {
        let blob = compile_downsample_shader().expect("VRS downsample HLSL must compile");
        // SAFETY: valid compiled blob.
        let len = unsafe { blob.GetBufferSize() };
        assert!(len > 0);
    }

    #[test]
    fn vrs_cache_tag_matches_only_same_list_epoch_and_scale() {
        let empty = VrsCacheTag::default();
        assert!(!empty.same_list_hit(0, 0, 0, false));
        let tag = VrsCacheTag { list_id: 42, frame: 100, epoch: 7, scale: 2, additional_rates: true };
        assert!(tag.same_list_hit(42, 7, 2, true));
        assert!(!tag.same_list_hit(42, 8, 2, true));
        assert!(!tag.same_list_hit(43, 7, 2, true));
        assert!(!tag.same_list_hit(42, 7, 4, true));
        assert!(!tag.same_list_hit(42, 7, 2, false));
    }
}
