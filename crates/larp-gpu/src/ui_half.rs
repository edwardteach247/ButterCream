//! Half-size UI render-target VRAM saver (`LARP_UI_HALF`, auto-enabled on
//! `ultra_low_vram` `<= 4.5 GiB` GPUs when output fits `<= 1920x1080`; opt-in
//! `LARP_UI_HALF=1` on larger cards, `LARP_UI_HALF=0` disables everywhere;
//! `57-larp-more-better v0.6.1`): halves 4K (3840x2160) `R8G8B8A8_UNORM`
//! `RT + UAV` interface targets to 1920x1080 (-75% UI RT VRAM) when the GPU
//! is sharing its alias pool.

#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{D3D12_VIEWPORT, ID3D12Resource};
use windows::core::GUID;

pub(crate) const FULL: (u64, u32) = (3840, 2160);
pub(crate) const HALF: (u64, u32) = (1920, 1080);
const FORMAT: u32 = 28;
/// `DXGI_FORMAT_R8G8B8A8_UNORM_SRGB` (29) render-target-only (`0x1`): the
/// title's 4K Bink intro video output target (`31.6 MiB` -> `7.9 MiB`,
/// `-23.7 MiB` VRAM for the run on `<= 1080p` displays).
const FORMAT_R8G8B8A8_UNORM_SRGB: u32 = 29;
/// `DXGI_FORMAT_R32G8X24_TYPELESS` (19) and `DXGI_FORMAT_D32_FLOAT_S8X24_UINT` (20) (`WL3-A6`, clean-room).
const FORMAT_R32G8X24_TYPELESS: u32 = 19;
const FORMAT_D32_FLOAT_S8X24_UINT: u32 = 20;
const TARGET_ONLY: u32 = 1;
const DEPTH_STENCIL_ONLY: u32 = 2;
const TARGET_UNORDERED: u32 = 5;
const MARK: GUID = GUID::from_u128(0x5d2c_8a71_3e46_4b09_a1f7_c03b_96e4_2d58);

static ANY: AtomicBool = AtomicBool::new(false);
static HALVED_TARGETS: AtomicU64 = AtomicU64::new(0);

/// Depth attachment state tracked separately from RTV counts (`WL3-A6`, clean-room).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DepthAttachment {
    None,
    Plain,
    Halved,
}

pub(crate) fn halved_count() -> u64 {
    HALVED_TARGETS.load(Ordering::Relaxed)
}

fn parse_override(raw: Option<&str>) -> Option<bool> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "on" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn enabled_for(raw: Option<&str>, budget: Option<u64>, fits_half: bool) -> bool {
    match parse_override(raw) {
        Some(explicit) => explicit,
        None => fits_half && budget.is_some_and(crate::texheap::is_ultra_low_vram_budget),
    }
}

fn env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let parsed = parse_override(std::env::var("LARP_UI_HALF").ok().as_deref());
        if let Some(on) = parsed {
            tracing::info!(
                on,
                "interface targets: half-size host copies {} (LARP_UI_HALF)",
                if on { "allowed" } else { "off" }
            );
        }
        parsed
    })
}

fn enabled_now(fits_half: bool) -> bool {
    if let Some(on) = env_override() {
        return on;
    }
    let budget = crate::cardmem::figures().map(|f| f.budget);
    let on = fits_half && budget.is_some_and(crate::texheap::is_ultra_low_vram_budget);
    if on {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                budget_mb = budget.unwrap_or(0) >> 20,
                "interface targets: auto-enabling half-size 1920x1080 host copies on ultra_low_vram (<= 4.5 GiB) with <= 1080p output (LARP_UI_HALF=0 disables)"
            );
        });
    }
    on
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wanted(
    width: u64,
    height: u32,
    format: u32,
    flags: u32,
    mips: u16,
    at: usize,
    shares: bool,
    fits: bool,
    custom_layout: bool,
) -> bool {
    let color_ui = at == 0 && format == FORMAT && flags & 7 == TARGET_UNORDERED;
    // The 4K RGBA8_SRGB RT-only target spawned with the 4K Bink intro stays
    // resident for the whole process (~31.6 MiB). Matching regardless of `at`
    // keeps `host_texture` and `poolheap::member` identical if placed outside
    // or inside a pool (neither UAV nor DSV flags are set).
    let video_srgb_ui = format == FORMAT_R8G8B8A8_UNORM_SRGB && flags & 7 == TARGET_ONLY;
    // The title places both 4K UI `D32_S8X24` DSVs at non-zero guest addresses
    // (one standalone outside the alias pool and one inside `poolheap`);
    // halving them identically in `poolheap::member` and `host_texture` avoids
    // `halved=1 plain=1` 2x UI zoom and saves ~48 MiB each (~143 MiB total).
    let depth_ui = matches!(format, FORMAT_R32G8X24_TYPELESS | FORMAT_D32_FLOAT_S8X24_UINT)
        && flags & 7 == DEPTH_STENCIL_ONLY;
    (width, height) == FULL
        && (color_ui || video_srgb_ui || depth_ui)
        && mips == 1
        && shares
        && fits
        && !custom_layout
}

fn shares_for_ui_half(share_pool: bool, budget: Option<u64>, fits_half: bool) -> bool {
    share_pool || (fits_half && budget.is_some_and(crate::texheap::is_ultra_low_vram_budget))
}

pub(crate) fn wanted_now(
    width: u64,
    height: u32,
    format: u32,
    flags: u32,
    mips: u16,
    at: usize,
    custom_layout: bool,
) -> bool {
    if (width, height) != FULL {
        return false;
    }
    let fits = crate::output_mode::fits(HALF.0 as u32, HALF.1);
    let budget = crate::cardmem::figures().map(|f| f.budget);
    enabled_now(fits)
        && wanted(
            width,
            height,
            format,
            flags,
            mips,
            at,
            shares_for_ui_half(crate::cardmem::share_pool(), budget, fits),
            fits,
            custom_layout,
        )
}

pub(crate) fn halved(texture: &ID3D12Resource) {
    let mark = 1u8;
    // SAFETY: live D3D12 resource and 1-byte marker value.
    if let Err(e) = unsafe { texture.SetPrivateData(&MARK, 1, Some((&raw const mark).cast())) } {
        tracing::warn!(
            error = %e,
            "interface targets: a half-size host copy takes no mark; its draws are not rescaled"
        );
        return;
    }
    ANY.store(true, Ordering::Release);
    let count = HALVED_TARGETS.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 8 {
        // SAFETY: live D3D12 resource.
        let desc = unsafe { texture.GetDesc() };
        tracing::info!(
            halved_targets = count,
            w = desc.Width,
            h = desc.Height,
            fmt = desc.Format.0,
            flags = desc.Flags.0,
            mips = desc.MipLevels,
            "interface targets: host copies made 1920x1080 (color + sRGB RT + D32_S8X24 DSV) for a card sharing its alias pool and a <= 1080p output (ultra_low_vram auto or LARP_UI_HALF=1; LARP_UI_HALF=0 disables)"
        );
    }
}

pub(crate) fn is_halved(texture: &ID3D12Resource) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let (mut mark, mut size) = (0u8, 1u32);
    // SAFETY: live D3D12 resource and stack byte buffer.
    let asked = unsafe { texture.GetPrivateData(&MARK, &mut size, Some((&raw mut mark).cast())) };
    asked.is_ok() && size == 1 && mark == 1
}

pub(crate) fn rescales([plain, halved]: [usize; 2]) -> bool {
    if halved > 0 && plain > 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                halved,
                plain,
                "interface targets: a half-size copy bound beside a full-size attachment; draws keep their scale (said once)"
            )
        });
        return false;
    }
    halved > 0
}

/// Evaluates whether viewports/scissors should rescale given RTV counts `[plain, halved]`
/// and a separately tracked [`DepthAttachment`] (`WL3-A6`, clean-room).
pub(crate) fn rescales_with_depth([plain_rt, halved_rt]: [usize; 2], depth: DepthAttachment) -> bool {
    let plain = plain_rt + usize::from(depth == DepthAttachment::Plain);
    let halved = halved_rt + usize::from(depth == DepthAttachment::Halved);
    rescales([plain, halved])
}

pub(crate) fn viewport(v: &D3D12_VIEWPORT) -> D3D12_VIEWPORT {
    D3D12_VIEWPORT {
        TopLeftX: v.TopLeftX * 0.5,
        TopLeftY: v.TopLeftY * 0.5,
        Width: v.Width * 0.5,
        Height: v.Height * 0.5,
        ..*v
    }
}

fn halve(lo: i32, hi: i32) -> (i32, i32) {
    let low = lo.div_euclid(2);
    if hi <= lo {
        return (low, low);
    }
    (low, (i64::from(hi) + 1).div_euclid(2) as i32)
}

pub(crate) fn scissor(r: &RECT) -> RECT {
    let (left, right) = halve(r.left, r.right);
    let (top, bottom) = halve(r.top, r.bottom);
    RECT { left, top, right, bottom }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ui(at: usize, shares: bool, fits: bool, layout: bool) -> bool {
        wanted(3840, 2160, 28, 5, 1, at, shares, fits, layout)
    }

    #[test]
    fn only_the_interface_targets_on_a_sharing_card_with_a_1080p_output_are_halved() {
        assert!(ui(0, true, true, false));
        assert!(wanted(3840, 2160, 19, 2, 1, 0, true, true, false), "4K R32G8X24_TYPELESS UI DSV");
        assert!(wanted(3840, 2160, 20, 2, 1, 0, true, true, false), "4K D32_FLOAT_S8X24_UINT UI DSV");
        assert!(
            wanted(3840, 2160, 19, 2, 1, 0x9d9df0000, true, true, false),
            "standalone placed 4K UI DSV must halve alongside UI color target"
        );
        assert!(
            wanted(3840, 2160, 19, 2, 1, 0x1336150000, true, true, false),
            "alias-pool 4K UI DSV must halve identically with poolheap::member"
        );
        assert!(!wanted(3840, 2160, 19, 2, 1, 0, false, true, false));
        assert!(!wanted(3840, 2160, 19, 2, 1, 0, true, false, false));
        assert!(!wanted(3840, 2160, 19, 6, 1, 0, true, true, false), "depth+UAV must not halve");
        assert!(!wanted(3840, 2160, 19, 3, 1, 0, true, true, false), "RT+depth must not halve");
        assert!(!wanted(3840, 2160, 40, 2, 1, 0, true, true, false), "D32_FLOAT is not D32_S8X24");
        assert!(!ui(0, false, true, false));
        assert!(!ui(0, true, false, false));
        assert!(!ui(0, true, true, true));
        assert!(!ui(0x1518000000, true, true, false));
        assert!(wanted(3840, 2160, 29, 1, 1, 0, true, true, false), "4K RGBA8_SRGB RT-only video target");
        assert!(
            wanted(3840, 2160, 29, 1, 1, 0x9d9df0000, true, true, false),
            "standalone/placed 4K RGBA8_SRGB RT-only video target matches poolheap::member"
        );
        assert!(!wanted(3840, 2160, 29, 5, 1, 0, true, true, false), "4K RGBA8_SRGB RT+UAV must not halve");
        assert!(!wanted(3840, 2160, 29, 1, 2, 0, true, true, false), "mipmapped 4K RGBA8_SRGB must not halve");
        assert!(!wanted(3840, 2160, 29, 1, 1, 0, false, true, false));
        assert!(!wanted(3840, 2160, 29, 1, 1, 0, true, false, false));
        assert!(!wanted(3840, 2160, 29, 1, 1, 0, true, true, true));
        assert!(!wanted(3840, 2160, 28, 1, 1, 0, true, true, false));
        assert!(!wanted(3840, 2160, 28, 5, 2, 0, true, true, false));
        assert!(!wanted(1920, 1080, 28, 5, 1, 0, true, true, false));
    }

    #[test]
    fn auto_enables_only_on_ultra_low_vram_at_1080p_or_below_with_env_overrides() {
        const MIB: u64 = 1 << 20;
        let gtx_970m = Some(2_494 * MIB);
        let boundary = Some(4_608 * MIB);
        let above_boundary = Some(4_609 * MIB);
        let gtx_1080 = Some(7_162 * MIB);
        let rtx_3080ti = Some(11_264 * MIB);

        // Auto-enabled when ultra_low_vram (<= 4.5 GiB) and output fits <= 1080p.
        assert!(enabled_for(None, gtx_970m, true));
        assert!(enabled_for(None, boundary, true));
        assert!(enabled_for(Some(""), gtx_970m, true));

        // OFF on ultra_low_vram when output exceeds 1080p (e.g. 1440p).
        assert!(!enabled_for(None, gtx_970m, false));
        assert!(!enabled_for(None, boundary, false));

        // OFF on > 4.5 GiB GPUs (8 GB GTX 1080, 12 GB RTX 3080 Ti) and unknown/zero budgets.
        assert!(!enabled_for(None, above_boundary, true));
        assert!(!enabled_for(None, gtx_1080, true));
        assert!(!enabled_for(None, rtx_3080ti, true));
        assert!(!enabled_for(None, None, true));
        assert!(!enabled_for(None, Some(0), true));

        // Explicit opt-out disables even on ultra_low_vram + <= 1080p.
        for off in ["0", "off", " OFF ", "False", "no"] {
            assert!(!enabled_for(Some(off), gtx_970m, true), "off={off}");
        }

        // Explicit opt-in enables on any card (while `wanted` still enforces `fits`).
        for on in ["1", " ON ", "true", "yes"] {
            assert!(enabled_for(Some(on), rtx_3080ti, true), "on={on}");
            assert!(enabled_for(Some(on), gtx_1080, false), "on={on}");
        }
        assert!(!ui(0, true, false, false));

        // Ultra-low-VRAM (<= 4.5 GiB) with <= 1080p output decouples from `cardmem::share_pool()`,
        // which returns false when `rt_off && !on_wine && !has_explicit && budget < 10 GiB`.
        assert!(shares_for_ui_half(false, gtx_970m, true));
        assert!(shares_for_ui_half(false, boundary, true));
        assert!(!shares_for_ui_half(false, gtx_970m, false));
        assert!(!shares_for_ui_half(false, above_boundary, true));
        assert!(!shares_for_ui_half(false, gtx_1080, true));
        assert!(!shares_for_ui_half(false, rtx_3080ti, true));
        assert!(shares_for_ui_half(true, rtx_3080ti, true));
    }

    #[test]
    fn the_4k_viewport_and_scissors_land_on_the_half_copy() {
        let full = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 3840.0,
            Height: 2160.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let half = viewport(&full);
        assert_eq!(
            (half.TopLeftX, half.TopLeftY, half.Width, half.Height, half.MaxDepth),
            (0.0, 0.0, 1920.0, 1080.0, 1.0)
        );
        let r = scissor(&RECT { left: 101, top: 7, right: 3001, bottom: 2160 });
        assert_eq!((r.left, r.top, r.right, r.bottom), (50, 3, 1501, 1080));
        let empty = scissor(&RECT { left: 5, top: 9, right: 5, bottom: 9 });
        assert_eq!((empty.left, empty.top, empty.right, empty.bottom), (2, 4, 2, 4));
        let most = scissor(&RECT { left: 0, top: 0, right: i32::MAX, bottom: i32::MAX });
        assert_eq!((most.right, most.bottom), (1 << 30, 1 << 30));
    }

    #[test]
    fn draws_rescale_only_when_every_attachment_is_halved() {
        assert!(!rescales([0, 0]));
        assert!(rescales([0, 1]));
        assert!(rescales([0, 3]));
        assert!(!rescales([2, 0]));
        assert!(!rescales([1, 1]));
        assert!(!rescales_with_depth([0, 0], DepthAttachment::None));
        assert!(rescales_with_depth([0, 0], DepthAttachment::Halved));
        assert!(rescales_with_depth([0, 1], DepthAttachment::Halved));
        assert!(!rescales_with_depth([0, 1], DepthAttachment::Plain));
        assert!(!rescales_with_depth([1, 0], DepthAttachment::Halved));
        assert!(!rescales_with_depth([1, 0], DepthAttachment::Plain));
    }
}
