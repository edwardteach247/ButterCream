//! Opt-in half-size UI render-target VRAM saver (`LARP_UI_HALF=1`, default OFF,
//! `57-larp-more-better v0.6.1`): halves 4K (3840x2160) `R8G8B8A8_UNORM`
//! `RT + UAV` interface targets to 1920x1080 (-75% UI RT VRAM) on `<= 1080p`
//! outputs when the GPU is sharing its alias pool (e.g. 8 GB cards).

#![allow(dead_code)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::{D3D12_VIEWPORT, ID3D12Resource};
use windows::core::GUID;

pub(crate) const FULL: (u64, u32) = (3840, 2160);
pub(crate) const HALF: (u64, u32) = (1920, 1080);
const FORMAT: u32 = 28;
const TARGET_UNORDERED: u32 = 5;
const MARK: GUID = GUID::from_u128(0x5d2c_8a71_3e46_4b09_a1f7_c03b_96e4_2d58);

static ANY: AtomicBool = AtomicBool::new(false);

fn toggle(raw: Option<&str>) -> bool {
    matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = toggle(std::env::var("LARP_UI_HALF").ok().as_deref());
        tracing::info!(
            on,
            "interface targets: half-size host copies {} (LARP_UI_HALF)",
            if on { "allowed" } else { "off" }
        );
        on
    })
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
    at == 0
        && (width, height) == FULL
        && format == FORMAT
        && flags & 7 == TARGET_UNORDERED
        && mips == 1
        && shares
        && fits
        && !custom_layout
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
    (width, height) == FULL
        && enabled()
        && wanted(
            width,
            height,
            format,
            flags,
            mips,
            at,
            crate::cardmem::share_pool(),
            crate::output_mode::fits(HALF.0 as u32, HALF.1),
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
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            "interface targets: host copies made 1920x1080 for a card sharing its alias pool and a 1080p output (LARP_UI_HALF=1)"
        )
    });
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
        assert!(!ui(0, false, true, false));
        assert!(!ui(0, true, false, false));
        assert!(!ui(0, true, true, true));
        assert!(!ui(0x1518000000, true, true, false));
        assert!(!wanted(3840, 2160, 19, 2, 1, 0, true, true, false));
        assert!(!wanted(3840, 2160, 28, 1, 1, 0, true, true, false));
        assert!(!wanted(3840, 2160, 28, 5, 2, 0, true, true, false));
        assert!(!wanted(1920, 1080, 28, 5, 1, 0, true, true, false));
    }

    #[test]
    fn halving_takes_an_explicit_opt_in_on_any_card() {
        assert!(!toggle(None));
        assert!(!toggle(Some("0")));
        assert!(!toggle(Some("off")));
        assert!(toggle(Some("1")));
        assert!(toggle(Some(" ON ")));
        assert!(toggle(Some("true")));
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
    }
}
