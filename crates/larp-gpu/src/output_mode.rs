//! The output mode and the sizes of the display planes composited into it
//! are independent. In particular a 1080p scene can carry a 4K UI plane.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

type Size = (u32, u32);
static SELECTED: AtomicU64 = AtomicU64::new(0);

const fn pack_size(width: u32, height: u32) -> u64 {
    (width as u64) | ((height as u64) << 32)
}

const fn unpack_size(packed: u64) -> Option<Size> {
    if packed == 0 {
        None
    } else {
        Some((packed as u32, (packed >> 32) as u32))
    }
}

/// Sets the selected output resolution (at launch or at a live frame reset).
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        SELECTED.store(pack_size(width, height), Ordering::Release);
        crate::indirect::set_output_size(width, height);
    }
}

/// Selected output resolution from launch settings or the latest live change.
pub(crate) fn selected() -> Option<(u32, u32)> {
    unpack_size(SELECTED.load(Ordering::Acquire))
}

/// Whether the explicitly selected output mode fits inside `max_w x max_h`
/// (e.g. `<= 1920x1080` for `LARP_UI_HALF=1`, `57-larp-more-better`).
#[allow(dead_code)]
pub(crate) fn fits(max_w: u32, max_h: u32) -> bool {
    selected().is_some_and(|(w, h)| w <= max_w && h <= max_h)
}

fn present_size_max() -> bool {
    static MAX: OnceLock<bool> = OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("LARP_PRESENT_SIZE")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("max"))
    })
}

pub(crate) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    let selected = if present_size_max() { None } else { selected() };
    resolve(selected, scene, overlays)
}

fn resolve(selected: Option<Size>, scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    selected.unwrap_or_else(|| overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn menus_gameplay_and_hud_toggles_do_not_resize_an_explicit_output() {
        let hd = (1920, 1080);
        let uhd = (3840, 2160);
        for output in [hd, (2560, 1440), uhd] {
            for (scene, planes) in [(uhd, &[][..]), (hd, &[uhd][..]), (hd, &[][..])] {
                assert_eq!(resolve(Some(output), scene, planes.iter().copied()), output);
            }
        }
    }

    #[test]
    fn without_a_mode_the_title_still_sizes_the_display_with_all_its_planes() {
        assert_eq!(resolve(None, (1280, 720), [].into_iter()), (1280, 720));
        assert_eq!(resolve(None, (1920, 1080), [(3840, 2160)].into_iter()), (3840, 2160));
        assert_eq!(resolve(None, (1920, 1200), [(2560, 1080)].into_iter()), (2560, 1200));
    }

    #[test]
    fn pack_and_unpack_round_trip_and_zero_is_unset() {
        assert_eq!(unpack_size(0), None);
        for sz in [(1280, 720), (1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
            assert_eq!(unpack_size(pack_size(sz.0, sz.1)), Some(sz));
        }
    }

    #[test]
    fn set_present_size_updates_selected_live() {
        set_present_size(1920, 1080);
        assert_eq!(selected(), Some((1920, 1080)));
        assert_eq!(for_planes((3840, 2160), [].into_iter()), (1920, 1080));
        set_present_size(2560, 1440);
        assert_eq!(selected(), Some((2560, 1440)));
        assert_eq!(for_planes((1920, 1080), [].into_iter()), (2560, 1440));
    }
}
