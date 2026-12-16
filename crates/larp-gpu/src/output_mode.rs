//! The output mode and the sizes of the display planes composited into it
//! are independent. In particular a 1080p scene can carry a 4K UI plane.
use std::sync::OnceLock;

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();

/// Set at launch only; the title's resolution setting requires a restart.
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
        crate::indirect::set_output_size(width, height);
    }
}

/// Selected output resolution from launch settings, if configured.
pub(crate) fn selected() -> Option<(u32, u32)> {
    SELECTED.get().copied()
}

/// Whether the explicitly selected output mode fits inside `max_w x max_h`
/// (e.g. `<= 1920x1080` for `LARP_UI_HALF=1`, `57-larp-more-better`).
#[allow(dead_code)]
pub(crate) fn fits(max_w: u32, max_h: u32) -> bool {
    SELECTED.get().is_some_and(|&(w, h)| w <= max_w && h <= max_h)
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
    let selected = if present_size_max() { None } else { SELECTED.get().copied() };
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
}
