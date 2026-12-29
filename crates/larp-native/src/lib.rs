//! In-process integration of `jfmmm/jf-pc-native-controls` (`v1.6.0-rc.1` @ `a3e7e8308`, GPL-3.0-or-later).
//!
//! All upstream gameplay/input modules sit in this crate with their original filenames so
//! future BuildWatch syncs stay a clean `git diff` against `UPSTREAM_SYNC.md`.
//!
//! Modes:
//! - `LARP_NATIVE_INPUT` (default ON; `0|off|false|no` disables): full native RAGE KBM action bindings, prompt rebinding,
//!   minigames (gym, pool, mini golf, meditation, Wyatt rev, lockpick, fishing, shop cams),
//!   GTA V PC mouse steering, weapon/item hotkeys, phone touchscreen, and Berry Espresso `F2` UI.
//! - `LARP_PHONE_TOUCH=1`: standalone phone touchscreen only (when native input is disabled;
//!   keeps ButterCream's existing KBM/pad input untouched; `F2` shows only phone touch dot settings).
//! - Both off: zero hooks installed, zero runtime overhead.

#![cfg(windows)]

mod analog_sdk;
mod chords;
mod item_use;
mod middle_finger;
mod migrate;
mod native_dial;
pub mod native_glide;
pub mod native_grind;
mod native_gym;
mod native_input;
mod native_live;
mod native_meditation;
mod native_pool;
mod native_rev;
mod native_steer;
mod nitrous;
pub mod pause_ui;
mod phone_overlay;
mod photo;
mod presets;
mod prompt_rebind;
mod siren;
mod vehicle_menu;
mod wardrobe;
mod wheel_keys;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

static OVERLAY_STARTED: AtomicBool = AtomicBool::new(false);

/// Installs `larp-native` hooks for the mapped build `blake3_hex` at `base`.
///
/// Safe to call unconditionally from `apps/larp/src/run.rs` before the title runs:
/// returns immediately when `LARP_NATIVE_INPUT` is disabled (`0|off|false|no`) and
/// `LARP_PHONE_TOUCH=1` is not active.
pub fn install(blake3_hex: &str, base: usize) {
    let want_native = larp_hle::native::requested();
    let want_phone = larp_hle::native::phone_touch_requested();
    if !want_native && !want_phone {
        return;
    }
    if !blake3_hex.eq_ignore_ascii_case(larp_hle::mouselook::BUILD) {
        tracing::warn!(blake3 = blake3_hex, "larp-native: build hash mismatch; leaving stock controls active");
        return;
    }

    larp_hle::native_prefs::reload_live();
    larp_hle::settings::i18n::refresh();
    larp_hle::mouselook::install_phone(base);

    if want_native {
        let dir = larp_hle::native::config_dir();
        let _ = std::fs::create_dir_all(&dir);
        larp_game::prompts::add_icons_for_every_key();
        // Keep upstream hooks in the exact init order (`apps/native-mod/src/image.rs`).
        // Note: `native_input::install` already installs `prompt_rebind`, `photo`, and
        // `wheel_keys` (which installs `item_use`) once `INPUT_UPDATE` hooks cleanly;
        // calling them again here triggered duplicate detour prologue warnings (GH #81).
        native_input::install(blake3_hex, base);
        // Opt-in pause-menu tab click (`LARP_MENU_TABS=1`) & see-through (`LARP_MENU_SEE_THROUGH=1`).
        // SAFETY: `blake3_hex` matched `mouselook::BUILD` above and title threads are not running yet.
        unsafe { pause_ui::install(base) };
        tracing::info!(
            installed = larp_hle::native::enabled(),
            dir = %dir.display(),
            "larp-native: native PC controls initialized (F2 opens Berry Espresso binding panel)"
        );
    } else {
        tracing::info!("larp-native: standalone phone touchscreen mode initialized (F2 opens phone settings)");
    }

    larp_hle::modules::gameinput::log_input_native_summary();
    start_panel_pump();
}

/// Emits the Stage 0 `input_native:` counter summary from `larp-hle`.
pub fn log_input_summary() {
    larp_hle::modules::gameinput::log_input_native_summary();
}

/// Current Stage 0 native input counter snapshot.
pub fn input_native_snapshot() -> larp_hle::modules::gameinput::InputNativeSnapshot {
    larp_hle::modules::gameinput::input_native_snapshot()
}

/// Forwards a window message to the `F2` Berry Espresso binding panel.
/// Returns `Some(result)` when the panel consumed the message.
pub fn window_message(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> Option<isize> {
    if !larp_hle::native::enabled() && !larp_hle::native::phone_only() {
        return None;
    }
    larp_hle::settings::panel::window_message(hwnd, message, wparam, lparam)
}

/// Renders the `F2` Berry Espresso binding panel directly into ButterCream's GPU overlay slot
/// (`Place::Middle`) whenever open and `F10` is closed. Runs off the hot render threads.
fn start_panel_pump() {
    if OVERLAY_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-native: panel".into())
        .spawn(|| {
            let last_drawn = AtomicU64::new(0);
            let mut was_showing = false;
            loop {
                std::thread::sleep(Duration::from_millis(16));
                let open = larp_hle::settings::panel::is_open() && !larp_hle::settings::is_open();
                if open {
                    let drawn = last_drawn.load(Ordering::Relaxed);
                    // Only repaint when the panel marks itself dirty.
                    match larp_hle::settings::panel::shown(drawn, 1920, 1080) {
                        Some(shown) => {
                            last_drawn.store(shown.number, Ordering::Release);
                            let Some(pic) = shown.picture else {
                                continue;
                            };
                            let (w, h) = (pic.width, pic.height);
                            // Convert premultiplied BGRA -> straight RGBA for `larp_gpu::overlay`.
                            let rgba: Vec<[u8; 4]> = pic
                                .pixels
                                .into_iter()
                                .map(|[b, g, r, a]| {
                                    if a == 0 {
                                        [0, 0, 0, 0]
                                    } else {
                                        let unpre = |c: u8| ((u16::from(c) * 255) / u16::from(a)).min(255) as u8;
                                        [unpre(r), unpre(g), unpre(b), a]
                                    }
                                })
                                .collect();
                            tracing::info!(number = shown.number, w, h, "larp-native: showing F2 panel overlay");
                            larp_gpu::overlay::show_painted(Arc::new(move |ow, oh| {
                                if w == 0 || h == 0 || w > ow || h > oh {
                                    tracing::warn!(w, h, ow, oh, "larp-native: F2 panel skipped (exceeds output)");
                                    return None;
                                }
                                Some((w, h, rgba.clone()))
                            }));
                        }
                        None => {
                            tracing::warn!(drawn, "larp-native: panel::shown returned None while open");
                        }
                    }
                    was_showing = true;
                } else if was_showing {
                    if !larp_hle::settings::is_open() {
                        larp_gpu::overlay::hide();
                    }
                    last_drawn.store(0, Ordering::Release);
                    was_showing = false;
                }
            }
        });
}

/// Atomically claims a one-shot hook installation slot; returns `true` only on the first call.
pub(crate) fn claim_install_once(flag: &std::sync::atomic::AtomicBool) -> bool {
    !flag.swap(true, Ordering::AcqRel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_input_exposes_stage0_counter_snapshot() {
        let snap = input_native_snapshot();
        // `LARP_MOUSE_RAW_BATCH` defaults ON for 2-8 kHz mice unless explicitly disabled.
        if std::env::var_os("LARP_MOUSE_RAW_BATCH").is_none() {
            assert_eq!(snap.raw_batch_on, 1);
        }
        log_input_summary();
    }

    #[test]
    fn claim_install_once_is_strictly_idempotent() {
        let installed = std::sync::atomic::AtomicBool::new(false);
        assert!(claim_install_once(&installed));
        assert!(!claim_install_once(&installed));
        assert!(!claim_install_once(&installed));
    }
}
