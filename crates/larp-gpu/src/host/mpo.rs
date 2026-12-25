//! DXGI/MPO `OverlayTestMode` and hardware-composition diagnostics for the
//! swap chain (`121-cointosser` `render/way.rs`, GPL-3.0-or-later).
//!
//! Logs once on startup (first present / swap-chain creation or resize) and
//! again whenever window/MPO conditions change for [`SURE`] consecutive checks.

use windows::Win32::Graphics::Dxgi::{
    DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED, IDXGIOutput2, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

/// Poll window/MPO status once every `EVERY` presents after the startup report.
const EVERY: u32 = 120;
/// Require `SURE` consecutive identical polls before logging a transition so
/// transient alt-tab blips do not spam the log.
const SURE: u32 = 2;

/// Observed `HKLM\SOFTWARE\Microsoft\Windows\Dwm\OverlayTestMode` value.
/// Microsoft/tweaks set `5` to disable MPO planes globally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Hindered {
    ordinary: bool,
    behind: bool,
    larger: bool,
    overlay_test_mode: Option<u32>,
    supports_overlays: Option<bool>,
    hw_comp_flags: Option<u32>,
}

impl Hindered {
    fn mpo_disabled(self) -> bool {
        self.overlay_test_mode == Some(5)
    }

    fn no_windowed_plane(self) -> bool {
        if let Some(flags) = self.hw_comp_flags {
            return flags & DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED.0 as u32 == 0;
        }
        self.supports_overlays == Some(false)
    }

    fn inhibitors(self) -> Vec<&'static str> {
        let mpo_off = self.mpo_disabled();
        let no_plane = !mpo_off && self.no_windowed_plane();
        let items = [
            (self.ordinary, "windowed (not borderless/fullscreen)"),
            (self.ordinary && mpo_off, "OverlayTestMode=5 disables MPO planes"),
            (self.ordinary && no_plane, "adapter offers no windowed hardware composition plane"),
            (self.behind, "window not in foreground"),
            (self.larger, "back buffer larger than monitor"),
        ];
        items.into_iter().filter_map(|(on, why)| on.then_some(why)).collect()
    }

    fn probe(swap: &IDXGISwapChain3, [ordinary, behind, larger]: [bool; 3]) -> Self {
        let overlay_test_mode = read_overlay_test_mode();
        // Query both `IDXGIOutput2::SupportsOverlays()` and
        // `IDXGIOutput6::CheckHardwareCompositionSupport()` so Win10 and Win11
        // drivers both report accurate MPO / IndFlip capability flags.
        // SAFETY: live swap chain querying its containing DXGI output.
        let (supports_overlays, hw_comp_flags) = unsafe {
            match swap.GetContainingOutput() {
                Ok(output) => {
                    let overlays = output
                        .cast::<IDXGIOutput2>()
                        .ok()
                        .map(|o| o.SupportsOverlays().as_bool());
                    let comp = output
                        .cast::<IDXGIOutput6>()
                        .ok()
                        .and_then(|o| o.CheckHardwareCompositionSupport().ok());
                    (overlays, comp)
                }
                Err(_) => (None, None),
            }
        };
        Self {
            ordinary,
            behind,
            larger,
            overlay_test_mode,
            supports_overlays,
            hw_comp_flags,
        }
    }
}

fn read_overlay_test_mode() -> Option<u32> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW};
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (key, name) = (wide(r"SOFTWARE\Microsoft\Windows\Dwm"), wide("OverlayTestMode"));
    let (mut value, mut bytes) = (0u32, size_of::<u32>() as u32);
    // SAFETY: NUL-terminated UTF-16 strings and writable stack out-parameters.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            (&raw mut value).cast(),
            &mut bytes,
        )
    };
    (status == 0).then_some(value)
}

fn format_report(inhibitors: &[&str]) -> String {
    if inhibitors.is_empty() {
        "no known MPO/IndFlip inhibitors".into()
    } else {
        format!("possible composed flip (MPO/IndFlip inhibited): {}", inhibitors.join(", "))
    }
}

#[derive(Default)]
pub(super) struct MpoDiagnostics {
    presents: u32,
    initial_logged: bool,
    streak: ([bool; 3], u32),
    last_logged: Option<[bool; 3]>,
}

impl MpoDiagnostics {
    /// Forces a fresh report on the next present (called after swap-chain
    /// creation, recreation, or `ResizeBuffers`).
    pub(super) fn reset(&mut self) {
        self.presents = 0;
        self.initial_logged = false;
        self.streak = ([false; 3], 0);
        self.last_logged = None;
    }

    /// Evaluates MPO/IndFlip conditions on startup and on debounced transitions.
    pub(super) fn sample(
        &mut self,
        swap: &IDXGISwapChain3,
        ordinary: bool,
        behind: bool,
        larger: bool,
    ) {
        let should_poll = !self.initial_logged || self.presents.is_multiple_of(EVERY);
        self.presents = self.presents.wrapping_add(1);
        if !should_poll {
            return;
        }
        let stands = [ordinary, behind, larger];
        if !self.initial_logged {
            self.initial_logged = true;
            self.streak = (stands, SURE);
            self.last_logged = Some(stands);
            self.log(swap, stands, true);
            return;
        }
        if self.should_log_transition(stands) {
            self.log(swap, stands, false);
        }
    }

    fn should_log_transition(&mut self, stands: [bool; 3]) -> bool {
        if self.streak.0 != stands {
            self.streak = (stands, 0);
        }
        self.streak.1 = self.streak.1.saturating_add(1).min(SURE);
        if self.streak.1 == SURE && self.last_logged != Some(stands) {
            self.last_logged = Some(stands);
            true
        } else {
            false
        }
    }

    fn log(&self, swap: &IDXGISwapChain3, stands: [bool; 3], startup: bool) {
        let h = Hindered::probe(swap, stands);
        let inhibitors = h.inhibitors();
        let hw_comp_hex = h.hw_comp_flags.map(|f| format!("{f:#x}"));
        tracing::info!(
            startup,
            ordinary = h.ordinary,
            behind = h.behind,
            larger = h.larger,
            overlay_test_mode = ?h.overlay_test_mode,
            supports_overlays = ?h.supports_overlays,
            hw_comp_flags = ?hw_comp_hex,
            mpo_disabled = h.mpo_disabled(),
            no_windowed_plane = h.no_windowed_plane(),
            summary = %format_report(&inhibitors),
            "swap chain: DXGI/MPO composition check"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_debounce_logs_stable_changes_and_ignores_glitches() {
        let mut d = MpoDiagnostics {
            initial_logged: true,
            streak: ([false; 3], SURE),
            last_logged: Some([false; 3]),
            ..Default::default()
        };
        let ordinary = [true, false, false];
        // Single-poll blip must not log.
        assert!(!d.should_log_transition(ordinary));
        assert!(!d.should_log_transition([false; 3]));
        // Two consecutive identical polls log once.
        assert!(!d.should_log_transition(ordinary));
        assert!(d.should_log_transition(ordinary));
        assert!(!d.should_log_transition(ordinary));
        // Reset restores initial startup report.
        d.reset();
        assert!(!d.initial_logged);
        assert_eq!(d.last_logged, None);
    }

    #[test]
    fn hindered_reports_overlay_test_mode_and_plane_flags() {
        let clean = Hindered {
            ordinary: false,
            behind: false,
            larger: false,
            overlay_test_mode: None,
            supports_overlays: Some(true),
            hw_comp_flags: Some(DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED.0 as u32),
        };
        assert!(clean.inhibitors().is_empty());
        assert_eq!(format_report(&clean.inhibitors()), "no known MPO/IndFlip inhibitors");

        let mpo_off = Hindered {
            ordinary: true,
            overlay_test_mode: Some(5),
            hw_comp_flags: Some(0),
            ..clean
        };
        assert!(mpo_off.mpo_disabled());
        assert_eq!(
            mpo_off.inhibitors(),
            ["windowed (not borderless/fullscreen)", "OverlayTestMode=5 disables MPO planes"]
        );

        let no_plane = Hindered {
            ordinary: true,
            overlay_test_mode: Some(0),
            hw_comp_flags: Some(0),
            ..clean
        };
        assert!(!no_plane.mpo_disabled());
        assert!(no_plane.no_windowed_plane());
        assert_eq!(
            no_plane.inhibitors(),
            [
                "windowed (not borderless/fullscreen)",
                "adapter offers no windowed hardware composition plane",
            ]
        );
        // Borderless/fullscreen does not report OverlayTestMode=5 as an inhibitor.
        let borderless = Hindered { ordinary: false, overlay_test_mode: Some(5), ..clean };
        assert!(borderless.inhibitors().is_empty());
    }
}
