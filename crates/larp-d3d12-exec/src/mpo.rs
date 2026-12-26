//! Pure-Rust DXGI/MPO hardware-composition diagnostics and transition debouncing
//! (extracted from `larp-gpu::host::mpo`, `NS3-4.4`; originally from
//! `121-cointosser` `render/way.rs`, GPL-3.0-or-later).
//!
//! Zero `windows` COM dependencies: `larp-gpu::host::mpo` performs the DXGI and
//! registry queries and delegates classification and debouncing here.

/// Poll window/MPO status once every `MPO_POLL_EVERY` presents after the startup report.
const MPO_POLL_EVERY: u32 = 120;
/// Require `MPO_DEBOUNCE_SURE` consecutive identical polls before logging a
/// transition so transient alt-tab blips do not spam the log.
const MPO_DEBOUNCE_SURE: u32 = 2;
/// `HKLM\SOFTWARE\Microsoft\Windows\Dwm\OverlayTestMode` value disabling MPO planes.
const MPO_OVERLAY_TEST_MODE_DISABLED: u32 = 5;

/// `DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED` bit value (`0x2`).
/// Verified at compile time against the Windows SDK constant in `larp-gpu::host::mpo`.
pub const DXGI_HW_COMP_WINDOWED_FLAG: u32 = 0x2;

/// Observed window and DXGI/DWM inputs governing MPO / Independent Flip availability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpoCondition {
    pub ordinary: bool,
    pub behind: bool,
    pub larger: bool,
    pub overlay_test_mode: Option<u32>,
    pub supports_overlays: Option<bool>,
    pub hw_comp_flags: Option<u32>,
}

impl MpoCondition {
    /// True when DWM `OverlayTestMode` is set to `5` (MPO planes globally disabled).
    #[inline]
    pub const fn mpo_disabled(self) -> bool {
        matches!(self.overlay_test_mode, Some(MPO_OVERLAY_TEST_MODE_DISABLED))
    }

    /// True when the adapter reports no windowed hardware composition plane.
    #[inline]
    pub const fn no_windowed_plane(self) -> bool {
        if let Some(flags) = self.hw_comp_flags {
            return flags & DXGI_HW_COMP_WINDOWED_FLAG == 0;
        }
        matches!(self.supports_overlays, Some(false))
    }

    /// Returns human-readable descriptions of every active MPO / IndFlip inhibitor.
    pub fn inhibitors(self) -> Vec<&'static str> {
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
}

/// Formats an MPO / Independent Flip diagnostic summary from [`MpoCondition::inhibitors`].
pub fn format_mpo_report(inhibitors: &[&str]) -> String {
    if inhibitors.is_empty() {
        "no known MPO/IndFlip inhibitors".into()
    } else {
        format!("possible composed flip (MPO/IndFlip inhibited): {}", inhibitors.join(", "))
    }
}

/// Debounced startup/transition tracker for window MPO status polls.
#[derive(Clone, Debug, Default)]
pub struct MpoTransitionTracker {
    presents: u32,
    initial_logged: bool,
    streak: ([bool; 3], u32),
    last_logged: Option<[bool; 3]>,
}

impl MpoTransitionTracker {
    /// Forces a fresh startup report on the next [`Self::poll`] call (called after
    /// swap-chain creation, recreation, or `ResizeBuffers`).
    pub fn reset(&mut self) {
        self.presents = 0;
        self.initial_logged = false;
        self.streak = ([false; 3], 0);
        self.last_logged = None;
    }

    /// Advances the poll counter and returns `Some(true)` on the initial startup
    /// report, `Some(false)` on a debounced state transition, or `None` otherwise.
    pub fn poll(&mut self, stands: [bool; 3]) -> Option<bool> {
        let should_poll = !self.initial_logged || self.presents.is_multiple_of(MPO_POLL_EVERY);
        self.presents = self.presents.wrapping_add(1);
        if !should_poll {
            return None;
        }
        if !self.initial_logged {
            self.initial_logged = true;
            self.streak = (stands, MPO_DEBOUNCE_SURE);
            self.last_logged = Some(stands);
            return Some(true);
        }
        self.should_log_transition(stands).then_some(false)
    }

    fn should_log_transition(&mut self, stands: [bool; 3]) -> bool {
        if self.streak.0 != stands {
            self.streak = (stands, 0);
        }
        self.streak.1 = self.streak.1.saturating_add(1).min(MPO_DEBOUNCE_SURE);
        if self.streak.1 == MPO_DEBOUNCE_SURE && self.last_logged != Some(stands) {
            self.last_logged = Some(stands);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transition_debounce_logs_stable_changes_and_ignores_glitches() {
        let mut d = MpoTransitionTracker {
            initial_logged: true,
            streak: ([false; 3], MPO_DEBOUNCE_SURE),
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
        assert_eq!(d.poll([false; 3]), Some(true));
        assert_eq!(d.poll(ordinary), None);
    }

    #[test]
    fn condition_reports_overlay_test_mode_and_plane_flags() {
        let clean = MpoCondition {
            ordinary: false,
            behind: false,
            larger: false,
            overlay_test_mode: None,
            supports_overlays: Some(true),
            hw_comp_flags: Some(DXGI_HW_COMP_WINDOWED_FLAG),
        };
        assert!(clean.inhibitors().is_empty());
        assert_eq!(format_mpo_report(&clean.inhibitors()), "no known MPO/IndFlip inhibitors");

        let mpo_off = MpoCondition {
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

        let no_plane = MpoCondition {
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
        let borderless = MpoCondition { ordinary: false, overlay_test_mode: Some(5), ..clean };
        assert!(borderless.inhibitors().is_empty());
    }
}
