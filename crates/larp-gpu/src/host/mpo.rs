//! Thin DXGI/DWM COM wrapper over [`larp_d3d12_exec::mpo`] (`NS3-4.4`;
//! originally from `121-cointosser` `render/way.rs`, GPL-3.0-or-later).
//!
//! Pure classification and transition debouncing live in `larp-d3d12-exec::mpo`.

use larp_d3d12_exec::mpo::{
    DXGI_HW_COMP_WINDOWED_FLAG, MpoCondition, MpoTransitionTracker, format_mpo_report,
};
use windows::Win32::Graphics::Dxgi::{
    DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED, IDXGIOutput2, IDXGIOutput6, IDXGISwapChain3,
};
use windows::core::Interface;

const _: () = assert!(
    DXGI_HW_COMP_WINDOWED_FLAG == DXGI_HARDWARE_COMPOSITION_SUPPORT_FLAG_WINDOWED.0 as u32
);

fn probe_condition(swap: &IDXGISwapChain3, [ordinary, behind, larger]: [bool; 3]) -> MpoCondition {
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
    MpoCondition {
        ordinary,
        behind,
        larger,
        overlay_test_mode,
        supports_overlays,
        hw_comp_flags,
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

#[derive(Default)]
pub(super) struct MpoDiagnostics {
    tracker: MpoTransitionTracker,
}

impl MpoDiagnostics {
    /// Forces a fresh report on the next present (called after swap-chain
    /// creation, recreation, or `ResizeBuffers`).
    pub(super) fn reset(&mut self) {
        self.tracker.reset();
    }

    /// Evaluates MPO/IndFlip conditions on startup and on debounced transitions.
    pub(super) fn sample(
        &mut self,
        swap: &IDXGISwapChain3,
        ordinary: bool,
        behind: bool,
        larger: bool,
    ) {
        let stands = [ordinary, behind, larger];
        if let Some(startup) = self.tracker.poll(stands) {
            self.log(swap, stands, startup);
        }
    }

    fn log(&self, swap: &IDXGISwapChain3, stands: [bool; 3], startup: bool) {
        let h = probe_condition(swap, stands);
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
            summary = %format_mpo_report(&inhibitors),
            "swap chain: DXGI/MPO composition check"
        );
    }
}
