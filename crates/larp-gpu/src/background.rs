//! `LARP_D3D12_BACKGROUND` (off by default; `=1` leaves the runtime's
//! background shader compilation as it is): switches off D3D12's
//! "D3D Background Thread" re-compilation via
//! `ID3D12Device6::SetBackgroundProcessingMode` so it cannot consume
//! 30-150 ms/frame of CPU after pipelines load.
//! Ported from `05-larp-dilih` / `09-darner` (GPL-3.0-or-later).

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK, D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
    ID3D12Device, ID3D12Device6,
};
use windows::core::Interface;

/// Called once the host device is made.
pub(crate) fn at_device(device: &ID3D12Device) {
    let keep = std::env::var("LARP_D3D12_BACKGROUND").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    });
    if keep {
        tracing::info!(
            "the runtime's background shader work is left as it is (LARP_D3D12_BACKGROUND=1)"
        );
        return;
    }
    let Ok(device6) = device.cast::<ID3D12Device6>() else {
        tracing::warn!(
            "LARP_D3D12_BACKGROUND: the device has no ID3D12Device6; background work left as it is"
        );
        crate::bgidle::start(true);
        return;
    };
    // SAFETY: a plain device setting; no event or out value.
    let set = unsafe {
        device6.SetBackgroundProcessingMode(
            D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
            D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
            None,
            None,
        )
    };
    let still_runs = set.is_err();
    tracing::info!(
        ok = set.is_ok(),
        "the runtime's background shader work is switched off, off by default (LARP_D3D12_BACKGROUND=1 turns it back on)"
    );
    crate::bgidle::start(still_runs);
}
