//! Retired compatibility stub for legacy unsigned `kgnr.dll` neural rendering (`NS3-4.4`).
//!
//! Superseded by official signed `dlss_nr*` (`crate::dlssnr`). Zero `LoadLibraryExW`,
//! zero `kgnr.dll`, zero `LARP_NR` loading, zero `unsafe`. This stub remains solely until
//! `crates/larp-hle` and `crates/larp-game/src/settings.rs` remove their `nr_*` references.

use std::path::PathBuf;

/// Always `false`: legacy unsigned `kgnr.dll` loading has been retired.
#[inline]
pub fn is_loaded() -> bool {
    false
}

/// Always `false`: legacy unsigned `kgnr.dll` loading has been retired.
#[inline]
pub fn live_enabled() -> bool {
    false
}

/// No-op: legacy unsigned `kgnr.dll` loading has been retired.
#[inline]
pub fn set_live_enabled(_on: bool) {}

/// Always `false`: legacy unsigned `kgnr.dll` loading has been retired.
#[inline]
pub fn toggle_live() -> bool {
    false
}

/// Always `None`: legacy unsigned `kgnr.dll` loading has been retired.
#[inline]
pub fn ini_path() -> Option<PathBuf> {
    None
}
