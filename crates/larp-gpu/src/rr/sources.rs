//! W8A-7 (`Mangrove origin/vir` `RT-SHIMMER-3`): Ray Reconstruction hit-distance bugfix
//! (`+0x40` dword 16 reflection hit distance instead of `+0xE0` dword 56 surface depth) plus
//! `LARP_RR_SOURCES` fallbacks (`34fb51b8` camera + `6d7fe774` opaque/glass hit distances)
//! and `LARP_RR_HIT_FAR` (`65504.0` for sky/missed rays per NVIDIA RR Guide 3.4.9).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::View;

const SWITCH: &str = "LARP_RR_SOURCES";
const RAY: &str = "LARP_RR_HIT_RAY";
const FAR: &str = "LARP_RR_HIT_FAR";

/// Screen probes temporal resolve and byte offset in table 1 holding the camera constants.
pub(crate) const PROBES: &str = "34fb51b8a0312e82";
pub(crate) const PROBES_VIEW: u32 = 0x360;
/// Reflection trace and byte offsets in table 1 holding hit distance & ray words,
/// plus user-data dword index holding path (`0` = opaque surfaces, `1` = glass panes).
pub(crate) const TRACE: &str = "6d7fe7745ab9c6d8";
pub(crate) const TRACE_HIT: u32 = 0x240;
pub(crate) const TRACE_RAYS: u32 = 0x280;
pub(crate) const TRACE_PATH: u32 = 6;

const FILTER_DEPTH: u32 = 0xe0;
const FILTER_HIT: u32 = 0x40;

const CAMERA: u8 = 1;
const HIT: u8 = 2;
const GLASS: u8 = 4;
const GLASS_FRAMES: u64 = 1;

fn parse_bool(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") => default,
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => default,
    }
}

fn parse_sources(value: Option<&str>) -> u8 {
    let Some(raw) = value.map(str::trim) else {
        // Default ON for camera + hit fallbacks when title reflection denoisers are skipped.
        return CAMERA | HIT;
    };
    if raw.is_empty() {
        return CAMERA | HIT;
    }
    let mut bits = 0u8;
    for part in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
        match part.as_str() {
            "0" | "off" | "false" | "none" => return 0,
            "1" | "on" | "true" => bits |= CAMERA | HIT,
            "all" => bits |= CAMERA | HIT | GLASS,
            "camera" => bits |= CAMERA,
            "hit" => bits |= HIT,
            "glass" => bits |= HIT | GLASS,
            _ => {}
        }
    }
    bits
}

/// `LARP_RR_HIT_RAY` (default ON): read `+0x40` (dword 16, true reflection hit distance)
/// from `63381c3250b287fa` instead of `+0xE0` (dword 56, surface depth).
pub(super) fn ray() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bool(std::env::var(RAY).ok().as_deref(), true))
}

/// Byte offset in `63381c3250b287fa` table 1 holding the hit-distance texture.
pub(crate) fn filter_image() -> u32 {
    if ray() { FILTER_HIT } else { FILTER_DEPTH }
}

/// `LARP_RR_HIT_FAR` (default ON): write `65504.0` for sky / missed rays instead of `0.0`
/// per NVIDIA Ray Reconstruction Guide 3.4.9.
pub(crate) fn far() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bool(std::env::var(FAR).ok().as_deref(), true))
}

fn parts() -> u8 {
    static PARTS: OnceLock<u8> = OnceLock::new();
    *PARTS.get_or_init(|| parse_sources(std::env::var(SWITCH).ok().as_deref()))
}

pub(crate) fn camera() -> bool {
    parts() & CAMERA != 0
}

pub(crate) fn hits() -> bool {
    parts() & HIT != 0
}

pub(crate) fn glass() -> bool {
    parts() & GLASS != 0
}

type Noted<T> = Option<(T, u64)>;

#[derive(Default)]
struct Seen {
    resolve: Noted<View>,
    probes: Noted<View>,
    filter: Noted<usize>,
    trace: Noted<usize>,
    glass: Noted<[usize; 2]>,
    opaque: Noted<[usize; 2]>,
    evaluations: u64,
}

static SEEN: Mutex<Seen> = Mutex::new(Seen {
    resolve: None,
    probes: None,
    filter: None,
    trace: None,
    glass: None,
    opaque: None,
    evaluations: 0,
});

fn seen() -> std::sync::MutexGuard<'static, Seen> {
    SEEN.lock().unwrap_or_else(|e| e.into_inner())
}

fn now() -> u64 {
    crate::queue::presented() + 1
}

pub(super) fn evaluation() {
    seen().evaluations += 1;
}

pub(super) fn reset(keep_frame: Option<u64>) {
    let mut s = seen();
    let keep = |f: u64| Some(f) == keep_frame;
    if s.resolve.is_some_and(|(_, f)| !keep(f)) {
        s.resolve = None;
    }
    if s.probes.is_some_and(|(_, f)| !keep(f)) {
        s.probes = None;
    }
    if s.filter.is_some_and(|(_, f)| !keep(f)) {
        s.filter = None;
    }
    if s.trace.is_some_and(|(_, f)| !keep(f)) {
        s.trace = None;
    }
    if keep_frame.is_none() {
        s.glass = None;
        s.opaque = None;
    }
}

pub(super) fn resolve_view(view: View) {
    seen().resolve = Some((view, now()));
}

pub(crate) fn probes_view(words: &[u32]) {
    if !camera() {
        return;
    }
    if let Some(view) = View::of_constants(words) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!("Ray Reconstruction: captured fallback camera from screen probes ({PROBES})");
        }
        seen().probes = Some((view, now()));
    }
}

pub(super) fn filter_hit(resource: usize) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if ray() && !SAID.swap(true, Relaxed) {
        tracing::info!(
            offset = format_args!("+{FILTER_HIT:#x}"),
            "Ray Reconstruction ({RAY}): reading reflection hit distance at +{FILTER_HIT:#x} (fixed from +{FILTER_DEPTH:#x} surface depth)"
        );
    }
    seen().filter = Some((resource, now()));
}

pub(crate) fn trace_path(path: Option<u32>, hit: usize, rays: Option<usize>) {
    if !hits() && !far() && !glass() {
        return;
    }
    let frame = now();
    let mut s = seen();
    match path {
        None | Some(0) => {
            if let Some(rays) = rays
                && far()
                && s.opaque.is_none_or(|o| o.1 != s.evaluations)
            {
                s.opaque = Some(([hit, rays], s.evaluations));
            }
            if hits() && s.trace.is_none_or(|(_, f)| f != frame) {
                s.trace = Some((hit, frame));
            }
        }
        Some(1) if glass() => {
            if let Some(rays) = rays {
                s.glass = Some(([hit, rays], s.evaluations));
            }
        }
        _ => {}
    }
}

/// Resolves the best fresh camera view: primary `71883e40` when fresh, else `34fb51b8` fallback.
pub(super) fn best_view(fresh: &std::ops::RangeInclusive<u64>) -> Option<View> {
    let s = seen();
    if let Some((v, f)) = s.resolve
        && fresh.contains(&f)
    {
        return Some(v);
    }
    if camera()
        && let Some((v, f)) = s.probes
        && fresh.contains(&f)
    {
        return Some(v);
    }
    None
}

/// Resolves the best fresh hit-distance resource: primary `63381c32` (+0x40) when fresh, else `6d7fe774` (+0x240).
pub(super) fn best_hit(fresh: &std::ops::RangeInclusive<u64>) -> Option<usize> {
    let s = seen();
    if let Some((r, f)) = s.filter
        && fresh.contains(&f)
    {
        return Some(r);
    }
    if hits()
        && let Some((r, f)) = s.trace
        && fresh.contains(&f)
    {
        return Some(r);
    }
    None
}

#[allow(dead_code)]
pub(super) fn glass_images() -> Option<[usize; 2]> {
    let s = seen();
    if !glass() {
        return None;
    }
    s.glass
        .filter(|(_, e)| s.evaluations.saturating_sub(*e) <= 1 + GLASS_FRAMES)
        .map(|(pair, _)| pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_hit_defaults_to_0x40() {
        assert_eq!(filter_image(), 0x40);
        assert_eq!(parse_sources(None), CAMERA | HIT);
        assert_eq!(parse_sources(Some("0")), 0);
        assert_eq!(parse_sources(Some("1,glass")), CAMERA | HIT | GLASS);
    }
}
