//! Video-memory chunk heap compaction (port of `larpcity/larp#5692` &
//! `Mangrove VIr c9bf210`, GPL-3.0).
//!
//! Default-ON on `tight_vram` (`<= 8.5 GiB`; e.g. RTX 5060 / 5060 Ti / GTX 1080 8 GB)
//! and `ultra_low_vram` (`<= 4.5 GiB` budget; e.g. GTX 970M 3 GB) GPUs via
//! `crate::sparse::moves` (`4 MiB` cap every `16` frames, without enabling
//! `pieces::held_fit`); `LARP_CHUNK_COMPACT=0` is the 1-release burn-in
//! kill-switch and `LARP_CHUNK_COMPACT=1` opts in on other GPUs (also enabling
//! `pieces::held_fit` unless `LARP_PIECES_HELD_FIT=0`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

fn parse_tristate(val: Option<&str>) -> Option<bool> {
    match val.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn decide_chunks(env: Option<bool>, tight_dxr_vram: bool, ultra_low_vram: bool) -> bool {
    env.unwrap_or(tight_dxr_vram || ultra_low_vram)
}

fn env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_tristate(std::env::var("LARP_CHUNK_COMPACT").ok().as_deref()))
}

/// True only when the user explicitly passed `LARP_CHUNK_COMPACT=1` (preserves
/// legacy opt-in coupling to `pieces::held_fit` without turning it on for the
/// `tight_dxr_vram` / `ultra_low_vram` defaults, where `held_fit` regressed
/// load time and pinning or was neutral while compaction carried the win).
pub(crate) fn chunks_explicit_on() -> bool {
    env_override() == Some(true)
}

/// `LARP_CHUNK_COMPACT` (default-ON on `tight_dxr_vram` `<= 8.5 GiB` DXR and
/// `ultra_low_vram` `<= 4.5 GiB` GPUs; `=0` kill-switch disables, `=1` opts in
/// on larger/non-DXR GPUs). Does not latch before `cardmem`/`Host` initialize
/// so tier detection is exact.
pub(crate) fn chunks() -> bool {
    if let Some(v) = env_override() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let cached = crate::cardmem::cached_figures();
    let host_ready = crate::host::host_if_initialized().is_some();
    if !host_ready {
        return false;
    }
    let figs = cached.or_else(crate::cardmem::figures);
    if figs.is_none_or(|f| f.budget == 0) || !crate::cardmem::tier_budget_ready() {
        return false;
    }
    *ON.get_or_init(|| {
        let tight_dxr = crate::heaps::is_tight_dxr_vram();
        let tight = crate::heaps::is_tight_vram();
        let ultra = figs.is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
        let on = decide_chunks(None, tight, ultra);
        if on {
            let tier = match (tight_dxr, tight, ultra) {
                (true, _, true) => "tight_dxr_vram+ultra_low_vram",
                (true, _, false) => "tight_dxr_vram",
                (false, true, false) => "tight_vram",
                (false, _, true) => "ultra_low_vram",
                (false, false, false) => unreachable!(),
            };
            tracing::info!(
                tier,
                "compact: sparse chunk compaction enabled (4 MiB / every 16 frames; LARP_CHUNK_COMPACT=0 disables)"
            );
        }
        on
    })
}

/// Compaction look timing counters.
pub(crate) struct Part {
    looks: AtomicU64,
    ns: AtomicU64,
    worst_ns: AtomicU64,
}

impl Part {
    const fn new() -> Self {
        Self {
            looks: AtomicU64::new(0),
            ns: AtomicU64::new(0),
            worst_ns: AtomicU64::new(0),
        }
    }

    pub(crate) fn looked(&self, from: Instant, whole: bool) {
        let ns = from.elapsed().as_nanos() as u64;
        self.looks.fetch_add(u64::from(whole), Relaxed);
        self.ns.fetch_add(ns, Relaxed);
        self.worst_ns.fetch_max(ns, Relaxed);
    }

    fn words(&self) -> String {
        let ms = |ns: u64| ns as f64 / 1e6;
        format!(
            "{} looks, {:.1} ms in all, the longest {:.2} ms",
            self.looks.load(Relaxed),
            ms(self.ns.load(Relaxed)),
            ms(self.worst_ns.swap(0, Relaxed))
        )
    }
}

pub(crate) static CHUNKS: Part = Part::new();

const EVERY: Duration = Duration::from_secs(5);

fn due(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|at| now.duration_since(at) < EVERY) {
        return false;
    }
    *last = Some(now);
    true
}

/// Periodic compaction telemetry line (no-op when `LARP_CHUNK_COMPACT` is off).
pub(crate) fn tick(frame: u64) {
    if !chunks() {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    if FRAME.swap(frame, Relaxed) == frame {
        return;
    }
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let Ok(mut last) = LAST.try_lock() else { return };
    if due(&mut last, Instant::now()) {
        line();
    }
}

fn line() {
    let mb = |b: u64| b >> 20;
    let card = crate::cardmem::cached_figures().map_or_else(
        || String::from("card use not known"),
        |f| format!("card {} of {} MB (target {})", mb(f.used), mb(f.budget), mb(f.target())),
    );
    let [moved, bytes] = crate::sparse::moved();
    let [_, movable, fixed] = crate::heaps::card_census();
    let chunks_msg = format!(
        "{}; {moved} chunks moved ({} MB), {} heaps given back; {} movable heaps with {} MB free, {} fixed with {} MB free",
        CHUNKS.words(),
        mb(bytes),
        crate::heaps::tile_heaps_gone(),
        movable[0],
        mb(movable[1]),
        fixed[0],
        mb(fixed[1]),
    );
    tracing::info!(%card, chunks = %chunks_msg, "heap compaction");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_is_said_every_few_seconds_not_every_frame() {
        let start = Instant::now();
        let mut last = None;
        let said = (0..600)
            .filter(|i| due(&mut last, start + Duration::from_micros(16_667) * *i))
            .count();
        assert_eq!(said, 2);
    }

    #[test]
    fn chunk_compaction_defaults_on_for_tight_dxr_and_ultra_low_vram() {
        assert_eq!(parse_tristate(None), None);
        assert_eq!(parse_tristate(Some("0")), Some(false));
        assert_eq!(parse_tristate(Some("off")), Some(false));
        assert_eq!(parse_tristate(Some("1")), Some(true));
        assert_eq!(parse_tristate(Some("true")), Some(true));
        assert!(!decide_chunks(None, false, false));
        assert!(decide_chunks(None, true, false));
        assert!(decide_chunks(None, false, true));
        assert!(decide_chunks(None, true, true));
        assert!(!decide_chunks(Some(false), true, true));
        assert!(decide_chunks(Some(true), false, false));
    }
}
