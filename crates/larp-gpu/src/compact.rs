//! Opt-in video-memory chunk heap compaction (`LARP_CHUNK_COMPACT=1`, off by
//! default; port of `larpcity/larp#5692` & `Mangrove VIr c9bf210`, GPL-3.0).
//!
//! When off (the default), nothing here runs and zero compaction overhead is
//! incurred. When enabled (`LARP_CHUNK_COMPACT=1`):
//! - `crate::pieces` defaults sparse geometry chunk size to 1 MiB (unless
//!   `LARP_GEOMETRY_CHUNK_MB` is explicitly set) and prefers free runs inside
//!   already-mapped chunks (`held_fit`).
//! - `crate::sparse::moves` compacts fragmented `Kind::CardGeometry` heaps on
//!   the graphics queue behind both copy queues and signals `tiles_fence`.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

fn parse_on(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// `LARP_CHUNK_COMPACT` (read once; default OFF).
pub(crate) fn chunks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_on(std::env::var("LARP_CHUNK_COMPACT").ok().as_deref()))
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
    fn chunk_compaction_is_off_by_default() {
        assert!(!parse_on(None));
        assert!(!parse_on(Some("0")));
        assert!(!parse_on(Some("off")));
        assert!(parse_on(Some("1")));
        assert!(parse_on(Some("true")));
    }
}
