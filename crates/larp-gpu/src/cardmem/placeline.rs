//! Opt-in `LARP_PLACE_LINE=<50..=99>` and `LARP_PLACE_MOVE=1` (both default OFF):
//! - `LARP_PLACE_LINE=<percent>`: overrides the card-placement cap (50–99% of budget).
//! - `LARP_PLACE_MOVE=1`: once per frame, migrates actively drawn, read-only PC-memory
//!   copies back into VRAM when room opens under the placement line (up to
//!   `LARP_PLACE_MOVE_MB`, default 64 MiB/frame).
//!
//! Stripped of Gimzzy's 60-frame compare harness and 5 s report thread: zero
//! overhead when unset (one cached load on refusal/mover).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::shadow::Shadow;

/// Explicit `LARP_PLACE_LINE` percentage (50..=99), if set.
pub(crate) fn percent() -> Option<u64> {
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("LARP_PLACE_LINE").unwrap_or_default().trim().to_ascii_lowercase();
        if v.is_empty() || v == "0" || v == "off" {
            return None;
        }
        match v.trim_end_matches('%').parse::<u64>() {
            Ok(p) if (50..=99).contains(&p) => {
                tracing::info!("LARP_PLACE_LINE={p}%: overriding copy card-placement ceiling");
                Some(p)
            }
            _ => {
                tracing::warn!("LARP_PLACE_LINE={v:?} is not a percent in 50..=99; ignored");
                None
            }
        }
    })
}

/// Opt-in `LARP_PLACE_MOVE=1` per-frame migration budget in bytes (`LARP_PLACE_MOVE_MB`, default 64).
pub(crate) fn move_bytes() -> Option<u64> {
    static SET: OnceLock<Option<u64>> = OnceLock::new();
    *SET.get_or_init(|| {
        let v = std::env::var("LARP_PLACE_MOVE").unwrap_or_default();
        if !matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true") {
            return None;
        }
        let mb = std::env::var("LARP_PLACE_MOVE_MB")
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok())
            .filter(|&mb| (1..=1024).contains(&mb))
            .unwrap_or(64);
        tracing::info!(
            mb,
            "LARP_PLACE_MOVE=1: migrating active read-only PC copies to VRAM when room opens"
        );
        Some(mb << 20)
    })
}

#[inline]
pub(crate) fn move_on() -> bool {
    move_bytes().is_some()
}

/// Per-copy refusal mark, zero-cost when `LARP_PLACE_MOVE` is off.
pub(crate) struct Mark {
    refused: AtomicU8,
    bytes: AtomicU64,
    frame: AtomicU64,
    written: AtomicBool,
}

impl Mark {
    pub(crate) const fn new() -> Mark {
        Mark {
            refused: AtomicU8::new(0),
            bytes: AtomicU64::new(0),
            frame: AtomicU64::new(0),
            written: AtomicBool::new(false),
        }
    }

    #[inline]
    pub(crate) fn refused(&self, bytes: u64) {
        if move_on() {
            self.bytes.store(bytes, Relaxed);
            self.refused.store(1, Relaxed);
        }
    }

    #[inline]
    pub(crate) fn marked(&self) -> bool {
        self.refused.load(Relaxed) != 0
    }

    #[inline]
    pub(crate) fn asked(&self) {
        if self.refused.load(Relaxed) != 0 {
            let frame = crate::frame::current() + 1;
            if self.frame.load(Relaxed) != frame {
                self.frame.store(frame, Relaxed);
            }
        }
    }

    #[inline]
    pub(crate) fn wrote(&self) {
        if self.refused.load(Relaxed) != 0 {
            self.written.store(true, Relaxed);
        }
    }
}

impl Default for Mark {
    fn default() -> Mark {
        Mark::new()
    }
}

static REFUSED_COPIES: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());
static LAST_MOVED_SPAN: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static BACK_OFF: AtomicU64 = AtomicU64::new(0);

/// Tracks a copy that fell back to PC memory so `mover()` can promote it later.
pub(crate) fn note(copy: &Arc<Shadow>) {
    if !copy.place.marked() || !move_on() {
        return;
    }
    let frame = crate::frame::current();
    let (start, len) = copy.span();
    {
        let mut recent = LAST_MOVED_SPAN.lock().unwrap_or_else(|e| e.into_inner());
        recent.retain(|&(_, _, at)| frame.saturating_sub(at) < 30);
        if recent.iter().any(|&(s, l, _)| (s, l) == (start, len)) {
            // Re-refused right after moving: back off 120 frames to avoid thrash.
            BACK_OFF.store(frame + 120, Relaxed);
        }
    }
    REFUSED_COPIES.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(copy));
}

/// Called once per frame from `shadow::let_go_idle`: lets go of active,
/// read-only PC copies when room opens under the placement cap so the next
/// use re-creates them in VRAM.
pub(crate) fn mover() {
    let Some(most) = move_bytes() else { return };
    let frame = crate::frame::current();
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    if LAST.swap(frame, Relaxed) == frame {
        return;
    }
    if frame < BACK_OFF.load(Relaxed) {
        return;
    }
    let Some(f) = super::figures() else { return };
    let cap = super::effective_placeable_cap(f.budget);
    let mut room = cap.saturating_sub(f.used + super::placed_since()).min(most);
    if room == 0 {
        return;
    }
    let candidates: Vec<Arc<Shadow>> = {
        let mut all = REFUSED_COPIES.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|w| w.strong_count() > 0);
        all.iter()
            .filter_map(Weak::upgrade)
            .filter(|s| {
                let last = s.place.frame.load(Relaxed);
                last != 0 && last + 2 > frame
            })
            .collect()
    };
    let mut moved_spans = Vec::new();
    for copy in candidates {
        if copy.place.written.load(Relaxed) || copy.writes_pending() {
            continue;
        }
        let bytes = copy.place.bytes.load(Relaxed);
        if bytes == 0 || bytes > room {
            continue;
        }
        if !crate::shadow::place_can_move(&copy, bytes) {
            continue;
        }
        if crate::shadow::place_move(&copy) {
            room -= bytes;
            let (s, l) = copy.span();
            moved_spans.push((s, l, frame));
            crate::host::retire_release(0, copy);
        }
    }
    if !moved_spans.is_empty() {
        LAST_MOVED_SPAN.lock().unwrap_or_else(|e| e.into_inner()).extend(moved_spans);
    }
}
