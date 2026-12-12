//! #214: DLSS Ray Reconstruction rides out frames without guides/camera
//! (`LARP_RR_HOLD`, default ON) and keeps replaced features for fast return
//! (`LARP_DLSS_KEEP`, default ON on >=10 GB VRAM).
//! Ported from `DropItLikeItsHot` (GPL-3.0-or-later).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(crate) const HOLD_FRAMES: u32 = 30;

pub(crate) fn hold_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_RR_HOLD").map_or(true, |v| v.trim() != "0"))
}

pub(crate) fn keep_cap() -> usize {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("LARP_DLSS_KEEP").map_or(true, |v| v.trim() != "0"));
    cap(on, crate::vendor::own_mb())
}

fn cap(on: bool, own_mb: u32) -> usize {
    usize::from(on && own_mb >= crate::dlssfg::SMALL_CARD_MB)
}

pub(crate) fn put<T>(kept: &mut Vec<T>, item: T, cap: usize) -> Vec<T> {
    kept.push(item);
    let over = kept.len().saturating_sub(cap);
    kept.drain(..over).collect()
}

#[derive(Default)]
pub(crate) struct Hold {
    misses: u32,
    live: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Missed {
    Absorbed(u32),
    Switched(u32),
}

impl Hold {
    pub(crate) fn found(&mut self) {
        self.misses = 0;
    }

    pub(crate) fn evaluated(&mut self) {
        self.live = true;
    }

    pub(crate) fn missed(&mut self, can: bool, on: bool) -> Missed {
        self.misses = self.misses.saturating_add(1);
        if on && can && self.live && self.misses <= HOLD_FRAMES {
            return Missed::Absorbed(self.misses);
        }
        let held = if self.live { self.misses - 1 } else { 0 };
        self.live = false;
        Missed::Switched(held)
    }
}

pub(crate) fn absorbed(why: &str, render: [u32; 2], output: [u32; 2], in_row: u32) {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let count = COUNT.fetch_add(1, Relaxed) + 1;
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
        return;
    }
    *last = Some(Instant::now());
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        in_row,
        since_start = count,
        "DLSS Ray Reconstruction: frame without inputs ({why}) runs on last guides (LARP_RR_HOLD; every 5s)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hold_rides_out_short_gaps_and_switches_on_long_ones() {
        let mut h = Hold::default();
        assert_eq!(h.missed(true, true), Missed::Switched(0));
        h.found();
        h.evaluated();
        assert_eq!(h.missed(true, true), Missed::Absorbed(1));
        h.found();
        for n in 1..=HOLD_FRAMES {
            assert_eq!(h.missed(true, true), Missed::Absorbed(n));
        }
        assert_eq!(h.missed(true, true), Missed::Switched(HOLD_FRAMES));
        assert_eq!(h.missed(true, true), Missed::Switched(0));
    }

    #[test]
    fn kept_features_respect_cap_and_vram_floor() {
        let mut kept = Vec::new();
        assert_eq!(put(&mut kept, 1, 1), Vec::<i32>::new());
        assert_eq!(put(&mut kept, 2, 1), vec![1]);
        assert_eq!(kept, vec![2]);
        assert_eq!(put(&mut kept, 3, 0), vec![2, 3]);
        assert_eq!(cap(true, 12 * 1024), 1);
        assert_eq!(cap(true, 8018), 0);
        assert_eq!(cap(false, 16303), 0);
    }
}
