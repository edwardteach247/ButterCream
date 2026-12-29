//! Runaway pipeline-compile detector and 2-strike `warm-bad.txt` quarantine
//! (`Q-2.2`, adapted from `72-kittygasm-mogasmic e1b4195f2`, GPL-3.0-or-later).
//!
//! Tracks active pipeline compiles on background workers / title threads. Any
//! single compile running past [`RUNAWAY_HOLD`] (30 s), or growing process
//! private commit by >= [`RUNAWAY_COMMIT_GROWTH`] (2 GiB) while it is the only
//! active compile, records at most one strike against that pipeline key and
//! raises [`HOLD_ACTIVE`] so speculative warmup backs off immediately. When
//! multiple compiles run concurrently, process-wide commit growth is not
//! attributed to individual shaders (preventing 18-worker boot allocations from
//! quarantining innocent pipelines); instead, a higher shared threshold
//! (`min(2 GiB * N, 6 GiB)`) raises [`HOLD_ACTIVE`] without striking any key.
//! Two strikes across distinct compiles persist the key into `warm-bad.txt`
//! (under the shader cache directory) so warm startup stops hanging/OOMing on it.
//!
//! Coordinator stitch hooks in `pipeline/make.rs`:
//! - Call `let _g = crate::pipeline::host::runaway::begin(key, about);` around `CreateGraphicsPipelineState`/`CreateComputePipelineState`.
//! - Call `crate::pipeline::host::runaway::should_skip_warm(key)` before speculative warmup compiles.
//! - Call `crate::pipeline::host::runaway::check_active(now, now_private_bytes)` from the watchdog/housekeeping tick.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Compile wall-time threshold triggering a runaway hold (30 s).
pub(crate) const RUNAWAY_HOLD: Duration = Duration::from_secs(30);
/// Per-compile private commit growth threshold when running solo (2 GiB).
pub(crate) const RUNAWAY_COMMIT_GROWTH: u64 = 2 << 30;
/// Cap on shared process-wide commit growth threshold when multiple compiles overlap (6 GiB).
/// Prevents 16–18 concurrent cold workers (~180–330 MiB each) from tripping false holds
/// while still backing off speculative warmup on a genuine multi-worker memory spike.
pub(crate) const RUNAWAY_MULTI_COMMIT_HOLD: u64 = 6 << 30;
/// Strikes (across distinct compiles) required before persisting a key to `warm-bad.txt`.
pub(crate) const BAD_STRIKE_LIMIT: u32 = 2;

struct Running {
    id: u64,
    began: Instant,
    start_private: u64,
    key: String,
    about: String,
    flagged: bool,
    strike_recorded: bool,
    hold_logged: bool,
}

#[derive(Default)]
struct State {
    running: Vec<Running>,
    strikes: HashMap<String, u32>,
    bad: HashMap<String, u32>,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static HOLD_ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

/// Guard returned by [`begin`]; automatically removes the compile from tracking on drop.
pub(crate) struct Compiling {
    id: u64,
}

impl Drop for Compiling {
    fn drop(&mut self) {
        let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
        s.running.retain(|r| r.id != self.id);
        HOLD_ACTIVE.store(s.running.iter().any(|r| r.flagged), Ordering::Release);
    }
}

/// Registers an active pipeline compile for runaway wall-time / memory monitoring.
pub(crate) fn begin(key: String, about: String, start_private: u64) -> Compiling {
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    s.running.push(Running {
        id,
        began: Instant::now(),
        start_private,
        key,
        about,
        flagged: false,
        strike_recorded: false,
        hold_logged: false,
    });
    Compiling { id }
}

/// Removes active compile entry/entries for a worker thread parked permanently by
/// `LARP_COMPILER_GUARD` (whose `Compiling::drop` never executes), recomputing
/// [`HOLD_ACTIVE`] immediately so a single driver compiler crash cannot wedge
/// speculative pipeline warmup off for the remainder of the session.
pub(crate) fn abandon(key: &str) {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    let before = s.running.len();
    s.running.retain(|r| r.key != key);
    if s.running.len() != before {
        HOLD_ACTIVE.store(s.running.iter().any(|r| r.flagged), Ordering::Release);
    }
}

/// Returns `true` when any compile currently exceeds [`RUNAWAY_HOLD`] or [`RUNAWAY_COMMIT_GROWTH`].
#[inline]
pub(crate) fn hold_active() -> bool {
    HOLD_ACTIVE.load(Ordering::Acquire)
}

/// Returns the process-wide commit-growth threshold for `concurrent` overlapping compiles.
#[inline]
pub(crate) fn commit_hold_threshold(concurrent: usize) -> u64 {
    let n = concurrent.max(1) as u64;
    RUNAWAY_COMMIT_GROWTH
        .saturating_mul(n)
        .min(RUNAWAY_MULTI_COMMIT_HOLD)
}

/// Evaluates a single compile against the runaway wall-time and commit-growth thresholds.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn is_runaway(elapsed: Duration, start_private: u64, now_private: u64) -> bool {
    elapsed >= RUNAWAY_HOLD || now_private.saturating_sub(start_private) >= RUNAWAY_COMMIT_GROWTH
}

/// Checks all active compiles and records strikes / persists newly quarantined keys.
///
/// Each active compile can emit **at most one** strike (on the first poll that
/// attributes a runaway wall-time or solo commit spike to it) so repeated polls
/// during a single slow compile never trip the 2-strike cross-run quarantine.
/// When multiple compiles overlap (`concurrent > 1`), process-wide commit growth
/// only raises [`HOLD_ACTIVE`] above [`commit_hold_threshold`] without attributing
/// strikes to innocent concurrent shaders.
pub(crate) fn check_active(now: Instant, now_private: u64) -> Vec<String> {
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    let concurrent = s.running.len().max(1);
    let multi_commit_thresh = commit_hold_threshold(concurrent);
    let mut to_strike = Vec::new();
    let mut unattributed_holds = Vec::new();
    let mut any_hold = false;
    for r in &mut s.running {
        let elapsed = now.saturating_duration_since(r.began);
        let growth = now_private.saturating_sub(r.start_private);
        let time_runaway = elapsed >= RUNAWAY_HOLD;
        let solo_commit_runaway = concurrent == 1 && growth >= RUNAWAY_COMMIT_GROWTH;
        let shared_commit_spike = concurrent > 1 && growth >= multi_commit_thresh;

        if time_runaway || solo_commit_runaway {
            r.flagged = true;
            any_hold = true;
            if !r.strike_recorded {
                r.strike_recorded = true;
                r.hold_logged = true;
                to_strike.push((r.key.clone(), r.about.clone(), elapsed, growth));
            }
        } else if shared_commit_spike {
            r.flagged = true;
            any_hold = true;
            if !r.hold_logged {
                r.hold_logged = true;
                unattributed_holds.push((r.key.clone(), r.about.clone(), elapsed, growth));
            }
        }
    }
    let mut newly_bad = Vec::new();
    for (key, about, elapsed, growth) in to_strike {
        let count = s.strikes.entry(key.clone()).or_insert(0);
        *count = count.saturating_add(1);
        let strikes = *count;
        if strikes >= BAD_STRIKE_LIMIT {
            s.bad.insert(key.clone(), strikes);
            if strikes == BAD_STRIKE_LIMIT {
                newly_bad.push(key.clone());
            }
        }
        tracing::warn!(
            pipeline = %key,
            about = %about,
            elapsed_ms = elapsed.as_millis() as u64,
            commit_growth_mb = growth >> 20,
            concurrent,
            strikes,
            "pipeline runaway compile hold (>30 s or solo +2 GiB commit)"
        );
    }
    for (key, about, elapsed, growth) in unattributed_holds {
        tracing::warn!(
            pipeline = %key,
            about = %about,
            elapsed_ms = elapsed.as_millis() as u64,
            commit_growth_mb = growth >> 20,
            concurrent,
            attributed = false,
            "pipeline shared commit spike hold (no strike; multiple compiles overlapping)"
        );
    }
    HOLD_ACTIVE.store(any_hold, Ordering::Release);
    newly_bad
}

/// Returns whether speculative warmup should skip `key` (`>= 2` runaway strikes).
pub(crate) fn should_skip_warm(key: &str) -> bool {
    state()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .bad
        .get(key)
        .is_some_and(|&n| n >= BAD_STRIKE_LIMIT)
}

/// Parses `warm-bad.txt` lines (`<key>` or `<key>\t<strikes>`), ignoring blanks/comments.
pub(crate) fn parse_warm_bad(text: &str) -> HashMap<String, u32> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let strikes = parts
            .next()
            .and_then(|n| n.parse::<u32>().ok())
            .unwrap_or(BAD_STRIKE_LIMIT)
            .max(1);
        out.insert(key.to_owned(), strikes);
    }
    out
}

/// Formats `bad` entries deterministically for `warm-bad.txt`.
pub(crate) fn format_warm_bad(entries: &HashMap<String, u32>) -> String {
    let mut keys: Vec<_> = entries.iter().collect();
    keys.sort_by_key(|(k, _)| *k);
    let mut out = String::from("# Pipelines quarantined after >=2 runaway compiles (>30s or +2GiB)\n");
    for (k, n) in keys {
        out.push_str(&format!("{k}\t{n}\n"));
    }
    out
}

/// Loads `warm-bad.txt` into the in-memory quarantine table (fails soft if absent).
pub(crate) fn load_warm_bad_file(path: &Path) -> usize {
    let Ok(text) = std::fs::read_to_string(path) else {
        return 0;
    };
    let parsed = parse_warm_bad(&text);
    let n = parsed.len();
    let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
    for (k, count) in parsed {
        s.strikes.entry(k.clone()).and_modify(|v| *v = (*v).max(count)).or_insert(count);
        if count >= BAD_STRIKE_LIMIT {
            s.bad.insert(k, count);
        }
    }
    n
}

/// Atomically writes `warm-bad.txt` when any key reached [`BAD_STRIKE_LIMIT`].
pub(crate) fn save_warm_bad_file(path: &Path) -> std::io::Result<()> {
    let body = {
        let s = state().lock().unwrap_or_else(|e| e.into_inner());
        if s.bad.is_empty() {
            return Ok(());
        }
        format_warm_bad(&s.bad)
    };
    let tmp = path.with_extension("txt.tmp");
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runaway_thresholds_and_two_strike_warm_bad_roundtrip() {
        assert!(!is_runaway(Duration::from_secs(29), 0, (2 << 30) - 1));
        assert!(is_runaway(Duration::from_secs(30), 0, 0));
        assert!(is_runaway(Duration::from_secs(1), 4 << 30, 6 << 30));

        let mut map = HashMap::new();
        map.insert("pso_b".to_owned(), 2u32);
        map.insert("pso_a".to_owned(), 3u32);
        let text = format_warm_bad(&map);
        let parsed = parse_warm_bad(&text);
        assert_eq!(parsed, map);
        assert_eq!(parse_warm_bad("# comment\n\npso_x\n").get("pso_x"), Some(&BAD_STRIKE_LIMIT));
    }

    #[test]
    fn abandon_clears_parked_hold_and_newly_bad_fires_once() {
        let key = "parked_guard_test_pso";
        // Simulate a thread parked inside `LARP_COMPILER_GUARD` whose `Compiling::drop` never runs.
        let guard1 = begin(key.to_owned(), "compute test".to_owned(), 100);
        std::mem::forget(guard1);

        let now = Instant::now() + RUNAWAY_HOLD;
        // Repeated polls of the SAME compile emit at most 1 strike (never quarantine on Run 1).
        assert!(check_active(now, 100).is_empty());
        assert!(hold_active());
        assert!(!should_skip_warm(key));
        assert!(check_active(now + Duration::from_secs(2), 100).is_empty());
        assert!(hold_active());
        assert!(!should_skip_warm(key));

        // `abandon(key)` clears leaked entry & `HOLD_ACTIVE` immediately.
        abandon(key);
        assert!(!hold_active());
        assert!(check_active(now, 100).is_empty());

        // A SECOND distinct compile exceeding RUNAWAY_HOLD hits strike 2 and emits `newly_bad` once.
        let guard2 = begin(key.to_owned(), "compute test".to_owned(), 100);
        let now2 = Instant::now() + RUNAWAY_HOLD;
        assert_eq!(check_active(now2, 100), vec![key.to_owned()]);
        assert!(should_skip_warm(key));
        assert!(check_active(now2 + Duration::from_secs(2), 100).is_empty());
        assert!(hold_active());
        drop(guard2);
        assert!(!hold_active());
    }

    #[test]
    fn concurrent_commit_growth_does_not_quarantine_innocent_shaders() {
        assert_eq!(commit_hold_threshold(1), RUNAWAY_COMMIT_GROWTH);
        assert_eq!(commit_hold_threshold(2), 4 << 30);
        assert_eq!(commit_hold_threshold(18), RUNAWAY_MULTI_COMMIT_HOLD);

        let k1 = "concurrent_boot_a";
        let k2 = "concurrent_boot_b";
        let k3 = "concurrent_boot_c";
        let g1 = begin(k1.to_owned(), "compute a".to_owned(), 1 << 30);
        let g2 = begin(k2.to_owned(), "compute b".to_owned(), 1 << 30);
        let g3 = begin(k3.to_owned(), "compute c".to_owned(), 1 << 30);

        // +3.2 GiB process-wide growth across 3 overlapping boot compiles stays below 6 GiB.
        let now = Instant::now() + Duration::from_secs(2);
        assert!(check_active(now, (1 << 30) + (3300 << 20)).is_empty());
        assert!(!hold_active());
        assert!(!should_skip_warm(k1));

        // +6.5 GiB raises HOLD_ACTIVE to pause speculative warmup, with zero false strikes.
        assert!(check_active(now, (1 << 30) + (6600 << 20)).is_empty());
        assert!(hold_active());
        assert!(!should_skip_warm(k1));
        assert!(!should_skip_warm(k2));
        assert!(!should_skip_warm(k3));
        assert!(check_active(now + Duration::from_secs(1), (1 << 30) + (6600 << 20)).is_empty());
        assert!(!should_skip_warm(k1));

        drop(g1);
        drop(g2);
        drop(g3);
        assert!(!hold_active());
    }
}
