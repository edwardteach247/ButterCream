//! Rolling N-run `drawn-recent.txt` preload cap (`122-pandik` `b4a573f`, `FN2-GFX.4` Part 2).
//!
//! Keeps startup PSO preload RAM bounded across months of play by preloading only
//! graphics pipelines drawn within the last `LARP_RECENT_RUNS` counted runs
//! (default `8`; `=0` disables the cap and preloads all `used-pipelines.txt` keys).
//!
//! Runs drawing fewer than [`ENOUGH`] pipelines (e.g., menu-only exits or early
//! crashes) do not advance the run counter, so valid gameplay runs are never aged
//! out prematurely. Updates are written atomically via temp file + `sync_data()` +
//! `rename()` and pruned to the active rolling window so `drawn-recent.txt` never
//! grows unbounded.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

pub(crate) const FILE: &str = "drawn-recent.txt";
/// Default rolling run window (`LARP_RECENT_RUNS`).
pub(crate) const DEFAULT_RECENT_RUNS: u32 = 8;
/// Minimum distinct graphics pipelines a run must draw to count toward the rolling window.
const ENOUGH: usize = 300;

static TOTAL_IN: AtomicU64 = AtomicU64::new(0);
static KEPT: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static LAST_RUN: AtomicU32 = AtomicU32::new(0);

/// Parses `LARP_RECENT_RUNS`: unset/invalid defaults to [`DEFAULT_RECENT_RUNS`] (8);
/// `0`/`off`/`false`/`no` disables the cap (`None`); positive integer `n` keeps the
/// last `n` counted runs.
pub(crate) fn parse_runs(raw: Option<&str>) -> Option<u32> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(DEFAULT_RECENT_RUNS);
    };
    if ["0", "off", "false", "no"]
        .iter()
        .any(|w| s.eq_ignore_ascii_case(w))
    {
        return None;
    }
    match s.parse::<u32>() {
        Ok(0) => None,
        Ok(n) => Some(n),
        Err(_) => Some(DEFAULT_RECENT_RUNS),
    }
}

/// How many counted runs back a drawn pipeline is preloaded; `None` when disabled.
fn runs() -> Option<u32> {
    static RUNS: OnceLock<Option<u32>> = OnceLock::new();
    *RUNS.get_or_init(|| parse_runs(std::env::var("LARP_RECENT_RUNS").ok().as_deref()))
}

/// Stage 0 telemetry: `(total_in, kept, dropped, last_counted_run)`.
pub(crate) fn stats() -> (u64, u64, u64, u32) {
    (
        TOTAL_IN.load(Ordering::Relaxed),
        KEPT.load(Ordering::Relaxed),
        DROPPED.load(Ordering::Relaxed),
        LAST_RUN.load(Ordering::Relaxed),
    )
}

#[derive(Default)]
struct Recent {
    /// Counted runs completed before this process started.
    last: u32,
    by_key: HashMap<String, u32>,
    now: HashSet<String>,
}

impl Recent {
    fn read(dir: &Path) -> Self {
        let text = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let by_key: HashMap<String, u32> = text
            .lines()
            .filter_map(|line| {
                let (key, run) = line.trim().split_once(' ')?;
                if key.is_empty() {
                    return None;
                }
                Some((key.to_owned(), run.trim().parse::<u32>().ok()?))
            })
            .collect();
        let last = by_key.values().copied().max().unwrap_or(0);
        Self {
            last,
            by_key,
            now: HashSet::new(),
        }
    }

    /// Retains keys drawn in the last `runs` counted runs; returns all `drawn`
    /// until at least `runs` counted runs have been recorded.
    fn keep(&self, drawn: HashSet<String>, runs: u32) -> HashSet<String> {
        if self.last < runs {
            return drawn;
        }
        drawn
            .into_iter()
            .filter(|key| {
                self.by_key
                    .get(key)
                    .is_some_and(|&run| run.saturating_add(runs) > self.last)
            })
            .collect()
    }

    /// Records keys drawn by the current run; once [`ENOUGH`] distinct keys have
    /// been drawn, stamps them with `self.last + 1`, prunes expired entries older
    /// than `runs`, and atomically replaces `drawn-recent.txt`.
    fn used(&mut self, dir: &Path, keys: &[String], runs: u32) -> std::io::Result<bool> {
        let before = self.now.len();
        self.now.extend(keys.iter().filter(|k| !k.is_empty()).cloned());
        if self.now.len() < ENOUGH || self.now.len() == before {
            return Ok(false);
        }
        let run = self.last.saturating_add(1);
        for key in &self.now {
            self.by_key.insert(key.clone(), run);
        }
        // Bound file growth to the active rolling window `[run - runs + 1 ..= run]`.
        self.by_key
            .retain(|_, entry_run| entry_run.saturating_add(runs) > run);

        static SEQ: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(dir)?;
        let target = dir.join(FILE);
        let tmp = dir.join(format!(
            "{FILE}.{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let write_res = (|| -> std::io::Result<()> {
            let mut entries: Vec<(&str, u32)> = self
                .by_key
                .iter()
                .map(|(k, &r)| (k.as_str(), r))
                .collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            let mut out = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            for (key, entry_run) in entries {
                writeln!(out, "{key} {entry_run}")?;
            }
            let file = out.into_inner()?;
            file.sync_data()?;
            drop(file);
            super::manifest::rename_retried(&tmp, &target)
        })();
        if write_res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        write_res?;
        Ok(true)
    }
}

static RECENT: Mutex<Option<(PathBuf, Recent)>> = Mutex::new(None);

fn with_recent<R>(dir: &Path, f: impl FnOnce(&mut Recent) -> R) -> R {
    let mut slot = RECENT.lock().unwrap_or_else(PoisonError::into_inner);
    if slot.as_ref().is_none_or(|(p, _)| p != dir) {
        *slot = Some((dir.to_path_buf(), Recent::read(dir)));
    }
    f(&mut slot.as_mut().unwrap().1)
}

/// Filters `drawn` to pipelines seen in the last `LARP_RECENT_RUNS` counted runs.
pub(crate) fn keep(dir: &Path, drawn: HashSet<String>) -> HashSet<String> {
    let all = drawn.len();
    TOTAL_IN.fetch_add(all as u64, Ordering::Relaxed);
    let Some(runs) = runs() else {
        KEPT.fetch_add(all as u64, Ordering::Relaxed);
        return drawn;
    };
    let (kept, counted) = with_recent(dir, |recent| {
        let kept = recent.keep(drawn, runs);
        (kept, recent.last)
    });
    let kept_len = kept.len();
    let dropped_len = all.saturating_sub(kept_len);
    KEPT.fetch_add(kept_len as u64, Ordering::Relaxed);
    DROPPED.fetch_add(dropped_len as u64, Ordering::Relaxed);
    LAST_RUN.store(counted, Ordering::Relaxed);
    tracing::info!(
        all,
        kept = kept_len,
        dropped = dropped_len,
        runs,
        counted,
        "pipelines: applied rolling recent-run preload cap (LARP_RECENT_RUNS)"
    );
    kept
}

/// Records graphics pipeline keys drawn in the current run.
pub(crate) fn note_used(dir: &Path, keys: &[String]) {
    if keys.is_empty() {
        return;
    }
    // Trigger stream-ahead PSO prewarm for sibling permutations of newly drawn keys
    // without holding `RECENT` or `SHARED` locks (`FN2-GFX.4` Part 2), even when
    // `LARP_RECENT_RUNS=0` disables the rolling preload window.
    let _ = super::make::queue_stream_prewarm_for_keys(keys);
    let Some(runs) = runs() else {
        return;
    };
    let res = with_recent(dir, |recent| {
        let res = recent.used(dir, keys, runs);
        (res, recent.now.len(), recent.last.saturating_add(1))
    });
    match res {
        (Ok(true), drawn, run) => {
            LAST_RUN.store(run, Ordering::Relaxed);
            tracing::debug!(
                drawn,
                run,
                runs,
                "pipelines: updated drawn-recent.txt (LARP_RECENT_RUNS)"
            );
        }
        (Ok(false), _, _) => {}
        (Err(error), _, _) => {
            tracing::warn!(%error, "pipelines: drawn-recent.txt could not be written");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(range: std::ops::Range<usize>) -> Vec<String> {
        range.map(|i| format!("{i:032x}")).collect()
    }

    #[test]
    fn parse_runs_defaults_to_8_and_honors_disable() {
        assert_eq!(parse_runs(None), Some(DEFAULT_RECENT_RUNS));
        assert_eq!(parse_runs(Some("")), Some(DEFAULT_RECENT_RUNS));
        assert_eq!(parse_runs(Some("invalid")), Some(DEFAULT_RECENT_RUNS));
        for disabled in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert_eq!(parse_runs(Some(disabled)), None, "disabled={disabled}");
        }
        assert_eq!(parse_runs(Some("3")), Some(3));
        assert_eq!(parse_runs(Some(" 12 ")), Some(12));
    }

    #[test]
    fn rolling_cap_keeps_last_n_runs_and_prunes_expired_keys() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bc-recent-test-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let all: HashSet<String> = keys(0..2000).into_iter().collect();

        let run = |drawn: &[std::ops::Range<usize>]| {
            let mut recent = Recent::read(&dir);
            let kept = recent.keep(all.clone(), 2).len();
            for r in drawn {
                let _ = recent.used(&dir, &keys(r.clone()), 2).unwrap();
            }
            kept
        };

        assert_eq!(run(&[0..100, 100..1000]), 2000, "0 counted runs keeps all");
        assert_eq!(run(&[0..ENOUGH - 1]), 2000, "menu-only run (<300) does not advance counter");
        assert_eq!(run(&[0..500]), 2000, "1 counted run still below window=2");
        assert_eq!(run(&[0..400, 1500..1600]), 1000, "2 counted runs keeps union (0..1000)");
        assert_eq!(run(&[0..400]), 600, "keeps run 2 (0..500) + run 3 (1500..1600)");
        assert_eq!(run(&[0..400]), 500, "keeps run 3 (0..400, 1500..1600) + run 4 (0..400)");
        assert_eq!(run(&[]), 400, "keeps run 4 (0..400) + run 5 (0..400)");

        // Verify expired keys were pruned from drawn-recent.txt on disk.
        let text = std::fs::read_to_string(dir.join(FILE)).unwrap();
        assert_eq!(text.lines().count(), 400, "stale keys must be pruned on disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn with_recent_replaces_cache_when_dir_changes_and_updates_atomically() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d1 = std::env::temp_dir().join(format!("bc-recent-d1-{}-{stamp}", std::process::id()));
        let d2 = std::env::temp_dir().join(format!("bc-recent-d2-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&d1).unwrap();
        std::fs::create_dir_all(&d2).unwrap();
        let mut r1 = Recent::read(&d1);
        assert!(r1.used(&d1, &keys(0..350), 8).unwrap());
        assert_eq!(Recent::read(&d1).last, 1);
        assert_eq!(Recent::read(&d2).last, 0);
        // Second flush in the same run stays on run 1 instead of bumping twice.
        assert!(r1.used(&d1, &keys(350..400), 8).unwrap());
        assert_eq!(Recent::read(&d1).last, 1);
        assert_eq!(Recent::read(&d1).by_key.len(), 400);
        let _ = std::fs::remove_dir_all(&d1);
        let _ = std::fs::remove_dir_all(&d2);
    }
}
