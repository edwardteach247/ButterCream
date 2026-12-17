//! Measured pipeline priority: pipelines whose draw or dispatch waited
//! `>= 8 ms` in play during earlier sessions are made ahead of the other
//! queued graphics pipelines.
//!
//! Ported from `VIBox/VIBox` (`061e0c1e`, GPL-3.0-or-later), adapted from
//! `Delusion Native Trial` 9.69 (`2.0.0-experimental.3.rc.1+native.9.82`,
//! `crates/larp-gpu/src/pipeline/measured.rs`, `draw_cost.rs`): one cost per
//! 16-byte pipeline key, no prediction, no forecast files.
//!
//! What it never does: create a pipeline or request one on its own (it only
//! reorders graphics entries already in the `QUEUED` state, so demand
//! `REQUESTED` asks remain #1, `BASE` remains #2, and entries promoted or
//! claimed by a title thread are dropped at pop); alter any pipeline key,
//! shader cache key, or blob name; or modify the warm manifest format.
//!
//! Every fourth graphics pop from the bulk queue goes to the ordinary lane
//! (`3:1` ratio via [`AGING_PERIOD`]) while the ordinary lane is non-empty so
//! unranked pipelines never starve. Each recorded cost weighs `4 / (4 + age)`
//! of its longest wait in milliseconds, where `age` counts sessions that
//! recorded a stall since last observation, and ages out after [`KEEP`]
//! sessions.
//!
//! Stored in `first-draw-cost-v1.bin` beside the pipeline blobs
//! (`blobs::entries_dir`, already scoped by adapter, driver, and PIX mode).
//! Guarded by `LARP_PSO_STALL_PRIORITY` (default ON; `0`/`off`/`false`/`no`
//! disables all loading, ranking, recording, and writing).

use std::collections::{HashMap, VecDeque};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use super::Pending;

const FILE: &str = "first-draw-cost-v1.bin";
const MAGIC: &[u8; 8] = b"PSOCOST1";
const VERSION: &[u8] = b"first-draw-cost-v1";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
/// 16-byte pipeline key + little-endian `u16` wait (ms) + `u8` age (sessions).
const RECORD: usize = 16 + 2 + 1;
/// Waits shorter than this are not worth reordering for.
const MIN_MS: u16 = 8;
const MAX_MS: u16 = 12_000;
/// Sessions with a stall a cost survives after it was last observed (ages `0..KEEP`).
const KEEP: u8 = 12;
/// Maximum keys kept (highest priority retained).
const CAP: usize = 512;
/// Ranked graphics pops served before granting one pop to the ordinary lane (`3:1`).
const AGING_PERIOD: u8 = 3;
/// How far down the ranked lane `Lane::pop` scans for a pipeline with no stage
/// currently being compiled for the first time by another worker.
const SCAN: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cost {
    wait: u16,
    age: u8,
}

impl Cost {
    fn eligible(self) -> bool {
        self.age < KEEP && (MIN_MS..=MAX_MS).contains(&self.wait)
    }

    /// Higher is dequeued earlier. Decays as `4 / (4 + age)` (scaled by 4 to
    /// retain integer resolution) so a heavy older stall still outranks a tiny
    /// recent one.
    pub(super) fn priority(self) -> u32 {
        u32::from(self.wait) * 16 / (4 + u32::from(self.age))
    }
}

pub(super) type Costs = HashMap<[u8; 16], Cost>;

static RANKED: AtomicU64 = AtomicU64::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);
static RESERVED: AtomicU64 = AtomicU64::new(0);
static OBSERVED: AtomicU64 = AtomicU64::new(0);
static DIRTY_SEQ: AtomicU64 = AtomicU64::new(0);
static WRITTEN_SEQ: AtomicU64 = AtomicU64::new(0);

fn parse_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// `LARP_PSO_STALL_PRIORITY` (default ON; `0`/`off`/`false`/`no` disables).
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("LARP_PSO_STALL_PRIORITY").ok().as_deref()))
}

/// `[ranked, served, reserved_ordinary, recorded]` telemetry counters.
pub(super) fn counters() -> [u64; 4] {
    [
        RANKED.load(Relaxed),
        SERVED.load(Relaxed),
        RESERVED.load(Relaxed),
        OBSERVED.load(Relaxed),
    ]
}

#[cfg(test)]
pub(super) fn cost_of(wait: u16) -> Cost {
    Cost { wait, age: 0 }
}

// ---- persistence ----------------------------------------------------------

fn identity(dir: &Path) -> [u8; IDENTITY] {
    let mut hash = blake3::Hasher::new();
    for part in [VERSION, dir.as_os_str().as_encoded_bytes()] {
        hash.update(&(part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    *hash.finalize().as_bytes()
}

fn encode(id: &[u8; IDENTITY], costs: &Costs) -> Vec<u8> {
    let mut rows: Vec<_> = costs.iter().collect();
    rows.sort_unstable_by_key(|(key, _)| **key);
    let mut bytes = Vec::with_capacity(HEADER + rows.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(id);
    for (key, cost) in rows {
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&cost.wait.to_le_bytes());
        bytes.push(cost.age);
    }
    bytes
}

/// Decodes a history file matching `id`; returns `None` on magic, header, or
/// identity mismatch. Torn trailing bytes are ignored, ineligible rows are
/// skipped, and at most [`CAP`] records are read.
fn decode(id: &[u8; IDENTITY], bytes: &[u8]) -> Option<Costs> {
    let rows = bytes.strip_prefix(MAGIC.as_slice())?.strip_prefix(id.as_slice())?;
    let mut costs = Costs::new();
    for row in rows.chunks_exact(RECORD).take(CAP) {
        let cost = Cost { wait: u16::from_le_bytes([row[16], row[17]]), age: row[18] };
        if cost.eligible() {
            costs.insert(row[..16].try_into().ok()?, cost);
        }
    }
    Some(costs)
}

fn load_from(dir: &Path, id: &[u8; IDENTITY]) -> Costs {
    std::fs::read(dir.join(FILE))
        .ok()
        .filter(|bytes| bytes.len() <= HEADER + RECORD * CAP)
        .and_then(|bytes| decode(id, &bytes))
        .unwrap_or_default()
}

/// Inserts or updates `key` in `costs`, keeping the longest wait and youngest
/// age for the session. When already at [`CAP`], evicts the lowest-priority
/// entry (tie-broken deterministically by key) only if `cost` strictly outranks it.
/// Returns `true` if `costs` changed.
fn observe(costs: &mut Costs, key: [u8; 16], cost: Cost) -> bool {
    if !cost.eligible() {
        return false;
    }
    if let Some(old) = costs.get_mut(&key) {
        let next = Cost { wait: old.wait.max(cost.wait), age: old.age.min(cost.age) };
        if *old == next {
            return false;
        }
        *old = next;
        return true;
    }
    if costs.len() >= CAP {
        let Some((&lowest, value)) = costs.iter().min_by_key(|(k, v)| (v.priority(), **k)) else {
            return false;
        };
        if value.priority() >= cost.priority() {
            return false;
        }
        costs.remove(&lowest);
    }
    costs.insert(key, cost);
    true
}

/// Builds the next persisted table: this session's observations plus unobserved
/// prior entries aged by one session (dropping any that reach [`KEEP`]).
fn next(prior: &Costs, observed: &Costs) -> Costs {
    let mut rows = observed.clone();
    for (key, old) in prior {
        if !observed.contains_key(key)
            && let Some(aged) = old.age.checked_add(1)
            && aged < KEEP
        {
            observe(&mut rows, *key, Cost { age: aged, ..*old });
        }
    }
    rows
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Relaxed);
    let tmp = path.with_file_name(format!("first-draw-cost-v1.{}.{seq}.tmp", std::process::id()));
    let written = std::fs::File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| super::super::manifest::rename_retried(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

struct History {
    path: PathBuf,
    identity: [u8; IDENTITY],
    prior: Costs,
    observed: Mutex<Costs>,
    saving: Mutex<()>,
}

static HISTORY: OnceLock<Option<History>> = OnceLock::new();

/// Loads `first-draw-cost-v1.bin` beside the blobs once on the listing thread.
/// No-op when `LARP_PSO_STALL_PRIORITY=0` or when disk blobs are disabled.
pub(super) fn load() {
    if !enabled() {
        return;
    }
    HISTORY.get_or_init(|| {
        let dir = super::super::blobs::entries_dir()?;
        let id = identity(dir);
        let prior = load_from(dir, &id);
        tracing::debug!(known = prior.len(), "pipelines: previous first-draw stalls");
        Some(History {
            path: dir.join(FILE),
            identity: id,
            prior,
            observed: Mutex::new(Costs::new()),
            saving: Mutex::new(()),
        })
    });
}

/// Prior session stall costs used for queue ranking, if enabled and non-empty.
pub(super) fn costs() -> Option<&'static Costs> {
    if !enabled() {
        return None;
    }
    HISTORY.get()?.as_ref().map(|h| &h.prior).filter(|c| !c.is_empty())
}

/// Records an in-play draw or dispatch wait on `key` (`make::wait_for`).
pub(super) fn waited(key: [u8; 16], waited: Duration) {
    let ms = waited.as_millis().min(u128::from(MAX_MS)) as u16;
    if ms < MIN_MS || !enabled() {
        return;
    }
    let Some(Some(history)) = HISTORY.get() else { return };
    OBSERVED.fetch_add(1, Relaxed);
    let changed = observe(
        &mut history.observed.lock().unwrap_or_else(|e| e.into_inner()),
        key,
        Cost { wait: ms, age: 0 },
    );
    if changed {
        DIRTY_SEQ.fetch_add(1, Relaxed);
    }
}

/// Atomically writes `first-draw-cost-v1.bin` if this session recorded any new
/// or longer `>= 8 ms` stalls (`blobs::save_created`).
pub(super) fn flush() -> Option<io::Result<usize>> {
    if !enabled() {
        return None;
    }
    let history = HISTORY.get()?.as_ref()?;
    let _one = history.saving.lock().unwrap_or_else(|e| e.into_inner());
    let seq = DIRTY_SEQ.load(Relaxed);
    if seq == WRITTEN_SEQ.load(Relaxed) {
        return None;
    }
    let observed = history.observed.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if observed.is_empty() {
        return None;
    }
    let rows = next(&history.prior, &observed);
    let bytes = encode(&history.identity, &rows);
    let written = write_atomic(&history.path, &bytes);
    if written.is_ok() {
        WRITTEN_SEQ.store(seq, Relaxed);
    }
    Some(written.map(|()| rows.len()))
}

// ---- priority lane --------------------------------------------------------

/// Ranked graphics slice of `Queue`'s bulk `QUEUED` lane.
pub(super) struct Lane {
    costs: Option<&'static Costs>,
    checked: bool,
    /// Ascending priority; among equal priorities the oldest is last (popped first).
    waiting: Vec<(u32, Arc<Pending>)>,
    /// Consecutive pops served from this lane since the ordinary lane last ran.
    streak: u8,
}

impl Lane {
    pub(super) const fn new() -> Self {
        Self { costs: None, checked: false, waiting: Vec::new(), streak: 0 }
    }

    /// Attaches the loaded history once available, promoting any already-queued
    /// graphics pipelines with recorded stalls out of `queued`.
    pub(super) fn attach(&mut self, queued: &mut VecDeque<Arc<Pending>>) {
        if self.checked || !enabled() {
            return;
        }
        let Some(slot) = HISTORY.get() else { return };
        self.checked = true;
        let Some(costs) = slot.as_ref().map(|h| &h.prior).filter(|c| !c.is_empty()) else { return };
        self.attach_costs(costs, queued);
    }

    pub(super) fn attach_costs(&mut self, costs: &'static Costs, queued: &mut VecDeque<Arc<Pending>>) {
        self.costs = Some(costs);
        self.checked = true;
        queued.retain(|p| !self.push(p));
    }

    pub(super) fn attached(&self) -> bool {
        self.costs.is_some()
    }

    /// Accepts a queued graphics pipeline present in `costs`; returns `false` to
    /// leave compute, non-`QUEUED`, or unranked pipelines in the ordinary lane.
    pub(super) fn push(&mut self, p: &Arc<Pending>) -> bool {
        if p.computes() || !p.is_queued() {
            return false;
        }
        let Some(cost) = self.costs.and_then(|costs| costs.get(&p.key_raw())) else {
            return false;
        };
        let rank = cost.priority();
        let at = self.waiting.partition_point(|(r, _)| *r < rank);
        self.waiting.insert(at, (rank, p.clone()));
        RANKED.fetch_add(1, Relaxed);
        true
    }

    pub(super) fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.waiting.len()
    }

    /// True once [`AGING_PERIOD`] ranked pops have run consecutively, yielding
    /// the next graphics pop to the ordinary lane when non-empty.
    pub(super) fn ordinary_turn(&self) -> bool {
        self.streak >= AGING_PERIOD
    }

    /// Resets the streak after the ordinary lane serves a pipeline.
    pub(super) fn ordinary_made(&mut self) {
        if self.streak >= AGING_PERIOD {
            RESERVED.fetch_add(1, Relaxed);
        }
        self.streak = 0;
    }

    /// Pops the highest-ranked still-`QUEUED` pipeline, preferring within the top
    /// [`SCAN`] one whose shader stages no other worker is currently compiling.
    pub(super) fn pop(&mut self, compiling: &[(usize, usize)]) -> Option<Arc<Pending>> {
        while self.waiting.last().is_some_and(|(_, p)| !p.is_queued()) {
            self.waiting.pop();
        }
        let first = self.waiting.len().checked_sub(1)?;
        let at = if compiling.is_empty() {
            first
        } else {
            (first.saturating_sub(SCAN - 1)..=first)
                .rev()
                .find(|&i| {
                    let p = &self.waiting[i].1;
                    p.is_queued() && !p.stage_keys().any(|k| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(first)
        };
        let (_, p) = self.waiting.remove(at);
        self.streak = if self.waiting.is_empty() { 0 } else { self.streak.saturating_add(1) };
        SERVED.fetch_add(1, Relaxed);
        Some(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost(wait: u16, age: u8) -> Cost {
        Cost { wait, age }
    }

    fn key(n: u8) -> [u8; 16] {
        [n; 16]
    }

    #[test]
    fn kill_switch_defaults_on_and_honors_off_values() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("off")));
        assert!(!parse_enabled(Some("FALSE")));
        assert!(!parse_enabled(Some(" no ")));
    }

    #[test]
    fn priority_orders_by_stall_and_fades_with_age() {
        assert!(cost(900, 0).priority() > cost(500, 0).priority());
        assert!(cost(500, 0).priority() > cost(500, 3).priority());
        assert!(cost(900, 3).priority() > cost(100, 0).priority());
        assert!(!cost(7, 0).eligible() && cost(8, 0).eligible());
        assert!(cost(12_000, KEEP - 1).eligible());
        assert!(!cost(12_001, 0).eligible());
        assert!(!cost(500, KEEP).eligible());
    }

    #[test]
    fn encode_decode_round_trips_and_rejects_wrong_identity_or_corrupt_header() {
        let id = identity(Path::new("adapter-a"));
        let other = identity(Path::new("adapter-b"));
        assert_ne!(id, other);
        let costs: Costs = [(key(1), cost(40, 0)), (key(2), cost(900, 5))].into_iter().collect();
        let bytes = encode(&id, &costs);
        assert_eq!(bytes.len(), HEADER + 2 * RECORD);
        assert_eq!(decode(&id, &bytes), Some(costs));
        assert_eq!(decode(&other, &bytes), None, "other adapter/driver folder must not match");
        assert_eq!(decode(&id, b"BCMAN002"), None);
        assert_eq!(decode(&id, &bytes[..HEADER - 1]), None);
        assert_eq!(decode(&id, &bytes[..bytes.len() - 5]).unwrap().len(), 1, "torn tail skipped");
        // Out-of-range wait (1 ms < MIN_MS) and age (>= KEEP) rows are skipped.
        let mut bad = bytes.clone();
        bad[HEADER + 16] = 1;
        bad[HEADER + 17] = 0;
        bad[HEADER + RECORD + 18] = KEEP;
        assert!(decode(&id, &bad).unwrap().is_empty());
    }

    #[test]
    fn aging_expires_after_keep_sessions_and_cap_evicts_lowest_priority() {
        let prior: Costs = [
            (key(1), cost(500, 0)),
            (key(2), cost(500, KEEP - 2)),
            (key(3), cost(500, KEEP - 1)),
            (key(4), cost(100, 0)),
        ]
        .into_iter()
        .collect();
        let observed: Costs = [(key(4), cost(60, 0)), (key(5), cost(30, 0))].into_iter().collect();
        let rows = next(&prior, &observed);
        assert_eq!(rows[&key(1)], cost(500, 1));
        assert_eq!(rows[&key(2)], cost(500, KEEP - 1));
        assert!(!rows.contains_key(&key(3)), "entry at KEEP-1 ages out on the next session");
        assert_eq!(rows[&key(4)], cost(60, 0), "current session observation resets age and wait");
        assert_eq!(rows[&key(5)], cost(30, 0));

        let mut full = Costs::new();
        for i in 0..CAP {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&(i as u64).to_le_bytes());
            assert!(observe(&mut full, k, cost(100 + (i % 50) as u16, 0)));
        }
        assert_eq!(full.len(), CAP);
        assert!(!observe(&mut full, key(0xee), cost(9, 0)), "lower rank must not displace");
        assert!(!full.contains_key(&key(0xee)));
        assert!(observe(&mut full, key(0xee), cost(5000, 0)));
        assert_eq!(full.len(), CAP);
        assert!(full.contains_key(&key(0xee)));
        // Repeated shorter wait in the same session keeps the longest and returns false.
        assert!(!observe(&mut full, key(0xee), cost(100, 0)));
        assert_eq!(full[&key(0xee)].wait, 5000);
        // Sub-threshold waits are ignored.
        assert!(!observe(&mut full, key(0xdd), cost(7, 0)));
    }

    #[test]
    fn atomic_write_and_corrupt_or_oversized_file_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "larp-measured-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let id = identity(&dir);
        let path = dir.join(FILE);

        // Missing file -> empty.
        assert!(load_from(&dir, &id).is_empty());

        // Atomic write & overwrite with no leftover temp files.
        let first: Costs = [(key(1), cost(120, 0))].into_iter().collect();
        write_atomic(&path, &encode(&id, &first)).unwrap();
        assert_eq!(load_from(&dir, &id), first);

        let second: Costs = [(key(1), cost(120, 1)), (key(2), cost(340, 0))].into_iter().collect();
        write_atomic(&path, &encode(&id, &second)).unwrap();
        assert_eq!(load_from(&dir, &id), second);
        let leftover_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!leftover_tmp, "temp file must not remain after atomic write");

        // Failed atomic write into a directory target cleans up its temp file.
        let blocked = dir.join("blocked-dir");
        std::fs::create_dir_all(&blocked).unwrap();
        assert!(write_atomic(&blocked, b"payload").is_err());
        let leftover_after_err = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!leftover_after_err, "temp file must be cleaned up on rename failure");

        // Corrupt bytes -> safe empty fallback.
        std::fs::write(&path, b"not-a-valid-history").unwrap();
        assert!(load_from(&dir, &id).is_empty());

        // Wrong identity -> safe empty fallback.
        let other_id = identity(Path::new("different-adapter"));
        write_atomic(&path, &encode(&other_id, &second)).unwrap();
        assert!(load_from(&dir, &id).is_empty());

        // Oversized file (> HEADER + RECORD * CAP) -> safe empty fallback.
        let mut oversized = encode(&id, &second);
        oversized.resize(HEADER + RECORD * CAP + 1, 0);
        write_atomic(&path, &oversized).unwrap();
        assert!(load_from(&dir, &id).is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
