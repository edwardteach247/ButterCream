//! Multiprocess LPT pipeline precompiler scheduler & single-ordinal fault
//! isolation (`ShardRun`, `57-larp-more-better` `apps/larp/src/precompile.rs`).
//!
//! Groups pipeline ordinals by primary shader, packs groups across worker
//! processes via Longest-Processing-Time (LPT) bin packing, encodes binary
//! worker manifests (`LARPPCM1`), parses `@pc ` worker progress lines, and
//! tracks in-flight ordinals inside [`ShardRun`] so a worker crash isolates
//! each suspect ordinal one-at-a-time before permanently marking it faulty (or
//! leaving a hung ordinal abandoned for the next run).
//!
//! Note: Worker-side D3D12 compilation (`larp_gpu::pipeline::precompile`) lives
//! in unowned `crates/larp-gpu`; once merged by the Coordinator, `Command::Precompile`
//! delegates directly into this scheduler.

#![allow(dead_code)]

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;

use anyhow::{Result, bail};

pub(crate) const STARTUP_FAILURES: u32 = 3;
pub(crate) const MANIFEST_MAGIC: &[u8; 8] = b"LARPPCM1";
pub(crate) const LINE_PREFIX: &str = "@pc ";

pub(crate) fn default_split(logical: usize, ram_gib: Option<u64>) -> (usize, usize) {
    match ram_gib {
        Some(ram) if ram <= 16 => (2, 4),
        Some(ram) if ram <= 24 => (3, 4),
        _ => {
            let procs = (logical / 4).clamp(2, 8);
            (procs, (logical / procs).clamp(2, 4))
        }
    }
}

pub(crate) fn translate_threads(logical: usize, ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(ram) if ram <= 16 => logical.min(8),
        Some(ram) if ram <= 24 => logical.min(12),
        _ => logical,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub(crate) ordinals: Vec<u32>,
    pub(crate) weight: u64,
}

pub(crate) fn group_by_primary<'a>(
    records: impl IntoIterator<Item = (u32, &'a str, u64)>,
) -> Vec<Group> {
    let mut at: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<Group> = Vec::new();
    for (ordinal, primary, weight) in records {
        let index = *at.entry(primary).or_insert_with(|| {
            groups.push(Group {
                ordinals: Vec::new(),
                weight: 0,
            });
            groups.len() - 1
        });
        groups[index].ordinals.push(ordinal);
        groups[index].weight += weight.max(1);
    }
    groups
}

pub(crate) fn lpt_pack(mut groups: Vec<Group>, bins: usize) -> Vec<(u64, Vec<u32>)> {
    groups.sort_by(|a, b| {
        b.weight
            .cmp(&a.weight)
            .then_with(|| a.ordinals.cmp(&b.ordinals))
    });
    let mut packed: Vec<(u64, Vec<u32>)> =
        vec![(0, Vec::new()); bins.clamp(1, groups.len().max(1))];
    for group in groups {
        if let Some((load, ordinals)) = packed.iter_mut().min_by_key(|(load, _)| *load) {
            *load += group.weight;
            ordinals.extend(group.ordinals);
        }
    }
    packed
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Next {
    Normal(Vec<u32>),
    Isolated(u32),
    Finished,
    GaveUp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    Clean,
    Crashed,
    Hung,
    Failed,
}

pub(crate) fn exit_of(success: bool, ended: bool, hung: bool, in_flight: bool) -> Exit {
    if hung {
        Exit::Hung
    } else if success && ended {
        Exit::Clean
    } else if in_flight {
        Exit::Crashed
    } else {
        Exit::Failed
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Exited {
    pub(crate) faulty: Vec<u32>,
    pub(crate) abandoned: Vec<u32>,
    pub(crate) requeued: Vec<(u32, bool)>,
}

pub(crate) struct ShardRun {
    order: Vec<u32>,
    left: HashSet<u32>,
    suspects: VecDeque<u32>,
    in_flight: BTreeSet<u32>,
    done_now: Vec<(u32, bool)>,
    faulty: Vec<u32>,
    abandoned: Vec<u32>,
    failures_in_row: u32,
    progressed: bool,
}

impl ShardRun {
    pub(crate) fn new(order: Vec<u32>) -> Self {
        let left = order.iter().copied().collect();
        Self {
            order,
            left,
            suspects: VecDeque::new(),
            in_flight: BTreeSet::new(),
            done_now: Vec::new(),
            faulty: Vec::new(),
            abandoned: Vec::new(),
            failures_in_row: 0,
            progressed: false,
        }
    }

    pub(crate) fn next(&self) -> Next {
        if self.failures_in_row >= STARTUP_FAILURES {
            return Next::GaveUp;
        }
        if let Some(&suspect) = self.suspects.front() {
            return Next::Isolated(suspect);
        }
        let normal: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|o| self.left.contains(o))
            .collect();
        if normal.is_empty() {
            Next::Finished
        } else {
            Next::Normal(normal)
        }
    }

    pub(crate) fn started(&mut self, ordinal: u32) {
        self.in_flight.insert(ordinal);
        self.progressed = true;
    }

    pub(crate) fn finished(&mut self, ordinal: u32, made: bool) {
        self.in_flight.remove(&ordinal);
        self.left.remove(&ordinal);
        self.suspects.retain(|&s| s != ordinal);
        self.done_now.push((ordinal, made));
        self.progressed = true;
    }

    pub(crate) fn in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    pub(crate) fn exited(&mut self, exit: Exit) -> Exited {
        let progressed = std::mem::take(&mut self.progressed);
        let done = std::mem::take(&mut self.done_now);
        let in_flight: Vec<u32> = std::mem::take(&mut self.in_flight).into_iter().collect();
        if exit == Exit::Failed || (exit == Exit::Hung && in_flight.is_empty()) {
            self.failures_in_row += 1;
            self.left.extend(done.iter().map(|&(ordinal, _)| ordinal));
            return Exited {
                requeued: done,
                ..Exited::default()
            };
        }
        let requeued = if exit == Exit::Hung {
            self.left.extend(done.iter().map(|&(ordinal, _)| ordinal));
            done
        } else {
            Vec::new()
        };
        if progressed {
            self.failures_in_row = 0;
        } else {
            self.failures_in_row += 1;
        }
        for ordinal in &in_flight {
            self.left.remove(ordinal);
        }
        if let [only] = in_flight[..] {
            let isolated = self.suspects.front() == Some(&only);
            if exit == Exit::Hung {
                self.suspects.retain(|&s| s != only);
                self.abandoned.push(only);
                return Exited {
                    abandoned: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
            if isolated {
                self.suspects.pop_front();
                self.faulty.push(only);
                return Exited {
                    faulty: vec![only],
                    requeued,
                    ..Exited::default()
                };
            }
        }
        for ordinal in in_flight {
            if !self.suspects.contains(&ordinal) {
                self.suspects.push_back(ordinal);
            }
        }
        Exited {
            requeued,
            ..Exited::default()
        }
    }

    pub(crate) fn faulty(&self) -> &[u32] {
        &self.faulty
    }

    pub(crate) fn abandoned(&self) -> &[u32] {
        &self.abandoned
    }
}

pub(crate) fn verdict(failures: &[String], abandoned: &[u32], unmerged_shards: usize) -> Result<()> {
    let mut problems = failures.to_vec();
    if !abandoned.is_empty() {
        problems.push(format!(
            "{} recipes hung their worker and were left for the next run: {abandoned:?}",
            abandoned.len()
        ));
    }
    if unmerged_shards > 0 {
        problems.push(format!(
            "{unmerged_shards} worker shards were left beside the pack unmerged; run precompile again"
        ));
    }
    if !problems.is_empty() {
        bail!("precompile: {}", problems.join("; "));
    }
    Ok(())
}

pub(crate) fn encode_manifest(ordinals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + ordinals.len() * 4);
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&(ordinals.len() as u32).to_le_bytes());
    for ordinal in ordinals {
        out.extend_from_slice(&ordinal.to_le_bytes());
    }
    out
}

pub(crate) fn decode_manifest(bytes: &[u8]) -> Option<Vec<u32>> {
    let rest = bytes.strip_prefix(MANIFEST_MAGIC)?;
    let (count, rest) = rest.split_first_chunk::<4>()?;
    let count = u32::from_le_bytes(*count) as usize;
    if rest.len() != count.checked_mul(4)? {
        return None;
    }
    Some(
        rest.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Line {
    Scope(PathBuf),
    DiskCache(String),
    Start(u32),
    Done(u32, bool),
    Shaders(u64, u64),
    End,
}

pub(crate) fn parse_line(line: &str) -> Option<Line> {
    let rest = line.trim_end().strip_prefix(LINE_PREFIX)?;
    let (word, value) = rest.split_once(' ')?;
    match word {
        "scope" => Some(Line::Scope(PathBuf::from(value))),
        "dxcache" => Some(Line::DiskCache(value.to_owned())),
        "start" => value.parse().ok().map(Line::Start),
        "done" => {
            let (ordinal, made) = value.split_once(' ')?;
            Some(Line::Done(ordinal.parse().ok()?, made == "1"))
        }
        "shaders" => {
            let (found, translated) = value.split_once(' ')?;
            Some(Line::Shaders(found.parse().ok()?, translated.parse().ok()?))
        }
        "end" => (value == "ok").then_some(Line::End),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_split_follows_ram_then_cores() {
        assert_eq!(default_split(16, Some(16)), (2, 4));
        assert_eq!(default_split(32, Some(24)), (3, 4));
        assert_eq!(default_split(32, Some(64)), (8, 4));
        assert_eq!(default_split(16, Some(32)), (4, 4));
        assert_eq!(default_split(4, None), (2, 2));
        assert_eq!(default_split(64, Some(128)), (8, 4));
        assert_eq!(default_split(12, Some(32)), (3, 4));
    }

    #[test]
    fn groups_keep_first_seen_order_and_sum_weights() {
        let groups = group_by_primary([
            (0, "a", 5),
            (1, "b", 3),
            (2, "a", 0),
            (3, "c", 9),
            (4, "b", 1),
        ]);
        assert_eq!(
            groups,
            [
                Group { ordinals: vec![0, 2], weight: 6 },
                Group { ordinals: vec![1, 4], weight: 4 },
                Group { ordinals: vec![3], weight: 9 },
            ]
        );
    }

    #[test]
    fn lpt_balances_bins_without_splitting_a_group() {
        let records: Vec<(u32, String, u64)> = (0..200u32)
            .map(|o| (o, format!("s{}", o % 37), u64::from(1 + (o * 7919) % 101)))
            .collect();
        let groups = group_by_primary(records.iter().map(|(o, p, w)| (*o, p.as_str(), *w)));
        let group_of: HashMap<u32, usize> = groups
            .iter()
            .enumerate()
            .flat_map(|(g, group)| group.ordinals.iter().map(move |&o| (o, g)))
            .collect();
        let total: u64 = groups.iter().map(|g| g.weight).sum();
        let heaviest = groups.iter().map(|g| g.weight).max().unwrap();
        let packed = lpt_pack(groups, 4);
        assert_eq!(packed.len(), 4);
        let mut seen: Vec<u32> = packed.iter().flat_map(|(_, o)| o.iter().copied()).collect();
        seen.sort_unstable();
        assert_eq!(seen, (0..200).collect::<Vec<_>>());
        let mut bin_of_group: HashMap<usize, usize> = HashMap::new();
        for (bin, (_, ordinals)) in packed.iter().enumerate() {
            for o in ordinals {
                assert_eq!(*bin_of_group.entry(group_of[o]).or_insert(bin), bin);
            }
        }
        let loads: Vec<u64> = packed.iter().map(|(load, _)| *load).collect();
        assert_eq!(loads.iter().sum::<u64>(), total);
        assert!(loads.iter().max().unwrap() - loads.iter().min().unwrap() <= heaviest);
    }

    #[test]
    fn a_single_in_flight_crash_is_confirmed_alone_before_its_record_is_marked_faulty() {
        let mut run = ShardRun::new(vec![10, 11, 12, 13]);
        assert_eq!(run.next(), Next::Normal(vec![10, 11, 12, 13]));
        run.started(10);
        run.finished(10, true);
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert!(run.faulty().is_empty());
        assert_eq!(run.next(), Next::Isolated(11));
        run.started(11);
        assert_eq!(run.exited(Exit::Crashed).faulty, [11]);
        assert_eq!(run.next(), Next::Normal(vec![12, 13]));
        run.started(12);
        run.finished(12, true);
        run.started(13);
        run.finished(13, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [11]);
    }

    #[test]
    fn shard_run_isolates_several_in_flight_records_one_thread_at_a_time() {
        let mut run = ShardRun::new(vec![1, 2, 3, 4]);
        run.started(1);
        run.started(2);
        run.started(3);
        run.finished(1, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(2));
        run.started(2);
        run.finished(2, true);
        assert_eq!(run.exited(Exit::Crashed), Exited::default());
        assert_eq!(run.next(), Next::Isolated(3));
        run.started(3);
        assert_eq!(run.exited(Exit::Crashed).faulty, [3]);
        assert_eq!(run.next(), Next::Normal(vec![4]));
        run.started(4);
        run.finished(4, true);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Finished);
        assert_eq!(run.faulty(), [3]);
    }

    #[test]
    fn shard_run_gives_up_after_repeated_exits_without_progress() {
        let mut run = ShardRun::new(vec![5, 6]);
        for _ in 0..STARTUP_FAILURES - 1 {
            assert_eq!(run.exited(Exit::Crashed), Exited::default());
            assert_eq!(run.next(), Next::Normal(vec![5, 6]));
        }
        run.started(5);
        run.finished(5, true);
        run.exited(Exit::Crashed);
        assert_eq!(run.next(), Next::Normal(vec![6]));
        for _ in 0..STARTUP_FAILURES {
            run.exited(Exit::Crashed);
        }
        assert_eq!(run.next(), Next::GaveUp);
        assert!(run.faulty().is_empty());
    }

    #[test]
    fn a_hung_single_record_is_left_for_the_next_run_instead_of_marked_faulty() {
        let mut run = ShardRun::new(vec![1, 2, 3]);
        run.started(1);
        run.finished(1, true);
        run.started(2);
        let exited = run.exited(Exit::Hung);
        assert_eq!(exited.abandoned, [2]);
        assert_eq!(exited.requeued, [(1, true)]);
        assert!(exited.faulty.is_empty());
        assert_eq!(run.next(), Next::Normal(vec![1, 3]));
        assert!(verdict(&[], run.abandoned(), 0).is_err());
    }

    #[test]
    fn manifest_round_trips_and_rejects_damage() {
        let ordinals = vec![0, 7, u32::MAX, 3];
        let bytes = encode_manifest(&ordinals);
        assert_eq!(decode_manifest(&bytes), Some(ordinals));
        assert_eq!(decode_manifest(&encode_manifest(&[])), Some(Vec::new()));
        assert_eq!(decode_manifest(&bytes[..bytes.len() - 1]), None);
        let mut wrong = bytes.clone();
        wrong[0] ^= 1;
        assert_eq!(decode_manifest(&wrong), None);
    }

    #[test]
    fn worker_lines_parse_and_other_output_is_ignored() {
        assert_eq!(parse_line("@pc start 42\r\n"), Some(Line::Start(42)));
        assert_eq!(parse_line("@pc done 42 1"), Some(Line::Done(42, true)));
        assert_eq!(parse_line("@pc done 43 0"), Some(Line::Done(43, false)));
        assert_eq!(
            parse_line("@pc scope C:\\c\\p d\\blobs-x"),
            Some(Line::Scope(PathBuf::from("C:\\c\\p d\\blobs-x")))
        );
        assert_eq!(
            parse_line("@pc dxcache status 0"),
            Some(Line::DiskCache("status 0".to_owned()))
        );
        assert_eq!(parse_line("@pc shaders 120 3"), Some(Line::Shaders(120, 3)));
        assert_eq!(parse_line("@pc end ok"), Some(Line::End));
        assert_eq!(parse_line("@pc end failed"), None);
        assert_eq!(parse_line("INFO larp: start 1"), None);
    }

    #[test]
    fn worker_exit_and_translation_threads() {
        assert_eq!(exit_of(true, true, false, false), Exit::Clean);
        assert_eq!(exit_of(true, false, false, false), Exit::Failed);
        assert_eq!(exit_of(false, false, false, true), Exit::Crashed);
        assert_eq!(exit_of(false, false, true, true), Exit::Hung);
        assert_eq!(translate_threads(32, Some(16)), 8);
        assert_eq!(translate_threads(32, Some(24)), 12);
        assert_eq!(translate_threads(32, Some(64)), 32);
    }
}

/// Driver-blobs pre-warm state ledger & ordering helpers (`W9C+-2` / `26-mandy 532e68d6c`).
///
/// Tracks `warm-driver-blobs.txt` completion marks per `(exe, driver blobs folder)`,
/// abandons a mark after two non-interrupt failures, and orders kept blobs as
/// `early -> slow (longest first) -> rest`, skipping `warm-bad.txt` exclusions.
/// Ready to bridge with `larp_gpu::pipeline::blobs::{warm_driver_blobs_mode, warm_driver_blobs_mark}`
/// once re-exported through `larp-hle`.
#[allow(dead_code)]
pub(crate) mod driver_blobs {
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    pub(crate) const MARK_FILE: &str = "warm-driver-blobs.txt";
    const INTERRUPT_STATUS: &str = "0xc000013a";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Scope {
        Listed,
        All,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Due {
        Due,
        Done(&'static str),
        GaveUp,
    }

    /// Reads `(canonical_lowercase_path, len, mtime_secs)` for `exe` to feed into
    /// `blobs::warm_driver_blobs_mark`.
    pub(crate) fn exe_identity(exe: &Path) -> Option<(PathBuf, u64, u64)> {
        let meta = std::fs::metadata(exe).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let norm = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
        Some((PathBuf::from(norm.to_string_lossy().to_ascii_lowercase()), meta.len(), mtime))
    }

    /// Evaluates whether the driver-blobs warm step is due for `mark` under `scope`
    /// given the contents of `warm-driver-blobs.txt`.
    pub(crate) fn due(text: &str, mark: &str, scope: Scope) -> Due {
        let mut failures = 0u32;
        let mut done: Option<&'static str> = None;
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or_default().trim();
            let Some((line_mark, rest)) = line.split_once(char::is_whitespace) else {
                continue;
            };
            if line_mark != mark {
                continue;
            }
            let rest = rest.trim();
            if rest == "all" {
                done = Some("all");
            } else if rest == "early" && done.is_none() {
                done = Some("early");
            } else if rest.starts_with("failed") && !rest.contains(INTERRUPT_STATUS) {
                failures = failures.saturating_add(1);
            }
        }
        match (done, scope) {
            (Some("all"), _) => Due::Done("all"),
            (Some("early"), Scope::Listed) => Due::Done("early"),
            _ if failures >= 2 => Due::GaveUp,
            _ => Due::Due,
        }
    }

    /// Orders pipeline book indices as: early (longest slow time first, then key),
    /// slow (longest first, then key), then optionally the remaining entries (`all`),
    /// skipping excluded/suspect keys and deduplicating duplicate keys.
    pub(crate) fn order(
        keys: &[String],
        early: &HashSet<&str>,
        slow: &HashMap<&str, f64>,
        excluded: &HashSet<&str>,
        suspect: &HashSet<&str>,
        all: bool,
    ) -> (Vec<usize>, [usize; 3]) {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut e_list: Vec<usize> = Vec::new();
        let mut s_list: Vec<usize> = Vec::new();
        let mut r_list: Vec<usize> = Vec::new();
        for (idx, key) in keys.iter().enumerate() {
            let k = key.as_str();
            if excluded.contains(k) || suspect.contains(k) || !seen.insert(k) {
                continue;
            }
            if early.contains(k) {
                e_list.push(idx);
            } else if slow.contains_key(k) {
                s_list.push(idx);
            } else if all {
                r_list.push(idx);
            }
        }
        let sort_bucket = |bucket: &mut Vec<usize>| {
            bucket.sort_by(|&a, &b| {
                let ta = slow.get(keys[a].as_str()).copied().unwrap_or(0.0);
                let tb = slow.get(keys[b].as_str()).copied().unwrap_or(0.0);
                tb.total_cmp(&ta).then_with(|| keys[a].cmp(&keys[b]))
            });
        };
        sort_bucket(&mut e_list);
        sort_bucket(&mut s_list);
        sort_bucket(&mut r_list);
        let counts = [e_list.len(), s_list.len(), r_list.len()];
        let mut out = Vec::with_capacity(e_list.len() + s_list.len() + r_list.len());
        out.extend(e_list);
        out.extend(s_list);
        out.extend(r_list);
        (out, counts)
    }

    use std::path::PathBuf;

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn driver_blobs_mark_due_and_ordering() {
            let (a, b) = ("aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb");
            assert_eq!(due("", a, Scope::Listed), Due::Due);
            assert_eq!(due(&format!("{b} all # other\n"), b, Scope::All), Due::Done("all"));
            assert_eq!(due(&format!("{a} early\n"), a, Scope::Listed), Due::Done("early"));
            assert_eq!(due(&format!("{a} early\n"), a, Scope::All), Due::Due);
            let once = format!("{a} failed exit code: 0xc0000005\n");
            assert_eq!(due(&once, a, Scope::Listed), Due::Due);
            assert_eq!(due(&format!("{once}{once}"), a, Scope::Listed), Due::GaveUp);
            assert_eq!(
                due(&format!("{once}{a} failed exit code: 0xc000013a\n"), a, Scope::Listed),
                Due::Due
            );

            let keys: Vec<String> = ["r2", "s1", "e2", "x", "e1", "s2", "r1", "e3", "q", "e1"]
                .iter()
                .map(|k| (*k).to_owned())
                .collect();
            let early: HashSet<&str> = ["e1", "e2", "e3", "gone"].into_iter().collect();
            let slow: HashMap<&str, f64> =
                [("s1", 1200.0), ("s2", 4000.0), ("e3", 2500.0), ("x", 9000.0), ("q", 1500.0)].into_iter().collect();
            let out: HashSet<&str> = ["x"].into_iter().collect();
            let suspect: HashSet<&str> = ["q"].into_iter().collect();
            let (ord, counts) = order(&keys, &early, &slow, &out, &suspect, false);
            let named: Vec<&str> = ord.iter().map(|&n| keys[n].as_str()).collect();
            assert_eq!(named, ["e3", "e1", "e2", "s2", "s1"]);
            assert_eq!(counts, [3, 2, 0]);
        }
    }
}
