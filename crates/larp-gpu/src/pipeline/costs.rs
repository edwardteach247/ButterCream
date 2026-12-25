//! Calibrated local pipeline-precompile ETA estimator (`FN2-P0.9` #2).
//!
//! Adapted from `CoinTosser` (`crates/hustler-pc/src/render/costs.rs`,
//! GPL-3.0-or-later): buckets remaining PSOs by `(again, rest, log2(code_size))`
//! and schedules `FIRST = 8` spread samples per bucket upfront so ETA adapts
//! immediately to the local driver/cache behavior instead of staying stuck at
//! "99% done" when a cold driver cache lacks reuse.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// Whether the driver has already seen the programs (`again`) and whether a
/// cached first half exists (`rest`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Kind {
    pub again: bool,
    pub rest: bool,
}

/// Power-of-two `code_size` buckets per `(again, rest)` kind.
pub(crate) const SIZES: usize = 16;
const KINDS: usize = 4;
/// Completed samples required before a bucket estimates itself directly.
const ENOUGH: u32 = 4;
/// Spread samples from each bucket moved upfront when `turn.len() >= MANY`.
pub(crate) const FIRST: usize = 8;
pub(crate) const MANY: usize = 4000;

/// One pipeline scheduled for precompilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Turn {
    /// Original index in the caller's list.
    pub i: usize,
    /// Initial expected cost (ms of a worker thread).
    pub work: u32,
    pub kind: Kind,
    /// Code-size / full-compile weight used for `log2` bucketing and scaling.
    pub whole: u32,
}

impl Turn {
    #[inline]
    pub(crate) fn group(&self) -> usize {
        let size = (u32::BITS - self.whole.leading_zeros()) as usize;
        (usize::from(self.kind.again) * 2 + usize::from(self.kind.rest)) * SIZES + size.min(SIZES - 1)
    }
}

#[derive(Default)]
struct Group {
    all: u32,
    work: u64,
    whole: u64,
    done: AtomicU32,
    whole_done: AtomicU64,
    /// Cumulative elapsed microseconds for completed items in this bucket.
    took_us: AtomicU64,
}

/// Thread-safe per-`(again, rest, log2(code_size))` calibrated ETA estimator.
pub(crate) struct Costs(Vec<Group>);

impl Costs {
    pub(crate) fn of(turn: &[Turn]) -> Self {
        let mut groups: Vec<Group> = (0..KINDS * SIZES).map(|_| Group::default()).collect();
        for t in turn {
            let g = &mut groups[t.group()];
            g.all += 1;
            g.work += u64::from(t.work);
            g.whole += u64::from(t.whole.max(1));
        }
        Self(groups)
    }

    pub(crate) fn done(&self, t: &Turn, took: Duration) {
        let g = &self.0[t.group()];
        g.took_us.fetch_add(took.as_micros() as u64, Relaxed);
        g.whole_done.fetch_add(u64::from(t.whole.max(1)), Relaxed);
        g.done.fetch_add(1, Relaxed);
    }

    /// Returns `(took_ms, left_ms)` across all worker thread-milliseconds.
    pub(crate) fn far(&self) -> (u32, u32) {
        let against = |groups: &[Group]| {
            let (mut expected, mut took) = (0.0, 0.0);
            for g in groups.iter().filter(|g| g.all > 0) {
                expected += g.work as f64 / f64::from(g.all) * f64::from(g.done.load(Relaxed));
                took += g.took_us.load(Relaxed) as f64 / 1000.0;
            }
            (expected > 0.0).then_some(took / expected)
        };
        let whole_scale = against(&self.0).unwrap_or(1.0);
        let (mut so_far, mut left) = (0.0, 0.0);
        for kind in self.0.chunks(SIZES) {
            let of_kind = against(kind).unwrap_or(whole_scale);
            for g in kind.iter().filter(|g| g.all > 0) {
                let done = g.done.load(Relaxed);
                let took = g.took_us.load(Relaxed) as f64 / 1000.0;
                so_far += took;
                left += if done >= ENOUGH {
                    let wd = g.whole_done.load(Relaxed).max(1);
                    g.whole.saturating_sub(wd) as f64 * took / wd as f64
                } else {
                    f64::from(g.all.saturating_sub(done)) * g.work as f64 / f64::from(g.all) * of_kind
                };
            }
        }
        (so_far as u32, left.ceil() as u32)
    }
}

/// Moves `FIRST = 8` spread samples from each bucket upfront (when
/// `turn.len() >= MANY`), placing first-time producers before their `again`
/// consumers so duplicate concurrent compiles are avoided.
pub(crate) fn some_first<P: Hash + Eq>(turn: Vec<Turn>, programs: &dyn Fn(usize) -> P) -> Vec<Turn> {
    if turn.len() < MANY {
        return turn;
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for (at, t) in turn.iter().enumerate() {
        groups.entry(t.group()).or_default().push(at);
    }
    let picked: Vec<usize> = groups
        .values()
        .flat_map(|g| {
            let n = FIRST.min(g.len());
            (0..n).map(move |k| g[k * g.len() / n])
        })
        .collect();
    let (again, new): (Vec<usize>, Vec<usize>) = picked.into_iter().partition(|&at| turn[at].kind.again);
    let firsts: HashMap<P, usize> = turn
        .iter()
        .enumerate()
        .filter(|(_, t)| !t.kind.again)
        .map(|(at, t)| (programs(t.i), at))
        .collect();
    let needed: Vec<usize> = again
        .iter()
        .filter_map(|&at| firsts.get(&programs(turn[at].i)).copied())
        .collect();
    let in_order = |mut some: Vec<usize>| {
        some.sort_unstable();
        some
    };
    let mut taken = HashSet::new();
    let mut order: Vec<usize> = [needed, new, again]
        .into_iter()
        .flat_map(in_order)
        .filter(|&at| taken.insert(at))
        .collect();
    order.extend((0..turn.len()).filter(|at| !taken.contains(at)));
    order.into_iter().map(|at| turn[at]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_start() -> Vec<Turn> {
        let whole = |pair: usize| 20 + (60_000 / (pair + 20)) as u32;
        let new = (0..12_000).map(|p| Turn {
            i: p,
            work: whole(p),
            kind: Kind { again: false, rest: false },
            whole: whole(p),
        });
        let again = (0..28_000).map(|n| Turn {
            i: 12_000 + n,
            work: 3,
            kind: Kind { again: true, rest: false },
            whole: whole(n * 7 % 12_000),
        });
        new.chain(again).collect()
    }

    fn pair(i: usize) -> usize {
        if i < 12_000 { i } else { (i - 12_000) * 7 % 12_000 }
    }

    fn checkpoints(turn: &[Turn], said: &dyn Fn(&Costs, usize) -> f64, takes: &dyn Fn(&Turn) -> f64) -> Vec<(f64, f64)> {
        let costs = Costs::of(turn);
        let all: f64 = turn.iter().map(takes).sum();
        let (mut so_far, mut left) = (0.0, Vec::new());
        for (n, t) in turn.iter().enumerate() {
            if so_far >= all * (left.len() as f64 + 0.5) / 10.0 && left.len() < 10 {
                left.push((said(&costs, n) / all, 1.0 - so_far / all));
            }
            costs.done(t, Duration::from_secs_f64(takes(t) / 1000.0));
            so_far += takes(t);
        }
        left
    }

    #[test]
    fn what_is_left_is_within_a_tenth_from_early_on() {
        let said = |c: &Costs, _: usize| f64::from(c.far().1);
        let uneven = |t: &Turn| 0.6 + (t.i * 37 % 100) as f64 / 125.0;
        let slow = |t: &Turn| (15.0 + f64::from(t.whole) * 1.7) * uneven(t);
        let knows = |t: &Turn| if t.kind.again { 2.0 * uneven(t) } else { slow(t) };
        let turn = some_first(first_start(), &pair);
        for (name, takes) in [("knows", &knows as &dyn Fn(&Turn) -> f64), ("forgets", &slow)] {
            let left = checkpoints(&turn, &said, takes);
            assert!(
                left.len() == 10 && left.iter().all(|(said, is)| (said - is).abs() <= (is / 10.0).max(0.01)),
                "{name}: {left:.3?}"
            );
        }
    }

    #[test]
    fn some_of_each_go_first_and_none_is_lost() {
        let was = first_start();
        let turn = some_first(was.clone(), &pair);
        let mut sorted: Vec<usize> = turn.iter().map(|t| t.i).collect();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..was.len()).collect::<Vec<_>>());
        let at: HashMap<usize, usize> = turn.iter().enumerate().map(|(at, t)| (t.i, at)).collect();
        assert!(turn.iter().filter(|t| t.kind.again).all(|t| at[&t.i] > at[&pair(t.i)]));
        let front = turn.iter().rposition(|t| t.kind.again && at[&t.i] < 1000).unwrap();
        assert!((20..400).contains(&front), "{front}");
        assert!(turn[front + 1..].iter().map(|t| t.i).is_sorted());
        assert_eq!(some_first(was[..MANY - 1].to_vec(), &pair), was[..MANY - 1]);
    }

    #[test]
    fn it_ends_at_nothing_left() {
        let turn = first_start();
        let costs = Costs::of(&turn);
        let expected: u32 = turn.iter().map(|t| t.work).sum();
        let (done, left) = costs.far();
        assert!(done == 0 && left.abs_diff(expected) <= 64, "left={left} expected={expected}");
        turn.iter().for_each(|t| costs.done(t, Duration::from_millis(2)));
        assert_eq!(costs.far(), (2 * turn.len() as u32, 0));
        assert_eq!(Costs::of(&[]).far(), (0, 0));
    }
}
