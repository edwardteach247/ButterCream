//! `W8C-2` (`LARP_JOIN_SENDS` / `LARP_JOIN_SENDS_CLOCK`, ported from Mangrove `origin/vir`):
//! Coalesces consecutive same-queue `ExecuteCommandLists` calls within a submission
//! into a single WDDM `ExecuteCommandLists` call, flushing strictly ahead of every
//! queue operation (`Signal`, `Wait`, `UpdateTileMappings`, `rt::buildq::boundary`,
//! `QueueJob`, `Present`) and respecting D3D12 call-end common-state decay via
//! [`Leaves`] (`Nothing` / `States` / `Cut`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

fn parse_opt_in(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    })
}

/// `LARP_JOIN_SENDS` (opt-in `=1`; `=0` logs unjoined baseline counts).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_opt_in("LARP_JOIN_SENDS");
        if on {
            tracing::info!(
                "sendjoin: consecutive same-queue ExecuteCommandLists calls joined ahead of next queue op (LARP_JOIN_SENDS=1)"
            );
        }
        on
    })
}

/// `LARP_JOIN_SENDS_CLOCK` (opt-in `=1`, active only when `LARP_JOIN_SENDS=1`):
/// defers `Host::card_sent` clock signals behind joined sends and closes calls
/// behind lists that rely on D3D12 call-end common-state decay ([`Leaves::States`]).
pub(crate) fn clock_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && parse_opt_in("LARP_JOIN_SENDS_CLOCK");
        if on {
            tracing::info!(
                "sendjoin: card clock signals deferred behind joined sends with Leaves::States call-end enforcement (LARP_JOIN_SENDS_CLOCK=1)"
            );
        }
        on
    })
}

/// What the last list of a send leaves to the end of its `ExecuteCommandLists` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Leaves {
    /// Nothing: everything it wrote is behind a barrier of its own, in the state or
    /// layout that later lists name. Another list may follow it in the same call.
    Nothing,
    /// Something, or not known: buffers it wrote rely on decaying back to `COMMON`
    /// at the end of the `ExecuteCommandLists` call.
    States,
    /// Its call must end behind it unconditionally (explicit execution scope cut).
    Cut,
}

/// Whether call/send counts are tracked and logged (whenever `LARP_JOIN_SENDS` is set).
pub(crate) fn counted() -> bool {
    static SET: OnceLock<bool> = OnceLock::new();
    *SET.get_or_init(|| std::env::var_os("LARP_JOIN_SENDS").is_some())
}

thread_local! {
    /// Whether this thread is inside `Host::submit`: lists are held only inside a
    /// submission whose `Joining` drop & trailing `Signal` are guaranteed to flush them.
    static SUBMITTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn submitting(now: bool) -> bool {
    SUBMITTING.replace(now)
}

pub(crate) fn in_submission() -> bool {
    SUBMITTING.get()
}

/// Lists held for one host queue until its next non-list operation.
#[derive(Debug)]
pub(crate) struct Joiner<T> {
    held: Vec<T>,
    /// The last list held needs its `ExecuteCommandLists` call to end behind it.
    shut: bool,
    /// The card's clock is owed a signal behind what is held (`LARP_JOIN_SENDS_CLOCK`).
    owed: bool,
}

impl<T> Default for Joiner<T> {
    fn default() -> Self {
        Self { held: Vec::new(), shut: false, owed: false }
    }
}

impl<T: Clone> Joiner<T> {
    /// Holds `lists` behind any previously held lists, or dispatches immediately
    /// when `now` is true (outside submission or queue is currently GPU-idle).
    pub(crate) fn send(
        &mut self,
        lists: &[T],
        shut: bool,
        now: bool,
        mut call: impl FnMut(&[T]),
        mut clock: impl FnMut(),
    ) {
        if self.shut {
            self.flush(&mut call, &mut clock);
        }
        // `W12C-9a` (`Mangrove a10740ca`, `dot`, GPL-3.0-or-later): when sending
        // immediately with nothing held and no clock owed, borrow `lists` directly
        // to bypass `held.extend_from_slice` COM `AddRef`/`Release` churn.
        if now && self.held.is_empty() && !self.owed {
            if !lists.is_empty() {
                call(lists);
            }
            return;
        }
        self.held.extend_from_slice(lists);
        self.shut = shut && !self.held.is_empty();
        if now {
            self.flush(call, clock);
        }
    }

    /// Flushes held lists as one `ExecuteCommandLists` call ahead of any non-list
    /// queue operation (`Signal`, `Wait`, `UpdateTileMappings`, `Present`, etc.).
    pub(crate) fn flush(&mut self, call: impl FnOnce(&[T]), clock: impl FnOnce()) {
        if !self.held.is_empty() {
            call(&self.held);
            self.held.clear();
        }
        self.shut = false;
        if std::mem::take(&mut self.owed) {
            clock();
        }
    }

    /// Records a card-clock signal: fires immediately when nothing is held, else
    /// defers directly behind the flushed `ExecuteCommandLists` call.
    pub(crate) fn sent(&mut self, clock: impl FnOnce()) {
        if self.held.is_empty() {
            clock();
        } else {
            self.owed = true;
        }
    }

    #[cfg(test)]
    fn held(&self) -> usize {
        self.held.len()
    }
}

static CALLS: AtomicU64 = AtomicU64::new(0);
static LISTS: AtomicU64 = AtomicU64::new(0);
static SENDS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn asked(lists: usize) {
    if lists != 0 && counted() {
        SENDS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn called(lists: usize) {
    if counted() {
        CALLS.fetch_add(1, Ordering::Relaxed);
        LISTS.fetch_add(lists as u64, Ordering::Relaxed);
    }
}

pub(crate) fn take() -> (u64, u64, u64) {
    (
        SENDS.swap(0, Ordering::Relaxed),
        CALLS.swap(0, Ordering::Relaxed),
        LISTS.swap(0, Ordering::Relaxed),
    )
}

pub(crate) fn line(frames: f64) -> Option<String> {
    if !counted() {
        return None;
    }
    let (sends, calls, lists) = take();
    if frames <= 0.0 || calls == 0 {
        return None;
    }
    Some(format!(
        "host queue calls per frame: {:.1} ExecuteCommandLists calls for {:.1} sends of {:.1} lists ({})",
        calls as f64 / frames,
        sends as f64 / frames,
        lists as f64 / frames,
        if on() {
            "LARP_JOIN_SENDS=1: sends back to back joined"
        } else {
            "LARP_JOIN_SENDS=0: a call a send, counted"
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Reached {
        Call(Vec<u32>),
        Op(u32),
    }

    #[derive(Debug, Clone)]
    enum Asked {
        Send(Vec<u32>, bool),
        Op(u32),
    }

    fn unasked() {
        panic!("a clock's signal that nobody owes");
    }

    fn apart(asked: &[Asked]) -> Vec<Reached> {
        asked
            .iter()
            .map(|a| match a {
                Asked::Send(lists, _) => Reached::Call(lists.clone()),
                Asked::Op(op) => Reached::Op(*op),
            })
            .collect()
    }

    fn joined(asked: &[Asked], planted: bool) -> Vec<Reached> {
        let mut out = Vec::new();
        let mut j = Joiner::default();
        for a in asked {
            match a {
                Asked::Send(lists, idle) => {
                    j.send(lists, false, *idle, |l| out.push(Reached::Call(l.to_vec())), unasked);
                }
                Asked::Op(op) => {
                    if !planted {
                        j.flush(|l| out.push(Reached::Call(l.to_vec())), unasked);
                    }
                    out.push(Reached::Op(*op));
                }
            }
        }
        j.flush(|l| out.push(Reached::Call(l.to_vec())), unasked);
        assert_eq!(j.held(), 0);
        out
    }

    fn order(reached: &[Reached]) -> Vec<Result<u32, u32>> {
        reached
            .iter()
            .flat_map(|r| match r {
                Reached::Call(lists) => lists.iter().map(|&l| Ok(l)).collect::<Vec<_>>(),
                Reached::Op(op) => vec![Err(*op)],
            })
            .collect()
    }

    fn calls(reached: &[Reached]) -> usize {
        reached.iter().filter(|r| matches!(r, Reached::Call(_))).count()
    }

    fn run(seed: u64, len: usize) -> Vec<Asked> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut list = 0;
        (0..len)
            .map(|n| {
                if next() % 4 == 0 {
                    Asked::Op(n as u32)
                } else {
                    let lists = (0..1 + next() % 3)
                        .map(|_| {
                            list += 1;
                            list
                        })
                        .collect();
                    Asked::Send(lists, next() % 5 == 0)
                }
            })
            .collect()
    }

    #[test]
    fn joined_sends_reach_the_queue_in_the_order_asked() {
        let mut fewer = 0;
        for seed in 0..400 {
            let asked = run(seed, 60);
            let (a, j) = (apart(&asked), joined(&asked, false));
            assert_eq!(order(&j), order(&a), "seed {seed}");
            assert!(calls(&j) <= calls(&a), "seed {seed}");
            fewer += usize::from(calls(&j) < calls(&a));
        }
        assert!(fewer > 300, "joining saved a call in only {fewer} of 400 runs");
        let asked = [
            Asked::Send(vec![1], false),
            Asked::Send(vec![2, 3], false),
            Asked::Op(9),
            Asked::Send(vec![4], false),
        ];
        assert_eq!(
            joined(&asked, false),
            [Reached::Call(vec![1, 2, 3]), Reached::Op(9), Reached::Call(vec![4])]
        );
        let asked = [
            Asked::Send(vec![1], false),
            Asked::Send(vec![2], true),
            Asked::Send(vec![3], false),
            Asked::Op(9),
        ];
        assert_eq!(
            joined(&asked, false),
            [Reached::Call(vec![1, 2]), Reached::Call(vec![3]), Reached::Op(9)]
        );
    }

    #[test]
    fn a_join_across_an_operation_is_caught() {
        let asked = [Asked::Send(vec![1], false), Asked::Op(9), Asked::Send(vec![2], false)];
        assert_eq!(order(&joined(&asked, true)), [Err(9), Ok(1), Ok(2)]);
        assert_ne!(order(&joined(&asked, true)), order(&apart(&asked)));
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum Queued {
        Call(Vec<u32>),
        Clock(u64),
        Op(u32),
    }

    #[derive(Debug, Clone, Copy)]
    enum Step {
        Send(u32, Leaves, bool),
        Op(u32),
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Plant {
        None,
        ClockFirst,
        ValueFirst,
        NeverShut,
    }

    #[derive(Debug, Default)]
    struct Clocked {
        queued: Vec<Queued>,
        given: Vec<(u64, u64)>,
    }

    fn clocked(steps: &[Step], plant: Plant) -> Clocked {
        use std::cell::{Cell, RefCell};
        let queued = RefCell::new(Vec::new());
        let value = Cell::new(0u64);
        let mut given = Vec::new();
        let mut j = Joiner::default();
        let call = |l: &[u32]| queued.borrow_mut().push(Queued::Call(l.to_vec()));
        let clock = || {
            if plant != Plant::ValueFirst {
                value.set(value.get() + 1);
            }
            queued.borrow_mut().push(Queued::Clock(value.get()));
        };
        let newest = |q: &[Queued]| {
            q.iter()
                .filter_map(|q| if let Queued::Clock(v) = q { Some(*v) } else { None })
                .max()
                .unwrap_or(0)
        };
        for &step in steps {
            match step {
                Step::Send(list, leaves, idle) => {
                    let shut = leaves == Leaves::States && plant != Plant::NeverShut;
                    j.send(&[list], shut, idle, call, clock);
                    given.push((value.get(), newest(&queued.borrow())));
                    if plant == Plant::ValueFirst {
                        value.set(value.get() + 1);
                    }
                    if plant == Plant::ClockFirst {
                        clock();
                    } else {
                        j.sent(clock);
                    }
                }
                Step::Op(op) => {
                    j.flush(call, clock);
                    queued.borrow_mut().push(Queued::Op(op));
                }
            }
            given.push((value.get(), newest(&queued.borrow())));
        }
        j.flush(call, clock);
        given.push((value.get(), newest(&queued.borrow())));
        assert!(j.held.is_empty() && !j.owed && !j.shut);
        Clocked { queued: queued.into_inner(), given }
    }

    fn steps(seed: u64) -> Vec<Step> {
        run(seed, 60)
            .into_iter()
            .flat_map(|a| match a {
                Asked::Send(lists, idle) => lists
                    .iter()
                    .map(|&l| Step::Send(l, if l % 3 == 0 { Leaves::States } else { Leaves::Nothing }, idle))
                    .collect(),
                Asked::Op(op) => vec![Step::Op(op)],
            })
            .collect()
    }

    fn in_order(steps: &[Step], c: &Clocked) -> bool {
        let asked: Vec<Result<u32, u32>> = steps
            .iter()
            .map(|s| match s {
                Step::Send(l, ..) => Ok(*l),
                Step::Op(op) => Err(*op),
            })
            .collect();
        let ran: Vec<Result<u32, u32>> = c
            .queued
            .iter()
            .flat_map(|q| match q {
                Queued::Call(l) => l.iter().map(|&l| Ok(l)).collect(),
                Queued::Op(op) => vec![Err(*op)],
                Queued::Clock(_) => vec![],
            })
            .collect();
        asked == ran
    }

    fn clock_behind(c: &Clocked) -> bool {
        let mut owed = false;
        for q in &c.queued {
            match q {
                Queued::Call(_) => owed = true,
                Queued::Clock(_) => owed = false,
                Queued::Op(_) if owed => return false,
                Queued::Op(_) => {}
            }
        }
        !owed && !matches!(c.queued.first(), Some(Queued::Clock(_)))
    }

    fn nobody_hangs(c: &Clocked) -> bool {
        c.given.iter().all(|&(told, on_queue)| told <= on_queue)
    }

    fn calls_end(steps: &[Step], c: &Clocked) -> bool {
        let leaves = |list: u32| steps.iter().any(|s| matches!(s, Step::Send(l, Leaves::States, _) if *l == list));
        c.queued.iter().all(|q| match q {
            Queued::Call(l) => l[..l.len() - 1].iter().all(|&l| !leaves(l)),
            _ => true,
        })
    }

    #[test]
    fn the_clock_signals_behind_joined_sends() {
        use Queued::{Call, Clock, Op};
        const N: Leaves = Leaves::Nothing;
        const S: Leaves = Leaves::States;
        let asked = [
            Step::Send(1, N, false),
            Step::Send(2, N, false),
            Step::Send(3, S, false),
            Step::Op(8),
            Step::Send(4, S, false),
            Step::Op(9),
        ];
        assert_eq!(
            clocked(&asked, Plant::None).queued,
            [Call(vec![1, 2, 3]), Clock(1), Op(8), Call(vec![4]), Clock(2), Op(9)]
        );
        let asked = [
            Step::Send(1, S, false),
            Step::Send(2, N, false),
            Step::Send(3, S, false),
            Step::Op(9),
        ];
        assert_eq!(
            clocked(&asked, Plant::None).queued,
            [Call(vec![1]), Clock(1), Call(vec![2, 3]), Clock(2), Op(9)]
        );
    }

    #[test]
    fn joined_behind_the_clock_keeps_order_and_hangs_nobody() {
        let mut fewer = 0;
        for seed in 0..400 {
            let asked = steps(seed);
            let c = clocked(&asked, Plant::None);
            assert!(in_order(&asked, &c), "seed {seed}");
            assert!(clock_behind(&c), "seed {seed}");
            assert!(nobody_hangs(&c), "seed {seed}");
            assert!(calls_end(&asked, &c), "seed {seed}");
            let sends = asked.iter().filter(|s| matches!(s, Step::Send(..))).count();
            fewer += usize::from(c.queued.iter().filter(|q| matches!(q, Queued::Call(_))).count() < sends);
        }
        assert!(fewer > 300, "joining saved a call in only {fewer} of 400 runs");
    }

    #[test]
    fn immediate_send_borrows_without_cloning() {
        use std::cell::Cell;
        use std::rc::Rc;

        #[derive(Debug)]
        struct CountedClone {
            id: u32,
            clones: Rc<Cell<usize>>,
        }
        impl Clone for CountedClone {
            fn clone(&self) -> Self {
                self.clones.set(self.clones.get() + 1);
                Self { id: self.id, clones: Rc::clone(&self.clones) }
            }
        }

        let clones = Rc::new(Cell::new(0usize));
        let items = [
            CountedClone { id: 1, clones: Rc::clone(&clones) },
            CountedClone { id: 2, clones: Rc::clone(&clones) },
        ];
        let mut j: Joiner<CountedClone> = Joiner::default();
        let mut seen = Vec::new();
        // Immediate send with nothing held and no clock owed must borrow directly: 0 clones.
        j.send(&items, true, true, |s| seen.extend(s.iter().map(|x| x.id)), unasked);
        assert_eq!(seen, [1, 2]);
        assert_eq!(clones.get(), 0, "immediate send with empty joiner must not clone");
        assert!(!j.shut && j.held.is_empty() && !j.owed);

        // Empty slice on immediate fast path must not invoke `call`.
        let mut called_empty = false;
        j.send(&[], false, true, |_| called_empty = true, unasked);
        assert!(!called_empty);
        assert_eq!(clones.get(), 0);

        // Deferred send still clones into `held`, and a subsequent `shut` flush +
        // immediate send borrows the second slice without cloning it.
        j.send(&items[..1], true, false, |_| panic!("should defer"), unasked);
        assert_eq!(clones.get(), 1);
        let mut batches: Vec<Vec<u32>> = Vec::new();
        let mut clocks = 0usize;
        j.sent(|| clocks += 1);
        j.send(&items[1..], false, true, |s| batches.push(s.iter().map(|x| x.id).collect()), || clocks += 1);
        assert_eq!(batches, vec![vec![1], vec![2]]);
        assert_eq!(clones.get(), 1, "post-shut immediate send must borrow without extra clone");
        assert_eq!(clocks, 1);
    }
}
