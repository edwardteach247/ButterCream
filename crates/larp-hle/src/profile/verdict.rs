//! What limits the frame rate, from a capture's figures ([`verdict`]), by
//! plain rules taken in order; the first that holds is the verdict:
//!
//! 1. GPU-bound: the card was busy [`GPU_BOUND`] of the time or more.
//!    Busy is the share of the time something of larp's was queued on the
//!    card (the card's clock), or where that was not measured, the share
//!    a list with timestamps ran.
//! 2. CPU-bound: a thread was busy [`THREAD_FULL`] of the time or more
//!    while the card idled for part of each frame (rule 1 did not hold).
//!    In the title, if the busiest such thread is one of the title's own;
//!    in larp, if it is one that does larp's share of a frame (recording,
//!    submission, present, larp's other frame threads:
//!    `threads::Group::larps`). Threads of the driver, of pipeline
//!    creation, audio or Windows do not count here: they are not what a
//!    frame waits for.
//! 3. Present- or pacing-bound: the title's present call, or its blocking
//!    waits for a frame event (the frame clock, which the frame-rate cap
//!    sets, and frame generation's pacing behind it), took [`PACING`] of
//!    the frame or more.
//! 4. Otherwise no single limit: what each side took is said.
//!
//! Then the three things to look at first ([`Verdict::look_at`]): of what
//! the capture measured (the heaviest kinds of the card's work, the
//! busiest threads, the waits in the present and for the frame clock,
//! larp's preparing of submissions, the card waiting for a submission,
//! hitches and pipelines made), those of the verdict's kind first, then
//! the rest, each by its share of a frame (a thread's by its share of the
//! capture).

use super::threads::Group;

/// Rule 1's share of the time the card is busy.
pub(crate) const GPU_BOUND: f64 = 0.95;
/// Rule 2's share of the time a thread is busy: about 100%.
pub(crate) const THREAD_FULL: f64 = 0.90;
/// Rule 3's share of a frame in the present or the frame clock's waits.
pub(crate) const PACING: f64 = 0.20;
/// A frame of the slowest thousandth this many times the median one is a
/// hitch worth looking at.
pub(crate) const HITCH: f64 = 2.0;

/// The figures the verdict is made from.
#[derive(Debug, Clone, Default)]
pub(crate) struct Facts {
    /// The title's mean frame time and median, and the 0.1% low's frame
    /// time, in milliseconds.
    pub frame_ms: f64,
    pub median_ms: f64,
    pub low_01_ms: f64,
    /// The frame clock's interval (the frame-rate cap), in milliseconds.
    pub frame_clock_ms: f64,
    /// Shares of the time (0 to 1) the card had something of larp's
    /// queued (the card's clock), and ran a list with timestamps.
    pub card_queued: Option<f64>,
    pub card_working: Option<f64>,
    /// Threads: name, group, busy share (0 to 1).
    pub threads: Vec<(String, Group, f64)>,
    /// Milliseconds a frame: the title's present call, its blocking waits
    /// for a frame event, larp preparing submissions, and the graphics
    /// queue idle because no submission had been sent.
    pub present_ms: f64,
    pub frame_wait_ms: f64,
    pub preparing_ms: f64,
    pub unsent_ms: f64,
    /// The card's work by kind: name and milliseconds a frame, heaviest
    /// first; and all of it, both queues, milliseconds a frame.
    pub kinds: Vec<(String, f64)>,
    pub card_ms: f64,
    /// Host pipelines compiled during the capture.
    pub pipelines_compiled: u64,
}

/// What limits the frame rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bound {
    Gpu,
    CpuTitle,
    CpuLarp,
    Pacing,
    Mixed,
}

impl Bound {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Bound::Gpu => "GPU-bound",
            Bound::CpuTitle => "CPU-bound in the title",
            Bound::CpuLarp => "CPU-bound in larp's own work",
            Bound::Pacing => "present- or pacing-bound",
            Bound::Mixed => "no single limit",
        }
    }
}

/// The verdict: what limits, why (the rule's figures), what else is near a
/// limit, and the three things to look at first.
#[derive(Debug, Clone)]
pub(crate) struct Verdict {
    pub bound: Bound,
    pub why: String,
    pub also: Vec<String>,
    pub look_at: Vec<String>,
}

fn pct(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

/// The card's busy share the rules go by ([`Facts::card_queued`], else
/// [`Facts::card_working`]).
pub(crate) fn card_busy(f: &Facts) -> Option<f64> {
    f.card_queued.or(f.card_working)
}

/// The rules of the module's text, in order.
pub(crate) fn verdict(f: &Facts) -> Verdict {
    let frame = f.frame_ms.max(1e-6);
    let busy = card_busy(f);
    let card = busy.map_or("not measured".to_owned(), pct);
    let busiest = |of: &dyn Fn(Group) -> bool| {
        f.threads.iter().filter(|t| of(t.1)).max_by(|a, b| a.2.total_cmp(&b.2)).cloned()
    };
    let title = busiest(&|g| g == Group::Title);
    let larp = busiest(&|g| g.larps());
    let full = |t: &Option<(String, Group, f64)>| t.as_ref().is_some_and(|t| t.2 >= THREAD_FULL);
    let wait_share = f.present_ms.max(f.frame_wait_ms) / frame;
    let capped = f.frame_clock_ms > 0.0 && f.frame_ms <= f.frame_clock_ms * 1.03;
    let mut also = Vec::new();
    let (bound, why) = if busy.is_some_and(|b| b >= GPU_BOUND) {
        let top = f.kinds.first().map_or(String::new(), |(name, ms)| {
            format!("; its heaviest work: {name}, {ms:.2} ms a frame")
        });
        (Bound::Gpu, format!("the card was busy {card} of the time (rule 1: {} or more){top}", pct(GPU_BOUND)))
    } else if full(&title) || full(&larp) {
        let pick = |t: &Option<(String, Group, f64)>| t.clone().unwrap_or((String::new(), Group::Other, 0.0));
        let (t, l) = (pick(&title), pick(&larp));
        let (first, second, bound) =
            if t.2 >= l.2 { (t, l, Bound::CpuTitle) } else { (l, t, Bound::CpuLarp) };
        if second.2 >= THREAD_FULL {
            also.push(format!("{} ({}) was busy {} as well", second.0, second.1.key(), pct(second.2)));
        }
        let name = if first.0.is_empty() { "an unnamed thread".to_owned() } else { first.0.clone() };
        let why = format!(
            "{name} ({}) was busy {} of the time (rule 2: {} or more) while the card was busy {card}, idle for part of \
             each frame",
            first.1.key(),
            pct(first.2),
            pct(THREAD_FULL)
        );
        (bound, why)
    } else if wait_share >= PACING {
        let (what, ms) = if f.present_ms >= f.frame_wait_ms {
            ("the title's present call", f.present_ms)
        } else {
            ("the title's waits for the frame clock", f.frame_wait_ms)
        };
        let mut why = format!(
            "{what} took {ms:.2} ms of each {:.2} ms frame, {} (rule 3: {} or more); the card was busy {card}",
            f.frame_ms,
            pct(ms / frame),
            pct(PACING)
        );
        if capped {
            why.push_str(&format!(
                "; the title runs at its frame-rate cap ({:.0} fps, F10 > Picture > Frame-rate cap): there is room to spare",
                1000.0 / f.frame_clock_ms
            ));
        }
        (Bound::Pacing, why)
    } else {
        let thread = |t: &Option<(String, Group, f64)>| {
            t.as_ref().map_or("none".to_owned(), |t| format!("{} {}", if t.0.is_empty() { "unnamed" } else { &t.0 }, pct(t.2)))
        };
        let why = format!(
            "the card was busy {card}, under {}; the busiest title thread {} and larp thread {}, under {}; the present \
             and the frame clock's waits {} of a frame, under {}",
            pct(GPU_BOUND),
            thread(&title),
            thread(&larp),
            pct(THREAD_FULL),
            pct(wait_share),
            pct(PACING)
        );
        (Bound::Mixed, why)
    };
    if bound != Bound::Gpu && busy.is_some_and(|b| b >= 0.85) {
        also.push(format!("the card was busy {card}, near rule 1's {}", pct(GPU_BOUND)));
    }
    if bound != Bound::Pacing && wait_share >= PACING / 2.0 {
        also.push(format!("the present and the frame clock's waits took {} of a frame", pct(wait_share)));
    }
    if f.median_ms > 0.0 && f.low_01_ms >= HITCH * f.median_ms {
        also.push(format!(
            "hitches: the slowest 0.1% of frames took {:.1} ms, {:.1} times the median {:.1} ms",
            f.low_01_ms,
            f.low_01_ms / f.median_ms,
            f.median_ms
        ));
    }
    Verdict { bound, why, also, look_at: look_at(f, bound) }
}

/// The three things to look at first, for `bound` ([`Verdict::look_at`]).
fn look_at(f: &Facts, bound: Bound) -> Vec<String> {
    let frame = f.frame_ms.max(1e-6);
    // (of the verdict's kind, share, text)
    let mut found: Vec<(bool, f64, String)> = Vec::new();
    let card_ms = f.card_ms.max(1e-6);
    for (name, ms) in f.kinds.iter().take(5) {
        found.push((
            bound == Bound::Gpu,
            ms / frame,
            format!(
                "the card's work \"{name}\": {ms:.2} ms a frame, {} of the card's time; its programs and passes are in the \
                 tables below",
                pct(ms / card_ms)
            ),
        ));
    }
    for (name, group, busy) in &f.threads {
        if *busy < 0.5 {
            continue;
        }
        let mine = match bound {
            Bound::CpuTitle => *group == Group::Title,
            Bound::CpuLarp => group.larps(),
            _ => false,
        };
        let name = if name.is_empty() { "an unnamed thread" } else { name };
        found.push((mine, *busy, format!("thread {name} ({}): busy {} of the capture", group.key(), pct(*busy))));
    }
    let pacing = bound == Bound::Pacing;
    found.push((pacing, f.present_ms / frame, format!("the title's present call: {:.2} ms a frame", f.present_ms)));
    found.push((
        pacing,
        f.frame_wait_ms / frame,
        format!(
            "the title's waits for the frame clock: {:.2} ms a frame (the cap's interval is {:.2} ms)",
            f.frame_wait_ms, f.frame_clock_ms
        ),
    ));
    found.push((
        bound == Bound::CpuLarp,
        f.preparing_ms / frame,
        format!("larp preparing submissions (copies of the title's memory): {:.2} ms a frame", f.preparing_ms),
    ));
    found.push((
        matches!(bound, Bound::CpuLarp | Bound::CpuTitle),
        f.unsent_ms / frame,
        format!(
            "the card waiting with nothing of larp's sent: {:.2} ms a frame on the graphics queue (the CPU side did not \
             feed it)",
            f.unsent_ms
        ),
    ));
    if f.median_ms > 0.0 && f.low_01_ms >= HITCH * f.median_ms {
        found.push((
            false,
            ((f.low_01_ms - f.median_ms) / f.low_01_ms).clamp(0.0, 1.0),
            format!(
                "hitches: the slowest 0.1% of frames took {:.1} ms against a median of {:.1} ms{}",
                f.low_01_ms,
                f.median_ms,
                if f.pipelines_compiled > 0 {
                    format!("; {} host pipelines were compiled during the capture", f.pipelines_compiled)
                } else {
                    String::new()
                }
            ),
        ));
    }
    found.retain(|(_, share, _)| share.is_finite() && *share >= 0.02);
    found.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    found.into_iter().take(3).map(|(_, _, text)| text).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capture at 60 fps with nothing near a limit.
    fn calm() -> Facts {
        Facts {
            frame_ms: 16.7,
            median_ms: 16.7,
            low_01_ms: 20.0,
            frame_clock_ms: 8.3,
            card_queued: Some(0.6),
            card_working: Some(0.55),
            threads: vec![
                ("title-main".into(), Group::Title, 0.5),
                ("".into(), Group::Recording, 0.4),
                ("larp-pipelines-0".into(), Group::Pipelines, 0.99),
            ],
            present_ms: 0.5,
            frame_wait_ms: 1.0,
            preparing_ms: 1.0,
            unsent_ms: 3.0,
            kinds: vec![("draws: vertex a + pixel b".into(), 4.0), ("compute c".into(), 2.0)],
            card_ms: 9.0,
            pipelines_compiled: 0,
        }
    }

    #[test]
    fn gpu_bound_at_95_percent() {
        let mut f = calm();
        f.card_queued = Some(0.96);
        // A thread at 100% does not change it: the card is the limit.
        f.threads[0].2 = 1.0;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::Gpu);
        assert!(v.why.contains("96%"), "{}", v.why);
        // The heaviest kinds of work come first.
        assert!(v.look_at[0].contains("draws: vertex a + pixel b"), "{:?}", v.look_at);
        f.card_queued = Some(0.94);
        f.threads[0].2 = 0.5;
        assert_eq!(verdict(&f).bound, Bound::Mixed);
        // Without the card's clock, the timestamps' share.
        f.card_queued = None;
        f.card_working = Some(0.97);
        assert_eq!(verdict(&f).bound, Bound::Gpu);
    }

    #[test]
    fn cpu_bound_in_the_title_or_in_larp() {
        let mut f = calm();
        f.threads[0].2 = 0.97;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::CpuTitle);
        assert!(v.look_at[0].contains("title-main"), "{:?}", v.look_at);
        // larp's recording thread busier: larp's.
        f.threads[1].2 = 0.99;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::CpuLarp);
        assert!(v.also.iter().any(|a| a.contains("title-main")), "{:?}", v.also);
        // Pipeline creation at 99% is not what a frame waits for.
        f.threads[0].2 = 0.5;
        f.threads[1].2 = 0.5;
        assert_eq!(verdict(&f).bound, Bound::Mixed);
        // Under 90% is not near 100%.
        f.threads[0].2 = 0.89;
        assert_eq!(verdict(&f).bound, Bound::Mixed);
    }

    #[test]
    fn pacing_bound_by_the_present_or_the_frame_clock() {
        let mut f = calm();
        f.frame_wait_ms = 8.0;
        f.frame_clock_ms = 16.66;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::Pacing);
        assert!(v.why.contains("frame clock"), "{}", v.why);
        assert!(v.why.contains("cap (60 fps"), "{}", v.why);
        assert!(v.look_at[0].contains("frame clock"), "{:?}", v.look_at);
        f.frame_wait_ms = 1.0;
        f.present_ms = 4.0;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::Pacing);
        assert!(v.why.contains("present call"), "{}", v.why);
        // Under a fifth of the frame is not.
        f.present_ms = 3.0;
        assert_eq!(verdict(&f).bound, Bound::Mixed);
        // A thread at its limit comes before the waits.
        f.present_ms = 8.0;
        f.threads[0].2 = 0.95;
        assert_eq!(verdict(&f).bound, Bound::CpuTitle);
    }

    #[test]
    fn three_things_to_look_at() {
        let mut f = calm();
        f.low_01_ms = 50.0;
        f.pipelines_compiled = 12;
        let v = verdict(&f);
        assert_eq!(v.bound, Bound::Mixed);
        assert_eq!(v.look_at.len(), 3);
        // By share: the pipeline thread (99%), the hitches (67%), the
        // title's main thread (50%); the heaviest work (24% of a frame)
        // after them.
        assert!(v.look_at[0].contains("larp-pipelines-0"), "{:?}", v.look_at);
        assert!(v.look_at[1].contains("hitches") && v.look_at[1].contains("12 host pipelines"), "{:?}", v.look_at);
        assert!(v.look_at[2].contains("title-main"), "{:?}", v.look_at);
        f.threads[0].2 = 0.3;
        assert!(verdict(&f).look_at[2].contains("draws: vertex a"));
        assert!(v.also.iter().any(|a| a.starts_with("hitches")), "{:?}", v.also);
        // Nothing measured: nothing to say, and no panic.
        let v = verdict(&Facts::default());
        assert_eq!(v.bound, Bound::Mixed);
        assert!(v.look_at.is_empty(), "{:?}", v.look_at);
    }
}
