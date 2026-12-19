//! A capture's two files, made from what it gathered ([`Profile`]): a
//! report for people ([`markdown`]) and the same figures as rows for a
//! spreadsheet ([`csv`]: section, name, detail, value, unit; each frame's
//! time at the end).

use std::fmt::Write as _;

use larp_gpu::profile::{Stretches, Window};

use super::stats::{FrameStats, frame_stats, rate};
use super::threads::{Compared, Group, roles_text};
use super::verdict::{self, Facts, GPU_BOUND, HITCH, PACING, THREAD_FULL, Verdict};

/// What a capture gathered, and about the machine.
pub(crate) struct Profile {
    /// When it began, local time ("2026-12-05 21:14:03").
    pub began: String,
    pub window: Window,
    pub cpu: Compared,
    /// The processor's name, and the logical processors larp may use.
    pub processor: String,
    pub processors: usize,
}

/// Rows in each table of the card's work.
const TOP: usize = 25;
/// Threads listed one by one: those busy this share of the capture or
/// more.
const THREAD_LEAST: f64 = 0.01;

const QUEUES: [&str; 2] = ["graphics", "compute"];

/// The frames the card's and the waits' figures a frame are over: those
/// presented while the card's sums were on.
fn frames(p: &Profile) -> f64 {
    match p.window.card.frames {
        0 => p.window.frames.len().max(1) as f64,
        n => n as f64,
    }
}

/// The share of the time something of larp's was queued on the card, by
/// the card's clock over the frame line's seconds in the capture.
pub(crate) fn queued(w: &Window) -> Option<f64> {
    (w.seconds.ms > 0.0).then(|| (1.0 - w.seconds.idle_ms / w.seconds.ms).clamp(0.0, 1.0))
}

/// The share of the time a list with timestamps ran: on either queue
/// where their clocks could be put side by side, else on the graphics
/// queue.
pub(crate) fn working(w: &Window) -> Option<f64> {
    if let Some((busy, span)) = w.card.either.filter(|e| e.1 > 0.0) {
        return Some((busy / span).clamp(0.0, 1.0));
    }
    queue_busy(&w.card.queues[0])
}

fn queue_busy(q: &larp_gpu::profile::QueueTime) -> Option<f64> {
    (q.span_ms > 0.0).then(|| ((q.span_ms - q.idle_ms) / q.span_ms).clamp(0.0, 1.0))
}

/// The figures the verdict goes by.
pub(crate) fn facts(p: &Profile) -> Facts {
    let w = &p.window;
    let n = frames(p);
    let title = frame_stats(&w.frames);
    Facts {
        frame_ms: title.mean_ms,
        median_ms: title.p50_ms,
        low_01_ms: title.low_01_ms,
        frame_clock_ms: w.frame_clock_ms,
        card_queued: queued(w),
        card_working: working(w),
        threads: p.cpu.threads.iter().map(|t| (t.name.clone(), t.group, t.busy)).collect(),
        present_ms: w.waits.present.ms / n,
        frame_wait_ms: w.waits.frame_event_waits.ms / n,
        preparing_ms: if w.seconds.frames > 0.0 { w.seconds.preparing_ms / w.seconds.frames } else { 0.0 },
        unsent_ms: w.card.queues[0].unsent_ms / n,
        kinds: w.card.kinds.iter().map(|k| (described(k), k.ms / n)).collect(),
        card_ms: (w.card.queues[0].ms + w.card.queues[1].ms) / n,
        pipelines_compiled: w.pipelines_compiled,
    }
}

/// A kind of work's name, with its queue if not the graphics queue.
fn described(k: &Stretches) -> String {
    if k.queue == 0 { k.name.clone() } else { format!("{} (compute queue)", k.name) }
}

fn pct(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

fn pct_or(share: Option<f64>) -> String {
    share.map_or("not measured".to_owned(), pct)
}

/// Text for a cell of a Markdown table.
fn cell(text: &str) -> String {
    text.replace('|', "\\|").replace('\n', " ")
}

/// A Markdown table.
fn table(out: &mut String, head: &[&str], rows: &[Vec<String>]) {
    let _ = writeln!(out, "| {} |", head.join(" | "));
    let _ = writeln!(out, "|{}", head.iter().map(|_| "---|").collect::<String>());
    for row in rows {
        let cells: Vec<String> = row.iter().map(|c| cell(c)).collect();
        let _ = writeln!(out, "| {} |", cells.join(" | "));
    }
    out.push('\n');
}

fn frame_row(label: &str, s: &FrameStats) -> Vec<String> {
    let f = |ms: f64| format!("{ms:.2}");
    vec![
        label.to_owned(),
        s.frames.to_string(),
        format!("{:.1}", s.fps),
        format!("{:.1}", rate(s.low_1_ms)),
        format!("{:.1}", rate(s.low_01_ms)),
        f(s.mean_ms),
        f(s.p50_ms),
        f(s.p90_ms),
        f(s.p95_ms),
        f(s.p99_ms),
        f(s.p999_ms),
        f(s.longest_ms),
    ]
}

/// The rules, as the report states them.
fn rules() -> String {
    format!(
        "1. **GPU-bound**: the card was busy {} of the time or more. Busy is the share of the time something of \
         larp's was queued on the card (the card's clock); where that was not measured, the share a list with \
         timestamps ran.\n\
         2. **CPU-bound**: a thread was busy {} of the time or more while the card idled for part of each frame. \
         **In the title** if the busiest such thread is the title's own, **in larp's own work** if it is one that \
         does larp's share of a frame: recording lists, submitting, presenting, larp's other frame threads. The \
         recording, submitting and presenting threads are the title's, so the title's own code runs on them too; a \
         profiler (the Tracy build) tells the two apart. Threads of the driver, pipeline creation, audio and Windows \
         are left out: a frame does not wait for them. A thread that polls (the title's `Sleep(0)` loops, below) is \
         busy while it waits.\n\
         3. **Present- or pacing-bound**: the title's present call, or its waits for the frame clock (which the \
         frame-rate cap sets, with frame generation's pacing behind it), took {} of the frame or more.\n\
         4. Otherwise **no single limit**.\n\n\
         The first rule that holds is the verdict. The three things to look at first are taken from the measured \
         figures: those of the verdict's kind first (the card's heaviest work when GPU-bound, the busiest threads of \
         the title or larp when CPU-bound, the waits when pacing-bound), then the rest, each by its share of a frame \
         (a thread's by its share of the capture). Hitches are named when the 0.1% low's frame time is {HITCH} times \
         the median or more.\n",
        pct(GPU_BOUND),
        pct(THREAD_FULL),
        pct(PACING)
    )
}

/// Threshold above which `TdrDelay` (seconds) triggers a diagnostic warning (`W13E-2`).
pub(crate) const TDR_DELAY_WARN_S: u32 = 20;

/// Returns a warning message when Windows `TdrDelay` is raised above [`TDR_DELAY_WARN_S`].
pub(crate) fn tdr_delay_warning(delay_s: Option<u32>) -> Option<String> {
    let delay = delay_s?;
    (delay > TDR_DELAY_WARN_S).then(|| {
        format!(
            "Windows TdrDelay is set to {delay} s (>{TDR_DELAY_WARN_S} s): real GPU hangs will \
             stall longer before driver recovery; prefer 10-20 s and diagnose the hang root cause"
        )
    })
}

/// Inserts a `TdrDelay > 20 s` warning callout into a rendered Markdown report when present.
pub(crate) fn with_tdr_warning(mut markdown: String, warning: Option<&str>) -> String {
    if let Some(msg) = warning {
        let note = format!("\n> **Warning:** {msg}\n");
        if let Some(pos) = markdown.find("\n## Verdict") {
            markdown.insert_str(pos, &note);
        } else {
            markdown.push_str(&note);
        }
    }
    markdown
}

/// The report for people.
pub(crate) fn markdown(p: &Profile, v: &Verdict) -> String {
    let w = &p.window;
    let n = frames(p);
    let mut out = String::new();
    let o = &mut out;
    let _ = writeln!(o, "# larp profile capture, {}\n", p.began);
    let _ = writeln!(
        o,
        "Taken with Shift+F11/F11 for {:.1} s (larp {}). Graphics card: {}{}. Processor: {}, {} logical processors for larp. \
         Frame-rate cap: {:.0} fps (the frame clock's interval, {:.2} ms). Frame generation: {}.\n",
        w.ms / 1e3,
        env!("CARGO_PKG_VERSION"),
        if w.adapter.is_empty() { "not known" } else { &w.adapter },
        if w.adapter_memory > 0 { format!(" ({:.0} GB)", w.adapter_memory as f64 / f64::from(1u32 << 30)) } else { String::new() },
        if p.processor.is_empty() { "not known" } else { &p.processor },
        p.processors,
        rate(w.frame_clock_ms),
        w.frame_clock_ms,
        match w.generated_each {
            0 => "off".to_owned(),
            each => format!("{}x", each + 1),
        },
    );

    let _ = writeln!(o, "## Verdict\n\n**{}**: {}.\n", v.bound.name(), v.why);
    for also in &v.also {
        let _ = writeln!(o, "- Also: {also}.");
    }
    if !v.also.is_empty() {
        o.push('\n');
    }
    if !v.look_at.is_empty() {
        let _ = writeln!(o, "Look at these first:\n");
        for (i, what) in v.look_at.iter().enumerate() {
            let _ = writeln!(o, "{}. {what}", i + 1);
        }
        o.push('\n');
    }
    let _ = writeln!(o, "How the verdict is made: at the end of this file.\n");

    let _ = writeln!(o, "## Frames\n");
    let (title, shown) = (frame_stats(&w.frames), frame_stats(&w.presents));
    table(
        o,
        &[
            "", "frames", "average FPS", "1% low FPS", "0.1% low FPS", "average ms", "median ms", "90% ms", "95% ms",
            "99% ms", "99.9% ms", "longest ms",
        ],
        &[
            frame_row("the title's frames (at larp's present)", &title),
            frame_row("presented frames (swap chain presents, frame generation's too)", &shown),
        ],
    );
    let _ = writeln!(
        o,
        "A low is the mean time of the slowest 1% (or 0.1%) of the capture's frames, at least one frame, as a rate: \
         as the F9 panel computes its lows. A percentile is the frame time that share of the frames are no longer \
         than. Frame times are the times between one frame and the next.\n"
    );

    card(o, p, n);
    processor(o, p);
    title_frame(o, p, n);

    let _ = writeln!(o, "## How the verdict is made\n\n{}", rules());
    out
}

/// The report's section on the card.
fn card(o: &mut String, p: &Profile, n: f64) {
    let c = &p.window.card;
    let [g, k] = [&c.queues[0], &c.queues[1]];
    let all = (g.ms + k.ms).max(1e-9);
    let _ = writeln!(o, "## The card (GPU)\n");
    let _ = writeln!(
        o,
        "Over {} frames the card's work took {:.2} ms a frame on the graphics queue and {:.2} ms on the compute \
         queue, {:.2} ms in all (the queues run at once, so this can be more than the frame time).\n",
        c.frames,
        g.ms / n,
        k.ms / n,
        all / n
    );
    let _ = writeln!(
        o,
        "How busy: something of larp's was queued on the card {} of the time (the card's clock); a list with \
         timestamps ran {} of the time ({}). Work no timestamp covers (the copy queue's, frame generation's, \
         submissions waited for at once) counts as idle in the second figure, and the timestamps themselves cost the \
         card a little while the capture runs.\n",
        pct_or(queued(&p.window)),
        pct_or(working(&p.window)),
        if c.either.is_some() { "either queue" } else { "the graphics queue" },
    );
    let rows: Vec<Vec<String>> = c
        .queues
        .iter()
        .zip(QUEUES)
        .map(|(q, name)| {
            vec![
                name.to_owned(),
                q.lists.to_string(),
                format!("{:.2}", q.ms / n),
                pct(q.ms / n / frame_ms(p).max(1e-9)),
                pct_or(queue_busy(q)),
                format!("{:.2}", q.idle_ms / n),
            ]
        })
        .collect();
    table(
        o,
        &["queue", "lists timed", "work, ms a frame", "against the frame time", "busy over the time its lists span", "idle, ms a frame"],
        &rows,
    );
    for (q, name) in c.queues.iter().zip(QUEUES) {
        if q.idle.iter().all(|i| i.1 <= 0.0) {
            continue;
        }
        let _ = writeln!(o, "The {name} queue's time between its lists, ms a frame:\n");
        let rows: Vec<Vec<String>> =
            q.idle.iter().filter(|i| i.1 > 0.0).map(|(what, ms)| vec![what.clone(), format!("{:.3}", ms / n)]).collect();
        table(o, &["what", "ms a frame"], &rows);
    }
    let stretch_rows = |list: &[Stretches], stretches: bool| -> Vec<Vec<String>> {
        list.iter()
            .take(TOP)
            .enumerate()
            .map(|(i, s)| {
                let mut row = vec![
                    (i + 1).to_string(),
                    s.name.clone(),
                    QUEUES.get(s.queue).copied().unwrap_or("?").to_owned(),
                    format!("{:.3}", s.ms / n),
                    format!("{:.1}%", s.ms / all * 100.0),
                ];
                if stretches {
                    row.push(format!("{:.1}", s.stretches as f64 / n));
                    row.push(format!("{:.3}", s.longest_ms));
                }
                row
            })
            .collect()
    };
    let _ = writeln!(o, "### What ran, the heaviest {TOP}\n");
    if c.kinds.is_empty() {
        let _ = writeln!(o, "No list with timestamps landed during the capture.\n");
    } else {
        table(
            o,
            &["#", "what", "queue", "ms a frame", "of the card's time", "stretches a frame", "longest, ms"],
            &stretch_rows(&c.kinds, true),
        );
        let _ = writeln!(
            o,
            "Each stretch runs from one timestamp to the next: the work it is named for and what the list recorded \
             after it (clears, copies, barriers). Draws are named by their pipeline's programs (`draws: vertex ... + \
             pixel ...`), dispatches by their program, larp's own work `layer: ...`. {} marks were not taken in full \
             lists; their work is in the list's last stretch.\n",
            c.full
        );
    }
    let _ = writeln!(o, "### By program, the heaviest {TOP}\n");
    if c.programs.is_empty() {
        let _ = writeln!(o, "None.\n");
    } else {
        table(o, &["#", "program", "queue", "ms a frame", "of the card's time"], &stretch_rows(&c.programs, false));
        let _ = writeln!(
            o,
            "Draws go under the program of their last stage (the pixel program where there is one). A program is named \
             by its stage and the first 8 bytes of its hash, or by name with `LARP_SHADER_NAMES` set to a file of \
             `hash<TAB>name` lines.\n"
        );
    }
    let _ = writeln!(o, "### By the title's render phase\n");
    if c.phases.iter().all(|s| s.name == larp_gpu::cardzones::OUTSIDE_PHASES || s.name == "no render phase named") {
        let _ = writeln!(
            o,
            "Not named in this run: launch with `LARP_CARD_TIMES=1`, `LARP_PIX_MARKERS=1`, or `--features tracy` \
             to attach the render-phase hook at boot.\n"
        );
    } else {
        table(o, &["#", "phase", "queue", "ms a frame", "of the card's time"], &stretch_rows(&c.phases, false));
    }
}

/// The title's mean frame time, milliseconds.
fn frame_ms(p: &Profile) -> f64 {
    frame_stats(&p.window.frames).mean_ms
}

/// The report's section on the processor.
fn processor(o: &mut String, p: &Profile) {
    let c = &p.cpu;
    let _ = writeln!(o, "## The processor (CPU)\n");
    let _ = writeln!(
        o,
        "Over {:.1} s, {} threads; {} ended during the capture and {} could not be read (neither is counted). Busy is \
         the share of the capture a thread ran on a processor: 100% is one core the whole time.\n",
        c.ms / 1e3,
        c.threads.len(),
        c.ended,
        c.unread
    );
    let _ = writeln!(o, "### By group\n");
    let rows: Vec<Vec<String>> = Group::ALL
        .into_iter()
        .filter_map(|g| {
            let of: Vec<_> = c.threads.iter().filter(|t| t.group == g).collect();
            let busiest = of.first()?;
            Some(vec![
                g.name().to_owned(),
                of.len().to_string(),
                format!("{:.2}", of.iter().map(|t| t.busy).sum::<f64>()),
                thread_name(&busiest.name, busiest.id),
                pct(busiest.busy),
            ])
        })
        .collect();
    table(o, &["group", "threads", "busy, in cores", "busiest thread", "its busy"], &rows);
    let _ = writeln!(o, "### Threads busy {} or more, busiest first\n", pct(THREAD_LEAST));
    let rows: Vec<Vec<String>> = c
        .threads
        .iter()
        .filter(|t| t.busy >= THREAD_LEAST)
        .map(|t| {
            vec![
                thread_name(&t.name, t.id),
                t.group.key().to_owned(),
                roles_text(t.roles),
                t.start.name().to_owned(),
                pct(t.busy),
                format!("{:.0}", t.user_ms),
                format!("{:.0}", t.kernel_ms),
            ]
        })
        .collect();
    table(o, &["thread", "group", "larp saw it", "started in", "busy", "user ms", "kernel ms"], &rows);
    let _ = writeln!(
        o,
        "Groups: by what larp saw a thread do in the capture (record lists, submit, present), then by its name \
         (larp names its own threads), then by the module it started in (the title's image, larp.exe, the graphics \
         driver, Windows).\n"
    );
}

fn thread_name(name: &str, id: u32) -> String {
    if name.is_empty() { format!("#{id}") } else { format!("{name} #{id}") }
}

/// The report's section on the title's frame in larp.
fn title_frame(o: &mut String, p: &Profile, n: f64) {
    let w = &p.window;
    let _ = writeln!(o, "## The title's frame in larp\n");
    let rows: Vec<Vec<String>> = w
        .waits
        .calls
        .iter()
        .filter(|(_, c)| c.calls > 0)
        .map(|(name, c)| {
            vec![(*name).to_owned(), format!("{:.1}", c.calls as f64 / n), format!("{:.3}", c.ms / n), format!("{:.2}", c.longest_ms)]
        })
        .collect();
    if rows.is_empty() {
        let _ = writeln!(o, "No call of the title's was timed.\n");
    } else {
        table(o, &["the title's call", "calls a frame", "ms a frame inside", "longest, ms"], &rows);
    }
    let f = &w.waits.fence_signals;
    let _ = writeln!(
        o,
        "Waits for a frame event that slept: {:.1} a frame, {:.3} ms a frame asleep. From the title's signal of a \
         fence to the fence's value: {} signals, {:.2} ms on average, {:.2} ms the longest.\n",
        w.waits.slept as f64 / n,
        w.waits.slept_ms / n,
        f.calls,
        f.ms / f.calls.max(1) as f64,
        f.longest_ms
    );
    if !w.waits.sleeps.is_empty() {
        let _ = writeln!(o, "The title's `Sleep` calls by the place in its code that made them, the heaviest 12:\n");
        let rows: Vec<Vec<String>> = w
            .waits
            .sleeps
            .iter()
            .take(12)
            .map(|s| {
                vec![
                    s.place.clone(),
                    format!("{:.1}", s.calls as f64 / n),
                    format!("{:.3}", s.asleep_ms / n),
                    format!("{:.3}", s.between_ms / n),
                    s.most_asked_ms.to_string(),
                ]
            })
            .collect();
        table(o, &["place", "calls a frame", "ms asleep a frame", "ms between a loop's calls, a frame", "most asked, ms"], &rows);
    }
    let s = &w.seconds;
    if s.frames > 0.0 {
        let per = |ms: f64| ms / s.frames;
        let _ = writeln!(
            o,
            "Submissions, over the frame line's seconds in the capture ({:.0} frames): larp prepared them {:.2} ms a \
             frame, and waited for the card in those waited for at once {:.2} ms a frame. The card's clock: nothing of \
             larp's queued {:.2} ms a frame, {:.2} ms of it while the submitting thread worked; that thread stood \
             waiting for the card {:.2} ms; both queues had work {:.2} ms; the graphics queue stood at a wait for the \
             compute queue {:.2} ms, and the compute queue for the graphics queue {:.2} ms.\n",
            s.frames,
            per(s.preparing_ms),
            per(s.waiting_ms),
            per(s.idle_ms),
            per(s.idle_working_ms),
            per(s.stood_ms),
            per(s.both_ms),
            per(s.held_ms[0]),
            per(s.held_ms[1]),
        );
    }
    let _ = writeln!(
        o,
        "Host pipelines: {} compiled and {} loaded from the cache during the capture; at its end {} being compiled and \
         {} queued.\n",
        w.pipelines_compiled, w.pipelines_loaded, w.pipelines_compiling, w.pipelines_queued
    );
}

/// A field of a CSV row, quoted where it must be.
fn field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) { format!("\"{}\"", text.replace('"', "\"\"")) } else { text.to_owned() }
}

/// The figures as rows: section, name, detail, value, unit.
pub(crate) fn csv(p: &Profile, v: &Verdict) -> String {
    let w = &p.window;
    let n = frames(p);
    let mut out = String::from("section,name,detail,value,unit\n");
    let mut row = |section: &str, name: &str, detail: &str, value: String, unit: &str| {
        let _ = writeln!(out, "{},{},{},{},{}", field(section), field(name), field(detail), field(&value), field(unit));
    };
    row("capture", "began", "", p.began.clone(), "");
    row("capture", "length", "", format!("{:.3}", w.ms / 1e3), "s");
    row("capture", "graphics card", "", w.adapter.clone(), "");
    row("capture", "processor", "", p.processor.clone(), "");
    row("capture", "logical processors", "", p.processors.to_string(), "");
    row("capture", "frame-rate cap", "", format!("{:.1}", rate(w.frame_clock_ms)), "fps");
    row("capture", "frames generated to each", "", w.generated_each.to_string(), "");
    row("verdict", "bound", "", v.bound.name().to_owned(), "");
    row("verdict", "why", "", v.why.clone(), "");
    for (i, what) in v.look_at.iter().enumerate() {
        row("verdict", "look at", &(i + 1).to_string(), what.clone(), "");
    }
    for (label, times) in [("title frames", &w.frames), ("presented frames", &w.presents)] {
        let s = frame_stats(times);
        row(label, "frames", "", s.frames.to_string(), "");
        row(label, "average", "", format!("{:.2}", s.fps), "fps");
        row(label, "1% low", "", format!("{:.2}", rate(s.low_1_ms)), "fps");
        row(label, "0.1% low", "", format!("{:.2}", rate(s.low_01_ms)), "fps");
        for (name, ms) in [
            ("average", s.mean_ms),
            ("median", s.p50_ms),
            ("90%", s.p90_ms),
            ("95%", s.p95_ms),
            ("99%", s.p99_ms),
            ("99.9%", s.p999_ms),
            ("longest", s.longest_ms),
        ] {
            row(label, name, "frame time", format!("{ms:.3}"), "ms");
        }
    }
    row("card", "busy, something queued", "", format!("{:.1}", queued(w).unwrap_or(f64::NAN) * 100.0), "%");
    row("card", "busy, a timed list running", "", format!("{:.1}", working(w).unwrap_or(f64::NAN) * 100.0), "%");
    let all = (w.card.queues[0].ms + w.card.queues[1].ms).max(1e-9);
    for (q, name) in w.card.queues.iter().zip(QUEUES) {
        row("card queue", name, "work", format!("{:.3}", q.ms / n), "ms/frame");
        row("card queue", name, "busy over its lists' span", format!("{:.1}", queue_busy(q).unwrap_or(f64::NAN) * 100.0), "%");
        row("card queue", name, "lists timed", q.lists.to_string(), "");
        for (what, ms) in &q.idle {
            row("card queue idle", what, name, format!("{:.3}", ms / n), "ms/frame");
        }
    }
    for (section, list) in [("card work", &w.card.kinds), ("card program", &w.card.programs), ("card phase", &w.card.phases)] {
        for s in list {
            let queue = QUEUES.get(s.queue).copied().unwrap_or("?");
            row(section, &s.name, queue, format!("{:.4}", s.ms / n), "ms/frame");
            row(section, &s.name, queue, format!("{:.2}", s.ms / all * 100.0), "% of card time");
        }
    }
    for t in &p.cpu.threads {
        let name = thread_name(&t.name, t.id);
        row("thread", &name, t.group.key(), format!("{:.2}", t.busy * 100.0), "% busy");
        row("thread", &name, "user", format!("{:.1}", t.user_ms), "ms");
        row("thread", &name, "kernel", format!("{:.1}", t.kernel_ms), "ms");
    }
    for g in Group::ALL {
        let busy: f64 = p.cpu.threads.iter().filter(|t| t.group == g).map(|t| t.busy).sum();
        row("thread group", g.key(), "", format!("{busy:.3}"), "cores");
    }
    for (name, c) in &w.waits.calls {
        row("title call", name, "", format!("{:.4}", c.ms / n), "ms/frame");
    }
    for s in &w.waits.sleeps {
        row("title sleep", &s.place, "asleep", format!("{:.4}", s.asleep_ms / n), "ms/frame");
    }
    for (label, times) in [("title frame", &w.frames), ("presented frame", &w.presents)] {
        for (i, ms) in times.iter().enumerate() {
            row(label, &(i + 1).to_string(), "", format!("{ms:.3}"), "ms");
        }
    }
    out
}

/// The verdict on `p`.
pub(crate) fn judge(p: &Profile) -> Verdict {
    verdict::verdict(&facts(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::threads::{Busy, Start};

    fn profile() -> Profile {
        let mut window = Window { ms: 10_000.0, frames: vec![16.0; 600], presents: vec![8.0; 1200], ..Default::default() };
        window.card.frames = 600;
        window.card.queues[0].ms = 600.0 * 15.5;
        window.card.queues[0].span_ms = 10_000.0;
        window.card.queues[0].idle_ms = 300.0;
        window.card.kinds = vec![Stretches { name: "draws: vertex a | b".into(), queue: 0, ms: 6000.0, stretches: 600, longest_ms: 12.0 }];
        window.seconds.frames = 600.0;
        window.seconds.ms = 10_000.0;
        window.seconds.idle_ms = 200.0;
        let cpu = Compared {
            threads: vec![Busy {
                id: 7,
                name: "title-main".into(),
                start: Start::Unmapped,
                roles: 0,
                group: Group::Title,
                busy: 0.4,
                user_ms: 4000.0,
                kernel_ms: 1.0,
                new: false,
            }],
            ended: 0,
            unread: 0,
            ms: 10_000.0,
        };
        Profile { began: "2026-12-05 21:14:03".into(), window, cpu, processor: "a, b".into(), processors: 16 }
    }

    #[test]
    fn the_report_from_a_capture() {
        let p = profile();
        let v = judge(&p);
        // Queued 98% of the time: GPU-bound.
        assert_eq!(v.bound, verdict::Bound::Gpu);
        let md = markdown(&p, &v);
        assert!(md.contains("**GPU-bound**"), "{md}");
        assert!(md.contains("| the title's frames (at larp's present) | 600 | 62.5 |"), "{md}");
        // A pipe in a name does not break the table.
        assert!(md.contains("draws: vertex a \\| b"), "{md}");
        assert!(md.contains("title-main #7"), "{md}");
        let table = csv(&p, &v);
        assert!(table.starts_with("section,name,detail,value,unit\n"));
        assert!(table.contains("capture,processor,,\"a, b\",\n"), "{table}");
        assert!(table.contains("title frames,average,,62.50,fps\n"), "{table}");
        assert_eq!(table.lines().filter(|l| l.starts_with("title frame,")).count(), 600);
        // An empty capture still makes both.
        let empty = Profile {
            began: String::new(),
            window: Window::default(),
            cpu: Compared { threads: Vec::new(), ended: 0, unread: 0, ms: 0.0 },
            processor: String::new(),
            processors: 0,
        };
        let v = judge(&empty);
        assert!(!markdown(&empty, &v).is_empty());
        assert!(!csv(&empty, &v).is_empty());
    }

    #[test]
    fn csv_fields_are_quoted_where_they_must_be() {
        assert_eq!(field("plain"), "plain");
        assert_eq!(field("a, b"), "\"a, b\"");
        assert_eq!(field("say \"hi\""), "\"say \"\"hi\"\"\"");
        assert_eq!(cell("a|b\nc"), "a\\|b c");
    }

    #[test]
    fn tdr_delay_warning_only_triggers_above_20s() {
        assert_eq!(tdr_delay_warning(None), None);
        assert_eq!(tdr_delay_warning(Some(2)), None);
        assert_eq!(tdr_delay_warning(Some(20)), None);
        let warn = tdr_delay_warning(Some(60)).expect("expected warning for 60s");
        assert!(warn.contains("60 s") && warn.contains("20 s"), "{warn}");
        let md = with_tdr_warning("# report\n\n## Verdict\n\nbody\n".into(), Some(&warn));
        assert!(md.contains("> **Warning:**") && md.contains("60 s"), "{md}");
        let unchanged = with_tdr_warning("# report\n".into(), None);
        assert_eq!(unchanged, "# report\n");
    }
}
