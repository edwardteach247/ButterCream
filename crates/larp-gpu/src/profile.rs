//! What the layer gathers for a profile capture (`larp_hle`'s `profile`,
//! Shift+F11 or F11 in any build), from [`begin`] to [`end`]:
//!
//! - when each of the title's frames reached the host's present, and when
//!   each swap chain present was made (frame generation's with the
//!   title's): the frame and present times;
//! - the card's time by what ran (`crate::cardzones`, whose sums are on
//!   for the window) and the title's frame in the layer
//!   (`crate::framewaits`): its present, its waits for frame events, its
//!   `Sleep` polls;
//! - the frame line's figures of the seconds that end in the window
//!   ([`second`]): the card's clock (how long nothing of ours was queued)
//!   and the time submissions took to prepare and to wait for the card;
//! - which threads record lists, submit and present ([`role`]), so that
//!   the processor side can tell the title's threads apart by what they do.
//!
//! While no capture runs: a frame, a present and each of those places of the
//! title's threads read [`ACTIVE`] (relaxed) and go on; the sums are off and
//! empty-list elision runs unhindered.

use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Instant;

pub use crate::cardzones::{CardWindow, QueueTime, Stretches};
pub use crate::framewaits::{CallTime, TitleSleep, Waits};

/// The running capture's number (from 1), 0 while none runs.
static ACTIVE: AtomicU32 = AtomicU32::new(0);

/// Captures begun so far.
static BEGUN: AtomicU32 = AtomicU32::new(0);

/// What a thread was seen to do in a capture ([`role`]): record lists.
pub const RECORDS: u8 = 1;
/// Submit lists (the title's `ExecuteCommandLists`).
pub const SUBMITS: u8 = 2;
/// Present (the title's present).
pub const PRESENTS: u8 = 4;
/// Wait for frame events (the frame clock's pacing).
pub const FRAME_EVENTS: u8 = 8;

/// The frame line's figures of the seconds that ended in the window, in
/// all ([`second`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct Seconds {
    /// The seconds' frames and milliseconds.
    pub frames: f64,
    pub ms: f64,
    /// Milliseconds preparing submissions, and waiting for the card in
    /// submissions waited for at once.
    pub preparing_ms: f64,
    pub waiting_ms: f64,
    /// The card's clock (`crate::host`'s `CARD_CLOCK_US`): milliseconds with
    /// nothing of ours queued on either host queue; of those, while the
    /// thread that holds the submission lock worked; that thread standing
    /// at a wait for the card; both queues with work and neither waiting
    /// for the other; and per queue standing at a wait for the other.
    pub idle_ms: f64,
    pub idle_working_ms: f64,
    pub stood_ms: f64,
    pub both_ms: f64,
    pub held_ms: [f64; 2],
}

/// What a capture gathered ([`end`]).
#[derive(Debug, Clone, Default)]
pub struct Window {
    /// Milliseconds from [`begin`] to [`end`].
    pub ms: f64,
    /// The milliseconds between the title's frames at the host's present,
    /// in order.
    pub frames: Vec<f64>,
    /// The milliseconds between swap chain presents, in order.
    pub presents: Vec<f64>,
    pub card: CardWindow,
    pub waits: Waits,
    pub seconds: Seconds,
    /// Thread ids and what each was seen to do ([`RECORDS`] and the
    /// others, or'ed).
    pub roles: Vec<(u32, u8)>,
    /// The frame clock's interval at the end, in milliseconds: the title's
    /// frame rate at most.
    pub frame_clock_ms: f64,
    /// Frames generated to each of the title's (0: no frame generation).
    pub generated_each: u32,
    /// Host pipelines compiled and loaded from the cache in the window;
    /// being compiled, and queued, at its end.
    pub pipelines_compiled: u64,
    pub pipelines_loaded: u64,
    pub pipelines_compiling: u64,
    pub pipelines_queued: u64,
    /// The graphics card's name and its own memory in bytes, where known.
    pub adapter: String,
    pub adapter_memory: u64,
}

/// What a running capture gathers.
struct Gathered {
    begun: Instant,
    frames: Vec<Instant>,
    presents: Vec<Instant>,
    roles: Vec<(u32, u8)>,
    seconds: Seconds,
    pipelines: [u64; 4],
}

static GATHERED: Mutex<Option<Gathered>> = Mutex::new(None);

fn gathered() -> std::sync::MutexGuard<'static, Option<Gathered>> {
    GATHERED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a capture runs.
pub fn running() -> bool {
    ACTIVE.load(Relaxed) != 0
}

/// A capture begins: from here what the module's text lists is gathered.
/// For a thread of the capture's own.
#[cold]
#[inline(never)]
pub fn begin() {
    *gathered() = Some(Gathered {
        begun: Instant::now(),
        frames: Vec::with_capacity(4096),
        presents: Vec::with_capacity(8192),
        roles: Vec::new(),
        seconds: Seconds::default(),
        pipelines: crate::pipeline::host_counts(),
    });
    crate::cardzones::capture_begin();
    crate::framewaits::begin();
    ACTIVE.store(BEGUN.fetch_add(1, Relaxed).wrapping_add(1).max(1), Relaxed);
}

/// The capture ends: what it gathered. Lists still in the air when it
/// ends are not read.
#[cold]
#[inline(never)]
pub fn end() -> Window {
    ACTIVE.store(0, Relaxed);
    let card = crate::cardzones::capture_end();
    let waits = crate::framewaits::take();
    let Some(g) = gathered().take() else {
        return Window { card, waits, ..Default::default() };
    };
    let [compiled, loaded, compiling, queued] = crate::pipeline::host_counts();
    let between = |times: &[Instant]| -> Vec<f64> {
        times.windows(2).map(|w| w[1].duration_since(w[0]).as_secs_f64() * 1e3).collect()
    };
    let (adapter, adapter_memory) = adapter();
    Window {
        ms: g.begun.elapsed().as_secs_f64() * 1e3,
        frames: between(&g.frames),
        presents: between(&g.presents),
        card,
        waits,
        seconds: g.seconds,
        roles: g.roles,
        frame_clock_ms: crate::frame::clock_interval().as_secs_f64() * 1e3,
        generated_each: crate::dlssfg::generated_each(),
        pipelines_compiled: compiled.saturating_sub(g.pipelines[0]),
        pipelines_loaded: loaded.saturating_sub(g.pipelines[1]),
        pipelines_compiling: compiling,
        pipelines_queued: queued.saturating_sub(compiling),
        adapter,
        adapter_memory,
    }
}

/// The graphics card's name and its own memory, from the host's adapter.
#[cold]
#[inline(never)]
fn adapter() -> (String, u64) {
    let Some(adapter) = crate::host::host().and_then(|h| h.adapter()) else {
        return (String::new(), 0);
    };
    // SAFETY: a plain query of our adapter.
    let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
        return (String::new(), 0);
    };
    let name = &desc.Description;
    let n = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    (String::from_utf16_lossy(&name[..n]), desc.DedicatedVideoMemory as u64)
}

/// One of the title's frames reached the host's present.
#[inline(always)]
pub(crate) fn frame() {
    if ACTIVE.load(Relaxed) == 0 {
        return;
    }
    let now = Instant::now();
    if let Some(g) = gathered().as_mut() {
        g.frames.push(now);
    }
}

/// A swap chain present was made.
#[inline(always)]
pub(crate) fn presented() {
    if ACTIVE.load(Relaxed) == 0 {
        return;
    }
    let now = Instant::now();
    if let Some(g) = gathered().as_mut() {
        g.presents.push(now);
    }
}

thread_local! {
    /// The capture this thread last noted its roles in, and those roles.
    static NOTED: Cell<(u32, u8)> = const { Cell::new((0, 0)) };
}

/// This thread does `what` ([`RECORDS`] and the others): noted once per
/// thread and capture.
#[inline(always)]
pub(crate) fn role(what: u8) {
    let number = ACTIVE.load(Relaxed);
    if number == 0 {
        return;
    }
    let (at, roles) = NOTED.get();
    let had = if at == number { roles } else { 0 };
    if had & what != 0 {
        return;
    }
    NOTED.set((number, had | what));
    let id = crate::host::thread_id();
    if let Some(g) = gathered().as_mut() {
        g.roles.push((id, what));
    }
}

/// The frame line's second just counted, while a capture runs: its frames,
/// its milliseconds a frame, the submissions' milliseconds a frame
/// (preparing, waiting for the card) and the card's clock's
/// ([`Seconds`], in `CARD_CLOCK_US`'s order).
pub(crate) fn second(frames: f64, ms: f64, submission: [f64; 2], clock: [f64; 6]) {
    if ACTIVE.load(Relaxed) == 0 {
        return;
    }
    let mut held = gathered();
    let Some(g) = held.as_mut().map(|g| &mut g.seconds) else {
        return;
    };
    let [idle, working, stood, both, graphics, compute] = clock.map(|ms| ms * frames);
    g.frames += frames;
    g.ms += ms * frames;
    g.preparing_ms += submission[0] * frames;
    g.waiting_ms += submission[1] * frames;
    g.idle_ms += idle;
    g.idle_working_ms += working;
    g.stood_ms += stood;
    g.both_ms += both;
    g.held_ms[0] += graphics;
    g.held_ms[1] += compute;
}
