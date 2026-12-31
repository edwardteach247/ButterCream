//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the middle, the performance panel
//! ([`perf`]) in the top left corner, and the pipelines' progress
//! (`crate::pipeline`) in the middle of the top, each shown and hidden on
//! its own.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is opaque. It is drawn into pixels on the processor once per
//! change of its content, into an upload buffer of its own, and each
//! present while it shows copies that buffer into the back buffer
//! (`CopyTextureRegion`), on either path a picture reaches the swap chain
//! by (`Host::present`, and frame generation's own presents). With none
//! shown, the present reads one flag and nothing else is done; nothing runs
//! on the recording threads.

#[path = "corebusy.rs"]
pub mod corebusy;
mod font;
mod logo;
mod painted;
pub mod panels;
pub mod perf;
pub mod playtime;
pub(crate) mod threads;

/// Normalized release version embedded at build time (from `BC_VERSION` env, git tag, or package version).
pub(crate) const VERSION: &str = env!("BC_VERSION");
pub(crate) fn version_label() -> String {
    logo::version_label()
}

use std::sync::{Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value fixed elsewhere (by the environment).
    Fixed,
    /// "Takes effect at once".
    Now,
    /// "Takes effect at the next start".
    Later,
    /// A colour of its own (the performance panel's memory pools).
    Rgb([u8; 3]),
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The panel's title row.
    Title,
    /// Branded F9 header row with anti-aliased ButterCream Cupcake logo + `"ButterCream vX.Y.Z"`.
    BrandTitle { compact: bool },
    /// The row the cursor is on.
    Selected,
    /// The selected row while actively editing a value or listening for a keybind.
    Editing,
    /// An interactive horizontal slider row (`skuza-oss/vodka` `ad61e45`, GPL-3.0-or-later):
    /// track spans columns `start..end` with thumb at `mark` (0..=u16::MAX).
    Slider {
        selected: bool,
        editing: bool,
        start: u16,
        end: u16,
        mark: u16,
    },
    /// A thin row with a line across.
    Rule,
    /// A bar graph across the row, oldest bar first, the newest against
    /// the right margin: each bar's height (255 the row's) and colour.
    /// Its spans are not drawn.
    Bars(Vec<(u8, Tone)>),
    /// A row of two lines' height whose first span is drawn at twice the
    /// size (each of its characters takes two columns); the other spans
    /// stand on its baseline.
    Head,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track, the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour),
    /// and a light mark across the row's height at `mark` (the same
    /// scale). The row is three pixels higher than the bar. Its spans are
    /// not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// A place a panel is drawn at, each with a panel of its own: the middle
/// of the output (the menu's, [`show`]), its top left corner
/// ([`show_in_corner`]) and the middle of its top ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Middle = 0,
    Corner = 1,
    Top = 2,
    Low = 3,
}

const PLACES: [Place; 4] = [Place::Middle, Place::Corner, Place::Top, Place::Low];

/// A place's panel: whether it shows, and the panel with its number (one
/// more at each show, over all places).
struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Content)>>,
}

/// Paints a picture for an output `width` x `height`: its size and its
/// pixels (RGBA in display values, rows top to bottom; the alpha is how
/// solid each pixel is over the frame), or none if it does not fit.
pub type Painter = std::sync::Arc<dyn Fn(u32, u32) -> Option<(u32, u32, Vec<[u8; 4]>)> + Send + Sync>;

/// What a place shows: a panel of text, a live painter closure, or a picture
/// already painted and squeezed off-thread by [`panels_ahead`].
#[derive(Clone)]
enum Content {
    Panel(Panel),
    Painted(Painter),
    Prepainted(std::sync::Arc<Prepainted>),
}

/// Off-thread painted RGBA picture tagged with the output/squeeze/theme it was
/// rendered for, plus its source painter in case present conditions change.
struct Prepainted {
    output: (u32, u32),
    squeeze: (u32, u32),
    theme_epoch: u64,
    width: u32,
    height: u32,
    rgba: Vec<[u8; 4]>,
    again: Painter,
}

/// 1-slot-per-place coalescing async painter (`larp-panels`, `116-ryuki @ a54a976`).
/// Moves expensive 4K F10 painted-card generation + squeeze off the present thread;
/// only the newest requested painter per slot runs, preserving Whipped ButterCream
/// styling and leaving the previous picture visible until the replacement is ready.
mod panels_ahead {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::JoinHandle;

    use super::{CHANGING, Content, PLACES, Painter, Place, Prepainted, THEME_EPOCH, picture_from_rgba, put_now, squeeze_of};

    /// Last present output packed as `width << 32 | height` (0 = unset).
    static OUTPUT: AtomicU64 = AtomicU64::new(0);
    /// Monotonic generation per slot; bumped under [`CHANGING`] on every put/hide.
    static NEWEST: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    struct Queue {
        slots: [Option<(u64, Painter)>; 4],
        stop: bool,
    }

    static QUEUE: Mutex<Queue> = Mutex::new(Queue {
        slots: [const { None }; 4],
        stop: false,
    });
    static ASKED: Condvar = Condvar::new();
    static THREAD: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);

    pub(super) fn note_output(width: u32, height: u32) {
        if width > 0 && height > 0 {
            OUTPUT.store((u64::from(width) << 32) | u64::from(height), Ordering::Relaxed);
        }
    }

    pub(super) fn output_known() -> Option<(u32, u32)> {
        let packed = OUTPUT.load(Ordering::Relaxed);
        (packed != 0).then(|| ((packed >> 32) as u32, packed as u32))
    }

    /// Invalidates any queued or in-flight paint for `place`. Call under [`CHANGING`].
    pub(super) fn dropped(place: Place) -> u64 {
        if let Ok(mut q) = QUEUE.lock() {
            q.slots[place as usize] = None;
        }
        NEWEST[place as usize].fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Submits `painter` for `place` onto the 1-slot coalescing `larp-panels` worker.
    /// Falls back synchronously to `put_now` when output size is not yet known or
    /// the worker cannot be started / has been shut down.
    pub(super) fn put(place: Place, painter: Painter) {
        if output_known().is_none() || !ensure_started() {
            let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
            dropped(place);
            put_now(place, Content::Painted(painter));
            return;
        }
        ask(place, painter);
    }

    fn ask(place: Place, painter: Painter) -> u64 {
        let number = {
            let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
            NEWEST[place as usize].fetch_add(1, Ordering::Relaxed) + 1
        };
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if q.stop {
            drop(q);
            let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
            if NEWEST[place as usize].load(Ordering::Relaxed) == number {
                put_now(place, Content::Painted(painter));
            }
            return number;
        }
        // Guard against a slower caller overwriting a newer queued paint or `take_away`.
        if NEWEST[place as usize].load(Ordering::Acquire) == number
            && q.slots[place as usize].as_ref().is_none_or(|(prev, _)| *prev < number)
        {
            q.slots[place as usize] = Some((number, painter));
            ASKED.notify_one();
        }
        number
    }

    fn ensure_started() -> bool {
        let mut handle = THREAD.lock().unwrap_or_else(|e| e.into_inner());
        if handle.is_some() {
            return !QUEUE.lock().unwrap_or_else(|e| e.into_inner()).stop;
        }
        if QUEUE.lock().unwrap_or_else(|e| e.into_inner()).stop {
            return false;
        }
        match std::thread::Builder::new().name("larp-panels".into()).spawn(|| {
            while paint_next() {}
        }) {
            Ok(j) => {
                *handle = Some(j);
                true
            }
            Err(_) => false,
        }
    }

    /// Cleanly stops and joins the `larp-panels` worker thread, discarding stale queued work.
    pub(super) fn shutdown() {
        let handle = {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            q.stop = true;
            q.slots = [const { None }; 4];
            ASKED.notify_all();
            drop(q);
            THREAD.lock().unwrap_or_else(|e| e.into_inner()).take()
        };
        if let Some(j) = handle {
            let _ = j.join();
        }
    }

    /// Pops and paints one pending slot. Returns `false` when asked to stop.
    pub(super) fn paint_next() -> bool {
        let (place, number, painter) = {
            let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if q.stop {
                    return false;
                }
                let next = PLACES.into_iter().find_map(|place| {
                    q.slots[place as usize].take().map(|(n, p)| (place, n, p))
                });
                match next {
                    Some(item) => break item,
                    None => q = ASKED.wait(q).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let Some(output) = output_known() else {
            publish(place, number, Content::Painted(painter));
            return true;
        };
        let theme_epoch = THEME_EPOCH.load(Ordering::Acquire);
        let sq = squeeze_of(output.0, output.1);
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let content = match painter(output.0, output.1) {
            Some((width, height, pixels))
                if width > 0 && height > 0 && pixels.len() == (width * height) as usize =>
            {
                let pic = picture_from_rgba(width, height, pixels, false, (fx, fy));
                Content::Prepainted(Arc::new(Prepainted {
                    output,
                    squeeze: sq,
                    theme_epoch,
                    width: pic.width,
                    height: pic.height,
                    rgba: pic.rgba.unwrap_or_default(),
                    again: painter,
                }))
            }
            _ => Content::Painted(painter),
        };
        publish(place, number, content);
        true
    }

    fn publish(place: Place, number: u64, content: Content) {
        let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
        if NEWEST[place as usize].load(Ordering::Relaxed) == number {
            put_now(place, content);
        }
    }

    #[cfg(test)]
    pub(super) fn test_ask(place: Place, painter: Painter) -> u64 {
        ask(place, painter)
    }

    #[cfg(test)]
    pub(super) fn test_paint_one() -> bool {
        paint_next()
    }

    #[cfg(test)]
    pub(super) fn reset_for_test() {
        let mut q = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.stop = false;
        q.slots = [const { None }; 4];
    }
}

/// Cleanly stops and joins the async `larp-panels` painter thread.
#[allow(dead_code)]
pub(crate) fn shutdown_panels() {
    panels_ahead::shutdown();
}

static SLOTS: [Slot; 4] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 4];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put_now(place: Place, panel: Content) -> u64 {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
    number
}

fn put_content(place: Place, panel: Content) -> u64 {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    panels_ahead::dropped(place);
    put_now(place, panel)
}

fn put(place: Place, panel: Panel) -> u64 {
    put_content(place, Content::Panel(panel))
}

/// Like [`put`], but skips bumping [`NUMBER`] when `place` is already visible
/// with an identical [`Panel`], avoiding redundant overlay rasterize/upload work
/// on unchanged refresh ticks (`F9` stats / static `F10` classic menu).
fn put_dedup(place: Place, panel: Panel) -> u64 {
    let slot = &SLOTS[place as usize];
    let mut guard = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    let changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    if slot.shown.load(Ordering::Acquire)
        && let Some((existing_number, Content::Panel(prev))) = guard.as_ref()
        && *prev == panel
    {
        return *existing_number;
    }
    panels_ahead::dropped(place);
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *guard = Some((number, Content::Panel(panel)));
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
    drop(changing);
    number
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    panels_ahead::dropped(place);
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)), Ordering::Release);
}

/// Whether the middle F10 settings menu (`Place::Middle`) is currently visible.
/// Strictly excludes the F9 corner performance overlay (`Place::Corner`) and
/// top status toasts (`Place::Top`) so FG stays active during corner HUD display.
#[inline]
pub(crate) fn menu_shown() -> bool {
    SLOTS[Place::Middle as usize].shown.load(Ordering::Acquire)
}

/// Shows `panel` in the middle from the next present on, in place of the
/// one shown there.
pub fn show(panel: Panel) {
    put_dedup(Place::Middle, panel);
}

/// Shows in the middle, from the next present on, the picture `painter`
/// paints for the output (painted asynchronously off the present thread via
/// [`panels_ahead`] when the output size is known).
pub fn show_painted(painter: Painter) {
    panels_ahead::put(Place::Middle, painter);
}

/// Shows no panel in the middle from the next present on.
pub fn hide() {
    take_away(Place::Middle);
}

/// Shows a painted RGBA picture in the low meter slot (used by `larp-native` gym / rev gauges).
/// Drawn directly inside the swapchain frame across windowed, borderless, fullscreen, and HDR.
pub fn show_painted_low(painter: Painter) {
    panels_ahead::put(Place::Low, painter);
}

/// Clears the low meter slot.
pub fn hide_low() {
    take_away(Place::Low);
}

/// Shows `panel` in the top left corner from the next present on, in place
/// of the one shown there.
pub(crate) fn show_in_corner(panel: Panel) {
    put_dedup(Place::Corner, panel);
}

/// Shows a painted RGBA picture in the active corner (sleek F9 telemetry pill).
pub(crate) fn show_painted_in_corner(painter: Painter) {
    panels_ahead::put(Place::Corner, painter);
}

/// Shows no panel in the corner from the next present on.
pub(crate) fn hide_corner() {
    take_away(Place::Corner);
}

/// Suppresses brief mid-play shader compile-banner flashes (`W11E++-3`,
/// `L7-slaktarnvi d9fe8b1`) and drives `perf::set_loading(bool)` (`W11E+-1-wire`)
/// on startup/big-load compile batches without modifying `pipeline/make.rs`.
const DEFAULT_COMPILE_BANNER_MIN: u64 = 2000;
const COMPILE_BANNER_PLAY_FRAME: u64 = 120;
const COMPILE_BANNER_DEBOUNCE_MS: u64 = 750;

fn compile_banner_min_batch() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("LARP_COMPILE_BANNER_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_COMPILE_BANNER_MIN)
    })
}

/// Extracts the batch total `of` from a `pipeline/make.rs` progress panel's
/// header span (`"{made} of {of} shaders ..."` -> second integer token).
fn parse_compile_batch_total(panel: &Panel) -> Option<u64> {
    let row = panel.rows.first()?;
    let span = row.spans.get(1)?;
    let mut nums = span
        .text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse::<u64>().ok());
    let _made = nums.next()?;
    nums.next()
}

struct CompileBannerGate {
    first_seen: Option<std::time::Instant>,
    shown: bool,
}

impl CompileBannerGate {
    const fn new() -> Self {
        Self { first_seen: None, shown: false }
    }

    fn reset(&mut self) {
        self.first_seen = None;
        self.shown = false;
    }

    /// Returns `(should_show, is_big_load)`.
    fn evaluate(
        &mut self,
        now: std::time::Instant,
        frame: u64,
        batch_total: Option<u64>,
        min_batch: u64,
    ) -> (bool, bool) {
        let is_big = frame < COMPILE_BANNER_PLAY_FRAME
            || min_batch == 0
            || batch_total.is_none_or(|of| of >= min_batch);
        if is_big {
            self.shown = true;
            return (true, true);
        }
        let started = *self.first_seen.get_or_insert(now);
        if self.shown
            || now.saturating_duration_since(started)
                >= std::time::Duration::from_millis(COMPILE_BANNER_DEBOUNCE_MS)
        {
            self.shown = true;
            (true, false)
        } else {
            (false, false)
        }
    }
}

static COMPILE_BANNER_GATE: Mutex<CompileBannerGate> = Mutex::new(CompileBannerGate::new());

static HIDE_PIPELINE_BANNER: OnceLock<AtomicBool> = OnceLock::new();

fn hide_pipeline_banner_cell() -> &'static AtomicBool {
    HIDE_PIPELINE_BANNER.get_or_init(|| {
        let hidden = std::env::var("LARP_HIDE_PIPELINE_BANNER").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        AtomicBool::new(hidden)
    })
}

/// Live toggle for hiding the top shader-compile progress banner (`LARP_HIDE_PIPELINE_BANNER`, `Q-2.3`).
/// `perf::set_loading(true)` still fires for big batches so 1% / 0.1% lows stay uncontaminated.
pub fn set_hide_pipeline_banner(hide: bool) {
    hide_pipeline_banner_cell().store(hide, Ordering::Release);
    if hide {
        take_away(Place::Top);
    }
}

/// Formats compile-banner percentage suffix (`Q-3.1`) for Whipped ButterCream top banner chrome.
pub(crate) fn format_compile_progress(base_count: &str, pct: u8) -> String {
    format!("{base_count} ({}%)", pct.min(100))
}

/// Whether the top shader-compile progress banner is currently hidden.
pub fn hide_pipeline_banner() -> bool {
    hide_pipeline_banner_cell().load(Ordering::Acquire)
}

/// Shows `panel` in the middle of the top from the next present on, in
/// place of the one shown there. Suppresses brief mid-play compile flashes
/// (`< LARP_COMPILE_BANNER_MIN`, `< 750 ms`) and flags `perf::set_loading(true)`
/// on startup/big-load compile batches.
pub(crate) fn show_at_top(panel: Panel) {
    let batch_total = parse_compile_batch_total(&panel);
    let (show, is_big) = COMPILE_BANNER_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .evaluate(
            std::time::Instant::now(),
            crate::frame::current(),
            batch_total,
            compile_banner_min_batch(),
        );
    if is_big {
        perf::set_loading(true);
    }
    if show && !hide_pipeline_banner() {
        put(Place::Top, panel);
    }
}

/// Shows `panel` at the top and returns its sequence number for [`hide_top_if`].
pub(crate) fn show_at_top_numbered(panel: Panel) -> u64 {
    put(Place::Top, panel)
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    COMPILE_BANNER_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reset();
    perf::set_loading(false);
    take_away(Place::Top);
}

/// Hides the top banner only if `number` is still the active top panel.
pub(crate) fn hide_top_if(number: u64) {
    let slot = &SLOTS[Place::Top as usize];
    let matches = slot
        .panel
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|(n, _)| *n == number);
    if matches {
        take_away(Place::Top);
    }
}

/// Shows a transient notification toast in the top banner slot for `duration`
/// (`30-port-gellhorn` `525e692`, GPL-3.0). Auto-dismisses via [`hide_top_if`]
/// so it never hides a newer shader-compile banner or subsequent toast.
pub fn show_toast_at_top(title: &str, detail: &str, duration: std::time::Duration) {
    let title_w = larp_core::i18n::display_width(title) as u16;
    let detail_w = larp_core::i18n::display_width(detail) as u16;
    let columns = title_w.max(detail_w).clamp(32, 68);
    let mut rows = vec![Row {
        band: Band::Title,
        spans: vec![Span { column: 0, text: title.to_owned(), tone: Tone::Value }],
    }];
    if !detail.is_empty() {
        rows.push(Row {
            band: Band::Plain,
            spans: vec![Span { column: 0, text: detail.to_owned(), tone: Tone::Text }],
        });
    }
    let seq = show_at_top_numbered(Panel { columns, rows });
    let _ = std::thread::Builder::new()
        .name("larp-toast-hide".into())
        .spawn(move || {
            std::thread::sleep(duration);
            hide_top_if(seq);
        });
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Rows' heights before scaling, and the panel's margin.
const ROW_H: u32 = 26;
const TITLE_H: u32 = 34;
const COMPACT_TITLE_H: u32 = 26;
const RULE_H: u32 = 12;
const MARGIN: u32 = 20;

/// How a panel is drawn: the scale of its pixels, and its spacing before
/// scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Look {
    /// Pixels of the picture for one before scaling; need not be whole.
    scale: f32,
    /// Around the rows, and between the panel's sides and its text.
    margin: u32,
    /// A plain row's height.
    row: u32,
    /// A line around the panel.
    border: bool,
}

impl Look {
    /// The settings menu's, at a whole scale.
    fn menu(scale: u32) -> Look {
        Look { scale: scale as f32, margin: MARGIN, row: ROW_H, border: true }
    }

    /// The corner and top banner panels: closer set, with a crisp card border.
    pub(crate) fn corner(scale: f32) -> Look {
        Look { scale, margin: 12, row: 22, border: true }
    }

    /// A length before scaling, in the picture's pixels.
    fn px(&self, v: u32) -> u32 {
        (v as f32 * self.scale).round() as u32
    }
}

/// Official ButterCream overlay semantic design tokens (`skuza-oss/vodka`
/// `ad61e45` token architecture, GPL-3.0-or-later, extended with dual-stop
/// `accent_2` & `accent_fg` and live runtime theme switching).
///
/// Drives the Classic F10 panel, F9 performance HUD, top shader-compile banner,
/// achievement toasts, Painted 5-tab F10 menu (`look.rs`), and Sleek F9 pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayPalette {
    pub bg: [u8; 3],
    pub bg_elevated: [u8; 3],
    pub surface: [u8; 3],
    pub surface_hover: [u8; 3],
    pub border: [u8; 3],
    pub border_strong: [u8; 3],
    pub fg: [u8; 3],
    pub fg_muted: [u8; 3],
    pub fg_subtle: [u8; 3],
    pub accent: [u8; 3],
    pub accent_2: [u8; 3],
    pub accent_fg: [u8; 3],
    pub ok: [u8; 3],
    pub warn: [u8; 3],
    pub danger: [u8; 3],
}

fn blend_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    std::array::from_fn(|i| {
        (f32::from(a[i]) + (f32::from(b[i]) - f32::from(a[i])) * t)
            .round()
            .clamp(0.0, 255.0) as u8
    })
}

fn parse_hex_rgb(value: &str) -> Option<[u8; 3]> {
    let hex = value.trim().strip_prefix('#').unwrap_or(value.trim());
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

impl OverlayPalette {
    /// Default ButterCream brand palette: Dark Espresso + Whipped ButterCream Gold + Berry Frosting Rose.
    pub const BUTTERCREAM: Self = Self {
        bg: [0x12, 0x0E, 0x0C],
        bg_elevated: [0x1B, 0x15, 0x12],
        surface: [0x26, 0x1E, 0x19],
        surface_hover: [0x34, 0x29, 0x22],
        border: [0x3E, 0x31, 0x29],
        border_strong: [0x66, 0x51, 0x42],
        fg: [0xFF, 0xF5, 0xE4],
        fg_muted: [0xCB, 0xB9, 0xA6],
        fg_subtle: [0x8C, 0x78, 0x68],
        accent: [0xF4, 0xC9, 0x7A],
        accent_2: [0xF0, 0x6E, 0x9C],
        accent_fg: [0x1A, 0x11, 0x0C],
        ok: [0x6E, 0xE7, 0xA8],
        warn: [0xF5, 0xB9, 0x42],
        danger: [0xF2, 0x6D, 0x7D],
    };

    /// Red Velvet: Dark Cocoa + Berry Frosting Rose primary + Whipped ButterCream Gold secondary.
    pub const VELVET: Self = Self {
        bg: [0x14, 0x0C, 0x0F],
        bg_elevated: [0x1E, 0x12, 0x17],
        surface: [0x2B, 0x19, 0x21],
        surface_hover: [0x3A, 0x22, 0x2C],
        border: [0x48, 0x2B, 0x38],
        border_strong: [0x75, 0x45, 0x5A],
        fg: [0xFF, 0xF5, 0xE4],
        fg_muted: [0xD2, 0xB8, 0xC2],
        fg_subtle: [0x96, 0x7B, 0x86],
        accent: [0xF0, 0x6E, 0x9C],
        accent_2: [0xF4, 0xC9, 0x7A],
        accent_fg: [0x1A, 0x11, 0x0C],
        ok: [0x6E, 0xE7, 0xA8],
        warn: [0xF5, 0xB9, 0x42],
        danger: [0xF2, 0x6D, 0x7D],
    };

    /// Vice Night: Deep Night Blue + Whipped ButterCream Gold + Neon Berry.
    pub const MIDNIGHT: Self = Self {
        bg: [0x0E, 0x11, 0x1B],
        bg_elevated: [0x16, 0x1B, 0x2B],
        surface: [0x1F, 0x26, 0x3C],
        surface_hover: [0x2B, 0x34, 0x52],
        border: [0x34, 0x3F, 0x61],
        border_strong: [0x57, 0x67, 0x99],
        fg: [0xF4, 0xF7, 0xFF],
        fg_muted: [0xB4, 0xC0, 0xDE],
        fg_subtle: [0x7A, 0x86, 0xA6],
        accent: [0xF4, 0xC9, 0x7A],
        accent_2: [0xF0, 0x6E, 0x9C],
        accent_fg: [0x1A, 0x11, 0x0C],
        ok: [0x6E, 0xE7, 0xA8],
        warn: [0xF5, 0xB9, 0x42],
        danger: [0xF2, 0x6D, 0x7D],
    };

    /// Obsidian: Minimal Dark Charcoal + Crisp White + Muted Slate.
    pub const OBSIDIAN: Self = Self {
        bg: [0x0C, 0x0C, 0x0C],
        bg_elevated: [0x12, 0x12, 0x12],
        surface: [0x18, 0x18, 0x18],
        surface_hover: [0x22, 0x22, 0x22],
        border: [0x26, 0x26, 0x26],
        border_strong: [0x3E, 0x3E, 0x3E],
        fg: [0xF2, 0xF2, 0xF2],
        fg_muted: [0xA3, 0xA3, 0xA3],
        fg_subtle: [0x6E, 0x6E, 0x6E],
        accent: [0xF5, 0xF5, 0xF5],
        accent_2: [0xA3, 0xA3, 0xA3],
        accent_fg: [0x0C, 0x0C, 0x0C],
        ok: [0x7F, 0xA6, 0x8A],
        warn: [0xBF, 0xA0, 0x6C],
        danger: [0xBF, 0x75, 0x75],
    };

    /// Light Frosting: Warm Cream + Caramel Gold + Deep Berry + Deep Espresso Ink.
    pub const FROSTING: Self = Self {
        bg: [0xFA, 0xF4, 0xEC],
        bg_elevated: [0xFF, 0xFB, 0xF5],
        surface: [0xF0, 0xE6, 0xD8],
        surface_hover: [0xE6, 0xD7, 0xC3],
        border: [0xD8, 0xC7, 0xB2],
        border_strong: [0xB3, 0x9B, 0x80],
        fg: [0x1A, 0x11, 0x0C],
        fg_muted: [0x5C, 0x49, 0x3C],
        fg_subtle: [0x8C, 0x77, 0x66],
        accent: [0xB8, 0x7A, 0x1E],
        accent_2: [0xC8, 0x4B, 0x7A],
        accent_fg: [0xFF, 0xFB, 0xF5],
        ok: [0x2D, 0x7A, 0x50],
        warn: [0xA6, 0x6A, 0x14],
        danger: [0xB8, 0x38, 0x4A],
    };

    /// Bright ButterCream: Airy vanilla-cream light theme with rich caramel gold & deep berry.
    pub const BUTTERCREAM_BRIGHT: Self = Self {
        bg: [0xFB, 0xF5, 0xEB],
        bg_elevated: [0xFF, 0xFB, 0xF4],
        surface: [0xF2, 0xE7, 0xD6],
        surface_hover: [0xE5, 0xD4, 0xBB],
        border: [0xD4, 0xC0, 0xA6],
        border_strong: [0xA9, 0x8B, 0x68],
        fg: [0x1C, 0x12, 0x0D],
        fg_muted: [0x5A, 0x46, 0x38],
        fg_subtle: [0x80, 0x69, 0x58],
        accent: [0x9F, 0x65, 0x10],
        accent_2: [0xC8, 0x4B, 0x7A],
        accent_fg: [0xFF, 0xFB, 0xF4],
        ok: [0x1E, 0x7A, 0x4D],
        warn: [0x9C, 0x62, 0x0C],
        danger: [0xB8, 0x2D, 0x42],
    };

    /// Dark ButterCream: Ultra-deep obsidian cocoa with warm amber gold & deep berry rose.
    pub const BUTTERCREAM_DARK: Self = Self {
        bg: [0x0A, 0x08, 0x07],
        bg_elevated: [0x10, 0x0C, 0x0A],
        surface: [0x17, 0x12, 0x0F],
        surface_hover: [0x26, 0x1D, 0x18],
        border: [0x2B, 0x22, 0x1D],
        border_strong: [0x4B, 0x3B, 0x31],
        fg: [0xF5, 0xE9, 0xD6],
        fg_muted: [0xAE, 0x9B, 0x88],
        fg_subtle: [0x76, 0x64, 0x54],
        accent: [0xE6, 0xB8, 0x63],
        accent_2: [0xD9, 0x5C, 0x88],
        accent_fg: [0x12, 0x0C, 0x08],
        ok: [0x5B, 0xD4, 0x96],
        warn: [0xE6, 0xA9, 0x3B],
        danger: [0xE6, 0x5C, 0x6E],
    };

    /// Tokyo High Contrast: Deep indigo-black, electric sky-cyan, sakura magenta & pure white ink.
    pub const TOKYO_HC: Self = Self {
        bg: [0x09, 0x0B, 0x12],
        bg_elevated: [0x10, 0x14, 0x20],
        surface: [0x17, 0x1D, 0x2E],
        surface_hover: [0x27, 0x31, 0x4F],
        border: [0x3A, 0x46, 0x68],
        border_strong: [0x6C, 0x82, 0xB5],
        fg: [0xFF, 0xFF, 0xFF],
        fg_muted: [0xCB, 0xD5, 0xEE],
        fg_subtle: [0x8E, 0x9F, 0xC4],
        accent: [0x4E, 0xE1, 0xFF],
        accent_2: [0xFF, 0x5C, 0xA8],
        accent_fg: [0x06, 0x10, 0x18],
        ok: [0x4E, 0xFF, 0xA1],
        warn: [0xFF, 0xD1, 0x52],
        danger: [0xFF, 0x5C, 0x72],
    };

    /// Vice City: Miami twilight blue & synthwave purple.
    pub const VICE_CITY: Self = Self {
        bg: [0x0D, 0x09, 0x1B],
        bg_elevated: [0x15, 0x0E, 0x2A],
        surface: [0x1F, 0x14, 0x3D],
        surface_hover: [0x35, 0x22, 0x66],
        border: [0x43, 0x2B, 0x78],
        border_strong: [0x7A, 0x52, 0xC7],
        fg: [0xF4, 0xF2, 0xFF],
        fg_muted: [0xC4, 0xB8, 0xEA],
        fg_subtle: [0x8B, 0x7B, 0xB8],
        accent: [0x38, 0xBD, 0xF8],
        accent_2: [0xC0, 0x6B, 0xFF],
        accent_fg: [0x0B, 0x07, 0x18],
        ok: [0x5E, 0xEA, 0xD4],
        warn: [0xFB, 0xBF, 0x24],
        danger: [0xFB, 0x71, 0x85],
    };

    /// Matrix Green: Phosphor green on CRT void black.
    pub const MATRIX: Self = Self {
        bg: [0x04, 0x0A, 0x05],
        bg_elevated: [0x08, 0x12, 0x0A],
        surface: [0x0D, 0x1D, 0x10],
        surface_hover: [0x18, 0x35, 0x1E],
        border: [0x1B, 0x40, 0x22],
        border_strong: [0x2F, 0x75, 0x3B],
        fg: [0xDC, 0xFF, 0xE8],
        fg_muted: [0x85, 0xC9, 0x9A],
        fg_subtle: [0x4E, 0x8A, 0x61],
        accent: [0x00, 0xE6, 0x5A],
        accent_2: [0x10, 0xB9, 0x81],
        accent_fg: [0x03, 0x10, 0x06],
        ok: [0x4D, 0xFF, 0x91],
        warn: [0xC4, 0xF0, 0x42],
        danger: [0xFF, 0x6B, 0x6B],
    };

    // Legacy VODKA aliases preserved for `LARP_OVERLAY_THEME` compatibility.
    const EMBER: Self = Self {
        bg: [0x0C, 0x0B, 0x0A],
        bg_elevated: [0x14, 0x12, 0x10],
        surface: [0x1C, 0x19, 0x17],
        surface_hover: [0x26, 0x22, 0x1F],
        border: [0x2A, 0x25, 0x22],
        border_strong: [0x43, 0x3B, 0x35],
        fg: [0xF5, 0xF2, 0xEE],
        fg_muted: [0xA8, 0x9F, 0x96],
        fg_subtle: [0x73, 0x6A, 0x62],
        accent: [0xF9, 0x73, 0x16],
        accent_2: [0xFB, 0xBF, 0x24],
        accent_fg: [0x0C, 0x0B, 0x0A],
        ok: [0x4A, 0xDE, 0x80],
        warn: [0xFB, 0xBF, 0x24],
        danger: [0xF8, 0x71, 0x71],
    };

    const PAPER: Self = Self {
        bg: [0xF7, 0xF6, 0xF3],
        bg_elevated: [0xFD, 0xFD, 0xFC],
        surface: [0xEF, 0xED, 0xE8],
        surface_hover: [0xE5, 0xE2, 0xDB],
        border: [0xDE, 0xDB, 0xD4],
        border_strong: [0xB5, 0xB0, 0xA6],
        fg: [0x14, 0x14, 0x13],
        fg_muted: [0x52, 0x50, 0x4C],
        fg_subtle: [0x82, 0x7F, 0x78],
        accent: [0x14, 0x14, 0x13],
        accent_2: [0x52, 0x50, 0x4C],
        accent_fg: [0xFD, 0xFD, 0xFC],
        ok: [0x3F, 0x6B, 0x4B],
        warn: [0x8F, 0x6C, 0x2E],
        danger: [0x94, 0x3D, 0x3D],
    };

    const ZINC: Self = Self {
        bg: [0x18, 0x18, 0x1B],
        bg_elevated: [0x1F, 0x1F, 0x23],
        surface: [0x27, 0x27, 0x2C],
        surface_hover: [0x31, 0x31, 0x38],
        border: [0x32, 0x32, 0x3A],
        border_strong: [0x4D, 0x4D, 0x59],
        fg: [0xF4, 0xF4, 0xF6],
        fg_muted: [0xA1, 0xA1, 0xAA],
        fg_subtle: [0x71, 0x71, 0x7A],
        accent: [0xF4, 0xF4, 0xF6],
        accent_2: [0xA1, 0xA1, 0xAA],
        accent_fg: [0x18, 0x18, 0x1B],
        ok: [0x7E, 0xA6, 0x8D],
        warn: [0xC2, 0xA4, 0x6E],
        danger: [0xC2, 0x78, 0x7C],
    };

    const CHALK: Self = Self {
        bg: [0xE6, 0xE6, 0xE4],
        bg_elevated: [0xF0, 0xF0, 0xEE],
        surface: [0xDC, 0xDC, 0xD9],
        surface_hover: [0xD0, 0xD0, 0xCC],
        border: [0xC4, 0xC4, 0xC0],
        border_strong: [0x92, 0x92, 0x8D],
        fg: [0x17, 0x17, 0x17],
        fg_muted: [0x4A, 0x4A, 0x48],
        fg_subtle: [0x72, 0x72, 0x6F],
        accent: [0x1A, 0x1A, 0x1A],
        accent_2: [0x4A, 0x4A, 0x48],
        accent_fg: [0xF0, 0xF0, 0xEE],
        ok: [0x38, 0x61, 0x44],
        warn: [0x87, 0x64, 0x28],
        danger: [0x8C, 0x38, 0x38],
    };

    const INK: Self = Self {
        bg: [0x00, 0x00, 0x00],
        bg_elevated: [0x08, 0x08, 0x08],
        surface: [0x11, 0x11, 0x11],
        surface_hover: [0x1D, 0x1D, 0x1D],
        border: [0x2C, 0x2C, 0x2C],
        border_strong: [0x68, 0x68, 0x68],
        fg: [0xFF, 0xFF, 0xFF],
        fg_muted: [0xC2, 0xC2, 0xC2],
        fg_subtle: [0x80, 0x80, 0x80],
        accent: [0xFF, 0xFF, 0xFF],
        accent_2: [0xC2, 0xC2, 0xC2],
        accent_fg: [0x00, 0x00, 0x00],
        ok: [0xFF, 0xFF, 0xFF],
        warn: [0xB8, 0xB8, 0xB8],
        danger: [0xFF, 0xFF, 0xFF],
    };

    fn from_preset(name: &str) -> Option<(&'static str, Self)> {
        match name.trim().to_ascii_lowercase().as_str() {
            "buttercream" | "default" => Some(("buttercream", Self::BUTTERCREAM)),
            "buttercream_bright" | "buttercream-bright" | "bright_buttercream" | "bright-buttercream" | "butterc_bright" | "bright" => {
                Some(("buttercream_bright", Self::BUTTERCREAM_BRIGHT))
            }
            "buttercream_dark" | "buttercream-dark" | "dark_buttercream" | "dark-buttercream" | "dark" => {
                Some(("buttercream_dark", Self::BUTTERCREAM_DARK))
            }
            "tokyo_hc" | "tokyo-hc" | "tokyo" | "tokyo_high_contrast" => Some(("tokyo_hc", Self::TOKYO_HC)),
            "vice_city" | "vice-city" | "vicecity" => Some(("vice_city", Self::VICE_CITY)),
            "matrix" | "matrix_green" | "matrix-green" => Some(("matrix", Self::MATRIX)),
            "velvet" | "red-velvet" | "red_velvet" => Some(("velvet", Self::VELVET)),
            "midnight" | "vice" | "vice-night" | "vice_night" => Some(("midnight", Self::MIDNIGHT)),
            "obsidian" => Some(("obsidian", Self::OBSIDIAN)),
            "frosting" | "light" | "light-frosting" | "light_frosting" => Some(("frosting", Self::FROSTING)),
            "ember" => Some(("ember", Self::EMBER)),
            "paper" => Some(("paper", Self::PAPER)),
            "zinc" => Some(("zinc", Self::ZINC)),
            "chalk" => Some(("chalk", Self::CHALK)),
            "ink" => Some(("ink", Self::INK)),
            _ => None,
        }
    }

    pub fn parse_named(spec: &str) -> (&'static str, Self) {
        let mut name = "buttercream";
        let mut p = Self::BUTTERCREAM;
        for part in spec.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((key, val)) = part.split_once('=') {
                if key.trim().eq_ignore_ascii_case("preset") {
                    if let Some((n, preset)) = Self::from_preset(val) {
                        name = n;
                        p = preset;
                    }
                    continue;
                }
                let Some(rgb) = parse_hex_rgb(val) else { continue };
                match key.trim().to_ascii_lowercase().as_str() {
                    "bg" => p.bg = rgb,
                    "bg-elevated" | "bg_elevated" => p.bg_elevated = rgb,
                    "surface" => p.surface = rgb,
                    "surface-hover" | "surface_hover" => p.surface_hover = rgb,
                    "border" => p.border = rgb,
                    "border-strong" | "border_strong" => p.border_strong = rgb,
                    "fg" => p.fg = rgb,
                    "fg-muted" | "fg_muted" => p.fg_muted = rgb,
                    "fg-subtle" | "fg_subtle" => p.fg_subtle = rgb,
                    "accent" => p.accent = rgb,
                    "accent-2" | "accent_2" | "accent2" => p.accent_2 = rgb,
                    "accent-fg" | "accent_fg" => p.accent_fg = rgb,
                    "ok" => p.ok = rgb,
                    "warn" => p.warn = rgb,
                    "danger" => p.danger = rgb,
                    _ => {}
                }
            } else if let Some((n, preset)) = Self::from_preset(part) {
                name = n;
                p = preset;
            }
        }
        (name, p)
    }

    pub fn parse(spec: &str) -> Self {
        Self::parse_named(spec).1
    }

    fn selected_band(&self) -> [u8; 3] {
        blend_rgb(self.surface, self.accent, 0.20)
    }

    fn editing_band(&self) -> [u8; 3] {
        blend_rgb(self.surface, self.accent_2, 0.22)
    }

    fn text(&self) -> [u8; 3] {
        blend_rgb(self.fg, self.fg_muted, 0.12)
    }
}

static PALETTE: OnceLock<RwLock<(&'static str, OverlayPalette)>> = OnceLock::new();
static THEME_EPOCH: AtomicU64 = AtomicU64::new(0);

fn palette_cell() -> &'static RwLock<(&'static str, OverlayPalette)> {
    PALETTE.get_or_init(|| {
        let initial = std::env::var("LARP_OVERLAY_THEME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(|s| OverlayPalette::parse_named(&s))
            .unwrap_or(("buttercream", OverlayPalette::BUTTERCREAM));
        RwLock::new(initial)
    })
}

/// Switches the active overlay palette live (preset name or `preset;key=#RRGGBB` spec).
pub fn set_theme(spec: &str) {
    let parsed = OverlayPalette::parse_named(spec);
    *palette_cell().write().unwrap_or_else(|e| e.into_inner()) = parsed;
    THEME_EPOCH.fetch_add(1, Ordering::Release);
}

/// Returns the active built-in theme preset name (`"buttercream"`, `"velvet"`, `"midnight"`, `"obsidian"`, `"frosting"`, ...).
pub fn theme_name() -> &'static str {
    palette_cell().read().unwrap_or_else(|e| e.into_inner()).0
}

/// Returns a copy of the active overlay semantic palette (read once per rasterize).
pub fn palette() -> OverlayPalette {
    palette_cell().read().unwrap_or_else(|e| e.into_inner()).1
}

pub fn accent_rgb() -> [u8; 3] {
    palette().accent
}

pub fn accent2_rgb() -> [u8; 3] {
    palette().accent_2
}

pub fn ok_rgb() -> [u8; 3] {
    palette().ok
}

pub fn warn_rgb() -> [u8; 3] {
    palette().warn
}

pub fn danger_rgb() -> [u8; 3] {
    palette().danger
}

pub fn free_rgb() -> [u8; 3] {
    palette().border_strong
}

pub fn other_rgb() -> [u8; 3] {
    palette().fg_subtle
}

pub fn unnamed_rgb() -> [u8; 3] {
    palette().surface_hover
}

/// Performance impact tier displayed on F10 setting rows (`NS3-6.1`, clean-room).
/// Strictly uses Whipped ButterCream & Berry Espresso tokens (`BRAND_AND_UI_STYLE_GUIDE.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SettingImpact {
    Minimal = 1,
    Low = 2,
    Medium = 3,
    High = 4,
    Heavy = 5,
}

impl SettingImpact {
    pub const ALL: [Self; 5] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Heavy,
    ];

    pub const fn bars(self) -> u8 {
        self as u8
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Minimal => "Minimal",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Heavy => "Heavy",
        }
    }

    /// Semantic bar & badge colors derived strictly from [`OverlayPalette`].
    /// Highlighted chips always pair dark espresso ink (`accent_fg`) with gold fill (`accent`).
    pub const fn colors(self, p: &OverlayPalette) -> panels::BadgeColors {
        match self {
            Self::Minimal | Self::Low => panels::BadgeColors {
                bg: p.surface,
                fg: p.ok,
                border: p.ok,
            },
            Self::Medium => panels::BadgeColors {
                bg: p.accent,
                fg: p.accent_fg,
                border: p.accent,
            },
            Self::High => panels::BadgeColors {
                bg: p.surface,
                fg: p.accent_2,
                border: p.accent_2,
            },
            Self::Heavy => panels::BadgeColors {
                bg: p.surface_hover,
                fg: p.danger,
                border: p.danger,
            },
        }
    }

    /// Builds a compact `Band::Meter` F10 impact row using active ButterCream tokens.
    pub fn meter_row(self, p: &OverlayPalette) -> Row {
        let filled = ((u32::from(self.bars()) * 65_535) / 5) as u16;
        let col = self.colors(p).border;
        Row {
            band: Band::Meter {
                parts: vec![(filled, col)],
                mark: None,
                thick: 4,
            },
            spans: Vec::new(),
        }
    }
}

/// Computes the WCAG 2.1 relative-luminance contrast ratio between two sRGB RGB triplets.
pub fn contrast_ratio(a: [u8; 3], b: [u8; 3]) -> f32 {
    let lin = |c: u8| {
        let v = f32::from(c) / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum = |rgb: [u8; 3]| 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
    let (l1, l2) = {
        let (x, y) = (lum(a), lum(b));
        if x >= y { (x, y) } else { (y, x) }
    };
    (l1 + 0.05) / (l2 + 0.05)
}

fn tone_with(p: &OverlayPalette, t: Tone) -> [u8; 3] {
    match t {
        Tone::Heading => p.fg,
        Tone::Text => p.text(),
        Tone::Dim => p.fg_muted,
        Tone::Value => p.accent,
        Tone::Fixed => p.warn,
        Tone::Now => p.ok,
        Tone::Later => p.warn,
        Tone::Rgb(colour) => colour,
    }
}

fn row_height(band: &Band, look: &Look) -> u32 {
    match band {
        Band::Title | Band::BrandTitle { compact: false } => TITLE_H,
        Band::BrandTitle { compact: true } => COMPACT_TITLE_H,
        Band::Rule => RULE_H,
        Band::Bars(_) | Band::Head => 2 * look.row,
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected | Band::Editing | Band::Slider { .. } => look.row,
    }
}

/// Where the first row starts before scaling: a title row against the
/// border, any other a margin below it.
fn top(panel: &Panel, look: &Look) -> u32 {
    if panel.rows.first().is_some_and(|r| matches!(r.band, Band::Title | Band::BrandTitle { .. })) {
        1
    } else {
        look.margin
    }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel, look: &Look) -> (u32, u32) {
    let width = 2 * look.margin + u32::from(panel.columns) * CELL_W;
    let height = top(panel, look) + look.margin + panel.rows.iter().map(|r| row_height(&r.band, look)).sum::<u32>();
    (width, height)
}

/// The largest whole scale at which the menu's panel fits the output, from
/// one for each 1080 rows of it; 0 if it does not fit at 1.
fn scale(panel: &Panel, width: u32, height: u32) -> u32 {
    let (w, h) = size(panel, &Look::menu(1));
    let mut s = (height / 1080).max(1);
    while s > 0 && (w * s > width || h * s > height) {
        s -= 1;
    }
    s
}

/// The pointer's fractional column on the active classic menu's slider row
/// (`skuza-oss/vodka` `ad61e45`, GPL-3.0-or-later). During a drag, keeps tracking
/// horizontally even if the pointer leaves the row. Returns `None` when a painted
/// menu is shown or no slider row is present.
pub fn menu_slider_column(output: (u32, u32), cursor: [f32; 2], dragging: bool) -> Option<(usize, f32)> {
    let slot = &SLOTS[Place::Middle as usize];
    if !slot.shown.load(Ordering::Acquire) {
        return None;
    }
    let guard = slot.panel.lock().unwrap_or_else(|e| e.into_inner());
    let (_, Content::Panel(panel)) = guard.as_ref()? else {
        return None;
    };
    slider_column(panel, output, cursor, dragging)
}

fn slider_column(panel: &Panel, (width, height): (u32, u32), [x, y]: [f32; 2], dragging: bool) -> Option<(usize, f32)> {
    let s = scale(panel, width, height);
    if s == 0 {
        return None;
    }
    let look = Look::menu(s);
    let (w, h) = size(panel, &look);
    let local = |v: f32, output: u32, extent: u32| (v * output as f32 - ((output.saturating_sub(extent * s)) / 2) as f32) / s as f32;
    let y = local(y, height, h);
    let col = (local(x, width, w) - look.margin as f32) / CELL_W as f32;
    let mut at = top(panel, &look);
    let mut slider_idx = 0usize;
    let mut first_selected = None;
    for row in &panel.rows {
        let bottom = at + row_height(&row.band, &look);
        if let Band::Slider { selected, .. } = row.band {
            if selected && first_selected.is_none() {
                first_selected = Some(slider_idx);
            }
            if !dragging && (at as f32..bottom as f32).contains(&y) {
                return Some((slider_idx, col));
            }
            slider_idx += 1;
        }
        at = bottom;
    }
    if dragging {
        first_selected.or((slider_idx > 0).then_some(0)).map(|idx| (idx, col))
    } else {
        None
    }
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
    /// A painted picture's own pixels with their alpha: blended over the
    /// frame where the pass for it can be made (`blend`).
    pub(crate) rgba: Option<Vec<[u8; 4]>>,
}

/// Draws `panel` as `look` has it. An edge is its place before scaling
/// times the look's scale, rounded to a pixel. A glyph's pixels are laid
/// over the picture by how much of each of the picture's they cover, so
/// text keeps its shape at a scale that is not whole; at a whole scale
/// every pixel is covered wholly or not at all.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn fill_rgb_avx512(mut ptr: *mut u8, chunks64: usize, w0: u64, w1: u64, w2: u64) {
    use std::arch::x86_64::*;
    // 64 RGB pixels = 192 bytes = 8 periods of 24 bytes (3 × u64) = 3 × 64B ZMMs.
    let pat: [u64; 24] = [
        w0, w1, w2, w0, w1, w2, w0, w1,
        w2, w0, w1, w2, w0, w1, w2, w0,
        w1, w2, w0, w1, w2, w0, w1, w2,
    ];
    unsafe {
        let v0 = _mm512_loadu_si512(pat.as_ptr().cast());
        let v1 = _mm512_loadu_si512(pat.as_ptr().add(8).cast());
        let v2 = _mm512_loadu_si512(pat.as_ptr().add(16).cast());
        for _ in 0..chunks64 {
            _mm512_storeu_si512(ptr.cast(), v0);
            _mm512_storeu_si512(ptr.add(64).cast(), v1);
            _mm512_storeu_si512(ptr.add(128).cast(), v2);
            ptr = ptr.add(192);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_rgb_avx2(mut ptr: *mut u8, chunks32: usize, w0: u64, w1: u64, w2: u64) {
    use std::arch::x86_64::*;
    // 32 RGB pixels = 96 bytes = 4 periods of 24 bytes (3 × u64) = 3 × 32B YMMs.
    let pat: [u64; 12] = [w0, w1, w2, w0, w1, w2, w0, w1, w2, w0, w1, w2];
    unsafe {
        let v0 = _mm256_loadu_si256(pat.as_ptr().cast());
        let v1 = _mm256_loadu_si256(pat.as_ptr().add(4).cast());
        let v2 = _mm256_loadu_si256(pat.as_ptr().add(8).cast());
        for _ in 0..chunks32 {
            _mm256_storeu_si256(ptr.cast(), v0);
            _mm256_storeu_si256(ptr.add(32).cast(), v1);
            _mm256_storeu_si256(ptr.add(64).cast(), v2);
            ptr = ptr.add(96);
        }
    }
}

/// Fills `dst` with `colour` using 64-pixel (192B) AVX-512F / 32-pixel (96B) AVX2 /
/// 8-pixel (24B) `u64` stores (`108.7M -> ~14M` PGO blocks).
#[inline]
fn fill_rgb(dst: &mut [[u8; 3]], colour: [u8; 3]) {
    let n = dst.len();
    if n < 8 {
        dst.fill(colour);
        return;
    }
    let [r, g, b] = colour;
    // 8 pixels = 24 bytes = 3 little-endian u64 words:
    // w0: [r g b r g b r g]
    // w1: [b r g b r g b r]
    // w2: [g b r g b r g b]
    let w0 = u64::from_le_bytes([r, g, b, r, g, b, r, g]);
    let w1 = u64::from_le_bytes([b, r, g, b, r, g, b, r]);
    let w2 = u64::from_le_bytes([g, b, r, g, b, r, g, b]);
    let mut done = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            let chunks64 = n / 64;
            // SAFETY: `chunks64 * 64 <= n`, so `chunks64 * 192` bytes are strictly in bounds.
            unsafe {
                fill_rgb_avx512(dst.as_mut_ptr().cast::<u8>(), chunks64, w0, w1, w2);
            }
            done = chunks64 * 64;
        } else if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            let chunks32 = n / 32;
            // SAFETY: `chunks32 * 32 <= n`, so `chunks32 * 96` bytes are strictly in bounds.
            unsafe {
                fill_rgb_avx2(dst.as_mut_ptr().cast::<u8>(), chunks32, w0, w1, w2);
            }
            done = chunks32 * 32;
        }
    }
    let rem = n - done;
    let chunks8 = rem / 8;
    if chunks8 > 0 {
        // SAFETY: `done + chunks8 * 8 <= n`.
        unsafe {
            let mut ptr = dst.as_mut_ptr().add(done).cast::<u64>();
            for _ in 0..chunks8 {
                ptr.write_unaligned(w0);
                ptr.add(1).write_unaligned(w1);
                ptr.add(2).write_unaligned(w2);
                ptr = ptr.add(3);
            }
        }
        done += chunks8 * 8;
    }
    if done < n {
        dst[done..].fill(colour);
    }
}

fn fill_hgradient_rgb(dst: &mut [[u8; 3]], left: [u8; 3], right: [u8; 3]) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    if left == right || n == 1 {
        fill_rgb(dst, left);
        return;
    }
    let denom = (n - 1) as f32;
    for (i, px) in dst.iter_mut().enumerate() {
        *px = blend_rgb(left, right, i as f32 / denom);
    }
}

pub(crate) fn raster(panel: &Panel, look: Look) -> Picture {
    let p = palette();
    let (w, h) = size(panel, &look);
    let px = |v: u32| look.px(v);
    let (width, height) = (px(w).max(1), px(h).max(1));
    let one = px(1).max(1);
    let n_pixels = (width * height) as usize;
    let mut pixels = Vec::<[u8; 3]>::with_capacity(n_pixels);
    // SAFETY: immediately initialized across the full `0..n_pixels` span by `fill_rgb`.
    unsafe {
        pixels.set_len(n_pixels);
    }
    fill_rgb(&mut pixels, p.bg);
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                fill_rgb(&mut pixels[row + x0 as usize..row + x1 as usize], colour);
            }
        }
    };
    if look.border {
        fill(0, 0, width, one, p.border_strong);
        fill(0, height - one, width, height, p.border_strong);
        fill(0, 0, one, height, p.border_strong);
        fill(width - one, 0, width, height, p.border_strong);
    }
    let mut y = top(panel, &look);
    // Text, drawn once the bands are down: column, top before scaling, the
    // glyphs' size (1, or 2 for a head row's first span), text, colour.
    let mut texts: Vec<(u32, u32, u32, &str, [u8; 3])> = Vec::new();
    // Branded cupcake emblems scheduled by `Band::BrandTitle`: (x0, y0, diameter) in output px.
    let mut logos: Vec<(i32, i32, u32)> = Vec::new();
    let stripe_px = if look.border { px(2).max(1) } else { 0 };
    for (row_idx, row) in panel.rows.iter().enumerate() {
        let rh = row_height(&row.band, &look);
        let (y0, y1) = (px(y), px(y + rh));
        match &row.band {
            Band::Title => {
                fill(one, y0, width.saturating_sub(one), y1, p.bg_elevated);
                fill(one, y1.saturating_sub(one), width.saturating_sub(one), y1, p.border);
            }
            Band::BrandTitle { compact } => {
                fill(one, y0, width.saturating_sub(one), y1, p.bg_elevated);
                fill(one, y1.saturating_sub(one), width.saturating_sub(one), y1, p.border);
                let inner_top = y0 + if row_idx == 0 { stripe_px } else { 0 };
                let inner_bot = y1.saturating_sub(one);
                let inner_h = inner_bot.saturating_sub(inner_top);
                let target_d = px(if *compact { 18 } else { 24 });
                let logo_d = target_d.max(12).min(inner_h.saturating_sub(2).max(10));
                let lx = (px(look.margin) + px(if *compact { 1 } else { 2 })) as i32;
                let ly = (inner_top + inner_h.saturating_sub(logo_d) / 2) as i32;
                logos.push((lx, ly, logo_d));
            }
            Band::Selected | Band::Slider { selected: true, editing: false, .. } => {
                let left = px(look.margin / 2);
                let right = width.saturating_sub(left);
                fill(left, y0, right, y1, p.selected_band());
                fill(left, y0, left + px(3).max(1), y1, p.accent);
            }
            Band::Editing | Band::Slider { selected: true, editing: true, .. } => {
                let left = px(look.margin / 2);
                let right = width.saturating_sub(left);
                fill(left, y0, right, y1, p.editing_band());
                fill(left, y0, left + px(3).max(1), y1, p.accent_2);
            }
            Band::Rule => {
                let line = px(y + rh / 2);
                fill(px(look.margin), line, width.saturating_sub(px(look.margin)), line + one, p.border);
            }
            Band::Bars(bars) => {
                // A baseline, and the bars standing on it in slots of three
                // (two of bar, one of gap) before scaling.
                let (left, right) = (look.margin, w - look.margin);
                let base = y + rh - 1;
                fill(px(left), px(base), px(right), y1, p.border);
                let shown = bars.len().min(((right - left) / 3) as usize);
                let mut x = right - shown as u32 * 3;
                for &(tall, tone_of) in &bars[bars.len() - shown..] {
                    let bar = (u32::from(tall) * (rh - 2) / 255).max(u32::from(tall > 0));
                    fill(px(x), px(base - bar), px(x + 2), px(base), tone_with(&p, tone_of));
                    x += 3;
                }
                y += rh;
                continue;
            }
            Band::Meter { parts, mark, thick } => {
                let (left, right) = (px(look.margin), px(w - look.margin));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, p.surface);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                if let Some(mark) = mark {
                    let x = along(u64::from(*mark)).min(right - one);
                    fill(x, y0, x + one, y1, p.fg);
                }
                y += rh;
                continue;
            }
            Band::Plain | Band::Head | Band::Slider { selected: false, .. } => {}
        }
        if let Band::Slider { editing, start, end, mark, .. } = row.band {
            let edge = |col| px(look.margin + u32::from(col) * CELL_W);
            let (left, right) = (edge(start), edge(end));
            let mid = y + rh / 2;
            let bar_col = if editing { p.accent_2 } else { p.accent };
            fill(left, px(mid.saturating_sub(2)), right, px(mid + 2), p.border_strong);
            let x = left + (u64::from(right.saturating_sub(left)) * u64::from(mark) / u64::from(u16::MAX)) as u32;
            fill(left, px(mid.saturating_sub(2)), x, px(mid + 2), bar_col);
            let thumb_half = px(3).max(1);
            fill(x.saturating_sub(thumb_half), px(mid.saturating_sub(8)), x + thumb_half, px(mid + 8), p.fg);
        }
        // Glyphs sit in the middle of their row. In a head row the first
        // span's are twice the size and the others stand on its baseline (a
        // glyph's is 14 of its 18 rows down).
        let head = row.band == Band::Head;
        let top_pad = if row_idx == 0 && matches!(row.band, Band::BrandTitle { .. }) { 2 } else { 0 };
        let usable = rh.saturating_sub(top_pad);
        let first = y + top_pad + usable.saturating_sub(GLYPH_H * if head { 2 } else { 1 }) / 2;
        for (n, span) in row.spans.iter().enumerate() {
            let (big, at) = match (head, n) {
                (true, 0) => (2, first),
                (true, _) => (1, first + 14),
                (false, _) => (1, first),
            };
            texts.push((u32::from(span.column), at, big, span.text.as_str(), tone_with(&p, span.tone)));
        }
        y += rh;
    }
    // Signature ButterCream 2px top horizontal accent -> accent_2 gradient stripe on bordered panels.
    if look.border {
        let stripe = px(2).max(1);
        let x0 = one.min(width);
        let x1 = width.saturating_sub(one).max(x0);
        if x0 < x1 {
            for sy in one..(one + stripe).min(height) {
                let row = (sy * width) as usize;
                fill_hgradient_rgb(&mut pixels[row + x0 as usize..row + x1 as usize], p.accent, p.accent_2);
            }
        }
    }
    for (lx, ly, ld) in logos {
        logo::draw_on_rgb(&mut pixels, width, height, lx, ly, ld, &p);
    }
    let is_zh_tw = larp_core::i18n::language() == "zh-TW";
    for (column, top, big, text, colour) in texts {
        let mut col = column;
        for c in text.chars() {
            let cw = larp_core::i18n::char_width(c) as u32 * big;
            if col + cw > u32::from(panel.columns) {
                break;
            }
            if c == ' ' {
                col += cw;
                continue;
            }
            if c.is_ascii() {
                let left = look.margin + col * CELL_W + big;
                // The picture's pixels for one of the glyph's.
                let k = look.scale * big as f32;
                let (x0, y0) = (px(left), px(top));
                let shape = glyph_cover(c, k);
                let x1 = px(left + shape.src_w as u32 * big).min(width);
                let y1 = px(top + GLYPH_H * big).min(height);
                let max_lx = (x1.saturating_sub(x0) as usize).min(shape.nz_x1);
                let max_ly = (y1.saturating_sub(y0) as usize).min(shape.nz_y1);
                if shape.nz_x0 < max_lx && shape.nz_y0 < max_ly {
                    let w_stride = width as usize;
                    let col_f = [f32::from(colour[0]), f32::from(colour[1]), f32::from(colour[2])];
                    for ly in shape.nz_y0..max_ly {
                        let cov_row = &shape.cells[ly * shape.width..];
                        let dst_row = &mut pixels[(y0 as usize + ly) * w_stride + x0 as usize..];
                        for lx in shape.nz_x0..max_lx {
                            let cover = cov_row[lx];
                            if cover >= 1.0 {
                                dst_row[lx] = colour;
                            } else if cover > 0.0 {
                                let under = dst_row[lx];
                                dst_row[lx] = [
                                    (f32::from(under[0]) + (col_f[0] - f32::from(under[0])) * cover).round() as u8,
                                    (f32::from(under[1]) + (col_f[1] - f32::from(under[1])) * cover).round() as u8,
                                    (f32::from(under[2]) + (col_f[2] - f32::from(under[2])) * cover).round() as u8,
                                ];
                            }
                        }
                    }
                }
            } else {
                let left = look.margin + col * CELL_W;
                let (x0, y0) = (px(left), px(top));
                let cell_w_px = px(cw * CELL_W).max(1);
                let cell_h_px = px(GLYPH_H * big).max(1);
                if let Some(mask) = font::rasterize_unicode(c, cell_w_px, cell_h_px, is_zh_tw) {
                    let x1 = (x0 + cell_w_px).min(width);
                    let y1 = (y0 + cell_h_px).min(height);
                    for y in y0..y1 {
                        let my = (y - y0) as usize;
                        for x in x0..x1 {
                            let mx = (x - x0) as usize;
                            let alpha = mask[my * cell_w_px as usize + mx];
                            if alpha > 0 {
                                let cover = f32::from(alpha) / 255.0;
                                let at = (y * width + x) as usize;
                                let under = pixels[at];
                                pixels[at] = std::array::from_fn(|n| {
                                    (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round()
                                        as u8
                                });
                            }
                        }
                    }
                }
            }
            col += cw;
        }
    }
    Picture {
        width,
        height,
        pixels,
        rgba: None,
    }
}

/// Cached smoothed ASCII glyph pixel coverage at one scale (`k`), with
/// precomputed tight non-zero bounding box (`nz_x0..nz_x1`, `nz_y0..nz_y1`).
struct Cover {
    src_w: usize,
    width: usize,
    nz_x0: usize,
    nz_y0: usize,
    nz_x1: usize,
    nz_y1: usize,
    cells: Vec<f32>,
}

fn glyph_cover(c: char, k: f32) -> std::sync::Arc<Cover> {
    use std::collections::HashMap;
    use std::sync::{Arc, OnceLock};
    static SHAPES: OnceLock<Mutex<HashMap<(char, u32), Arc<Cover>>>> = OnceLock::new();
    let shapes = SHAPES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = shapes.lock().unwrap_or_else(|e| e.into_inner()).get(&(c, k.to_bits())) {
        return hit.clone();
    }
    let glyph = font::glyph(c);
    let src_w = glyph[0].len();
    let width = (src_w as f32 * k).ceil() as usize + 1;
    let height = (glyph.len() as f32 * k).ceil() as usize + 1;
    let mut cells = vec![0.0f32; width * height];
    let (mut nz_x0, mut nz_y0, mut nz_x1, mut nz_y1) = (width, height, 0usize, 0usize);
    for y in 0..height {
        let (v0, v1) = (y as f32 / k, (y + 1) as f32 / k);
        for x in 0..width {
            let (u0, u1) = (x as f32 / k, (x + 1) as f32 / k);
            let mut cover = 0.0f32;
            for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                    if glyph[gy][gx] {
                        cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                    }
                }
            }
            let c_val = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
            cells[y * width + x] = c_val;
            if c_val > 0.0 {
                nz_x0 = nz_x0.min(x);
                nz_y0 = nz_y0.min(y);
                nz_x1 = nz_x1.max(x + 1);
                nz_y1 = nz_y1.max(y + 1);
            }
        }
    }
    let shape = Arc::new(Cover { src_w, width, nz_x0, nz_y0, nz_x1, nz_y1, cells });
    shapes.lock().unwrap_or_else(|e| e.into_inner()).insert((c, k.to_bits()), shape.clone());
    shape
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    Bgra8,
    Rgb10a2,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 as an IEEE-754 binary16 half (non-negative normal values, clamped to max finite half).
fn half(v: f32) -> u16 {
    if !v.is_finite() {
        return if v.is_sign_positive() && v.is_infinite() { 0x7BFF } else { 0 };
    }
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    if exp >= 31 {
        return 0x7BFF;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

const PQ_COLOR_SLOTS: usize = 512;
const PQ_M1: f64 = 2610.0 / 16384.0;
const PQ_M2: f64 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f64 = 3424.0 / 4096.0;
const PQ_C2: f64 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f64 = 2392.0 / 4096.0 * 32.0;
const P709_TO_P2020: [[f64; 3]; 3] = [
    [0.6274039, 0.3292830, 0.0433131],
    [0.0690973, 0.9195404, 0.0113623],
    [0.0163914, 0.0880133, 0.8955953],
];

fn pq_encode(nits: f64) -> f64 {
    let y = if nits.is_finite() { nits.clamp(0.0, 10_000.0) / 10_000.0 } else { 0.0 };
    let p = y.powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * p) / (1.0 + PQ_C3 * p)).powf(PQ_M2)
}

/// Encodes an 8-bit gamma-2.2 BT.709 sRGB colour into a BT.2020 PQ `R10G10B10A2`
/// word scaled so white lands at `white` nits (`57-larp-more-better af6892c`).
pub(crate) fn pq_word([r, g, b]: [u8; 3], white: f32) -> u32 {
    let lin = [r, g, b].map(|c| (f64::from(c) / 255.0).powf(2.2));
    let w = if white.is_finite() { f64::from(white).clamp(0.0, 10_000.0) } else { 203.0 };
    let code = |row: &[f64; 3]| {
        let l = row[0] * lin[0] + row[1] * lin[1] + row[2] * lin[2];
        ((pq_encode(l * w) * 1023.0).round() as u32).min(1023)
    };
    let [cr, cg, cb] = P709_TO_P2020.each_ref().map(code);
    cr | (cg << 10) | (cb << 20) | (3 << 30)
}

/// 512-slot direct-mapped cache of opaque RGB -> PQ `R10G10B10A2` words scoped to one
/// solid-panel upload (and therefore one `paper_white`; `57-larp-more-better af6892c`).
struct PqColors([(u32, u32); PQ_COLOR_SLOTS]);

impl PqColors {
    fn new() -> Self {
        Self([(0, 0); PQ_COLOR_SLOTS])
    }

    fn get_or_insert(&mut self, [r, g, b]: [u8; 3], encode: impl FnOnce() -> u32) -> u32 {
        let key = u32::from_le_bytes([r, g, b, 255]);
        let index = (key.wrapping_mul(0x9e37_79b1) >> (u32::BITS - PQ_COLOR_SLOTS.ilog2())) as usize;
        let entry = &mut self.0[index];
        if entry.0 != key {
            *entry = (key, encode());
        }
        entry.1
    }
}

/// Precomputed sRGB byte -> scRGB linear IEEE-754 half-float LUT scaled by `paper_white / 80.0`.
fn scrgb_channels(hdr_white: Option<f32>) -> [u16; 256] {
    let scale = hdr_white
        .filter(|w| w.is_finite() && *w > 0.0)
        .map_or(1.0, |white| white / 80.0);
    std::array::from_fn(|byte| {
        let c = byte as f32 / 255.0;
        let linear = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        half(linear * scale)
    })
}

/// Precomputed sRGB u8 -> linear IEEE-754 half-float LUT for `Texel::Rgba16f`.
fn half_srgb_lut() -> &'static [u16; 256] {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = i as f32 / 255.0;
            let lin = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            half(lin)
        })
    })
}

/// Precomputed 8-bit -> 10-bit channel LUT for `Texel::Rgb10a2`.
const TEN_LUT: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = (i as u32 * 1023) / 255;
        i += 1;
    }
    t
};

/// SSSE3 16-pixel (48B RGB24 -> 64B RGBA32/BGRA32) row encoder using `pshufb`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn encode_rgb24_to_32_ssse3<const BGRA: bool>(row: &[[u8; 3]], out: *mut u8) {
    use std::arch::x86_64::*;
    let shuf0 = if BGRA {
        _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1)
    } else {
        _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1)
    };
    let shuf1 = if BGRA {
        _mm_setr_epi8(14, 13, 12, -1, 1, 0, -1, -1, 4, 3, 2, -1, 7, 6, 5, -1)
    } else {
        _mm_setr_epi8(12, 13, 14, -1, -1, 0, 1, -1, 2, 3, 4, -1, 5, 6, 7, -1)
    };
    let shuf_p0 = if BGRA {
        _mm_setr_epi8(2, 1, 0, -1, 5, 4, 3, -1, 8, 7, 6, -1, 11, 10, 9, -1)
    } else {
        _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1)
    };
    let _ = shuf1;
    let alpha = _mm_set1_epi32(0xff00_0000_u32 as i32);
    let src = row.as_ptr().cast::<u8>();
    let n = row.len();
    let mut x = 0usize;
    unsafe {
        // Process 16 pixels (48 input bytes -> 64 output bytes) via overlapping 16B loads
        // (`src + 3*x`, `src + 3*x + 12`, `src + 3*x + 24`, `src + 3*x + 36` — requires 52 bytes
        // readable, so stop at `x + 16 < n` or `3*(x+12)+16 <= 3*n` => `x + 18 <= n`).
        while x + 18 <= n {
            let p = src.add(3 * x);
            let q = out.add(4 * x);
            let v0 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p.cast()), shuf0), alpha);
            let v1 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p.add(12).cast()), shuf_p0), alpha);
            let v2 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p.add(24).cast()), shuf_p0), alpha);
            let v3 = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p.add(36).cast()), shuf_p0), alpha);
            _mm_storeu_si128(q.cast(), v0);
            _mm_storeu_si128(q.add(16).cast(), v1);
            _mm_storeu_si128(q.add(32).cast(), v2);
            _mm_storeu_si128(q.add(48).cast(), v3);
            x += 16;
        }
        while x + 6 <= n {
            let p = src.add(3 * x);
            let v = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128(p.cast()), shuf0), alpha);
            _mm_storeu_si128(out.add(4 * x).cast(), v);
            x += 4;
        }
        while x < n {
            let [r, g, b] = *row.get_unchecked(x);
            let px = if BGRA { [b, g, r, 255] } else { [r, g, b, 255] };
            out.add(4 * x).cast::<[u8; 4]>().write_unaligned(px);
            x += 1;
        }
    }
}

/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * size_of::<T>()`.
unsafe fn encode_rows<T>(
    picture: &Picture,
    to: *mut u8,
    pitch: usize,
    mut convert: impl FnMut([u8; 3]) -> T,
) {
    let w = picture.width as usize;
    let h = picture.height as usize;
    let rgba = picture.rgba.as_deref().filter(|r| picture.pixels.is_empty() && r.len() >= w * h);
    for y in 0..h {
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch).cast::<T>() };
        if let Some(rgba) = rgba {
            let row = &rgba[y * w..(y + 1) * w];
            for (x, &[r, g, b, _]) in row.iter().enumerate() {
                // SAFETY: `x < w` and `pitch` fits one full row.
                unsafe { out.add(x).write_unaligned(convert([r, g, b])) };
            }
        } else {
            let row = &picture.pixels[y * w..(y + 1) * w];
            for (x, &rgb) in row.iter().enumerate() {
                // SAFETY: `x < w` and `pitch` fits one full row.
                unsafe { out.add(x).write_unaligned(convert(rgb)) };
            }
        }
    }
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// When `hdr_white` is `Some(nits)`, `Rgb10a2` is encoded as BT.2020 PQ via a
/// 512-slot [`PqColors`] cache and `Rgba16f` is scaled linearly by `nits / 80.0`
/// (`57-larp-more-better af6892c`). Reads `picture.rgba` when `picture.pixels`
/// is empty (`09-darner ff136862`).
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode_hdr(
    picture: &Picture,
    texel: Texel,
    to: *mut u8,
    pitch: usize,
    hdr_white: Option<f32>,
) {
    let w = picture.width as usize;
    let h = picture.height as usize;
    let has_rgb = picture.pixels.len() >= w * h && !picture.pixels.is_empty();
    match (texel, hdr_white) {
        (Texel::Rgba8, _) if has_rgb => {
            #[cfg(target_arch = "x86_64")]
            let use_ssse3 = std::arch::is_x86_feature_detected!("ssse3");
            for y in 0..h {
                let row = &picture.pixels[y * w..(y + 1) * w];
                let out = unsafe { to.add(y * pitch) };
                #[cfg(target_arch = "x86_64")]
                if use_ssse3 {
                    unsafe { encode_rgb24_to_32_ssse3::<false>(row, out) };
                    continue;
                }
                for (x, &[r, g, b]) in row.iter().enumerate() {
                    unsafe { out.add(4 * x).cast::<[u8; 4]>().write_unaligned([r, g, b, 255]) };
                }
            }
        }
        (Texel::Bgra8, _) if has_rgb => {
            #[cfg(target_arch = "x86_64")]
            let use_ssse3 = std::arch::is_x86_feature_detected!("ssse3");
            for y in 0..h {
                let row = &picture.pixels[y * w..(y + 1) * w];
                let out = unsafe { to.add(y * pitch) };
                #[cfg(target_arch = "x86_64")]
                if use_ssse3 {
                    unsafe { encode_rgb24_to_32_ssse3::<true>(row, out) };
                    continue;
                }
                for (x, &[r, g, b]) in row.iter().enumerate() {
                    unsafe { out.add(4 * x).cast::<[u8; 4]>().write_unaligned([b, g, r, 255]) };
                }
            }
        }
        (Texel::Rgba8, _) => unsafe { encode_rows(picture, to, pitch, |[r, g, b]| [r, g, b, 255]) },
        (Texel::Bgra8, _) => unsafe { encode_rows(picture, to, pitch, |[r, g, b]| [b, g, r, 255]) },
        (Texel::Rgb10a2, None) => unsafe {
            encode_rows(picture, to, pitch, |[r, g, b]| {
                TEN_LUT[r as usize] | (TEN_LUT[g as usize] << 10) | (TEN_LUT[b as usize] << 20) | (3 << 30)
            });
        },
        (Texel::Rgb10a2, Some(white)) => {
            let mut colors = PqColors::new();
            unsafe {
                encode_rows(picture, to, pitch, |rgb| colors.get_or_insert(rgb, || pq_word(rgb, white)));
            }
        }
        (Texel::Rgba16f, None) => {
            let lut = half_srgb_lut();
            let one = half(1.0);
            unsafe {
                encode_rows(picture, to, pitch, |[r, g, b]| [lut[r as usize], lut[g as usize], lut[b as usize], one]);
            }
        }
        (Texel::Rgba16f, Some(white)) => {
            let lut = scrgb_channels(Some(white));
            let one = half(1.0);
            unsafe {
                encode_rows(picture, to, pitch, |[r, g, b]| [lut[r as usize], lut[g as usize], lut[b as usize], one]);
            }
        }
    }
}

/// SDR-compatible 4-argument wrapper around [`encode_hdr`].
///
/// # Safety
/// Same as [`encode_hdr`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    // SAFETY: per caller.
    unsafe { encode_hdr(picture, texel, to, pitch, None) };
}

fn picture_from_rgba(
    width: u32,
    height: u32,
    pixels: Vec<[u8; 4]>,
    need_rgb: bool,
    squeeze_by: (f32, f32),
) -> Picture {
    // Skip allocating/copying RGB when the blend pass consumes RGBA directly (`#2268`).
    let rgb = if need_rgb {
        pixels.iter().map(|&[r, g, b, _]| [r, g, b]).collect()
    } else {
        Vec::new()
    };
    squeeze(Picture { width, height, pixels: rgb, rgba: Some(pixels) }, squeeze_by.0, squeeze_by.1)
}

/// The panel to draw at `place`: its number, its picture and the look it
/// was drawn with (`look_of` gives it, or none if the panel does not fit),
/// unless it is the one numbered `drawn`. Drawn outside the place's lock,
/// which [`show`] takes.
fn picture(
    place: Place,
    drawn: u64,
    output: (u32, u32),
    squeeze_by: (f32, f32),
    need_rgb: bool,
    draw: impl FnOnce(&Panel) -> Option<(Picture, u32)>,
) -> Option<(u64, Picture, u32)> {
    let (number, panel) = {
        let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
        let (number, panel) = panel.as_ref()?;
        if *number == drawn {
            return None;
        }
        (*number, panel.clone())
    };
    match panel {
        Content::Panel(panel) => {
            let (picture, inset) = draw(&panel)?;
            Some((number, picture, inset))
        }
        Content::Prepainted(ready) => {
            let sq = squeeze_of(output.0, output.1);
            let cur_theme = THEME_EPOCH.load(Ordering::Acquire);
            if ready.output == output && ready.squeeze == sq && ready.theme_epoch == cur_theme {
                let rgb = if need_rgb {
                    ready.rgba.iter().map(|&[r, g, b, _]| [r, g, b]).collect()
                } else {
                    Vec::new()
                };
                Some((
                    number,
                    Picture {
                        width: ready.width,
                        height: ready.height,
                        pixels: rgb,
                        rgba: Some(ready.rgba.clone()),
                    },
                    0,
                ))
            } else {
                let (width, height, pixels) = (ready.again)(output.0, output.1)?;
                if width == 0 || height == 0 || pixels.len() != (width * height) as usize {
                    return None;
                }
                Some((number, picture_from_rgba(width, height, pixels, need_rgb, squeeze_by), 0))
            }
        }
        Content::Painted(paint) => {
            let (width, height, pixels) = paint(output.0, output.1)?;
            if width == 0 || height == 0 || pixels.len() != (width * height) as usize {
                return None;
            }
            Some((number, picture_from_rgba(width, height, pixels, need_rgb, squeeze_by), 0))
        }
    }
}

/// `picture` made `fx` as wide and `fy` as high, each pixel the mean of what it covers:
/// the window stretches the swap chain's buffer to another shape (a monitor wider than
/// 16:9), and the title's picture is drawn narrower to make up for it
/// (`planes::aspect_viewport`); so is a panel, or the window would stretch it.
fn squeeze(picture: Picture, fx: f32, fy: f32) -> Picture {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let nw = ((w as f32 * fx).round() as usize).clamp(1, w.max(1));
    let nh = ((h as f32 * fy).round() as usize).clamp(1, h.max(1));
    if nw == w && nh == h {
        return picture;
    }
    /// Flat packed area-filter taps along one axis (`larpcity #2268`).
    fn weights(from: usize, to: usize) -> (Vec<(u32, u32)>, Vec<(u32, f32)>) {
        let step = from as f32 / to as f32;
        let inv_step = 1.0 / step;
        let mut ranges = Vec::with_capacity(to);
        let mut taps = Vec::with_capacity(to * 3);
        for i in 0..to {
            let start = taps.len() as u32;
            let (a, b) = (i as f32 * step, (i + 1) as f32 * step);
            let j0 = a.floor() as usize;
            let j1 = (b.ceil() as usize).min(from);
            for j in j0..j1 {
                let wt = ((j + 1) as f32).min(b) - (j as f32).max(a);
                if wt > 0.0 {
                    taps.push((j as u32, wt * inv_step));
                }
            }
            ranges.push((start, taps.len() as u32));
        }
        (ranges, taps)
    }
    fn resample<const N: usize>(from: &[[u8; N]], (w, h): (usize, usize), (nw, nh): (usize, usize)) -> Vec<[u8; N]> {
        if nw == w {
            let (yr, yt) = weights(h, nh);
            let mut pixels = vec![[0u8; N]; nw * nh];
            let mut row_acc = vec![[0f32; N]; nw];
            for (y, &(s, e)) in yr.iter().enumerate() {
                row_acc.fill([0f32; N]);
                for &(j, wt) in &yt[s as usize..e as usize] {
                    let src_row = &from[j as usize * nw..(j as usize + 1) * nw];
                    for (acc, p) in row_acc.iter_mut().zip(src_row.iter()) {
                        for n in 0..N {
                            acc[n] += f32::from(p[n]) * wt;
                        }
                    }
                }
                let dst_row = &mut pixels[y * nw..(y + 1) * nw];
                for (dst, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
                    *dst = acc.map(|v| v.round().clamp(0.0, 255.0) as u8);
                }
            }
            return pixels;
        }
        let (xr, xt) = weights(w, nw);
        if nh == h {
            let mut pixels = vec![[0u8; N]; nw * nh];
            for y in 0..h {
                let src_row = &from[y * w..(y + 1) * w];
                let dst_row = &mut pixels[y * nw..(y + 1) * nw];
                for (dst, &(s, e)) in dst_row.iter_mut().zip(xr.iter()) {
                    let mut sum = [0f32; N];
                    for &(j, wt) in &xt[s as usize..e as usize] {
                        let p = src_row[j as usize];
                        for n in 0..N {
                            sum[n] += f32::from(p[n]) * wt;
                        }
                    }
                    *dst = sum.map(|v| v.round().clamp(0.0, 255.0) as u8);
                }
            }
            return pixels;
        }
        let (yr, yt) = weights(h, nh);
        let mut across = vec![[0f32; N]; nw * h];
        for y in 0..h {
            let src_row = &from[y * w..(y + 1) * w];
            let mid_row = &mut across[y * nw..(y + 1) * nw];
            for (mid, &(s, e)) in mid_row.iter_mut().zip(xr.iter()) {
                let mut sum = [0f32; N];
                for &(j, wt) in &xt[s as usize..e as usize] {
                    let p = src_row[j as usize];
                    for n in 0..N {
                        sum[n] += f32::from(p[n]) * wt;
                    }
                }
                *mid = sum;
            }
        }
        let mut pixels = vec![[0u8; N]; nw * nh];
        let mut row_acc = vec![[0f32; N]; nw];
        for (y, &(s, e)) in yr.iter().enumerate() {
            row_acc.fill([0f32; N]);
            for &(j, wt) in &yt[s as usize..e as usize] {
                let mid_row = &across[j as usize * nw..(j as usize + 1) * nw];
                for (acc, p) in row_acc.iter_mut().zip(mid_row.iter()) {
                    for n in 0..N {
                        acc[n] += p[n] * wt;
                    }
                }
            }
            let dst_row = &mut pixels[y * nw..(y + 1) * nw];
            for (dst, acc) in dst_row.iter_mut().zip(row_acc.iter()) {
                *dst = acc.map(|v| v.round().clamp(0.0, 255.0) as u8);
            }
        }
        pixels
    }
    let has_rgb = !picture.pixels.is_empty();
    let rgba = picture.rgba.as_deref().map(|p| resample(p, (w, h), (nw, nh)));
    let pixels = match &rgba {
        Some(rgba) if has_rgb => rgba.iter().map(|&[r, g, b, _]| [r, g, b]).collect(),
        Some(_) => Vec::new(),
        None => resample(&picture.pixels, (w, h), (nw, nh)),
    };
    Picture { width: nw as u32, height: nh as u32, pixels, rgba }
}

/// How much narrower (or lower) a panel is drawn on an output `width` x `height`, so that
/// the window's stretch gives it back its shape, in 4096ths: `(4096, 4096)` when the
/// window has the buffer's shape.
fn squeeze_of(width: u32, height: u32) -> (u32, u32) {
    match crate::planes::aspect_viewport([width, height]) {
        Some(vp) if width > 0 && height > 0 => (
            ((vp.Width / width as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
            ((vp.Height / height as f32) * 4096.0).round().clamp(256.0, 4096.0) as u32,
        ),
        _ => (4096, 4096),
    }
}

pub(crate) use copy::{
    CompositePanel, CompositePrep, Held, prepare_composite, record, record_after, trim_idle_pools,
    ui_recomp_compatible,
};

/// A painted picture blended over the back buffer by each pixel's alpha:
/// one triangle whose pixel shader reads the picture from an upload
/// buffer (after Darner's see-through pass, host/overlay.rs).
mod blend {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    use crate::host::Host;

    pub(super) const HEADER_SLOTS: usize = 256;
    pub(super) const HEADER_STRIDE: usize = 256;

    pub(super) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1)"
ByteAddressBuffer picture : register(t0);
// Per-panel header in bytes 0..32 of its own ByteAddressBuffer instead of root constants:
// under NVIDIA Reflex, multi-panel draws (F9 + F10 + toast) cross-read root constants (121-cointosser).
ByteAddressBuffer header : register(t1);
static const float PQ_M1 = 0.1593017578125, PQ_M2 = 78.84375;
static const float PQ_C1 = 0.8359375, PQ_C2 = 18.8515625, PQ_C3 = 18.6875;
static const float3x3 BT709_TO_BT2020 = {
    0.6274039, 0.3292830, 0.0433131,
    0.0690973, 0.9195404, 0.0113623,
    0.0163914, 0.0880133, 0.8955953,
};
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
[RootSignature(RS)]
float4 shade(float4 at : SV_Position) : SV_Target {
    uint4 h0 = header.Load4(0);
    uint4 h1 = header.Load4(16);
    uint left = h0.x, top = h0.y, pitch = h0.z, linear_light = h0.w;
    uint wide = h1.x, high = h1.y, pq = h1.z;
    float paper_white = asfloat(h1.w);
    // Kept inside the picture: helper lanes past its edge must not read
    // outside the buffer (a root view has no bounds check).
    uint2 p = uint2(clamp(int2(at.xy) - int2(left, top), int2(0, 0), int2(wide, high) - 1));
    uint word = picture.Load(p.y * pitch + p.x * 4);
    float4 c = float4(word & 255, (word >> 8) & 255, (word >> 16) & 255, word >> 24) / 255.0;
    if (linear_light != 0) {
        float3 lo = c.rgb / 12.92;
        float3 hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        c.rgb = lerp(hi, lo, step(c.rgb, 0.04045));
        if (pq == 0) {
            c.rgb *= paper_white / 80.0;
        }
    }
    if (pq != 0) {
        c.rgb = mul(BT709_TO_BT2020, pow(c.rgb, 2.2)) * (paper_white / 10000.0);
        float3 q = pow(saturate(c.rgb), PQ_M1);
        c.rgb = pow((PQ_C1 + PQ_C2 * q) / (1 + PQ_C3 * q), PQ_M2);
    }
    return c;
}
"#;

    #[inline]
    pub(super) fn pack_panel_header(
        at: (u32, u32),
        pitch: u32,
        linear: u32,
        size: (u32, u32),
        pq: u32,
        paper_white: f32,
    ) -> [u32; 8] {
        [at.0, at.1, pitch, linear, size.0.max(1), size.1.max(1), pq, paper_white.to_bits()]
    }

    #[inline]
    pub(super) fn header_slot_offset(ticket: usize) -> usize {
        (ticket % HEADER_SLOTS) * HEADER_STRIDE
    }

    struct HeaderRing {
        _buffer: ID3D12Resource,
        gpu_va: u64,
        data: *mut u8,
        next: AtomicUsize,
    }
    // SAFETY: UPLOAD buffer is persistently mapped in GENERIC_READ; each draw claims a
    // distinct 256-byte-aligned slot atomically before writing bytes 0..32.
    unsafe impl Send for HeaderRing {}
    // SAFETY: as above.
    unsafe impl Sync for HeaderRing {}

    struct Pass {
        root: ID3D12RootSignature,
        vs: Vec<u8>,
        ps: Vec<u8>,
        headers: HeaderRing,
        /// Lock-free probed/ready bitmask across the 4 supported swapchain formats
        /// (`bits 0..4 = probed`, `bits 4..8 = ready`).
        ready_mask: AtomicU8,
        made: Mutex<Vec<(i32, Option<ID3D12PipelineState>)>>,
    }
    // SAFETY: D3D12 objects are free-threaded.
    unsafe impl Send for Pass {}
    // SAFETY: as above.
    unsafe impl Sync for Pass {}

    fn pass(host: &Host) -> Option<&'static Pass> {
        static PASS: OnceLock<Option<Pass>> = OnceLock::new();
        PASS.get_or_init(|| {
            let made = || -> windows::core::Result<Pass> {
                let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
                let ps = crate::host::compile(SOURCE, s!("shade"), s!("ps_5_1"))?;
                // SAFETY: the root signature is inside the pixel shader.
                let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &ps[..])? };
                let bytes = (HEADER_SLOTS * HEADER_STRIDE) as u64;
                let (buffer, data) = host
                    .upload_buffer(crate::hostmem::Pool::Upload, bytes)
                    .ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_OUTOFMEMORY))?;
                // SAFETY: live committed upload buffer.
                let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
                let headers = HeaderRing {
                    _buffer: buffer,
                    gpu_va,
                    data,
                    next: AtomicUsize::new(0),
                };
                Ok(Pass { root, vs, ps, headers, ready_mask: AtomicU8::new(0), made: Mutex::default() })
            };
            made().inspect_err(|e| tracing::warn!(error = %e, "overlay: no blend pass, the menu is drawn solid")).ok()
        })
        .as_ref()
    }

    fn pipeline(host: &Host, pass: &Pass, format: DXGI_FORMAT) -> Option<ID3D12PipelineState> {
        let mut made = pass.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, p)) = made.iter().find(|m| m.0 == format.0) {
            return p.clone();
        }
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: true.into(),
            SrcBlend: D3D12_BLEND_SRC_ALPHA,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ZERO,
            DestBlendAlpha: D3D12_BLEND_ONE,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            RenderTargetWriteMask: 0x7,
            ..Default::default()
        };
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = format;
        // SAFETY: the description points at live data and never releases its pointer.
        let p = unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&pass.root),
                VS: code(&pass.vs[..]),
                PS: code(&pass.ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc)
        }
        .inspect_err(|e| tracing::warn!(error = %e, format = format.0, "overlay: no blend pipeline for this format"))
        .ok();
        made.push((format.0, p.clone()));
        p
    }

    #[inline]
    pub(super) fn format_bit(format: DXGI_FORMAT) -> Option<u8> {
        match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Some(1 << 0),
            DXGI_FORMAT_B8G8R8A8_UNORM => Some(1 << 1),
            DXGI_FORMAT_R10G10B10A2_UNORM => Some(1 << 2),
            DXGI_FORMAT_R16G16B16A16_FLOAT => Some(1 << 3),
            _ => None,
        }
    }

    fn takes(format: DXGI_FORMAT) -> bool {
        format_bit(format).is_some()
    }

    /// Whether a picture can be blended over a back buffer of `format`.
    /// Lock-free atomic check after first probe.
    pub(super) fn ready(host: &Host, format: DXGI_FORMAT) -> bool {
        let Some(bit) = format_bit(format) else {
            return false;
        };
        let Some(p) = pass(host) else {
            return false;
        };
        let mask = p.ready_mask.load(Ordering::Acquire);
        if (mask & bit) != 0 {
            return (mask & (bit << 4)) != 0;
        }
        let ok = pipeline(host, p, format).is_some();
        let bits = bit | if ok { bit << 4 } else { 0 };
        p.ready_mask.fetch_or(bits, Ordering::Release);
        ok
    }

    /// Records `picture` (RGBA rows `pitch` bytes apart, `size` pixels)
    /// blended over `back` (tracking and leaving its resource state in
    /// `D3D12_RESOURCE_STATE_RENDER_TARGET` to avoid redundant round-trips).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        state: &mut D3D12_RESOURCE_STATES,
        format: DXGI_FORMAT,
        (width, height): (u32, u32),
        picture: &ID3D12Resource,
        pitch: u32,
        at: (u32, u32),
        size: (u32, u32),
    ) -> bool {
        if !takes(format) || at.0 >= width || at.1 >= height {
            return false;
        }
        let Some(pass) = pass(host) else { return false };
        let Some(pipeline) = pipeline(host, pass, format) else { return false };
        let rtv = host.rtv(0, Some(back), None);
        let linear = u32::from(format == DXGI_FORMAT_R16G16B16A16_FLOAT);
        let pq = u32::from(format == DXGI_FORMAT_R10G10B10A2_UNORM && crate::hdr::hdr_pq_active());
        let pw = if crate::hdr::hdr_active() { crate::hdr::paper_white() } else { 80.0 };
        let words = pack_panel_header(at, pitch, linear, size, pq, pw);
        let offset = header_slot_offset(pass.headers.next.fetch_add(1, Ordering::Relaxed));
        let header_va = pass.headers.gpu_va + offset as u64;
        let rect = RECT {
            left: at.0 as i32,
            top: at.1 as i32,
            right: (at.0 + size.0).min(width) as i32,
            bottom: (at.1 + size.1).min(height) as i32,
        };
        // SAFETY: an open list; live resources; the pass (and its HeaderRing) lives as long
        // as the process; `offset + 32 <= HEADER_SLOTS * HEADER_STRIDE`.
        unsafe {
            let dst = pass.headers.data.add(offset).cast::<u32>();
            std::ptr::copy_nonoverlapping(words.as_ptr(), dst, words.len());
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
            if *state != D3D12_RESOURCE_STATE_RENDER_TARGET {
                crate::barriers::record_state_transitions(
                    list,
                    &[(back, *state, D3D12_RESOURCE_STATE_RENDER_TARGET)],
                );
                *state = D3D12_RESOURCE_STATE_RENDER_TARGET;
            }
            list.SetGraphicsRootSignature(&pass.root);
            list.SetPipelineState(&pipeline);
            list.SetGraphicsRootShaderResourceView(0, picture.GetGPUVirtualAddress());
            list.SetGraphicsRootShaderResourceView(1, header_va);
            list.OMSetRenderTargets(1, Some(&rtv), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            }]);
            list.RSSetScissorRects(&[rect]);
            list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
            list.DrawInstanced(3, 1, 0, 0);
        }
        true
    }
}

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::Mutex;

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{Look, PLACES, Panel, Place, SLOTS, Texel, encode_hdr, picture, raster, scale, size, squeeze, squeeze_of};

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    use std::sync::Arc;

    /// Reusable overlay upload buffer with persistent CPU mapping (`larpcity #2268`).
    /// Safe to overwrite only when `Arc::strong_count == 1`.
    struct UploadSlot {
        resource: ID3D12Resource,
        data: *mut u8,
        capacity: u64,
    }
    // SAFETY: D3D12 resources and persistent upload mappings are free-threaded;
    // writes happen exclusively under `DRAWN` lock when `strong_count == 1`.
    unsafe impl Send for UploadSlot {}
    unsafe impl Sync for UploadSlot {}

    /// Reusable device-local buffer for the blended overlay pass (`09-darner ff136862`
    /// + `baf2e0cc`). Safe to overwrite only when `Arc::strong_count == 1`. Always decays
    /// to `D3D12_RESOURCE_STATE_COMMON` after submit. When persistently CPU-mapped
    /// (`GPU_UPLOAD` ReBAR or AMD APU `WB L0`), `data` is non-null and dirty updates
    /// write straight into VRAM with zero `CopyBufferRegion` and zero card barriers.
    pub(super) struct CardSlot {
        resource: ID3D12Resource,
        data: *mut u8,
        capacity: u64,
        /// True for write-combined `GPU_UPLOAD` VRAM mappings (requires `_mm_sfence`).
        is_wc: bool,
    }
    // SAFETY: D3D12 resources and persistent mappings are free-threaded; recycled and
    // written exclusively under `DRAWN` lock when `strong_count == 1`.
    unsafe impl Send for CardSlot {}
    unsafe impl Sync for CardSlot {}

    /// 128-bit content fingerprint `(width, height, [h0, h1])` for dirty-skipping
    /// unchanged painted RGBA panels (`F9` sleek pill / static `F10` painted menu).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct ContentDigest {
        width: u32,
        height: u32,
        lanes: [u64; 2],
    }

    pub(super) fn rgba_digest(width: u32, height: u32, rgba: &[[u8; 4]]) -> ContentDigest {
        // Two independent 64-bit SplitMix/WY-style mixing lanes over u64 pairs of pixels.
        let mut h0: u64 = 0x243F_6A88_85A3_08D3 ^ (u64::from(width) << 32) ^ u64::from(height);
        let mut h1: u64 = 0x1319_8A2E_0370_7344 ^ (rgba.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut iter = rgba.chunks_exact(2);
        for pair in &mut iter {
            let w = u64::from(u32::from_le_bytes(pair[0])) | (u64::from(u32::from_le_bytes(pair[1])) << 32);
            h0 = (h0 ^ w).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(27);
            h1 = (h1.wrapping_add(w ^ 0x94D0_49BB_1331_11EB)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        }
        if let Some(&last) = iter.remainder().first() {
            let w = u64::from(u32::from_le_bytes(last)) ^ 0xFF00_0000_0000_0000;
            h0 = (h0 ^ w).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(27);
            h1 = (h1.wrapping_add(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        }
        h0 ^= h0 >> 30;
        h0 = h0.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h0 ^= h0 >> 27;
        h1 ^= h1 >> 30;
        h1 = h1.wrapping_mul(0x94D0_49BB_1331_11EB);
        h1 ^= h1 >> 31;
        ContentDigest { width, height, lanes: [h0, h1] }
    }

    /// Pure decision helper: whether an already-resident blended [`CardSlot`] can be
    /// reused without re-uploading when `picture` has an identical RGBA content digest.
    #[inline]
    pub(super) fn should_skip_card_upload(
        is_blend: bool,
        has_card: bool,
        prev_digest: Option<ContentDigest>,
        next_digest: ContentDigest,
    ) -> bool {
        is_blend && has_card && prev_digest == Some(next_digest)
    }

    /// Pure barrier-folding plan for non-direct (`DEFAULT` heap) dirty card uploads:
    /// `card` relies on D3D12 buffer Common State Promotion (`COMMON -> COPY_DEST`)
    /// so zero pre-copy barrier is emitted, and post-copy `COPY_DEST -> PSR` folds
    /// with `back: state -> RENDER_TARGET` into a single `ResourceBarrier` call.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub(super) struct PostCopyBarrierPlan {
        pub(super) fold_back_to_rt: bool,
        pub(super) barrier_count: usize,
    }

    #[inline]
    pub(super) fn post_copy_barrier_plan(
        back_state: D3D12_RESOURCE_STATES,
        will_draw_back: bool,
    ) -> PostCopyBarrierPlan {
        let fold_back_to_rt = will_draw_back && back_state != D3D12_RESOURCE_STATE_RENDER_TARGET;
        PostCopyBarrierPlan {
            fold_back_to_rt,
            barrier_count: if fold_back_to_rt { 2 } else { 1 },
        }
    }

    #[derive(Clone)]
    #[allow(dead_code)]
    enum HeldInner {
        Upload(Arc<UploadSlot>),
        Card {
            card: Arc<CardSlot>,
            upload: Option<Arc<UploadSlot>>,
        },
    }

    /// Token returned to callers (`host.rs`, `dlssfg.rs`) so their retire
    /// queues keep buffers alive until the GPU finishes reading them.
    #[derive(Clone)]
    #[allow(dead_code)]
    pub(crate) struct Held(HeldInner);

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, or a device-local [`CardSlot`] for the blend pass.
    /// Idle buffers are recycled once all command lists referencing them have
    /// retired (`Arc::strong_count == 1`).
    struct Drawn {
        output: (u32, u32, i32, (u32, u32)),
        buffer: Option<(Arc<UploadSlot>, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        pool: Vec<Arc<UploadSlot>>,
        card: Option<(Arc<CardSlot>, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        card_pool: Vec<Arc<CardSlot>>,
        card_digest: Option<ContentDigest>,
        number: u64,
        theme_epoch: u64,
        hdr_white_bits: u32,
        /// How far the picture stands in from the output's edges (the
        /// corner's panel).
        inset: u32,
        /// The panel is blended from [`Self::card`], not copied from [`Self::buffer`].
        blend: bool,
    }

    /// Drops idle (`Arc::strong_count == 1`) pooled overlay upload and card slots
    /// under VRAM pressure (`W22C-8`). Uses `try_lock` so present never blocks.
    pub(crate) fn trim_idle_pools() -> usize {
        let mut freed = 0usize;
        for slot in &DRAWN {
            let Ok(mut guard) = slot.try_lock() else {
                continue;
            };
            let Some(d) = guard.as_mut() else {
                continue;
            };
            let before_up = d.pool.len();
            d.pool.retain(|s| Arc::strong_count(s) > 1);
            freed += before_up - d.pool.len();
            let before_card = d.card_pool.len();
            d.card_pool.retain(|s| Arc::strong_count(s) > 1);
            freed += before_card - d.card_pool.len();
        }
        freed
    }

    pub(super) fn pop_reusable_slot<T>(pool: &mut Vec<Arc<T>>, need: u64, capacity_of: impl Fn(&T) -> u64) -> Option<Arc<T>> {
        let max_fit = need.saturating_mul(2).max(64 * 1024);
        let mut picked: Option<Arc<T>> = None;
        let mut i = 0;
        while i < pool.len() {
            if Arc::strong_count(&pool[i]) == 1 {
                let cap = capacity_of(&pool[i]);
                if cap > max_fit || cap < need {
                    pool.swap_remove(i);
                    continue;
                }
                if picked.is_none() {
                    picked = Some(pool.swap_remove(i));
                    continue;
                }
            }
            i += 1;
        }
        picked
    }

    impl Drawn {
        /// Acquires an upload slot of at least `need` bytes, reusing an idle
        /// pooled slot when available; preserves `self.buffer` intact on OOM!
        fn take_slot(&mut self, host: &crate::host::Host, need: u64) -> Option<Arc<UploadSlot>> {
            let max_fit = need.saturating_mul(2).max(64 * 1024);
            // Fast path: reuse current buffer in place if idle and sized within range.
            if let Some((cur, _)) = &self.buffer
                && Arc::strong_count(cur) == 1
                && cur.capacity >= need
                && cur.capacity <= max_fit
            {
                return Some(self.buffer.take().unwrap().0);
            }
            if let Some(slot) = pop_reusable_slot(&mut self.pool, need, |s| s.capacity) {
                if let Some((old, _)) = self.buffer.take() {
                    self.pool.push(old);
                    if self.pool.len() > 4 {
                        self.pool.truncate(4);
                    }
                }
                return Some(slot);
            }
            let (resource, data) = host.upload_buffer(crate::hostmem::Pool::Upload, need)?;
            if let Some((old, _)) = self.buffer.take() {
                self.pool.push(old);
                if self.pool.len() > 4 {
                    self.pool.truncate(4);
                }
            }
            Some(Arc::new(UploadSlot { resource, data, capacity: need }))
        }

        /// Acquires a device-local [`CardSlot`] of at least `need` bytes, reusing
        /// `self.card` in place when `strong_count == 1` or an idle pooled slot;
        /// prefers persistently CPU-mapped VRAM (`WB L0` on UMA / `GPU_UPLOAD` on
        /// ReBAR) so dirty painted overlays skip `CopyBufferRegion` and barriers
        /// completely, falling back cleanly to `DEFAULT` heap on non-ReBAR GPUs.
        /// Preserves `self.card` intact on OOM.
        fn acquire_card_slot(&mut self, host: &crate::host::Host, need: u64) -> Option<Arc<CardSlot>> {
            let max_fit = need.saturating_mul(2).max(64 * 1024);
            if let Some((cur, _)) = &self.card
                && Arc::strong_count(cur) == 1
                && cur.capacity >= need
                && cur.capacity <= max_fit
            {
                return Some(self.card.take().unwrap().0);
            }
            if let Some(slot) = pop_reusable_slot(&mut self.card_pool, need, |s| s.capacity) {
                if let Some((old, _)) = self.card.take() {
                    self.card_pool.push(old);
                    if self.card_pool.len() > 4 {
                        self.card_pool.truncate(4);
                    }
                }
                return Some(slot);
            }
            let (resource, data, is_wc) = if let Some((res, ptr)) = host.uav_buffer_wb_l0(crate::hostmem::Pool::Bind, need) {
                (res, ptr, false)
            } else if let Some((res, ptr)) = host.uav_buffer_direct(crate::hostmem::Pool::Bind, need) {
                (res, ptr, true)
            } else {
                let res = host.uav_buffer(crate::hostmem::Pool::Bind, need)?;
                (res, std::ptr::null_mut(), false)
            };
            if let Some((old, _)) = self.card.take() {
                self.card_pool.push(old);
                if self.card_pool.len() > 4 {
                    self.card_pool.truncate(4);
                }
            }
            Some(Arc::new(CardSlot { resource, data, capacity: need, is_wc }))
        }
    }

    /// Between the corner's panel and the output's edges, before scaling.
    const CORNER_INSET: u32 = 16;

    /// The scale the corner's panel is drawn at: the monitor's scale for
    /// text (its DPI over 96) times how much the picture is stretched into
    /// the window, so that the panel is as large on the screen as the
    /// system's setting asks of text. At 96 DPI it is 3/4: the font's lines
    /// are 18 pixels, a little above the system's own text. In eighths, so
    /// that the panel's edges fall the same from one drawing to the next.
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering as AtomicOrdering};

    /// Corner placement for `Place::Corner` (default top-left: right=false, bottom=false).
    static CORNER_RIGHT: AtomicBool = AtomicBool::new(false);
    static CORNER_BOTTOM: AtomicBool = AtomicBool::new(false);
    /// User scale multiplier in eighths (8 = 1.0x, range 6..=16 = 0.75x..2.0x).
    static CORNER_SCALE_EIGHTHS: AtomicU32 = AtomicU32::new(8);

    pub(super) fn set_corner(right: bool, bottom: bool) {
        CORNER_RIGHT.store(right, AtomicOrdering::Relaxed);
        CORNER_BOTTOM.store(bottom, AtomicOrdering::Relaxed);
    }

    pub(super) fn step_scale(delta: i32) {
        let cur = CORNER_SCALE_EIGHTHS.load(AtomicOrdering::Relaxed) as i32;
        let next = (cur + delta).clamp(6, 16) as u32;
        CORNER_SCALE_EIGHTHS.store(next, AtomicOrdering::Relaxed);
    }

    fn corner_scale(back_height: u32) -> f32 {
        const AT_96_DPI: f32 = 0.75;
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        let user = CORNER_SCALE_EIGHTHS.load(AtomicOrdering::Relaxed) as f32 / 8.0;
        ((dpi as f32 / 96.0 * AT_96_DPI * stretch * user * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 3] = [const { Mutex::new(None) }; 3];

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
            DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Opaque cursor marking the last overlay `Place` already folded into the
    /// present pass so [`record_after`] can draw any subsequent visible panels
    /// strictly in order without exposing `Place`.
    #[derive(Clone, Copy)]
    pub(crate) struct CompositeAfter(Place);

    /// Read-only snapshot of a blended overlay panel prepared for single-pass
    /// compositing in `planes::record_with_overlay`.
    pub(crate) struct CompositePanel {
        pub(crate) buffer: ID3D12Resource,
        pub(crate) at: (u32, u32),
        pub(crate) size: (u32, u32),
        pub(crate) pitch: u32,
        pub(crate) needs_psr_barrier: bool,
        pub(crate) held: Held,
    }

    /// Snapshot returned by [`prepare_composite`] when the primary visible
    /// overlay panel is a blended `CardSlot` that can fold into `planes`.
    pub(crate) struct CompositeSnapshot {
        pub(crate) primary: CompositePanel,
        pub(crate) after: CompositeAfter,
        pub(crate) has_remaining: bool,
    }

    /// Result of inspecting/preparing visible overlay panels for single-pass
    /// present compositing.
    pub(crate) enum CompositePrep {
        /// No overlay panel is visible or fits on screen (skip overlay pass).
        Empty,
        /// First drawable panel is an opaque `CopyTextureRegion` upload (prefers `COPY_DEST`).
        Opaque,
        /// First drawable panel is a blended `CardSlot` ready to fold into `planes`.
        Fold(CompositeSnapshot),
    }

    enum PreparedPlace {
        Blended {
            card: Arc<CardSlot>,
            upload: Option<Arc<UploadSlot>>,
            at: (u32, u32),
            size: (u32, u32),
            pitch: u32,
            needs_psr_barrier: bool,
        },
        Opaque {
            slot: Arc<UploadSlot>,
            footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
            at: (u32, u32),
        },
    }

    fn build_blended(
        d: &Drawn,
        width: u32,
        height: u32,
        place: Place,
        upload: Option<Arc<UploadSlot>>,
        needs_psr_barrier: bool,
    ) -> Option<PreparedPlace> {
        let (card, footprint) = d.card.as_ref()?;
        let f = footprint.Footprint;
        if f.Width == 0 || f.Height == 0 || f.Width > width || f.Height > height {
            return None;
        }
        let at = match place {
            Place::Corner => super::panels::place((f.Width, f.Height), (width, height), (14 * height).div_ceil(941)),
            _ => ((width - f.Width) / 2, (height - f.Height) / 2),
        };
        if at.0 >= width || at.1 >= height {
            return None;
        }
        Some(PreparedPlace::Blended {
            card: Arc::clone(card),
            upload,
            at,
            size: (f.Width, f.Height),
            pitch: f.RowPitch,
            needs_psr_barrier,
        })
    }

    fn build_opaque(d: &Drawn, width: u32, height: u32, place: Place) -> Option<PreparedPlace> {
        let (slot, footprint) = d.buffer.as_ref()?;
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return None;
        }
        let at = match place {
            Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
            Place::Corner => {
                let x = if CORNER_RIGHT.load(AtomicOrdering::Relaxed) {
                    width.saturating_sub(f.Width + inset)
                } else {
                    inset
                };
                let y = if CORNER_BOTTOM.load(AtomicOrdering::Relaxed) {
                    height.saturating_sub(f.Height + inset)
                } else {
                    inset
                };
                (x, y)
            }
            Place::Top => ((width - f.Width) / 2, inset),
            Place::Low => ((width - f.Width) / 2, height.saturating_sub(f.Height + inset)),
        };
        Some(PreparedPlace::Opaque {
            slot: Arc::clone(slot),
            footprint: *footprint,
            at,
        })
    }

    /// UI recomposition draw classification (`02-larpcity #753`):
    /// blended `CardSlot` panels (F10 menu / F9 telemetry pill) always compose
    /// cleanly over `plane 0`, and opaque `UploadSlot` panels (F9 perfmon) compose
    /// cleanly when their format matches `ui_format`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum UiDraw {
        Blend,
        Copy { format: DXGI_FORMAT },
    }

    pub(crate) fn can_record_ui_draws(
        draws: impl IntoIterator<Item = UiDraw>,
        ui_format: DXGI_FORMAT,
    ) -> bool {
        let mut any = false;
        for draw in draws {
            any = true;
            match draw {
                UiDraw::Blend => {}
                UiDraw::Copy { format } if format == ui_format => {}
                UiDraw::Copy { .. } => return false,
            }
        }
        any
    }

    #[cfg(test)]
    pub(crate) fn can_record_into_ui(
        overlay_blocked: bool,
        draws: Option<&[UiDraw]>,
        ui_format: DXGI_FORMAT,
    ) -> bool {
        if overlay_blocked {
            return false;
        }
        match draws {
            None | Some([]) => true,
            Some(items) => can_record_ui_draws(items.iter().copied(), ui_format),
        }
    }

    /// Checks whether all currently visible overlay panels (`Place::Middle`,
    /// `Place::Corner`, `Place::Top`) can be recomposited un-interpolated on top
    /// of Streamline/FG `plane 0` with `ui_format` (`02-larpcity #753`).
    pub(crate) fn ui_recomp_compatible(ui_format: DXGI_FORMAT) -> bool {
        if !super::shown() {
            return true;
        }
        let mut draws = Vec::with_capacity(PLACES.len());
        for &place in &PLACES {
            if !SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            let Some(slot_mutex) = DRAWN.get(place as usize) else {
                // `Place::Low` has no `DRAWN` slot in this table; treat as compatible blend.
                draws.push(UiDraw::Blend);
                continue;
            };
            let guard = slot_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(d) = guard.as_ref() {
                if d.blend {
                    draws.push(UiDraw::Blend);
                } else {
                    draws.push(UiDraw::Copy { format: DXGI_FORMAT(d.output.2) });
                }
            } else {
                // Not yet rasterized: conservatively compatible until first upload picks format.
                draws.push(UiDraw::Blend);
            }
        }
        draws.is_empty() || can_record_ui_draws(draws, ui_format)
    }

    /// Prepares the first drawable overlay panel for single-pass compositing in
    /// `planes::record_with_overlay` without touching the back buffer. Returns
    /// [`CompositePrep::Empty`] when nothing fits/needs drawing,
    /// [`CompositePrep::Opaque`] when the first panel uses `CopyTextureRegion`
    /// (preserving the `COPY_DEST` fast path), or [`CompositePrep::Fold`] with
    /// the blended `CardSlot` snapshot ready to composite alongside the scene.
    pub(crate) fn prepare_composite(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> CompositePrep {
        super::panels_ahead::note_output(width, height);
        if !super::shown() {
            return CompositePrep::Empty;
        }
        let Some(texel) = texel(format) else {
            return CompositePrep::Empty;
        };
        // Caller (`Host::present`) already verified `planes::overlay_composite_ready(host, format)`;
        // do not eagerly compile or lock `overlay::blend` here since `planes::record_with_overlay`
        // renders with its own `SceneWithOverlay` PSO.
        for (idx, &place) in PLACES.iter().enumerate() {
            if !SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            match prepare_place(host, list, None, format, texel, width, height, place, true) {
                None => continue,
                Some(PreparedPlace::Opaque { .. }) => return CompositePrep::Opaque,
                Some(PreparedPlace::Blended {
                    card,
                    upload,
                    at,
                    size,
                    pitch,
                    needs_psr_barrier,
                }) => {
                    let has_remaining = PLACES[idx + 1..]
                        .iter()
                        .any(|&p| SLOTS[p as usize].shown.load(std::sync::atomic::Ordering::Acquire));
                    let buffer = card.resource.clone();
                    let held = Held(HeldInner::Card { card, upload });
                    return CompositePrep::Fold(CompositeSnapshot {
                        primary: CompositePanel {
                            buffer,
                            at,
                            size,
                            pitch,
                            needs_psr_barrier,
                            held,
                        },
                        after: CompositeAfter(place),
                        has_remaining,
                    });
                }
            }
        }
        CompositePrep::Empty
    }

    /// Records any visible overlay panels strictly after `after` in `PLACES`
    /// order (used when multiple panels are visible simultaneously and the first
    /// blended panel was already folded into `planes::record_with_overlay`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_after(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        state: &mut D3D12_RESOURCE_STATES,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
        after: CompositeAfter,
    ) -> Option<Vec<Held>> {
        super::panels_ahead::note_output(width, height);
        if !super::shown() {
            return None;
        }
        let texel = texel(format)?;
        let buffers: Vec<Held> = PLACES
            .iter()
            .skip_while(|&&p| p != after.0)
            .skip(1)
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, state, format, texel, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    /// Records into `list` the panels shown onto `back` (tracking its current
    /// resource state via `state` so blended panels transition directly to
    /// `RENDER_TARGET` without redundant `COPY_DEST` round-trips), drawing a
    /// panel first if it changed. Returns the buffers read from, which the
    /// caller keeps until the list has run; `None` if nothing was recorded.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        state: &mut D3D12_RESOURCE_STATES,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) -> Option<Vec<Held>> {
        super::panels_ahead::note_output(width, height);
        if !super::shown() {
            return None;
        }
        let texel = texel(format)?;
        let buffers: Vec<Held> = PLACES
            .iter()
            .filter(|&&place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire))
            .filter_map(|&place| record_one(host, list, back, state, format, texel, width, height, place))
            .collect();
        (!buffers.is_empty()).then_some(buffers)
    }

    /// Updates `DRAWN[place]` if dirty (rasterizing and uploading into its
    /// `CardSlot` or `UploadSlot`) and returns the ready-to-draw placement.
    /// When `back_state` is `None` (called from [`prepare_composite`]), any
    /// non-ReBAR dirty `CardSlot` copy leaves `needs_psr_barrier = true` so
    /// `planes::record_with_overlay` can fold `card: COPY_DEST -> PSR` with
    /// `back: PRESENT -> RENDER_TARGET` in one `ResourceBarrier` call.
    #[allow(clippy::too_many_arguments)]
    fn prepare_place(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back_state: Option<(&ID3D12Resource, &mut D3D12_RESOURCE_STATES)>,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
        force_blend: bool,
    ) -> Option<PreparedPlace> {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let sq = squeeze_of(width, height);
        let scale_tag = if place == Place::Corner {
            CORNER_SCALE_EIGHTHS.load(AtomicOrdering::Relaxed)
        } else {
            8
        };
        let output = (width, height, format.0, (sq.0, sq.1 ^ (scale_tag << 16)));
        if drawn.as_ref().is_some_and(|d| d.output != output) {
            *drawn = None;
        }
        let d = drawn.get_or_insert_with(|| Drawn {
            output,
            buffer: None,
            pool: Vec::new(),
            card: None,
            card_pool: Vec::new(),
            card_digest: None,
            number: 0,
            theme_epoch: u64::MAX,
            hdr_white_bits: 0,
            inset: 0,
            blend: false,
        });
        let hdr_white = match texel {
            Texel::Rgb10a2 if crate::hdr::hdr_pq_active() => Some(crate::hdr::paper_white()),
            Texel::Rgba16f if crate::hdr::hdr_active() || crate::hdr::hdr_scrgb_active() => Some(crate::hdr::paper_white()),
            _ => None,
        };
        let white_bits = hdr_white.map_or(0, f32::to_bits);
        let cur_theme_epoch = super::THEME_EPOCH.load(AtomicOrdering::Acquire);
        if d.theme_epoch != cur_theme_epoch || (!d.blend && d.hdr_white_bits != white_bits) {
            d.number = 0;
            d.theme_epoch = cur_theme_epoch;
        }
        let (fx, fy) = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
        let draw = |panel: &Panel| {
            let (picture, inset) = match place {
                Place::Middle => {
                    let s = scale(panel, width, height);
                    (s > 0).then_some(())?;
                    (raster(panel, Look::menu(s)), 0)
                }
                Place::Corner | Place::Top | Place::Low => {
                    let mut sc = corner_scale(height);
                    let mut look = Look::corner(sc);
                    let (w, h) = size(panel, &look);
                    // Height/width clamping (`09-darner`): shrink cleanly to fit the output
                    // instead of returning `None` and vanishing on tall Full panels or narrow windows.
                    let need_w = w + 2 * CORNER_INSET;
                    let need_h = h + 2 * CORNER_INSET;
                    if look.px(need_w) > width || look.px(need_h) > height {
                        let fit_w = width as f32 / need_w.max(1) as f32;
                        let fit_h = height as f32 / need_h.max(1) as f32;
                        sc = sc.min(fit_w).min(fit_h).max(0.25);
                        look = Look::corner(sc);
                    }
                    (look.px(need_w) <= width && look.px(need_h) <= height).then_some(())?;
                    (raster(panel, look), look.px(CORNER_INSET))
                }
            };
            Some((squeeze(picture, fx, fy), inset))
        };
        if let Some((number, picture, inset)) = picture(place, d.number, (width, height), (fx, fy), false, draw) {
            if let Some(rgba) = picture.rgba.as_ref().filter(|_| force_blend || super::blend::ready(host, format)) {
                let digest = rgba_digest(picture.width, picture.height, rgba);
                if should_skip_card_upload(d.blend, d.card.is_some(), d.card_digest, digest) {
                    d.number = number;
                    d.hdr_white_bits = white_bits;
                    return build_blended(d, width, height, place, None, false);
                }
                let pitch = u64::from(picture.width) * 4;
                let need = pitch * u64::from(picture.height);
                // Acquire device-local `CardSlot` first (prefers persistently CPU-mapped
                // `WB L0` / ReBAR `GPU_UPLOAD` VRAM so dirty updates emit 0 `CopyBufferRegion`
                // and 0 card barriers). Only acquire an `UploadSlot` on non-ReBAR `DEFAULT` fallback.
                let Some(card_slot) = d.acquire_card_slot(host, need) else {
                    return if d.blend {
                        build_blended(d, width, height, place, None, false)
                    } else {
                        build_opaque(d, width, height, place)
                    };
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: picture.width,
                        Height: picture.height,
                        Depth: 1,
                        RowPitch: pitch as u32,
                    },
                };
                let mut needs_psr_barrier = false;
                let keep_upload = if !card_slot.data.is_null() {
                    // Direct persistently mapped VRAM (`GPU_UPLOAD` / `WB L0`): exclusively owned
                    // (`strong_count == 1`), `capacity >= need`, zero `CopyBufferRegion` or barriers.
                    // SAFETY: `card_slot.data` is valid for `card_slot.capacity >= need == rgba.len() * 4` bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), card_slot.data, rgba.len() * 4);
                    }
                    #[cfg(target_arch = "x86_64")]
                    if card_slot.is_wc {
                        // SAFETY: architectural WC store fence so writes reach PCIe/VRAM before submit.
                        unsafe {
                            std::arch::x86_64::_mm_sfence();
                        }
                    }
                    None
                } else {
                    let Some(upload_slot) = d.take_slot(host, need) else {
                        d.card_pool.push(card_slot);
                        if d.card_pool.len() > 4 {
                            d.card_pool.truncate(4);
                        }
                        return if d.blend {
                            build_blended(d, width, height, place, None, false)
                        } else {
                            build_opaque(d, width, height, place)
                        };
                    };
                    // SAFETY: `upload_slot` is exclusively owned (`strong_count == 1`) with `capacity >= need`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), upload_slot.data, rgba.len() * 4);
                    }
                    // D3D12 buffers start in `COMMON` (and decay to `COMMON` after submit), so
                    // Common State Promotion implicitly promotes `card_slot` to `COPY_DEST` on
                    // `CopyBufferRegion` with zero pre-copy barrier. Fold the post-copy
                    // `COPY_DEST -> PIXEL_SHADER_RESOURCE` transition with `back -> RENDER_TARGET`
                    // into ONE single `ResourceBarrier` call whenever the panel will draw.
                    let will_draw_back =
                        picture.width > 0 && picture.height > 0 && picture.width <= width && picture.height <= height;
                    // SAFETY: open command list; `card_slot` (`DEFAULT`, `COMMON`) and `upload_slot`
                    // (`UPLOAD`) are both >= `need` bytes and retained via `Held` until completion.
                    unsafe {
                        list.CopyBufferRegion(&card_slot.resource, 0, &upload_slot.resource, 0, need);
                        if let Some((back, state)) = back_state {
                            let plan = post_copy_barrier_plan(*state, will_draw_back);
                            // V7-E2: fuse buffer + swapchain `back` Enhanced Barriers into one call.
                            if plan.fold_back_to_rt {
                                crate::barriers::record_buffer_and_state_transition(
                                    list,
                                    &card_slot.resource,
                                    crate::barriers::SYNC_COPY,
                                    crate::barriers::SYNC_PIXEL_SHADING,
                                    crate::barriers::ACCESS_COPY_DEST,
                                    crate::barriers::ACCESS_SHADER_RESOURCE,
                                    back,
                                    *state,
                                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                                );
                                *state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                            } else {
                                crate::barriers::transition_buffer_enhanced(
                                    list,
                                    &card_slot.resource,
                                    crate::barriers::SYNC_COPY,
                                    crate::barriers::SYNC_PIXEL_SHADING,
                                    crate::barriers::ACCESS_COPY_DEST,
                                    crate::barriers::ACCESS_SHADER_RESOURCE,
                                );
                            }
                        } else if will_draw_back {
                            needs_psr_barrier = true;
                        } else {
                            crate::barriers::transition_buffer_enhanced(
                                list,
                                &card_slot.resource,
                                crate::barriers::SYNC_COPY,
                                crate::barriers::SYNC_PIXEL_SHADING,
                                crate::barriers::ACCESS_COPY_DEST,
                                crate::barriers::ACCESS_SHADER_RESOURCE,
                            );
                        }
                    }
                    // Return upload slot to `pool` now; the `Held` clone below keeps it alive for this
                    // copy frame only, so unchanged frames leave `strong_count == 1` for immediate reuse.
                    let keep = Arc::clone(&upload_slot);
                    d.pool.push(upload_slot);
                    if d.pool.len() > 4 {
                        d.pool.truncate(4);
                    }
                    Some(keep)
                };
                d.card = Some((card_slot, footprint));
                d.card_digest = Some(digest);
                d.number = number;
                d.hdr_white_bits = white_bits;
                d.inset = 0;
                d.blend = true;
                return build_blended(d, width, height, place, keep_upload, needs_psr_barrier);
            }
            let pitch = (picture.width as u64 * texel.bytes() as u64)
                .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            let need = pitch * u64::from(picture.height);
            let Some(slot) = d.take_slot(host, need) else {
                return if d.blend {
                    build_blended(d, width, height, place, None, false)
                } else {
                    build_opaque(d, width, height, place)
                };
            };
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            // SAFETY: `slot` is exclusively owned (`strong_count == 1`) with `capacity >= need`.
            unsafe { encode_hdr(&picture, texel, slot.data, pitch as usize, hdr_white) };
            if let Some((old_card, _)) = d.card.take() {
                d.card_pool.push(old_card);
                if d.card_pool.len() > 4 {
                    d.card_pool.truncate(4);
                }
            }
            d.card_digest = None;
            d.buffer = Some((slot, footprint));
            d.number = number;
            d.hdr_white_bits = white_bits;
            d.inset = inset;
            d.blend = false;
        }
        if d.blend {
            build_blended(d, width, height, place, None, false)
        } else {
            build_opaque(d, width, height, place)
        }
    }

    /// [`record`] for the panel at `place`.
    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        state: &mut D3D12_RESOURCE_STATES,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) -> Option<Held> {
        match prepare_place(host, list, Some((back, state)), format, texel, width, height, place, false)? {
            PreparedPlace::Blended { card, upload, at, size, pitch, .. } => {
                super::blend::draw(host, list, back, state, format, (width, height), &card.resource, pitch, at, size)
                    .then(|| Held(HeldInner::Card { card, upload }))
            }
            PreparedPlace::Opaque { slot, footprint, at } => {
                copied_prepared(list, back, state, &slot, footprint, at)
            }
        }
    }

    fn copied_prepared(
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        state: &mut D3D12_RESOURCE_STATES,
        slot: &Arc<UploadSlot>,
        footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        (x, y): (u32, u32),
    ) -> Option<Held> {
        let buffer = &slot.resource;
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is transitioned to copy destination
        // if needed and holds the footprint at (x, y); the caller keeps the buffer
        // until the list has run.
        unsafe {
            if *state != D3D12_RESOURCE_STATE_COPY_DEST {
                crate::barriers::record_state_transitions(
                    list,
                    &[(back, *state, D3D12_RESOURCE_STATE_COPY_DEST)],
                );
                *state = D3D12_RESOURCE_STATE_COPY_DEST;
            }
            list.CopyTextureRegion(&to, x, y, 0, &from, None);
        }
        Some(Held(HeldInner::Upload(Arc::clone(slot))))
    }
}

#[cfg(test)]
mod palette_and_slider_tests {
    use super::*;

    #[test]
    fn overlay_palette_parses_presets_aliases_overrides_and_fallbacks() {
        assert_eq!(OverlayPalette::parse(""), OverlayPalette::BUTTERCREAM);
        assert_eq!(OverlayPalette::parse("unknown_theme"), OverlayPalette::BUTTERCREAM);
        assert_eq!(OverlayPalette::parse("buttercream"), OverlayPalette::BUTTERCREAM);
        assert_eq!(OverlayPalette::parse("buttercream_bright"), OverlayPalette::BUTTERCREAM_BRIGHT);
        assert_eq!(OverlayPalette::parse("bright"), OverlayPalette::BUTTERCREAM_BRIGHT);
        assert_eq!(OverlayPalette::parse("buttercream_dark"), OverlayPalette::BUTTERCREAM_DARK);
        assert_eq!(OverlayPalette::parse("tokyo_hc"), OverlayPalette::TOKYO_HC);
        assert_eq!(OverlayPalette::parse("tokyo"), OverlayPalette::TOKYO_HC);
        assert_eq!(OverlayPalette::parse("vice_city"), OverlayPalette::VICE_CITY);
        assert_eq!(OverlayPalette::parse("matrix"), OverlayPalette::MATRIX);
        assert_eq!(OverlayPalette::parse("VELVET"), OverlayPalette::VELVET);
        assert_eq!(OverlayPalette::parse("midnight"), OverlayPalette::MIDNIGHT);
        assert_eq!(OverlayPalette::parse("obsidian"), OverlayPalette::OBSIDIAN);
        assert_eq!(OverlayPalette::parse("frosting"), OverlayPalette::FROSTING);

        // Legacy VODKA aliases still work cleanly.
        assert_eq!(OverlayPalette::parse("ember"), OverlayPalette::EMBER);
        assert_eq!(OverlayPalette::parse("paper"), OverlayPalette::PAPER);
        assert_eq!(OverlayPalette::parse("zinc"), OverlayPalette::ZINC);
        assert_eq!(OverlayPalette::parse("chalk"), OverlayPalette::CHALK);
        assert_eq!(OverlayPalette::parse("ink"), OverlayPalette::INK);

        // Semicolon-separated overrides apply cleanly on top of a preset.
        let custom = OverlayPalette::parse("midnight;accent=#ffaa44;accent-2=#112233;bg=#010203;bad=#zzzzzz");
        assert_eq!(custom.bg, [0x01, 0x02, 0x03]);
        assert_eq!(custom.accent, [0xFF, 0xAA, 0x44]);
        assert_eq!(custom.accent_2, [0x11, 0x22, 0x33]);
        assert_eq!(custom.fg, OverlayPalette::MIDNIGHT.fg);
    }

    #[test]
    fn slider_band_rasters_and_hit_tests_accurately() {
        let panel = Panel {
            columns: 76,
            rows: vec![
                Row { band: Band::Title, spans: vec![Span { column: 1, text: "ButterCream Settings".into(), tone: Tone::Heading }] },
                Row {
                    band: Band::Slider { selected: true, editing: false, start: 34, end: 57, mark: u16::MAX / 2 },
                    spans: vec![Span { column: 2, text: "FOV".into(), tone: Tone::Heading }],
                },
                Row { band: Band::Editing, spans: vec![Span { column: 2, text: "Rebind".into(), tone: Tone::Heading }] },
            ],
        };
        let pic = raster(&panel, Look::menu(1));
        let p = palette();
        // Top 2px gradient stripe starts at accent and ends at accent_2 inside the 1px border.
        assert_eq!(pic.pixels[pic.width as usize + 1], p.accent);
        assert_eq!(pic.pixels[pic.width as usize + (pic.width as usize - 2)], p.accent_2);

        // Hit-testing on the slider row returns slider index 0 and matching column; off-row returns None unless dragging.
        let (w, h) = size(&panel, &Look::menu(1));
        let (out_w, out_h) = (1920u32, 1080u32);
        let panel_x0 = (out_w - w) as f32 / 2.0;
        let panel_y0 = (out_h - h) as f32 / 2.0;
        let slider_y_px = panel_y0 + (1 + TITLE_H + ROW_H / 2) as f32;
        let col34_px = panel_x0 + (MARGIN + 34 * CELL_W) as f32;
        let hit = slider_column(&panel, (out_w, out_h), [col34_px / out_w as f32, slider_y_px / out_h as f32], false);
        assert!(hit.is_some());
        let (idx, col) = hit.unwrap();
        assert_eq!(idx, 0);
        assert!((col - 34.0).abs() < 0.25, "expected ~34.0, got {col}");

        // Outside the slider row returns None when not dragging, Some when dragging.
        let off_y = (panel_y0 + 4.0) / out_h as f32;
        assert!(slider_column(&panel, (out_w, out_h), [col34_px / out_w as f32, off_y], false).is_none());
        assert!(slider_column(&panel, (out_w, out_h), [col34_px / out_w as f32, off_y], true).is_some());
    }

    #[test]
    #[ignore = "writes preview PPM; run with LARP_BRAND_SHOT_DIR"]
    fn brand_classic_shot() {
        let Some(dir) = std::env::var_os("LARP_BRAND_SHOT_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        set_theme("buttercream");
        let panel = Panel {
            columns: 76,
            rows: vec![
                Row {
                    band: Band::Title,
                    spans: vec![
                        Span { column: 1, text: "ButterCream Settings".into(), tone: Tone::Heading },
                        Span { column: 30, text: "[Picture]".into(), tone: Tone::Value },
                        Span { column: 41, text: "Untested".into(), tone: Tone::Dim },
                        Span { column: 51, text: "Controls".into(), tone: Tone::Dim },
                        Span { column: 61, text: "Gamepad".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Selected,
                    spans: vec![
                        Span { column: 2, text: "Resolution".into(), tone: Tone::Heading },
                        Span { column: 34, text: "< 2560x1440 >".into(), tone: Tone::Value },
                        Span { column: 60, text: "next start".into(), tone: Tone::Later },
                    ],
                },
                Row {
                    band: Band::Slider { selected: true, editing: false, start: 34, end: 57, mark: 42000 },
                    spans: vec![
                        Span { column: 2, text: "FOV (On Foot)".into(), tone: Tone::Heading },
                        Span { column: 59, text: "+12 deg".into(), tone: Tone::Value },
                        Span { column: 68, text: "[Reset]".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Slider { selected: false, editing: false, start: 34, end: 57, mark: 24000 },
                    spans: vec![
                        Span { column: 2, text: "Exposure".into(), tone: Tone::Text },
                        Span { column: 59, text: "+0.20".into(), tone: Tone::Value },
                        Span { column: 68, text: "[Reset]".into(), tone: Tone::Dim },
                    ],
                },
                Row {
                    band: Band::Editing,
                    spans: vec![
                        Span { column: 2, text: "Sprint / Run".into(), tone: Tone::Heading },
                        Span { column: 34, text: "Press a key...".into(), tone: Tone::Later },
                        Span { column: 60, text: "now".into(), tone: Tone::Now },
                    ],
                },
                Row { band: Band::Rule, spans: vec![] },
                Row {
                    band: Band::Plain,
                    spans: vec![
                        Span { column: 2, text: "Drag sliders with mouse or Left/Right. Press M for Painted F10.".into(), tone: Tone::Dim },
                    ],
                },
            ],
        };
        let pic = raster(&panel, Look::menu(1));
        let mut ppm = format!("P6\n{} {}\n255\n", pic.width, pic.height).into_bytes();
        for p in &pic.pixels {
            ppm.extend_from_slice(p);
        }
        std::fs::write(dir.join("05-f10-classic-buttercream.ppm"), ppm).unwrap();
    }

    #[test]
    fn hdr_pq_cache_scrgb_scale_and_alpha_only_encode() {
        let mut cache = PqColors::new();
        let mut calls = 0usize;
        let w1 = cache.get_or_insert([244, 201, 122], || {
            calls += 1;
            pq_word([244, 201, 122], 203.0)
        });
        let w2 = cache.get_or_insert([244, 201, 122], || {
            calls += 1;
            0
        });
        assert_eq!(w1, w2);
        assert_eq!(calls, 1, "PqColors must cache repeated RGB keys");
        assert_eq!(w1 >> 30, 3, "PQ word must carry opaque 2-bit alpha");
        // White at 203 nits must be strictly below full 10,000-nit PQ code 1023.
        let pq_white = pq_word([255, 255, 255], 203.0);
        assert!((pq_white & 0x3FF) > 500 && (pq_white & 0x3FF) < 700, "got {}", pq_white & 0x3FF);
        assert_eq!(pq_word([0, 0, 0], 203.0) & 0x3FFF_FFFF, 0);

        let sc = scrgb_channels(Some(240.0)); // 3.0 linear at 255
        assert_eq!(sc[0], 0);
        assert_eq!(sc[255], half(3.0));
        assert_eq!(half(100_000.0), 0x7BFF);

        let pic = Picture {
            width: 2,
            height: 1,
            pixels: Vec::new(),
            rgba: Some(vec![[10, 20, 30, 128], [255, 255, 255, 255]]),
        };
        let mut out_rgba = [0u8; 8];
        // SAFETY: `out_rgba` fits 2 RGBA8 pixels.
        unsafe { encode(&pic, Texel::Rgba8, out_rgba.as_mut_ptr(), 8) };
        assert_eq!(out_rgba, [10, 20, 30, 255, 255, 255, 255, 255]);

        let mut out_pq = [0u32; 2];
        // SAFETY: `out_pq` fits 2 R10G10B10A2 words.
        unsafe { encode_hdr(&pic, Texel::Rgb10a2, out_pq.as_mut_ptr().cast(), 8, Some(203.0)) };
        assert_eq!(out_pq[0], pq_word([10, 20, 30], 203.0));
        assert_eq!(out_pq[1], pq_white);

        let squeezed = squeeze(
            Picture { width: 4, height: 4, pixels: Vec::new(), rgba: Some(vec![[255; 4]; 16]) },
            0.5,
            0.5,
        );
        assert_eq!((squeezed.width, squeezed.height), (2, 2));
        assert!(squeezed.pixels.is_empty());
        assert_eq!(squeezed.rgba.as_ref().map(Vec::len), Some(4));

        // Arc::strong_count == 1 reuse guard for pooled upload/card slots.
        let busy = std::sync::Arc::new(1024u64);
        let in_flight = std::sync::Arc::clone(&busy);
        let idle = std::sync::Arc::new(2048u64);
        let mut pool = vec![busy, idle];
        let picked = copy::pop_reusable_slot(&mut pool, 1024, |c| *c).expect("idle slot");
        assert_eq!(*picked, 2048);
        assert_eq!(pool.len(), 1, "busy slot stays untouched in pool");
        drop(in_flight);
        let picked2 = copy::pop_reusable_slot(&mut pool, 1024, |c| *c).expect("now-idle slot");
        assert_eq!(*picked2, 1024);
    }

    #[test]
    fn dirty_skip_dedup_and_batched_barrier_plan() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET,
        };

        // 1. RGBA content digest detects single-bit / dimension changes and skips identical frames.
        let px_a = vec![[0xF4, 0xC9, 0x7A, 255], [0xF0, 0x6E, 0x9C, 200], [0x12, 0x0E, 0x0C, 180]];
        let mut px_b = px_a.clone();
        px_b[2][0] ^= 1;
        let da = copy::rgba_digest(3, 1, &px_a);
        let da2 = copy::rgba_digest(3, 1, &px_a);
        let db = copy::rgba_digest(3, 1, &px_b);
        let d_dim = copy::rgba_digest(1, 3, &px_a);
        assert_eq!(da, da2);
        assert_ne!(da, db);
        assert_ne!(da, d_dim);
        assert!(copy::should_skip_card_upload(true, true, Some(da), da2));
        assert!(!copy::should_skip_card_upload(true, true, Some(da), db));
        assert!(!copy::should_skip_card_upload(true, false, Some(da), da2));
        assert!(!copy::should_skip_card_upload(false, true, Some(da), da2));
        assert!(!copy::should_skip_card_upload(true, true, None, da2));

        // 2. Non-ReBAR post-copy barrier folding merges card + back into one Barrier call when back != RT.
        let folded = copy::post_copy_barrier_plan(D3D12_RESOURCE_STATE_COPY_DEST, true);
        assert!(folded.fold_back_to_rt);
        assert_eq!(folded.barrier_count, 2);
        let already_rt = copy::post_copy_barrier_plan(D3D12_RESOURCE_STATE_RENDER_TARGET, true);
        assert!(!already_rt.fold_back_to_rt);
        assert_eq!(already_rt.barrier_count, 1);
        let no_draw = copy::post_copy_barrier_plan(D3D12_RESOURCE_STATE_COPY_DEST, false);
        assert!(!no_draw.fold_back_to_rt);
        assert_eq!(no_draw.barrier_count, 1);

        // 3. Classic `put_dedup` skips bumping sequence number when visible content is unchanged,
        //    re-publishes when re-shown after hide, and `show_at_top_numbered` stays strictly unique.
        hide();
        hide_corner();
        hide_top();
        assert!(!shown(), "hidden overlay must report shown() == false");

        let mk_panel = |txt: &str| Panel {
            columns: 24,
            rows: vec![Row {
                band: Band::Plain,
                spans: vec![Span { column: 0, text: txt.to_owned(), tone: Tone::Value }],
            }],
        };
        let n1 = put_dedup(Place::Corner, mk_panel("60 fps"));
        assert!(shown());
        let n2 = put_dedup(Place::Corner, mk_panel("60 fps"));
        assert_eq!(n1, n2, "identical visible panel must skip sequence bump");
        let n3 = put_dedup(Place::Corner, mk_panel("61 fps"));
        assert!(n3 > n2, "changed panel must bump sequence");
        hide_corner();
        assert!(!shown());
        let n4 = put_dedup(Place::Corner, mk_panel("61 fps"));
        assert!(n4 > n3, "re-showing after hide must bump sequence");
        hide_corner();

        let t1 = show_at_top_numbered(mk_panel("toast"));
        let t2 = show_at_top_numbered(mk_panel("toast"));
        assert!(t2 > t1, "toast sequence numbers must remain strictly unique");
        hide_top_if(t1);
        assert!(shown(), "stale toast hide must not dismiss newer toast");
        hide_top_if(t2);
        assert!(!shown(), "matching toast hide must clear shown()");

        // 4. Lock-free `blend::format_bit` covers the 4 swapchain formats uniquely.
        use windows::Win32::Graphics::Dxgi::Common::*;
        let mut seen_bits = 0u8;
        for fmt in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ] {
            let bit = blend::format_bit(fmt).expect("supported blend format");
            assert_eq!(bit.count_ones(), 1);
            assert!(bit < 0x10);
            assert_eq!(seen_bits & bit, 0);
            seen_bits |= bit;
        }
        assert_eq!(seen_bits, 0x0F);
        assert_eq!(blend::format_bit(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB), None);
    }

    #[test]
    fn compile_banner_gate_suppresses_brief_midplay_flashes_and_flags_big_loads() {
        let mk_progress = |made: u64, of: u64| Panel {
            columns: 44,
            rows: vec![Row {
                band: Band::Title,
                spans: vec![
                    Span { column: 0, text: "Compiling background pipelines".into(), tone: Tone::Heading },
                    Span { column: 20, text: format!("{made} of {of} shaders (50%)"), tone: Tone::Value },
                ],
            }],
        };
        assert_eq!(parse_compile_batch_total(&mk_progress(12, 48)), Some(48));
        assert_eq!(parse_compile_batch_total(&mk_progress(1234, 80500)), Some(80500));

        let mut gate = CompileBannerGate::new();
        let t0 = std::time::Instant::now();
        // Startup frame (< 120): always shows and marks loading.
        assert_eq!(gate.evaluate(t0, 10, Some(25), 2000), (true, true));
        gate.reset();
        // Mid-play small batch (< 2000): suppressed before 750 ms debounce, shown after 750 ms (not big load).
        assert_eq!(gate.evaluate(t0, 500, Some(25), 2000), (false, false));
        assert_eq!(
            gate.evaluate(t0 + std::time::Duration::from_millis(500), 500, Some(25), 2000),
            (false, false)
        );
        assert_eq!(
            gate.evaluate(t0 + std::time::Duration::from_millis(750), 500, Some(25), 2000),
            (true, false)
        );
        gate.reset();
        // Mid-play big load (>= 2000): shows immediately and marks loading.
        assert_eq!(gate.evaluate(t0, 500, Some(2500), 2000), (true, true));
    }

    #[test]
    fn blend_shader_uses_per_panel_header_srv_and_compiles() {
        assert!(!blend::SOURCE.contains("RootConstants"), "overlay blend must not use root constants under Reflex");
        assert!(blend::SOURCE.contains("SRV(t0), SRV(t1)"));
        assert!(blend::SOURCE.contains("header.Load4(0)"));
        assert!(blend::SOURCE.contains("header.Load4(16)"));
        let hdr = blend::pack_panel_header((12, 34), 1024, 1, (0, 200), 1, 203.0);
        assert_eq!(hdr, [12, 34, 1024, 1, 1, 200, 1, 203.0f32.to_bits()]);
        assert_eq!(blend::header_slot_offset(0), 0);
        assert_eq!(blend::header_slot_offset(1), blend::HEADER_STRIDE);
        assert_eq!(blend::header_slot_offset(blend::HEADER_SLOTS), 0);
        assert_eq!(blend::header_slot_offset(3) % 256, 0);
        let vs = crate::host::compile(blend::SOURCE, windows::core::s!("corner"), windows::core::s!("vs_5_1"));
        let ps = crate::host::compile(blend::SOURCE, windows::core::s!("shade"), windows::core::s!("ps_5_1"));
        assert!(vs.is_ok(), "overlay blend VS failed: {:?}", vs.err());
        assert!(ps.is_ok(), "overlay blend PS failed: {:?}", ps.err());
    }

    #[test]
    fn ui_recomp_accepts_blended_and_matching_format_opaque_f9_panels() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM,
        };
        let ui_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;
        let blended = copy::UiDraw::Blend;
        let copy_ok = copy::UiDraw::Copy { format: ui_fmt };
        let copy_hdr = copy::UiDraw::Copy { format: DXGI_FORMAT_R10G10B10A2_UNORM };

        assert!(copy::can_record_into_ui(false, None, ui_fmt));
        assert!(copy::can_record_into_ui(false, Some(&[]), ui_fmt));
        assert!(!copy::can_record_into_ui(true, None, ui_fmt));
        assert!(copy::can_record_ui_draws([blended], ui_fmt));
        assert!(copy::can_record_ui_draws([copy_ok], ui_fmt));
        assert!(copy::can_record_ui_draws([blended, copy_ok], ui_fmt));
        assert!(copy::can_record_ui_draws([copy_ok, blended], ui_fmt));
        assert!(!copy::can_record_ui_draws([copy_hdr], ui_fmt));
        assert!(!copy::can_record_ui_draws([blended, copy_hdr], ui_fmt));
        assert!(!copy::can_record_ui_draws(std::iter::empty(), ui_fmt));
    }

    #[test]
    fn buttercream_impact_bars_pass_wcag_contrast_and_brand_tokens() {
        let p = OverlayPalette::BUTTERCREAM;
        // Core contrast guardrails: dark espresso on gold (>= 11.4:1), vanilla on espresso (> 16:1).
        assert!(contrast_ratio(p.accent_fg, p.accent) >= 11.0);
        assert!(contrast_ratio(p.fg, p.bg) >= 16.0);
        for impact in SettingImpact::ALL {
            let c = impact.colors(&p);
            assert!(
                contrast_ratio(c.fg, c.bg) >= 4.5,
                "{:?} contrast below WCAG AA: {:.2}",
                impact,
                contrast_ratio(c.fg, c.bg)
            );
            // Never emit white text on ButterCream Gold.
            if c.bg == p.accent {
                assert_eq!(c.fg, p.accent_fg);
            }
            let row = impact.meter_row(&p);
            assert!(matches!(row.band, Band::Meter { .. }));
        }
    }

    #[test]
    fn panels_ahead_coalesces_respects_hide_resize_theme_and_shuts_down() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU32, Ordering};
        use super::{Content, Place, Prepainted, SLOTS, THEME_EPOCH, panels_ahead, picture, squeeze_of, take_away};

        let place = Place::Low;
        let paints = Arc::new(AtomicU32::new(0));
        let of = |shade: u8, count: &Arc<AtomicU32>| -> super::Painter {
            let count = count.clone();
            Arc::new(move |w, h| {
                count.fetch_add(1, Ordering::Relaxed);
                Some((w, h, vec![[shade; 4]; (w * h) as usize]))
            })
        };
        let is_shown = |p: Place| SLOTS[p as usize].shown.load(Ordering::Acquire);
        let draw_at = |p: Place, w: u32, h: u32| -> Option<(u32, u32, u8)> {
            let sq = squeeze_of(w, h);
            let by = (sq.0 as f32 / 4096.0, sq.1 as f32 / 4096.0);
            let (_, pic, _) = picture(p, 0, (w, h), by, false, |_| None)?;
            Some((pic.width, pic.height, pic.rgba?[0][0]))
        };

        panels_ahead::reset_for_test();
        panels_ahead::note_output(64, 36);
        take_away(place);

        // First request stays hidden until painted; once painted, present skips repaint.
        panels_ahead::test_ask(place, of(11, &paints));
        assert!(!is_shown(place));
        assert!(panels_ahead::test_paint_one());
        assert!(is_shown(place));
        assert_eq!((paints.load(Ordering::Relaxed), draw_at(place, 64, 36)), (1, Some((64, 36, 11))));
        assert_eq!(paints.load(Ordering::Relaxed), 1);

        // Two updates before worker pops: coalesced to 1 paint of the newest item.
        panels_ahead::test_ask(place, of(22, &paints));
        panels_ahead::test_ask(place, of(33, &paints));
        assert_eq!(draw_at(place, 64, 36), Some((64, 36, 11)));
        assert!(panels_ahead::test_paint_one());
        assert_eq!((paints.load(Ordering::Relaxed), draw_at(place, 64, 36)), (2, Some((64, 36, 33))));

        // Output resize falls back to re-running `again`.
        assert_eq!(draw_at(place, 32, 18), Some((32, 18, 33)));
        assert_eq!(paints.load(Ordering::Relaxed), 3);

        // Theme epoch bump invalidates cached Prepainted image and re-runs `again`.
        let prev_theme = THEME_EPOCH.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = prev_theme;
        assert_eq!(draw_at(place, 64, 36), Some((64, 36, 33)));
        assert_eq!(paints.load(Ordering::Relaxed), 4);

        // Hide while painted: stale result must not re-show the panel.
        let closes: super::Painter = Arc::new(move |w, h| {
            take_away(place);
            Some((w, h, vec![[55; 4]; (w * h) as usize]))
        });
        panels_ahead::test_ask(place, closes);
        assert!(panels_ahead::test_paint_one());
        assert!(!is_shown(place));

        // Returning None falls back to Content::Painted (present produces None).
        panels_ahead::test_ask(place, Arc::new(|_, _| None));
        assert!(panels_ahead::test_paint_one());
        assert!(is_shown(place));
        assert!(matches!(
            SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(_, c)| c),
            Some(Content::Painted(_))
        ));
        assert_eq!(draw_at(place, 64, 36), None);
        let _: Option<Arc<Prepainted>> = None;

        take_away(place);
        panels_ahead::shutdown();
        panels_ahead::reset_for_test();
    }
}
