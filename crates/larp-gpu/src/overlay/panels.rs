//! How the performance panels look, from the settings menu (live) or the
//! start (`LARP_PANEL_*`, set by `larp run` from the menu's file): the corner
//! the small and medium panels sit in, how dark the shade behind the panels
//! is, and which of their parts show.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use super::OverlayPalette;

/// A part of the panels that can be hidden.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The frame time and the 1 % low after the rate (small).
    SmallDetail = 0,
    /// Detailed VRAM pool type breakdown in the full F9 panel (defaults OFF).
    AdvancedInfo = 1,
}

/// Each part's start variable, key in the menu's file, and default visibility.
pub const PARTS: [(Part, &str, bool); 2] = [
    (Part::SmallDetail, "panel_small_detail", true),
    (Part::AdvancedInfo, "panel_advanced_info", false),
];

const UNREAD: u32 = u32::MAX;
/// The hidden parts, a bit each ([`UNREAD`] until the start was read).
static HIDDEN: AtomicU32 = AtomicU32::new(UNREAD);
/// The corner: bit 0 the right side, bit 1 the bottom (`u8::MAX` unread).
static CORNER: AtomicU8 = AtomicU8::new(u8::MAX);
/// The shade's strength in percent (`u8::MAX` unread).
static OPACITY: AtomicU8 = AtomicU8::new(u8::MAX);
/// The background's colour, an index into [`COLOURS`] (`u8::MAX` unread).
static COLOUR: AtomicU8 = AtomicU8::new(u8::MAX);

/// The background's colours by their keys in the menu's file, ButterCream first (the default); each at
/// its corners (top left, top right, bottom left, bottom right): a little lighter at the top right.
pub const COLOURS: [(&str, [[f32; 3]; 4]); 11] = [
    ("buttercream", [[22.0, 16.0, 14.0], [44.0, 32.0, 26.0], [16.0, 12.0, 10.0], [32.0, 22.0, 19.0]]),
    ("black", [[0.0, 0.0, 0.0], [22.0, 22.0, 26.0], [0.0, 0.0, 0.0], [8.0, 8.0, 10.0]]),
    ("plum", [[90.0, 46.0, 99.0], [146.0, 77.0, 138.0], [69.0, 36.0, 86.0], [91.0, 37.0, 101.0]]),
    ("graphite", [[38.0, 40.0, 44.0], [62.0, 65.0, 70.0], [30.0, 32.0, 35.0], [44.0, 46.0, 50.0]]),
    ("navy", [[14.0, 24.0, 58.0], [32.0, 52.0, 104.0], [10.0, 18.0, 44.0], [18.0, 30.0, 70.0]]),
    ("petrol", [[8.0, 50.0, 60.0], [18.0, 88.0, 100.0], [6.0, 38.0, 46.0], [10.0, 58.0, 68.0]]),
    ("forest", [[16.0, 52.0, 30.0], [34.0, 90.0, 52.0], [12.0, 40.0, 22.0], [20.0, 58.0, 34.0]]),
    ("wine", [[76.0, 14.0, 30.0], [124.0, 30.0, 52.0], [58.0, 10.0, 22.0], [86.0, 18.0, 34.0]]),
    ("violet", [[52.0, 26.0, 96.0], [90.0, 52.0, 150.0], [40.0, 18.0, 76.0], [60.0, 30.0, 106.0]]),
    ("brown", [[64.0, 40.0, 22.0], [104.0, 70.0, 42.0], [50.0, 30.0, 16.0], [72.0, 46.0, 26.0]]),
    ("midnight", [[10.0, 12.0, 30.0], [26.0, 30.0, 64.0], [6.0, 8.0, 22.0], [14.0, 16.0, 38.0]]),
];

/// The background's colour at its corners.
pub fn background() -> [[f32; 3]; 4] {
    let mut i = COLOUR.load(Ordering::Relaxed);
    if i == u8::MAX {
        let wanted = var("panel_color").unwrap_or_default();
        i = COLOURS.iter().position(|c| c.0 == wanted.trim()).unwrap_or(0) as u8;
        COLOUR.store(i, Ordering::Relaxed);
    }
    COLOURS[usize::from(i).min(COLOURS.len() - 1)].1
}


fn var(key: &str) -> Option<String> {
    std::env::var(format!("LARP_{}", key.to_ascii_uppercase())).ok().filter(|v| !v.trim().is_empty())
}

fn corner_of(value: &str) -> u8 {
    match value.trim() {
        "top-right" | "right" => 1,
        "bottom-left" => 2,
        "bottom-right" => 3,
        _ => 0,
    }
}

fn opacity_of(value: &str) -> u8 {
    value.trim().parse::<u32>().map_or(50, |p| p.min(100) as u8)
}

fn off(value: &str) -> bool {
    matches!(value.trim(), "0" | "off" | "false")
}

fn hidden() -> u32 {
    let h = HIDDEN.load(Ordering::Acquire);
    if h != UNREAD {
        return h;
    }
    let read = PARTS.iter().fold(0, |acc, &(part, key, default_on)| match var(key) {
        Some(v) if off(&v) => acc | (1 << part as u32),
        Some(_) => acc,
        None if !default_on => acc | (1 << part as u32),
        None => acc,
    });
    let _ = HIDDEN.compare_exchange(UNREAD, read, Ordering::AcqRel, Ordering::Acquire);
    HIDDEN.load(Ordering::Acquire)
}

/// Whether `part` shows.
pub fn shows(part: Part) -> bool {
    hidden() & 1 << part as u32 == 0
}

/// The corner: whether it is on the right, and whether at the bottom.
pub fn sides() -> (bool, bool) {
    let mut c = CORNER.load(Ordering::Relaxed);
    if c == u8::MAX {
        c = corner_of(&var("panel_corner").unwrap_or_default());
        CORNER.store(c, Ordering::Relaxed);
    }
    (c & 1 != 0, c & 2 != 0)
}

/// The shade's strength behind the panels, 0 to 1.
pub fn opacity() -> f32 {
    let mut p = OPACITY.load(Ordering::Relaxed);
    if p == u8::MAX {
        p = var("panel_opacity").map_or(50, |v| opacity_of(&v));
        OPACITY.store(p, Ordering::Relaxed);
    }
    f32::from(p) / 100.0
}

/// The panels' size and their letters' size, in percent (`u8::MAX` unread).
static SCALE: AtomicU8 = AtomicU8::new(u8::MAX);

fn percent(at: &AtomicU8, key: &str) -> f32 {
    let mut p = at.load(Ordering::Relaxed);
    if p == u8::MAX {
        p = var(key).and_then(|v| v.trim().parse::<u32>().ok()).map_or(100, |v| v.clamp(50, 200) as u8);
        at.store(p, Ordering::Relaxed);
    }
    f32::from(p) / 100.0
}

/// How much larger (or smaller) the panels are drawn than their own size.
pub fn scale() -> f32 {
    percent(&SCALE, "panel_scale")
}

/// Sets an option of the panels by its key in the menu's file, at once.
/// False if the key is not one of theirs.
pub fn set(key: &str, value: &str) -> bool {
    match key {
        "panel_corner" => CORNER.store(corner_of(value), Ordering::Relaxed),
        "panel_opacity" => OPACITY.store(opacity_of(value), Ordering::Relaxed),
        "panel_scale" => SCALE.store(value.trim().parse::<u32>().map_or(100, |v| v.clamp(50, 200)) as u8, Ordering::Relaxed),
        "panel_color" => COLOUR.store(COLOURS.iter().position(|c| c.0 == value.trim()).unwrap_or(0) as u8, Ordering::Relaxed),
        _ => {
            let Some(&(part, _, _)) = PARTS.iter().find(|(_, k, _)| *k == key) else { return false };
            let bit = 1 << part as u32;
            let now = hidden();
            let _ = HIDDEN.compare_exchange(now, if off(value) { now | bit } else { now & !bit }, Ordering::AcqRel, Ordering::Acquire);
        }
    }
    true
}

/// Where a box `(w, h)` goes in an output `(width, height)`: in the corner,
/// `margin` from its edges (at the edge where it does not fit).
pub(crate) fn place((w, h): (u32, u32), (width, height): (u32, u32), margin: u32) -> (u32, u32) {
    let (right, bottom) = sides();
    let (room_x, room_y) = (width.saturating_sub(w), height.saturating_sub(h));
    let x = if right { room_x.saturating_sub(margin) } else { margin.min(room_x) };
    let y = if bottom { room_y.saturating_sub(margin) } else { margin.min(room_y) };
    (x, y)
}

/// Duration a settings undo toast stays actionable (`57-larp-more-better af6892c`).
pub const UNDO_DURATION: Duration = Duration::from_secs(5);

/// Foreground, background, and border RGB triplet derived from [`OverlayPalette`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadgeColors {
    pub bg: [u8; 3],
    pub fg: [u8; 3],
    pub border: [u8; 3],
}

/// When a settings change takes effect (`W11E+-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum When {
    Now,
    Reset,
    Start,
}

impl When {
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Now => "Live",
            Self::Reset => "Next reset",
            Self::Start => "Restart",
        }
    }

    /// Strict ButterCream palette styling; gold (`accent`) badges always use
    /// `accent_fg` (`#1A110C` dark espresso ink, never white text on gold).
    pub const fn colors(self, p: &OverlayPalette) -> BadgeColors {
        match self {
            Self::Now => BadgeColors { bg: p.surface, fg: p.ok, border: p.ok },
            Self::Reset => BadgeColors { bg: p.accent, fg: p.accent_fg, border: p.accent },
            Self::Start => BadgeColors { bg: p.surface, fg: p.warn, border: p.warn },
        }
    }
}

/// Snapshot of setting keys and their prior values captured for a 5 s Undo action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UndoEntry {
    pub label: String,
    pub previous: Vec<(String, String)>,
}

/// Single-slot transient undo toast that expires after [`UNDO_DURATION`] (5 s).
#[derive(Clone, Debug)]
pub struct UndoToast {
    entry: Option<(UndoEntry, Instant)>,
    duration: Duration,
}

impl Default for UndoToast {
    fn default() -> Self {
        Self::new()
    }
}

impl UndoToast {
    pub const fn new() -> Self {
        Self { entry: None, duration: UNDO_DURATION }
    }

    pub const fn with_duration(duration: Duration) -> Self {
        Self { entry: None, duration }
    }

    pub fn push(&mut self, entry: UndoEntry, now: Instant) {
        self.entry = Some((entry, now));
    }

    pub fn clear(&mut self) {
        self.entry = None;
    }

    pub fn active(&self, now: Instant) -> Option<(&UndoEntry, Duration)> {
        let (entry, at) = self.entry.as_ref()?;
        let elapsed = now.saturating_duration_since(*at);
        (elapsed < self.duration).then(|| (entry, self.duration - elapsed))
    }

    pub fn expire(&mut self, now: Instant) -> bool {
        if self.entry.is_some() && self.active(now).is_none() {
            self.entry = None;
            true
        } else {
            false
        }
    }

    pub fn take_if_active(&mut self, now: Instant) -> Option<UndoEntry> {
        if self.active(now).is_some() {
            self.entry.take().map(|(e, _)| e)
        } else {
            self.entry = None;
            None
        }
    }

    /// Toast surface colours (elevated espresso card, cream ink, berry frosting border).
    pub const fn colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.bg_elevated, fg: p.fg, border: p.accent_2 }
    }

    /// Action pill colours (`Undo` button: buttercream gold fill with dark espresso ink).
    pub const fn action_colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.accent, fg: p.accent_fg, border: p.accent }
    }
}

static UNDO_TOAST: Mutex<UndoToast> = Mutex::new(UndoToast::new());

/// Records a 5 s undoable change and shows a top banner toast in the overlay.
pub fn push_undo_toast(label: impl Into<String>, previous: Vec<(String, String)>) {
    let label = label.into();
    let entry = UndoEntry { label: label.clone(), previous };
    UNDO_TOAST.lock().unwrap_or_else(|e| e.into_inner()).push(entry, Instant::now());
    super::show_toast_at_top(&label, "Press Undo within 5s to revert.", UNDO_DURATION);
}

/// Returns the active undo toast label and remaining duration, if still within 5 s.
pub fn undo_toast_remaining() -> Option<(String, Duration)> {
    let mut toast = UNDO_TOAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    toast.expire(now);
    toast.active(now).map(|(e, rem)| (e.label.clone(), rem))
}

/// Consumes the active undo toast entry if it has not yet expired, hiding the top banner.
pub fn take_undo_toast() -> Option<UndoEntry> {
    let mut toast = UNDO_TOAST.lock().unwrap_or_else(|e| e.into_inner());
    let taken = toast.take_if_active(Instant::now());
    drop(toast);
    if taken.is_some() {
        super::hide_top();
    }
    taken
}

/// Known incompatible settings combinations surfaced by the F10 menu (`57-larp-more-better af6892c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConflictKind {
    RayReconstructionRequiresDlss,
    Fixed60HighFg,
}

impl ConflictKind {
    pub const ALL: [Self; 2] = [Self::RayReconstructionRequiresDlss, Self::Fixed60HighFg];

    pub const fn title(self) -> &'static str {
        match self {
            Self::RayReconstructionRequiresDlss => "Ray Reconstruction mismatch",
            Self::Fixed60HighFg => "High FG under 60 FPS cap",
        }
    }

    pub const fn why(self) -> &'static str {
        match self {
            Self::RayReconstructionRequiresDlss => "DLSS Ray Reconstruction requires DLSS as the active upscaler.",
            Self::Fixed60HighFg => "3x+ frame generation under a 60 FPS cap leaves <= 20 real FPS.",
        }
    }

    pub const fn fix_label(self) -> &'static str {
        match self {
            Self::RayReconstructionRequiresDlss => "Disable RR",
            Self::Fixed60HighFg => "Set FG 2x",
        }
    }

    /// Suggested `(settings_key, value)` pair to resolve the conflict.
    pub const fn fix_pair(self) -> (&'static str, &'static str) {
        match self {
            Self::RayReconstructionRequiresDlss => ("ray_reconstruction", "off"),
            Self::Fixed60HighFg => ("frame_generation", "2x"),
        }
    }
}

/// Detects active setting conflicts (`W11E+-1`).
pub fn detect_conflicts(
    ray_reconstruction: bool,
    upscaler_is_dlss: bool,
    fps_cap: Option<u32>,
    fg_factor: u32,
) -> Vec<ConflictKind> {
    let mut out = Vec::new();
    if ray_reconstruction && !upscaler_is_dlss {
        out.push(ConflictKind::RayReconstructionRequiresDlss);
    }
    if fps_cap.is_some_and(|cap| cap > 0 && cap <= 60) && fg_factor >= 3 {
        out.push(ConflictKind::Fixed60HighFg);
    }
    out
}

/// Banner model and ButterCream-styled colours for an active settings conflict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConflictBanner {
    pub kind: ConflictKind,
    pub title: &'static str,
    pub why: &'static str,
    pub fix_label: &'static str,
}

impl ConflictBanner {
    pub const fn from_kind(kind: ConflictKind) -> Self {
        Self {
            kind,
            title: kind.title(),
            why: kind.why(),
            fix_label: kind.fix_label(),
        }
    }

    /// Banner surface colours (espresso hover surface, cream ink, danger rose border).
    pub const fn colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.surface_hover, fg: p.fg, border: p.danger }
    }

    /// Fix action button colours (buttercream gold fill with dark espresso ink).
    pub const fn fix_button_colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.accent, fg: p.accent_fg, border: p.accent }
    }

    /// Renders this conflict banner as a `Panel` using active ButterCream tokens.
    pub fn to_panel(&self) -> super::Panel {
        use super::{Band, Panel, Row, Span, Tone};
        let p = super::palette();
        let columns = (self.why.len().max(self.title.len() + self.fix_label.len() + 6)).clamp(36, 72) as u16;
        Panel {
            columns,
            rows: vec![
                Row {
                    band: Band::Title,
                    spans: vec![
                        Span { column: 0, text: self.title.to_owned(), tone: Tone::Rgb(p.danger) },
                        Span {
                            column: columns.saturating_sub(self.fix_label.len() as u16 + 2),
                            text: format!("[{}]", self.fix_label),
                            tone: Tone::Rgb(p.accent),
                        },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![Span { column: 0, text: self.why.to_owned(), tone: Tone::Text }],
                },
            ],
        }
    }
}

/// Checks for active settings conflicts and, if any exist, displays the first
/// conflict banner at the top of the overlay for 6 s using ButterCream tokens
/// (`W11E+-1-wire`). Returns the displayed conflict kind, if any.
pub fn show_first_conflict_banner(
    ray_reconstruction: bool,
    upscaler_is_dlss: bool,
    fps_cap: Option<u32>,
    fg_factor: u32,
) -> Option<ConflictKind> {
    let first = *detect_conflicts(ray_reconstruction, upscaler_is_dlss, fps_cap, fg_factor).first()?;
    let panel = ConflictBanner::from_kind(first).to_panel();
    let seq = super::show_at_top_numbered(panel);
    let _ = std::thread::Builder::new()
        .name("larp-conflict-hide".into())
        .spawn(move || {
            std::thread::sleep(Duration::from_secs(6));
            super::hide_top_if(seq);
        });
    Some(first)
}

/// DXGI local VRAM usage threshold (%) that triggers the full-VRAM pressure banner.
pub const VRAM_PRESSURE_PCT: f64 = 97.0;
/// Hysteresis recovery threshold (%) below which a dismissed/shown alert re-arms.
pub const VRAM_RECOVERY_PCT: f64 = 92.0;
/// Auto-dismiss duration for the full-VRAM notice banner.
pub const VRAM_NOTICE_DURATION: Duration = Duration::from_secs(6);
/// Minimum cooldown between repeated full-VRAM banners while usage stays elevated.
pub const VRAM_NOTICE_COOLDOWN: Duration = Duration::from_secs(45);

/// Measured local DXGI VRAM pressure above [`VRAM_PRESSURE_PCT`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VramPressure {
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub pct: f64,
}

/// Detects when DXGI local VRAM (`vram[0] = [budget, used, ...]`) strictly exceeds 97%.
pub fn detect_vram_pressure(vram: Option<[[u64; 4]; 2]>) -> Option<VramPressure> {
    let g = vram?;
    let budget = g[0][0];
    let used = g[0][1];
    if budget == 0 {
        return None;
    }
    let pct = (used as f64 / budget as f64) * 100.0;
    (pct > VRAM_PRESSURE_PCT).then_some(VramPressure {
        used_bytes: used,
        budget_bytes: budget,
        pct,
    })
}

/// Whipped ButterCream-styled full-VRAM notice banner (non-`F11`, auto-dismissible).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VramNoticeBanner {
    pub pressure: VramPressure,
}

impl VramNoticeBanner {
    pub const fn new(pressure: VramPressure) -> Self {
        Self { pressure }
    }

    /// Surface colours (elevated espresso, vanilla ink, danger cherry border).
    pub const fn colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.bg_elevated, fg: p.fg, border: p.danger }
    }

    /// Badge colours (ButterCream Gold fill with Deep Espresso ink — never white on gold).
    pub const fn badge_colors(p: &OverlayPalette) -> BadgeColors {
        BadgeColors { bg: p.accent, fg: p.accent_fg, border: p.accent }
    }

    /// Renders this VRAM warning banner as a `Panel` using active ButterCream tokens.
    pub fn to_panel(&self) -> super::Panel {
        use super::{Band, Panel, Row, Span, Tone};
        let p = super::palette();
        let gib = f64::from(1u32 << 30);
        let title = if self.pressure.pct >= 100.0 {
            "VRAM FULL"
        } else {
            "VRAM NEAR FULL"
        };
        let action = "F10 > Textures";
        let detail = format!(
            "{:.1} / {:.1} GB ({:.0}%) — lower texture detail in F10",
            self.pressure.used_bytes as f64 / gib,
            self.pressure.budget_bytes as f64 / gib,
            self.pressure.pct,
        );
        let columns = detail
            .len()
            .max(title.len() + action.len() + 6)
            .clamp(40, 72) as u16;
        let title_col = if self.pressure.pct >= 100.0 {
            p.danger
        } else {
            p.warn
        };
        Panel {
            columns,
            rows: vec![
                Row {
                    band: Band::Title,
                    spans: vec![
                        Span { column: 0, text: title.to_owned(), tone: Tone::Rgb(title_col) },
                        Span {
                            column: columns.saturating_sub(action.len() as u16 + 2),
                            text: format!("[{action}]"),
                            tone: Tone::Rgb(p.accent),
                        },
                    ],
                },
                Row {
                    band: Band::Plain,
                    spans: vec![Span { column: 0, text: detail, tone: Tone::Text }],
                },
            ],
        }
    }
}

/// Cooldown + hysteresis + auto-dismiss state machine for [`VramNoticeBanner`].
#[derive(Debug, Default)]
pub struct VramNoticeGate {
    last_shown: Option<Instant>,
    dismissed: bool,
    active_seq: Option<u64>,
}

impl VramNoticeGate {
    pub const fn new() -> Self {
        Self { last_shown: None, dismissed: false, active_seq: None }
    }

    /// Evaluates DXGI local VRAM stats at `now`. Returns `Some(pressure)` only when
    /// a new banner should be shown (rate-limited by cooldown and 92% recovery hysteresis).
    pub fn evaluate(&mut self, vram: Option<[[u64; 4]; 2]>, now: Instant) -> Option<VramPressure> {
        let Some(g) = vram else {
            return None;
        };
        let budget = g[0][0];
        if budget == 0 {
            return None;
        }
        let pct = (g[0][1] as f64 / budget as f64) * 100.0;
        if pct < VRAM_RECOVERY_PCT {
            self.dismissed = false;
            self.active_seq = None;
            return None;
        }
        if pct <= VRAM_PRESSURE_PCT || self.dismissed {
            return None;
        }
        if self
            .last_shown
            .is_some_and(|prev| now.saturating_duration_since(prev) < VRAM_NOTICE_COOLDOWN)
        {
            return None;
        }
        self.last_shown = Some(now);
        Some(VramPressure { used_bytes: g[0][1], budget_bytes: budget, pct })
    }

    fn dismiss(&mut self) -> Option<u64> {
        self.dismissed = true;
        self.active_seq.take()
    }
}

static VRAM_NOTICE_GATE: Mutex<VramNoticeGate> = Mutex::new(VramNoticeGate::new());

/// Checks DXGI local VRAM and displays the auto-dismissible Whipped ButterCream
/// full-VRAM notice banner at the top slot when usage exceeds 97%.
pub fn maybe_show_vram_notice(vram: Option<[[u64; 4]; 2]>) -> Option<VramPressure> {
    let pressure = VRAM_NOTICE_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .evaluate(vram, Instant::now())?;
    let panel = VramNoticeBanner::new(pressure).to_panel();
    let seq = super::show_at_top_numbered(panel);
    VRAM_NOTICE_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .active_seq = Some(seq);
    let _ = std::thread::Builder::new()
        .name("larp-vram-hide".into())
        .spawn(move || {
            std::thread::sleep(VRAM_NOTICE_DURATION);
            super::hide_top_if(seq);
        });
    Some(pressure)
}

/// Dismisses any visible full-VRAM notice banner and suppresses re-alerts until VRAM drops below 92%.
pub fn dismiss_vram_notice() {
    let seq = VRAM_NOTICE_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dismiss();
    if let Some(seq) = seq {
        super::hide_top_if(seq);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn when_badges_and_conflict_buttons_use_buttercream_palette_and_dark_ink_on_gold() {
        let p = OverlayPalette::BUTTERCREAM;
        assert_eq!(p.accent, [0xF4, 0xC9, 0x7A]);
        assert_eq!(p.accent_fg, [0x1A, 0x11, 0x0C]);
        assert_eq!(When::Now.badge(), "Live");
        assert_eq!(When::Reset.badge(), "Next reset");
        assert_eq!(When::Start.badge(), "Restart");

        // Never white/cream text on Whipped ButterCream Gold.
        let reset = When::Reset.colors(&p);
        assert_eq!(reset.bg, [0xF4, 0xC9, 0x7A]);
        assert_eq!(reset.fg, [0x1A, 0x11, 0x0C]);
        assert_ne!(reset.fg, [0xFF, 0xF5, 0xE4]);
        assert_ne!(reset.fg, [0xFF, 0xFF, 0xFF]);

        let undo_btn = UndoToast::action_colors(&p);
        assert_eq!((undo_btn.bg, undo_btn.fg), (p.accent, p.accent_fg));
        let undo_card = UndoToast::colors(&p);
        assert_eq!(undo_card.border, [0xF0, 0x6E, 0x9C]);

        let fix_btn = ConflictBanner::fix_button_colors(&p);
        assert_eq!((fix_btn.bg, fix_btn.fg), (p.accent, p.accent_fg));
        assert_eq!(When::Now.colors(&p).fg, [0x6E, 0xE7, 0xA8]);
        assert_eq!(When::Start.colors(&p).fg, [0xF5, 0xB9, 0x42]);
        assert_eq!(ConflictBanner::colors(&p).border, [0xF2, 0x6D, 0x7D]);
    }

    #[test]
    fn undo_toast_expires_after_five_seconds_and_takes_once() {
        let mut toast = UndoToast::new();
        let t0 = Instant::now();
        toast.push(
            UndoEntry {
                label: "Auto-fixed conflict".into(),
                previous: vec![("frame_generation".into(), "4x".into())],
            },
            t0,
        );
        let (entry, rem) = toast.active(t0 + Duration::from_secs(2)).expect("active at 2s");
        assert_eq!(entry.label, "Auto-fixed conflict");
        assert_eq!(rem, Duration::from_secs(3));
        assert!(toast.active(t0 + UNDO_DURATION).is_none(), "expired at 5s");

        toast.push(UndoEntry { label: "Second".into(), previous: vec![] }, t0);
        assert_eq!(toast.take_if_active(t0 + Duration::from_secs(1)).map(|e| e.label).as_deref(), Some("Second"));
        assert!(toast.take_if_active(t0 + Duration::from_secs(1)).is_none());
    }

    #[test]
    fn conflict_detection_flags_rr_mismatch_and_fixed_60_high_fg() {
        assert!(detect_conflicts(false, false, Some(60), 2).is_empty());
        assert!(detect_conflicts(true, true, Some(120), 4).is_empty());
        assert_eq!(
            detect_conflicts(true, false, None, 1),
            vec![ConflictKind::RayReconstructionRequiresDlss]
        );
        assert_eq!(
            detect_conflicts(false, true, Some(60), 3),
            vec![ConflictKind::Fixed60HighFg]
        );
        assert_eq!(
            detect_conflicts(true, false, Some(60), 4),
            vec![ConflictKind::RayReconstructionRequiresDlss, ConflictKind::Fixed60HighFg]
        );
        let banner = ConflictBanner::from_kind(ConflictKind::Fixed60HighFg);
        assert_eq!(banner.kind.fix_pair(), ("frame_generation", "2x"));
        assert_eq!(banner.to_panel().rows.len(), 2);
    }

    #[test]
    fn advanced_info_defaults_off_and_toggles_live() {
        assert_eq!(PARTS[1], (Part::AdvancedInfo, "panel_advanced_info", false));
        // Only assert default when env var wasn't overridden by caller.
        if std::env::var_os("LARP_PANEL_ADVANCED_INFO").is_none() {
            HIDDEN.store(UNREAD, Ordering::Release);
            assert!(!shows(Part::AdvancedInfo));
            assert!(shows(Part::SmallDetail));
        }
        assert!(set("panel_advanced_info", "1"));
        assert!(shows(Part::AdvancedInfo));
        assert!(set("panel_advanced_info", "0"));
        assert!(!shows(Part::AdvancedInfo));
    }

    #[test]
    fn vram_notice_banner_triggers_above_97pct_with_brand_tokens_and_cooldown() {
        let gib = 1u64 << 30;
        let p = OverlayPalette::BUTTERCREAM;
        let vram_at = |pct: f64| -> Option<[[u64; 4]; 2]> {
            let budget = 10 * gib;
            let used = ((budget as f64) * (pct / 100.0)).floor() as u64;
            Some([[budget, used, 0, 0], [16 * gib, 0, 0, 0]])
        };
        assert!(detect_vram_pressure(None).is_none());
        assert!(detect_vram_pressure(Some([[0, 100, 0, 0]; 2])).is_none());
        assert!(detect_vram_pressure(vram_at(97.0)).is_none());
        let pressure = detect_vram_pressure(vram_at(98.2)).expect("98.2% triggers");
        let banner = VramNoticeBanner::new(pressure);

        // Brand & WCAG checks: espresso bg, danger border, dark espresso ink on gold badge.
        assert_eq!(VramNoticeBanner::colors(&p).bg, [0x1B, 0x15, 0x12]);
        assert_eq!(VramNoticeBanner::colors(&p).border, [0xF2, 0x6D, 0x7D]);
        assert_eq!(VramNoticeBanner::badge_colors(&p).bg, [0xF4, 0xC9, 0x7A]);
        assert_eq!(VramNoticeBanner::badge_colors(&p).fg, [0x1A, 0x11, 0x0C]);
        assert_ne!(VramNoticeBanner::badge_colors(&p).fg, [0xFF, 0xFF, 0xFF]);

        let panel = banner.to_panel();
        assert_eq!(panel.rows.len(), 2);
        let all_text: String = panel
            .rows
            .iter()
            .flat_map(|r| r.spans.iter().map(|s| s.text.as_str()))
            .collect::<Vec<_>>()
            .join(" ");
        assert!(all_text.contains("VRAM NEAR FULL"));
        assert!(!all_text.contains("F11"));

        let mut gate = VramNoticeGate::new();
        let t0 = Instant::now();
        assert!(gate.evaluate(vram_at(98.0), t0).is_some());
        assert!(gate.evaluate(vram_at(99.0), t0 + Duration::from_secs(10)).is_none(), "cooldown blocks spam");
        assert!(gate.evaluate(vram_at(99.0), t0 + VRAM_NOTICE_COOLDOWN).is_some(), "re-alerts after cooldown");
        gate.dismiss();
        assert!(gate.evaluate(vram_at(99.5), t0 + VRAM_NOTICE_COOLDOWN * 2).is_none(), "dismissed until recovery");
        assert!(gate.evaluate(vram_at(85.0), t0 + VRAM_NOTICE_COOLDOWN * 2).is_none(), "recovery clears latch");
        assert!(gate.evaluate(vram_at(98.0), t0 + VRAM_NOTICE_COOLDOWN * 3).is_some(), "re-arms after recovery");
    }
}
