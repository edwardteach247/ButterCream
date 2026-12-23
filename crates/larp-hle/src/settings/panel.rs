//! The mod's menu (`crate::standalone`): a panel beside the game's picture, for the mouse first.
//! Click a key to change it or the + beside it for a second one, right click it to take it off, click the search to type in it, drag the title to move the panel; the arrows, Enter
//! and a pad work too. Two tabs: the key bindings (`super::binds`), with a keyboard at their right
//! that shows which keys are in use ([`keyboard`]), and the mouse's settings. With the phone by touch alone
//! (`crate::standalone::phone_only`) it is one page, the phone's settings ([`PHONE_PAGE`]).
//!
//! Three threads meet here. The window's gives the mouse ([`window_message`]), which the input
//! poll ([`poll`]) turns into changes with the keys; the mod's overlay paints what the poll left
//! ([`shown`]). All places are in the panel's own measures, [`WIDE`] by [`HEIGHT`].

mod keyboard;
mod mouse_picture;
mod paint;
mod search;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::RECT;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use super::binds::{self, Bind, Note, SECTIONS};
use super::gamesettings::{self, Unsupported};
use super::i18n::{self, tr};
use super::keychanges::{self, Card};
use super::menu::{BACK, CONFIRM, DOWN, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RIGHT, TOGGLE, UP};
const BACK_PADS: usize = 5;
const PAD_BACK: u32 = 1 << 20;
const SCRIPT_BACK: u32 = PAD_BACK << BACK_PADS;
use crate::native_prefs as mnk;

pub use paint::Picture;

/// The bindings' list or the mouse's settings.
const WIDTH: f32 = 600.0;
/// With the keyboard at the right of the bindings.
const WIDE: f32 = 1492.0;
const HEIGHT: f32 = 800.0;

const LMB: u8 = 1;
const RMB: u8 = 2;
/// The wheel's keys, as native input has them (`apps/larp` `native_input`).
const WHEEL_UP: u8 = 0x0A;
const WHEEL_DOWN: u8 = 0x0B;
const ESCAPE: u8 = 0x1B;
const BACKSPACE: u8 = 0x08;
const PAGE_UP: u8 = 0x21;
const PAGE_DOWN: u8 = 0x22;

/// Waiting for a key gives up after this.
const WAIT_FOR_KEY: Duration = Duration::from_secs(10);
/// "Reset all" wants its second press within this.
const ASK_FOR: Duration = Duration::from_secs(4);
/// The bindings file is read again this often while the panel is open (edits by hand).
const REREAD: Duration = Duration::from_secs(1);
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(60);
const LONGEST_SEARCH: usize = 24;

type Rect = (f32, f32, f32, f32);

const SEARCH: Rect = (20.0, 112.0, 580.0, 148.0);
const CLEAR: Rect = (546.0, 114.0, 578.0, 146.0);
const LIST: Rect = (20.0, 232.0, 580.0, 704.0);
const ROWS_RIGHT: f32 = 562.0;

/// The question before keys are taken off, over the list; and its two answers, yes first.
const DIALOG: Rect = (80.0, 330.0, 520.0, 510.0);
const ANSWERS: [Rect; 2] = [(104.0, 452.0, 294.0, 490.0), (306.0, 452.0, 496.0, 490.0)];

/// How wide the panel is on a tab. Its left edge stays where it is.
fn width(tab: usize) -> f32 {
    match tab {
        0 => WIDE,
        CHANGES_PAGE | WARN_PAGE => CHANGES_WIDTH,
        _ => WIDTH,
    }
}

fn height(tab: usize) -> f32 {
    if tab == PHONE_PAGE { settings_end(tab) + HEIGHT - SETTINGS_END } else { HEIGHT }
}

/// The room the panel takes on the screen: on the tabs it is the widest one's.
fn room(tab: usize) -> (f32, f32) {
    (if tab == PHONE_PAGE { WIDTH } else if tab == CHANGES_PAGE || tab == WARN_PAGE { CHANGES_WIDTH } else { WIDE }, height(tab))
}

fn close_rect(tab: usize) -> Rect {
    let right = width(tab) - 16.0;
    (right - 36.0, 12.0, right, 46.0)
}

/// The keys, the mouse, steering with it, the menu's own settings, and LAB (experiments, each off until turned on there).
const TABS: usize = 5;
/// The menu's own settings.
const MENU_TAB: usize = 3;
/// The LAB tab.
const LAB_TAB: usize = 4;
/// The phone's settings by themselves: a page in place of the tabs.
const PHONE_PAGE: usize = TABS;
/// The default keys an update changed, asked about at the first start after it ([`keychanges`]): a page in place of
/// the tabs, a card for each change.
const CHANGES_PAGE: usize = TABS + 1;
const CHANGES_WIDTH: f32 = 760.0;
const CHANGES_LIST: Rect = (20.0, 156.0, 740.0, 708.0);
/// Apply, then Ask me later.
const CHANGES_ANSWERS: [Rect; 2] = [(540.0, 726.0, 740.0, 772.0), (328.0, 726.0, 528.0, 772.0)];
/// The game's own input options the mod does not support, set off their default ([`gamesettings`]): a page in place
/// of the tabs, as wide as the key changes', opened by itself whenever that list changes.
const WARN_PAGE: usize = TABS + 2;
/// Its one answer.
const WARN_OK: Rect = CHANGES_ANSWERS[0];
/// The page opens by itself this long after the first poll, once the game shows.
const CHANGES_AFTER: Duration = Duration::from_secs(3);
/// A card's title, each of its rows, why (three lines at most), and its two answers.
const CARD_TOP: f32 = 44.0;
const CARD_ROW: f32 = 26.0;
const CARD_WHY: f32 = 63.0;

fn card_height(card: &Card) -> f32 {
    CARD_TOP + CARD_ROW * card.rows.len() as f32 + 8.0 + CARD_WHY + if card.also.is_some() { 22.0 } else { 0.0 } + 56.0
}

/// The two answers of a card whose top is at `y`: the new default, then the keys as they are.
fn card_choices(card: &Card, y: f32) -> [Rect; 2] {
    let (x, bottom) = (CHANGES_LIST.0 + 16.0, y + card_height(card) - 14.0);
    [(x, bottom - 36.0, x + 300.0, bottom), (x + 312.0, bottom - 36.0, x + 612.0, bottom)]
}

/// The other tabs share the rest of the 560: LAB is a short name.
const LAB_TAB_WIDE: f32 = 60.0;

fn tab_rect(i: usize) -> Rect {
    let wide = (560.0 - LAB_TAB_WIDE) / (TABS - 1) as f32;
    let x = 20.0 + wide * i as f32;
    (x, 60.0, x + if i == LAB_TAB { LAB_TAB_WIDE } else { wide }, 98.0)
}

/// "All", then one for each of [`SECTIONS`].
const CHIPS: usize = SECTIONS.len() + 1;

/// Five above, four below.
fn chip_rect(i: usize) -> Rect {
    let (n, per_row, y) = if i < 5 { (i, 5.0, 158.0) } else { (i - 5, 4.0, 191.0) };
    let wide = (564.0 - 4.0 * per_row) / per_row;
    let x = 20.0 + (wide + 4.0) * n as f32;
    (x, y, x + wide, y + 28.0)
}

/// The keys a row shows and takes; a third from a hand-edited file shares the second's place.
const SLOTS: usize = 2;

/// The place of key `n` in the row whose top is at `y`.
fn slot_rect(y: f32, n: usize) -> Rect {
    let x = 330.0 + 84.0 * n as f32;
    (x, y + 5.0, x + 78.0, y + 33.0)
}

/// The places of a row's that do something: one for each key, then the +.
fn slots(bind: &Bind) -> usize {
    (bind.keys.len() + 1).min(SLOTS)
}

/// The two buttons of the row whose top is at `y`: its defaults back, its keys off.
fn row_buttons(y: f32) -> [Rect; 2] {
    [(496.0, y + 5.0, 525.0, y + 33.0), (529.0, y + 5.0, 558.0, y + 33.0)]
}

/// Where setting `i` begins on `tab`, unscrolled: the language is on two of them.
fn top_on(tab: usize, i: usize) -> f32 {
    match i {
        LANG if tab == PHONE_PAGE => setting_top(OPACITY) + ROW_OF_SETTING,
        LANG => SETTINGS_TOP + 10.0,
        _ => setting_top(i),
    }
}

/// The menu's language: an arrow to each side of its name.
fn language_rect(tab: usize) -> Rect {
    let y = top_on(tab, LANG) + 39.0;
    (24.0, y, 297.0, y + 26.0)
}

/// Its arrows, to the language before and to the next.
fn language_arrows(tab: usize) -> [Rect; 2] {
    let r = language_rect(tab);
    [(r.0, r.1, r.0 + 34.0, r.3), (r.2 - 34.0, r.1, r.2, r.3)]
}

/// Where any other setting begins on its tab.
fn setting_top(i: usize) -> f32 {
    let heads = GROUPS.iter().filter(|g| tab_of(g.0) == tab_of(i) && row_of(g.0) <= row_of(i)).count();
    let banner = if i >= LAB { LAB_BANNER } else { 0.0 };
    SETTINGS_TOP + 10.0 + banner + ROW_OF_SETTING * row_of(i) as f32 + HEAD_OF_GROUP * heads as f32
}

/// The red "experimental" band above the LAB tab's settings: not everyone reads LAB as that.
const LAB_BANNER: f32 = 120.0;

/// The tabs' headings by their ids, each above its first setting (the first by row on the mouse tab).
const GROUPS: [(usize, &str); VEHICLES + 3] = [
    (MOUSE, "group-camera"),
    (MODE, "group-phone"),
    (AIM_TOGGLE, "group-foot"),
    (WHEN[0], "group-cars"),
    (WHEN[1], "group-boats"),
    (WHEN[2], "group-bikes"),
    (WHEN[3], "group-planes"),
    (WHEN[4], "group-helicopters"),
];
const HEAD_OF_GROUP: f32 = 34.0;

const ROW_OF_SETTING: f32 = 70.5;
/// The rows of the mouse's settings, from the top: the camera's (with Invert), the phone's, then on foot's.
const ROWS: [usize; STEER] = [0, 1, 2, 5, 7, 6, 4, 3, 8, 9];

fn row_of(setting: usize) -> usize {
    if setting == LANG {
        // Under the phone's on their page; on its own tab it is alone.
        return row_of(OPACITY) + 1;
    }
    ROWS.get(setting).copied().unwrap_or(setting.saturating_sub(if setting >= LAB { LAB } else { STEER }))
}

/// The tab setting `s` is on.
fn tab_of(s: usize) -> usize {
    if s == LANG {
        MENU_TAB
    } else if s >= LAB {
        LAB_TAB
    } else if s >= STEER {
        2
    } else {
        1
    }
}

/// The settings of a tab.
fn settings_of(tab: usize) -> impl Iterator<Item = usize> + Clone {
    let (these, language) = match tab {
        2 => (STEER..LAB, false),
        MENU_TAB => (0..0, true),
        LAB_TAB => (LAB..LANG, false),
        PHONE_PAGE => (PHONE..DOT + 1, true),
        _ => (0..STEER, false),
    };
    these.chain(language.then_some(LANG))
}
/// The settings scroll between here and the footer.
const SETTINGS_TOP: f32 = 100.0;
/// Where the footer begins under the settings: they need more room than the list of keys.
const SETTINGS_END: f32 = 748.0;

/// Where the settings of a tab begin: without the tabs, higher.
fn settings_top(tab: usize) -> f32 {
    if tab == PHONE_PAGE { 62.0 } else { SETTINGS_TOP }
}

fn settings_end(tab: usize) -> f32 {
    if tab == PHONE_PAGE { settings_top(tab) + 10.0 + ROW_OF_SETTING * settings_of(tab).count() as f32 } else { SETTINGS_END }
}

/// The setting `by` rows down from `s` on `tab`, round at both ends.
fn setting_from(tab: usize, s: usize, by: usize) -> usize {
    let mut all: Vec<usize> = settings_of(tab).collect();
    all.sort_by_key(|&s| row_of(s));
    all[(all.iter().position(|&other| other == s).unwrap_or(0) + by) % all.len()]
}

/// Whether a setting has a slider, not [`choices`].
const fn is_slider(setting: usize) -> bool {
    choices(setting).is_empty() && setting != LANG
}

// The mouse's sensitivity, the scope's, what the steady aim leaves of it, a move of the phone by mouse and how
// solid its dot is.
const MOUSE: usize = 0;
const SCOPE: usize = 1;
const STEADY: usize = 2;
const PHONE: usize = 3;
const OPACITY: usize = 4;

fn slider_rect(i: usize) -> Rect {
    let y = setting_top(i) + 37.0;
    (24.0, y, 420.0, y + 30.0)
}

fn slider_reset_rect(i: usize) -> Rect {
    let y = setting_top(i) + 39.0;
    (500.0, y, 576.0, y + 26.0)
}

fn choice_rect(setting: usize, i: usize, n: usize) -> Rect {
    let wide = (552.0 - 6.0 * (n as f32 - 1.0)) / n as f32;
    let (x, y) = (24.0 + (wide + 6.0) * i as f32, setting_top(setting) + 39.0);
    (x, y, x + wide, y + 26.0)
}

fn inside(r: Rect, (x, y): (f32, f32)) -> bool {
    x >= r.0 && x < r.2 && y >= r.1 && y < r.3
}

/// Something the mouse can be on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Spot {
    Title,
    Close,
    /// The menu's language: the arrow back (`true`), or its name and the arrow on.
    Language(bool),
    Tab(usize),
    Search,
    ClearSearch,
    Chip(usize),
    /// A binding, by its place in [`Scene::binds`].
    Bind(usize),
    /// One of its keys, or the + after them.
    Slot(usize, usize),
    Default(usize),
    Unbind(usize),
    ResetAll,
    /// A key of the keyboard or the mouse, by its place in [`keyboard::caps`].
    Cap(usize),
    /// A binding in the list of what is on the key picked, by its place in [`Scene::binds`].
    Detail(usize),
    Bar,
    Slider(usize),
    SliderReset(usize),
    /// A setting of the mouse's tab and one of its choices.
    Choice(usize, usize),
    Setting(usize),
    /// An answer to [`Scene::removal`]: yes or no.
    Answer(bool),
    /// A key change's card, by its place in [`Scene::cards`].
    Card(usize),
    /// One of its answers: the new default (`true`), or the keys as they are.
    Pick(usize, bool),
    Apply,
    Later,
    Blank,
}

/// Keys about to be taken off, once the player says yes.
#[derive(Clone)]
struct Removal {
    /// The binding's place in [`Scene::binds`], and the binding as it was when asked about.
    at: usize,
    row: Bind,
    /// Which of its keys; `None`: all.
    key: Option<usize>,
    /// The answer Enter gives.
    yes: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Line {
    /// A section's name.
    Head(usize),
    Bind(usize),
    ResetAll,
}

impl Line {
    fn height(self) -> f32 {
        match self {
            Self::Head(_) => 36.0,
            Self::Bind(_) => 38.0,
            Self::ResetAll => 58.0,
        }
    }
}

const SETTINGS: usize = 32;
/// The LAB tab's first. Analog keyboards (issue #26): key travel as the stick, the gas, the brake and the steering.
const LAB: usize = 30;
const ANALOG: usize = 30;
/// The menu's language: on the menu's own tab, and on the phone's page, which has no tabs.
const LANG: usize = 31;
const DOT: usize = 5;
const MODE: usize = 6;
const INVERT: usize = 7;
/// The mod's own toggle aim (issue #4), with the game's Aiming left on Hold.
const AIM_TOGGLE: usize = 8;
/// The mod's own toggle for the lock-on to talk (the game's Interact left on Hold).
const INTERACT_TOGGLE: usize = 9;
/// The steering tab's first. By vehicle (`crate::steering::KINDS`): which of the two the mouse does, how fast, for a
/// bike whether it leans it too, for an aircraft what its left / right is and whether its up / down is inverted, and
/// last whether the camera swings back behind it by itself.
const STEER: usize = 10;
const VEHICLES: usize = crate::steering::KINDS.len();
const WHEN: [usize; VEHICLES] = [10, 13, 16, 20, 25];
const SPEED: [usize; VEHICLES] = [11, 14, 17, 21, 26];
const LEAN: [usize; VEHICLES] = [usize::MAX, usize::MAX, 18, usize::MAX, usize::MAX];
const AXES: [usize; VEHICLES] = [usize::MAX, usize::MAX, usize::MAX, 22, 27];
const FLIP: [usize; VEHICLES] = [usize::MAX, usize::MAX, usize::MAX, 23, 28];
const BEHIND: [usize; VEHICLES] = [12, 15, 19, 24, 29];

/// The vehicle a setting is for, if it is one of these.
fn of_vehicle(these: [usize; VEHICLES], setting: usize) -> Option<usize> {
    these.iter().position(|&s| s == setting)
}

/// The dot's colours on the phone; any other can be written in the file.
const DOTS: [u32; 9] = [
    crate::mouselook::phone::DEFAULT_COLOUR, 0xff30ff, 0xff3b30, 0xff9500, 0xffd60a, 0x34c759, 0x32e0e0, 0x0a84ff, 0x9d4edd,
];

/// The choices of a setting by their ids; none: it has a slider.
const fn choices(setting: usize) -> &'static [&'static str] {
    match setting {
        MODE => &["choice-touch", "choice-trackball"],
        // Discs of the colours, no words.
        DOT => &[""; DOTS.len()],
        INVERT | AIM_TOGGLE | INTERACT_TOGGLE | 18 | 23 | 28 | 12 | 15 | 19 | 24 | 29 | ANALOG => &["choice-off", "choice-on"],
        10 | 13 | 16 | 20 | 25 => &["choice-mouse-camera", "choice-mouse-vehicle"],
        22 | 27 => &["choice-roll", "choice-yaw"],
        _ => &[],
    }
}

const SLOWEST: f32 = 0.0003;
const FASTEST: f32 = 0.008;
const USUAL: f32 = 0.0015;

/// The steady aim's least; its most is 1, as without it.
const STEADIEST: f32 = 0.1;

/// The least and most mouse counts a move of the phone by mouse takes.
const SHORTEST: f32 = 5.0;
const LONGEST: f32 = 120.0;

/// The dot's least opacity: it can still be found.
const FAINTEST: f32 = 0.1;

/// Where the value of slider `i` is on it, 0 to 1. A sensitivity: every step the same share faster.
fn slider_at(i: usize, value: f32) -> f32 {
    if i == STEADY {
        return ((value - STEADIEST) / (1.0 - STEADIEST)).clamp(0.0, 1.0);
    }
    if i == PHONE {
        return ((value - SHORTEST) / (LONGEST - SHORTEST)).clamp(0.0, 1.0);
    }
    if of_vehicle(SPEED, i).is_some() {
        return ((value - crate::steering::SLOWEST) / (1.0 - crate::steering::SLOWEST)).clamp(0.0, 1.0);
    }
    if i == OPACITY {
        return ((value - FAINTEST) / (1.0 - FAINTEST)).clamp(0.0, 1.0);
    }
    ((value / SLOWEST).ln() / (FASTEST / SLOWEST).ln()).clamp(0.0, 1.0)
}

fn slider_value(i: usize, at: f32) -> f32 {
    if i == STEADY {
        return ((STEADIEST + (1.0 - STEADIEST) * at.clamp(0.0, 1.0)) * 100.0).round() / 100.0;
    }
    if i == PHONE {
        return (SHORTEST + (LONGEST - SHORTEST) * at.clamp(0.0, 1.0)).round();
    }
    if of_vehicle(SPEED, i).is_some() {
        let slowest = crate::steering::SLOWEST;
        return ((slowest + (1.0 - slowest) * at.clamp(0.0, 1.0)) * 100.0).round() / 100.0;
    }
    if i == OPACITY {
        return ((FAINTEST + (1.0 - FAINTEST) * at.clamp(0.0, 1.0)) * 100.0).round() / 100.0;
    }
    let value = SLOWEST * (FASTEST / SLOWEST).powf(at.clamp(0.0, 1.0));
    (value * 1e5).round() / 1e5
}

fn slider_text(i: usize, value: f32) -> String {
    match i {
        _ if i == STEADY || i == OPACITY || of_vehicle(SPEED, i).is_some() => tr!("percent", value = format!("{:.0}", value * 100.0)),
        PHONE => format!("{value:.0}"),
        _ => format!("{:.2}", value * 1000.0),
    }
}

/// What the panel shows.
#[derive(Clone, Default)]
struct Scene {
    tab: usize,
    binds: Arc<Vec<Bind>>,
    search: String,
    /// The search has the keyboard.
    typing: bool,
    scroll: f32,
    /// The scroll of the tabs that are not shown.
    kept: [f32; TABS],
    /// The only section shown, by its place in [`SECTIONS`]; `None`: all.
    section: Option<usize>,
    /// The binding picked, or [`Scene::binds`]' length for "Reset all".
    picked: usize,
    /// Which of the picked binding's keys; `None`: the row as a whole.
    slot: Option<usize>,
    /// The setting picked on the mouse's tab.
    setting: usize,
    under: Option<Spot>,
    /// The key of the keyboard clicked, by its place in [`keyboard::caps`]; it stays until clicked again.
    key: Option<usize>,
    /// The binding clicked in what is on that key: lit while it stays the one picked.
    flagged: Option<usize>,
    /// The binding a key is awaited for, and which of its keys.
    waiting: Option<(usize, usize)>,
    /// The question that is open; nothing else on the panel but its title and cross answers then.
    removal: Option<Removal>,
    /// "Reset all" was pressed once.
    asking: bool,
    note: Option<Note>,
    /// Each slider's value.
    values: [f32; SETTINGS],
    /// What is chosen of each setting's [`choices`].
    chosen: [usize; SETTINGS],
    /// What the LAB's analog keyboard found (`crate::native::lab_analog_state`).
    lab_state: u32,
    /// Where the player put the panel: shares of the room left around it.
    place: Option<[f32; 2]>,
    /// The key changes asked about, and the version the file goes to once answered.
    cards: Vec<Card>,
    to: String,
    /// The card picked, or [`Scene::cards`]' length for Apply and one more for Ask me later.
    card: usize,
    /// The game's options the warning page is about.
    warned: Vec<Unsupported>,
    /// The languages there are, and the place of the menu's.
    languages: Vec<i18n::Choice>,
    language: usize,
    /// Optional lock-free VRAM usage / budget readout for the panel header (`#5092`).
    vram: Option<larp_gpu::cardmem_observed::HeaderVram>,
}

impl Scene {
    /// Whether `bind` is in the list, and on the keyboard.
    fn lists(&self, bind: &Bind) -> bool {
        self.section.is_none_or(|s| bind.section == SECTIONS[s]) && search::matches(bind, &self.search)
    }

    fn lines(&self) -> Vec<Line> {
        let mut lines = Vec::new();
        for (s, section) in SECTIONS.iter().enumerate() {
            let before = lines.len();
            let rows = (0..self.binds.len()).filter(|&i| self.binds[i].section == *section && self.lists(&self.binds[i]));
            lines.extend(rows.map(Line::Bind));
            if lines.len() > before {
                lines.insert(before, Line::Head(s));
            }
        }
        if self.search.is_empty() && self.section.is_none() && !lines.is_empty() {
            lines.push(Line::ResetAll);
        }
        lines
    }

    /// Each line with where it begins, from the list's top unscrolled.
    fn placed(&self) -> Vec<(Line, f32)> {
        let mut y = 0.0;
        self.lines()
            .into_iter()
            .map(|line| {
                let at = y;
                y += line.height();
                (line, at)
            })
            .collect()
    }

    /// What scrolls on the tab: the list, or the settings.
    fn view(&self) -> Rect {
        match self.tab {
            0 => LIST,
            CHANGES_PAGE | WARN_PAGE => CHANGES_LIST,
            _ => (0.0, settings_top(self.tab), WIDTH, settings_end(self.tab)),
        }
    }

    /// How far down the tab scrolls.
    fn furthest(&self) -> f32 {
        if self.tab == PHONE_PAGE || self.tab == WARN_PAGE {
            return 0.0;
        }
        let view = self.view();
        let long: f32 = if self.tab == 0 {
            self.lines().iter().map(|l| l.height()).sum()
        } else if self.tab == CHANGES_PAGE {
            self.cards.iter().map(card_height).sum()
        } else {
            settings_of(self.tab).map(|s| top_on(self.tab, s) + ROW_OF_SETTING - SETTINGS_TOP).fold(0.0, f32::max)
        };
        (long - (view.3 - view.1)).max(0.0)
    }

    fn scroll_to(&mut self, at: f32) {
        self.scroll = if self.tab == PHONE_PAGE {
            // Its settings are in the middle of the mouse's tab: that far down it always is.
            setting_top(PHONE) - 10.0 - settings_top(self.tab)
        } else {
            at.clamp(0.0, self.furthest())
        };
    }

    /// The scroll bar's thumb; `None` when everything fits.
    fn thumb(&self) -> Option<Rect> {
        let view = self.view();
        let (shown, furthest) = (view.3 - view.1, self.furthest());
        (furthest > 0.0).then(|| {
            let high = (shown * shown / (shown + furthest)).max(40.0);
            let y = view.1 + (shown - high) * self.scroll / furthest;
            // The settings are wider than the list.
            let x = match self.tab {
                0 => 570.0,
                CHANGES_PAGE => CHANGES_LIST.2 - 10.0,
                _ => 589.0,
            };
            (x, y, x + 8.0, y + high)
        })
    }

    fn spot(&self, at: (f32, f32)) -> Option<Spot> {
        if !inside((0.0, 0.0, width(self.tab), height(self.tab)), at) {
            return None;
        }
        if inside(close_rect(self.tab), at) {
            return Some(Spot::Close);
        }
        if at.1 < 58.0 {
            return Some(Spot::Title);
        }
        if self.removal.is_some() {
            let answer = ANSWERS.iter().position(|r| inside(*r, at));
            return Some(answer.map_or(Spot::Blank, |n| Spot::Answer(n == 0)));
        }
        if self.tab < TABS
            && let Some(i) = (0..TABS).find(|&i| inside(tab_rect(i), at))
        {
            return Some(Spot::Tab(i));
        }
        Some(match self.tab {
            0 => self.spot_on_keys(at),
            CHANGES_PAGE => self.spot_on_changes(at),
            // Its OK closes the panel as Ask me later does.
            WARN_PAGE => if inside(WARN_OK, at) { Spot::Later } else { Spot::Blank },
            _ => self.spot_on_settings(at),
        })
    }

    /// Each card's top on the page, scrolled.
    fn card_tops(&self) -> Vec<f32> {
        let mut y = CHANGES_LIST.1 - self.scroll;
        self.cards
            .iter()
            .map(|card| {
                let top = y;
                y += card_height(card);
                top
            })
            .collect()
    }

    fn spot_on_changes(&self, at: (f32, f32)) -> Spot {
        if let Some(n) = CHANGES_ANSWERS.iter().position(|r| inside(*r, at)) {
            return if n == 0 { Spot::Apply } else { Spot::Later };
        }
        if !inside(CHANGES_LIST, at) {
            return Spot::Blank;
        }
        if self.thumb().is_some_and(|thumb| at.0 >= thumb.0 - 4.0) {
            return Spot::Bar;
        }
        for (i, top) in self.card_tops().into_iter().enumerate() {
            let card = &self.cards[i];
            if at.1 >= top && at.1 < top + card_height(card) {
                return match card_choices(card, top).iter().position(|r| inside(*r, at)) {
                    Some(n) => Spot::Pick(i, n == 0),
                    None => Spot::Card(i),
                };
            }
        }
        Spot::Blank
    }

    /// Scrolls so that the card picked shows.
    fn show_card(&mut self) {
        let Some(&top) = self.card_tops().get(self.card) else { return };
        let (top, bottom) = (top + self.scroll - CHANGES_LIST.1, top + self.scroll - CHANGES_LIST.1 + card_height(&self.cards[self.card]));
        let shown = CHANGES_LIST.3 - CHANGES_LIST.1;
        self.scroll_to(self.scroll.max(bottom - shown).min(top));
    }

    fn spot_on_settings(&self, at: (f32, f32)) -> Spot {
        if !inside(self.view(), at) {
            return Spot::Blank;
        }
        if self.thumb().is_some_and(|thumb| at.0 >= thumb.0 - 4.0) {
            return Spot::Bar;
        }
        let at = (at.0, at.1 + self.scroll);
        for i in settings_of(self.tab).filter(|&s| is_slider(s)) {
            if inside(slider_reset_rect(i), at) {
                return Spot::SliderReset(i);
            }
            // A little beyond its ends too.
            let r = slider_rect(i);
            if inside((r.0 - 14.0, r.1, r.2 + 14.0, r.3), at) {
                return Spot::Slider(i);
            }
        }
        if settings_of(self.tab).any(|s| s == LANG) && inside(language_rect(self.tab), at) {
            return Spot::Language(inside(language_arrows(self.tab)[0], at));
        }
        for s in settings_of(self.tab) {
            let n = choices(s).len();
            if let Some(i) = (0..n).find(|&i| inside(choice_rect(s, i, n), at)) {
                return Spot::Choice(s, i);
            }
        }
        let on = settings_of(self.tab).find(|&s| (top_on(self.tab, s)..top_on(self.tab, s) + ROW_OF_SETTING).contains(&at.1));
        on.map_or(Spot::Blank, Spot::Setting)
    }

    fn spot_on_keys(&self, at: (f32, f32)) -> Spot {
        if !self.search.is_empty() && inside(CLEAR, at) {
            return Spot::ClearSearch;
        }
        if inside(SEARCH, at) {
            return Spot::Search;
        }
        if let Some(i) = (0..CHIPS).find(|&i| inside(chip_rect(i), at)) {
            return Spot::Chip(i);
        }
        if at.0 >= WIDTH {
            if let Some(cap) = self.key.and_then(|k| keyboard::caps().get(k)) {
                let uses = keyboard::uses(self);
                let entries = keyboard::entries(self, &keyboard::on(cap, &uses));
                let found = (0..entries.len()).find(|&n| inside(keyboard::entry_rect(n), at));
                if let Some(bind) = found.and_then(|n| entries[n].bind) {
                    return Spot::Detail(bind);
                }
            }
            return keyboard::caps().iter().position(|c| inside(c.at, at)).map_or(Spot::Blank, Spot::Cap);
        }
        if !inside(LIST, at) {
            return Spot::Blank;
        }
        if at.0 >= ROWS_RIGHT {
            return if self.thumb().is_some() { Spot::Bar } else { Spot::Blank };
        }
        let y = at.1 - LIST.1 + self.scroll;
        match self.placed().into_iter().find(|(l, top)| y >= *top && y < top + l.height()) {
            None | Some((Line::Head(_), _)) => Spot::Blank,
            Some((Line::ResetAll, _)) => Spot::ResetAll,
            Some((Line::Bind(i), top)) => match row_buttons(top + LIST.1 - self.scroll).iter().position(|r| inside(*r, at)) {
                Some(0) => Spot::Default(i),
                Some(_) => Spot::Unbind(i),
                None => {
                    let y = top + LIST.1 - self.scroll;
                    let slot = (0..slots(&self.binds[i])).find(|&n| inside(slot_rect(y, n), at));
                    slot.map_or(Spot::Bind(i), |n| Spot::Slot(i, n))
                }
            },
        }
    }

    /// What the arrows go through, in order: [`Scene::picked`]'s values.
    fn pickable(&self) -> Vec<usize> {
        self.lines()
            .into_iter()
            .filter_map(|l| match l {
                Line::Head(_) => None,
                Line::Bind(i) => Some(i),
                Line::ResetAll => Some(self.binds.len()),
            })
            .collect()
    }

    /// Scrolls so that the setting picked shows, and its group's heading if that is right above.
    fn show_setting(&mut self) {
        let top = top_on(self.tab, self.setting);
        let head = if GROUPS.iter().any(|g| g.0 == self.setting) { HEAD_OF_GROUP } else { 0.0 };
        let (least, most) = (top + ROW_OF_SETTING - SETTINGS_END, top - head - 10.0 - SETTINGS_TOP);
        self.scroll_to(self.scroll.max(least).min(most));
    }

    /// Scrolls so that the line picked shows, and its section's name if that is right above.
    fn show_picked(&mut self) {
        let placed = self.placed();
        let wanted = if self.picked < self.binds.len() { Line::Bind(self.picked) } else { Line::ResetAll };
        let Some(n) = placed.iter().position(|(l, _)| *l == wanted) else { return };
        let (line, y) = placed[n];
        let top = if n > 0 && matches!(placed[n - 1].0, Line::Head(_)) { placed[n - 1].1 } else { y };
        if top < self.scroll {
            self.scroll_to(top);
        } else if y + line.height() > self.scroll + LIST.3 - LIST.1 {
            self.scroll_to(y + line.height() - (LIST.3 - LIST.1));
        }
    }
}

/// The panel on a client area: its scale and its corner, in pixels.
#[derive(Clone, Copy)]
struct Geo {
    k: f32,
    x: f32,
    y: f32,
}

/// `tab`: the one shown.
fn geo((w, h): (f32, f32), place: Option<[f32; 2]>, tab: usize) -> Geo {
    let (wide, high) = room(tab);
    let k = (h / 1080.0).min(w / (WIDE + 40.0)).max(0.1);
    let room = ((w - wide * k).max(0.0), (h - high * k).max(0.0));
    // At the right of the middle 16:9: at the edge of a very wide screen it would be far off.
    let (x, y) = match place {
        Some([x, y]) => (room.0 * x, room.1 * y),
        None => (w / 2.0 + w.min(h * 16.0 / 9.0) / 2.0 - (wide + 40.0) * k, room.1 / 2.0),
    };
    Geo { k, x: x.clamp(0.0, room.0).round(), y: y.clamp(0.0, room.1).round() }
}

/// What the mouse does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Move,
    Press(u8),
    Release(u8),
    /// Up positive, as `WM_MOUSEWHEEL` counts.
    Wheel(i32),
    /// The window lost the focus.
    Lost,
}

/// The mouse did `act` at `at` of a client area of `size` pixels.
#[derive(Clone, Copy, Debug)]
struct Event {
    act: Act,
    at: (f32, f32),
    size: (f32, f32),
}

/// What the left button holds.
#[derive(Clone, Copy, Debug)]
enum Drag {
    /// The panel, at this place in it (pixels).
    Panel(f32, f32),
    /// The thumb, at this height in it.
    Bar(f32),
    Slider(usize),
    Close,
    /// Ask me later, on the key changes page.
    Later,
}

struct Wait {
    /// What was down as the wait began is not the new key.
    ignored: Vec<u8>,
    since: Instant,
    /// Shift, Ctrl or Alt went down: the key, or held with the one to come.
    modifier: Option<u8>,
}

#[derive(Default)]
struct Panel {
    open: bool,
    scene: Scene,
    wait: Option<Wait>,
    asked: Option<Instant>,
    read: Option<Instant>,
    drag: Option<Drag>,
    held: u32,
    keys: Vec<u8>,
    repeat: Option<(u32, Instant)>,
    /// The press that closed the panel, kept from the title until let go.
    closing: u32,
    /// The saved place has been read.
    placed: bool,
    /// The first poll: the key changes page waits a moment after it.
    since: Option<Instant>,
}

static PANEL: Mutex<Option<Panel>> = Mutex::new(None);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());
/// The panel has the mouse.
static OPEN: AtomicBool = AtomicBool::new(false);
/// What to paint, numbered; `None`: nothing.
static SHOWN: Mutex<(u64, Option<Scene>)> = Mutex::new((0, None));

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The panel as the overlay shows it on a `width` by `height` output.
pub struct Shown {
    pub number: u64,
    pub left: i32,
    pub top: i32,
    /// `None`: as painted for the number asked with.
    pub picture: Option<Picture>,
}

/// `drawn`: the number of what is on the screen now, 0 for nothing.
pub fn shown(drawn: u64, width: u32, height: u32) -> Option<Shown> {
    let (number, mut scene) = {
        let shown = lock(&SHOWN);
        (shown.0, shown.1.clone()?)
    };
    if scene.vram.is_none() {
        scene.vram = larp_gpu::cardmem_observed::header_vram();
    }
    let geo = geo((width as f32, height as f32), scene.place, scene.tab);
    let picture = if drawn == number { None } else { Some(paint::paint(&scene, geo.k)?) };
    Some(Shown { number, left: geo.x as i32, top: geo.y as i32, picture })
}

/// A message of the title's window while the panel is open: the mouse is the panel's alone.
pub fn window_message(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize> {
    /// The buttons whose press the panel took, a bit each.
    static TAKEN: AtomicU32 = AtomicU32::new(0);
    static LAST: Mutex<(f32, f32)> = Mutex::new((-1.0, -1.0));
    if !OPEN.load(Relaxed) {
        give_back_cursor();
        return None;
    }
    let act = match message {
        wm::WM_SETCURSOR if (lparam & 0xFFFF) as u32 == wm::HTCLIENT => {
            show_cursor();
            // SAFETY: plain Win32 calls on the window's thread; a system cursor.
            unsafe { wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW)) };
            return Some(1);
        }
        wm::WM_KILLFOCUS => Act::Lost,
        wm::WM_MOUSEMOVE => Act::Move,
        wm::WM_MOUSEWHEEL => Act::Wheel(i32::from((wparam >> 16) as u16 as i16)),
        _ => match mnk::panel_button(message, wparam, lparam)? {
            (vk, true) => Act::Press(vk),
            (vk, false) => Act::Release(vk),
        },
    };
    let mut rect = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    // SAFETY: a plain query on the window's thread.
    unsafe { wm::GetClientRect(hwnd, &mut rect) };
    // The wheel's place is the screen's, so it is taken from the last move.
    if !matches!(act, Act::Wheel(_) | Act::Lost) {
        *lock(&LAST) = (f32::from(lparam as u16 as i16), f32::from((lparam >> 16) as u16 as i16));
    }
    mouse(act, *lock(&LAST), (rect.right.max(1) as f32, rect.bottom.max(1) as f32));
    match act {
        Act::Lost => None,
        Act::Press(vk) => {
            TAKEN.fetch_or(1 << vk, Relaxed);
            Some(0)
        }
        // One pressed before the panel opened is the window's to hear of.
        Act::Release(vk) => (TAKEN.fetch_and(!(1 << vk), Relaxed) & (1 << vk) != 0).then_some(0),
        Act::Move | Act::Wheel(_) => Some(0),
    }
}

/// How many times the panel raised the window thread's cursor count ([`show_cursor`]), to take back on close.
static CURSOR_RAISED: AtomicU32 = AtomicU32::new(0);

/// Shows the cursor while the panel is open. A launcher may hide it with `ShowCursor(FALSE)` (larp-more-better
/// 0.8 does), and then the arrow set over the panel is not drawn. On the window's thread: the count is that
/// thread's.
fn show_cursor() {
    // SAFETY: plain Win32 calls on the window's thread.
    unsafe {
        let mut count = wm::ShowCursor(1);
        let mut raised = 1;
        while count < 0 && raised < 64 {
            count = wm::ShowCursor(1);
            raised += 1;
        }
        // It showed already: the one raise is taken back.
        if count > 0 && raised == 1 {
            wm::ShowCursor(0);
            raised = 0;
        }
        CURSOR_RAISED.fetch_add(raised, Relaxed);
    }
}

/// Lowers the window thread's cursor count again by what [`show_cursor`] raised it, once the panel is closed.
fn give_back_cursor() {
    let raised = CURSOR_RAISED.swap(0, Relaxed);
    for _ in 0..raised {
        // SAFETY: a plain Win32 call on the window's thread.
        unsafe { wm::ShowCursor(0) };
    }
}

/// The mouse did `act` at `at` of the title's client area, `size` pixels large. The next poll acts on it.
pub fn mouse(act: Act, at: (f32, f32), size: (f32, f32)) {
    let event = Event { act, at, size };
    let mut events = lock(&EVENTS);
    match events.last_mut() {
        Some(last) if act == Act::Move && last.act == Act::Move => *last = event,
        _ => events.push(event),
    }
}

pub fn is_open() -> bool {
    OPEN.load(Relaxed)
}

/// A poll with no input but the menu's key (`key`: it is down) and the mouse ([`mouse`]).
pub fn turn(key: bool) {
    poll(if key { TOGGLE } else { 0 }, &[]);
}

/// The panel's share of a poll of the input: `held`, the menu's actions; `keys`, the keyboard's.
/// Whether the title gets nothing of this poll.
pub(crate) fn poll(held: u32, keys: &[u8]) -> bool {
    let mut panel = lock(&PANEL);
    let events = std::mem::take(&mut *lock(&EVENTS));
    panel.get_or_insert_default().step(held, keys, &events, Instant::now())
}

/// Every pad's B.
const PADS_BACK: u32 = SCRIPT_BACK | (((1 << BACK_PADS) - 1) * PAD_BACK);

impl Panel {
    fn step(&mut self, held: u32, keys: &[u8], events: &[Event], now: Instant) -> bool {
        // B on any pad and Escape are one Back.
        let held = (held & !PADS_BACK) | if held & PADS_BACK != 0 { BACK } else { 0 };
        let pressed = held & !self.held;
        let fresh: Vec<u8> = keys.iter().copied().filter(|k| !self.keys.contains(k)).collect();
        self.held = held;
        self.keys = keys.to_vec();
        if pressed & TOGGLE != 0 {
            if self.open {
                self.close(TOGGLE);
            } else {
                self.open();
            }
            return true;
        }
        if !self.open {
            let since = *self.since.get_or_insert(now);
            if now.duration_since(since) > CHANGES_AFTER
                && let Some((cards, to)) = keychanges::take()
            {
                self.open_changes(cards, to);
                return true;
            }
            if now.duration_since(since) > CHANGES_AFTER
                && let Some(list) = gamesettings::take_new()
            {
                self.open_warning(list);
                return true;
            }
            self.closing &= held;
            return self.closing != 0;
        }
        let mut changed = false;
        for event in events {
            changed |= self.mouse(*event, now);
            if !self.open {
                return true;
            }
        }
        if self.wait.is_some() {
            changed |= self.wait_for_key(pressed, keys, &fresh, now);
        } else {
            let act = self.repeated(pressed, held, now);
            if act != 0 || !fresh.is_empty() {
                changed = true;
                self.typed(act, &fresh, now);
                if !self.open {
                    return true;
                }
            }
        }
        if self.asked.is_some_and(|t| now.duration_since(t) > ASK_FOR) {
            self.asked = None;
            changed = true;
        }
        if self.wait.is_none() && self.read.is_none_or(|t| now.duration_since(t) > REREAD) {
            changed |= self.reread(now);
        }
        if changed {
            self.show();
        }
        true
    }

    fn open(&mut self) {
        if !std::mem::replace(&mut self.placed, true) {
            self.scene.place = saved_place();
            if crate::native::phone_only() {
                self.scene.tab = PHONE_PAGE;
                self.scene.setting = PHONE;
                self.scene.scroll_to(0.0);
            }
        }
        if self.scene.tab == CHANGES_PAGE || self.scene.tab == WARN_PAGE {
            // Asked about at the start, and put off: the keys' tab now.
            self.scene.tab = 0;
            self.scene.scroll_to(self.scene.kept[0]);
        }
        i18n::refresh();
        (self.scene.languages, self.scene.language) = i18n::choices();
        self.open = true;
        self.closing = 0;
        self.scene.note = None;
        self.scene.under = None;
        self.reread(Instant::now());
        lock(&EVENTS).clear();
        OPEN.store(true, Relaxed);
        self.show();
        tracing::info!(tab = self.scene.tab, "native panel: opened");
    }

    /// Opens on the key changes page, with `cards` to answer, which bring the file to version `to`.
    fn open_changes(&mut self, cards: Vec<Card>, to: String) {
        self.open();
        self.scene.kept[0] = self.scene.scroll;
        (self.scene.tab, self.scene.cards, self.scene.to, self.scene.card) = (CHANGES_PAGE, cards, to, 0);
        self.scene.scroll = 0.0;
        self.show();
    }

    /// Opens on the warning about the game's options in `list`.
    fn open_warning(&mut self, list: Vec<Unsupported>) {
        self.open();
        self.scene.kept[0] = self.scene.scroll;
        (self.scene.tab, self.scene.warned) = (WARN_PAGE, list);
        self.scene.scroll = 0.0;
        self.show();
    }

    /// `by`: the actions whose press it was, which stay the panel's until let go.
    fn close(&mut self, by: u32) {
        self.let_go();
        self.open = false;
        OPEN.store(false, Relaxed);
        self.stop_waiting();
        (self.scene.removal, self.scene.typing) = (None, false);
        (self.asked, self.repeat) = (None, None);
        self.closing = self.held & by;
        let mut shown = lock(&SHOWN);
        *shown = (shown.0 + 1, None);
        tracing::info!(by, "native panel: closed");
    }

    fn show(&mut self) {
        self.scene.asking = self.asked.is_some();
        let mut shown = lock(&SHOWN);
        *shown = (shown.0 + 1, Some(self.scene.clone()));
    }

    /// The files' present values; whether any is new.
    fn reread(&mut self, now: Instant) -> bool {
        self.read = Some(now);
        let mut changed = false;
        let rows = if self.scene.tab == PHONE_PAGE { Vec::new() } else { binds::rows() };
        if rows.len() != self.scene.binds.len() || !rows.iter().zip(self.scene.binds.iter()).all(|(a, b)| a.same(b)) {
            self.scene.binds = Arc::new(rows);
            self.list_changed();
            changed = true;
        }
        let steer = mnk::steer();
        let mut chosen = [0; SETTINGS];
        chosen[MODE] = usize::from(!mnk::phone_touch());
        // None of them, if it is another.
        chosen[DOT] = DOTS.iter().position(|&c| c == mnk::phone_dot()).unwrap_or(DOTS.len());
        chosen[INVERT] = usize::from(mnk::invert_y());
        chosen[AIM_TOGGLE] = usize::from(mnk::aim_toggle());
        chosen[INTERACT_TOGGLE] = usize::from(mnk::interact_toggle());
        chosen[ANALOG] = usize::from(mnk::lab_analog());
        for (n, s) in steer.iter().enumerate() {
            chosen[WHEN[n]] = usize::from(s.always);
            if let Some(lean) = chosen.get_mut(LEAN[n]) {
                *lean = usize::from(s.lean);
            }
            if let Some(axes) = chosen.get_mut(AXES[n]) {
                *axes = usize::from(s.yaw);
            }
            if let Some(flip) = chosen.get_mut(FLIP[n]) {
                *flip = usize::from(s.invert);
            }
            chosen[BEHIND[n]] = usize::from(s.returns);
        }
        changed |= std::mem::replace(&mut self.scene.chosen, chosen) != chosen;
        let lab_state = crate::native::lab_analog_state();
        changed |= std::mem::replace(&mut self.scene.lab_state, lab_state) != lab_state;
        if !matches!(self.drag, Some(Drag::Slider(_))) {
            let mouse = mnk::aim_sensitivity();
            let mut values = [0.0; SETTINGS];
            values[MOUSE] = mouse;
            values[SCOPE] = mnk::scope_sensitivity().unwrap_or(mouse);
            values[STEADY] = mnk::steady_aim();
            values[PHONE] = mnk::phone_step();
            values[OPACITY] = mnk::phone_opacity();
            for (n, s) in steer.iter().enumerate() {
                values[SPEED[n]] = s.speed;
            }
            changed |= std::mem::replace(&mut self.scene.values, values) != values;
        }
        changed
    }

    /// What is picked is in the list, and it is not scrolled past its end.
    fn list_changed(&mut self) {
        let pickable = self.scene.pickable();
        if !pickable.contains(&self.scene.picked) {
            self.scene.picked = pickable.first().copied().unwrap_or(0);
        }
        self.scene.scroll_to(self.scene.scroll);
    }

    fn mouse(&mut self, event: Event, now: Instant) -> bool {
        let geo = geo(event.size, self.scene.place, self.scene.tab);
        let at = ((event.at.0 - geo.x) / geo.k, (event.at.1 - geo.y) / geo.k);
        match event.act {
            Act::Lost => {
                self.let_go();
                self.stop_waiting();
                true
            }
            Act::Move => {
                match self.drag {
                    Some(Drag::Panel(x, y)) => {
                        let (wide, high) = room(self.scene.tab);
                        let share = |at: f32, room: f32| if room > 0.0 { (at / room).clamp(0.0, 1.0) } else { 0.0 };
                        self.scene.place = Some([
                            share(event.at.0 - x, event.size.0 - wide * geo.k),
                            share(event.at.1 - y, event.size.1 - high * geo.k),
                        ]);
                    }
                    Some(Drag::Bar(grip)) => self.drag_bar(at.1 - grip),
                    Some(Drag::Slider(i)) => self.slide(i, at.0),
                    Some(Drag::Close | Drag::Later) | None => return self.point(at),
                }
                true
            }
            Act::Wheel(delta) => {
                if let Some(slot) = self.scene.waiting {
                    let binds = self.binds_here(at, slot);
                    if binds {
                        self.give(if delta > 0 { WHEEL_UP } else { WHEEL_DOWN });
                    }
                    return binds;
                }
                if self.scene.furthest() == 0.0 || self.scene.removal.is_some() || self.scene.spot(at).is_none() {
                    return false;
                }
                // Three rows a notch.
                self.scene.scroll_to(self.scene.scroll - delta as f32 / 120.0 * 3.0 * 38.0);
                self.point(at);
                true
            }
            Act::Press(vk) => {
                self.point(at);
                if let Some(slot) = self.scene.waiting {
                    // The left button picks another key too, so it is one only on the row that
                    // waits or off the panel.
                    if vk != LMB || self.binds_here(at, slot) {
                        self.give(vk);
                        return true;
                    }
                    self.stop_waiting();
                }
                if vk == LMB
                    && let Some(spot) = self.scene.spot(at)
                {
                    self.press(spot, at, (event.at.0 - geo.x, event.at.1 - geo.y), now);
                }
                // The right one takes the key under it off.
                if vk == RMB
                    && let Some(Spot::Slot(i, n)) = self.scene.spot(at)
                    && self.scene.binds.get(i).is_some_and(|row| n < row.keys.len())
                {
                    self.remove(i, Some(n));
                }
                true
            }
            Act::Release(LMB) => {
                let close = match self.drag {
                    Some(Drag::Close) => self.scene.spot(at) == Some(Spot::Close),
                    Some(Drag::Later) => self.scene.spot(at) == Some(Spot::Later),
                    _ => false,
                };
                self.let_go();
                if close {
                    // Only now: a button still down would be the title's the moment the panel is gone.
                    self.close(0);
                }
                true
            }
            Act::Release(_) => false,
        }
    }

    /// Whether the left button and the wheel are keys to bind at `at`, key `slot` of `row` awaited.
    fn binds_here(&self, at: (f32, f32), (row, slot): (usize, usize)) -> bool {
        match self.scene.spot(at) {
            None => true,
            Some(Spot::Bind(i)) => i == row,
            Some(Spot::Slot(i, n)) => (i, n) == (row, slot),
            Some(_) => false,
        }
    }

    /// The mouse is at `at`: what it is on is picked. Whether that is new.
    fn point(&mut self, at: (f32, f32)) -> bool {
        let under = self.scene.spot(at);
        if under == self.scene.under {
            return false;
        }
        self.scene.under = under;
        if self.scene.waiting.is_none() {
            match under {
                Some(Spot::Bind(i) | Spot::Default(i) | Spot::Unbind(i)) => (self.scene.picked, self.scene.slot) = (i, None),
                Some(Spot::Slot(i, n)) => (self.scene.picked, self.scene.slot) = (i, Some(n)),
                Some(Spot::ResetAll) => self.scene.picked = self.scene.binds.len(),
                Some(Spot::Answer(yes)) => {
                    if let Some(r) = &mut self.scene.removal {
                        r.yes = yes;
                    }
                }
                Some(Spot::Slider(s) | Spot::SliderReset(s) | Spot::Setting(s) | Spot::Choice(s, _)) => self.scene.setting = s,
                Some(Spot::Language(_)) => self.scene.setting = LANG,
                Some(Spot::Card(i) | Spot::Pick(i, _)) => self.scene.card = i,
                Some(Spot::Apply) => self.scene.card = self.scene.cards.len(),
                Some(Spot::Later) => self.scene.card = self.scene.cards.len() + 1,
                _ => {}
            }
        }
        self.unflag();
        true
    }

    /// The binding clicked in what is on a key is lit only while it is still the one picked.
    fn unflag(&mut self) {
        if self.scene.flagged.is_some_and(|f| f != self.scene.picked) {
            self.scene.flagged = None;
        }
    }

    /// The left button went down on `spot`: `at` in the panel's measures, `grip` in pixels.
    fn press(&mut self, spot: Spot, at: (f32, f32), grip: (f32, f32), now: Instant) {
        if spot != Spot::ResetAll {
            self.asked = None;
        }
        if !matches!(spot, Spot::Title | Spot::Bar) {
            self.scene.typing = spot == Spot::Search || spot == Spot::ClearSearch && self.scene.typing;
        }
        match spot {
            Spot::Title => self.drag = Some(Drag::Panel(grip.0, grip.1)),
            Spot::Close => self.drag = Some(Drag::Close),
            Spot::Language(back) => self.turn_language(back),
            Spot::Tab(i) => self.turn_to(i),
            Spot::ClearSearch => {
                self.scene.search.clear();
                self.list_changed();
            }
            Spot::Chip(chip) => {
                self.scene.search.clear();
                self.scene.section = chip.checked_sub(1);
                self.scene.scroll = 0.0;
                self.list_changed();
            }
            Spot::Slot(i, n) => self.wait_for(i, n, now),
            Spot::Default(i) => self.to_default(i),
            Spot::Unbind(i) => self.remove(i, None),
            Spot::Answer(yes) => self.answer(yes),
            Spot::ResetAll => self.reset_all(now),
            Spot::Bar => {
                let Some(thumb) = self.scene.thumb() else { return };
                let grip = if at.1 >= thumb.1 && at.1 < thumb.3 { at.1 - thumb.1 } else { (thumb.3 - thumb.1) / 2.0 };
                self.drag = Some(Drag::Bar(grip));
                self.drag_bar(at.1 - grip);
            }
            Spot::Slider(i) => {
                self.drag = Some(Drag::Slider(i));
                self.slide(i, at.0);
            }
            Spot::SliderReset(i) => self.reset_slider(i),
            Spot::Choice(setting, i) => self.choose(setting, i),
            Spot::Cap(i) => {
                self.scene.key = if self.scene.key == Some(i) { None } else { Some(i) };
                self.scene.flagged = None;
            }
            Spot::Detail(i) => {
                self.scene.flagged = Some(i);
                (self.scene.picked, self.scene.slot) = (i, None);
                self.scene.show_picked();
            }
            Spot::Pick(i, new) => self.pick(i, new),
            Spot::Apply => self.apply_changes(),
            Spot::Later => self.drag = Some(Drag::Later),
            Spot::Bind(_) | Spot::Search | Spot::Setting(_) | Spot::Card(_) | Spot::Blank => {}
        }
    }

    /// The left button is up: what it dragged is saved.
    fn let_go(&mut self) {
        match self.drag.take() {
            Some(Drag::Panel(..)) => {
                if let Some(place) = self.scene.place {
                    save_place(place);
                }
            }
            Some(Drag::Slider(i)) => self.set_slider(i, self.scene.values[i]),
            Some(Drag::Bar(_) | Drag::Close | Drag::Later) | None => {}
        }
    }

    fn drag_bar(&mut self, top: f32) {
        if let Some(thumb) = self.scene.thumb() {
            let view = self.scene.view();
            let room = view.3 - view.1 - (thumb.3 - thumb.1);
            self.scene.scroll_to((top - view.1) / room * self.scene.furthest());
        }
    }

    fn slide(&mut self, i: usize, x: f32) {
        let r = slider_rect(i);
        self.scene.values[i] = slider_value(i, (x - r.0) / (r.2 - r.0));
    }

    /// The menu in the language before or after this one, from now on.
    fn turn_language(&mut self, back: bool) {
        // One a press: held, it would go round and round.
        self.repeat = None;
        let n = self.scene.languages.len();
        if n < 2 {
            return;
        }
        let to = (self.scene.language + if back { n - 1 } else { 1 }) % n;
        if let Err(e) = save_option(LANGUAGE, &self.scene.languages[to].tag, "The menu's language.") {
            tracing::warn!(error = %e, "the menu's language was not saved");
            self.scene.note = Some(tr!("note-not-saved", error = e.to_string()).into());
            return;
        }
        i18n::refresh();
        (self.scene.languages, self.scene.language) = i18n::choices();
        self.saved(Ok(tr!("note-saved")));
    }

    fn turn_to(&mut self, tab: usize) {
        self.scene.kept[self.scene.tab] = self.scene.scroll;
        self.scene.tab = tab;
        self.scene.scroll_to(self.scene.kept[tab]);
        if tab != 0 && !settings_of(tab).any(|s| s == self.scene.setting) {
            self.scene.setting = settings_of(tab).next().unwrap_or(0);
        }
        self.scene.note = None;
        self.scene.typing = false;
        self.asked = None;
    }

    /// The actions pressed now, with a held direction's repeats.
    fn repeated(&mut self, pressed: u32, held: u32, now: Instant) -> u32 {
        const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
        let new = pressed & DIRECTIONS;
        if new != 0 {
            self.repeat = Some((new & new.wrapping_neg(), now + REPEAT_AFTER));
        } else if let Some((direction, at)) = self.repeat {
            if held & direction == 0 {
                self.repeat = None;
            } else if now >= at {
                self.repeat = Some((direction, now + REPEAT_EVERY));
                return pressed | direction;
            }
        }
        pressed
    }

    /// Keys and pad buttons with no binding awaited.
    fn typed(&mut self, act: u32, fresh: &[u8], now: Instant) {
        let keys_tab = self.scene.tab == 0;
        if let Some(r) = &mut self.scene.removal {
            if act & BACK != 0 {
                self.answer(false);
            } else if act & CONFIRM != 0 {
                let yes = r.yes;
                self.answer(yes);
            } else if act & (LEFT | RIGHT) != 0 {
                r.yes = act & LEFT != 0;
            }
            return;
        }
        if self.scene.tab == WARN_PAGE {
            if act & (BACK | CONFIRM) != 0 {
                self.close(act & (BACK | CONFIRM));
            }
            return;
        }
        if self.scene.tab == CHANGES_PAGE {
            self.typed_on_changes(act, fresh);
            return;
        }
        if act & BACK != 0 {
            let typing = std::mem::take(&mut self.scene.typing);
            if keys_tab && (typing || !self.scene.search.is_empty()) {
                self.scene.search.clear();
                self.list_changed();
                self.scene.show_picked();
            } else {
                self.close(BACK);
            }
            return;
        }
        // These two are the tabs' keys to the launchers' menus; here they are a page's.
        let page = i8::from(fresh.contains(&PAGE_DOWN)) - i8::from(fresh.contains(&PAGE_UP));
        if page != 0 {
            if keys_tab {
                self.turn_page(page);
            } else {
                // The setting a page on, or the last one that way.
                let all = settings_of(self.scene.tab).count();
                for _ in 0..8 {
                    let s = self.scene.setting;
                    let next = setting_from(self.scene.tab, s, if page > 0 { 1 } else { all - 1 });
                    if (row_of(next) > row_of(s)) == (page > 0) && next != s {
                        self.scene.setting = next;
                    }
                }
                self.scene.show_setting();
            }
            return;
        }
        if act & (PREV_PAGE | NEXT_PAGE) != 0 {
            let by = if act & PREV_PAGE != 0 { TABS - 1 } else { 1 };
            self.turn_to((self.scene.tab + by) % TABS);
            return;
        }
        if !keys_tab {
            self.typed_on_settings(act);
            return;
        }
        if self.scene.typing {
            if self.typed_search(fresh) {
                // It looks through every section.
                self.scene.section = None;
                self.scene.scroll = 0.0;
                self.list_changed();
            } else if act & (UP | DOWN | CONFIRM) != 0 {
                // To what it found.
                self.scene.typing = false;
                self.scene.show_picked();
            }
            return;
        }
        let pickable = self.scene.pickable();
        if pickable.is_empty() {
            return;
        }
        let n = pickable.iter().position(|&p| p == self.scene.picked).unwrap_or(0);
        let row = (self.scene.picked < self.scene.binds.len()).then_some(self.scene.picked);
        // The picked key, as the arrows go: up and down keep to the first or the second.
        let slot = |p: &Self| row.map_or(0, |i| p.scene.slot.unwrap_or(0).min(slots(&p.scene.binds[i]) - 1));
        if act & UP != 0 {
            self.scene.slot = Some(slot(self));
            self.scene.picked = pickable[(n + pickable.len() - 1) % pickable.len()];
            self.scene.show_picked();
        } else if act & DOWN != 0 {
            self.scene.slot = Some(slot(self));
            self.scene.picked = pickable[(n + 1) % pickable.len()];
            self.scene.show_picked();
        } else if act & CONFIRM != 0 {
            match row {
                Some(i) => self.wait_for(i, slot(self), now),
                None => self.reset_all(now),
            }
        } else if let Some(i) = row {
            if act & (LEFT | RIGHT) != 0 {
                let last = slots(&self.scene.binds[i]) - 1;
                self.scene.slot = Some(if act & LEFT != 0 { slot(self).saturating_sub(1) } else { (slot(self) + 1).min(last) });
            } else if act & RESET != 0 {
                self.to_default(i);
            }
        }
    }

    /// The key changes page: up and down through the cards and the two buttons below them, left and right through a
    /// card's answers or those buttons, Enter to answer.
    fn typed_on_changes(&mut self, act: u32, fresh: &[u8]) {
        let n = self.scene.cards.len();
        let card = self.scene.card.min(n + 1);
        if act & BACK != 0 {
            self.close(BACK);
            return;
        }
        let page = i8::from(fresh.contains(&PAGE_DOWN)) - i8::from(fresh.contains(&PAGE_UP));
        if page != 0 {
            self.scene.scroll_to(self.scene.scroll + f32::from(page) * (CHANGES_LIST.3 - CHANGES_LIST.1 - 60.0));
        } else if act & (UP | DOWN) != 0 {
            // From Ask me later up is the last card too.
            self.scene.card = match (act & UP != 0, card) {
                (true, c) if c >= n => n.saturating_sub(1),
                (true, c) => c.saturating_sub(1),
                (false, c) if c + 1 >= n => n,
                (false, c) => c + 1,
            };
            self.scene.show_card();
        } else if act & (LEFT | RIGHT) != 0 {
            if card < n {
                self.pick(card, act & LEFT != 0);
            } else {
                self.scene.card = if act & LEFT != 0 { n + 1 } else { n };
            }
        } else if act & CONFIRM != 0 {
            match card {
                c if c < n => self.pick(c, !self.scene.cards[c].new),
                c if c == n => self.apply_changes(),
                _ => self.close(CONFIRM),
            }
        }
    }

    fn pick(&mut self, i: usize, new: bool) {
        if let Some(card) = self.scene.cards.get_mut(i) {
            card.new = new;
            self.scene.card = i;
        }
    }

    /// The key changes as chosen go into the file; the keys' tab shows what came of it.
    fn apply_changes(&mut self) {
        let said = match keychanges::answer(&self.scene.cards, &self.scene.to) {
            Ok(said) => said,
            Err(said) => {
                self.scene.note = Some(said.into());
                return;
            }
        };
        self.scene.cards.clear();
        self.scene.tab = 0;
        self.scene.scroll_to(self.scene.kept[0]);
        self.scene.note = Some(said.into());
        self.reread(Instant::now());
    }

    /// The search's own keys; whether it changed.
    fn typed_search(&mut self, fresh: &[u8]) -> bool {
        let search = &mut self.scene.search;
        let before = search.len();
        for &vk in fresh {
            if vk == BACKSPACE {
                search.pop();
            } else if search.chars().count() < LONGEST_SEARCH
                && let Some(c) = search::typed(vk, &self.keys).filter(|c| *c != ' ' || before != 0)
            {
                search.push(c);
            }
        }
        search.len() != before
    }

    fn turn_page(&mut self, page: i8) {
        self.scene.scroll_to(self.scene.scroll + f32::from(page) * (LIST.3 - LIST.1 - 76.0));
        // What is picked comes along, or the next arrow would jump back.
        let top = self.scene.scroll;
        let first = self.scene.placed().into_iter().find_map(|(l, y)| match l {
            Line::Bind(i) if y >= top => Some(i),
            _ => None,
        });
        if let Some(i) = first {
            self.scene.picked = i;
        }
    }

    fn typed_on_settings(&mut self, act: u32) {
        let s = self.scene.setting;
        if act & UP != 0 {
            self.scene.setting = setting_from(self.scene.tab, s, settings_of(self.scene.tab).count() - 1);
            self.scene.show_setting();
        } else if act & DOWN != 0 {
            self.scene.setting = setting_from(self.scene.tab, s, 1);
            self.scene.show_setting();
        } else if act & (LEFT | RIGHT | CONFIRM) != 0 {
            let back = act & LEFT != 0;
            if s == LANG {
                self.turn_language(back);
            } else if !is_slider(s) {
                let n = choices(s).len();
                self.choose(s, (self.scene.chosen[s] + if back { n - 1 } else { 1 }) % n);
            } else if act & CONFIRM == 0 {
                let step = if back { -0.02 } else { 0.02 };
                self.set_slider(s, slider_value(s, slider_at(s, self.scene.values[s]) + step));
            }
        } else if act & RESET != 0 && is_slider(s) {
            self.reset_slider(s);
        }
    }

    fn set_slider(&mut self, i: usize, value: f32) {
        let value = match i {
            _ if of_vehicle(SPEED, i).is_some() => value.clamp(crate::steering::SLOWEST, 1.0),
            STEADY => value.clamp(STEADIEST, 1.0),
            PHONE => value.clamp(SHORTEST, LONGEST),
            OPACITY => value.clamp(FAINTEST, 1.0),
            _ => value.clamp(SLOWEST, FASTEST),
        };
        let shown = slider_text(i, value);
        if let Some(n) = of_vehicle(SPEED, i) {
            let done = mnk::set_steer_speed(n, value);
            self.saved(done.map(|_| match n {
                0 => tr!("note-steer-car", value = shown),
                1 => tr!("note-steer-boat", value = shown),
                2 => tr!("note-steer-bike", value = shown),
                3 => tr!("note-steer-plane", value = shown),
                _ => tr!("note-steer-helicopter", value = shown),
            }));
            return;
        }
        let (done, said) = match i {
            MOUSE => (mnk::set_aim_sensitivity(value), tr!("note-mouse-sensitivity", value = shown)),
            SCOPE => (mnk::set_scope_sensitivity(Some(value)), tr!("note-scope-sensitivity", value = shown)),
            STEADY => (mnk::set_steady_aim(value), tr!("note-steady-aim", value = shown)),
            OPACITY => (mnk::set_phone_opacity(value), tr!("note-phone-opacity", value = shown)),
            _ => (mnk::set_phone_step(value), tr!("note-phone-step", value = shown)),
        };
        self.saved(done.map(|_| said));
    }

    fn reset_slider(&mut self, i: usize) {
        match i {
            MOUSE => self.set_slider(i, USUAL),
            SCOPE => self.saved(mnk::set_scope_sensitivity(None).map(|_| tr!("note-scope-follows"))),
            STEADY => self.set_slider(i, crate::mouselook::DEFAULT_STEADY),
            OPACITY => self.set_slider(i, crate::mouselook::phone::DEFAULT_OPACITY),
            _ if of_vehicle(SPEED, i).is_some() => self.set_slider(i, crate::steering::DEFAULT_SPEED),
            _ => self.set_slider(i, crate::mouselook::DEFAULT_PHONE_STEP),
        }
    }

    fn choose(&mut self, setting: usize, i: usize) {
        let done = match (setting, i) {
            (s, i) if of_vehicle(WHEN, s).is_some() => mnk::set_steer_always(of_vehicle(WHEN, s).unwrap_or(0), i == 1),
            (s, i) if of_vehicle(LEAN, s).is_some() => mnk::set_steer_lean(of_vehicle(LEAN, s).unwrap_or(0), i == 1),
            (s, i) if of_vehicle(AXES, s).is_some() => mnk::set_steer_yaw(of_vehicle(AXES, s).unwrap_or(0), i == 1),
            (s, i) if of_vehicle(FLIP, s).is_some() => mnk::set_steer_invert(of_vehicle(FLIP, s).unwrap_or(0), i == 1),
            (s, i) if of_vehicle(BEHIND, s).is_some() => mnk::set_steer_returns(of_vehicle(BEHIND, s).unwrap_or(0), i == 1),
            (MODE, i) => mnk::set_phone_touch(i == 0),
            (DOT, i) if i < DOTS.len() => mnk::set_phone_dot(DOTS[i]),
            (INVERT, i) => mnk::set_invert_y(i == 1),
            (AIM_TOGGLE, i) => mnk::set_aim_toggle(i == 1),
            (INTERACT_TOGGLE, i) => mnk::set_interact_toggle(i == 1),
            (ANALOG, i) => mnk::set_lab_analog(i == 1),
            _ => return,
        };
        self.saved(done.map(|_| tr!("note-saved")));
    }

    fn saved(&mut self, done: Result<String, String>) {
        self.scene.note = Some(done.unwrap_or_else(|e| tr!("note-not-saved", error = e)).into());
        self.reread(Instant::now());
    }

    fn wait_for(&mut self, i: usize, slot: usize, now: Instant) {
        if i >= self.scene.binds.len() {
            return;
        }
        (self.scene.picked, self.scene.slot) = (i, Some(slot));
        self.scene.waiting = Some((i, slot));
        self.scene.note = None;
        self.wait = Some(Wait { ignored: self.keys.clone(), since: now, modifier: None });
    }

    fn stop_waiting(&mut self) {
        self.wait = None;
        self.scene.waiting = None;
    }

    fn wait_for_key(&mut self, pressed: u32, keys: &[u8], fresh: &[u8], now: Instant) -> bool {
        let Some(wait) = &mut self.wait else { return false };
        wait.ignored.retain(|k| keys.contains(k));
        let modifier = |vk: &u8| matches!(vk, 0x10..=0x12 | 0xA0..=0xA5);
        let mut new = fresh.iter().copied().filter(|k| *k != 0 && !wait.ignored.contains(k));
        let key = new.clone().find(|k| !modifier(k));
        // One of these is the key only if it comes up with nothing pressed meanwhile: else it goes with that.
        let alone = if key.is_none() { wait.modifier.take_if(|m| !keys.contains(m)) } else { None };
        wait.modifier = wait.modifier.or_else(|| new.next());
        // Escape, or a pad's B.
        if key == Some(ESCAPE) || pressed & BACK != 0 || now.duration_since(wait.since) > WAIT_FOR_KEY {
            self.stop_waiting();
            return true;
        }
        match key.or(alone) {
            Some(vk) => self.give(vk),
            None => return false,
        }
        true
    }

    /// The awaited key is `vk`, with the modifiers held.
    fn give(&mut self, vk: u8) {
        if let Some((i, slot)) = self.scene.waiting {
            let name = binds::with_modifiers(vk, &self.keys);
            self.change(i, |row| binds::put(row, slot, &name));
        }
        self.stop_waiting();
    }

    /// `how` changes binding `i` and says what it did.
    fn change(&mut self, i: usize, how: impl FnOnce(&Bind) -> Note) {
        if let Some(row) = self.scene.binds.get(i) {
            binds::expect_key_for(row);
            self.scene.note = Some(how(row));
            self.reread(Instant::now());
        }
    }

    /// Asks before key `key` of binding `i` is taken off, or all of them. One that keeps its last key says so.
    fn remove(&mut self, i: usize, key: Option<usize>) {
        (self.asked, self.scene.typing) = (None, false);
        let Some(row) = self.scene.binds.get(i) else { return };
        if !row.loses().is_empty() {
            self.scene.removal = Some(Removal { at: i, row: row.clone(), key, yes: true });
        } else if row.keys.is_empty() {
            self.scene.note = Some(tr!("note-no-key-to-remove", action = row.label.as_str()).into());
        } else {
            self.change(i, |row| binds::clear(row).into());
        }
    }

    fn answer(&mut self, yes: bool) {
        let Some(r) = self.scene.removal.take() else { return };
        if !yes {
            return;
        }
        // The file may have been edited by hand since the question.
        self.reread(Instant::now());
        if !self.scene.binds.get(r.at).is_some_and(|row| row.same(&r.row)) {
            self.scene.note = Some(tr!("note-file-changed").into());
            return;
        }
        self.change(r.at, |row| match r.key {
            Some(n) => binds::drop_key(row, n).into(),
            None => binds::clear(row).into(),
        });
    }

    fn to_default(&mut self, i: usize) {
        if let Some(row) = self.scene.binds.get(i) {
            self.scene.note = Some(binds::reset(row).unwrap_or_else(|| tr!("note-already-default", action = row.label.as_str())).into());
            self.reread(Instant::now());
        }
    }

    fn reset_all(&mut self, now: Instant) {
        if self.asked.take().is_none() {
            self.asked = Some(now);
            return;
        }
        self.scene.note = Some(binds::reset_all().unwrap_or_else(|| tr!("note-all-already-default")).into());
        self.reread(now);
    }
}

/// The lines of the mod's options with the panel's place and its language.
const PLACE: &str = "MenuPlace";
const LANGUAGE: &str = "Language";

fn options() -> Option<std::path::PathBuf> {
    Some(crate::native::config_dir().join("native-input.ini"))
}

/// The value of a line that is option `name`'s.
fn option_value<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let (n, value) = line.split(['#', ';']).next()?.split_once('=')?;
    n.trim().eq_ignore_ascii_case(name).then_some(value)
}

fn read_place(text: &str) -> Option<[f32; 2]> {
    let (x, y) = text.lines().find_map(|l| option_value(l, PLACE))?.split_once(',')?;
    let share = |v: &str| v.trim().parse::<f32>().ok().filter(|v| (0.0..=1.0).contains(v));
    Some([share(x)?, share(y)?])
}

/// `text` with option `name` at `value`; `about` goes above the line if it is a new one.
fn with_option(text: &str, name: &str, value: &str, about: &str) -> String {
    let (line, about) = (format!("{name} = {value}"), format!("# {about}"));
    let mut lines: Vec<&str> = text.lines().collect();
    match lines.iter().position(|l| option_value(l, name).is_some()) {
        Some(at) => lines[at] = &line,
        None => lines.extend(["", &about, &line]),
    }
    lines.join("\n") + "\n"
}

fn saved_place() -> Option<[f32; 2]> {
    read_place(&std::fs::read_to_string(options()?).ok()?)
}

fn save_place([x, y]: [f32; 2]) {
    let about = "Where the menu was dragged to. Remove the line to have it back in its first place.";
    if let Err(e) = save_option(PLACE, &format!("{x:.4}, {y:.4}"), about) {
        tracing::warn!(error = %e, "the menu's place was not saved");
    }
}

fn save_option(name: &str, value: &str, about: &str) -> std::io::Result<()> {
    let path = options().ok_or(std::io::ErrorKind::NotFound)?;
    // Only a missing file is an empty one: the menu's key is in it.
    let before = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    std::fs::write(&path, with_option(&before, name, value, about))
}

/// Every id the tables here have.
#[cfg(test)]
pub(super) fn ids() -> Vec<&'static str> {
    let choices = (0..SETTINGS).filter(|&s| s != DOT).flat_map(choices).copied();
    GROUPS.iter().map(|g| g.1).chain(choices).chain(paint::ABOUT.iter().flat_map(|a| [a.0, a.1])).chain(paint::CHIP_NAMES).collect()
}

#[cfg(test)]
mod tests;
