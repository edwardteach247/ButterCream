//! The keyboard and the mouse at the right of the bindings: where each key is drawn, and what the
//! list's bindings have on it.

use std::sync::OnceLock;

use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK, MapVirtualKeyW};

use super::{Rect, Scene, binds, i18n, tr};

/// Where the keyboard begins, and how wide a letter's key is with the gap after it.
const LEFT: f32 = 620.0;
const TOP: f32 = 124.0;
const UNIT: f32 = 38.0;
const GAP: f32 = 3.0;

/// The whole mouse, whose round outline cuts its buttons; and its body under them, no key.
pub(super) const MOUSE_SHAPE: Rect = (710.0, 392.0, 830.0, 586.0);
pub(super) const MOUSE_ROUND: f32 = 56.0;
pub(super) const BODY: Rect = (710.0, 477.0, 830.0, 586.0);
/// Where what is on the key under the mouse is listed.
pub(super) const DETAILS: Rect = (890.0, 392.0, 1472.0, 704.0);

/// A key as drawn.
pub(super) struct Cap {
    pub(super) at: Rect,
    /// Its name in the bindings file.
    key: String,
    /// It is cut by the mouse's outline.
    pub(super) round: bool,
    /// What is written on it.
    pub(super) mark: String,
}

impl Cap {
    /// Pauses the game whatever the bindings say (see [`super::binds`]).
    pub(super) fn is_escape(&self) -> bool {
        self.key == "Esc"
    }

    /// Its name away from the keyboard, where "8" alone would not say which.
    pub(super) fn name(&self) -> String {
        let name = binds::cap_text(&self.key);
        if name.starts_with("0x") { self.mark.clone() } else { name }
    }
}

/// A place on the main block: its scan code, and the key there on a US keyboard.
type Place = (u32, u8);

const DIGITS: [Place; 13] = [
    (0x29, 0xC0), (0x02, b'1'), (0x03, b'2'), (0x04, b'3'), (0x05, b'4'), (0x06, b'5'), (0x07, b'6'),
    (0x08, b'7'), (0x09, b'8'), (0x0A, b'9'), (0x0B, b'0'), (0x0C, 0xBD), (0x0D, 0xBB),
];
const UPPER: [Place; 12] = [
    (0x10, b'Q'), (0x11, b'W'), (0x12, b'E'), (0x13, b'R'), (0x14, b'T'), (0x15, b'Y'),
    (0x16, b'U'), (0x17, b'I'), (0x18, b'O'), (0x19, b'P'), (0x1A, 0xDB), (0x1B, 0xDD),
];
const MIDDLE: [Place; 11] = [
    (0x1E, b'A'), (0x1F, b'S'), (0x20, b'D'), (0x21, b'F'), (0x22, b'G'), (0x23, b'H'),
    (0x24, b'J'), (0x25, b'K'), (0x26, b'L'), (0x27, 0xBA), (0x28, 0xDE),
];
const LOWER: [Place; 10] = [
    (0x2C, b'Z'), (0x2D, b'X'), (0x2E, b'C'), (0x2F, b'V'), (0x30, b'B'), (0x31, b'N'),
    (0x32, b'M'), (0x33, 0xBC), (0x34, 0xBE), (0x35, 0xBF),
];

/// The keys that are in the same place on every keyboard: code, mark, then left, top, width and
/// height in letter keys.
#[rustfmt::skip]
const FIXED: &[(u8, &str, f32, f32, f32, f32)] = &[
    (0x1B, "Esc", 0.0, 0.0, 1.0, 1.0),
    (0x70, "F1", 2.0, 0.0, 1.0, 1.0), (0x71, "F2", 3.0, 0.0, 1.0, 1.0), (0x72, "F3", 4.0, 0.0, 1.0, 1.0), (0x73, "F4", 5.0, 0.0, 1.0, 1.0),
    (0x74, "F5", 6.5, 0.0, 1.0, 1.0), (0x75, "F6", 7.5, 0.0, 1.0, 1.0), (0x76, "F7", 8.5, 0.0, 1.0, 1.0), (0x77, "F8", 9.5, 0.0, 1.0, 1.0),
    (0x78, "F9", 11.0, 0.0, 1.0, 1.0), (0x79, "F10", 12.0, 0.0, 1.0, 1.0), (0x7A, "F11", 13.0, 0.0, 1.0, 1.0), (0x7B, "F12", 14.0, 0.0, 1.0, 1.0),
    (0x08, "Backspace", 13.0, 1.25, 2.0, 1.0),
    (0x09, "Tab", 0.0, 2.25, 1.5, 1.0),
    (0x14, "Caps", 0.0, 3.25, 1.75, 1.0), (0x0D, "Enter", 12.75, 3.25, 2.25, 1.0),
    (0x10, "Shift", 0.0, 4.25, 2.25, 1.0), (0x10, "Shift", 12.25, 4.25, 2.75, 1.0),
    (0x11, "Ctrl", 0.0, 5.25, 1.25, 1.0), (0x5B, "Win", 1.25, 5.25, 1.25, 1.0), (0x12, "Alt", 2.5, 5.25, 1.25, 1.0),
    (0x20, "Space", 3.75, 5.25, 6.25, 1.0),
    (0x12, "Alt", 10.0, 5.25, 1.25, 1.0), (0x5C, "Win", 11.25, 5.25, 1.25, 1.0), (0x5D, "Menu", 12.5, 5.25, 1.25, 1.0), (0x11, "Ctrl", 13.75, 5.25, 1.25, 1.0),
    (0x2C, "PrtSc", 15.25, 0.0, 1.0, 1.0), (0x91, "ScrLk", 16.25, 0.0, 1.0, 1.0), (0x13, "Brk", 17.25, 0.0, 1.0, 1.0),
    (0x2D, "Ins", 15.25, 1.25, 1.0, 1.0), (0x24, "Home", 16.25, 1.25, 1.0, 1.0), (0x21, "PgUp", 17.25, 1.25, 1.0, 1.0),
    (0x2E, "Del", 15.25, 2.25, 1.0, 1.0), (0x23, "End", 16.25, 2.25, 1.0, 1.0), (0x22, "PgDn", 17.25, 2.25, 1.0, 1.0),
    (0x26, "\u{2191}", 16.25, 4.25, 1.0, 1.0),
    (0x25, "\u{2190}", 15.25, 5.25, 1.0, 1.0), (0x28, "\u{2193}", 16.25, 5.25, 1.0, 1.0), (0x27, "\u{2192}", 17.25, 5.25, 1.0, 1.0),
    (0x90, "Num", 18.5, 1.25, 1.0, 1.0), (0x6F, "Num /", 19.5, 1.25, 1.0, 1.0), (0x6A, "Num *", 20.5, 1.25, 1.0, 1.0), (0x6D, "Num -", 21.5, 1.25, 1.0, 1.0),
    (0x67, "7", 18.5, 2.25, 1.0, 1.0), (0x68, "8", 19.5, 2.25, 1.0, 1.0), (0x69, "9", 20.5, 2.25, 1.0, 1.0), (0x6B, "Num +", 21.5, 2.25, 1.0, 2.0),
    (0x64, "4", 18.5, 3.25, 1.0, 1.0), (0x65, "5", 19.5, 3.25, 1.0, 1.0), (0x66, "6", 20.5, 3.25, 1.0, 1.0),
    (0x61, "1", 18.5, 4.25, 1.0, 1.0), (0x62, "2", 19.5, 4.25, 1.0, 1.0), (0x63, "3", 20.5, 4.25, 1.0, 1.0), (0x0D, "Enter", 21.5, 4.25, 1.0, 2.0),
    (0x60, "0", 18.5, 5.25, 2.0, 1.0), (0x6E, "Num .", 20.5, 5.25, 1.0, 1.0),
];

/// The mouse's buttons and its wheel, as they are on it.
const MOUSE: [(u8, &str, Rect); 7] = [
    (0x01, "LMB", (710.0, 392.0, 752.0, 474.0)),
    (super::WHEEL_UP, "\u{2191}", (755.0, 392.0, 785.0, 418.0)),
    (0x04, "MMB", (755.0, 421.0, 785.0, 447.0)),
    (super::WHEEL_DOWN, "\u{2193}", (755.0, 450.0, 785.0, 474.0)),
    (0x02, "RMB", (788.0, 392.0, 830.0, 474.0)),
    (0x06, "Mouse 5", (654.0, 484.0, 707.0, 510.0)),
    (0x05, "Mouse 4", (654.0, 513.0, 707.0, 539.0)),
];

fn place(x: f32, y: f32, w: f32, h: f32) -> Rect {
    let (x0, y0) = (LEFT + x * UNIT, TOP + y * UNIT);
    (x0, y0, x0 + w * UNIT - GAP, y0 + h * UNIT - GAP)
}

/// Every key drawn. The letters are where this computer's keyboard layout has them.
pub(super) fn caps() -> &'static [Cap] {
    static CAPS: OnceLock<Vec<Cap>> = OnceLock::new();
    CAPS.get_or_init(|| {
        let cap = |vk: u8, mark: &str, at| Cap { at, round: at.0 >= MOUSE_SHAPE.0 && at.1 >= MOUSE_SHAPE.1 && at.2 <= MOUSE_SHAPE.2, key: binds::key_name(vk), mark: mark.to_owned() };
        let mut caps: Vec<Cap> = FIXED.iter().map(|&(vk, mark, x, y, w, h)| cap(vk, mark, place(x, y, w, h))).collect();
        let rows: [(&[Place], f32, f32); 4] = [(&DIGITS, 0.0, 1.25), (&UPPER, 1.5, 2.25), (&MIDDLE, 1.75, 3.25), (&LOWER, 2.25, 4.25)];
        let mut add = |(scan, us): Place, at| {
            // SAFETY: a plain query.
            let here = unsafe { MapVirtualKeyW(scan, MAPVK_VSC_TO_VK) };
            let vk = u8::try_from(here).ok().filter(|vk| *vk != 0).unwrap_or(us);
            let key = binds::key_name(vk);
            caps.push(Cap { at, round: false, mark: binds::cap_text(&key), key });
        };
        for (keys, x, y) in rows {
            for (n, key) in keys.iter().enumerate() {
                add(*key, place(x + n as f32, y, 1.0, 1.0));
            }
        }
        add((0x2B, 0xDC), place(13.5, 2.25, 1.5, 1.0));
        caps.extend(MOUSE.iter().map(|&(vk, mark, at)| cap(vk, mark, at)));
        caps
    })
}

/// One key of one of the bindings listed.
pub(super) struct Use {
    /// Without its modifiers: the key it is on.
    key: String,
    /// Those, as the file has them (`Shift+`).
    pub(super) with: String,
    /// The binding's place in [`Scene::binds`].
    pub(super) bind: usize,
    /// Not its default.
    pub(super) new: bool,
}

/// The keys of the bindings the list shows: the category chosen, what the search found, or all.
pub(super) fn uses(s: &Scene) -> Vec<Use> {
    let mut uses = Vec::new();
    for (bind, row) in s.binds.iter().enumerate().filter(|(_, row)| s.lists(row)) {
        for (n, key) in row.keys.iter().enumerate() {
            // A code from a hand-edited file may have a name as well.
            let (key, with) = binds::bare(key);
            let code = key.get(..2).filter(|p| p.eq_ignore_ascii_case("0x")).and_then(|_| u8::from_str_radix(&key[2..], 16).ok());
            uses.push(Use { key: code.map_or_else(|| key.to_owned(), binds::key_name), with: with.to_owned(), bind, new: row.is_new(n) });
        }
    }
    uses
}

/// One line of what is listed under a key's name: a section's name, or a binding.
pub(super) struct Entry {
    pub(super) text: String,
    pub(super) head: bool,
    /// Its key is not the binding's default.
    pub(super) new: bool,
    /// The binding's place in [`Scene::binds`]; `None` for a section's name or "and 3 more".
    pub(super) bind: Option<usize>,
}

pub(super) const ROW: f32 = 22.0;

/// How many lines a column of [`DETAILS`] holds.
pub(super) fn per_column() -> usize {
    ((DETAILS.3 - (DETAILS.1 + 46.0) - 6.0) / ROW) as usize
}

/// The lines under the name of a key, in two columns.
pub(super) fn entries(s: &Scene, on: &[&Use]) -> Vec<Entry> {
    // The bindings are in the sections' order. No section's name alone at the foot of a column.
    let per_column = per_column();
    let mut lines: Vec<Entry> = Vec::new();
    let mut section = "";
    for used in on {
        let row = &s.binds[used.bind];
        if row.section != section {
            section = row.section;
            if lines.len() % per_column == per_column - 1 {
                lines.push(Entry { text: String::new(), head: false, new: false, bind: None });
            }
            lines.push(Entry { text: i18n::text(section), head: true, new: false, bind: None });
        }
        // With Shift, Ctrl or Alt held, that first.
        let text = if used.with.is_empty() { row.label.clone() } else { format!("{} {}", used.with, row.label) };
        lines.push(Entry { text, head: false, new: used.new, bind: Some(used.bind) });
    }
    let room = 2 * per_column;
    if lines.len() > room {
        let more = lines.split_off(room - 1).iter().filter(|l| !l.head).count();
        lines.push(Entry { text: tr!("and-more", count = more), head: false, new: false, bind: None });
    }
    lines
}

/// Where line `n` is: its place in the two columns.
pub(super) fn entry_rect(n: usize) -> Rect {
    let per_column = per_column();
    let half = (DETAILS.2 - DETAILS.0) / 2.0;
    let x = DETAILS.0 + 8.0 + half * (n / per_column) as f32;
    let y = DETAILS.1 + 46.0 + ROW * (n % per_column) as f32;
    (x, y, x + half - 16.0, y + ROW)
}

/// Those of `uses` that are on `cap`.
pub(super) fn on<'a>(cap: &Cap, uses: &'a [Use]) -> Vec<&'a Use> {
    uses.iter().filter(|u| u.key.eq_ignore_ascii_case(&cap.key)).collect()
}
