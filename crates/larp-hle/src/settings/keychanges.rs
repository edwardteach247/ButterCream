//! Default keys that an update changed (`apps/native-mod` `migrate` lists them). At the first start after the
//! update the panel asks about each one (`super::panel`'s key changes page): the new default, or the keys as
//! they are. The bindings file then says which update it was brought to ([`VERSION_LINE`]), and nothing is asked
//! again until a later update changes more.

use std::path::Path;
use std::sync::Mutex;

use super::binds;
use super::i18n::{self, tr};

/// The bindings file's line with the last update whose key changes were offered.
pub const VERSION_LINE: &str = "MigratedTo";

/// A default that an update changed, as it stands in this player's file.
#[derive(Clone, Debug, PartialEq)]
pub struct KeyChange {
    /// The update that changed it, `1.3.0`.
    pub version: String,
    /// What it is about, short: "Vehicle menu".
    pub title: String,
    /// Why it changed, for the player.
    pub why: String,
    /// The player has other keys on it than the old default: theirs are kept unless they pick the new one.
    pub custom: bool,
    pub lines: Vec<ChangedLine>,
}

/// One line of the bindings file a [`KeyChange`] changes.
#[derive(Clone, Debug, PartialEq)]
pub struct ChangedLine {
    pub name: String,
    /// The value in the player's file; `None`: the file has no such line.
    pub yours: Option<String>,
    /// The old default; `None`: the old file had no such line.
    pub old: Option<String>,
    pub new: String,
}

/// A [`KeyChange`] as the panel shows it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Card {
    pub change: KeyChange,
    /// Each line by what the menu calls it, with the keys of the player, of the old and of the new default (as
    /// key caps); lines that read the same are one.
    pub rows: Vec<CardRow>,
    /// The player's other actions on a key the new default brings, that the defaults do not have there.
    pub also: Option<String>,
    /// The new default is chosen; else the keys stay as they are.
    pub new: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CardRow {
    pub label: String,
    pub yours: String,
    pub old: String,
    pub new: String,
}

/// The key changes waiting for the panel, and the update the file goes to once they are answered.
static OFFER: Mutex<Option<(Vec<Card>, String)>> = Mutex::new(None);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether two values are the same keys: the same names, in any order, any case.
pub fn same_keys(a: &str, b: &str) -> bool {
    let keys = |v: &str| {
        let v = v.split('@').next().unwrap_or(v);
        let mut keys: Vec<String> = v.split(',').map(|k| k.trim().to_ascii_lowercase()).filter(|k| !k.is_empty()).collect();
        keys.sort();
        keys
    };
    keys(a) == keys(b)
}

/// The value of the line `name` in `text`.
pub fn value_of(text: &str, name: &str) -> Option<String> {
    text.lines().filter_map(binds::parts).find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.to_owned())
}

/// The version of the last update whose key changes `text` was brought to; `None`: none yet.
pub fn file_version(text: &str) -> Option<String> {
    value_of(text, VERSION_LINE).filter(|v| !v.is_empty())
}

/// A value's keys as the menu shows them: "Q", "Left click, Space"; "no key" for none.
fn caps(value: Option<&str>) -> String {
    let keys = value.map(|v| binds::value_parts(v).0).unwrap_or_default();
    if keys.is_empty() {
        tr!("key-none")
    } else {
        i18n::list(&keys.iter().map(|k| binds::cap_text(k)).collect::<Vec<_>>())
    }
}

/// `changes` (only those not answered yet, as `apps/native-mod` finds them) for the panel to ask about, after which the
/// bindings file says `to`. `shipped`: the bindings the mod ships, as written for this keyboard. With none to ask
/// about the file only gets `to`.
pub fn offer(changes: Vec<KeyChange>, to: &str, shipped: &str) {
    // Native input is still being placed here, so not "on" yet: its file, as it will be.
    let path = crate::native::bindings_file();
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => return tracing::warn!(path = %path.display(), error = %e, "native input: key changes not looked at"),
    };
    if changes.is_empty() {
        if file_version(&text).as_deref() != Some(to) {
            match apply(&path, &[], to) {
                Ok(()) => tracing::info!(to, "native input: the bindings are up to date with this version"),
                Err(e) => tracing::warn!(error = %e, "native input: the bindings' version not saved"),
            }
        }
        return;
    }
    tracing::info!(count = changes.len(), to, "native input: default keys changed since this bindings file; asking");
    let cards = changes.into_iter().map(|change| card(change, &text, shipped)).collect();
    *lock(&OFFER) = Some((cards, to.to_owned()));
}

fn card(change: KeyChange, text: &str, shipped: &str) -> Card {
    let mut rows: Vec<CardRow> = Vec::new();
    for line in &change.lines {
        let row = CardRow {
            label: binds::label_of(&line.name),
            yours: caps(line.yours.as_deref()),
            old: caps(line.old.as_deref()),
            new: caps(Some(&line.new)),
        };
        if !rows.contains(&row) {
            rows.push(row);
        }
    }
    let also = also(&change, text, shipped);
    Card { new: !change.custom, rows, also, change }
}

/// The player's other lines on a key that `change` brings, where the shipped defaults do not have it: the clashes
/// that their own changes would make with it.
fn also(change: &KeyChange, text: &str, shipped: &str) -> Option<String> {
    let has = |value: &str, key: &str| binds::value_parts(value).0.iter().any(|k| k.eq_ignore_ascii_case(key));
    let mut found: Vec<(String, Vec<String>)> = Vec::new();
    for line in &change.lines {
        for key in binds::value_parts(&line.new).0 {
            if line.yours.as_deref().is_some_and(|v| has(v, &key)) {
                continue;
            }
            for (name, value) in text.lines().filter_map(binds::parts) {
                let ours = change.lines.iter().any(|l| l.name.eq_ignore_ascii_case(name));
                if ours || name.eq_ignore_ascii_case(VERSION_LINE) || !has(value, &key) {
                    continue;
                }
                if value_of(shipped, name).is_some_and(|v| has(&v, &key)) {
                    continue;
                }
                let label = binds::label_of(name);
                match found.iter_mut().find(|f| f.0.eq_ignore_ascii_case(&key)) {
                    Some(f) if !f.1.contains(&label) => f.1.push(label),
                    Some(_) => {}
                    None => found.push((key.clone(), vec![label])),
                }
            }
        }
    }
    let said: Vec<String> = found.iter().map(|(key, labels)| tr!("changes-also", key = binds::key_text(key), others = i18n::list(labels))).collect();
    (!said.is_empty()).then(|| said.join(" "))
}

/// What the panel is to ask about, once: the cards and the version they bring the file to.
pub(crate) fn take() -> Option<(Vec<Card>, String)> {
    lock(&OFFER).take()
}

/// `text` with the line `name` given `value`; a missing one goes before the first of `near` the file has, else at
/// its end, under `comment`.
fn with_line(text: &str, name: &str, value: &str, near: &[&str], comment: &str) -> String {
    if value_of(text, name).is_some() {
        return binds::with_value(text, name, value);
    }
    let end = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut new = Vec::new();
    if !comment.is_empty() {
        new.push(format!("# {comment}"));
    }
    new.push(format!("{name} = {value}"));
    let at = lines.iter().position(|l| binds::parts(l).is_some_and(|(n, _)| near.iter().any(|m| m.eq_ignore_ascii_case(n))));
    match at {
        Some(at) => {
            lines.splice(at..at, new);
        }
        None => {
            if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                lines.push(String::new());
            }
            lines.extend(new);
        }
    }
    lines.push(String::new());
    lines.join(end)
}

/// Filters any reserved runtime hotkeys (`F5..=F10`) out of a migration value
/// before writing it to `native-bindings.ini`.
fn strip_reserved_keys(name: &str, value: &str) -> String {
    let (keys, none, anchor) = binds::value_parts(value);
    let kept: Vec<String> = keys
        .into_iter()
        .filter(|k| {
            let blocked = super::menu::is_reserved_program_key(k);
            if blocked {
                tracing::warn!(
                    action = name,
                    key = k,
                    "native input: refusing reserved hotkey F5-F10 in key migration"
                );
            }
            !blocked
        })
        .collect();
    let mut all = if none { vec!["none".to_owned()] } else { Vec::new() };
    all.extend(kept);
    let mut out = all.join(", ");
    if let Some(a) = anchor {
        out.push_str(" @ ");
        out.push_str(a);
    }
    out
}

/// `text` with the changes of `cards` that are chosen, and the version `to`.
pub(crate) fn changed_text(text: &str, cards: &[Card], to: &str) -> String {
    let mut text = text.to_owned();
    for card in cards.iter().filter(|c| c.new) {
        let names: Vec<&str> = card.change.lines.iter().map(|l| l.name.as_str()).collect();
        for line in &card.change.lines {
            let filtered = strip_reserved_keys(&line.name, &line.new);
            if !filtered.is_empty() {
                text = with_line(&text, &line.name, &filtered, &names, "");
            }
        }
    }
    if file_version(&text).as_deref() != Some(to) {
        let why = "The update whose default key changes this file has been through: later ones are asked about at the start.";
        text = with_line(&text, VERSION_LINE, to, &[], why);
    }
    text
}

/// Writes the chosen changes of `cards` and the version `to` to the bindings file at `path`. (The menu's defaults
/// are the DLL's own bindings, so they need nothing.)
fn apply(path: &Path, cards: &[Card], to: &str) -> Result<(), String> {
    let before = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let text = changed_text(&before, cards, to);
    if text == before {
        return Ok(());
    }
    super::save_checked(path, Some(&before), &text).map_err(|e| e.to_string())
}

/// The panel's answer: `cards` as chosen. What it says then; `Err`: nothing was saved.
pub(crate) fn answer(cards: &[Card], to: &str) -> Result<String, String> {
    let Some(path) = binds::native_file() else { return Err(tr!("changes-native-off")) };
    let taken = cards.iter().filter(|c| c.new).count();
    match apply(&path, cards, to) {
        Ok(()) => {
            tracing::info!(taken, kept = cards.len() - taken, to, "native input: key changes answered");
            Ok(match taken {
                0 => tr!("changes-none-taken"),
                n if n == cards.len() => tr!("changes-all-taken"),
                n => tr!("changes-some-taken", taken = n, count = cards.len()),
            })
        }
        Err(e) => {
            tracing::warn!(error = %e, "native input: key changes not saved");
            Err(tr!("changes-not-saved", error = e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn change(custom: bool, lines: &[(&str, Option<&str>, Option<&str>, &str)]) -> KeyChange {
        KeyChange {
            version: "1.3.0".into(),
            title: "Vehicle menu".into(),
            why: "Because.".into(),
            custom,
            lines: lines
                .iter()
                .map(|&(name, yours, old, new)| ChangedLine {
                    name: name.into(),
                    yours: yours.map(Into::into),
                    old: old.map(Into::into),
                    new: new.into(),
                })
                .collect(),
        }
    }

    #[test]
    fn keys_compare_as_sets() {
        assert!(same_keys("none, Y", "Y,none"));
        assert!(same_keys(" Down , WheelDown", "wheeldown, down"));
        assert!(!same_keys("Mouse3", "none, Mouse3"));
        assert!(!same_keys("Y", "Q"));
    }

    #[test]
    fn chosen_changes_and_the_version_go_in() {
        let text = "# keys\r\nINPUT_VEH_OPEN_VEHICLE_MENU = none, Y   # vehicle\r\nINPUT_VEH_FLY_ATTACK = none, Mouse1\r\n";
        let menu = change(false, &[("INPUT_VEH_OPEN_VEHICLE_MENU", Some("none, Y"), Some("none, Y"), "none, Q")]);
        let guns = change(false, &[("INPUT_VEH_FLY_ATTACK", Some("none, Mouse1"), Some("none, Mouse1"), "none, Mouse1, Space")]);
        let cards: Vec<Card> = [menu, guns].into_iter().map(|c| card(c, text, text)).collect();
        let out = changed_text(text, &cards, "1.3.0");
        assert_eq!(
            out,
            "# keys\r\nINPUT_VEH_OPEN_VEHICLE_MENU = none, Q   # vehicle\r\nINPUT_VEH_FLY_ATTACK = none, Mouse1, Space\r\n\r\n# The update whose default key changes this file has been through: later ones are asked about at the start.\r\nMigratedTo = 1.3.0\r\n"
        );
        assert_eq!(file_version(&out).as_deref(), Some("1.3.0"));
        // Once more changes nothing.
        assert_eq!(changed_text(&out, &cards, "1.3.0"), out);
    }

    #[test]
    fn kept_keys_stay() {
        let text = "INPUT_VEH_OPEN_VEHICLE_MENU = none, Y\nMigratedTo = 1.2.1\n";
        let mut cards = vec![card(change(false, &[("INPUT_VEH_OPEN_VEHICLE_MENU", Some("none, Y"), Some("none, Y"), "none, Q")]), text, text)];
        cards[0].new = false;
        assert_eq!(changed_text(text, &cards, "1.3.0"), "INPUT_VEH_OPEN_VEHICLE_MENU = none, Y\nMigratedTo = 1.3.0\n");
    }

    #[test]
    fn a_custom_change_starts_on_keep_and_says_what_it_shares_a_key_with() {
        let text = "INPUT_VEH_OPEN_VEHICLE_MENU = none, U\nINPUT_VEH_HORN = Q\nINPUT_COVER = Q\n";
        let shipped = "INPUT_VEH_OPEN_VEHICLE_MENU = none, Q\nINPUT_VEH_HORN = E\nINPUT_COVER = Q\n";
        let c = card(change(true, &[("INPUT_VEH_OPEN_VEHICLE_MENU", Some("none, U"), Some("none, Y"), "none, Q")]), text, shipped);
        assert!(!c.new);
        assert_eq!(c.rows, vec![CardRow { label: "Vehicle settings".into(), yours: "U".into(), old: "Y".into(), new: "Q".into() }]);
        let also = c.also.expect("the horn is on Q");
        assert!(also.starts_with("Q is also your key for ") && !also.contains(&binds::label_of("INPUT_COVER")), "{also}");
    }

    #[test]
    fn lines_that_read_the_same_are_one_row() {
        let lines = [
            ("INPUT_VEH_FLY_ATTACK", Some("none, Mouse1"), Some("none, Mouse1"), "none, Mouse1, Space"),
            ("INPUT_VEH_PLANE_ATTACK", Some("none, Mouse1"), Some("none, Mouse1"), "none, Mouse1, Space"),
        ];
        let c = card(change(false, &lines), "", "");
        assert_eq!(c.rows.len(), 1);
        assert_eq!(c.rows[0].label, "Fire");
        assert_eq!(caps(None), "no key");
        assert_eq!(caps(Some("none")), "no key");
    }

    #[test]
    fn migration_strips_reserved_f5_through_f10_keys() {
        let text = "INPUT_VEH_HORN = E\n";
        let c = change(false, &[("INPUT_VEH_HORN", Some("E"), Some("E"), "none, F9, H")]);
        let cards = vec![card(c, text, text)];
        let out = changed_text(text, &cards, "1.3.1");
        assert!(out.contains("INPUT_VEH_HORN = none, H"), "got: {out}");
        assert!(!out.contains("F9"), "reserved F9 leaked: {out}");
    }
}
