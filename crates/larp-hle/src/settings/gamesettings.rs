//! The game's own input accessibility options (Settings > Controls > Accessibility), read from its profile save.
//!
//! Some of them break with the mod (Aiming and Interact on Press, issue #4). The panel puts up a warning page whenever
//! one of those is off its default ([`take_new`]); options not known to break are never flagged.
//!
//! The game keeps them in the profile save, `data\<title>\saves\<user>\<id>\SettingsProfileSettings~<id>\v<N>\0`: a
//! header, then JSON whose keys are joaat hashes, `"$0x23683a0d"` (controls) > `"$0xcb20b040"` (accessibility). The
//! highest `v<N>` is the live one; the game writes a new one each time a setting changes and deletes the old one.
//! The defaults are what 32 untouched profiles have.

use super::i18n;

use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::{Duration, SystemTime},
};

/// controls > accessibility.
const CONTROLS: &str = "\"$0x23683a0d\"";
const ACCESSIBILITY: &str = "\"$0xcb20b040\"";

/// The options known to break with the mod: hash, name, its values as the file writes them with the menu's words,
/// the default, and what goes wrong and how to fix it, all words by their ids. Every other option is left alone.
type Known = (u32, &'static str, &'static [(&'static str, &'static str)], &'static str, &'static str);
const BROKEN: &[Known] = &[
    (0x0a98_4ad6, "warning-interact", HOLD_PRESS, "0", "warning-interact-help"),
    (0xbf1a_0b77, "warning-aiming", HOLD_PRESS, "0", "warning-aiming-help"),
];

const HOLD_PRESS: &[(&str, &str)] = &[("0", "warning-hold"), ("1", "warning-press")];

/// How often the save is looked at for a change.
const EVERY: Duration = Duration::from_secs(2);

/// One option off its default, its words by their ids: the panel has them in its language.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported {
    pub name: &'static str,
    pub value: Value,
    pub default: Value,
    /// What goes wrong with it and how to set it back.
    pub help: &'static str,
    /// One of the mod's own settings (F2), not the game's.
    pub ours: bool,
}

/// What an option is set to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Word(&'static str),
    /// One the menu has no word for, as the file writes it.
    Raw(String),
}

impl Value {
    pub(super) fn text(&self) -> String {
        self.by(i18n::text)
    }

    fn by(&self, words: impl Fn(&str) -> String) -> String {
        match self {
            Self::Word(id) => words(id),
            Self::Raw(value) => value.clone(),
        }
    }
}

/// The mod's own settings that are on but cannot work: LAB's analog keyboard with no plugin to read it.
fn ours() -> Vec<Unsupported> {
    let mut out = Vec::new();
    if crate::native::lab_analog() && crate::native::lab_analog_state() == 1 {
        out.push(no_analog_plugin());
    }
    out
}

fn no_analog_plugin() -> Unsupported {
    Unsupported {
        name: "warning-analog",
        value: Value::Word("choice-on"),
        default: Value::Word("choice-off"),
        help: "warning-analog-help",
        ours: true,
    }
}

/// What the watcher found last, and what the panel was last given.
static FOUND: Mutex<(Option<Vec<Unsupported>>, Option<Vec<Unsupported>>)> = Mutex::new((None, None));

/// The options off their default once they differ from what was last shown: a new list to warn about. Starts the
/// watcher on its first call.
pub(crate) fn take_new() -> Option<Vec<Unsupported>> {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new().name("game settings".into()).spawn(watch);
    });
    let mut found = FOUND.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // The game's options are not known until the watcher read its save; the mod's own are known at once.
    let mine = ours();
    let mut now = found.0.clone().or_else(|| (!mine.is_empty()).then(Vec::new))?;
    now.extend(mine);
    if found.1.as_ref() == Some(&now) {
        return None;
    }
    found.1 = Some(now.clone());
    (!now.is_empty()).then_some(now)
}

fn watch() {
    let mut last: Option<(PathBuf, SystemTime)> = None;
    let mut told = false;
    loop {
        match live_save() {
            Some(file) => {
                let stamp = std::fs::metadata(&file).and_then(|m| m.modified()).ok();
                let now = stamp.map(|t| (file.clone(), t));
                if now.is_some()
                    && now != last
                    && let Ok(bytes) = std::fs::read(&file)
                    && let Some(list) = unsupported(&String::from_utf8_lossy(&bytes))
                {
                    let names: Vec<String> = list.iter().map(|u| format!("{} = {}", i18n::english(u.name), u.value.by(i18n::english))).collect();
                    tracing::info!("game settings: {} off default {names:?} ({})", list.len(), file.display());
                    FOUND.lock().unwrap_or_else(std::sync::PoisonError::into_inner).0 = Some(list);
                    last = now;
                }
            }
            None if !told => {
                told = true;
                tracing::info!("game settings: no profile save found, its options are not checked");
            }
            None => {}
        }
        std::thread::sleep(EVERY);
    }
}

/// The profile save the game uses now: the highest version under the game's folder or the one it runs in.
fn live_save() -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Some(dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        roots.push(dir.join("data"));
    }
    if let Ok(dir) = std::env::current_dir() {
        roots.push(dir.join("data"));
    }
    let mut best: Option<(u64, PathBuf)> = None;
    for root in roots {
        // data\<title>\saves\<user>\<id>\SettingsProfileSettings~<id>\v<N>\0
        for title in dirs(&root) {
            for user in dirs(&title.join("saves")) {
                for id in dirs(&user) {
                    for profile in dirs(&id).into_iter().filter(|p| name_of(p).starts_with("SettingsProfileSettings~")) {
                        for v in dirs(&profile) {
                            let Some(n) = name_of(&v).strip_prefix('v').and_then(|n| n.parse::<u64>().ok()) else { continue };
                            let file = v.join("0");
                            if file.is_file() && best.as_ref().is_none_or(|(b, _)| n > *b) {
                                best = Some((n, file));
                            }
                        }
                    }
                }
            }
        }
        if best.is_some() {
            break;
        }
    }
    best.map(|(_, file)| file)
}

fn dirs(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir).map_or_else(|_| Vec::new(), |r| r.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
}

fn name_of(p: &Path) -> &str {
    p.file_name().and_then(|n| n.to_str()).unwrap_or("")
}

/// The known broken options of the save's text that are off their default, in the file's order; `None` when the block
/// is not there (a save being written, or another game version).
fn unsupported(text: &str) -> Option<Vec<Unsupported>> {
    let controls = &text[text.find(CONTROLS)?..];
    let block = &controls[controls.find(ACCESSIBILITY)?..];
    let block = &block[block.find('{')? + 1..];
    let block = &block[..block.find('}')?];
    let mut out = Vec::new();
    for line in block.lines() {
        let Some((key, value)) = line.trim().trim_end_matches(',').split_once(':') else { continue };
        let Some(hash) = key.trim().trim_matches('"').strip_prefix("$0x").and_then(|h| u32::from_str_radix(h, 16).ok()) else {
            continue;
        };
        let value = value.trim();
        let Some(&(_, name, words, default, help)) = BROKEN.iter().find(|o| o.0 == hash) else { continue };
        if value == default {
            continue;
        }
        let word = |v: &str| words.iter().find(|w| w.0 == v).map_or_else(|| Value::Raw(v.to_owned()), |w| Value::Word(w.1));
        out.push(Unsupported { name, value: word(value), default: word(default), help, ours: false });
    }
    Some(out)
}

/// Everything this can warn about: the game's options off their default, then the mod's own.
#[cfg(test)]
pub(super) fn sample() -> Vec<Unsupported> {
    let mut all = unsupported(tests::SAVE).unwrap();
    all.push(no_analog_plugin());
    all
}

/// Every id the tables here have.
#[cfg(test)]
pub(super) fn ids() -> Vec<&'static str> {
    BROKEN.iter().flat_map(|o| [o.1, o.4].into_iter().chain(o.2.iter().map(|w| w.1))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const SAVE: &str = "ASAV....{\r\n\t\"$0x8c1c3948\": {\r\n\t\t\"$0x23683a0d\": {\r\n\t\t\t\"$v\": 5.0,\r\n\t\t\t\"$0xcb20b040\": {\r\n\t\t\t\t\"$0x1141d443\": 6,\r\n\t\t\t\t\"$0xf8c6acf3\": 0,\r\n\t\t\t\t\"$0xbf1a0b77\": 1,\r\n\t\t\t\t\"$0x26dc53f7\": true,\r\n\t\t\t\t\"$0x4b940df7\": 0,\r\n\t\t\t\t\"$0x0a984ad6\": 1\r\n\t\t\t}\r\n\t\t}\r\n\t}\r\n}";

    #[test]
    fn press_aim_and_interact_are_flagged_others_are_not() {
        let list = unsupported(SAVE).unwrap();
        let got: Vec<(String, String, String)> = list.iter().map(|u| (i18n::english(u.name), u.value.by(i18n::english), u.default.by(i18n::english))).collect();
        assert_eq!(got, [("Aiming", "Press", "Hold"), ("Interact", "Press", "Hold")].map(|(a, b, c)| (a.into(), b.into(), c.into())));
        let toggle_aim = |n: usize| i18n::english(list[n].help).contains("Toggle aim");
        assert!(toggle_aim(0) && !toggle_aim(1));
    }

    #[test]
    fn defaults_are_quiet_and_a_missing_block_is_none() {
        assert_eq!(unsupported(&SAVE.replace("\"$0xbf1a0b77\": 1", "\"$0xbf1a0b77\": 0").replace("\"$0x0a984ad6\": 1", "\"$0x0a984ad6\": 0")), Some(vec![]));
        assert_eq!(unsupported("{}"), None);
    }
}
