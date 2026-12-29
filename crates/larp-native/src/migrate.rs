//! Default keys an update changed on a line the player's bindings file already has. A new line reaches an older file
//! by itself (`native_input` `LATER_LINES`); a changed one would not, so the player would keep the old key without
//! knowing, or lose one they chose. At the first start after the update the menu asks about each change instead
//! (`larp_hle::settings::keychanges`), says why it was made and whether the line is still the old default or keys of
//! their own, and the file then says which update it has been through (`MigratedTo`). A file without that line is
//! older than this question, and is asked about every change.
//!
//! When a release changes a default: put the line in [`MIGRATIONS`] under the version it ships in, and that version
//! as `MigratedTo` at the end of `docs/native-bindings.example.ini`. At the release, `last_release_bindings.ini` becomes
//! a copy of the shipped file; the tests compare the two, so a changed default without an entry here fails them.

use larp_hle::settings::i18n;
use larp_hle::settings::keychanges::{self, ChangedLine, KeyChange, same_keys, value_of};

use crate::native_input::{DEFAULT_BINDINGS, Moved, by_place, for_keyboard};

/// A change of the shipped defaults.
pub(crate) struct Migration {
    /// The release it ships in.
    pub version: &'static str,
    /// The id of what it is called (`crates/larp-hle/i18n/en/menu.ftl`).
    pub title: &'static str,
    /// The id of why, for the player: what it gives them, and what stays where it was.
    pub why: &'static str,
    /// The lines: name, the old default (`None`: there was no line), the new one, as US keys.
    pub lines: &'static [(&'static str, Option<&'static str>, &'static str)],
}

/// Changed defaults that are not asked about: the keys the player sees stay the same.
/// `INPUT_PHONE`: `Mouse3` to `none, Mouse3`, the controller's D-pad Up (the Up arrow) no longer opens the phone.
#[cfg(test)]
const NOT_ASKED: &[&str] = &["INPUT_PHONE"];

/// Every change of a default on a line that a file of an earlier release has, oldest first.
pub(crate) const MIGRATIONS: &[Migration] = &[
    Migration {
        version: "1.3.0",
        title: "change-vehicle-menu",
        why: "change-vehicle-menu-why",
        lines: &[("INPUT_VEH_OPEN_VEHICLE_MENU", Some("none, Y"), "none, Q")],
    },
    Migration {
        version: "1.3.0",
        title: "change-aircraft-guns",
        why: "change-aircraft-guns-why",
        lines: &[
            ("INPUT_VEH_FLY_ATTACK", Some("none, Mouse1"), "none, Mouse1, Space"),
            ("INPUT_VEH_PLANE_ATTACK", Some("none, Mouse1"), "none, Mouse1, Space"),
        ],
    },
    Migration {
        version: "1.3.0",
        title: "change-vehicle-duck",
        why: "change-vehicle-duck-why",
        lines: &[("INPUT_VEH_DUCK", Some("none"), "none, X")],
    },
];

/// `1.3.0` as numbers to compare; what does not read is 0.
fn version(v: &str) -> [u32; 3] {
    let mut out = [0; 3];
    for (n, part) in v.trim().trim_start_matches('v').split('.').take(3).enumerate() {
        out[n] = part.trim().parse().unwrap_or(0);
    }
    out
}

/// The version a file goes to once asked: this build's, or the last change's if that is later.
pub(crate) fn target() -> String {
    let this = env!("CARGO_PKG_VERSION");
    match MIGRATIONS.last() {
        Some(last) if version(last.version) > version(this) => last.version.to_owned(),
        _ => this.to_owned(),
    }
}

/// The value `value` of the line `name`, with the keys in their places on this keyboard (as `for_keyboard` writes
/// the shipped lines).
fn here(name: &str, value: &str, moved: &Moved) -> String {
    let line = for_keyboard(&format!("{name} = {value}"), moved);
    line.split_once('=').map_or_else(|| value.to_owned(), |(_, v)| v.trim().to_owned())
}

/// The changes of [`MIGRATIONS`] that the bindings `text` has not been asked about, as they stand in it; those it has
/// already left out. `moved`: this keyboard's keys in other places.
pub(crate) fn pending(text: &str, moved: &Moved) -> Vec<KeyChange> {
    let since = keychanges::file_version(text).map_or([0; 3], |v| version(&v));
    // A file by the US names (written before the keyboard layouts) is compared and written so.
    let moved: Moved = if by_place(text, moved) { moved.clone() } else { moved.iter().copied().filter(|m| m.0 == 0xC0).collect() };
    let mut out = Vec::new();
    for m in MIGRATIONS.iter().filter(|m| version(m.version) > since) {
        let lines: Vec<ChangedLine> = m
            .lines
            .iter()
            .map(|&(name, old, new)| ChangedLine {
                name: name.to_owned(),
                yours: value_of(text, name),
                old: old.map(|old| here(name, old, &moved)),
                new: here(name, new, &moved),
            })
            .collect();
        if lines.iter().all(|l| l.yours.as_deref().is_some_and(|yours| same_keys(yours, &l.new))) {
            continue;
        }
        let old = |l: &ChangedLine| match (&l.yours, &l.old) {
            (Some(yours), Some(old)) => same_keys(yours, old),
            (None, None) => true,
            _ => false,
        };
        let custom = !lines.iter().all(old);
        out.push(KeyChange { version: m.version.to_owned(), title: i18n::text(m.title), why: i18n::text(m.why), custom, lines });
    }
    out
}

/// After the bindings file at `path` is there with every later line: the changes it has not been asked about go
/// to the menu, which asks once the game shows. With none the file only gets this version.
pub(crate) fn offer(path: &std::path::Path, moved: &Moved) {
    let Some(text) = std::fs::read(path).ok().map(|b| String::from_utf8_lossy(&b).into_owned()) else { return };
    let changes = pending(&text, moved);
    let shipped = for_keyboard(DEFAULT_BINDINGS, moved);
    keychanges::offer(changes, &target(), &shipped);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_input::{LATER_LINES, Moved};
    use larp_hle::settings::keychanges::VERSION_LINE;

    const LAST_RELEASE: &str = include_str!("last_release_bindings.ini");

    fn lines(text: &str) -> Vec<(String, String)> {
        text.lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter_map(|l| l.split_once('='))
            .map(|(n, v)| (n.trim().to_owned(), v.trim().to_owned()))
            .collect()
    }

    fn later(name: &str) -> bool {
        LATER_LINES.iter().any(|(_, text)| lines(text).iter().any(|(n, _)| n.eq_ignore_ascii_case(name)))
    }

    /// A default changed since the last release, on a line its file had, needs an entry; so does a line it did not
    /// have that no later lines bring. Each entry's new keys are the shipped ones.
    #[test]
    fn every_changed_default_is_asked_about() {
        let entry = |name: &str| MIGRATIONS.iter().flat_map(|m| m.lines).find(|l| l.0.eq_ignore_ascii_case(name));
        for (name, value) in lines(DEFAULT_BINDINGS) {
            if name.eq_ignore_ascii_case(VERSION_LINE) || NOT_ASKED.iter().any(|n| n.eq_ignore_ascii_case(&name)) {
                continue;
            }
            let was = value_of(LAST_RELEASE, &name);
            match &was {
                Some(was) if same_keys(was, &value) => continue,
                None if later(&name) => continue,
                _ => {}
            }
            let found = entry(&name).unwrap_or_else(|| panic!("{name}: {was:?} -> {value} has no entry in MIGRATIONS"));
            assert_eq!(found.1.map(str::to_owned), was, "{name}: the old default is the last release's");
            assert!(same_keys(found.2, &value), "{name}: the new default is the shipped one");
        }
        for m in MIGRATIONS {
            for &(name, _, new) in m.lines {
                let shipped = value_of(DEFAULT_BINDINGS, name).unwrap_or_else(|| panic!("{name} is not shipped"));
                assert!(same_keys(new, &shipped), "{name}: {new} is not the shipped {shipped}");
            }
        }
    }

    /// `text` says so of an id that is no message.
    #[test]
    fn every_change_has_its_words() {
        for id in MIGRATIONS.iter().flat_map(|m| [m.title, m.why]) {
            assert!(id.starts_with("change-") && !i18n::text(id).contains(id), "{id}");
        }
    }

    #[test]
    fn the_shipped_file_has_been_through_every_change() {
        let shipped = keychanges::file_version(DEFAULT_BINDINGS).expect("the shipped file says its version");
        assert!(MIGRATIONS.iter().all(|m| version(m.version) <= version(&shipped)), "MigratedTo = {shipped}");
        assert!(pending(DEFAULT_BINDINGS, &Moved::new()).is_empty());
        assert!(MIGRATIONS.windows(2).all(|w| version(w[0].version) <= version(w[1].version)), "oldest first");
        assert!(version(&target()) >= version(&shipped) || version(env!("CARGO_PKG_VERSION")) < version(&shipped));
    }

    #[test]
    fn the_last_release_is_asked_about_all_of_them_as_defaults() {
        let changes = pending(LAST_RELEASE, &Moved::new());
        assert_eq!(changes.len(), MIGRATIONS.len());
        assert!(changes.iter().all(|c| !c.custom), "{changes:?}");
        let menu = &changes[0];
        assert_eq!(menu.lines[0].yours.as_deref(), Some("none, Y"));
        assert_eq!(menu.lines[0].new, "none, Q");
    }

    #[test]
    fn keys_of_their_own_are_marked_and_answered_ones_left_out() {
        let text = LAST_RELEASE.replace("INPUT_VEH_OPEN_VEHICLE_MENU = none, Y", "INPUT_VEH_OPEN_VEHICLE_MENU = none, U");
        let changes = pending(&text, &Moved::new());
        assert!(changes[0].custom && !changes[1].custom);
        // Already the new keys: not asked.
        let text = LAST_RELEASE.replace("INPUT_VEH_OPEN_VEHICLE_MENU = none, Y", "INPUT_VEH_OPEN_VEHICLE_MENU = Q, none");
        assert!(pending(&text, &Moved::new()).iter().all(|c| c.lines[0].name != "INPUT_VEH_OPEN_VEHICLE_MENU"));
        // Brought to this version: nothing.
        let text = format!("{LAST_RELEASE}\nMigratedTo = {}\n", MIGRATIONS.last().unwrap().version);
        assert!(pending(&text, &Moved::new()).is_empty());
        let text = format!("{LAST_RELEASE}\nMigratedTo = 1.2.9\n");
        assert_eq!(pending(&text, &Moved::new()).len(), MIGRATIONS.len());
    }

    /// A new install writes the shipped file, which says its version: nothing to ask, and nothing to write either.
    #[test]
    fn a_new_install_is_not_asked() {
        for moved in [Moved::new(), vec![(b'W', b'Z'), (b'Z', b'W'), (b'Q', b'A'), (b'A', b'Q'), (0xC0, 0xDE)]] {
            let written = for_keyboard(DEFAULT_BINDINGS, &moved);
            assert!(pending(&written, &moved).is_empty());
            assert_eq!(keychanges::file_version(&written), keychanges::file_version(DEFAULT_BINDINGS), "the version survives the layout");
        }
    }

    /// A file made by hand before the first start has no version: only the lines it has with old defaults are asked
    /// about. A copy of the shipped file is asked nothing.
    #[test]
    fn a_hand_made_file_is_asked_only_about_old_keys() {
        let without: String = DEFAULT_BINDINGS.lines().filter(|l| !l.starts_with(VERSION_LINE)).map(|l| format!("{l}\n")).collect();
        assert_eq!(keychanges::file_version(&without), None);
        assert!(pending(&without, &Moved::new()).is_empty(), "the shipped keys are the new ones");
        let old = without.replace("INPUT_VEH_OPEN_VEHICLE_MENU = none, Q", "INPUT_VEH_OPEN_VEHICLE_MENU = none, Y");
        let asked = pending(&old, &Moved::new());
        assert_eq!(asked.len(), 1);
        assert!(!asked[0].custom && asked[0].lines[0].name == "INPUT_VEH_OPEN_VEHICLE_MENU");
    }

    #[test]
    fn versions_compare_as_numbers() {
        assert!(version("1.10.0") > version("1.9.3"));
        assert!(version("v1.3.0") == version("1.3"));
        assert_eq!(version("junk"), [0, 0, 0]);
    }
}
