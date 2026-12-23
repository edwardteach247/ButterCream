//! The text of the mod's menu, in the player's language: Fluent messages, one file a language
//! (`i18n/<language>/menu.ftl`), English for what a language does not have.
//!
//! [`tr!`] is checked against the English file as the crate is built; the tables of ids go through [`text`], and a
//! test looks each of them up. A file of the same name in the mod's own folder (`i18n\<language>\menu.ftl`) wins over
//! the one in the DLL, message by message; what of it cannot be read is left out, with a line in the log.
//!
//! `Language` in the mod's options picks the language ([`refresh`]). The bindings file, the log and the key caps are
//! in English whatever it says.

use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock};

use i18n_embed::fluent::FluentLanguageLoader;
use i18n_embed::{I18nAssets, LanguageLoader};
use unic_langid::LanguageIdentifier;

const ENGLISH: &str = "en";
/// The files' name without `.ftl`, as `i18n.toml` has it for the macro.
const DOMAIN: &str = "menu";

/// A language in the DLL: those the game has.
struct Language {
    tag: &'static str,
    text: &'static str,
    /// Someone who speaks it has read it: Windows in that language is enough to have it. Else it is there only for
    /// who asks for it by name.
    checked: bool,
}

const LANGUAGES: &[Language] = &[
    Language { tag: "en", text: include_str!("../../i18n/en/menu.ftl"), checked: true },
    Language { tag: "fr", text: include_str!("../../i18n/fr/menu.ftl"), checked: false },
    Language { tag: "de", text: include_str!("../../i18n/de/menu.ftl"), checked: false },
    Language { tag: "it", text: include_str!("../../i18n/it/menu.ftl"), checked: false },
    Language { tag: "es-ES", text: include_str!("../../i18n/es-ES/menu.ftl"), checked: false },
    Language { tag: "es-MX", text: include_str!("../../i18n/es-MX/menu.ftl"), checked: false },
    Language { tag: "pt-BR", text: include_str!("../../i18n/pt-BR/menu.ftl"), checked: false },
    Language { tag: "pl", text: include_str!("../../i18n/pl/menu.ftl"), checked: false },
    Language { tag: "ru", text: include_str!("../../i18n/ru/menu.ftl"), checked: false },
    Language { tag: "ja", text: include_str!("../../i18n/ja/menu.ftl"), checked: false },
    Language { tag: "ko", text: include_str!("../../i18n/ko/menu.ftl"), checked: false },
    Language { tag: "zh-Hans", text: include_str!("../../i18n/zh-Hans/menu.ftl"), checked: false },
    Language { tag: "zh-Hant", text: include_str!("../../i18n/zh-Hant/menu.ftl"), checked: false },
];

/// The message `id` of the menu's text, its arguments after it (`tr!("note-unbound", action = label)`). A missing
/// message or argument does not build.
macro_rules! tr {
    ($($args:tt)*) => { i18n_embed_fl::fl!($crate::settings::i18n::loader(), $($args)*) };
}
pub(crate) use tr;

/// A message whose id is in a table; it takes no arguments.
pub fn text(id: &str) -> String {
    loader().get(id)
}

/// `names` one after the other, as in a sentence.
pub(crate) fn list(names: &[String]) -> String {
    names.join(&tr!("list-separator"))
}

/// A message without arguments in English, whatever the menu's language.
pub(crate) fn english(id: &str) -> String {
    static LOADER: LazyLock<Arc<FluentLanguageLoader>> = LazyLock::new(|| load(&[], None));
    LOADER.get(id)
}

/// The message that is a language's own name for itself.
const NAME: &str = "language-name";

/// One of the languages the menu can be switched to.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Choice {
    /// As `Language` in the options has it.
    pub tag: String,
    /// In the language itself.
    pub name: String,
}

/// The languages of the menu, the first the one chosen, and their text.
struct Current {
    all: Vec<Choice>,
    chain: Vec<LanguageIdentifier>,
    loader: Arc<FluentLanguageLoader>,
}

static CURRENT: LazyLock<RwLock<Arc<Current>>> = LazyLock::new(|| RwLock::new(Arc::new(current())));

fn now() -> Arc<Current> {
    #[cfg(test)]
    if let Some(own) = OWN.with_borrow(Clone::clone) {
        return own;
    }
    CURRENT.read().unwrap_or_else(|e| e.into_inner()).clone()
}

#[cfg(test)]
thread_local!(static OWN: std::cell::RefCell<Option<Arc<Current>>> = const { std::cell::RefCell::new(None) });

/// The menu in one of the DLL's languages, on this thread alone.
#[cfg(test)]
pub(crate) fn speak(tag: &str) {
    let available = available(None);
    let chain = choose(Some(tag), &[], &available);
    OWN.set(Some(Arc::new(Current { all: named(&available, None), loader: load(&chain, None), chain })));
}

/// The ids of the messages, as the English file has them.
#[cfg(test)]
pub(crate) fn ids() -> impl Iterator<Item = &'static str> {
    LANGUAGES[0].text.lines().filter(|l| !l.starts_with(['#', ' '])).filter_map(|l| Some(l.split_once(" = ")?.0))
}

/// The languages in the DLL.
#[cfg(test)]
pub(crate) fn languages() -> impl Iterator<Item = &'static str> {
    LANGUAGES.iter().map(|l| l.tag)
}

/// The languages to choose from, the mod's and the player's own, and the place of the one the menu is in.
pub(crate) fn choices() -> (Vec<Choice>, usize) {
    let now = now();
    let tag = now.chain.first().map_or(ENGLISH.to_owned(), ToString::to_string);
    let at = now.all.iter().position(|c| c.tag == tag).unwrap_or(0);
    (now.all.clone(), at)
}

/// `all` with each one's name for itself: the player's file's, the DLL's, else its tag.
fn named(all: &[(LanguageIdentifier, bool)], packs: Option<&Path>) -> Vec<Choice> {
    let name = |text: &str| text.lines().find_map(|l| Some(l.trim_start_matches('\u{FEFF}').strip_prefix(NAME)?.trim_start().strip_prefix('=')?.trim().to_owned())).filter(|n| !n.is_empty());
    all.iter()
        .map(|(tag, _)| {
            let tag = tag.to_string();
            let own = packs.and_then(|p| std::fs::read_to_string(p.join(&tag).join(format!("{DOMAIN}.ftl"))).ok()).and_then(|t| name(&t));
            let built_in = || LANGUAGES.iter().find(|l| l.tag == tag).and_then(|l| name(l.text));
            Choice { name: own.or_else(built_in).unwrap_or_else(|| tag.clone()), tag }
        })
        .collect()
}

pub(crate) fn loader() -> Arc<FluentLanguageLoader> {
    now().loader.clone()
}

/// What a language is written in, as far as the menu's letters go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Script {
    Alphabet,
    Simplified,
    Traditional,
    Japanese,
    Korean,
}

/// The script of the menu's language.
pub(crate) fn script() -> Script {
    now().chain.first().map_or(Script::Alphabet, |tag| match (tag.language.as_str(), chinese(tag)) {
        ("zh", Some("Hant")) => Script::Traditional,
        ("zh", _) => Script::Simplified,
        ("ja", _) => Script::Japanese,
        ("ko", _) => Script::Korean,
        _ => Script::Alphabet,
    })
}

/// Reads the options and the mod folder's files again. The menu does as it opens and as its language is changed in it.
pub fn refresh() {
    let new = Arc::new(current());
    *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = new;
}

fn current() -> Current {
    // Without the mod's folder there is no menu to translate: the launchers' own is in English.
    let dir = crate::native::config_dir();
    let packs = Some(dir.join("i18n"));
    let option = std::fs::read_to_string(dir.join("native-input.ini")).ok().and_then(|t| language_option(&t));
    let available = available(packs.as_deref());
    let chain = choose(option.as_deref(), &windows_languages(), &available);
    tracing::info!(option = option.as_deref().unwrap_or("auto"), chain = ?chain.iter().map(ToString::to_string).collect::<Vec<_>>(), "menu language");
    Current { all: named(&available, packs.as_deref()), loader: load(&chain, packs), chain }
}

/// `Language` in the options' text; `None`: Windows' own (`auto`, or no such line).
fn language_option(text: &str) -> Option<String> {
    let line = text.lines().filter_map(|l| l.split(['#', ';']).next()?.split_once('=')).find(|(n, _)| n.trim().eq_ignore_ascii_case("Language"));
    line.map(|(_, v)| v.trim().to_owned()).filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("auto"))
}

/// The languages there are, and whether each may be had without asking for it by name. A folder of the player's own
/// for a language the DLL does not have is as good as asking.
fn available(packs: Option<&Path>) -> Vec<(LanguageIdentifier, bool)> {
    let mut all: Vec<(LanguageIdentifier, bool)> = LANGUAGES.iter().filter_map(|l| Some((l.tag.parse().ok()?, l.checked))).collect();
    for folder in packs.and_then(|p| std::fs::read_dir(p).ok()).into_iter().flatten().flatten() {
        if !folder.path().join(format!("{DOMAIN}.ftl")).is_file() {
            continue;
        }
        match folder.file_name().to_string_lossy().parse::<LanguageIdentifier>() {
            Ok(tag) if all.iter().any(|a| a.0 == tag) => {}
            Ok(tag) => all.push((tag, true)),
            Err(_) => tracing::warn!(folder = %folder.path().display(), "menu language: the folder's name is not a language, left out"),
        }
    }
    all
}

/// The languages to take the text from, best first; none: English. `option` is the player's choice, else the first of
/// `windows` that there is.
fn choose(option: Option<&str>, windows: &[String], available: &[(LanguageIdentifier, bool)]) -> Vec<LanguageIdentifier> {
    if let Some(option) = option {
        let all: Vec<&LanguageIdentifier> = available.iter().map(|a| &a.0).collect();
        let chain = option.parse().map(|wanted| matching(&wanted, &all)).unwrap_or_default();
        if chain.is_empty() {
            tracing::warn!(option, "menu language: there is none of that name, English is used");
        }
        return chain;
    }
    let free: Vec<&LanguageIdentifier> = available.iter().filter(|a| a.1).map(|a| &a.0).collect();
    windows.iter().filter_map(|w| w.parse().ok()).map(|wanted| matching(&wanted, &free)).find(|chain| !chain.is_empty()).unwrap_or_default()
}

/// Those of `available` that serve who wants `wanted`: that very one, then its language without a region, then of
/// another region. Chinese in the other script is another language.
fn matching(wanted: &LanguageIdentifier, available: &[&LanguageIdentifier]) -> Vec<LanguageIdentifier> {
    let rank = |a: &LanguageIdentifier| match a {
        a if a == wanted => 0,
        a if a.region == wanted.region => 1,
        a if a.region.is_none() => 2,
        _ => 3,
    };
    let mut found: Vec<LanguageIdentifier> =
        available.iter().filter(|a| a.language == wanted.language && (a.language.as_str() != "zh" || chinese(a) == chinese(wanted))).map(|a| (*a).clone()).collect();
    found.sort_by_key(rank);
    found
}

/// The script of Chinese, which has two: as named, or its region's. Another language's only if it names one.
fn chinese(tag: &LanguageIdentifier) -> Option<&str> {
    if let Some(script) = &tag.script {
        return Some(script.as_str());
    }
    let region = tag.region.as_ref().map(|r| r.as_str());
    (tag.language.as_str() == "zh").then_some(if matches!(region, Some("TW" | "HK" | "MO")) { "Hant" } else { "Hans" })
}

/// Windows' display languages, best first (not the region's format, which may be another country's).
fn windows_languages() -> Vec<String> {
    use windows_sys::Win32::Globalization::{GetUserPreferredUILanguages, MUI_LANGUAGE_NAME};
    let (mut count, mut size) = (0, 0);
    // SAFETY: asks for the size, then fills a buffer of that size.
    let names = unsafe {
        if GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, std::ptr::null_mut(), &mut size) == 0 {
            return Vec::new();
        }
        let mut names = vec![0u16; size as usize];
        if GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &mut count, names.as_mut_ptr(), &mut size) == 0 {
            return Vec::new();
        }
        names
    };
    names.split(|&c| c == 0).filter(|n| !n.is_empty()).map(String::from_utf16_lossy).collect()
}

/// The text of `chain`, then English.
fn load(chain: &[LanguageIdentifier], packs: Option<PathBuf>) -> Arc<FluentLanguageLoader> {
    let english: LanguageIdentifier = ENGLISH.parse().unwrap_or_default();
    let loader = FluentLanguageLoader::new(DOMAIN, english.clone());
    let chain = if chain.is_empty() { &[english][..] } else { chain };
    if let Err(e) = loader.load_languages(&Files { packs }, chain) {
        tracing::error!(error = %e, "menu language: not loaded");
    }
    // Marks around the arguments for text of mixed direction: GDI draws them as boxes.
    loader.set_use_isolating(false);
    Arc::new(loader)
}

/// The text files: the player's, then the DLL's.
struct Files {
    packs: Option<PathBuf>,
}

impl I18nAssets for Files {
    fn get_files(&self, path: &str) -> Vec<Cow<'_, [u8]>> {
        let own = self.packs.as_ref().and_then(|p| read_pack(&p.join(path))).map(|t| Cow::Owned(t.into_bytes()));
        let built_in = LANGUAGES.iter().find(|l| path == format!("{}/{DOMAIN}.ftl", l.tag)).map(|l| Cow::Borrowed(l.text.as_bytes()));
        own.into_iter().chain(built_in).collect()
    }

    fn filenames_iter(&self) -> Box<dyn Iterator<Item = String> + '_> {
        Box::new(LANGUAGES.iter().map(|l| format!("{}/{DOMAIN}.ftl", l.tag)))
    }
}

/// A text file of the player's. One that is not UTF-8 would stop the whole load, so it is left out; of one with
/// mistakes in it the good messages are taken.
fn read_pack(path: &Path) -> Option<String> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "menu language: file not read, left out");
            return None;
        }
    };
    let text = match String::from_utf8(bytes) {
        Ok(text) => text.trim_start_matches('\u{FEFF}').replace("\r\n", "\n"),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "menu language: file is not UTF-8, left out");
            return None;
        }
    };
    if let Err((_, errors)) = fluent_syntax::parser::parse_runtime(text.as_str()) {
        for e in errors {
            let line = text.get(..e.pos.start).map_or(0, |before| before.matches('\n').count() + 1);
            tracing::warn!(path = %path.display(), line, error = %e, "menu language: message left out");
        }
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    fn tag(name: &str) -> LanguageIdentifier {
        name.parse().unwrap()
    }

    fn tags(all: &[&str]) -> Vec<(LanguageIdentifier, bool)> {
        all.iter().map(|t| (t.trim_start_matches('?').parse().unwrap(), !t.starts_with('?'))).collect()
    }

    fn chosen(option: Option<&str>, windows: &[&str], available: &[&str]) -> String {
        let windows: Vec<String> = windows.iter().map(|w| (*w).to_owned()).collect();
        choose(option, &windows, &tags(available)).iter().map(ToString::to_string).collect::<Vec<_>>().join(" ")
    }

    const ALL: [&str; 9] = ["en", "fr", "es-ES", "es-MX", "pt-BR", "zh-Hans", "zh-Hant", "ja", "?pl"];

    #[test]
    fn the_nearest_language_there_is_is_chosen() {
        let of = |windows: &str| chosen(None, &[windows], &ALL);
        assert_eq!(of("fr-CA"), "fr");
        assert_eq!(of("es-MX"), "es-MX es-ES");
        assert_eq!(of("es-AR"), "es-ES es-MX", "another region's, before English");
        assert_eq!(of("pt-PT"), "pt-BR");
        assert_eq!((of("zh-HK").as_str(), of("zh-Hant").as_str(), of("zh-TW").as_str()), ("zh-Hant", "zh-Hant", "zh-Hant"));
        assert_eq!((of("zh-CN").as_str(), of("zh-SG").as_str(), of("zh").as_str()), ("zh-Hans", "zh-Hans", "zh-Hans"));
        assert_eq!(chosen(None, &["zh-HK"], &["en", "zh-Hans"]), "", "the other script is no help");
        assert_eq!((of("en-GB").as_str(), of("tlh").as_str(), of("not a language").as_str()), ("en", "", ""));
        // A region's own file, then the language's.
        assert_eq!(chosen(None, &["fr-CA"], &["en", "fr", "fr-CA"]), "fr-CA fr");
        // Windows' second language when there is none of its first.
        assert_eq!(chosen(None, &["cy-GB", "fr-FR", "ja-JP"], &ALL), "fr");
        assert_eq!(chosen(None, &["en-US", "fr-FR"], &ALL), "en");
        assert_eq!(chosen(None, &[], &ALL), "");
    }

    #[test]
    fn one_that_nobody_checked_is_there_for_who_names_it() {
        assert_eq!(chosen(None, &["pl-PL"], &ALL), "");
        assert_eq!(chosen(Some("pl"), &["en-US"], &ALL), "pl");
        assert_eq!(chosen(Some("PL_pl"), &["en-US"], &ALL), "pl");
        assert_eq!(chosen(Some("en"), &["fr-FR"], &ALL), "en");
        assert_eq!(chosen(Some("Klingon"), &["fr-FR"], &ALL), "", "English, not another language");
    }

    #[test]
    fn the_option_is_auto_unless_it_names_one() {
        for auto in ["", "MenuKey = F2", "Language =", "language = AUTO # Windows'", "# Language = fr"] {
            assert_eq!(language_option(auto), None, "{auto}");
        }
        assert_eq!(language_option("MenuKey = F2\r\nlanguage=fr # mine\r\n").as_deref(), Some("fr"));
    }

    /// A folder of text files for a test, gone after it.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str, files: &[(&str, &[u8])]) -> Self {
            let dir = std::env::temp_dir().join(format!("native-input-i18n-{name}-{}", std::process::id()));
            for (tag, bytes) in files {
                std::fs::create_dir_all(dir.join(tag)).unwrap();
                std::fs::write(dir.join(tag).join("menu.ftl"), bytes).unwrap();
            }
            Self(dir)
        }

        fn load(&self, tag: &str) -> Arc<FluentLanguageLoader> {
            load(&[tag.parse().unwrap()], Some(self.0.clone()))
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const ID: &str = "help-saved-at-once";

    #[test]
    fn a_file_of_the_players_wins_message_by_message() {
        let mine = Folder::new("wins", &[("fr", "\u{FEFF}help-saved-at-once = À moi\r\n".as_bytes()), ("eo", b"help-saved-at-once = Mia\n"), ("no language", b"")]);
        assert_eq!(mine.load("fr").get(ID), "À moi");
        assert_eq!(mine.load("eo").get(ID), "Mia");
        let there = available(Some(&mine.0));
        assert_eq!(there.len(), LANGUAGES.len() + 1);
        assert!(there.contains(&(tag("eo"), true)));
        assert!(there.contains(&(tag("fr"), LANGUAGES[1].checked)));
        let names = |packs| named(&available(packs), packs).into_iter().map(|c| c.name).collect::<Vec<_>>();
        let all = names(None);
        assert_eq!((all.len(), all[0].as_str(), all[1].as_str()), (LANGUAGES.len(), "English", "Français"));
        assert!(all.iter().zip(LANGUAGES).all(|(name, l)| name != l.tag), "each says its name");
        assert_eq!(names(Some(&mine.0)), [all, vec!["eo".to_owned()]].concat(), "its tag, if the file does not say");
        let said = Folder::new("said", &[("eo", "\u{FEFF}language-name = Esperanto\r\n".as_bytes())]);
        assert_eq!(names(Some(&said.0)).last().unwrap(), "Esperanto");
    }

    #[test]
    fn a_broken_file_never_stops_the_menu() {
        let french = load(&[tag("fr")], None).get(ID);
        assert_ne!(french, english(ID));
        let bad: [(&str, &[u8]); 6] = [
            ("not-utf8", b"help-saved-at-once = \xFF\xFE\n"),
            ("cut", b"help-saved-at-once = { $n ->\n"),
            ("no-value", b"help-saved-at-once\n= = {{{\n"),
            ("empty", b""),
            ("binary", b"\0\x01\x02MZ\n"),
            ("other", b"no-such-message = x\n"),
        ];
        for (name, bytes) in bad {
            assert_eq!(Folder::new(name, &[("fr", bytes)]).load("fr").get(ID), french, "{name}");
        }
        // The good messages of a file with a bad one.
        let half = Folder::new("half", &[("fr", b"broken = { oops\n\nhelp-saved-at-once = Good\n")]);
        assert_eq!(half.load("fr").get(ID), "Good");
        // One that goes round in circles or wants what it is not given still is some text.
        for (name, text) in [("circle", "help-saved-at-once = { help-saved-at-once }"), ("unknown", "help-saved-at-once = { $what }")] {
            assert!(!Folder::new(name, &[("fr", text.as_bytes())]).load("fr").get(ID).is_empty());
        }
        // Without the folder at all.
        assert_eq!(load(&[tag("fr")], Some("Z:/nowhere".into())).get(ID), french);
    }

    /// The messages of a text: each id with the names of its arguments.
    fn messages(text: &str) -> BTreeMap<String, BTreeSet<String>> {
        use fluent_syntax::ast::{Entry, Expression, InlineExpression, Pattern, PatternElement};
        fn inline(e: &InlineExpression<&str>, found: &mut BTreeSet<String>) {
            match e {
                InlineExpression::VariableReference { id } => {
                    found.insert(id.name.to_owned());
                }
                InlineExpression::Placeable { expression } => of(expression, found),
                InlineExpression::StringLiteral { .. } | InlineExpression::NumberLiteral { .. } => {}
                other => panic!("no terms, functions or other messages here: {other:?}"),
            }
        }
        fn of(e: &Expression<&str>, found: &mut BTreeSet<String>) {
            match e {
                Expression::Inline(e) => inline(e, found),
                Expression::Select { selector, variants } => {
                    inline(selector, found);
                    variants.iter().for_each(|v| pattern(&v.value, found));
                }
            }
        }
        fn pattern(p: &Pattern<&str>, found: &mut BTreeSet<String>) {
            for e in &p.elements {
                match e {
                    PatternElement::Placeable { expression } => of(expression, found),
                    // One line each: GDI draws a line's end as a box.
                    PatternElement::TextElement { value } => assert!(!value.contains('\n'), "{value:?} is on two lines"),
                }
            }
        }
        let resource = fluent_syntax::parser::parse(text).unwrap_or_else(|(_, e)| panic!("{e:?}"));
        let mut all = BTreeMap::new();
        for entry in &resource.body {
            let Entry::Message(m) = entry else { continue };
            let mut found = BTreeSet::new();
            pattern(m.value.as_ref().unwrap_or_else(|| panic!("{} is empty", m.id.name)), &mut found);
            assert!(m.attributes.is_empty() && all.insert(m.id.name.to_owned(), found).is_none(), "{} is there twice", m.id.name);
        }
        all
    }

    /// A language may lack a message (English shows then), but has none that English does not, and puts in the same.
    #[test]
    fn every_language_has_the_messages_of_english() {
        let english = messages(LANGUAGES[0].text);
        for language in &LANGUAGES[1..] {
            for (id, arguments) in messages(language.text) {
                assert_eq!(Some(&arguments), english.get(&id), "{id} in {}", language.tag);
            }
        }
    }

    /// Every id in the code is a message, and every message is in the code.
    #[test]
    fn the_ids_in_the_code_are_the_messages() {
        use crate::settings::{binds, gamesettings, panel};
        let english = messages(LANGUAGES[0].text);
        let tables = binds::ids().into_iter().chain(gamesettings::ids()).chain(panel::ids());
        for id in tables {
            let arguments = english.get(id).unwrap_or_else(|| panic!("no message {id}"));
            assert!(arguments.is_empty(), "{id} wants {arguments:?}, a table gives none");
        }
        let code = [
            include_str!("binds.rs"),
            include_str!("gamesettings.rs"),
            include_str!("i18n.rs"),
            include_str!("keychanges.rs"),
            include_str!("panel.rs"),
            include_str!("panel/keyboard.rs"),
            include_str!("panel/paint.rs"),
            include_str!("../../../larp-native/src/migrate.rs"),
        ];
        let unused: Vec<&String> = english.keys().filter(|id| !code.iter().any(|c| c.contains(&format!("\"{id}\"")))).collect();
        assert!(unused.is_empty(), "nothing shows {unused:?}");
    }

    #[test]
    fn windows_says_its_languages() {
        let all = windows_languages();
        assert!(all.iter().all(|l| l.parse::<LanguageIdentifier>().is_ok()), "{all:?}");
    }
}
