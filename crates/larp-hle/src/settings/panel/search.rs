//! The search of the bindings: what the keyboard types into it, and what it finds.

use windows_sys::Win32::Globalization::{FoldStringW, MAP_COMPOSITE};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetKeyboardLayout, MAPVK_VK_TO_VSC, MapVirtualKeyExW, ToUnicodeEx};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::{Bind, binds, i18n};

/// The letter that key `vk` types with the keys `held`, on the keyboard layout of the window in front. A key that only
/// puts an accent on the next one types none: the search does not look at accents.
pub(super) fn typed(vk: u8, held: &[u8]) -> Option<char> {
    let mut state = [0u8; 256];
    // Each side's own code goes with the one for both.
    for (both, sides) in [(0x10, [0xA0, 0xA1]), (0x11, [0xA2, 0xA3]), (0x12, [0xA4, 0xA5])] {
        if held.contains(&both) || sides.iter().any(|s| held.contains(s)) {
            state[usize::from(both)] = 0x80;
        }
    }
    let mut out = [0u16; 8];
    // Bit 2: the keyboard's own state, with an accent waiting in it, is left alone.
    const LEAVE_STATE: u32 = 1 << 2;
    // SAFETY: plain queries; the state and the buffer are ours, and the length given is the buffer's.
    let count = unsafe {
        let layout = GetKeyboardLayout(GetWindowThreadProcessId(GetForegroundWindow(), std::ptr::null_mut()));
        let scan = MapVirtualKeyExW(u32::from(vk), MAPVK_VK_TO_VSC, layout);
        ToUnicodeEx(u32::from(vk), scan, state.as_ptr(), out.as_mut_ptr(), out.len() as i32, LEAVE_STATE, layout)
    };
    let text = usize::try_from(count).ok().and_then(|n| out.get(..n)).map(String::from_utf16_lossy).unwrap_or_default();
    let mut typed = text.chars();
    match (typed.next(), typed.next()) {
        (Some(c), None) if !c.is_control() => c.to_lowercase().next(),
        // No layout to ask.
        (None, _) if vk.is_ascii_uppercase() || vk.is_ascii_digit() => Some(char::from(vk).to_ascii_lowercase()),
        _ => None,
    }
}

/// `text` as the search compares it: small letters without their accents.
fn plain(text: &str) -> String {
    let wide: Vec<u16> = text.to_lowercase().encode_utf16().collect();
    // Every letter apart from its accents: a few characters each at most.
    let mut apart = vec![0u16; wide.len() * 4 + 1];
    // SAFETY: both buffers are ours, with their lengths. An empty text or one with no room gives 0.
    let len = unsafe { FoldStringW(MAP_COMPOSITE, wide.as_ptr(), wide.len() as i32, apart.as_mut_ptr(), apart.len() as i32) };
    let apart = if len > 0 { String::from_utf16_lossy(&apart[..len as usize]) } else { text.to_lowercase() };
    let mut out = String::with_capacity(apart.len());
    for c in apart.chars() {
        match c {
            // A letter of its own, not an accented one.
            '\u{306}' if out.ends_with('\u{438}') => out.push(c),
            '\u{300}'..='\u{36F}' => {}
            'œ' => out.push_str("oe"),
            'æ' => out.push_str("ae"),
            'ß' => out.push_str("ss"),
            'ø' => out.push('o'),
            'ł' => out.push('l'),
            'ı' => out.push('i'),
            '\u{A0}' => out.push(' '),
            '\u{2019}' => out.push('\''),
            c => out.push(c),
        }
    }
    out
}

/// Whether `c` is of a script that sets no spaces between its words, or whose words the search may begin inside.
fn is_east_asian(c: char) -> bool {
    matches!(c, '\u{1100}'..='\u{11FF}' | '\u{3040}'..='\u{30FF}' | '\u{3400}'..='\u{9FFF}' | '\u{AC00}'..='\u{D7A3}')
}

/// Whether `bind` is one the search means: a word of its name or section begins so, in the menu's language or in
/// English, or its key is called that.
pub(super) fn matches(bind: &Bind, search: &str) -> bool {
    let search = plain(search.trim());
    let Some(first) = search.chars().next() else { return true };
    let begins = |text: &str| {
        let text = plain(text);
        text.match_indices(search.as_str()).any(|(at, _)| is_east_asian(first) || !text[..at].ends_with(char::is_alphanumeric))
    };
    let key = |k: &String| [k, &binds::cap_text(k), binds::bare(k).0].iter().any(|k| plain(k) == search);
    begins(&bind.label)
        || begins(&bind.english)
        || begins(&i18n::text(bind.section))
        || begins(&i18n::english(bind.section))
        || bind.keys.iter().any(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bind(label: &str, english: &str, key: &str) -> Bind {
        Bind { lines: Vec::new(), label: label.into(), english: english.into(), section: "section-foot", axis: None, keys: vec![key.into()], default: None }
    }

    #[test]
    fn names_are_found_in_both_languages_and_without_their_accents() {
        let crouch = bind("S\u{2019}accroupir / Discrétion", "Crouch / Stealth", "Ctrl");
        for found in ["discr", "DISCRÉTION", "discretion", "accroupir", "s'acc", "crouch", "stea", "ctrl", "on foot", ""] {
            assert!(matches(&crouch, found), "{found}");
        }
        for not in ["crétion", "outch", "ctr", "x"] {
            assert!(!matches(&crouch, not), "{not}");
        }
        assert!(matches(&bind("Coup de cœur", "", "é"), "coeur") && matches(&bind("", "", "é"), "é"));
    }

    #[test]
    fn letters_of_other_scripts_stay_apart() {
        assert_eq!(plain("Ёлка й"), "елка и\u{306}");
        assert_eq!(plain("Straße Łódź"), "strasse lodz");
        // No spaces between words: anywhere in the name.
        assert!(matches(&bind("武器ホイール", "Weapon wheel", "Tab"), "ホイ") && matches(&bind("무기 선택", "Weapon wheel", "Tab"), "기"));
        assert!(!matches(&bind("武器ホイール", "Weapon wheel", "Tab"), "車"));
    }

    #[test]
    fn a_key_types_what_the_layout_has_on_it() {
        // Whatever the layout here, some letter or sign; never one for Enter, Escape or with Ctrl.
        assert!(typed(b'S', &[b'S']).is_some_and(|c| !c.is_control() && !c.is_uppercase()));
        assert_eq!(typed(b'S', &[0x10, b'S']), typed(b'S', &[b'S']));
        assert_eq!((typed(0x20, &[]), typed(0x0D, &[]), typed(0x1B, &[]), typed(0x10, &[0x10])), (Some(' '), None, None, None));
    }
}
