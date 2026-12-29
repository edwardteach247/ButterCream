//! The settings file: an ini of `key = value` lines under `[section]`
//! headers, with `;` or `#` comments. Kept as its lines, so that a value
//! changed from the menu replaces only the value and every comment stays.

use larp_game::settings::{Page, SETTINGS, Setting, When};

pub(super) struct File {
    lines: Vec<String>,
}

/// One `key = value` line: its number (from 1), the key and the value,
/// trimmed, without an inline comment.
pub(super) struct Entry<'a> {
    pub(super) line: usize,
    pub(super) key: &'a str,
    pub(super) value: &'a str,
}

/// The key and the byte range of its value, excluding whitespace and comments.
fn entry(line: &str) -> Option<(&str, std::ops::Range<usize>)> {
    let t = line.trim_start();
    if t.is_empty() || t.starts_with([';', '#', '[']) {
        return None;
    }
    let (key, value) = t.split_once('=')?;
    let value = value.trim_start();
    let start = line.len() - value.len();
    let value = value.split([';', '#']).next()?.trim_end();
    Some((key.trim(), start..start + value.len()))
}

/// The file's text: UTF-8, or UTF-16 with its byte order mark (PowerShell 5's `>` and
/// `Out-File`, Notepad's "Unicode"); anything else as UTF-8 with invalid bytes replaced
/// (`03-gimzzy` `e64c728`). Returns `(text, exact)` where `exact` is `false` when
/// replacement characters were introduced.
pub(super) fn decode(bytes: &[u8]) -> (String, bool) {
    let utf16 = |to_unit: fn([u8; 2]) -> u16| {
        let units: Vec<u16> = bytes[2..]
            .chunks(2)
            .map(|c| to_unit([c[0], *c.get(1).unwrap_or(&0)]))
            .collect();
        let exact = bytes.len().is_multiple_of(2)
            && char::decode_utf16(units.iter().copied()).all(|c| c.is_ok());
        (String::from_utf16_lossy(&units), exact)
    };
    let (text, exact) = match bytes {
        [0xFF, 0xFE, ..] => utf16(u16::from_le_bytes),
        [0xFE, 0xFF, ..] => utf16(u16::from_be_bytes),
        _ => match std::str::from_utf8(bytes) {
            Ok(text) => (text.to_owned(), true),
            Err(_) => (String::from_utf8_lossy(bytes).into_owned(), false),
        },
    };
    // Strip NUL bytes left by NTFS crash/BSOD zero-fill recovery (`A-24`, `47-clancy-larp`).
    if text.contains('\0') {
        (text.replace('\0', ""), false)
    } else {
        (text, exact)
    }
}

/// The section a page's options are in.
pub(super) fn section(page: Page) -> &'static str {
    match page {
        Page::Picture => "picture",
        Page::Untested => "untested",
    }
}

impl File {
    pub(super) fn parse(text: &str) -> File {
        File {
            lines: text.lines().map(str::to_owned).collect(),
        }
    }

    /// Lines that are not entries, comments, blank or a section header.
    pub(super) fn strays(&self) -> impl Iterator<Item = usize> + '_ {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            let t = l.trim();
            let plain = t.is_empty()
                || t.starts_with([';', '#'])
                || (t.starts_with('[') && t.ends_with(']'));
            (!plain && entry(l).is_none()).then_some(i + 1)
        })
    }

    pub(super) fn entries(&self) -> impl Iterator<Item = Entry<'_>> {
        self.lines.iter().enumerate().filter_map(|(i, l)| {
            entry(l).map(|(key, value)| Entry {
                line: i + 1,
                key,
                value: &l[value],
            })
        })
    }

    /// Update the last occurrence in place. Append missing keys to their
    /// section and missing sections to the end of the file.
    pub(super) fn set(&mut self, key: &str, value: &str, page: Page) {
        for line in self.lines.iter_mut().rev() {
            if let Some((k, range)) = entry(line)
                && k == key
            {
                line.replace_range(range, value);
                return;
            }
        }
        let line = format!("{key} = {value}");
        let header = format!("[{}]", section(page));
        match self.lines.iter().position(|l| l.trim() == header) {
            Some(start) => {
                // After the section's last entry, or its header.
                let end = self.lines[start + 1..]
                    .iter()
                    .position(|l| l.trim().starts_with('['))
                    .map_or(self.lines.len(), |n| start + 1 + n);
                let after = (start + 1..end)
                    .rev()
                    .find(|&i| entry(&self.lines[i]).is_some())
                    .unwrap_or(start);
                self.lines.insert(after + 1, line);
            }
            None => {
                self.lines.push(String::new());
                self.lines.push(header);
                self.lines.push(line);
            }
        }
    }

    pub(super) fn text(&self) -> String {
        let mut text = self.lines.join("\n");
        text.push('\n');
        text
    }
}

/// The values an option takes, for its comment and for a warning.
pub(super) fn values(setting: &Setting) -> String {
    let numbers: Vec<Option<i64>> = setting
        .choices
        .iter()
        .map(|c| c.text.parse::<i64>().ok().filter(|&n| n as f64 == c.value))
        .collect();
    let consecutive = numbers.len() > 4
        && numbers.iter().all(Option::is_some)
        && numbers
            .windows(2)
            .all(|w| w[1].unwrap() == w[0].unwrap() + 1);
    if consecutive {
        return format!(
            "default, {} to {}",
            setting.choices[0].text,
            setting.choices[setting.choices.len() - 1].text
        );
    }
    let mut out = String::from("default");
    for c in setting.choices {
        out.push_str(", ");
        out.push_str(c.text);
    }
    out
}

/// When a change takes effect, as the file's comments say it (always English).
pub(super) fn when(when: When) -> String {
    match when {
        When::Now => "Takes effect at once.".into(),
        When::Reset => "Takes effect at once: the title makes its renderer's resources again.".into(),
        When::Start(why) => format!("Takes effect at the next start ({why})."),
    }
}

/// Localised version of [`when`] for the F10 overlay menu.
pub(super) fn when_localized(when: When) -> String {
    match when {
        When::Now => larp_core::i18n::text("menu.effect.now").to_owned(),
        When::Reset => larp_core::i18n::text("menu.effect.reset").to_owned(),
        When::Start(why) => larp_core::i18n::format("menu.effect.start", &[&localize_start_reason(why)]),
    }
}

fn localize_start_reason(why: &str) -> &str {
    let key = match why {
        "the title makes its window and back buffers at this size once, at start" => "setting.start_reason.resolution",
        "no hook of the condition of the settings manager's update" => "setting.start_reason.no_update_hook",
        "neither DLSS nor FSR is there, or no hook of the title's frame reset" => "setting.start_reason.no_upscaler_or_reset",
        _ => return why,
    };
    larp_core::i18n::text(key)
}

/// The file as it is written when there is none: every option at its
/// default, which leaves the title's own values.
pub(super) fn default_text() -> String {
    let mut out = String::from(
        "; The compatibility layer's settings for this title: the title's graphics settings, which the
; console build has no menu for, and the layer's own options.
;
; `default` leaves the title's own value (the layer's, for one of the layer's options): with every key at
; default this file changes nothing. The menu over the game (F10) shows the same options and writes
; each change here at once, keeping these comments. An environment variable that sets the same thing
; (each option's comment names it) wins over this file. Unknown keys and values not listed are
; reported in the log and ignored.
",
    );
    for page in [Page::Picture, Page::Untested] {
        out.push('\n');
        match page {
            Page::Picture => out.push_str("; Settings whose effect was read in the title's code.\n"),
            Page::Untested => out.push_str(
                "; Untested: settings the title reads whose effect on this host is not known. Quality levels:\n\
                 ; low, medium, high, ultra.\n",
            ),
        }
        out.push_str(&format!("[{}]\n", section(page)));
        for s in SETTINGS.iter().filter(|s| s.page == page) {
            out.push('\n');
            out.push_str(&format!("; {}. {}\n", s.label, s.about));
            let mut tail = format!("Values: {}. {}", values(s), when(s.when));
            if let Some(var) = s.env {
                tail.push_str(&format!(" {var} wins over it."));
            }
            out.push_str(&format!("; {tail}\n"));
            out.push_str(&format!("{} = default\n", s.key));
        }
        if page == Page::Picture {
            out.push('\n');
            out.push_str("; Heat haze shimmer. Atmospheric heat-haze distortion pass; turning off skips the pass live at zero GPU pass cost.\n");
            out.push_str("; Values: default, off, on. Takes effect live with zero shader-cache invalidation. LARP_HEAT_HAZE wins over it.\n");
            out.push_str("heat_haze = default\n");
        }
    }
    out
}

/// Reads an INI file for compare-and-swap writes (`Ok(None)` when absent).
/// Uses [`decode`] so UTF-8 and UTF-16 BOM files match cleanly.
#[allow(dead_code)] // Re-exported by coordinator in settings.rs.
pub(crate) fn read_ini_for_cas(path: &std::path::Path) -> std::io::Result<Option<String>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(decode(&bytes).0)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// Atomically writes `text` to `path` via a per-writer exclusive temp file,
/// refusing to overwrite when the file on disk no longer matches `previous`
/// (`#4951`).
#[allow(dead_code)] // Re-exported by coordinator in settings.rs.
pub(crate) fn save_ini_checked(
    path: &std::path::Path,
    text: &str,
    previous: Option<&str>,
) -> std::io::Result<()> {
    save_ini_checked_with(path, text, previous, |temp, dest| std::fs::rename(temp, dest))
}

#[allow(dead_code)] // Re-exported by coordinator in settings.rs.
pub(crate) fn save_ini_checked_with(
    path: &std::path::Path,
    text: &str,
    previous: Option<&str>,
    mut publish: impl FnMut(&std::path::Path, &std::path::Path) -> std::io::Result<()>,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    super::save_ini_with(path, text, |temp, dest| {
        let current = read_ini_for_cas(dest)?;
        if current.as_deref() != previous {
            return Err(std::io::Error::other("settings file changed while saving"));
        }
        publish(temp, dest)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_replaces_only_the_last_value_and_keeps_inline_comments() {
        let text = "[picture]\nhdr = on ; earlier\n\thdr\t=  off\t# old = off\nfov=80; note\n";
        let mut file = File::parse(text);
        file.set("hdr", "default", Page::Picture);
        file.set("fov", "85", Page::Picture);
        assert_eq!(
            file.text(),
            "[picture]\nhdr = on ; earlier\n\thdr\t=  default\t# old = off\nfov=85; note\n"
        );
        assert_eq!(file.entries().last().unwrap().value, "85");
    }

    #[test]
    fn save_ini_checked_rejects_concurrent_edit_and_creation() {
        let dir = std::env::temp_dir().join(format!(
            "larp-file-cas-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("controls.ini");

        // Concurrent creation when caller observed missing file.
        std::fs::write(&path, "sensitivity = 2.0\n").unwrap();
        assert!(save_ini_checked(&path, "sensitivity = 1.5\n", None).is_err());
        assert_eq!(read_ini_for_cas(&path).unwrap().as_deref(), Some("sensitivity = 2.0\n"));

        // Matching previous succeeds.
        save_ini_checked(&path, "sensitivity = 1.5\n", Some("sensitivity = 2.0\n")).unwrap();
        assert_eq!(read_ini_for_cas(&path).unwrap().as_deref(), Some("sensitivity = 1.5\n"));

        // Stale previous refuses to overwrite concurrent edit.
        std::fs::write(&path, "sensitivity = 3.0\n").unwrap();
        assert!(save_ini_checked(&path, "sensitivity = 1.2\n", Some("sensitivity = 1.5\n")).is_err());
        assert_eq!(read_ini_for_cas(&path).unwrap().as_deref(), Some("sensitivity = 3.0\n"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decode_strips_nul_bytes_from_zero_filled_and_utf16_inputs() {
        let zeros = [0u8; 4096];
        let (text, exact) = decode(&zeros);
        assert!(text.is_empty());
        assert!(!exact);

        let (text, exact) = decode(b"[picture]\nhdr = on\0\0\n");
        assert_eq!(text, "[picture]\nhdr = on\n");
        assert!(!exact);

        let mut utf16 = vec![0xFF, 0xFE];
        for ch in "a\0b".encode_utf16() {
            utf16.extend_from_slice(&ch.to_le_bytes());
        }
        let (text, exact) = decode(&utf16);
        assert_eq!(text, "ab");
        assert!(!exact);

        let (text, exact) = decode(b"[picture]\nhdr = on\n");
        assert_eq!(text, "[picture]\nhdr = on\n");
        assert!(exact);
    }
}
