//! Offline achievement progress, recorded in `achievements.txt` beside
//! `settings.ini` (`larpcity/larp` #3313 / #3188, GPL-3.0-or-later).
//!
//! Passively observes `POST https://achievements.xboxlive.com/users/<user>/achievements/<scid>/update`
//! bodies handed to `XUserGetTokenAndSignatureAsync` while still returning
//! `FAILED_TO_GET_TOKEN` unchanged.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;

pub(crate) const FILE: &str = "achievements.txt";
pub(crate) const MAX_BODY: usize = 64 << 10;
const MAX_IDS: usize = 1024;
const MAX_DEPTH: usize = 16;

const HEADER: &str =
    "# larp achievement progress: <id>\\t<percent>, the highest the title reported\n";

pub(crate) type Progress = BTreeMap<u32, u8>;

pub(crate) fn is_endpoint(url: &str) -> bool {
    let Some(rest) = url
        .get(..8)
        .filter(|s| s.eq_ignore_ascii_case("https://"))
        .and_then(|_| url.get(8..))
    else {
        return false;
    };
    let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    let host = authority.strip_suffix(":443").unwrap_or(authority);
    if !host.eq_ignore_ascii_case("achievements.xboxlive.com") || path.contains(['?', '#']) {
        return false;
    }
    let parts: Vec<&str> = path.split('/').collect();
    matches!(
        parts.as_slice(),
        ["", "users", user, "achievements", scid, "update"] if !user.is_empty() && !scid.is_empty()
    )
}

pub(crate) fn is_update(method: &str, url: &str) -> bool {
    method == "POST" && is_endpoint(url)
}

#[derive(Debug)]
enum Json {
    Null,
    Bool,
    Num(f64, bool),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

fn parse_json(text: &str) -> Option<Json> {
    let mut p = Parser { b: text.as_bytes(), i: 0 };
    let value = p.value(0)?;
    p.space();
    (p.i == p.b.len()).then_some(value)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, word: &[u8]) -> Option<()> {
        let end = self.i.checked_add(word.len())?;
        (self.b.get(self.i..end)? == word).then(|| self.i = end)
    }

    fn value(&mut self, depth: usize) -> Option<Json> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.space();
        match self.peek()? {
            b'{' => self.object(depth),
            b'[' => self.array(depth),
            b'"' => self.string().map(Json::Str),
            b't' => self.eat(b"true").map(|()| Json::Bool),
            b'f' => self.eat(b"false").map(|()| Json::Bool),
            b'n' => self.eat(b"null").map(|()| Json::Null),
            b'-' | b'0'..=b'9' => self.number(),
            _ => None,
        }
    }

    fn object(&mut self, depth: usize) -> Option<Json> {
        self.i += 1;
        let mut fields = Vec::new();
        self.space();
        if self.peek()? == b'}' {
            self.i += 1;
            return Some(Json::Obj(fields));
        }
        loop {
            self.space();
            let key = self.string()?;
            self.space();
            self.eat(b":")?;
            fields.push((key, self.value(depth + 1)?));
            self.space();
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Some(Json::Obj(fields));
                }
                _ => return None,
            }
        }
    }

    fn array(&mut self, depth: usize) -> Option<Json> {
        self.i += 1;
        let mut items = Vec::new();
        self.space();
        if self.peek()? == b']' {
            self.i += 1;
            return Some(Json::Arr(items));
        }
        loop {
            items.push(self.value(depth + 1)?);
            self.space();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Some(Json::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn string(&mut self) -> Option<String> {
        if self.peek()? != b'"' {
            return None;
        }
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while !matches!(self.peek()?, b'"' | b'\\' | 0..0x20) {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.b[start..self.i]).ok()?);
            match self.peek()? {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.i += 1;
                    let c = match self.peek()? {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            self.i += 1;
                            let unit = self.hex4()?;
                            self.i -= 1;
                            char::from_u32(u32::from(unit)).unwrap_or('\u{FFFD}')
                        }
                        _ => return None,
                    };
                    self.i += 1;
                    out.push(c);
                }
                _ => return None,
            }
        }
    }

    fn hex4(&mut self) -> Option<u16> {
        let digits = std::str::from_utf8(self.b.get(self.i..self.i.checked_add(4)?)?).ok()?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        self.i += 4;
        u16::from_str_radix(digits, 16).ok()
    }

    fn number(&mut self) -> Option<Json> {
        let start = self.i;
        let digits = |p: &mut Self| {
            let from = p.i;
            while matches!(p.peek(), Some(b'0'..=b'9')) {
                p.i += 1;
            }
            p.i > from
        };
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        if self.peek() == Some(b'0') {
            self.i += 1;
        } else if !digits(self) {
            return None;
        }
        let mut whole = true;
        if self.peek() == Some(b'.') {
            self.i += 1;
            whole = false;
            if !digits(self) {
                return None;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            whole = false;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !digits(self) {
                return None;
            }
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).ok()?;
        Some(Json::Num(text.parse().ok()?, whole))
    }
}

fn id_of(value: &Json) -> Option<u32> {
    match value {
        Json::Str(s) if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => s.parse().ok(),
        Json::Num(n, true) if *n >= 0.0 && *n <= f64::from(u32::MAX) => Some(*n as u32),
        _ => None,
    }
}

fn percent_of(value: &Json) -> Option<u8> {
    let n = match value {
        Json::Num(n, _) => *n,
        Json::Str(s) if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => s.parse().ok()?,
        _ => return None,
    };
    (n.is_finite() && n >= 0.0).then(|| n.min(100.0) as u8)
}

pub(crate) fn parse_update(body: &[u8]) -> Option<Progress> {
    if body.len() > MAX_BODY {
        return None;
    }
    let body = body.strip_suffix(b"\0").unwrap_or(body);
    let json = parse_json(std::str::from_utf8(body).ok()?)?;
    let Json::Arr(items) = json.get("achievements")? else {
        return None;
    };
    let mut out = Progress::new();
    for item in items {
        let (Some(id), Some(percent)) = (
            item.get("id").and_then(id_of),
            item.get("percentComplete").and_then(percent_of),
        ) else {
            continue;
        };
        raise(&mut out, id, percent);
    }
    Some(out)
}

fn raise(kept: &mut Progress, id: u32, percent: u8) -> bool {
    if let Some(at) = kept.get_mut(&id) {
        let up = percent > *at;
        if up {
            *at = percent;
        }
        return up;
    }
    if kept.len() >= MAX_IDS {
        return false;
    }
    kept.insert(id, percent);
    true
}

pub(crate) fn parse_file(text: &str) -> Option<(Progress, usize)> {
    let mut out = Progress::new();
    let (mut lines, mut skipped) = (0, 0);
    for line in text.trim_start_matches('\u{FEFF}').lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        lines += 1;
        let mut f = line.split_whitespace();
        let (Some(id), Some(percent), None) = (
            f.next().and_then(|t| t.parse::<u32>().ok()),
            f.next().and_then(|t| t.parse::<u32>().ok()),
            f.next(),
        ) else {
            skipped += 1;
            continue;
        };
        raise(&mut out, id, percent.min(100) as u8);
    }
    (lines == 0 || !out.is_empty()).then_some((out, skipped))
}

pub(crate) fn format_file(progress: &Progress) -> String {
    let mut out = String::from(HEADER);
    for (id, percent) in progress {
        out.push_str(&format!("{id}\t{percent}\n"));
    }
    out
}

pub(crate) fn merge(kept: &mut Progress, update: &Progress) -> Vec<(u32, u8)> {
    update
        .iter()
        .filter(|&(&id, &percent)| raise(kept, id, percent))
        .map(|(&id, &percent)| (id, percent))
        .collect()
}

fn decode_text(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], word: fn([u8; 2]) -> u16| {
        let words = rest.chunks_exact(2).map(|c| word([c[0], c[1]]));
        let mut text: String = char::decode_utf16(words)
            .map(|c| c.unwrap_or('\u{FFFD}'))
            .collect();
        if !rest.len().is_multiple_of(2) {
            text.push('\u{FFFD}');
        }
        text
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

pub(crate) fn read_file(path: &Path) -> std::io::Result<Progress> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Progress::new()),
        Err(e) => return Err(e),
    };
    let text = decode_text(&bytes);
    let (progress, skipped) = parse_file(&text)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "no valid line"))?;
    if skipped > 0 {
        tracing::warn!(
            path = %path.display(),
            skipped,
            "achievements: lines not understood, dropped at the next write"
        );
    }
    Ok(progress)
}

pub(crate) fn write_file(path: &Path, progress: &Progress) -> std::io::Result<()> {
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        std::fs::create_dir_all(dir)?;
    }
    let mut new = path.as_os_str().to_owned();
    new.push(".new");
    let written =
        std::fs::write(&new, format_file(progress)).and_then(|()| std::fs::rename(&new, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    written
}

struct State {
    kept: Option<Progress>,
    frozen: bool,
    unsaved: bool,
}

static STATE: Mutex<State> = Mutex::new(State { kept: None, frozen: false, unsaved: false });

pub(crate) fn noted_update(body: &[u8]) {
    let Some(update) = parse_update(body) else {
        tracing::debug!(body_size = body.len(), "achievements: update body not understood");
        return;
    };
    if update.is_empty() {
        return;
    }
    let title = crate::runtime::title();
    if title.storage.as_os_str().is_empty() {
        tracing::debug!("achievements: no data folder, progress not recorded");
        return;
    }
    let path = title.achievements_file();
    let mut problem = None;
    let (raised, frozen) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *state;
        if state.kept.is_none() {
            state.kept = Some(read_file(&path).unwrap_or_else(|e| {
                state.frozen = true;
                problem = Some(format!("could not read, progress kept for this run only: {e}"));
                Progress::new()
            }));
        }
        let kept = state.kept.get_or_insert_with(Progress::new);
        let raised = merge(kept, &update);
        if !state.frozen && (state.unsaved || !raised.is_empty()) {
            state.unsaved = false;
            if let Err(e) = write_file(&path, kept) {
                state.unsaved = true;
                problem = Some(format!("could not write, will try again: {e}"));
            }
        }
        (raised, state.frozen)
    };
    if let Some(problem) = problem {
        tracing::warn!(path = %path.display(), "achievements: {problem}");
    }
    for (id, percent) in raised {
        if percent == 100 && !frozen {
            tracing::info!(id, "achievement unlocked");
            larp_gpu::overlay::show_toast_at_top(
                "Achievement Unlocked",
                &format!("Achievement #{id} completed (100%)"),
                std::time::Duration::from_secs(6),
            );
        } else {
            tracing::debug!(id, percent, "achievement progress");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "https://achievements.xboxlive.com/users/xuid(1234)/achievements/00000000-0000-0000-0000-000000000000/update";

    fn p(pairs: &[(u32, u8)]) -> Progress {
        pairs.iter().copied().collect()
    }

    #[test]
    fn only_post_to_the_update_endpoint() {
        assert!(is_update("POST", URL));
        assert!(is_update("POST", &URL.replace(".com/", ".com:443/")));
        assert!(!is_update("GET", URL));
        assert!(!is_update("POST", &format!("{URL}?x=1")));
        assert!(!is_update("POST", "https://achievements.xboxlive.com/users//achievements/y/update"));
    }

    #[test]
    fn parses_valid_and_rejects_malformed_updates() {
        let body = br#"{"action":"progressUpdate","achievements":[{"id":"3","percentComplete":100},{"id":12,"percentComplete":40}]}"#;
        assert_eq!(parse_update(body), Some(p(&[(3, 100), (12, 40)])));
        assert_eq!(parse_update(b"{\"achievements\":[{\"id\":\"8\",\"percentComplete\":100},{\"id\":\"8\",\"percentComplete\":30}]}\0"), Some(p(&[(8, 100)])));
        assert_eq!(parse_update(br#"{"achievements":[{"id":"1","percentComplete":100},]}"#), None);
        assert_eq!(parse_update(br#"{"other":[]}"#), None);
    }

    #[test]
    fn file_round_trip_and_utf16_decoding() {
        let dir = std::env::temp_dir().join(format!("larp-achievements-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(FILE);
        write_file(&path, &p(&[(1, 40), (3, 100)])).unwrap();
        assert_eq!(read_file(&path).unwrap(), p(&[(1, 40), (3, 100)]));

        let mut utf16 = vec![0xFF, 0xFE];
        utf16.extend("7\t90\r\n".encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&path, &utf16).unwrap();
        assert_eq!(read_file(&path).unwrap(), p(&[(7, 90)]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
