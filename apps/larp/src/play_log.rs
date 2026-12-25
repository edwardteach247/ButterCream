//! Standalone ANSI-stripped play log tee (`Darner`, GPL-3.0-or-later):
//! when `larp` runs interactively attached to a Windows console (and NOT when
//! stdout is already redirected by a launcher or benchmark harness), tees
//! stdout+stderr to `logs/larp-play-<UTC>-<pid>.log` with ANSI color escapes
//! stripped, keeping the 10 newest logs. Disable with `LARP_PLAY_LOG=0`.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

const PREFIX: &str = "larp-play-";
const KEEP: usize = 10;
/// Clean-room per-session rotating log cap (30 MiB, `CR-9`).
const MAX_LOG_BYTES: u64 = 30 << 20;
const USER_MASK: &[u8] = b"<user>";

fn is_path_sep(b: u8) -> bool {
    matches!(b, b'/' | b'\\')
}

enum MatchState {
    No,
    Perhaps,
    Name(usize, usize),
}

/// Streaming `%USERPROFILE%` redactor (`09-darner` `masked.rs`, GPL-3.0-or-later):
/// masks the Windows username segment across `\` / `/` / `\\` forms and split
/// pipe reads inside the async `play.log` writer (`0` frame-thread cost).
struct Mask {
    parts: Vec<Vec<u8>>,
    held: Vec<u8>,
}

impl Mask {
    fn new() -> Self {
        Self::of(&std::env::var("USERPROFILE").unwrap_or_default())
    }

    fn of(profile: &str) -> Self {
        let parts: Vec<Vec<u8>> = profile
            .trim()
            .split(['/', '\\'])
            .filter(|p| !p.is_empty())
            .map(|p| p.as_bytes().to_vec())
            .collect();
        Self {
            parts: if parts.len() < 2 { Vec::new() } else { parts },
            held: Vec::new(),
        }
    }

    fn look(&self, text: &[u8]) -> MatchState {
        let (mut at, mut name) = (0, 0);
        for (i, part) in self.parts.iter().enumerate() {
            if i > 0 {
                let run = text[at..].iter().take_while(|b| is_path_sep(**b)).count();
                match (run, at + run == text.len()) {
                    (_, true) => return MatchState::Perhaps,
                    (0, _) => return MatchState::No,
                    _ => at += run,
                }
            }
            name = at;
            let here = &text[at..];
            let len = part.len().min(here.len());
            if !here[..len].eq_ignore_ascii_case(&part[..len]) {
                return MatchState::No;
            }
            if len < part.len() {
                return MatchState::Perhaps;
            }
            at += len;
        }
        match text.get(at) {
            None => MatchState::Perhaps,
            Some(b) if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-') || !b.is_ascii() => {
                MatchState::No
            }
            Some(_) => MatchState::Name(name, at),
        }
    }

    fn next(&mut self, text: &[u8]) -> Vec<u8> {
        if self.parts.is_empty() {
            return text.to_vec();
        }
        self.held.extend_from_slice(text);
        let first = self.parts[0][0];
        let (mut out, mut copied, mut at) = (Vec::with_capacity(self.held.len()), 0, 0);
        while at < self.held.len() {
            if self.held[at].eq_ignore_ascii_case(&first) {
                match self.look(&self.held[at..]) {
                    MatchState::No => {}
                    MatchState::Perhaps => break,
                    MatchState::Name(from, to) => {
                        out.extend_from_slice(&self.held[copied..at + from]);
                        out.extend_from_slice(USER_MASK);
                        copied = at + to;
                        at = copied;
                        continue;
                    }
                }
            }
            at += 1;
        }
        out.extend_from_slice(&self.held[copied..at]);
        self.held.drain(..at);
        out
    }

    fn rest(&mut self) -> Vec<u8> {
        let mut out = self.next(b"\n");
        out.append(&mut self.held);
        out.pop();
        out
    }
}

/// Rotates `active_path` to `<stem>.1.log` once written bytes reach `max_bytes`,
/// returning a fresh handle at `active_path` so runaway sessions stay bounded.
fn maybe_rotate_log(
    file: &mut std::fs::File,
    active_path: &Path,
    written: &mut u64,
    max_bytes: u64,
) {
    if max_bytes == 0 || *written < max_bytes {
        return;
    }
    let _ = file.flush();
    let rotated = active_path.with_extension("1.log");
    let _ = std::fs::remove_file(&rotated);
    if std::fs::rename(active_path, &rotated).is_ok()
        && let Ok(fresh) = std::fs::File::create(active_path)
    {
        *file = fresh;
        *written = 0;
    }
}

/// Starts the standalone play log when attached to a live console.
/// Skips automatically when `LARP_PLAY_LOG=0` or when stdout is already
/// redirected (e.g. launcher `run-game.ps1` or `buttercream-bench.ps1`).
///
/// # Safety
/// Swaps Windows standard handles; call before spawning worker threads.
pub(crate) unsafe fn start() -> Option<PathBuf> {
    if std::env::var("LARP_PLAY_LOG").is_ok_and(|v| v.trim() == "0") {
        return None;
    }
    #[cfg(windows)]
    {
        if !stdout_is_console() {
            return None;
        }
        let logs = default_logs_dir()?;
        let (path, file) = open_first(&[logs]).ok()?;
        // SAFETY: caller guarantees single-threaded startup before spawning threads.
        if unsafe { tee(file, path.clone()) } { Some(path) } else { None }
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[cfg(windows)]
fn stdout_is_console() -> bool {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Console::{GetConsoleMode, GetStdHandle, STD_OUTPUT_HANDLE};
    // SAFETY: plain console handle query.
    unsafe {
        let console = GetStdHandle(STD_OUTPUT_HANDLE);
        if console.is_null() || console == INVALID_HANDLE_VALUE {
            return false;
        }
        let mut mode = 0u32;
        GetConsoleMode(console, &mut mode) != 0
    }
}

fn default_logs_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let bin = exe.parent()?;
    let root = if bin.file_name().is_some_and(|n| n.eq_ignore_ascii_case("bin")) {
        bin.parent().unwrap_or(bin)
    } else {
        bin
    };
    Some(root.join("logs"))
}

fn open_first(places: &[PathBuf]) -> Result<(PathBuf, std::fs::File), String> {
    let mut why = Vec::new();
    for logs in places {
        match new_log(logs).and_then(|path| std::fs::File::create(&path).map(|f| (path, f))) {
            Ok(made) => return Ok(made),
            Err(e) => why.push(format!("{}: {e}", logs.display())),
        }
    }
    Err(format!("could not create play log ({})", why.join("; ")))
}

fn new_log(logs: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(logs)?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(logs)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(PREFIX) && n.ends_with(".log"))
        })
        .collect();
    old.sort();
    let gone = old.len().saturating_sub(KEEP - 1);
    for p in &old[..gone] {
        let _ = std::fs::remove_file(p);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(logs.join(format!("{PREFIX}{}-{}.log", stamp(now), std::process::id())))
}

fn stamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

fn plain(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i] == 0x1b && text.get(i + 1) == Some(&b'[') {
            i += 2;
            while i < text.len() && !text[i].is_ascii_alphabetic() {
                i += 1;
            }
            i += 1;
        } else {
            out.push(text[i]);
            i += 1;
        }
    }
    out
}

#[cfg(windows)]
unsafe fn tee(mut file: std::fs::File, active_path: PathBuf) -> bool {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_OUTPUT_HANDLE, SetStdHandle, WriteConsoleW,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;

    // SAFETY: creates pipe, spawns reader thread writing to console + file, redirects handles.
    unsafe {
        let console = GetStdHandle(STD_OUTPUT_HANDLE);
        let (mut read, mut write): (HANDLE, HANDLE) = (std::ptr::null_mut(), std::ptr::null_mut());
        if CreatePipe(&mut read, &mut write, std::ptr::null(), 1 << 16) == 0 {
            return false;
        }
        let console_at = console as usize;
        let mut pipe = std::fs::File::from_raw_handle(read);
        let started = std::thread::Builder::new()
            .name("larp-play-log".into())
            .spawn(move || {
                let console = console_at as HANDLE;
                let mut buf = vec![0u8; 1 << 16];
                let mut held: Vec<u8> = Vec::new();
                let mut mask = Mask::new();
                let mut written = 0u64;
                loop {
                    let n = match pipe.read(&mut buf) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    let chunk = &buf[..n];
                    let stripped = plain(chunk);
                    let redacted = mask.next(&stripped);
                    if !redacted.is_empty() && file.write_all(&redacted).is_ok() {
                        written = written.saturating_add(redacted.len() as u64);
                        maybe_rotate_log(&mut file, &active_path, &mut written, MAX_LOG_BYTES);
                    }
                    let _ = file.flush();
                    held.extend_from_slice(chunk);
                    let upto = match std::str::from_utf8(&held) {
                        Ok(_) => held.len(),
                        Err(e) if e.error_len().is_none() => e.valid_up_to(),
                        Err(_) => held.len(),
                    };
                    let text = String::from_utf8_lossy(&held[..upto]);
                    let wide: Vec<u16> = text.encode_utf16().collect();
                    let mut at = 0;
                    while at < wide.len() {
                        let mut wrote = 0u32;
                        let len = (wide.len() - at).min(8192) as u32;
                        if WriteConsoleW(
                            console,
                            wide[at..].as_ptr().cast(),
                            len,
                            &mut wrote,
                            std::ptr::null(),
                        ) == 0
                            || wrote == 0
                        {
                            break;
                        }
                        at += wrote as usize;
                    }
                    held.drain(..upto);
                }
                let tail = mask.rest();
                if !tail.is_empty() && file.write_all(&tail).is_ok() {
                    written = written.saturating_add(tail.len() as u64);
                    maybe_rotate_log(&mut file, &active_path, &mut written, MAX_LOG_BYTES);
                }
                let _ = file.flush();
            });
        if started.is_err() {
            return false;
        }
        SetStdHandle(STD_OUTPUT_HANDLE, write);
        SetStdHandle(STD_ERROR_HANDLE, write);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_codes_are_stripped_and_stamps_format_utc() {
        assert_eq!(plain(b"\x1b[2m2026\x1b[0m \x1b[32mINFO\x1b[0m x"), b"2026 INFO x");
        assert_eq!(stamp(0), "19700101-000000");
        assert_eq!(stamp(20_797 * 86_400 + 3_723), "20261210-010203");
    }

    #[test]
    fn keeps_newest_ten_play_logs() {
        let dir = std::env::temp_dir().join(format!("larp-play-log-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for day in 10..25 {
            std::fs::write(dir.join(format!("{PREFIX}202612{day}-000000-1.log")), "x").unwrap();
        }
        let new = new_log(&dir).unwrap();
        assert!(new.file_name().unwrap().to_string_lossy().starts_with(PREFIX));
        let left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(PREFIX))
            .collect();
        assert_eq!(left.len(), KEEP - 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rotates_play_log_at_size_cap() {
        let dir = std::env::temp_dir().join(format!("larp-play-log-rot-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let active = dir.join("larp-play-test.log");
        let mut f = std::fs::File::create(&active).unwrap();
        let mut written = 0u64;
        f.write_all(b"abcdef").unwrap();
        written += 6;
        maybe_rotate_log(&mut f, &active, &mut written, 5);
        assert_eq!(written, 0);
        assert_eq!(std::fs::read_to_string(active.with_extension("1.log")).unwrap(), "abcdef");
        f.write_all(b"123").unwrap();
        drop(f);
        assert_eq!(std::fs::read_to_string(&active).unwrap(), "123");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn masked(profile: &str, text: &str) -> String {
        let mut mask = Mask::of(profile);
        let mut out = mask.next(text.as_bytes());
        out.extend(mask.rest());
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn userprofile_is_masked_case_insensitively_for_both_separators() {
        for (input, expected) in [
            (r"file=C:\Users\Al Ice\AppData\x.bin end", r"file=C:\Users\<user>\AppData\x.bin end"),
            (r"c:/users/AL ICE/a and C:\Users\Al Ice\b", r"c:/users/<user>/a and C:\Users\<user>\b"),
            (r#"{"at":"C:\\Users\\Al Ice\\x"}"#, r#"{"at":"C:\\Users\\<user>\\x"}"#),
            (r"home C:\Users\Al Ice", r"home C:\Users\<user>"),
            (r"C:\Users\Al Ice2\x C:\Users\Bob\x", r"C:\Users\Al Ice2\x C:\Users\Bob\x"),
            ("C:\\Users\\Al Ice\nnext C", "C:\\Users\\<user>\nnext C"),
        ] {
            assert_eq!(masked(r"C:\Users\Al Ice", input), expected);
        }
        assert_eq!(masked(r"D:\Profiles\Zoë", r"D:\Profiles\Zoë\x"), r"D:\Profiles\<user>\x");
        assert_eq!(masked("", r"C:\Users\Al Ice\x"), r"C:\Users\Al Ice\x");
        assert_eq!(masked("C:", r"C:\x"), r"C:\x");
    }

    #[test]
    fn userprofile_mask_handles_arbitrary_split_boundaries() {
        let text = r"a CC:\Users\Alice\x c:/users/ALICE, C:\User C:\Users\Alicent C:";
        let expected = r"a CC:\Users\<user>\x c:/users/<user>, C:\User C:\Users\Alicent C:";
        for size in 1..text.len() {
            let mut mask = Mask::of(r"C:\Users\Alice");
            let mut out: Vec<u8> = text.as_bytes().chunks(size).flat_map(|c| mask.next(c)).collect();
            out.extend(mask.rest());
            assert_eq!(String::from_utf8(out).unwrap(), expected, "chunk={size}");
        }
    }
}
