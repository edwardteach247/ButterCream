//! `larp check-files`: read-only `.rpf` (`9FPR` / RPF9) archive integrity
//! verifier (`NS3-6.1`, clean-room design matching `02-larpcity 6e50876b5` spec).
//!
//! Validates every `.rpf` file beneath the game directory without launching the
//! title:
//! - Magic `b"9FPR"` (little-endian RPF9 header), header/table bounds, file count,
//!   version byte (`1 | 2 | 4`), and 16-byte archive size alignment.
//! - Non-zero start/end blocks (catches truncated or zero-filled downloads).
//! - Quick mode (default): sparse evenly spaced page probes expanding around zero
//!   pages to detect large zeroed holes.
//! - Full mode (`--full`): streaming read of every byte checking for I/O errors
//!   or large contiguous all-zero holes (`>= 1 MiB`).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Minimum header size read for RPF9 validation (`0x30` bytes covers magic..version byte).
const HEADER_LEN: usize = 0x30;
/// Tail window checked for unexpected trailing zeros.
const END_CHECK_LEN: u64 = 4096;
/// Page size used by quick sparse probes.
const PROBE_PAGE: u64 = 4096;
/// Number of evenly spaced quick-mode probes per archive.
const QUICK_PROBES: u64 = 32;
/// Streaming read chunk size (`--full`).
const STREAM_CHUNK: usize = 1024 * 1024;
/// Minimum contiguous all-zero run flagged as a damaged hole (1 MiB).
const HOLE_BYTES: u64 = 1024 * 1024;

/// Exit codes: clean, damaged archive(s) found, could not run.
pub(crate) const EXIT_FINE: i32 = 0;
pub(crate) const EXIT_PROBLEMS: i32 = 1;
pub(crate) const EXIT_NOT_CHECKED: i32 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Fine,
    TooShort,
    StartIsZero,
    NotAnArchive,
    HeaderDoesNotFit,
    NotAMultipleOf16,
    EndIsZero,
    Hole { at: u64 },
    ReadError(String),
}

impl Verdict {
    fn is_fine(&self) -> bool {
        matches!(self, Self::Fine)
    }

    fn describe(&self) -> String {
        match self {
            Self::Fine => "header, tail, and sampled regions look intact".to_owned(),
            Self::TooShort => "file is shorter than a 48-byte RPF9 header".to_owned(),
            Self::StartIsZero => "archive header is all zeros".to_owned(),
            Self::NotAnArchive => "missing RPF9 ('9FPR') magic header".to_owned(),
            Self::HeaderDoesNotFit => "RPF9 header/table sizes or file count are inconsistent".to_owned(),
            Self::NotAMultipleOf16 => "archive byte length is not a multiple of 16".to_owned(),
            Self::EndIsZero => "archive tail is all zeros (truncated/corrupted write)".to_owned(),
            Self::Hole { at } => format!("all-zero hole (>= 1 MiB) detected near offset {at:#x}"),
            Self::ReadError(e) => format!("I/O read error: {e}"),
        }
    }
}

#[derive(Clone, Debug)]
struct CheckedFile {
    name: String,
    size: u64,
    verdict: Verdict,
}

#[derive(Default)]
struct ZeroRun {
    run: u64,
}

impl ZeroRun {
    fn scan(&mut self, bytes: &[u8], base_offset: u64) -> Option<u64> {
        for (i, &b) in bytes.iter().enumerate() {
            if b == 0 {
                self.run += 1;
                if self.run >= HOLE_BYTES {
                    return Some((base_offset + i as u64 + 1).saturating_sub(self.run));
                }
            } else {
                self.run = 0;
            }
        }
        None
    }
}

fn is_all_zero(bytes: &[u8]) -> bool {
    bytes.chunks(64).all(|chunk| chunk.iter().fold(0u8, |acc, &b| acc | b) == 0)
}

fn check_header(header: &[u8; HEADER_LEN], size: u64) -> Option<Verdict> {
    let word = |at: usize| -> u64 {
        u64::from(u32::from_le_bytes([
            header[at],
            header[at + 1],
            header[at + 2],
            header[at + 3],
        ]))
    };
    if is_all_zero(header) {
        Some(Verdict::StartIsZero)
    } else if &header[..4] != b"9FPR" {
        Some(Verdict::NotAnArchive)
    } else {
        let header_size = word(0x04);
        let table_size = word(0x08);
        let files = word(0x24);
        if table_size > header_size
            || header_size > size
            || files == 0
            || !matches!(header[0x2c], 1 | 2 | 4)
        {
            Some(Verdict::HeaderDoesNotFit)
        } else if !size.is_multiple_of(16) {
            Some(Verdict::NotAMultipleOf16)
        } else {
            None
        }
    }
}

fn check_reader(file: &mut (impl Read + Seek), size: u64, full: bool) -> io::Result<Verdict> {
    if size < HEADER_LEN as u64 {
        return Ok(Verdict::TooShort);
    }
    let mut header = [0u8; HEADER_LEN];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut header)?;
    if let Some(problem) = check_header(&header, size) {
        return Ok(problem);
    }
    let tail_len = size.min(END_CHECK_LEN) as usize;
    let mut tail = vec![0u8; tail_len];
    file.seek(SeekFrom::Start(size - tail_len as u64))?;
    file.read_exact(&mut tail)?;
    if is_all_zero(&tail) {
        return Ok(Verdict::EndIsZero);
    }
    if full || size <= QUICK_PROBES * HOLE_BYTES {
        file.seek(SeekFrom::Start(0))?;
        let mut buf = vec![0u8; STREAM_CHUNK];
        let mut zeros = ZeroRun::default();
        let mut offset = 0u64;
        while offset < size {
            let take = ((size - offset).min(STREAM_CHUNK as u64)) as usize;
            file.read_exact(&mut buf[..take])?;
            if let Some(at) = zeros.scan(&buf[..take], offset) {
                return Ok(Verdict::Hole { at });
            }
            offset += take as u64;
        }
    } else {
        let pages = size / PROBE_PAGE;
        let mut page = [0u8; PROBE_PAGE as usize];
        let mut around = Vec::new();
        for i in 0..QUICK_PROBES {
            let at = (i * pages / QUICK_PROBES) * PROBE_PAGE;
            file.seek(SeekFrom::Start(at))?;
            file.read_exact(&mut page)?;
            if is_all_zero(&page) {
                let from = at.saturating_sub(HOLE_BYTES);
                let to = (at + HOLE_BYTES).min(size);
                around.resize((to - from) as usize, 0);
                file.seek(SeekFrom::Start(from))?;
                file.read_exact(&mut around)?;
                if let Some(hole_at) = ZeroRun::default().scan(&around, from) {
                    return Ok(Verdict::Hole { at: hole_at });
                }
            }
        }
    }
    Ok(Verdict::Fine)
}

fn check_file(root: &Path, path: &Path, full: bool) -> CheckedFile {
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string();
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => {
            return CheckedFile {
                name: rel,
                size: 0,
                verdict: Verdict::ReadError(e.to_string()),
            };
        }
    };
    let size = meta.len();
    let verdict = File::open(path)
        .and_then(|mut f| check_reader(&mut f, size, full))
        .unwrap_or_else(|e| Verdict::ReadError(e.to_string()));
    CheckedFile {
        name: rel,
        size,
        verdict,
    }
}

fn resolve_game_dir(folder: Option<PathBuf>) -> Option<PathBuf> {
    folder
        .or_else(|| std::env::var_os("LARP_GAME_DIR").map(PathBuf::from))
        .filter(|p| !p.as_os_str().is_empty())
}

pub(crate) fn run(folder: Option<PathBuf>, full: bool) -> i32 {
    let Some(root) = resolve_game_dir(folder) else {
        eprintln!("No game folder specified. Use: larp check-files <GAME_DIR> [--full]");
        return EXIT_NOT_CHECKED;
    };
    if !root.is_dir() {
        eprintln!("Not a directory: {}", root.display());
        return EXIT_NOT_CHECKED;
    }
    let mut archives: Vec<PathBuf> = walkdir::WalkDir::new(&root)
        .into_iter()
        .filter_map(Result::ok)
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .filter(|p| {
            p.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("rpf"))
        })
        .collect();
    archives.sort();
    if archives.is_empty() {
        eprintln!("No .rpf archives found under {}", root.display());
        return EXIT_NOT_CHECKED;
    }
    println!(
        "Checking {} .rpf archives in {} ({} mode)",
        archives.len(),
        root.display(),
        if full { "full" } else { "quick" }
    );
    let mut problems = 0usize;
    for path in &archives {
        let entry = check_file(&root, path, full);
        let mark = if entry.verdict.is_fine() { "OK     " } else { "PROBLEM" };
        println!("{mark} {} ({} bytes): {}", entry.name, entry.size, entry.verdict.describe());
        if !entry.verdict.is_fine() {
            problems += 1;
        }
    }
    println!();
    if problems == 0 {
        println!("{} files checked, no damage found.", archives.len());
        EXIT_FINE
    } else {
        println!("{} files checked, {problems} with a problem.", archives.len());
        EXIT_PROBLEMS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn valid_archive(size: usize) -> Vec<u8> {
        let mut data = vec![0x5Au8; size];
        data[0..4].copy_from_slice(b"9FPR");
        data[4..8].copy_from_slice(&0x100u32.to_le_bytes()); // header_size
        data[8..12].copy_from_slice(&0x80u32.to_le_bytes()); // table_size
        data[0x24..0x28].copy_from_slice(&4u32.to_le_bytes()); // file count
        data[0x2c] = 1; // version byte
        data
    }

    #[test]
    fn validates_rpf9_headers_tails_and_zero_holes() {
        let good = valid_archive(0x4000);
        assert_eq!(
            check_reader(&mut Cursor::new(&good), good.len() as u64, false).unwrap(),
            Verdict::Fine
        );

        let short = vec![0u8; 16];
        assert_eq!(
            check_reader(&mut Cursor::new(&short), short.len() as u64, false).unwrap(),
            Verdict::TooShort
        );

        let mut bad_magic = good.clone();
        bad_magic[0..4].copy_from_slice(b"NOPE");
        assert_eq!(
            check_reader(&mut Cursor::new(&bad_magic), bad_magic.len() as u64, false).unwrap(),
            Verdict::NotAnArchive
        );

        let mut zero_tail = good.clone();
        let len = zero_tail.len();
        zero_tail[len - END_CHECK_LEN as usize..].fill(0);
        assert_eq!(
            check_reader(&mut Cursor::new(&zero_tail), len as u64, false).unwrap(),
            Verdict::EndIsZero
        );

        let bad_align = valid_archive(0x2008);
        assert_eq!(
            check_reader(&mut Cursor::new(&bad_align), bad_align.len() as u64, false).unwrap(),
            Verdict::NotAMultipleOf16
        );

        let mut holey = valid_archive(2 * 1024 * 1024);
        holey[0x1000..0x1000 + HOLE_BYTES as usize].fill(0);
        assert!(matches!(
            check_reader(&mut Cursor::new(&holey), holey.len() as u64, true).unwrap(),
            Verdict::Hole { at: 0x1000 }
        ));
    }
}
