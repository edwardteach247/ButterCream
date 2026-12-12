//! Read one launcher or play log and report startup milestones without running
//! the title (`larpcity/larp` #4897, GPL-3.0-or-later).

use std::borrow::Cow;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, bail, ensure};

const MAX_LOG_BYTES: u64 = 64 * 1024 * 1024;
const MARKERS: [(&str, &str); 4] = [
    (
        "D3D12 device ready",
        "larp_gpu::host: host device: D3D12 device made",
    ),
    (
        "Earlier pipelines queued",
        "larp_gpu::pipeline::make: pipelines: those of the title's creations in earlier runs are queued",
    ),
    (
        "Menu input released",
        "larp_gpu::pipeline::make: pipelines: every queued one is made, the title gets its input",
    ),
    (
        "Title render phases ready",
        "larp_gpu::pipeline::make: pipelines: the title's render phases are built",
    ),
];

pub(crate) fn run(log: Option<PathBuf>) -> Result<()> {
    let path = match log {
        Some(path) => path,
        None => {
            let cwd = std::env::current_dir().context("locating the current folder")?;
            let exe = std::env::current_exe().context("locating larp.exe")?;
            find_log(&cwd, exe.parent().unwrap_or(&cwd)).context(
                "No logs/play.log or logs/larp-play-*.log found in the current folder, beside the executable or at the package root. Use --log FILE for a custom location.",
            )?
        }
    };
    eprintln!("Reading {}", path.display());
    let mut bytes = Vec::new();
    File::open(&path)
        .context("opening startup log")?
        .take(MAX_LOG_BYTES + 1)
        .read_to_end(&mut bytes)
        .context("reading startup log")?;
    ensure!(
        bytes.len() as u64 <= MAX_LOG_BYTES,
        "startup log is larger than 64 MiB"
    );
    print!("{}", summarize(&crate::ziplogs::decode_text(&bytes))?);
    Ok(())
}

fn find_log(cwd: &Path, bin: &Path) -> Option<PathBuf> {
    let root = bin
        .file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("bin"))
        .then(|| bin.parent())
        .flatten();
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    let mut consider = |path: PathBuf| {
        if let Ok(meta) = fs::metadata(&path)
            && meta.is_file()
        {
            let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
            if best.as_ref().is_none_or(|(t, _)| mtime > *t) {
                best = Some((mtime, path));
            }
        }
    };
    for dir in [root, Some(bin), Some(cwd)].into_iter().flatten() {
        let logs = dir.join("logs");
        consider(logs.join("play.log"));
        if let Ok(rd) = fs::read_dir(&logs) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("larp-play-") && n.ends_with(".log"))
                {
                    consider(p);
                }
            }
        }
    }
    best.map(|(_, path)| path)
}

fn timestamp(s: &str) -> Option<u64> {
    let (date, time) = s.strip_suffix('Z')?.split_once('T')?;
    let (year, rest) = date.split_once('-')?;
    let (month, day) = rest.split_once('-')?;
    let (hour, rest) = time.split_once(':')?;
    let (minute, seconds) = rest.split_once(':')?;
    let (second, fraction) = seconds.split_once('.').unwrap_or((seconds, ""));
    let number = |part: &str, width| {
        (part.len() == width && part.bytes().all(|b| b.is_ascii_digit()))
            .then(|| part.parse::<u64>().ok())
            .flatten()
    };
    let year = number(year, 4)?;
    let month = number(month, 2)?;
    let day = number(day, 2)?;
    let hour = number(hour, 2)?;
    let minute = number(minute, 2)?;
    let second = number(second, 2)?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let months = [
        31,
        28 + u64::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    let month = usize::try_from(month.checked_sub(1)?).ok()?;
    if !(1..=*months.get(month)?).contains(&day) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let y = year.checked_sub(1)?;
    let days = y * 365 + y / 4 - y / 100 + y / 400 + months[..month].iter().sum::<u64>() + day - 1;
    if !fraction.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let ms = fraction
        .bytes()
        .chain([b'0'; 3])
        .take(3)
        .fold(0, |n, b| n * 10 + u64::from(b - b'0'));
    Some(((days * 24 + hour) * 3600 + minute * 60 + second) * 1000 + ms)
}

fn uncolor(line: &str) -> Cow<'_, str> {
    if !line.contains("\x1b[") {
        return Cow::Borrowed(line);
    }
    let mut pieces = line.split("\x1b[");
    let mut clean = pieces.next().unwrap_or_default().to_owned();
    for piece in pieces {
        let len = piece
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b';')
            .count();
        if let Some(after) = piece[len..].strip_prefix('m') {
            clean.push_str(after);
        } else {
            clean.push_str("\x1b[");
            clean.push_str(piece);
        }
    }
    Cow::Owned(clean)
}

fn count(message: &str, key: &str) -> Option<u64> {
    message.split_ascii_whitespace().find_map(|field| {
        let (name, value) = field.split_once('=')?;
        (name == key).then(|| value.parse().ok()).flatten()
    })
}

fn has_address(text: &str) -> bool {
    text.split_whitespace()
        .any(|word| word != "@" && word.contains('@'))
}

const SYSTEM_FIELDS: [(&str, &str); 6] = [
    ("larp           ", "Build"),
    ("os             ", "Runtime"),
    ("console        ", "Profile"),
    ("cpu            ", "CPU"),
    ("gpu            ", "GPU"),
    ("memory         ", "Memory"),
];
const CACHE_FIELDS: [(&str, &str); 4] = [
    ("loaded_with_blob", "Blobs loaded"),
    ("skipped_with_blob", "Pipelines skipped (blob already on disk)"),
    ("created_without_blob", "Pipelines made without a blob"),
    ("shader_cache_misses", "Shader cache misses"),
];
const SCENE_DRAWS: u64 = 500;

struct SceneSample {
    fps: f64,
    draws: u64,
    gpu_busy: Option<u8>,
}

fn scene_sample(message: &str) -> Option<SceneSample> {
    let message = message.strip_prefix("larp_gpu::host: ")?;
    let (fps, rest) = message.split_once(" fps, ")?;
    let (before_draws, _) = rest.split_once(" draws/frame;")?;
    let draws = before_draws
        .split_ascii_whitespace()
        .next_back()?
        .parse()
        .ok()?;
    let fps: f64 = fps.parse().ok()?;
    if draws < SCENE_DRAWS || !fps.is_finite() || fps <= 0.0 {
        return None;
    }
    let gpu_busy = message
        .split_once("; the card about ")
        .and_then(|(_, tail)| tail.strip_suffix("% busy"))
        .and_then(|percent| percent.parse::<u8>().ok())
        .filter(|&percent| percent <= 100);
    Some(SceneSample { fps, draws, gpu_busy })
}

fn summarize(log: &str) -> Result<String> {
    let mut system: [Option<String>; SYSTEM_FIELDS.len()] = Default::default();
    let mut scene = None;
    let mut exit = None;
    let mut device_lost = false;
    let mut first = None;
    let mut events = [None; MARKERS.len()];
    let mut fields = [None; CACHE_FIELDS.len()];
    let mut render_wait = None;
    for raw in log.lines() {
        let line = uncolor(raw);
        let Some((at, rest)) = line
            .split_once(' ')
            .and_then(|(utc, rest)| Some((timestamp(utc)?, rest)))
        else {
            for ((prefix, _), value) in SYSTEM_FIELDS.into_iter().zip(&mut system) {
                if let Some(text) = line.strip_prefix(prefix).map(str::trim) {
                    if !text.is_empty()
                        && !text.contains(['/', '\\'])
                        && !has_address(text)
                        && !text.chars().any(char::is_control)
                    {
                        value.get_or_insert_with(|| text.to_owned());
                    }
                    break;
                }
            }
            if let Some(code) = line
                .strip_prefix("title exited with ")
                .map(str::trim)
                .and_then(|code| {
                    code.parse::<u32>()
                        .map(|code| code as i32)
                        .or_else(|_| code.parse::<i32>())
                        .ok()
                })
            {
                exit = Some(code);
            }
            continue;
        };
        first.get_or_insert(at);
        if rest.trim_start().starts_with("ERROR larp_gpu::host: ")
            && (rest.contains("host GPU device removed") || rest.contains("; device removed: "))
        {
            device_lost = true;
        }
        let Some(message) = rest.trim_start().strip_prefix("INFO ") else {
            continue;
        };
        if scene.is_none() && events[3].is_some_and(|render| at >= render) {
            scene = scene_sample(message).map(|sample| (at, sample));
        }
        let Some(index) = MARKERS
            .iter()
            .position(|(_, prefix)| message.starts_with(prefix))
        else {
            continue;
        };
        if events[index].is_some() {
            ensure!(
                index == 3,
                "repeated startup marker; use a log from one launch"
            );
            continue;
        }
        events[index] = Some(at);
        if index == 2 {
            fields = CACHE_FIELDS.map(|(key, _)| count(message, key));
        } else if index == 3 {
            render_wait = count(message, "ms");
        }
    }
    let Some(last) = events.iter().rposition(Option::is_some) else {
        bail!("no timestamped LARP startup markers found (use a launcher log with INFO messages)");
    };
    let first = first.context("no timestamped lines")?;
    let secs = |end: u64, start: u64| (end - start) as f64 / 1000.0;
    let mut lines = String::from("LARP Startup Report\n");
    if system.iter().any(Option::is_some) {
        lines.push_str("\nSystem\n");
        for ((_, label), value) in SYSTEM_FIELDS.into_iter().zip(system) {
            if let Some(value) = value {
                let _ = writeln!(lines, "  {label:8} {value}");
            }
        }
    }
    lines.push_str("\nStartup\n");
    let mut previous = first;
    for ((label, _), at) in MARKERS.into_iter().zip(events) {
        if let Some(at) = at {
            ensure!(at >= previous, "startup timestamps are out of order");
            previous = at;
            let _ = writeln!(lines, "  {label:35} +{:.2} s", secs(at, first));
        }
    }
    if let Some((at, _)) = &scene {
        let _ = writeln!(
            lines,
            "  {:35} +{:.2} s",
            "First 3D activity observed",
            secs(*at, first)
        );
    }
    if events[2].is_some() || render_wait.is_some() {
        lines.push_str("\nPipeline cache\n");
        if let [_, Some(queued), Some(input), _] = events {
            let _ = writeln!(
                lines,
                "  Earlier pipelines queued to menu input release: {:.2} s",
                secs(input, queued)
            );
        }
        for ((_, label), value) in CACHE_FIELDS.into_iter().zip(fields) {
            if let Some(value) = value {
                let _ = writeln!(lines, "  {label}: {value}");
            }
        }
        if let Some(ms) = render_wait {
            let _ = writeln!(lines, "  Pipeline wait during render setup: {ms} ms");
        }
    }
    if let Some((_, sample)) = &scene {
        let _ = write!(
            lines,
            "\nFirst 3D sample\n  {:.1} FPS | {} draws/frame",
            sample.fps, sample.draws
        );
        if let Some(busy) = sample.gpu_busy {
            let _ = write!(lines, " | ~{busy}% GPU busy (estimated)");
        }
        lines.push('\n');
    }
    lines.push_str("\nSummary\n");
    if scene.is_some() {
        lines.push_str("  3D rendering activity was observed.\n");
    } else {
        let _ = writeln!(lines, "  Last startup marker observed: {}.", MARKERS[last].0);
        lines.push_str(if events[3].is_none() {
            "  Render phases were not observed; first 3D activity not determined.\n"
        } else {
            "  No qualifying 3D sample after render setup.\n"
        });
    }
    if fields[2] == Some(0) && fields[3] == Some(0) {
        lines.push_str("  No pipelines were made without a blob and no shader cache misses were reported before input release.\n");
    }
    if render_wait == Some(0) {
        lines.push_str("  No pipeline wait was recorded during render setup.\n");
    }
    if let [_, _, Some(input), Some(render)] = events {
        let _ = writeln!(
            lines,
            "  The {:.2} s from input release to render setup may include time in the menu.",
            secs(render, input)
        );
    }
    if device_lost {
        lines.push_str("  GPU device removal was recorded.\n");
    }
    if let Some(exit) = exit {
        let _ = writeln!(lines, "  Title exit code: {exit}.");
    }
    lines.push_str("\nTimes are relative to the first timestamped log line.\nThe first 3D sample (500+ draws/frame after render setup) is not the exact first visible world frame.\n");
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOG: &str = concat!(
        "2026-12-08T11:46:21.180225Z INFO larp::mods: C:\\Users\\private\\winmm.dll\r\n",
        "2026-12-08T11:46:22.100225Z INFO larp_gpu::host: host device: D3D12 device made\r\n",
        "\x1b[2m2026-12-08T11:46:23.317866Z\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mlarp_gpu::pipeline::make\x1b[0m: pipelines: those of the title's creations in earlier runs are queued queued=88599\r\n",
        "2026-12-08T12:04:57.590264Z INFO larp_gpu::pipeline::make: pipelines: every queued one is made, the title gets its input created_without_blob=90274 shader_cache_misses=0\r\n",
        "2026-12-08T12:05:20.548661Z INFO larp_gpu::pipeline::make: pipelines: the title's render phases are built, it was held until every queued pipeline was made ms=0\r\n",
    );

    #[test]
    fn reports_intervals_and_counters_without_copying_log_text() {
        let report = summarize(LOG).unwrap();
        assert!(
            report
                .lines()
                .any(|line| line.trim_start().starts_with("D3D12 device ready")
                    && line.ends_with("+0.92 s"))
        );
        assert!(report.contains("Earlier pipelines queued to menu input release: 1114.27 s"));
        assert!(report.contains("Pipelines made without a blob: 90274"));
        assert!(!report.contains("private"));
    }

    #[test]
    fn takes_a_3d_sample_after_render_setup() {
        let log = format!(
            "{LOG}2026-12-08T12:05:29Z INFO larp_gpu::host: 26.4 fps, 37.8 ms/frame (8.6 ms preparing), 6934 draws/frame; dropped per frame: 0; the card about 64% busy\n"
        );
        let report = summarize(&log).unwrap();
        assert!(report.contains("26.4 FPS | 6934 draws/frame | ~64% GPU busy"));
    }
}
