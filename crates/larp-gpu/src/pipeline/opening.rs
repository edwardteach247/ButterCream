//! Compute pipelines actually dispatched during the opening world scene, plus
//! any compute pipeline whose on-demand load waited >= 50 ms (`LARP_LAZY_COMPUTE`,
//! on by default; `=0` disables and eagerly preloads all compute PSOs).

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

const DIRECTORY: &str = "opening-compute-v1";
const SLOW_FILE: &str = "slow-compute-keys.txt";

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_LAZY_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

fn read(dir: &Path) -> HashSet<String> {
    let mut keys = HashSet::new();
    let Ok(files) = fs::read_dir(dir) else { return keys };
    for file in files.flatten() {
        let path = file.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("keys") {
            continue;
        }
        let Ok(body) = fs::read_to_string(&path) else { continue };
        let digest = blake3::hash(body.as_bytes()).to_hex();
        if path.file_stem().and_then(|stem| stem.to_str()) == Some(digest.as_str())
            && body.lines().all(|key| key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            keys.extend(body.lines().map(str::to_owned));
        }
    }
    keys
}

pub(super) fn previous() -> Option<&'static HashSet<String>> {
    if !enabled() {
        return None;
    }
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    let dir = super::blobs::dir()?;
    let keys = KEYS.get_or_init(|| {
        let mut keys = read(&dir.join(DIRECTORY));
        if !keys.is_empty() {
            if let Ok(slow) = fs::read_to_string(dir.join(SLOW_FILE)) {
                keys.extend(
                    slow.lines()
                        .filter(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit()))
                        .map(str::to_owned),
                );
            }
            tracing::info!(
                opening_compute = keys.len(),
                "startup: lazy compute preload active (preloading observed opening + slow compute PSOs; LARP_LAZY_COMPUTE=0 to preload all)"
            );
        }
        keys
    });
    (!keys.is_empty()).then_some(keys)
}

fn write(dir: &Path, mut keys: Vec<String>) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    keys.sort_unstable();
    keys.dedup();
    let body = keys.join("\n");
    let digest = blake3::hash(body.as_bytes()).to_hex();
    let tmp = dir.join(format!("{digest}.{}.tmp", std::process::id()));
    fs::write(&tmp, body)?;
    fs::rename(tmp, dir.join(format!("{digest}.keys")))
}

pub(super) fn record(keys: Vec<String>) {
    if !enabled() {
        return;
    }
    let Some(dir) = super::blobs::dir() else { return };
    if keys.is_empty() || previous().is_some_and(|known| keys.iter().all(|key| known.contains(key))) {
        return;
    }
    let compute = keys.len();
    match write(&dir.join(DIRECTORY), keys) {
        Ok(()) => tracing::info!(compute, "startup: saved compute pipelines used in the opening scene"),
        Err(error) => tracing::warn!(%error, "startup: could not save the opening scene's compute pipelines"),
    }
}

static FRESH_SLOW: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub(super) fn note_slow(key: &str) {
    if previous().is_some_and(|known| !known.contains(key)) {
        FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()).push(key.to_owned());
    }
}

pub(super) fn slow_waiting() -> bool {
    !FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

pub(super) fn save_slow() {
    let Some(dir) = super::blobs::dir() else { return };
    let mut keys = std::mem::take(&mut *FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()));
    if keys.is_empty() {
        return;
    }
    keys.sort_unstable();
    keys.dedup();
    let batch = format!("\n{}\n", keys.join("\n"));
    let result = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(SLOW_FILE))
        .and_then(|mut file| file.write_all(batch.as_bytes()));
    if let Err(error) = result {
        FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()).extend(keys);
        tracing::warn!(%error, "could not save slow compute pipeline keys");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_complete_openings_and_ignores_interrupted_recording() {
        let dir = std::env::temp_dir().join(format!("larp-opening-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let a = "a".repeat(32);
        let b = "b".repeat(32);
        fs::write(dir.join("unfinished.tmp"), &a).unwrap();
        fs::write(dir.join("damaged.keys"), &b).unwrap();
        assert!(read(&dir).is_empty());
        write(&dir, vec![a.clone()]).unwrap();
        write(&dir, vec![b.clone()]).unwrap();
        assert_eq!(read(&dir), HashSet::from([a, b]));
        fs::remove_dir_all(dir).unwrap();
    }
}
