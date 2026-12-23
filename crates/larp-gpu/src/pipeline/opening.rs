//! Compute pipelines actually dispatched during the opening world scene, plus
//! any compute pipeline whose on-demand load waited >= 50 ms (`LARP_LAZY_COMPUTE`,
//! off by default on systems with >= 16 GiB RAM and > 4.5 GiB VRAM so all ~2,682
//! compute PSOs are preloaded eagerly at startup with zero mid-explosion
//! `PipelineWait` stalls; on by default below 16 GiB RAM or <= 4.5 GiB VRAM,
//! or override with `=1` / `=0`).

use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

const DIRECTORY: &str = "opening-compute-v1";
const SLOW_FILE: &str = "slow-compute-keys.txt";
const LAZY_COMPUTE_MAX_VRAM_BYTES: u64 = 4_608 << 20;

/// Default `LARP_LAZY_COMPUTE` policy: lazy compute preload (returns `true`)
/// whenever total physical RAM is < 16 GiB OR VRAM budget/dedicated memory is
/// <= 4.5 GiB (`4,608 MiB`); eager compute preload otherwise.
fn default_lazy_compute(total_ram_bytes: Option<u64>, vram_budget_bytes: Option<u64>) -> bool {
    total_ram_bytes.is_some_and(|b| (b >> 30) < 16)
        || vram_budget_bytes.is_some_and(|b| b > 0 && b <= LAZY_COMPUTE_MAX_VRAM_BYTES)
}

fn parse_lazy_compute(
    raw: Option<&str>,
    total_ram_bytes: Option<u64>,
    vram_budget_bytes: Option<u64>,
) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => default_lazy_compute(total_ram_bytes, vram_budget_bytes),
    }
}

fn vram_budget_for_policy() -> Option<u64> {
    crate::cardmem::cached_figures()
        .map(|f| f.budget)
        .filter(|&b| b > 0)
        .or_else(|| crate::host::host().map(|h| h.adapter_memory()).filter(|&b| b > 0))
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let total_ram = crate::host::total_physical_ram();
        let vram_budget = vram_budget_for_policy();
        let on = parse_lazy_compute(
            std::env::var("LARP_LAZY_COMPUTE").ok().as_deref(),
            total_ram,
            vram_budget,
        );
        if on {
            tracing::info!(
                ram_gib = total_ram.map(|b| b >> 30),
                vram_budget_mib = vram_budget.map(|b| b >> 20),
                "startup: lazy compute preload policy enabled (<16 GiB RAM, <=4.5 GiB VRAM, or LARP_LAZY_COMPUTE=1)"
            );
        } else {
            tracing::info!(
                ram_gib = total_ram.map(|b| b >> 30),
                vram_budget_mib = vram_budget.map(|b| b >> 20),
                "startup: eager compute preload active (preloading all compute PSOs; LARP_LAZY_COMPUTE=1 for <16 GiB RAM / <=4.5 GiB VRAM lazy mode)"
            );
        }
        on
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

    #[test]
    fn lazy_compute_defaults_off_on_16gib_or_more_and_respects_overrides() {
        assert!(default_lazy_compute(Some(24 << 30), Some(3 << 30)));
        assert!(default_lazy_compute(Some(24 << 30), Some(2_564 << 20)));
        assert!(!default_lazy_compute(Some(32 << 30), Some(8 << 30)));
        assert!(!default_lazy_compute(Some(32 << 30), Some(7_162 << 20)));
        assert!(default_lazy_compute(Some(12 << 30), Some(12 << 30)));
        assert!(default_lazy_compute(Some(32 << 30), Some(4_608 << 20)));
        assert!(!default_lazy_compute(Some(32 << 30), Some((4_608 << 20) + 1)));
        assert!(!default_lazy_compute(Some(32 << 30), Some(0)));
        assert!(parse_lazy_compute(None, Some(8 << 30), Some(12 << 30)));
        assert!(parse_lazy_compute(None, Some(15 << 30), None));
        assert!(!parse_lazy_compute(None, Some(16 << 30), None));
        assert!(!parse_lazy_compute(None, Some(32 << 30), None));
        assert!(!parse_lazy_compute(None, None, None));
        assert!(parse_lazy_compute(Some("1"), Some(32 << 30), Some(12 << 30)));
        assert!(parse_lazy_compute(Some("true"), Some(64 << 30), Some(24 << 30)));
        assert!(!parse_lazy_compute(Some("0"), Some(8 << 30), Some(3 << 30)));
        assert!(!parse_lazy_compute(Some("off"), Some(24 << 30), Some(3 << 30)));
    }
}
