//! Automatic background pruning for stale shader and pipeline cache files
//! (`14-minixs`, GPL-3.0-or-later, adapted for ButterCreme's `-sdk<N>` blob dirs).
//!
//! Keeps cache directories bounded across builds and GPU driver updates without
//! touching `used-pipelines.txt`, `quad-pipelines.txt`, `created-*.bin`, or any
//! file written recently:
//!
//! 1. On native Windows, removes legacy unscoped `pipelines/blobs/` and
//!    stale-driver `blobs-windows-v1-<same_adapter>-<old_driver>-<same_mode>(-sdk<same_sdk>)?`
//!    folders that D3D12 rejects with `D3D12_ERROR_DRIVER_VERSION_MISMATCH`.
//! 2. Removes orphaned `.tmp*` files older than 1 hour inside `00..ff` shards.
//! 3. Enforces soft size caps (`LARP_PIPELINE_CACHE_MAX_GB`, default 8 GiB;
//!    `LARP_SHADER_CACHE_MAX_GB`, default 4 GiB) via oldest-mtime eviction down
//!    to 75% of the cap, skipping any entry modified within the last 10 minutes.
//! 4. On cache hits, [`touch_if_stale`] lazily bumps a file's mtime at most
//!    once every 24 hours using `FILE_WRITE_ATTRIBUTES` (metadata-only, avoids
//!    antivirus write-close scans).
//!
//! Set `LARP_CACHE_PRUNE=0` to disable automatic pruning completely.

use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, SystemTime};

const DEFAULT_PIPELINE_MAX_GB: u64 = 8;
const DEFAULT_SHADER_MAX_GB: u64 = 4;
const MIN_PRUNE_AGE: Duration = Duration::from_secs(10 * 60);
const STALE_TMP_AGE: Duration = Duration::from_secs(60 * 60);
const TOUCH_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
const STARTUP_DELAY: Duration = Duration::from_secs(5);

#[derive(Debug, Default, PartialEq, Eq)]
struct PruneStats {
    removed_dirs: u64,
    removed_files: u64,
    freed_bytes: u64,
}

fn parse_bool_env(val: Option<&str>, default: bool) -> bool {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        None => default,
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") => false,
        Some(_) => true,
    }
}

fn parse_gb_env(val: Option<&str>, default_gb: u64) -> Option<u64> {
    match val.map(str::trim).filter(|s| !s.is_empty()) {
        None => Some(default_gb << 30),
        Some(v) => match v.parse::<u64>() {
            Ok(0) => None,
            Ok(gb) => Some(gb.min(128) << 30),
            Err(_) => Some(default_gb << 30),
        },
    }
}

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Parses `blobs-windows-v1-<64-hex-adapter>-<16-hex-driver>-<mode>[-sdk<N>]`
/// into `(adapter, driver, mode, sdk)`.
fn parse_windows_blobs_dir(name: &str) -> Option<(&str, &str, &str, Option<&str>)> {
    let rest = name.strip_prefix("blobs-windows-v1-")?;
    let mut parts = rest.splitn(4, '-');
    let adapter = parts.next()?;
    let driver = parts.next()?;
    let mode = parts.next()?;
    let sdk = parts.next();
    let sdk_ok = match sdk {
        None => true,
        Some(s) => s.strip_prefix("sdk").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
    };
    if is_lower_hex(adapter, 64) && is_lower_hex(driver, 16) && matches!(mode, "plain" | "pix") && sdk_ok {
        Some((adapter, driver, mode, sdk))
    } else {
        None
    }
}

/// Lazily refreshes `path`'s modification time when older than [`TOUCH_INTERVAL`]
/// so actively-hit pipeline cache entries remain hot for LRU pruning.
/// Uses `FILE_WRITE_ATTRIBUTES` on Windows so metadata-only touches never trigger
/// antivirus write-close real-time scans.
pub(crate) fn touch_if_stale(path: &Path) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let Ok(mtime) = meta.modified() else {
        return;
    };
    let now = SystemTime::now();
    if now.duration_since(mtime).is_ok_and(|age| age >= TOUCH_INTERVAL) {
        #[cfg(windows)]
        let opened = {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
            std::fs::OpenOptions::new().access_mode(FILE_WRITE_ATTRIBUTES).open(path)
        };
        #[cfg(not(windows))]
        let opened = std::fs::OpenOptions::new().write(true).open(path);
        if let Ok(file) = opened {
            let _ = file.set_modified(now);
        }
    }
}

fn prune_dead_windows_pipeline_dirs(
    pipelines_root: &Path,
    active_dir_name: &str,
    stop: &dyn Fn() -> bool,
) -> PruneStats {
    let mut stats = PruneStats::default();
    let Some((active_adapter, active_driver, active_mode, active_sdk)) = parse_windows_blobs_dir(active_dir_name) else {
        return stats;
    };
    let Ok(entries) = std::fs::read_dir(pipelines_root) else {
        return stats;
    };
    for entry in entries.flatten() {
        if stop() {
            break;
        }
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        let should_remove = if name == "blobs" {
            true
        } else if let Some((adapter, driver, mode, sdk)) = parse_windows_blobs_dir(name) {
            adapter == active_adapter && mode == active_mode && sdk == active_sdk && driver != active_driver
        } else {
            false
        };
        if !should_remove {
            continue;
        }
        let path = entry.path();
        let (files, bytes) = remove_dir_tree_counted(&path, stop);
        if !path.exists() {
            stats.removed_dirs += 1;
        }
        stats.removed_files += files;
        stats.freed_bytes += bytes;
    }
    stats
}

fn remove_dir_tree_counted(dir: &Path, stop: &dyn Fn() -> bool) -> (u64, u64) {
    let mut files = 0u64;
    let mut bytes = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    for entry in entries.flatten() {
        if stop() {
            return (files, bytes);
        }
        let path = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                let (sub_f, sub_b) = remove_dir_tree_counted(&path, stop);
                files += sub_f;
                bytes += sub_b;
            } else if ft.is_file() {
                let len = entry.metadata().map_or(0, |m| m.len());
                if std::fs::remove_file(&path).is_ok() {
                    files += 1;
                    bytes += len;
                }
            }
        }
    }
    if !stop() {
        let _ = std::fs::remove_dir(dir);
    }
    (files, bytes)
}

struct CachedEntry {
    mtime: SystemTime,
    len: u64,
    path: PathBuf,
    full_hex: String,
}

fn prune_sharded_hex_dir(
    dir: &Path,
    expected_rest_len: usize,
    cap_bytes: Option<u64>,
    now: SystemTime,
    min_age: Duration,
    tmp_age: Duration,
    stop: &dyn Fn() -> bool,
    mut before_remove_hex: impl FnMut(&str),
) -> PruneStats {
    let mut stats = PruneStats::default();
    let Ok(subdirs) = std::fs::read_dir(dir) else {
        return stats;
    };
    let mut entries = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut seen: u64 = 0;

    for subdir in subdirs.flatten() {
        if stop() {
            return stats;
        }
        let prefix_os = subdir.file_name();
        let Some(prefix) = prefix_os.to_str() else {
            continue;
        };
        if !is_lower_hex(prefix, 2) || !subdir.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let Ok(files) = std::fs::read_dir(subdir.path()) else {
            continue;
        };
        for file in files.flatten() {
            seen += 1;
            if seen.is_multiple_of(256) && stop() {
                return stats;
            }
            let name_os = file.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mtime = meta.modified().unwrap_or(now);
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            if name.starts_with(".tmp") || name.ends_with(".tmp") {
                if age >= tmp_age && std::fs::remove_file(file.path()).is_ok() {
                    stats.removed_files += 1;
                    stats.freed_bytes += meta.len();
                }
                continue;
            }
            if !is_lower_hex(name, expected_rest_len) {
                continue;
            }
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            if cap_bytes.is_some() && age >= min_age {
                let mut full_hex = String::with_capacity(2 + name.len());
                full_hex.push_str(prefix);
                full_hex.push_str(name);
                entries.push(CachedEntry {
                    mtime,
                    len,
                    path: file.path(),
                    full_hex,
                });
            }
        }
    }

    let Some(cap) = cap_bytes else {
        return stats;
    };
    if total_bytes <= cap || entries.is_empty() {
        return stats;
    }
    let target = cap * 3 / 4;
    entries.sort_by_key(|e| e.mtime);
    for e in entries {
        if total_bytes <= target || stop() {
            break;
        }
        let check_now = SystemTime::now();
        let fresh_enough = std::fs::metadata(&e.path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mt| check_now.duration_since(mt).ok())
            .is_none_or(|age| age < min_age);
        if fresh_enough {
            continue;
        }
        before_remove_hex(&e.full_hex);
        if std::fs::remove_file(&e.path).is_ok() {
            total_bytes = total_bytes.saturating_sub(e.len);
            stats.removed_files += 1;
            stats.freed_bytes += e.len;
        }
    }
    stats
}

fn parse_hex_key_16(name: &str) -> Option<[u8; 16]> {
    let bytes = name.as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 16];
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        out[i] = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(out)
}

/// Spawns the background stale-cache pruner once per process (unless
/// `LARP_CACHE_PRUNE=0`). Never blocks startup.
pub(crate) fn spawn_background(
    pipelines_root: PathBuf,
    active_blobs_dir: Option<PathBuf>,
    is_native_windows: bool,
    shaders_dir: Option<PathBuf>,
    disk_index: &'static OnceLock<RwLock<crate::host::FastSet<[u8; 16]>>>,
) {
    static STARTED: OnceLock<()> = OnceLock::new();
    if !parse_bool_env(std::env::var("LARP_CACHE_PRUNE").ok().as_deref(), true) {
        return;
    }
    if STARTED.set(()).is_err() {
        return;
    }
    let pipeline_cap = parse_gb_env(
        std::env::var("LARP_PIPELINE_CACHE_MAX_GB").ok().as_deref(),
        DEFAULT_PIPELINE_MAX_GB,
    );
    let shader_cap = parse_gb_env(
        std::env::var("LARP_SHADER_CACHE_MAX_GB").ok().as_deref(),
        DEFAULT_SHADER_MAX_GB,
    );
    let _ = std::thread::Builder::new()
        .name("larp-cache-prune".into())
        .spawn(move || {
            // Delay briefly in small steps so initial startup I/O stays uncontested
            // and shutdown remains instant.
            for _ in 0..(STARTUP_DELAY.as_millis() / 250) {
                if crate::pipeline::exiting() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            crate::host::bulk_thread("cache-prune");
            // SAFETY: plain call on our own background thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            }
            let stop = || crate::pipeline::exiting();
            let now = SystemTime::now();

            let mut dead_stats = PruneStats::default();
            if is_native_windows
                && let Some(active_name) = active_blobs_dir
                    .as_deref()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
            {
                dead_stats = prune_dead_windows_pipeline_dirs(&pipelines_root, active_name, &stop);
            }

            let mut pipe_stats = PruneStats::default();
            if let Some(active_dir) = active_blobs_dir.as_deref()
                && !stop()
            {
                pipe_stats = prune_sharded_hex_dir(
                    active_dir,
                    30,
                    pipeline_cap,
                    now,
                    MIN_PRUNE_AGE,
                    STALE_TMP_AGE,
                    &stop,
                    |hex| {
                        if let Some(k) = parse_hex_key_16(hex)
                            && let Some(index) = disk_index.get()
                        {
                            index.write().unwrap_or_else(|e| e.into_inner()).remove(&k);
                        }
                    },
                );
            }

            let mut shader_stats = PruneStats::default();
            if let Some(sdir) = shaders_dir.as_deref()
                && !stop()
            {
                shader_stats = prune_sharded_hex_dir(
                    sdir,
                    62,
                    shader_cap,
                    now,
                    MIN_PRUNE_AGE,
                    STALE_TMP_AGE,
                    &stop,
                    |_| {},
                );
            }

            let total_bytes = dead_stats.freed_bytes + pipe_stats.freed_bytes + shader_stats.freed_bytes;
            let total_files = dead_stats.removed_files + pipe_stats.removed_files + shader_stats.removed_files;
            if total_bytes > 0 || dead_stats.removed_dirs > 0 || total_files > 0 {
                tracing::info!(
                    freed_mb = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
                    removed_dirs = dead_stats.removed_dirs,
                    removed_files = total_files,
                    pipeline_files = pipe_stats.removed_files,
                    shader_files = shader_stats.removed_files,
                    "cache prune: reclaimed stale shader/pipeline cache files"
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_legacy_and_sdk_windows_blob_dir_names() {
        let adapter = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let drv = "0001000200030004";
        let plain = format!("blobs-windows-v1-{adapter}-{drv}-plain");
        assert_eq!(parse_windows_blobs_dir(&plain), Some((adapter, drv, "plain", None)));
        let sdk = format!("blobs-windows-v1-{adapter}-{drv}-plain-sdk618");
        assert_eq!(parse_windows_blobs_dir(&sdk), Some((adapter, drv, "plain", Some("sdk618"))));
        let pix = format!("blobs-windows-v1-{adapter}-{drv}-pix-sdk0");
        assert_eq!(parse_windows_blobs_dir(&pix), Some((adapter, drv, "pix", Some("sdk0"))));
        assert_eq!(parse_windows_blobs_dir("blobs"), None);
        assert_eq!(parse_windows_blobs_dir(&format!("blobs-windows-v1-{adapter}-{drv}-plain-bogus")), None);
    }

    #[test]
    fn dead_windows_dir_prune_preserves_other_sdk_and_active_driver() {
        let adapter = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let cur = format!("blobs-windows-v1-{adapter}-0000000000000002-plain-sdk618");
        let old = format!("blobs-windows-v1-{adapter}-0000000000000001-plain-sdk618");
        let other_sdk = format!("blobs-windows-v1-{adapter}-0000000000000001-plain-sdk616");
        let nonce = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-prune-test-{}-{nonce:x}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for d in [&cur, &old, &other_sdk, "blobs"] {
            std::fs::create_dir_all(root.join(d)).unwrap();
            std::fs::write(root.join(d).join("file"), b"hello").unwrap();
        }
        let stats = prune_dead_windows_pipeline_dirs(&root, &cur, &|| false);
        assert_eq!(stats.removed_dirs, 2);
        assert!(root.join(&cur).exists());
        assert!(root.join(&other_sdk).exists());
        assert!(!root.join(&old).exists());
        assert!(!root.join("blobs").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
