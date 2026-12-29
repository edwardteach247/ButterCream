//! Runtime AMD `DxcCache` `.parc` safety cap (default-ON, zero new flags).
//!
//! AMD's Direct3D 12 driver stores compiled pipeline ISA in per-executable
//! archives under `%LOCALAPPDATA%\AMD\DxcCache\<hash>.*.parc`, where `<hash>`
//! is the 32-bit FNV-1a hash of the lowercase UTF-16LE executable basename.
//! On startup on AMD GPUs, [`enforce_startup_cap`] caps this executable's own
//! `.parc` files at [`AMD_DXC_CACHE_CAP_BYTES`] (`5 GiB`), pruning oldest
//! unlocked archives first until total size fits under the cap while never
//! touching unrelated applications' files, skipping if another instance of the
//! same executable is running or holds a file lock, and never logging full
//! filesystem paths or usernames.

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Default hard cap for exe-owned AMD `DxcCache` `.parc` archives (`5 GiB`).
pub(crate) const AMD_DXC_CACHE_CAP_BYTES: u64 = 5u64 << 30;

/// Summary of an AMD `DxcCache` `.parc` cap enforcement pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CapReport {
    pub(crate) matched_files: usize,
    pub(crate) total_bytes_before: u64,
    pub(crate) pruned_files: usize,
    pub(crate) reclaimed_bytes: u64,
    pub(crate) skipped_locked: usize,
    pub(crate) failed_files: usize,
    pub(crate) skipped_other_instance: bool,
}

/// 32-bit FNV-1a hash of the lowercase UTF-16LE bytes of `exe_basename`,
/// matching AMD's D3D12 `DxcCache` `.parc` filename prefix.
pub(crate) fn exe_prefix_hash(exe_basename: &str) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for ch in exe_basename.chars().flat_map(char::to_lowercase) {
        let mut units = [0u16; 2];
        for unit in ch.encode_utf16(&mut units) {
            for b in unit.to_le_bytes() {
                h ^= u32::from(b);
                h = h.wrapping_mul(0x0100_0193);
            }
        }
    }
    h
}

/// Returns `true` when `file_name` is an AMD `DxcCache` `.parc` archive owned
/// by `exe_basename` (matched strictly by its lowercase UTF-16LE FNV-1a hash).
pub(crate) fn matches_exe_parc(file_name: &str, exe_basename: &str) -> bool {
    let base = exe_basename.trim();
    if base.len() < 3 {
        return false;
    }
    let lower = file_name.to_ascii_lowercase();
    if !lower.ends_with(".parc") {
        return false;
    }
    let h = exe_prefix_hash(base);
    let unpadded = format!("{h:x}.");
    let padded = format!("{h:08x}.");
    lower.starts_with(&unpadded) || lower.starts_with(&padded)
}

/// Returns `%LOCALAPPDATA%\AMD\DxcCache` when `LOCALAPPDATA` is set.
pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA")?;
    if local.is_empty() {
        return None;
    }
    Some(PathBuf::from(local).join("AMD").join("DxcCache"))
}

/// Probes whether `path` is currently held open by another handle using
/// exclusive `share_mode(0)` on Windows. Missing files return `false`.
pub(crate) fn is_file_locked(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        match OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(path)
        {
            Ok(_) => false,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                // Retry read-only in case the file has the read-only attribute set.
                match OpenOptions::new().read(true).share_mode(0).open(path) {
                    Ok(_) => false,
                    Err(e2) => e2.kind() != std::io::ErrorKind::NotFound,
                }
            }
            Err(_) => true,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        false
    }
}

/// Enforces `cap_bytes` across exe-owned `.parc` files inside `cache_dir`,
/// pruning oldest unlocked archives first until remaining size is `<= cap_bytes`.
pub(crate) fn enforce_cap_with_instance_check(
    cache_dir: &Path,
    exe: Option<&Path>,
    other_instance_open: bool,
    cap_bytes: u64,
) -> CapReport {
    let Some(exe) = exe else {
        return CapReport::default();
    };
    let exe_name = crate::precompile::exe_basename_only(Some(exe));
    if exe_name.trim().len() < 3 {
        return CapReport::default();
    }
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return CapReport::default();
    };

    let mut owned: Vec<(PathBuf, String, u64, Option<SystemTime>)> = Vec::new();
    let mut total_bytes = 0u64;
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !matches_exe_parc(&name, &exe_name) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        // Treat unreadable mtime as newest (None sorts after Some) so we never guess it is oldest.
        let modified = meta.modified().ok();
        total_bytes = total_bytes.saturating_add(len);
        owned.push((entry.path(), name, len, modified));
    }

    let mut report = CapReport {
        matched_files: owned.len(),
        total_bytes_before: total_bytes,
        ..Default::default()
    };
    if total_bytes <= cap_bytes || owned.is_empty() {
        return report;
    }
    if other_instance_open {
        report.skipped_other_instance = true;
        tracing::info!(
            exe = %exe_name,
            matched_files = report.matched_files,
            total_mib = total_bytes >> 20,
            cap_mib = cap_bytes >> 20,
            "dxccache: skipping AMD DxcCache cap prune because another instance is open"
        );
        return report;
    }

    // Oldest-first (unreadable mtime last), breaking timestamp ties deterministically by filename.
    owned.sort_by(|a, b| {
        a.3.is_none()
            .cmp(&b.3.is_none())
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut remaining = total_bytes;
    for (path, _name, len, _modified) in owned {
        if remaining <= cap_bytes {
            break;
        }
        if is_file_locked(&path) {
            report.skipped_locked += 1;
            continue;
        }
        match fs::remove_file(&path) {
            Ok(()) => {
                remaining = remaining.saturating_sub(len);
                report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(len);
                report.pruned_files += 1;
            }
            Err(_) => {
                report.failed_files += 1;
            }
        }
    }

    tracing::warn!(
        exe = %exe_name,
        matched_files = report.matched_files,
        total_mib = report.total_bytes_before >> 20,
        cap_mib = cap_bytes >> 20,
        pruned_files = report.pruned_files,
        reclaimed_mib = report.reclaimed_bytes >> 20,
        skipped_locked = report.skipped_locked,
        failed_files = report.failed_files,
        "dxccache: enforced AMD DxcCache .parc cap (oldest-first)"
    );
    report
}

/// Runs the default-ON `5 GiB` exe-owned AMD `DxcCache` `.parc` cap on AMD GPUs
/// at startup before D3D12 device initialization.
pub(crate) fn enforce_startup_cap(exe: Option<&Path>) -> CapReport {
    if !larp_hle::primary_adapter_is_amd() {
        return CapReport::default();
    }
    let Some(exe) = exe else {
        return CapReport::default();
    };
    let Some(cache_dir) = default_cache_dir() else {
        return CapReport::default();
    };
    let other_open = crate::precompile::other_game_instance_open(Some(exe));
    let report = enforce_cap_with_instance_check(
        &cache_dir,
        Some(exe),
        other_open,
        AMD_DXC_CACHE_CAP_BYTES,
    );
    if report.matched_files > 0 && report.pruned_files == 0 && !report.skipped_other_instance {
        let exe_name = crate::precompile::exe_basename_only(Some(exe));
        tracing::info!(
            exe = %exe_name,
            matched_files = report.matched_files,
            total_mib = report.total_bytes_before >> 20,
            cap_mib = AMD_DXC_CACHE_CAP_BYTES >> 20,
            "dxccache: AMD DxcCache cap check ok"
        );
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn temp_dir(tag: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "bc-dxccache-{tag}-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_with_mtime(path: &Path, bytes: usize, mtime: SystemTime) {
        let f = fs::File::create(path).unwrap();
        f.set_len(bytes as u64).unwrap();
        f.set_modified(mtime).unwrap();
    }

    #[test]
    fn fnv1a_utf16le_prefix_matches_expected_and_isolates_exes() {
        let h_lower = exe_prefix_hash("larp.exe");
        let h_upper = exe_prefix_hash("LARP.EXE");
        let h_other = exe_prefix_hash("othergame.exe");
        assert_eq!(h_lower, h_upper);
        assert_ne!(h_lower, h_other);

        // Manually verify 32-bit FNV-1a over UTF-16LE bytes of "larp.exe".
        let mut expected: u32 = 0x811c_9dc5;
        for u in "larp.exe".encode_utf16() {
            for b in u.to_le_bytes() {
                expected ^= u32::from(b);
                expected = expected.wrapping_mul(0x0100_0193);
            }
        }
        assert_eq!(h_lower, expected);

        let unpadded = format!("{h_lower:x}.11111111.22222222.0.parc");
        let padded = format!("{h_lower:08X}.aaaa.bbbb.1.PARC");
        let other = format!("{h_other:08x}.11111111.22222222.0.parc");
        assert!(matches_exe_parc(&unpadded, "larp.exe"));
        assert!(matches_exe_parc(&padded, "LARP.EXE"));
        assert!(!matches_exe_parc(&other, "larp.exe"));
        assert!(!matches_exe_parc(&format!("{h_lower:08x}.1111.bin"), "larp.exe"));
        assert!(!matches_exe_parc("larp.1234.parc", "larp.exe"));
        assert!(!matches_exe_parc(&unpadded, "ab"));
    }

    #[test]
    fn cap_prunes_oldest_first_and_never_touches_other_apps_or_dirs() {
        let dir = temp_dir("oldest");
        let exe = Path::new(r"C:\Users\PrivateUser\Games\larp.exe");
        let h = exe_prefix_hash("larp.exe");
        let h_other = exe_prefix_hash("other.exe");
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);

        let f_old = dir.join(format!("{h:08x}.0001.0001.0.parc"));
        let f_mid = dir.join(format!("{h:08x}.0002.0002.0.parc"));
        let f_new = dir.join(format!("{h:08x}.0003.0003.0.parc"));
        let f_other = dir.join(format!("{h_other:08x}.9999.9999.0.parc"));
        let sub_dir = dir.join(format!("{h:08x}.dir.parc"));
        fs::create_dir_all(&sub_dir).unwrap();

        write_with_mtime(&f_old, 200, t0);
        write_with_mtime(&f_mid, 200, t0 + Duration::from_secs(60));
        write_with_mtime(&f_new, 200, t0 + Duration::from_secs(120));
        write_with_mtime(&f_other, 5000, t0);

        // Exactly at cap (600 <= 600): nothing pruned.
        let at_cap = enforce_cap_with_instance_check(&dir, Some(exe), false, 600);
        assert_eq!(at_cap.matched_files, 3);
        assert_eq!(at_cap.total_bytes_before, 600);
        assert_eq!(at_cap.pruned_files, 0);
        assert!(f_old.exists() && f_mid.exists() && f_new.exists() && f_other.exists());

        // Another instance open: skips pruning even when over cap.
        let busy = enforce_cap_with_instance_check(&dir, Some(exe), true, 400);
        assert!(busy.skipped_other_instance);
        assert_eq!(busy.pruned_files, 0);
        assert!(f_old.exists());

        // Missing exe path: safe no-op.
        assert_eq!(
            enforce_cap_with_instance_check(&dir, None, false, 1),
            CapReport::default()
        );

        // Over cap (600 > 450): prunes oldest (200) -> 400 <= 450, keeps mid & new & other & dir.
        let pruned = enforce_cap_with_instance_check(&dir, Some(exe), false, 450);
        assert_eq!(pruned.pruned_files, 1);
        assert_eq!(pruned.reclaimed_bytes, 200);
        assert_eq!(pruned.skipped_locked, 0);
        assert_eq!(pruned.failed_files, 0);
        assert!(!f_old.exists());
        assert!(f_mid.exists());
        assert!(f_new.exists());
        assert!(f_other.exists());
        assert!(sub_dir.is_dir());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn cap_skips_locked_oldest_file_and_prunes_next_unlocked() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = temp_dir("locked");
        let exe = Path::new(r"C:\Games\larp.exe");
        let h = exe_prefix_hash("larp.exe");
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);

        let f_old = dir.join(format!("{h:08x}.0001.0001.0.parc"));
        let f_mid = dir.join(format!("{h:08x}.0002.0002.0.parc"));
        let f_new = dir.join(format!("{h:08x}.0003.0003.0.parc"));
        write_with_mtime(&f_old, 200, t0);
        write_with_mtime(&f_mid, 200, t0 + Duration::from_secs(10));
        write_with_mtime(&f_new, 200, t0 + Duration::from_secs(20));

        // Hold an open handle simulating another larp.exe locking the oldest .parc.
        let _lock = OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(1) // FILE_SHARE_READ only; denies exclusive open and unlink
            .open(&f_old)
            .unwrap();

        let rep = enforce_cap_with_instance_check(&dir, Some(exe), false, 400);
        assert_eq!(rep.skipped_locked, 1);
        assert_eq!(rep.pruned_files, 1);
        assert_eq!(rep.reclaimed_bytes, 200);
        assert!(f_old.exists(), "locked oldest .parc must be skipped");
        assert!(!f_mid.exists(), "unlocked second-oldest .parc must be pruned");
        assert!(f_new.exists(), "newest .parc must remain");

        drop(_lock);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cap_constant_is_five_gib() {
        assert_eq!(AMD_DXC_CACHE_CAP_BYTES, 5 * 1024 * 1024 * 1024);
    }
}
