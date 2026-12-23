//! Post-crash auto light-DRED (`LARP_D3D12_DRED=hw`) state machine persisting
//! across clean exits (`W17E-2`, adapted from `01-vodka`
//! `launcher/src-tauri/src/process/gpu_details.rs`, `b97d1a94`, GPL-3.0-or-later).
//!
//! After a graphics failure (`"gpu"` or `"gpu-wait"`), `clean_exits_remaining`
//! is armed to [`CLEAN_EXITS_AFTER_CRASH`] (`3`) on disk so the next launches
//! request lightweight hardware page-fault DRED (`LARP_D3D12_DRED=hw`). Three
//! consecutive clean exits disarm it and remove the marker file. Explicit user
//! overrides (`LARP_D3D12_DRED` in env) and full DRED mode always win.

use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Environment variable controlling D3D12 DRED collection.
pub const SWITCH: &str = "LARP_D3D12_DRED";
/// Clean exits in a row required after a GPU failure to disarm auto light-DRED.
pub const CLEAN_EXITS_AFTER_CRASH: u8 = 3;

/// Controls whether auto light-DRED or user-requested full DRED is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDetailsConfig {
    pub auto_enabled: bool,
    pub full_enabled: bool,
}

impl Default for GpuDetailsConfig {
    fn default() -> Self {
        Self { auto_enabled: true, full_enabled: false }
    }
}

/// Persisted post-crash state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuDetailsState {
    pub clean_exits_remaining: u8,
}

/// Returns the state file path inside `base` (typically cache dir).
pub fn state_path(base: &Path) -> PathBuf {
    base.join("gpu-details.txt")
}

/// Parses raw file text safely; damaged/invalid content returns `0`, while
/// valid `u8` values above [`CLEAN_EXITS_AFTER_CRASH`] clamp down to `3`.
pub fn parse_state(text: &str) -> GpuDetailsState {
    let trimmed = text.trim();
    let value = trimmed
        .strip_prefix("clean_exits_remaining=")
        .unwrap_or(trimmed)
        .trim()
        .parse::<u8>()
        .unwrap_or(0)
        .min(CLEAN_EXITS_AFTER_CRASH);
    GpuDetailsState { clean_exits_remaining: value }
}

/// Loads persisted state from `base`. Missing or unreadable files fail closed to `0`.
pub fn load_state(base: &Path) -> GpuDetailsState {
    fs::read_to_string(state_path(base))
        .ok()
        .map(|text| parse_state(&text))
        .unwrap_or_default()
}

/// Returns how many clean exits remain before auto light-DRED disarms.
pub fn clean_exits_remaining(base: &Path) -> u8 {
    load_state(base).clean_exits_remaining
}

fn write_state(base: &Path, state: GpuDetailsState) -> io::Result<()> {
    let path = state_path(base);
    if state.clean_exits_remaining == 0 {
        return match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        };
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("txt.{}-{}.tmp", std::process::id(), SEQ.fetch_add(1, Relaxed)));
    let body = format!("{}\n", state.clean_exits_remaining);
    if let Err(e) = fs::write(&tmp, body.as_bytes()) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    match fs::rename(&tmp, &path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Whether automatic light-DRED is allowed (no full DRED, no explicit user env).
pub fn auto_allowed(cfg: GpuDetailsConfig, user_value: Option<&OsStr>) -> bool {
    cfg.auto_enabled && !cfg.full_enabled && user_value.is_none()
}

/// Returns the `LARP_D3D12_DRED` value this launch should request, if any.
pub fn desired_dred_env(
    base: &Path,
    cfg: GpuDetailsConfig,
    user_value: Option<&OsStr>,
) -> Option<&'static str> {
    if user_value.is_some() {
        return None;
    }
    if cfg.full_enabled {
        return Some("1");
    }
    (auto_allowed(cfg, user_value) && clean_exits_remaining(base) != 0).then_some("hw")
}

/// Sets `LARP_D3D12_DRED=1` when full diagnostics are enabled and the user did
/// not specify an override.
pub fn apply_full(child: &mut Command, cfg: GpuDetailsConfig, user_value: Option<&OsStr>) {
    if cfg.full_enabled && user_value.is_none() {
        child.env(SWITCH, "1");
    }
}

/// Sets `LARP_D3D12_DRED=hw` when a previous graphics failure armed auto
/// light-DRED and no override wins. Returns `true` when applied.
pub fn apply_auto(
    child: &mut Command,
    base: &Path,
    cfg: GpuDetailsConfig,
    user_value: Option<&OsStr>,
) -> bool {
    let on = auto_allowed(cfg, user_value) && clean_exits_remaining(base) != 0;
    if on {
        child.env(SWITCH, "hw");
    }
    on
}

/// Records how a run ended by itself:
/// - `Some("gpu" | "gpu-wait")`: arms `clean_exits_remaining = 3` (when allowed).
/// - `None`: clean exit, decrements `clean_exits_remaining` by 1 (removes file at 0).
/// - Other crash classes (`"access"`, `"watchdog"`, `"gpu-waited"`): leaves count unchanged.
///
/// Returns `true` when this outcome armed/kept auto light-DRED for the next launch.
pub fn record_run_outcome(
    base: &Path,
    cfg: GpuDetailsConfig,
    user_value: Option<&OsStr>,
    crash: Option<&str>,
) -> bool {
    let left = clean_exits_remaining(base);
    let gpu_failure = matches!(crash, Some("gpu" | "gpu-wait"));
    let next = if !cfg.auto_enabled {
        0
    } else if gpu_failure && auto_allowed(cfg, user_value) {
        CLEAN_EXITS_AFTER_CRASH
    } else {
        left.saturating_sub(u8::from(crash.is_none()))
    };
    if next != left
        && let Err(e) = write_state(base, GpuDetailsState { clean_exits_remaining: next })
    {
        tracing::warn!(path = %state_path(base).display(), error = %e, "gpu_details: failed to update state");
    }
    gpu_failure && auto_allowed(cfg, user_value) && clean_exits_remaining(base) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-gpu-details-{tag}-{}-{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cmd_env(base: &Path, cfg: GpuDetailsConfig, user: Option<&str>) -> Option<String> {
        let mut child = Command::new("larp.exe");
        let on = apply_auto(&mut child, base, cfg, user.map(OsStr::new));
        let value = child
            .get_envs()
            .find(|(k, _)| *k == SWITCH)
            .and_then(|(_, v)| v.map(|s| s.to_string_lossy().into_owned()));
        assert_eq!(on, value.is_some());
        value
    }

    #[test]
    fn gpu_crash_arms_3_and_3_clean_exits_disarm() {
        let dir = temp_dir("lifecycle");
        let cfg = GpuDetailsConfig::default();
        assert_eq!(clean_exits_remaining(&dir), 0);
        assert_eq!(cmd_env(&dir, cfg, None), None);

        // Non-GPU failures never arm light-DRED.
        for crash in [None, Some("access"), Some("watchdog"), Some("gpu-waited")] {
            assert!(!record_run_outcome(&dir, cfg, None, crash), "{crash:?}");
        }
        assert_eq!(clean_exits_remaining(&dir), 0);

        // Both `"gpu"` and `"gpu-wait"` arm `clean_exits_remaining = 3`.
        for id in ["gpu", "gpu-wait"] {
            assert!(record_run_outcome(&dir, cfg, None, Some(id)), "{id}");
            assert_eq!(clean_exits_remaining(&dir), 3);
            assert_eq!(cmd_env(&dir, cfg, None).as_deref(), Some("hw"));
            assert_eq!(desired_dred_env(&dir, cfg, None), Some("hw"));

            // Non-GPU crash neither counts as clean nor re-arms.
            assert!(!record_run_outcome(&dir, cfg, None, Some("access")));
            assert_eq!(clean_exits_remaining(&dir), 3);

            // Exactly 3 clean exits disarm and delete the file.
            for expected_left in [3u8, 2, 1] {
                assert_eq!(clean_exits_remaining(&dir), expected_left);
                assert_eq!(cmd_env(&dir, cfg, None).as_deref(), Some("hw"));
                assert!(!record_run_outcome(&dir, cfg, None, None));
            }
            assert_eq!(clean_exits_remaining(&dir), 0);
            assert_eq!(cmd_env(&dir, cfg, None), None);
            assert!(!state_path(&dir).exists());
        }

        // A second GPU failure resets the counter back to 3.
        assert!(record_run_outcome(&dir, cfg, None, Some("gpu")));
        record_run_outcome(&dir, cfg, None, None);
        assert_eq!(clean_exits_remaining(&dir), 2);
        assert!(record_run_outcome(&dir, cfg, None, Some("gpu")));
        assert_eq!(clean_exits_remaining(&dir), 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_user_env_and_full_mode_win() {
        let dir = temp_dir("overrides");
        let mut cfg = GpuDetailsConfig::default();
        assert!(record_run_outcome(&dir, cfg, None, Some("gpu")));

        // User-specified value always wins and never re-arms.
        assert_eq!(cmd_env(&dir, cfg, Some("1")), None);
        assert_eq!(desired_dred_env(&dir, cfg, Some(OsStr::new("0"))), None);
        assert!(!record_run_outcome(&dir, cfg, Some(OsStr::new("0")), Some("gpu")));

        // Full DRED sets `LARP_D3D12_DRED=1` unless overridden by user env.
        cfg.full_enabled = true;
        assert_eq!(desired_dred_env(&dir, cfg, None), Some("1"));
        let mut child = Command::new("larp.exe");
        apply_full(&mut child, cfg, None);
        let got = child.get_envs().find(|(k, _)| *k == SWITCH).and_then(|(_, v)| v);
        assert_eq!(got, Some(OsStr::new("1")));
        for v in ["0", "off", "hw", ""] {
            assert_eq!(desired_dred_env(&dir, cfg, Some(OsStr::new(v))), None);
        }
        assert_eq!(cmd_env(&dir, cfg, None), None);
        assert!(!record_run_outcome(&dir, cfg, None, Some("gpu")));

        // Disabling auto clears pending count.
        cfg.full_enabled = false;
        cfg.auto_enabled = false;
        assert_eq!(cmd_env(&dir, cfg, None), None);
        assert!(!record_run_outcome(&dir, cfg, None, Some("gpu")));
        assert_eq!(clean_exits_remaining(&dir), 0);
        assert!(!state_path(&dir).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn damaged_state_file_fails_safe() {
        let dir = temp_dir("damaged");
        for (text, left) in [
            ("", 0),
            ("garbage", 0),
            ("-1", 0),
            ("2\r\n", 2),
            ("clean_exits_remaining=3\n", 3),
            ("200", CLEAN_EXITS_AFTER_CRASH),
            ("999", 0),
        ] {
            fs::write(state_path(&dir), text).unwrap();
            assert_eq!(clean_exits_remaining(&dir), left, "{text:?}");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
