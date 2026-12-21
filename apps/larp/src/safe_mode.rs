//! Safe Mode for `larp run` (`--safe`, `--safe-strict`, `LARP_SAFE_MODE=1`,
//! `LARP_SAFE_STRICT=1`): a start with the optional pieces that are the
//! usual suspects in a crash loop turned off, and with conservative
//! budgets, so a title that crashed with them can be told from one that
//! cannot start here at all.
//!
//! [`plan`] is pure: it decides the overrides, budgets and console from
//! what was asked and what the command line already gave, so every choice
//! is testable without touching the process' environment. [`apply`] puts
//! the overrides in place, before the settings menu, a mod, the advisor
//! or the title reads the environment, and prints the banner that also
//! goes to `play.log`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use crate::Console;

/// The stream budget Safe Mode assumes when the command line gave none: an
/// 8 GB card's, where the menu or the title's own choice may be larger.
pub const STREAM_BUDGET_MB: u64 = 2000;

/// The card budget Safe Mode assumes when the command line gave none.
pub const CARD_BUDGET_MB: u64 = 4096;

/// Minimum dedicated VRAM (MiB) before Safe Mode scales above the 8 GiB floor.
pub const LARGE_VRAM_THRESHOLD_MB: u64 = 10_240;

/// Safe Mode stream budget (MiB) on `>= 10 GiB` discrete GPUs so streaming
/// avoids the 2000 MB pause cliff observed on 12 GB cards.
pub const LARGE_STREAM_BUDGET_MB: u64 = 3072;

/// Maximum Safe Mode card budget (MiB) when scaling with dedicated VRAM.
pub const LARGE_CARD_BUDGET_CAP_MB: u64 = 8192;

/// Chooses Safe Mode `(stream_budget_mb, card_budget_mb)` from detected
/// dedicated VRAM in MiB. Cards below 10 GiB (or unknown VRAM) keep the
/// conservative `(2000, 4096)` 8 GiB floor; `>= 10 GiB` discrete GPUs scale
/// `card_budget_mb = (vram_mb * 70 / 100).clamp(4096, 8192)` and raise
/// `stream_budget_mb` to `3072`.
pub fn safe_budgets_for_vram(dedicated_vram_mb: Option<u64>) -> (u64, u64) {
    match dedicated_vram_mb {
        Some(mb) if mb >= LARGE_VRAM_THRESHOLD_MB => {
            let card = (mb.saturating_mul(70) / 100).clamp(CARD_BUDGET_MB, LARGE_CARD_BUDGET_CAP_MB);
            (LARGE_STREAM_BUDGET_MB, card)
        }
        _ => (STREAM_BUDGET_MB, CARD_BUDGET_MB),
    }
}

/// Lightweight, read-only DXGI adapter VRAM probe returning the maximum
/// non-software adapter's dedicated video memory in MiB, without creating a
/// D3D12 device.
pub fn probe_primary_vram_mb() -> Option<u64> {
    larp_hle::modules::d3d12x::probe_max_vram_bytes().map(|bytes| bytes >> 20)
}

/// One environment variable Safe Mode sets, its value and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Override {
    pub var: &'static str,
    pub value: String,
    pub why: &'static str,
}

/// What the command line already chose. Safe Mode keeps these; env
/// overrides are its point, but arguments are the user's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Given {
    pub console: Option<Console>,
    pub stream_budget: Option<u64>,
    pub card_budget: Option<u64>,
}

/// What a Safe Mode start does, decided without reading or writing the
/// environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub safe: bool,
    pub strict: bool,
    pub console: Option<Console>,
    pub stream_budget: Option<u64>,
    pub card_budget: Option<u64>,
    /// The variables [`apply`] sets, in the order the banner lists them.
    pub overrides: Vec<Override>,
    /// What Safe Mode leaves alone, with the reason it cannot be applied
    /// early enough.
    pub left_alone: Vec<(&'static str, &'static str)>,
    /// The command line's choices, for the banner's "the command line's".
    pub given: Given,
    /// Safe Mode is on because the previous run of this executable did not
    /// exit cleanly (the crash marker in the cache).
    pub from_previous_crash: bool,
    /// Detected primary discrete VRAM (MiB) used to scale Safe Mode budgets,
    /// when probed.
    pub detected_vram_mb: Option<u64>,
}

impl Plan {
    /// Says the run is safe because the previous run left a crash marker.
    pub fn from_previous_crash(mut self) -> Self {
        self.from_previous_crash = true;
        self
    }
}

/// `LARP_SAFE_MODE` and `LARP_SAFE_STRICT` as booleans: `1`, `true`, `on`
/// or `yes`, in any case and with surrounding whitespace. A strict value
/// also asks for the safe one.
pub fn env_flags(safe: Option<&str>, strict: Option<&str>) -> (bool, bool) {
    let strict = is_on(strict);
    (is_on(safe) || strict, strict)
}

/// [`env_flags`] from the process' environment.
pub fn from_env() -> (bool, bool) {
    env_flags(
        std::env::var("LARP_SAFE_MODE").ok().as_deref(),
        std::env::var("LARP_SAFE_STRICT").ok().as_deref(),
    )
}

fn is_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// The folder Safe Mode keeps compiled pipelines in, beside the normal
/// one: a cache left over from a non-safe run (or a corrupt one) is not
/// read.
pub fn pipelines_dir(cache_dir: &Path) -> PathBuf {
    cache_dir.join("safe-pipelines")
}

/// The crash marker's file name in the cache.
const MARKER_FILE: &str = "safe-mode.marker";
/// Clean-room 3-launch hang/crash circuit-breaker streak file (`CR-8`).
const STREAK_FILE: &str = "safe-mode.streak";
/// Consecutive uncleaned launches of the exact same executable before escalating
/// automatically to strict Safe Mode (`CR-8`).
pub const CIRCUIT_BREAKER_LIMIT: u32 = 3;

/// The identity of the executable a crash marker belongs to: its path, size
/// and modification time. An update that changes any of them makes an older
/// marker stale, so a fixed title is not forced into Safe Mode by a marker
/// from before the fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Executable {
    pub path: PathBuf,
    pub size: u64,
    /// Nanoseconds since the Unix epoch, when the filesystem gives one.
    pub modified: Option<u128>,
}

impl Executable {
    /// The identity of `exe` now, with its path made absolute and resolved
    /// where the filesystem allows it.
    pub fn of(exe: &Path) -> std::io::Result<Self> {
        let path = std::fs::canonicalize(exe)
            .or_else(|_| std::path::absolute(exe))
            .unwrap_or_else(|_| exe.to_path_buf());
        let metadata = std::fs::metadata(&path)?;
        let modified = metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|age| age.as_nanos());
        Ok(Self {
            path,
            size: metadata.len(),
            modified,
        })
    }
}

/// The marker's text: a format line, then the executable identity, one
/// key per line. `None` for a path this format cannot carry.
fn marker_text(exe: &Executable) -> Option<String> {
    let path = exe.path.to_str()?;
    if path.contains(['\n', '\r']) {
        return None;
    }
    let modified = exe
        .modified
        .map_or_else(|| "none".to_owned(), |nanos| nanos.to_string());
    Some(format!(
        "larp-safe-mode-marker=1\npath={path}\nsize={}\nmodified={modified}\n",
        exe.size
    ))
}

/// Parses [`marker_text`]. Every line it needs must be there once: a
/// truncated file, a partial write, or anything else gives `None`, which
/// the caller treats as no marker rather than as a crash.
fn parse_marker(text: &str) -> Option<Executable> {
    let mut lines = text.lines();
    if lines.next()? != "larp-safe-mode-marker=1" {
        return None;
    }
    let (mut path, mut size, mut modified) = (None, None, None);
    for line in lines.filter(|line| !line.is_empty()) {
        let (key, value) = line.split_once('=')?;
        match key {
            "path" if path.is_none() => path = Some(PathBuf::from(value)),
            "size" if size.is_none() => size = Some(value.parse::<u64>().ok()?),
            "modified" if modified.is_none() => {
                modified = Some(if value == "none" {
                    None
                } else {
                    Some(value.parse::<u128>().ok()?)
                });
            }
            _ => return None,
        }
    }
    Some(Executable {
        path: path?,
        size: size?,
        modified: modified?,
    })
}

/// The marker's path in the cache.
pub fn marker_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join(MARKER_FILE)
}

/// The streak counter's path in the cache (`CR-8`).
pub fn streak_path(cache_dir: &Path) -> PathBuf {
    cache_dir.join(STREAK_FILE)
}

fn streak_text(exe: &Executable, count: u32) -> Option<String> {
    let base = marker_text(exe)?;
    Some(format!("{base}streak={count}\n"))
}

fn parse_streak(text: &str) -> Option<(Executable, u32)> {
    let mut lines = text.lines();
    if lines.next()? != "larp-safe-mode-marker=1" {
        return None;
    }
    let (mut path, mut size, mut modified, mut count) = (None, None, None, None);
    for line in lines.filter(|l| !l.is_empty()) {
        let (key, value) = line.split_once('=')?;
        match key {
            "path" if path.is_none() => path = Some(PathBuf::from(value)),
            "size" if size.is_none() => size = Some(value.parse::<u64>().ok()?),
            "modified" if modified.is_none() => {
                modified = Some(if value == "none" {
                    None
                } else {
                    Some(value.parse::<u128>().ok()?)
                });
            }
            "streak" if count.is_none() => count = Some(value.parse::<u32>().ok()?),
            _ => return None,
        }
    }
    Some((
        Executable {
            path: path?,
            size: size?,
            modified: modified?,
        },
        count?,
    ))
}

/// A crash marker for one executable in a cache. Written before the title
/// starts and removed when `run` returns; a process that is killed leaves
/// it, and the next start of the same executable asks for one Safe Mode
/// run.
#[derive(Clone)]
pub struct CrashMarker {
    path: PathBuf,
    streak_file: PathBuf,
    exe: Executable,
}

impl CrashMarker {
    /// The marker for `exe` under `cache_dir`; `None` when the executable
    /// cannot be identified (the run then starts without one).
    pub fn new(cache_dir: &Path, exe: &Path) -> Option<Self> {
        Executable::of(exe).ok().map(|exe| Self {
            path: marker_path(cache_dir),
            streak_file: streak_path(cache_dir),
            exe,
        })
    }

    /// Reads and advances the uncleaned-launch streak when `previous_crash` is
    /// true (`CR-8`). Returns `(streak_count, tripped_strict)` where
    /// `tripped_strict` is true at [`CIRCUIT_BREAKER_LIMIT`] consecutive
    /// uncleaned launches of this exact executable. Any executable change or
    /// corrupt file resets the streak cleanly.
    pub fn note_launch_outcome(&self, previous_crash: bool) -> (u32, bool) {
        if !previous_crash {
            self.clear_streak();
            return (0, false);
        }
        let prior = std::fs::read_to_string(&self.streak_file)
            .ok()
            .and_then(|text| parse_streak(&text))
            .filter(|(prev_exe, _)| *prev_exe == self.exe)
            .map_or(0, |(_, count)| count);
        let next = prior.saturating_add(1);
        if let Some(text) = streak_text(&self.exe, next) {
            let _ = write_atomic(&self.streak_file, &text);
        }
        (next, next >= CIRCUIT_BREAKER_LIMIT)
    }

    fn clear_streak(&self) {
        let _ = std::fs::remove_file(&self.streak_file);
    }

    /// Takes the marker a previous run may have left. `true` only when it
    /// names this exact executable: a forced termination, so Safe Mode is
    /// asked for once. A marker from an older build, or one that is
    /// truncated or corrupt, is removed and gives `false`; the marker is
    /// removed in every case it is read.
    pub fn take_previous(&self) -> bool {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return false;
        };
        let current = parse_marker(&text).is_some_and(|previous| previous == self.exe);
        self.remove_marker_file();
        current
    }

    /// Writes the marker for this run, atomically: a temporary file in the
    /// same folder, synced, then renamed over the marker. A partial write
    /// is therefore never at the marker's path; a stale temporary file is
    /// never read.
    fn arm(&self) {
        let Some(text) = marker_text(&self.exe) else {
            tracing::warn!(
                "safe mode: crash marker not written: the executable path cannot be stored"
            );
            return;
        };
        if let Err(error) = write_atomic(&self.path, &text) {
            tracing::warn!(
                "safe mode: crash marker {} not written ({error})",
                self.path.display()
            );
        }
    }

    /// Both orderly title shutdown and preload completion bypass the return from run().
    pub fn arm_for_run(&self) {
        use larp_hle::modules::lifecycle;

        self.arm();
        let marker = self.clone();
        lifecycle::on_orderly_shutdown(Box::new(move || marker.clear()));
        larp_hle::modules::d3d12x::on_preload_exit(lifecycle::run_orderly_shutdown_hooks);
    }

    /// Removes the marker: after a clean return from `run`, and again when
    /// an orderly shutdown begins, before `TerminateProcess` skips the
    /// cleanup after `run` returns. Removing a marker that is already gone
    /// is not an error.
    pub fn clear(&self) {
        self.clear_streak();
        self.remove_marker_file();
    }

    fn remove_marker_file(&self) {
        match std::fs::remove_file(&self.path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!(
                "safe mode: crash marker {} not removed ({error})",
                self.path.display()
            ),
        }
    }
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    // The cache's own writes are checked the same way `cache_subdir` checks
    // them: a marker never creates a folder inside the source tree.
    larp_core::ensure_outside_repo(dir).map_err(std::io::Error::other)?;
    std::fs::create_dir_all(dir)?;
    let temp = dir.join(format!(".{MARKER_FILE}.{}.tmp", std::process::id()));
    let written = (|| {
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp, path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// The overrides a Safe Mode start makes. `strict` implies `safe`.
///
/// Backward-compatible entry point that keeps the 8 GiB `(2000, 4096)` budget
/// floor. Call [`plan_with_vram`] when detected adapter VRAM is available.
#[cfg(test)]
pub fn plan(safe: bool, strict: bool, cache_dir: &Path, given: Given) -> Plan {
    plan_with_vram(safe, strict, cache_dir, given, None)
}

/// Like [`plan`], scaling default Safe Mode budgets upward for `>= 10 GiB`
/// discrete GPUs via [`safe_budgets_for_vram`] while preserving explicit CLI
/// `--stream-budget` / `--card-budget` overrides.
pub fn plan_with_vram(
    safe: bool,
    strict: bool,
    cache_dir: &Path,
    given: Given,
    dedicated_vram_mb: Option<u64>,
) -> Plan {
    let safe = safe || strict;
    if !safe {
        return Plan {
            safe: false,
            strict: false,
            console: given.console,
            stream_budget: given.stream_budget,
            card_budget: given.card_budget,
            overrides: Vec::new(),
            left_alone: Vec::new(),
            given,
            from_previous_crash: false,
            detected_vram_mb: dedicated_vram_mb,
        };
    }

    let mut overrides = vec![
        Override {
            var: "LARP_NO_MODS",
            value: "1".to_owned(),
            why: "no mods are loaded; a mod can crash the title",
        },
        Override {
            var: "VIPER_OFF",
            value: "1".to_owned(),
            why: "VIper mod loader off: a mod can crash the title",
        },
        Override {
            var: "LARP_ZROX",
            value: "0".to_owned(),
            why: "Z-ROX trainer off in Safe Mode",
        },
        Override {
            var: "LARP_ZROX_DLL",
            value: String::new(),
            why: "no Z-ROX trainer DLL in Safe Mode",
        },
        Override {
            var: "LARP_MFG_UNLOCKER",
            value: "0".to_owned(),
            why: "MFG Unlocker off: its loader is not asked",
        },
        Override {
            var: "LARP_MFG_UNLOCKER_DLL",
            value: String::new(),
            why: "no external MFG Unlocker DLL is named",
        },
        Override {
            var: "LARP_FRAME_GENERATION",
            value: "off".to_owned(),
            why: "frame generation off; its path touches the upscaler and reflex hooks",
        },
        Override {
            var: "LARP_DISPLAY_MODE",
            value: "windowed".to_owned(),
            why: "windowed, so a swap-chain or fullscreen mode is not the cause",
        },
        Override {
            var: "LARP_PIPELINE_CACHE_DIR",
            value: pipelines_dir(cache_dir).to_string_lossy().into_owned(),
            why: "a separate pipeline cache; stale or corrupt normal caches are not read",
        },
        Override {
            var: "LARP_RT_SER",
            value: "0".to_owned(),
            why: "DXR 1.2 SER off; stay on the baseline ray-query compute path (GH #13)",
        },
        Override {
            var: "LARP_XMEM_AWE",
            value: "0".to_owned(),
            why: "2 MiB AWE off; stay on standard 64 KiB sections (avoids placeholder mismatch, GH #35)",
        },
    ];
    if strict {
        overrides.extend([
            Override {
                var: "LARP_UPSCALER",
                value: "off".to_owned(),
                why: "the title's own upscaler path; DLSS/FSR is off",
            },
            Override {
                var: "LARP_SHADER_REPLACE",
                value: "0".to_owned(),
                why: "every shader as translated, no replacement shaders",
            },
        ]);
    }

    // Chosen in `main` before the arguments are parsed, so `--safe-strict`
    // cannot set it; leave it out rather than move `agility::choose`.
    let mut left_alone = Vec::new();
    if strict {
        left_alone.push((
            "LARP_AGILITY",
            "the Agility SDK runtime is chosen before the command line is read",
        ));
    }

    let (default_stream_mb, default_card_mb) = safe_budgets_for_vram(dedicated_vram_mb);
    Plan {
        safe: true,
        strict,
        console: given.console.or(Some(Console::SeriesS)),
        stream_budget: given.stream_budget.or(Some(default_stream_mb)),
        card_budget: given.card_budget.or(Some(default_card_mb)),
        overrides,
        left_alone,
        given,
        from_previous_crash: false,
        detected_vram_mb: dedicated_vram_mb,
    }
}

/// Puts the plan's variables in place and prints its banner to stdout and
/// the log. Call at the start of `run`, before the settings menu reads or
/// writes the environment and before a mod, the advisor or the title does.
pub fn apply(plan: &Plan) {
    if !plan.safe {
        return;
    }
    for o in &plan.overrides {
        // SAFETY: at the start of `run`, before any thread of ours reads
        // the environment.
        unsafe { std::env::set_var(o.var, &o.value) };
    }
    for line in banner(plan).lines() {
        println!("{line}");
        tracing::info!("{line}");
    }
}

/// The banner: every override and why, the budgets and console in effect,
/// and anything Safe Mode could not turn off. Empty when not in Safe Mode.
pub fn banner(plan: &Plan) -> String {
    if !plan.safe {
        return String::new();
    }
    let mut text = String::new();
    text.push_str(if plan.strict {
        "SAFE MODE (strict): crash-recovery overrides for this run only\n"
    } else {
        "SAFE MODE: crash-recovery overrides for this run only\n"
    });
    if plan.from_previous_crash {
        text.push_str(
            "  reason                        the previous run of this executable ended without a clean exit (crash marker)\n",
        );
    }
    for o in &plan.overrides {
        let shown = if o.value.is_empty() {
            format!("{}=", o.var)
        } else {
            format!("{}={}", o.var, o.value)
        };
        text.push_str(&format!("  {shown:<32}  {}\n", o.why));
    }
    let from = |given: bool| {
        if given {
            "the command line's"
        } else {
            "the command line gave none"
        }
    };
    let budget_from = |given: bool| {
        if given {
            "the command line's".to_owned()
        } else if let Some(vram_mb) = plan
            .detected_vram_mb
            .filter(|&mb| mb >= LARGE_VRAM_THRESHOLD_MB)
        {
            format!("the command line gave none; scaled for {vram_mb} MB VRAM")
        } else {
            "the command line gave none".to_owned()
        }
    };
    if let Some(mb) = plan.stream_budget {
        text.push_str(&format!(
            "  {:<32}  {} MB ({})\n",
            "stream budget",
            mb,
            budget_from(plan.given.stream_budget.is_some())
        ));
    }
    if let Some(mb) = plan.card_budget {
        text.push_str(&format!(
            "  {:<32}  {} MB ({})\n",
            "card budget",
            mb,
            budget_from(plan.given.card_budget.is_some())
        ));
    }
    if let Some(console) = plan.console {
        text.push_str(&format!(
            "  {:<32}  {} ({})\n",
            "console",
            console_name(console),
            from(plan.given.console.is_some())
        ));
    }
    for (var, why) in &plan.left_alone {
        text.push_str(&format!("  {:<32}  not changed: {why}\n", var));
    }
    text
}

fn console_name(console: Console) -> &'static str {
    match console {
        Console::SeriesX => "Series X",
        Console::SeriesS => "Series S",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> PathBuf {
        std::env::temp_dir().join("larp-safe-mode-cache")
    }

    fn value<'a>(plan: &'a Plan, var: &str) -> Option<&'a str> {
        plan.overrides
            .iter()
            .find(|o| o.var == var)
            .map(|o| o.value.as_str())
    }

    fn safe_plan() -> Plan {
        plan(true, false, &cache(), Given::default())
    }

    #[test]
    fn without_safe_mode_nothing_is_overridden() {
        let given = Given {
            console: Some(Console::SeriesX),
            stream_budget: Some(3000),
            card_budget: Some(5000),
        };
        let plan = plan(false, false, &cache(), given);
        assert!(!plan.safe);
        assert!(plan.overrides.is_empty());
        assert!(plan.left_alone.is_empty());
        assert_eq!(plan.console, Some(Console::SeriesX));
        assert_eq!(plan.stream_budget, Some(3000));
        assert_eq!(plan.card_budget, Some(5000));
        assert_eq!(banner(&plan), "");
    }

    #[test]
    fn safe_turns_off_the_optional_pieces() {
        let plan = safe_plan();
        assert_eq!(value(&plan, "LARP_NO_MODS"), Some("1"));
        assert_eq!(value(&plan, "VIPER_OFF"), Some("1"));
        assert_eq!(value(&plan, "LARP_ZROX"), Some("0"));
        assert_eq!(value(&plan, "LARP_ZROX_DLL"), Some(""));
        assert_eq!(value(&plan, "LARP_MFG_UNLOCKER"), Some("0"));
        assert_eq!(value(&plan, "LARP_MFG_UNLOCKER_DLL"), Some(""));
        assert_eq!(value(&plan, "LARP_FRAME_GENERATION"), Some("off"));
        assert_eq!(value(&plan, "LARP_DISPLAY_MODE"), Some("windowed"));
        assert_eq!(
            value(&plan, "LARP_PIPELINE_CACHE_DIR"),
            Some(cache().join("safe-pipelines").to_string_lossy().as_ref())
        );
        // The upscaler and the replacement shaders are strict's.
        assert_eq!(value(&plan, "LARP_UPSCALER"), None);
        assert_eq!(value(&plan, "LARP_SHADER_REPLACE"), None);
        assert!(plan.left_alone.is_empty());
    }

    #[test]
    fn strict_adds_no_upscaler_and_no_replacement_shaders() {
        let plan = plan(true, true, &cache(), Given::default());
        assert!(plan.strict);
        assert_eq!(value(&plan, "VIPER_OFF"), Some("1"));
        assert_eq!(value(&plan, "LARP_ZROX"), Some("0"));
        assert_eq!(value(&plan, "LARP_ZROX_DLL"), Some(""));
        assert_eq!(value(&plan, "LARP_UPSCALER"), Some("off"));
        assert_eq!(value(&plan, "LARP_SHADER_REPLACE"), Some("0"));
        // Already safe's, not a duplicate.
        assert_eq!(
            plan.overrides
                .iter()
                .filter(|o| o.var == "LARP_MFG_UNLOCKER")
                .count(),
            1
        );
        // The one thing strict cannot apply early enough is said.
        assert_eq!(plan.left_alone.len(), 1);
        assert_eq!(plan.left_alone[0].0, "LARP_AGILITY");
    }

    #[test]
    fn strict_alone_is_safe_too() {
        let plan = plan(false, true, &cache(), Given::default());
        assert!(plan.safe && plan.strict);
        assert_eq!(value(&plan, "LARP_NO_MODS"), Some("1"));
        assert_eq!(value(&plan, "LARP_UPSCALER"), Some("off"));
    }

    #[test]
    fn safe_defaults_the_budgets_and_the_console() {
        let plan = safe_plan();
        assert_eq!(plan.stream_budget, Some(STREAM_BUDGET_MB));
        assert_eq!(plan.card_budget, Some(CARD_BUDGET_MB));
        assert_eq!(plan.console, Some(Console::SeriesS));
        assert_eq!(STREAM_BUDGET_MB, 2000);
        assert_eq!(CARD_BUDGET_MB, 4096);
    }

    #[test]
    fn safe_budgets_scale_for_large_vram_and_keep_8gb_floor() {
        assert_eq!(safe_budgets_for_vram(None), (2000, 4096));
        assert_eq!(safe_budgets_for_vram(Some(0)), (2000, 4096));
        assert_eq!(safe_budgets_for_vram(Some(8192)), (2000, 4096));
        assert_eq!(safe_budgets_for_vram(Some(10_239)), (2000, 4096));
        assert_eq!(safe_budgets_for_vram(Some(10_240)), (3072, 7168));
        assert_eq!(safe_budgets_for_vram(Some(12_242)), (3072, 8192));
        assert_eq!(safe_budgets_for_vram(Some(16_384)), (3072, 8192));
        assert_eq!(safe_budgets_for_vram(Some(24_576)), (3072, 8192));
        assert_eq!(safe_budgets_for_vram(Some(u64::MAX)), (3072, 8192));
    }

    #[test]
    fn plan_with_vram_scales_defaults_and_preserves_cli_overrides() {
        let scaled = plan_with_vram(true, false, &cache(), Given::default(), Some(12_242));
        assert_eq!(scaled.stream_budget, Some(3072));
        assert_eq!(scaled.card_budget, Some(8192));
        assert_eq!(scaled.detected_vram_mb, Some(12_242));
        assert_eq!(value(&scaled, "LARP_NO_MODS"), Some("1"));
        assert_eq!(
            value(&scaled, "LARP_PIPELINE_CACHE_DIR"),
            Some(cache().join("safe-pipelines").to_string_lossy().as_ref())
        );
        let text = banner(&scaled);
        assert!(text.contains("3072 MB"), "{text}");
        assert!(text.contains("8192 MB"), "{text}");
        assert!(text.contains("12242 MB VRAM"), "{text}");

        // Explicit CLI overrides win individually and together.
        let partial = plan_with_vram(
            true,
            false,
            &cache(),
            Given {
                console: Some(Console::SeriesX),
                stream_budget: Some(2500),
                card_budget: None,
            },
            Some(16_384),
        );
        assert_eq!(partial.stream_budget, Some(2500));
        assert_eq!(partial.card_budget, Some(8192));
        assert_eq!(partial.console, Some(Console::SeriesX));

        let both = plan_with_vram(
            true,
            false,
            &cache(),
            Given {
                console: None,
                stream_budget: Some(2500),
                card_budget: Some(6000),
            },
            Some(24_576),
        );
        assert_eq!(both.stream_budget, Some(2500));
        assert_eq!(both.card_budget, Some(6000));
        assert_eq!(value(&both, "LARP_FRAME_GENERATION"), Some("off"));
    }

    #[test]
    fn the_command_lines_budgets_and_console_are_kept() {
        let given = Given {
            console: Some(Console::SeriesX),
            stream_budget: Some(3000),
            card_budget: Some(5000),
        };
        let plan = plan(true, false, &cache(), given);
        assert_eq!(plan.stream_budget, Some(3000));
        assert_eq!(plan.card_budget, Some(5000));
        assert_eq!(plan.console, Some(Console::SeriesX));
        // Every safe override is still applied.
        assert_eq!(value(&plan, "LARP_NO_MODS"), Some("1"));
        assert_eq!(value(&plan, "LARP_FRAME_GENERATION"), Some("off"));
    }

    #[test]
    fn the_safe_pipeline_cache_is_beside_the_normal_one_and_outside_the_tree() {
        let safe = pipelines_dir(&cache());
        assert_eq!(safe, cache().join("safe-pipelines"));
        assert_ne!(safe, cache().join("pipelines"));
        assert!(!safe.starts_with(env!("CARGO_MANIFEST_DIR")));
        assert!(larp_core::ensure_outside_repo(&safe).is_ok());
    }

    #[test]
    fn the_banner_lists_every_override_budget_and_console() {
        let text = banner(&safe_plan());
        for important in [
            "SAFE MODE",
            "LARP_NO_MODS=1",
            "LARP_MFG_UNLOCKER=0",
            "LARP_FRAME_GENERATION=off",
            "LARP_DISPLAY_MODE=windowed",
            "safe-pipelines",
            "2000 MB",
            "4096 MB",
            "Series S",
        ] {
            assert!(text.contains(important), "{important} not in:\n{text}");
        }
        assert!(!text.contains("LARP_UPSCALER=off"), "{text}");
    }

    #[test]
    fn the_strict_banner_names_what_it_adds_and_what_it_leaves_alone() {
        let text = banner(&plan(true, true, &cache(), Given::default()));
        assert!(text.contains("SAFE MODE (strict)"), "{text}");
        assert!(text.contains("LARP_UPSCALER=off"), "{text}");
        assert!(text.contains("LARP_SHADER_REPLACE=0"), "{text}");
        assert!(text.contains("LARP_AGILITY"), "{text}");
        assert!(text.contains("not changed"), "{text}");
    }

    #[test]
    fn the_banner_says_when_the_command_line_gave_a_value() {
        let given = Given {
            console: Some(Console::SeriesX),
            stream_budget: Some(3000),
            card_budget: Some(5000),
        };
        let text = banner(&plan(true, false, &cache(), given));
        assert!(text.contains("3000 MB (the command line's)"), "{text}");
        assert!(text.contains("5000 MB (the command line's)"), "{text}");
        assert!(text.contains("Series X (the command line's)"), "{text}");
        assert!(
            !text.contains("2000 MB"),
            "the default replaced the command line's: {text}"
        );
    }

    #[test]
    fn safe_mode_and_strict_mode_come_from_the_environment() {
        for on in ["1", "true", "on", "yes", " TRUE "] {
            assert_eq!(env_flags(Some(on), None), (true, false), "{on:?}");
            assert_eq!(env_flags(None, Some(on)), (true, true), "{on:?}");
        }
        for off in ["", "0", "false", "no", "off"] {
            assert_eq!(env_flags(Some(off), Some(off)), (false, false), "{off:?}");
        }
        assert_eq!(env_flags(None, None), (false, false));
    }

    /// A folder of this test's own, removed at the end.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "larp-safe-mode-marker-{name}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("the test folder");
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_exe(dir: &Path, bytes: &[u8]) -> PathBuf {
        let exe = dir.join("game_scarlett_master.exe");
        std::fs::write(&exe, bytes).expect("the test executable");
        exe
    }

    #[test]
    fn a_clean_exit_clears_the_crash_marker() {
        let dir = Scratch::new("clean");
        let exe = write_exe(dir.path(), b"build 1");
        // The cache folder is made by the first marker write.
        let cache = dir.path().join("cache");
        let marker = CrashMarker::new(&cache, &exe).expect("a marker");
        marker.arm();
        assert!(marker.path.exists(), "armed before the title starts");
        marker.clear();
        assert!(!marker.path.exists(), "removed on a clean return");
        assert!(
            !marker.take_previous(),
            "nothing is left to ask for safe mode"
        );
    }

    #[test]
    fn preload_exit_only_clears_the_marker_on_success() {
        // Run the real process exit in a child, with its own shutdown hooks.
        let exe = std::env::current_exe().unwrap();
        if let Some(cache) = std::env::var_os("TEST_PRELOAD_MARKER_DIR") {
            let cache = PathBuf::from(cache);
            let marker = CrashMarker::new(&cache, &exe).unwrap();
            marker.arm_for_run();
            assert!(marker.path.exists());
            if cache.ends_with("interrupted") {
                std::process::exit(17);
            }
            larp_hle::modules::d3d12x::preload_done(0);
        }

        let dir = Scratch::new("preload");
        for (case, code) in [("interrupted", 17), ("complete", 0)] {
            let cache = dir.path().join(case);
            let status = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "safe_mode::tests::preload_exit_only_clears_the_marker_on_success",
                ])
                .env("TEST_PRELOAD_MARKER_DIR", &cache)
                .env("LARP_PRELOAD_FLUSH_S", "0")
                .status()
                .unwrap();
            assert_eq!(status.code(), Some(code));
            assert!(cache.is_dir(), "the child armed the marker");
            let next = CrashMarker::new(&cache, &exe).unwrap();
            assert_eq!(next.path.exists(), code != 0);
            assert_eq!(next.take_previous(), code != 0);
        }
    }

    #[test]
    fn a_forced_termination_asks_for_exactly_one_safe_start() {
        let dir = Scratch::new("killed");
        let exe = write_exe(dir.path(), b"build 1");
        let running = CrashMarker::new(dir.path(), &exe).expect("a marker");
        running.arm();
        // The process is killed: nothing clears the marker.
        drop(running);

        let next = CrashMarker::new(dir.path(), &exe).expect("a marker");
        assert!(next.take_previous(), "the next start is Safe Mode");
        assert!(!next.path.exists(), "the marker is consumed");
        assert!(!next.take_previous(), "only one start is forced");
    }

    #[test]
    fn an_orderly_close_clears_the_marker_before_the_next_launch() {
        let dir = Scratch::new("orderly-close");
        let exe = write_exe(dir.path(), b"build 1");
        let cache = dir.path().join("cache");
        let marker = CrashMarker::new(&cache, &exe).expect("a marker");
        marker.arm();
        assert!(marker.path.exists(), "armed before the title starts");

        // What an orderly title close does before it ends the process: the
        // launcher registers this very hook (`main.rs`), and the shutdown
        // runs it before `TerminateProcess` skips the cleanup after `run`
        // returns. A normal window close must not force Safe Mode on the
        // next launch.
        let registered = marker.clone();
        larp_hle::modules::lifecycle::on_orderly_shutdown(Box::new(move || registered.clear()));
        larp_hle::modules::lifecycle::run_orderly_shutdown_hooks();
        assert!(
            !marker.path.exists(),
            "removed when the orderly shutdown begins"
        );

        // The relaunch (or any next start) reads no marker: it starts plain.
        let relaunched = CrashMarker::new(&cache, &exe).expect("a marker");
        assert!(
            !relaunched.take_previous(),
            "a normal close does not ask for Safe Mode"
        );
    }

    #[test]
    fn an_updated_executable_invalidates_an_old_marker() {
        let dir = Scratch::new("updated");
        let exe = write_exe(dir.path(), b"old build");
        let old = CrashMarker::new(dir.path(), &exe).expect("a marker");
        old.arm();

        // A new build: same path, other size (and usually other time).
        std::fs::write(&exe, b"new build with a different size").expect("the updated executable");
        let updated = CrashMarker::new(dir.path(), &exe).expect("a marker");
        assert!(!updated.take_previous(), "an older build's marker is stale");
        assert!(!updated.path.exists(), "the stale marker is cleared");

        // A marker for another executable at the same cache path is stale too.
        let other = dir.path().join("other.exe");
        std::fs::write(&other, b"same bytes").expect("the other executable");
        let other_marker = CrashMarker::new(dir.path(), &other).expect("a marker");
        other_marker.arm();
        let current = CrashMarker::new(dir.path(), &exe).expect("a marker");
        assert!(
            !current.take_previous(),
            "another executable's marker is stale"
        );
        assert!(!current.path.exists(), "the stale marker is cleared");
    }

    #[test]
    fn partial_and_corrupt_markers_are_ignored_and_cleared() {
        let dir = Scratch::new("partial");
        let exe = write_exe(dir.path(), b"build 1");
        let marker = CrashMarker::new(dir.path(), &exe).expect("a marker");
        for text in [
            "",
            "larp-safe-mode-marker=1\n",
            "larp-safe-mode-marker=1\npath=C:\\game.exe\nsize=12\n",
            "larp-safe-mode-marker=2\npath=C:\\game.exe\nsize=12\nmodified=3\n",
            "larp-safe-mode-marker=1\npath=C:\\game.exe\nsize=not-a-number\nmodified=3\n",
            "larp-safe-mode-marker=1\npath=C:\\game.exe\nsize=12\nmodified=3\nextra=4\n",
            "not a marker at all\n",
        ] {
            std::fs::write(&marker.path, text).expect("the test marker");
            assert!(!marker.take_previous(), "treated as absent: {text:?}");
            assert!(!marker.path.exists(), "cleared: {text:?}");
        }
    }

    #[test]
    fn marker_writes_are_atomic_and_replace_an_older_marker() {
        let dir = Scratch::new("atomic");
        let exe = write_exe(dir.path(), b"build 1");
        let marker = CrashMarker::new(dir.path(), &exe).expect("a marker");
        marker.arm();
        let first = std::fs::read_to_string(&marker.path).expect("the marker");
        assert_eq!(parse_marker(&first), Some(marker.exe.clone()), "{first}");
        marker.arm();
        let second = std::fs::read_to_string(&marker.path).expect("the marker");
        assert_eq!(parse_marker(&second), Some(marker.exe.clone()), "{second}");
        let temporary: Vec<_> = std::fs::read_dir(dir.path())
            .expect("the test folder")
            .flatten()
            .filter(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                name.contains(MARKER_FILE) && name.ends_with(".tmp")
            })
            .collect();
        assert!(temporary.is_empty(), "a temporary write was left behind");

        // A partial temp file from a killed writer is not the marker.
        let partial = dir
            .path()
            .join(format!(".{MARKER_FILE}.{}.tmp", std::process::id()));
        std::fs::write(&partial, "larp-safe-mode-marker=1\npath=half").expect("the partial file");
        marker.clear();
        assert!(
            !marker.take_previous(),
            "a partial temporary file is never read as the marker"
        );
    }

    #[test]
    fn a_marker_is_never_written_inside_the_source_tree() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("safe-mode-marker-never-made");
        let marker = CrashMarker {
            path: marker_path(&dir),
            streak_file: streak_path(&dir),
            exe: Executable {
                path: PathBuf::from("game.exe"),
                size: 1,
                modified: None,
            },
        };
        marker.arm();
        assert!(!dir.exists(), "the marker policy refused the source tree");
    }

    #[test]
    fn a_previous_crash_is_named_in_the_banner() {
        let plan = safe_plan().from_previous_crash();
        assert!(plan.from_previous_crash);
        let text = banner(&plan);
        assert!(text.contains("previous run"), "{text}");
        assert!(text.contains("crash marker"), "{text}");
    }

    #[test]
    fn circuit_breaker_trips_at_three_consecutive_uncleaned_launches() {
        let dir = Scratch::new("breaker");
        let exe_path = dir.path().join("game.exe");
        std::fs::write(&exe_path, b"exe-v1").unwrap();
        let marker = CrashMarker::new(dir.path(), &exe_path).unwrap();

        // Launch 1 crashes
        marker.arm();
        assert!(marker.take_previous());
        assert_eq!(marker.note_launch_outcome(true), (1, false));
        // Launch 2 crashes
        marker.arm();
        assert!(marker.take_previous());
        assert_eq!(marker.note_launch_outcome(true), (2, false));
        // Launch 3 crashes -> trips strict Safe Mode circuit breaker
        marker.arm();
        assert!(marker.take_previous());
        assert_eq!(marker.note_launch_outcome(true), (3, true));
        // Clean exit resets streak
        marker.clear();
        assert_eq!(marker.note_launch_outcome(false), (0, false));
        assert!(!streak_path(dir.path()).exists());
    }

    #[test]
    fn circuit_breaker_resets_when_executable_changes() {
        let dir = Scratch::new("breaker-exe");
        let exe_path = dir.path().join("game.exe");
        std::fs::write(&exe_path, b"exe-v1").unwrap();
        let m1 = CrashMarker::new(dir.path(), &exe_path).unwrap();
        assert_eq!(m1.note_launch_outcome(true), (1, false));
        assert_eq!(m1.note_launch_outcome(true), (2, false));
        std::fs::write(&exe_path, b"exe-v2-updated").unwrap();
        let m2 = CrashMarker::new(dir.path(), &exe_path).unwrap();
        assert_eq!(m2.note_launch_outcome(true), (1, false));
    }
}
