//! Per-GPU observed VRAM cap persistence and lock-free F10/F2 header VRAM
//! readout (`W17E-2` + `#5092`, adapted from `01-vodka` `cardmem/observed.rs`,
//! `b97d1a94`, GPL-3.0-or-later).
//!
//! Frame threads only publish a completed sample window; medians, settings
//! lookup, JSON serialization, and atomic replacement run on a dedicated
//! background thread. Zero external serde dependency is required.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, mpsc};

use crate::cardmem::Figures;

/// Threshold at which the header VRAM bar shifts from Mint (`Normal`) to
/// Caramel (`Tight`).
pub const TIGHT_RATIO: f32 = 0.88;
/// Minimum used VRAM (MiB) before a sample counts toward observed world stats.
const MIN_WORLD_USED_MB: u64 = 3500;
/// Minimum completed windows required before persisting a session record.
const MIN_WINDOWS_TO_SAVE: usize = 3;
/// Schema version for `vram-observed.json`.
pub const SCHEMA_VERSION: u32 = 1;

/// Visual health state for the F10 / F2 header VRAM target/budget bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramTone {
    /// Under the tight threshold (`#6EE7A8` Mint Cream).
    Normal,
    /// Approaching target/budget (`#F5B942` Salted Caramel).
    Tight,
    /// Over target/budget (`#F26D7D` Cherry Glaze).
    OverBudget,
}

/// Lock-free, syscall-free snapshot for header VRAM bars (`#5092`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeaderVram {
    pub used: u64,
    pub budget: u64,
    /// Explicit `--card-budget` / safety target (`0` when unavailable).
    pub target: u64,
    /// Whether `target` reflects an explicit budget target (`true`) or the
    /// DXGI system budget (`false`).
    pub explicit_target: bool,
}

impl HeaderVram {
    /// Builds a snapshot from `cardmem` figures and optional explicit `--card-budget`.
    #[inline]
    pub const fn from_figures(used: u64, budget: u64, target: u64, explicit_target: bool) -> Self {
        Self { used, budget, target, explicit_target }
    }

    /// Active limit used for warning state and label (`target` when > 0, else `budget`).
    #[inline]
    pub const fn active_limit(&self) -> u64 {
        if self.target > 0 { self.target } else { self.budget }
    }

    /// Ratio `[0.0, 1.0]` of `used` relative to the displayed bar scale.
    #[inline]
    pub fn fill_fraction(&self) -> f32 {
        let scale = self.budget.max(self.target).max(self.used);
        if scale == 0 {
            0.0
        } else {
            (self.used as f64 / scale as f64).clamp(0.0, 1.0) as f32
        }
    }

    /// Position `[0.0, 1.0]` of the target tick mark along the bar, if distinct from scale.
    #[inline]
    pub fn target_fraction(&self) -> Option<f32> {
        let scale = self.budget.max(self.target).max(self.used);
        if self.target == 0 || scale == 0 {
            None
        } else {
            Some((self.target as f64 / scale as f64).clamp(0.0, 1.0) as f32)
        }
    }

    /// Status tone (`Normal` -> `Tight` -> `OverBudget`) for ButterCream UI bars.
    #[inline]
    pub fn tone(&self) -> VramTone {
        let limit = self.active_limit();
        if limit == 0 {
            return VramTone::Normal;
        }
        if self.used > limit {
            VramTone::OverBudget
        } else if (self.used as f64 / limit as f64) >= f64::from(TIGHT_RATIO) {
            VramTone::Tight
        } else {
            VramTone::Normal
        }
    }

    /// Suffix distinguishing explicit `target` vs system `budget` (`01-vodka` `#5092`).
    pub fn suffix(&self) -> String {
        let gib = 1_073_741_824.0f64;
        if self.explicit_target && self.target > 0 {
            format!(" / {:.1} GiB target", self.target as f64 / gib)
        } else if self.target > 0 && self.target < self.budget {
            format!(" / {:.1} GiB target", self.target as f64 / gib)
        } else if self.budget > 0 {
            format!(" / {:.1} GiB budget", self.budget as f64 / gib)
        } else {
            " GiB".to_owned()
        }
    }

    /// Compact readout string for narrow headers (e.g. `"6.4 / 12.0 GiB target"`).
    pub fn readout(&self) -> String {
        let used_gib = self.used as f64 / 1_073_741_824.0f64;
        format!("{used_gib:.1}{}", self.suffix())
    }
}

/// Returns the latest cached VRAM snapshot without issuing any DXGI syscall.
pub fn header_vram() -> Option<HeaderVram> {
    let f = crate::cardmem::cached_figures()?;
    Some(HeaderVram::from_figures(
        f.used,
        f.budget,
        f.target(),
        crate::cardmem::has_explicit_budget(),
    ))
}

// ------------------------------------------------ observed VRAM persistence

type Choices = fn() -> Option<BTreeMap<&'static str, String>>;
static SOURCE: OnceLock<(PathBuf, Choices)> = OnceLock::new();
static DEVICE: OnceLock<(String, String, u32)> = OnceLock::new();

/// Registers the settings snapshot source and destination directory (`vram-observed.json`).
pub fn observe_settings(path: &Path, choices: Choices) {
    let _ = SOURCE.set((path.with_file_name("vram-observed.json"), choices));
}

/// Registers the active GPU name, driver version string, and PCI vendor ID.
pub fn observe_adapter(name: &str, version: String, vendor: u32) {
    let _ = DEVICE.set((name.into(), version, vendor));
}

/// Returns the observed adapter PCI vendor ID, if recorded.
pub fn observed_vendor() -> Option<u32> {
    DEVICE.get().map(|d| d.2)
}

/// Settings tuple keyed into an observed VRAM session record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObservedSettings {
    pub console: String,
    pub resolution: String,
    pub texture_detail: String,
    pub dlss_preset: String,
    pub dlss_int8: String,
    pub card_budget_mb: u64,
    pub stream_budget_mb: u64,
    pub kept_mips_mb: u64,
}

impl ObservedSettings {
    pub fn from_choices(console: &str, resolution: &str, get: impl Fn(&str) -> String) -> Self {
        Self {
            console: console.to_owned(),
            resolution: resolution.to_owned(),
            texture_detail: get("texture_detail"),
            dlss_preset: get("dlss_preset"),
            dlss_int8: get("dlss_int8"),
            card_budget_mb: 0,
            stream_budget_mb: 0,
            kept_mips_mb: 0,
        }
    }
}

/// Snapshot persisted to `vram-observed.json` once enough windows complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VramObserved {
    pub schema: u32,
    pub gpu: String,
    pub driver_version: String,
    pub settings: ObservedSettings,
    pub windows: u64,
    pub median_used_mb: u32,
    pub median_budget_mb: u32,
    pub peak_used_mb: u32,
    pub max_pressure_level: u32,
    pub over_target_samples: u64,
    pub total_samples: u64,
}

/// Builds the current settings snapshot using the registered source callback.
pub fn current_settings((w, h): (u32, u32)) -> Option<ObservedSettings> {
    let (_, choices) = SOURCE.get()?;
    let values = choices()?;
    let console = match crate::console::current() {
        crate::console::Console::SeriesX => "series-x",
        crate::console::Console::SeriesS => "series-s",
    };
    let mut s = ObservedSettings::from_choices(console, &format!("{w}x{h}"), |key| {
        values.get(key).cloned().unwrap_or_else(|| "default".into())
    });
    s.dlss_preset = std::env::var("LARP_DLSS_PRESET").unwrap_or_else(|_| "default".into());
    s.dlss_int8 = std::env::var("LARP_DLSS_INT8").unwrap_or_else(|_| "off".into());
    s.card_budget_mb = crate::cardmem::asked_budget().unwrap_or(0) >> 20;
    s.stream_budget_mb = env_mb("LARP_STREAM_BUDGET");
    // `mips::kept_cap` is private until coordinator wires `pub(crate)`; fall back to env.
    s.kept_mips_mb = env_mb("LARP_KEPT_MIPS_MB").max(env_mb("LARP_KEPT_MAX_MB"));
    Some(s)
}

fn env_mb(var: &str) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| mb < (1 << 20))
        .unwrap_or(0)
}

/// One completed observation window accumulated on the frame thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Window {
    pub samples: u64,
    pub over_target: u64,
    pub peak: u32,
    pub pressure: u32,
    pub used: u32,
    pub budget: u32,
}

impl Window {
    pub const EMPTY: Self = Self {
        samples: 0,
        over_target: 0,
        peak: 0,
        pressure: 0,
        used: 0,
        budget: 0,
    };

    pub(crate) fn sample_figures(&mut self, f: Figures, level: u32) {
        self.sample_raw(f.used, f.budget, f.system, f.target(), level);
    }

    /// Accumulates one sample; ignores loading screens (< 3500 MiB) and zero budgets.
    pub fn sample_raw(&mut self, used: u64, budget: u64, system: u64, target: u64, level: u32) {
        if used >> 20 < MIN_WORLD_USED_MB || system == 0 || budget == 0 {
            return;
        }
        self.samples += 1;
        self.over_target += u64::from(target > 0 && used > target);
        self.pressure = self.pressure.max(level);
        self.used = (used >> 20) as u32;
        self.peak = self.peak.max(self.used);
        // Preserve DXGI's uncapped allowance so a later launch can remove a cap.
        self.budget = (system >> 20) as u32;
    }

    /// Hands this window off to the non-blocking background persistence thread.
    pub fn publish(self) {
        if self.samples == 0 {
            return;
        }
        let (Some((path, _)), Some((gpu, driver, _))) = (SOURCE.get(), DEVICE.get()) else {
            return;
        };
        static WRITER: OnceLock<Option<mpsc::SyncSender<Window>>> = OnceLock::new();
        let writer = WRITER.get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel(1);
            std::thread::Builder::new()
                .name("vram-observed".into())
                .spawn(move || {
                    let mut session = Session::default();
                    for window in rx {
                        let Some(settings) = crate::dlss::live_sizes()
                            .map(|(_, [w, h])| (w, h))
                            .and_then(current_settings)
                        else {
                            continue;
                        };
                        if let Some(record) = session.record(window, settings, gpu, driver) {
                            let _ = save_record(path, &record);
                        }
                    }
                })
                .ok()?;
            Some(tx)
        });
        if let Some(writer) = writer {
            let _ = writer.try_send(self);
        }
    }
}

/// Rolling session aggregator that resets whenever live settings change.
#[derive(Default)]
pub struct Session {
    settings: ObservedSettings,
    used: Vec<u32>,
    budgets: Vec<u32>,
    peak: u32,
    pressure: u32,
    samples: u64,
    over_target: u64,
}

fn median(values: &mut [u32]) -> u32 {
    values.sort_unstable();
    let mid = values.len() / 2;
    (values[mid] + values[(values.len() - 1) / 2]).div_ceil(2)
}

impl Session {
    /// Adds a completed window and returns a persistable snapshot once at least
    /// [`MIN_WINDOWS_TO_SAVE`] windows match the same settings.
    pub fn record(
        &mut self,
        window: Window,
        settings: ObservedSettings,
        gpu: &str,
        driver: &str,
    ) -> Option<VramObserved> {
        if self.settings != settings {
            *self = Self { settings, ..Self::default() };
        }
        self.used.push(window.used);
        self.budgets.push(window.budget);
        self.peak = self.peak.max(window.peak);
        self.pressure = self.pressure.max(window.pressure);
        self.samples += window.samples;
        self.over_target += window.over_target;
        if self.used.len() < MIN_WINDOWS_TO_SAVE {
            return None;
        }
        Some(VramObserved {
            schema: SCHEMA_VERSION,
            gpu: gpu.into(),
            driver_version: driver.into(),
            settings: self.settings.clone(),
            windows: self.used.len() as u64,
            median_used_mb: median(&mut self.used),
            median_budget_mb: median(&mut self.budgets),
            peak_used_mb: self.peak,
            max_pressure_level: self.pressure,
            over_target_samples: self.over_target,
            total_samples: self.samples,
        })
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_string_field(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)? + needle.len();
    let rest = text[start..].trim_start().strip_prefix(':')?.trim_start();
    let mut chars = rest.strip_prefix('"')?.chars();
    let mut out = String::new();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(code)?);
                }
                _ => return None,
            },
            c => out.push(c),
        }
    }
    None
}

fn json_u64_field(text: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)? + needle.len();
    let rest = text[start..].trim_start().strip_prefix(':')?.trim_start();
    let digits_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    (digits_end > 0).then(|| rest[..digits_end].parse().ok()).flatten()
}

/// Serializes an observed record to deterministic camelCase JSON.
pub fn encode_record(record: &VramObserved) -> String {
    format!(
        "{{\
\"schema\":{},\
\"gpu\":\"{}\",\
\"driverVersion\":\"{}\",\
\"settings\":{{\
\"console\":\"{}\",\
\"resolution\":\"{}\",\
\"textureDetail\":\"{}\",\
\"dlssPreset\":\"{}\",\
\"dlssInt8\":\"{}\",\
\"cardBudgetMb\":{},\
\"streamBudgetMb\":{},\
\"keptMipsMb\":{}\
}},\
\"windows\":{},\
\"medianUsedMb\":{},\
\"medianBudgetMb\":{},\
\"peakUsedMb\":{},\
\"maxPressureLevel\":{},\
\"overTargetSamples\":{},\
\"totalSamples\":{}\
}}",
        record.schema,
        json_escape(&record.gpu),
        json_escape(&record.driver_version),
        json_escape(&record.settings.console),
        json_escape(&record.settings.resolution),
        json_escape(&record.settings.texture_detail),
        json_escape(&record.settings.dlss_preset),
        json_escape(&record.settings.dlss_int8),
        record.settings.card_budget_mb,
        record.settings.stream_budget_mb,
        record.settings.kept_mips_mb,
        record.windows,
        record.median_used_mb,
        record.median_budget_mb,
        record.peak_used_mb,
        record.max_pressure_level,
        record.over_target_samples,
        record.total_samples,
    )
}

/// Parses a `vram-observed.json` record back safely; returns `None` on bad schema or corrupt text.
pub fn decode_record(text: &str) -> Option<VramObserved> {
    let schema = json_u64_field(text, "schema")? as u32;
    if schema != SCHEMA_VERSION {
        return None;
    }
    let settings = ObservedSettings {
        console: json_string_field(text, "console")?,
        resolution: json_string_field(text, "resolution")?,
        texture_detail: json_string_field(text, "textureDetail")?,
        dlss_preset: json_string_field(text, "dlssPreset")?,
        dlss_int8: json_string_field(text, "dlssInt8")?,
        card_budget_mb: json_u64_field(text, "cardBudgetMb")?,
        stream_budget_mb: json_u64_field(text, "streamBudgetMb")?,
        kept_mips_mb: json_u64_field(text, "keptMipsMb")?,
    };
    Some(VramObserved {
        schema,
        gpu: json_string_field(text, "gpu")?,
        driver_version: json_string_field(text, "driverVersion")?,
        settings,
        windows: json_u64_field(text, "windows")?,
        median_used_mb: u32::try_from(json_u64_field(text, "medianUsedMb")?).ok()?,
        median_budget_mb: u32::try_from(json_u64_field(text, "medianBudgetMb")?).ok()?,
        peak_used_mb: u32::try_from(json_u64_field(text, "peakUsedMb")?).ok()?,
        max_pressure_level: u32::try_from(json_u64_field(text, "maxPressureLevel")?).ok()?,
        over_target_samples: json_u64_field(text, "overTargetSamples")?,
        total_samples: json_u64_field(text, "totalSamples")?,
    })
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() => return Ok(()),
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let (tmp, file) = loop {
        let seq = SEQUENCE.fetch_add(1, Relaxed);
        let tmp = path.with_extension(format!("{}-{seq}.tmp", std::process::id()));
        match fs::File::create_new(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let result = (|| {
        let mut file = file;
        file.write_all(bytes)?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

/// Atomically persists `record` to `path` (skips symlinks/directories safely).
pub fn save_record(path: &Path, record: &VramObserved) -> io::Result<()> {
    atomic_write_file(path, encode_record(record).as_bytes())
}

/// Reads and validates a previously persisted `vram-observed.json`.
pub fn load_record(path: &Path) -> Option<VramObserved> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let text = fs::read_to_string(path).ok()?;
    decode_record(&text)
}

fn gpu_cap_path(cache_dir: &Path, gpu_name: &str) -> PathBuf {
    let mut slug = String::with_capacity(gpu_name.len().min(48));
    for ch in gpu_name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
        if slug.len() >= 48 {
            break;
        }
    }
    let slug = slug.trim_matches('-');
    let name = if slug.is_empty() { "unknown-gpu" } else { slug };
    cache_dir.join(format!("vram-observed-{name}.json"))
}

/// Reads the persisted per-GPU observed VRAM cap (in MiB) if the saved record
/// matches `gpu_name` and carries a sane non-zero budget.
pub fn load_observed_cap_mb(cache_dir: &Path, gpu_name: &str) -> Option<u32> {
    let record = load_record(&gpu_cap_path(cache_dir, gpu_name))?;
    (record.gpu == gpu_name && record.median_budget_mb >= 1024).then_some(record.median_budget_mb)
}

/// Persists a per-GPU observed VRAM record under `cache_dir` atomically.
pub fn save_observed_cap(cache_dir: &Path, record: &VramObserved) -> io::Result<PathBuf> {
    let path = gpu_cap_path(cache_dir, &record.gpu);
    save_record(&path, record)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("larp-cardmem-obs-{tag}-{}-{nanos}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn world_windows_keep_peaks_and_reset_on_a_live_change() {
        let mut s = Session::default();
        let mut w = Window::default();
        let f = Figures {
            system: 7200 << 20,
            budget: 6800 << 20,
            used: 3400 << 20,
        };
        w.sample_figures(f, 3);
        assert_eq!(w, Window::EMPTY);
        w.sample_figures(Figures { used: 6900 << 20, ..f }, 2);
        w.sample_figures(Figures { used: 5100 << 20, ..f }, 0);

        let settings = ObservedSettings::default();
        for _ in 0..2 {
            assert!(s.record(w, settings.clone(), "RTX 3080 Ti", "595.71").is_none());
        }
        let r = s.record(w, settings.clone(), "RTX 3080 Ti", "595.71").unwrap();
        assert_eq!(r.median_used_mb, 5100);
        assert_eq!(r.median_budget_mb, 7200);
        assert_eq!(r.peak_used_mb, 6900);
        assert_eq!(r.max_pressure_level, 2);
        assert_eq!(r.over_target_samples, 3);
        assert_eq!(r.total_samples, 6);
        assert!(
            s.record(
                w,
                ObservedSettings { texture_detail: "full".into(), ..settings },
                "RTX 3080 Ti",
                "595.71",
            )
            .is_none()
        );
    }

    #[test]
    fn observed_record_round_trips_per_gpu_cap_safely() {
        let dir = temp_dir("roundtrip");
        let rec = VramObserved {
            schema: SCHEMA_VERSION,
            gpu: "NVIDIA GeForce RTX 3080 Ti".into(),
            driver_version: "595.71".into(),
            settings: ObservedSettings::from_choices("series-x", "2560x1440", |k| format!("val-{k}")),
            windows: 4,
            median_used_mb: 8120,
            median_budget_mb: 11264,
            peak_used_mb: 9300,
            max_pressure_level: 1,
            over_target_samples: 0,
            total_samples: 120,
        };
        let path = save_observed_cap(&dir, &rec).unwrap();
        let loaded = load_record(&path).expect("valid record");
        assert_eq!(loaded, rec);
        assert_eq!(load_observed_cap_mb(&dir, "NVIDIA GeForce RTX 3080 Ti"), Some(11264));
        assert_eq!(load_observed_cap_mb(&dir, "AMD Radeon RX 6700 XT"), None);

        // Corrupt JSON and wrong schema fail closed.
        fs::write(&path, "{broken").unwrap();
        assert!(load_record(&path).is_none());
        let mut wrong_schema = encode_record(&rec);
        wrong_schema = wrong_schema.replace("\"schema\":1", "\"schema\":99");
        fs::write(&path, wrong_schema).unwrap();
        assert_eq!(load_observed_cap_mb(&dir, "NVIDIA GeForce RTX 3080 Ti"), None);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn header_vram_distinguishes_tones_and_target_vs_budget() {
        let gib = 1u64 << 30;
        let normal = HeaderVram::from_figures(6 * gib, 12 * gib, 11 * gib, true);
        assert_eq!(normal.tone(), VramTone::Normal);
        assert_eq!(normal.readout(), "6.0 / 11.0 GiB target");
        assert!(normal.target_fraction().unwrap() < 1.0);

        let tight = HeaderVram::from_figures((10.0 * gib as f64) as u64, 12 * gib, 11 * gib, true);
        assert_eq!(tight.tone(), VramTone::Tight);

        let over = HeaderVram::from_figures(12 * gib, 12 * gib, 11 * gib, true);
        assert_eq!(over.tone(), VramTone::OverBudget);

        let sys_only = HeaderVram::from_figures(8 * gib, 16 * gib, 0, false);
        assert_eq!(sys_only.suffix(), " / 16.0 GiB budget");
        assert_eq!(sys_only.tone(), VramTone::Normal);

        let empty = HeaderVram::default();
        assert_eq!(empty.fill_fraction(), 0.0);
        assert_eq!(empty.suffix(), " GiB");
        assert_eq!(empty.tone(), VramTone::Normal);
    }
}
