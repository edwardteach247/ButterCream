//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use larp_pipeline::cert::{Armed, Cert, CertError, CertLookup, FLAG_QUAD_MASK};
use larp_pipeline::{Cache, CacheKey};
use larp_shader::emit::{
    DirectBindingManifest, DirectConstant, HostShader, StaticSampler, StoreKind, StoreProvenance,
    UserData,
};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

/// On-disk encoding version of [`HostShader`] (`encode` / `decode` below).
/// Bump whenever the encoded layout changes instead of hashing `shader_cache.rs`
/// source text (which would unnecessarily invalidate the entire shader cache on
/// unrelated edits to lookup logic or comments).
pub(crate) const FORMAT_VERSION: u32 = 6;
/// Converter version for [`CacheKey`] (v1 lacked wave32 host separation; v3 covers
/// the coordinated Wave 11D+11D+ translator changes and `LRPCHK1\0` async framing).
const CACHE_VERSION: u32 = 3;
/// Separate cache key version for `LARP_CACHE_KEY_RV` neutral entries (`Mangrove` `11d`).
const VERSION_RV: u32 = 5;

/// Root-view switches omitted from the `LARP_CACHE_KEY_RV` neutral key (`11d`).
/// Note: `LARP_DIRECT_SM66_BINDLESS`, `LARP_USER_DATA_DENSE`, and `LARP_UNIFIED_ABI_PLANNER`
/// are already registered in `larp_shader::SWITCHES` (hashed when set/non-empty, omitted when
/// unset/empty). Do NOT add `LARP_DIRECT_SM66_BINDLESS` or `LARP_USER_DATA_DENSE` here: both
/// alter DXIL even for shaders with zero direct-view candidates (`lower.rs:13194`, `21671+`).
const RV_SWITCHES: [&str; 5] = [
    "LARP_ROOT_VIEWS",
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_BUFFERS",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS_SRV",
];
const RV_TAG: &[u8] = b"COMPILE-SPEED-1 rv-neutral key v1";

#[cfg(test)]
mod fn2_switch_tests {
    use super::{RV_SWITCHES, hash_active_switches_from};

    const FN2_SWITCHES: [&str; 3] = [
        "LARP_DIRECT_SM66_BINDLESS",
        "LARP_USER_DATA_DENSE",
        "LARP_UNIFIED_ABI_PLANNER",
    ];

    #[test]
    fn fn2_abi_switches_are_keyed_and_never_omitted_from_rv_neutral_key() {
        let digest = |omit_rv: bool, vars: &[(&str, &str)]| {
            let mut h = blake3::Hasher::new();
            hash_active_switches_from(&mut h, larp_shader::SWITCHES, omit_rv, |name| {
                vars.iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| std::ffi::OsString::from(v))
            });
            *h.finalize().as_bytes()
        };

        for &sw in &FN2_SWITCHES {
            assert!(
                larp_shader::SWITCHES.contains(&sw),
                "{sw} must stay registered in larp_shader::SWITCHES"
            );
            assert!(
                !RV_SWITCHES.contains(&sw),
                "{sw} must not be omitted from LARP_CACHE_KEY_RV neutral keys"
            );
        }

        for omit_rv in [false, true] {
            let base = digest(omit_rv, &[]);
            assert_eq!(
                base,
                digest(
                    omit_rv,
                    &[
                        ("LARP_DIRECT_SM66_BINDLESS", ""),
                        ("LARP_USER_DATA_DENSE", ""),
                        ("LARP_UNIFIED_ABI_PLANNER", ""),
                    ],
                )
            );
            let d_sm66 = digest(omit_rv, &[("LARP_DIRECT_SM66_BINDLESS", "1")]);
            let d_dense = digest(omit_rv, &[("LARP_USER_DATA_DENSE", "1")]);
            let d_abi = digest(omit_rv, &[("LARP_UNIFIED_ABI_PLANNER", "1")]);
            assert_ne!(base, d_sm66);
            assert_ne!(base, d_dense);
            assert_ne!(base, d_abi);
            assert_ne!(d_sm66, d_dense);
            assert_ne!(d_sm66, d_abi);
            assert_ne!(d_dense, d_abi);
        }
    }
}

/// `LARP_CACHE_KEY_RV` mode (`0`/`off`, `1`/`on`, `check`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RvKey {
    Off,
    On,
    Check,
}

fn parse_rv_key(v: Option<&str>) -> Option<RvKey> {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => Some(RvKey::Off),
        Some("1" | "on" | "true" | "yes") => Some(RvKey::On),
        Some("check") => Some(RvKey::Check),
        Some(_) => None,
    }
}

pub(crate) fn rv_key() -> RvKey {
    static MODE: OnceLock<RvKey> = OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var("LARP_CACHE_KEY_RV").ok();
        let mode = parse_rv_key(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(
                value = value.as_deref().unwrap_or(""),
                "LARP_CACHE_KEY_RV: unrecognized value (expected 0, 1, check); off"
            );
            RvKey::Off
        });
        if mode != RvKey::Off {
            tracing::info!(
                ?mode,
                switches = ?RV_SWITCHES,
                "shader cache (LARP_CACHE_KEY_RV): neutral key active for root-view-free shaders"
            );
        }
        mode
    })
}

static RV_HITS: AtomicU64 = AtomicU64::new(0);
static RV_KEPT: AtomicU64 = AtomicU64::new(0);
static RV_NOT_FREE: AtomicU64 = AtomicU64::new(0);
static RV_CHECKED: AtomicU64 = AtomicU64::new(0);
static RV_DIFFERED: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn rv_report() -> Option<String> {
    let mode = rv_key();
    if mode == RvKey::Off {
        return None;
    }
    let mut out = format!(
        "mode={mode:?} neutral_hits={} neutral_kept={} not_free={}",
        RV_HITS.load(Ordering::Relaxed),
        RV_KEPT.load(Ordering::Relaxed),
        RV_NOT_FREE.load(Ordering::Relaxed),
    );
    if mode == RvKey::Check {
        out += &format!(
            " checked={} differed={}",
            RV_CHECKED.load(Ordering::Relaxed),
            RV_DIFFERED.load(Ordering::Relaxed),
        );
    }
    Some(out)
}

static CACHE: OnceLock<Cache> = OnceLock::new();
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();
static CERT: OnceLock<Option<Armed>> = OnceLock::new();
static CERT_REKEYS: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static LEGACY_CORNER_HITS: AtomicU64 = AtomicU64::new(0);
static LEGACY_CORNER_MISSES: AtomicU64 = AtomicU64::new(0);
static LEGACY_EXPANDED_HITS: AtomicU64 = AtomicU64::new(0);
static LEGACY_EXPANDED_MISSES: AtomicU64 = AtomicU64::new(0);
static WARM_CACHE_MANIFESTS_RESTORED: AtomicU64 = AtomicU64::new(0);
static DISK_PAUSED: AtomicBool = AtomicBool::new(false);
static DISK_CHECK_COUNT: AtomicU64 = AtomicU64::new(0);
static ANY_REPLACING: AtomicBool = AtomicBool::new(false);
static REPLACING: OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> = OnceLock::new();

fn is_replacing(path: &Path) -> bool {
    ANY_REPLACING.load(Ordering::Acquire)
        && REPLACING
            .get()
            .is_some_and(|set| set.lock().unwrap_or_else(|e| e.into_inner()).contains(path))
}

fn clear_unusable_disk_entry(path: &Path) {
    if !path.exists() {
        return;
    }
    if std::fs::remove_file(path).is_ok() || !path.exists() {
        return;
    }
    ANY_REPLACING.store(true, Ordering::Release);
    REPLACING
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(path.to_path_buf());
}

fn verified_disk_path(path: PathBuf) -> Option<PathBuf> {
    (path.is_file() && !is_replacing(&path)).then_some(path)
}

const CERT_FILE: &str = "translations.viccert";
const EPOCH_MANIFEST_FILE: &str = "shader-epochs.txt";
const QUAD_MASK_ID: &str = "shader-quad-mask.dxil";
const STORE_PROVENANCE_MAGIC: &[u8; 4] = b"STP1";

// ---- Format-1 / Format-2 per-profile shader epoch manifest (`47-clancy-larp 4f6a6a0`, W12C-8) ----
//
// Format 1: `<16hex> [<common_epoch>]` (no per-profile epochs).
// Format 2: `<16hex> [<common_epoch>] [<profile>=<epoch> ...]` (e.g. `nvidia=14 amd-rdna2=12`),
// backwards-compatible with format 1 so vendor-specific shader fixes never bust other vendors'
// shader caches. When no matching epoch manifest is armed on disk, all existing `CacheKey`
// hashes stay 100% identical (0% rebuilds on existing caches).

#[allow(dead_code)]
pub(crate) const EPOCH_MANIFEST_FORMAT: u32 = 2;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpochProfile {
    pub(crate) name: String,
    pub(crate) signature: String,
    pub(crate) settings: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EpochManifest {
    pub(crate) sources: String,
    pub(crate) baseline: String,
    pub(crate) epoch: u32,
    pub(crate) profiles: Vec<EpochProfile>,
    pub(crate) programs: Vec<(u64, u32)>,
    pub(crate) by_profile: BTreeMap<u64, Vec<(String, u32)>>,
}

impl EpochManifest {
    /// Parses a format-1 or format-2 epoch manifest. Any damaged line, unsorted
    /// program hash, or unsupported format returns the empty default (which
    /// verifies nothing and falls back to full source-hash keying).
    pub(crate) fn parse(text: &str) -> Self {
        Self::read(text).unwrap_or_default()
    }

    fn read(text: &str) -> Option<Self> {
        let mut m = Self::default();
        let mut format = None;
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let mut words = line.split_whitespace();
            match words.next()? {
                "format" => {
                    let f = words.next()?.parse::<u32>().ok()?;
                    if words.next().is_some() {
                        return None;
                    }
                    format = Some(f);
                }
                "sources" => {
                    m.sources = words.next()?.to_owned();
                    if words.next().is_some() {
                        return None;
                    }
                }
                "baseline" => {
                    m.baseline = words.next()?.to_owned();
                    if words.next().is_some() {
                        return None;
                    }
                }
                "epoch" => {
                    m.epoch = words.next()?.parse().ok()?;
                    if words.next().is_some() {
                        return None;
                    }
                }
                "profile" => {
                    let name = words.next()?.to_owned();
                    let signature = words.next()?.to_owned();
                    let settings = words.collect::<Vec<_>>().join(" ");
                    m.profiles.push(EpochProfile { name, signature, settings });
                }
                "programs" => {
                    let n: usize = words.next()?.parse().ok()?;
                    if words.next().is_some() {
                        return None;
                    }
                    m.programs.reserve(n.min(1 << 20));
                }
                hash => {
                    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return None;
                    }
                    let program = u64::from_str_radix(hash, 16).ok()?;
                    let mut common = 0u32;
                    let mut overrides: Vec<(String, u32)> = Vec::new();
                    let mut seen_override = false;
                    for token in words {
                        if let Some((prof, ep)) = token.split_once('=') {
                            if prof.is_empty() {
                                return None;
                            }
                            let ep = ep.parse::<u32>().ok()?;
                            if overrides.iter().any(|(n, _)| n == prof) {
                                return None;
                            }
                            overrides.push((prof.to_owned(), ep));
                            seen_override = true;
                        } else if !seen_override && common == 0 {
                            common = token.parse::<u32>().ok()?;
                            seen_override = true;
                        } else {
                            return None;
                        }
                    }
                    if !overrides.is_empty() {
                        if format != Some(2) {
                            return None;
                        }
                        m.by_profile.insert(program, overrides);
                    }
                    m.programs.push((program, common));
                }
            }
        }
        if !matches!(format, Some(1 | 2)) {
            return None;
        }
        if !m.programs.windows(2).all(|w| w[0].0 < w[1].0) {
            return None;
        }
        Some(m)
    }

    #[allow(dead_code)]
    pub(crate) fn render(&self) -> String {
        let mut out = String::from(
            "# Shader cache per-profile translation epoch manifest (format 2, format-1 compatible).\n",
        );
        let _ = writeln!(out, "format {EPOCH_MANIFEST_FORMAT}");
        let _ = writeln!(out, "sources {}", self.sources);
        let _ = writeln!(out, "baseline {}", self.baseline);
        let _ = writeln!(out, "epoch {}", self.epoch);
        for p in &self.profiles {
            let _ = writeln!(out, "profile {} {} {}", p.name, p.signature, p.settings);
        }
        let _ = writeln!(out, "programs {}", self.programs.len());
        for &(program, epoch) in &self.programs {
            let _ = write!(out, "{program:016x}");
            if epoch != 0 {
                let _ = write!(out, " {epoch}");
            }
            for (name, e) in self.by_profile.get(&program).into_iter().flatten() {
                let _ = write!(out, " {name}={e}");
            }
            out.push('\n');
        }
        out
    }

    /// Common epoch of `program`, if listed.
    pub(crate) fn epoch_of(&self, program: u64) -> Option<u32> {
        let i = self.programs.binary_search_by_key(&program, |&(p, _)| p).ok()?;
        Some(self.programs[i].1)
    }

    /// Epoch of `program` for `profile`: its profile-specific epoch when listed,
    /// else its common epoch; `None` if the manifest does not list `program`.
    pub(crate) fn epoch_for(&self, program: u64, profile: &str) -> Option<u32> {
        let common = self.epoch_of(program)?;
        let own = self
            .by_profile
            .get(&program)
            .and_then(|o| o.iter().find(|(n, _)| n == profile));
        Some(own.map_or(common, |&(_, e)| e))
    }

    /// Programs changed at each epoch > 0, optionally scoped to `profile`.
    #[allow(dead_code)]
    pub(crate) fn changed_for(&self, profile: Option<&str>) -> Vec<(u32, usize)> {
        let mut by_epoch = BTreeMap::new();
        for &(program, common) in &self.programs {
            let mut epochs: Vec<u32> = match profile {
                Some(name) => vec![self.epoch_for(program, name).unwrap_or(common)],
                None => std::iter::once(common)
                    .chain(self.by_profile.get(&program).into_iter().flatten().map(|&(_, e)| e))
                    .collect(),
            };
            epochs.sort_unstable();
            epochs.dedup();
            for epoch in epochs.into_iter().filter(|&e| e > 0) {
                *by_epoch.entry(epoch).or_insert(0) += 1;
            }
        }
        by_epoch.into_iter().collect()
    }

    pub(crate) fn holds_for(&self, sources: &str, signature: &str) -> bool {
        !self.sources.is_empty()
            && !self.baseline.is_empty()
            && self.sources == sources
            && self.profiles.iter().any(|p| p.signature == signature)
    }
}

fn epoch_sources_digest() -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-shader-epoch-sources-v2\0");
    hash.update(&(larp_shader::SOURCES.len() as u64).to_le_bytes());
    hash.update(larp_shader::SOURCES.as_bytes());
    hash.finalize().to_hex()[..32].to_owned()
}

fn epoch_host_signature() -> String {
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-shader-epoch-host\0");
    hash.update(host_profile_digest());
    hash.finalize().to_hex()[..32].to_owned()
}

fn epoch_program_hash(container: &[u8]) -> u64 {
    let h = blake3::hash(container);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

fn epoch_base_for(m: &EpochManifest, sources: &str, signature: &str) -> Option<[u8; 32]> {
    if !m.holds_for(sources, signature) {
        return None;
    }
    let mut hash = blake3::Hasher::new();
    hash.update(b"larp-shader-epoch-base\0");
    hash.update(&FORMAT_VERSION.to_le_bytes());
    hash.update(m.baseline.as_bytes());
    hash.update(b"\0");
    hash.update(signature.as_bytes());
    Some(*hash.finalize().as_bytes())
}

fn epoch_key_for(base: &[u8; 32], epoch: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(base);
    hash.update(&epoch.to_le_bytes());
    *hash.finalize().as_bytes()
}

struct ArmedEpochManifest {
    manifest: EpochManifest,
    base: [u8; 32],
    profile: String,
}

static EPOCH_MANIFEST: OnceLock<Option<ArmedEpochManifest>> = OnceLock::new();

fn arm_epoch_manifest(path: &Path, sources: &str, signature: &str) -> Option<ArmedEpochManifest> {
    let text = std::fs::read_to_string(path).ok()?;
    let manifest = EpochManifest::parse(&text);
    let base = epoch_base_for(&manifest, sources, signature)?;
    let profile = manifest.profiles.iter().find(|p| p.signature == signature)?.name.clone();
    tracing::info!(
        path = %path.display(),
        epoch = manifest.epoch,
        profile = %profile,
        programs = manifest.programs.len(),
        "shader cache: per-profile epoch manifest armed"
    );
    Some(ArmedEpochManifest { manifest, base, profile })
}

fn armed_epoch_manifest() -> Option<&'static ArmedEpochManifest> {
    EPOCH_MANIFEST
        .get_or_init(|| {
            let sources = epoch_sources_digest();
            let signature = epoch_host_signature();
            if let Some(explicit) = std::env::var_os("LARP_SHADER_EPOCH_MANIFEST").map(PathBuf::from)
                && explicit.is_file()
            {
                return arm_epoch_manifest(&explicit, &sources, &signature);
            }
            let beside_exe = std::env::current_exe().ok()?.parent()?.join(EPOCH_MANIFEST_FILE);
            let in_cache = CACHE_DIR.get().map(|d| d.join(EPOCH_MANIFEST_FILE));
            let path = std::iter::once(beside_exe).chain(in_cache).find(|p| p.is_file())?;
            arm_epoch_manifest(&path, &sources, &signature)
        })
        .as_ref()
}

/// Returns the effective build digest for `container`: when a format-1/format-2
/// per-profile epoch manifest is armed and lists `container`, keys on that
/// host profile's epoch; otherwise returns [`build`] verbatim (0% impact on
/// all existing shader caches).
fn effective_build_for(container: &[u8]) -> Cow<'static, [u8; 32]> {
    if let Some(armed) = armed_epoch_manifest()
        && let Some(epoch) = armed.manifest.epoch_for(epoch_program_hash(container), &armed.profile)
    {
        return Cow::Owned(epoch_key_for(&armed.base, epoch));
    }
    Cow::Borrowed(build())
}

/// Opt-in `LARP_STORE_PROVENANCE=1` (`57-larp-more-better`, W9D+-5): records
/// static + DXIL-scanned UAV [`StoreProvenance`] alongside translated shaders.
pub(crate) fn store_provenance_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_STORE_PROVENANCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

/// Minimum free disk space reserved before shader-cache writes pause (`4 GiB` default,
/// `LARP_CACHE_MIN_FREE_MIB=0` disables; 512 MiB hysteresis before resuming).
const DEFAULT_MIN_FREE_MIB: u64 = 4096;
const HYSTERESIS_BYTES: u64 = 512 << 20;

fn min_free_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mib = std::env::var("LARP_CACHE_MIN_FREE_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_MIN_FREE_MIB);
        mib.saturating_mul(1 << 20)
    })
}

fn free_disk_bytes(dir: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut avail = 0u64;
    // SAFETY: valid NUL-terminated UTF-16 directory path and writable out-pointer.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(avail)
}

fn update_disk_pause(paused: bool, avail: u64, floor: u64) -> bool {
    if floor == 0 {
        return false;
    }
    if paused {
        avail < floor.saturating_add(HYSTERESIS_BYTES)
    } else {
        avail < floor
    }
}

fn disk_space_allows_write() -> bool {
    let floor = min_free_bytes();
    if floor == 0 {
        return true;
    }
    let Some(dir) = CACHE_DIR.get() else {
        return true;
    };
    let n = DISK_CHECK_COUNT.fetch_add(1, Ordering::Relaxed);
    let was_paused = DISK_PAUSED.load(Ordering::Relaxed);
    // Re-check every 32 writes when healthy, or at most every 5 s while paused.
    static LAST_CHECK: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    if !was_paused && n % 32 != 0 {
        return true;
    }
    let now = Instant::now();
    {
        let mut last = LAST_CHECK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < Duration::from_secs(if was_paused { 5 } else { 1 })
        {
            return !was_paused;
        }
        *last = Some(now);
    }
    let Some(avail) = free_disk_bytes(dir) else {
        return !was_paused;
    };
    let now_paused = update_disk_pause(was_paused, avail, floor);
    if now_paused != was_paused {
        DISK_PAUSED.store(now_paused, Ordering::Relaxed);
        if now_paused {
            tracing::warn!(
                free_mib = avail >> 20,
                reserve_mib = floor >> 20,
                dir = %dir.display(),
                "shader cache: free disk space below reserve; pausing cache writes until {} MiB free",
                (floor.saturating_add(HYSTERESIS_BYTES)) >> 20
            );
        } else {
            tracing::info!(
                free_mib = avail >> 20,
                "shader cache: free disk space recovered; resuming cache writes"
            );
        }
    }
    !now_paused
}

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    let _ = CACHE_DIR.set(dir.clone());
    match Cache::open(dir) {
        Ok(cache) => {
            let (core_sources, scoped_patches) = source_split_counts();
            tracing::info!(
                format_version = FORMAT_VERSION,
                core_sources,
                scoped_patches,
                "shader cache: opened"
            );
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Returns `(core_sources, scoped_patches)` from `larp-shader`'s split digest metadata.
pub(crate) fn source_split_counts() -> (usize, usize) {
    (
        larp_shader::CORE_SOURCE_FILES,
        larp_shader::PATCH_SCOPED_FILES.len(),
    )
}

/// Configured translated-shader cache folder, if any.
pub(crate) fn dir() -> Option<PathBuf> {
    CACHE_DIR.get().cloned()
}

/// Active content-addressed shader cache handle, if opened.
pub(crate) fn disk_cache() -> Option<&'static Cache> {
    CACHE.get()
}

/// Drains pending asynchronous shader-cache writes (bounded 2 s wait) for
/// process shutdown (`W11C-8b`).
pub(crate) fn flush() {
    if let Some(cache) = CACHE.get() {
        cache.flush();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// Number of warm disk cache decodes that restored a `Some(DirectBindingManifest)`
/// into `larp_shader::emit::set_last_direct_binding_manifest` (Stage 0 counter).
#[allow(dead_code)]
pub(crate) fn warm_cache_manifests_restored() -> u64 {
    WARM_CACHE_MANIFESTS_RESTORED.load(Ordering::Relaxed)
}

/// Legacy `MeshCorner` disk-cache `(hits, misses)` since start.
pub(crate) fn legacy_corner_counts() -> (u64, u64) {
    (
        LEGACY_CORNER_HITS.load(Ordering::Relaxed),
        LEGACY_CORNER_MISSES.load(Ordering::Relaxed),
    )
}

/// Legacy Tier-B `ExpandedMeshArtifact` disk-cache `(hits, misses)` since start.
pub(crate) fn legacy_expanded_counts() -> (u64, u64) {
    (
        LEGACY_EXPANDED_HITS.load(Ordering::Relaxed),
        LEGACY_EXPANDED_MISSES.load(Ordering::Relaxed),
    )
}

/// Logs legacy mesh disk-cache totals when any legacy mesh lookup occurred.
pub(crate) fn log_legacy_cache_stats() {
    let (ch, cm) = legacy_corner_counts();
    let (eh, em) = legacy_expanded_counts();
    if ch + cm + eh + em > 0 {
        tracing::info!(
            corner_hits = ch,
            corner_misses = cm,
            expanded_hits = eh,
            expanded_misses = em,
            "shader cache: legacy mesh disk-cache stats"
        );
    }
}

fn note_legacy_corner_hit() {
    let n = LEGACY_CORNER_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::info!("shader cache: first legacy MeshCorner disk-cache hit");
    }
}

fn note_legacy_corner_miss() {
    let n = LEGACY_CORNER_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::info!("shader cache: first legacy MeshCorner disk-cache miss");
    }
}

fn note_legacy_expanded_hit() {
    let n = LEGACY_EXPANDED_HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::info!("shader cache: first legacy ExpandedMesh disk-cache hit");
    }
}

fn note_legacy_expanded_miss() {
    let n = LEGACY_EXPANDED_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::info!("shader cache: first legacy ExpandedMesh disk-cache miss");
    }
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit, the view heap's null slot and the
/// end of the title's slots there, the clean-up passes, and every
/// `LARP_` switch a translation reads, `larp_shader::SWITCHES`).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| build_hash_of(false))
}

/// Public accessor for the active translator build digest (for `VICCERT1` certification).
#[allow(dead_code)]
pub(crate) fn build_digest() -> &'static [u8; 32] {
    build()
}

/// Host-dependent translation settings digest paired with [`build_digest`] when
/// arming a `VICCERT1` translation certificate ([`apply_cert_if_present`]).
pub(crate) fn host_profile_digest() -> &'static [u8; 32] {
    static PROFILE: OnceLock<[u8; 32]> = OnceLock::new();
    PROFILE.get_or_init(|| host_profile_hash(false))
}

fn rv_neutral_build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| build_hash_of(true))
}

/// Hashes only switches from `switches` that are set and non-empty in `vars`
/// (excluding `LARP_HOST_NATIVE16` and, when `omit_rv_switches`, `RV_SWITCHES`).
/// Keeping unset/empty switches out of the digest lets new default-OFF switches
/// be registered in `larp_shader::SWITCHES` without invalidating existing caches.
fn hash_active_switches_from(
    hash: &mut blake3::Hasher,
    switches: &[&str],
    omit_rv_switches: bool,
    mut lookup: impl FnMut(&str) -> Option<std::ffi::OsString>,
) {
    let mut active: Vec<(&str, std::ffi::OsString)> = switches
        .iter()
        .copied()
        .filter(|&name| {
            name != "LARP_HOST_NATIVE16" && !(omit_rv_switches && RV_SWITCHES.contains(&name))
        })
        .filter_map(|name| lookup(name).filter(|v| !v.is_empty()).map(|v| (name, v)))
        .collect();
    active.sort_by(|a, b| a.0.cmp(b.0));
    hash.update(b"active_switches_v1\0");
    hash.update(&(active.len() as u64).to_le_bytes());
    for (name, value) in active {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        let bytes = value.as_encoded_bytes();
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

pub(crate) fn hash_active_switches(hash: &mut blake3::Hasher, omit_rv_switches: bool) {
    hash_active_switches_from(hash, larp_shader::SWITCHES, omit_rv_switches, |name| {
        std::env::var_os(name)
    });
}

pub(crate) fn host_profile_hash(omit_rv_switches: bool) -> [u8; 32] {
    // Latch HDR join settings before capturing host-dependent translation keys.
    let _ = crate::hdr::hdr_enabled();
    let limit = larp_shader::emit::loop_limit();
    if !omit_rv_switches && limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
        tracing::info!(
            limit,
            "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
        );
    }
    let mut hash = blake3::Hasher::new();
    hash.update(&limit.to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::indirection_table_enabled())]);
    hash.update(&larp_shader::emit::target_shader_model().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&larp_shader::emit::host_float_bits().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&[u8::from(larp_shader::emit::host_amd())]);
    hash.update(&[u8::from(larp_shader::emit::host_rdna2())]);
    if larp_shader::emit::sites::host_no_rt() {
        hash.update(b"sites_host_no_rt");
    }
    if larp_shader::emit::host_amd() || larp_shader::emit::amd::on() {
        hash.update(b"amd_policy=");
        hash.update(&[larp_shader::emit::amd::host() as u8]);
        hash.update(larp_shader::emit::amd::source().as_bytes());
    }
    hash.update(&[u8::from(larp_shader::emit::host_native_16bit())]);
    if larp_shader::emit::native_f16() {
        hash.update(b"native_f16");
    }
    hash.update(&[u8::from(larp_shader::emit::dxc_opt_active())]);
    if larp_shader::emit::dxc_opt_active()
        && let Some(fp) = larp_shader::emit::dxc_opt_fingerprint()
    {
        hash.update(b"dxc_opt_fp=");
        hash.update(&fp);
    }
    hash.update(&[
        u8::from(larp_shader::emit::hpairs::level() == larp_shader::emit::hpairs::Level::On),
        u8::from(larp_shader::emit::host_native_float()),
    ]);
    if let Some(key) = larp_shader::emit::structured_exits_key() {
        hash.update(b"structured_exits=");
        hash.update(key.as_bytes());
    }
    if larp_shader::emit::ps_keep_waterfall_enabled() {
        hash.update(b"ps_keep_waterfall");
    }
    if larp_shader::emit::scene_opt_enabled() {
        hash.update(b"scene_opt");
    }
    if larp_shader::emit::exchange_pair_enabled() {
        hash.update(b"exchange_pair");
    }
    if let Some(key) = larp_shader::emit::no_live_quads_key() {
        hash.update(b"no_live_quads=");
        hash.update(key.as_bytes());
    }
    if let Some(key) = larp_shader::emit::kills_go_on_key() {
        hash.update(b"kills_go_on=");
        hash.update(key.as_bytes());
    }
    let heap_nu = larp_shader::emit::heap_nonuniform_programs();
    hash.update(&(heap_nu.len() as u64).to_le_bytes());
    for h in heap_nu {
        hash.update(&h.to_le_bytes());
    }
    hash.update(&[
        u8::from(larp_shader::emit::heap_first_lane()),
        u8::from(larp_shader::emit::repeated_tests_enabled()),
        u8::from(larp_shader::emit::join_edges()),
        u8::from(larp_shader::emit::postfx_grid_enabled()),
        // `host_ultra_gi_reflections` only affects 2 temporal-resolve shaders and is already
        // scoped per-shader via `by_hash::rules_for` (tag 12) + `created::emit_rules_stamp`.
        // Keeping a constant `0u8` byte here preserves existing default caches with 0 bust.
        0u8,
    ]);
    hash_active_switches(&mut hash, omit_rv_switches);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    *hash.finalize().as_bytes()
}

fn build_hash_of(omit_rv_switches: bool) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    if omit_rv_switches {
        hash.update(RV_TAG);
    }
    hash.update(&(larp_shader::SOURCES.len() as u64).to_le_bytes());
    hash.update(larp_shader::SOURCES.as_bytes());
    hash.update(&FORMAT_VERSION.to_le_bytes());
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(&host_profile_hash(omit_rv_switches));
    *hash.finalize().as_bytes()
}

/// Arms a `VICCERT1` translation certificate at `cert_path` for `cache_dir`:
/// certified lookups for `(current_build, host_profile_digest)` reuse the older
/// build's verified disk record without retranslating (`57-larp-more-better`, W9D+-6).
#[allow(dead_code)]
pub fn apply_cert_if_present(
    cache_dir: &Path,
    cert_path: &Path,
    current_build: &[u8; 32],
    host_profile_digest: &[u8; 32],
) -> usize {
    let armed = CERT.get_or_init(|| arm_cert(cache_dir, cert_path, current_build, host_profile_digest));
    armed.as_ref().map_or(0, Armed::len)
}

fn arm_cert(
    cache_dir: &Path,
    cert_path: &Path,
    current_build: &[u8; 32],
    host_profile_digest: &[u8; 32],
) -> Option<Armed> {
    if !cache_dir.is_dir() {
        return None;
    }
    let cert = match Cert::read(cert_path) {
        Ok(cert) => cert,
        Err(CertError::Io(_)) => return None,
        Err(e) => {
            tracing::warn!(path = %cert_path.display(), error = %e, "shader cache: VICCERT1 certificate refused");
            return None;
        }
    };
    let armed = cert.arm(current_build, host_profile_digest);
    match &armed {
        Some(a) => tracing::info!(
            path = %cert_path.display(),
            entries = a.len(),
            "shader cache: VICCERT1 translation certificate armed"
        ),
        None => tracing::debug!(
            path = %cert_path.display(),
            "shader cache: VICCERT1 certificate is for another build or host profile"
        ),
    }
    armed
}

fn armed_cert() -> Option<&'static Armed> {
    CERT.get_or_init(|| {
        let cache_dir = CACHE_DIR.get()?;
        if let Some(explicit) = std::env::var_os("LARP_SHADER_CERT").map(PathBuf::from)
            && explicit.is_file()
        {
            return arm_cert(cache_dir, &explicit, build(), host_profile_digest());
        }
        let beside_exe = std::env::current_exe().ok()?.parent()?.join(CERT_FILE);
        let path = [beside_exe, cache_dir.join(CERT_FILE)]
            .into_iter()
            .find(|p| p.is_file())?;
        arm_cert(cache_dir, &path, build(), host_profile_digest())
    })
    .as_ref()
}

/// Attempts to satisfy a cache miss from an older build's entry certified by `armed`.
fn rekey_from_cert(
    cache: &Cache,
    armed: &Armed,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
) -> Option<(HostShader, Vec<u8>)> {
    if *build != armed.new_build {
        return None;
    }
    let quad_flag = if id == QUAD_MASK_ID { FLAG_QUAD_MASK } else { 0 };
    let lookup = CertLookup {
        container_blake3: *blake3::hash(container).as_bytes(),
        wave32: u8::from(wave32),
        flags: u8::from(diagnostics) | quad_flag,
        rules_new: *rules,
    };
    let entry = armed.find(&lookup)?;
    let flags = [u8::from(wave32), u8::from(diagnostics)];
    let old_key = CacheKey::from_parts(
        id,
        CACHE_VERSION,
        &[&armed.old_build[..], &flags[..], &entry.rules_old[..], container],
    );
    let old_path = cache.path_for(&old_key);
    let bytes = cache.read_verified(&old_path)?;
    if entry.certifies(&bytes)
        && let Some(shader) = decode(&bytes)
    {
        CERT_REKEYS.fetch_add(1, Ordering::Relaxed);
        Some((shader, bytes))
    } else {
        None
    }
}

fn dxil_slice_from_entry(bytes: &[u8]) -> Option<Vec<u8>> {
    let off = DXIL_OFFSET as usize;
    if bytes.len() < off || &bytes[0..4] != MAGIC {
        return None;
    }
    let len = u32::from_le_bytes(bytes[8..12].try_into().ok()?) as usize;
    if len == 0 || len > (64 << 20) {
        return None;
    }
    Some(bytes.get(off..off.checked_add(len)?)?.to_vec())
}

/// Direct shed-DXIL reload from an on-disk `VSH1` shader cache entry (`12-funk-larp e0e770e3`,
/// `W9C-7`): validates `VSH1` magic and reads ONLY the raw DXIL slice at [`DXIL_OFFSET`]
/// without decoding `HostShader` metadata (safely ignoring any trailing `LRPCHK1\0` frame),
/// falling back to [`Cache::read_verified`] if the entry is still pending or unreadable.
pub(crate) fn reload_dxil_at(path: &Path) -> Option<Vec<u8>> {
    if !is_replacing(path)
        && let Ok(mut file) = std::fs::File::open(path)
    {
        let mut header = [0u8; DXIL_OFFSET as usize];
        if file.read_exact(&mut header).is_ok() && &header[0..4] == MAGIC {
            let len = u32::from_le_bytes(header[8..12].try_into().ok()?) as usize;
            if len > 0 && len <= (64 << 20) {
                let mut dxil = vec![0u8; len];
                if file.seek(SeekFrom::Start(DXIL_OFFSET)).is_ok() && file.read_exact(&mut dxil).is_ok() {
                    return Some(dxil);
                }
            }
        }
    }
    let bytes = CACHE.get()?.read_verified(path)?;
    dxil_slice_from_entry(&bytes)
}

#[allow(dead_code)]
pub(crate) fn reload_dxil_from(cache: &Cache, key: &CacheKey) -> Option<Vec<u8>> {
    reload_dxil_at(&cache.path_for(key))
}

#[allow(dead_code)]
pub(crate) fn reload_dxil(key: &CacheKey) -> Option<Vec<u8>> {
    reload_dxil_from(CACHE.get()?, key)
}

/// Mixes `hdr_join::cache_tag(hash)` and active per-program `postfx::Strips` (plus
/// `emit/postfx.rs`'s scoped digest) into a per-program rules digest ONLY when active
/// for this container (zero cache impact for SDR runs and default non-stripped shaders).
fn mix_program_tags(
    rules: [u8; 32],
    container: &[u8],
    applied_strips: larp_shader::emit::Strips,
) -> [u8; 32] {
    let postfx_digest = larp_shader::scoped_digest("emit/postfx.rs").unwrap_or([0xff; 32]);
    mix_program_tags_with_postfx(rules, container, applied_strips, postfx_digest)
}

fn mix_program_tags_with_postfx(
    mut rules: [u8; 32],
    container: &[u8],
    applied_strips: larp_shader::emit::Strips,
    postfx_digest: [u8; 32],
) -> [u8; 32] {
    let b = blake3::hash(container);
    let hash = u64::from_be_bytes(b.as_bytes()[..8].try_into().unwrap_or([0; 8]));
    if let Some(tag) = larp_shader::emit::hdr_join::cache_tag(hash) {
        let mut h = blake3::Hasher::new();
        h.update(&rules);
        h.update(b"hdr_join_tag=");
        h.update(&tag.to_le_bytes());
        rules = *h.finalize().as_bytes();
    }
    let applied = larp_shader::emit::Strips {
        heat_haze: false,
        ..applied_strips
    };
    if applied.any() {
        let mut h = blake3::Hasher::new();
        h.update(&rules);
        h.update(b"postfx_strips=");
        h.update(&[
            u8::from(applied.vignette),
            u8::from(applied.gradient),
            u8::from(applied.dof),
            0,
        ]);
        h.update(b"postfx_digest=");
        h.update(&postfx_digest);
        rules = *h.finalize().as_bytes();
    }
    rules
}

fn asked_shader_strips() -> larp_shader::emit::Strips {
    let mut asked = crate::postfx::asked_strips();
    // `FN2-INP.3`: `heat_haze` toggles live via `apps/larp/src/effects.rs` (`+0xAA_1290`),
    // never keyed or stripped inside shader translations.
    asked.heat_haze = false;
    asked
}

/// Content-addressed translation inputs digest for a single shader container
/// (used by offline `pipeline::precompile` to detect rule/postfx/HDR-join changes).
pub(crate) fn program_inputs(container: &[u8]) -> [u8; 32] {
    program_inputs_with_hash(container, *blake3::hash(container).as_bytes())
}

/// Same as [`program_inputs`], reusing an already-computed BLAKE3 digest of `container`
/// so callers with indexed shader catalogs do not re-hash container bytes.
pub(crate) fn program_inputs_with_hash(container: &[u8], container_hash: [u8; 32]) -> [u8; 32] {
    let _ = crate::hdr::hdr_enabled();
    let asked = asked_shader_strips();
    let applied = if asked.any() {
        larp_shader::emit::postfx_strips_for(container, asked)
    } else {
        larp_shader::emit::Strips::default()
    };
    let rules = mix_program_tags(larp_shader::emit::rules_for(container), container, applied);
    let mut h = blake3::Hasher::new();
    h.update(b"larp-program-inputs-v1\0");
    h.update(&rules);
    h.update(&container_hash);
    *h.finalize().as_bytes()
}

/// Byte offset of raw DXIL bytes inside an encoded `VSH1` cache file:
/// `MAGIC` (4 B) + `stage` (`u32`, 4 B) + `dxil.len()` (`u32`, 4 B) = 12 B.
pub(crate) const DXIL_OFFSET: u64 = 12;

/// The translation of a console shader container, from the cache when
/// there is one.
#[allow(dead_code)]
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_cached(container).map(|(s, _)| s)
}

/// Like [`host_shader`], also returning the immutable on-disk cache path when
/// the translation is backed by `shader_cache` (for zero-I/O post-warmup RAM eviction).
pub(crate) fn host_shader_cached(container: &[u8]) -> Result<(HostShader, Option<PathBuf>), String> {
    host_shader_cached_opts(container, false, false)
}

fn shader_cache_id(with_lists: bool, force_space0: bool, console_layout: bool) -> &'static str {
    match (with_lists, force_space0, console_layout) {
        (false, false, false) => "shader.dxil",
        (false, true, false) => "shader-s0.dxil",
        (false, false, true) => "shader-console.dxil",
        (false, true, true) => "shader-console-s0.dxil",
        (true, false, false) => "shader-lists.dxil",
        (true, true, false) => "shader-lists-s0.dxil",
        (true, false, true) => "shader-lists-console.dxil",
        (true, true, true) => "shader-lists-console-s0.dxil",
    }
}

fn run_with_layout_opts<T>(
    force_space0: bool,
    console_layout: bool,
    f: impl FnOnce() -> T,
) -> T {
    let run = || {
        if force_space0 {
            larp_shader::emit::with_space0_samplers(f)
        } else {
            f()
        }
    };
    if console_layout {
        larp_shader::emit::with_console_layout(run)
    } else {
        run()
    }
}

/// Like [`host_shader_cached`], optionally forcing `space0` immediate samplers
/// and/or console user-data layout (`with_console_layout`) so pre-compiled
/// `shader-replace` DXIL files binding `s<n> space0` and console `b0`/`b1` slots
/// validate even under `LARP_USER_DATA_DENSE=1`.
pub(crate) fn host_shader_cached_opts(
    container: &[u8],
    force_space0: bool,
    console_layout: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    let id = shader_cache_id(false, force_space0, console_layout);
    let translate = |c: &[u8]| {
        run_with_layout_opts(force_space0, console_layout, || larp_shader::emit::translate(c))
            .map_err(|e| e.to_string())
    };
    translation(container, id, translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
#[allow(dead_code)]
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    host_shader_quad_masked_cached(container).map(|(s, _)| s)
}

/// Like [`host_shader_quad_masked`], also returning the immutable on-disk cache path.
pub(crate) fn host_shader_quad_masked_cached(container: &[u8]) -> Result<(HostShader, Option<PathBuf>), String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

/// Unpromoted (`with_lists`) translation for shader replacements or lean >64-dword fallback.
/// When `console_layout` is true, translates inside [`larp_shader::emit::with_console_layout`]
/// so pre-compiled `.dxil`/`.miss.dxil` replacements keep sparse console `b0`/`b1` slots under
/// `LARP_USER_DATA_DENSE=1`.
pub(crate) fn host_shader_with_lists_cached(
    container: &[u8],
    force_space0: bool,
    console_layout: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    let id = shader_cache_id(true, force_space0, console_layout);
    let translate = |c: &[u8]| {
        run_with_layout_opts(force_space0, console_layout, || {
            larp_shader::emit::translate_with_lists(c)
        })
        .map_err(|e| e.to_string())
    };
    translation(container, id, translate)
}

/// Unpromoted (`lean`) quad-mask pixel variant (`Whiskey` `host_shader_quad_unpromoted`),
/// used when promoted multi-stage root signatures exceed 64 DWORDs.
pub(crate) fn host_shader_quad_unpromoted_cached(
    container: &[u8],
) -> Result<(HostShader, Option<PathBuf>), String> {
    let translate =
        |c: &[u8]| larp_shader::emit::translate_quad_masked_with_lists(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask-lean.dxil", translate)
}

/// Unpacked (`hpairs::Level::Off`) translation for pipelines paired with replaced
/// stages or non-triangle topologies (`26-mandy`, W9D+-3).
pub(crate) fn host_shader_unpacked_cached(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    if force_space0 {
        let translate = |c: &[u8]| {
            larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate_unpacked(c))
                .map_err(|e| e.to_string())
        };
        translation(container, "shader-unpacked-s0.dxil", translate)
    } else {
        let translate = |c: &[u8]| larp_shader::emit::translate_unpacked(c).map_err(|e| e.to_string());
        translation(container, "shader-unpacked.dxil", translate)
    }
}

/// Unpacked (`hpairs::Level::Off`) quad-mask pixel variant.
pub(crate) fn host_shader_quad_masked_unpacked_cached(
    container: &[u8],
) -> Result<(HostShader, Option<PathBuf>), String> {
    let translate =
        |c: &[u8]| larp_shader::emit::translate_quad_masked_unpacked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask-unpacked.dxil", translate)
}

/// Unpacked + unpromoted (`with_lists`) translation when a pipeline needs both.
pub(crate) fn host_shader_with_lists_unpacked_cached(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    if force_space0 {
        let translate = |c: &[u8]| {
            larp_shader::emit::hpairs::with_level(larp_shader::emit::hpairs::Level::Off, || {
                larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate_with_lists(c))
            })
            .map_err(|e| e.to_string())
        };
        translation(container, "shader-lists-unpacked-s0.dxil", translate)
    } else {
        let translate = |c: &[u8]| {
            larp_shader::emit::hpairs::with_level(larp_shader::emit::hpairs::Level::Off, || {
                larp_shader::emit::translate_with_lists(c)
            })
            .map_err(|e| e.to_string())
        };
        translation(container, "shader-lists-unpacked.dxil", translate)
    }
}

/// Unpacked + unpromoted (`lean`) quad-mask pixel variant.
pub(crate) fn host_shader_quad_unpromoted_unpacked_cached(
    container: &[u8],
) -> Result<(HostShader, Option<PathBuf>), String> {
    let translate = |c: &[u8]| {
        larp_shader::emit::hpairs::with_level(larp_shader::emit::hpairs::Level::Off, || {
            larp_shader::emit::translate_quad_masked_with_lists(c)
        })
        .map_err(|e| e.to_string())
    };
    translation(container, "shader-quad-mask-lean-unpacked.dxil", translate)
}

/// Translates `container` alongside optional [`StoreProvenance`] (`LARP_STORE_PROVENANCE=1`,
/// `57-larp-more-better`, W9D+-5), caching the provenance trailer in `VSH1` entries.
pub(crate) fn host_shader_with_stores_cached(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<StoreProvenance>, Option<PathBuf>), String> {
    if !store_provenance_enabled() {
        let (shader, path) = host_shader_cached_opts(container, force_space0, false)?;
        return Ok((shader, None, path));
    }
    let _ = crate::hdr::hdr_enabled();
    let asked = asked_shader_strips();
    let applied_strips = if asked.any() {
        larp_shader::emit::postfx_strips_for(container, asked)
    } else {
        larp_shader::emit::Strips::default()
    };
    let id = if force_space0 { "shader-stores-s0.dxil" } else { "shader-stores.dxil" };
    let translate = |c: &[u8]| {
        let run = || {
            if force_space0 {
                larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate_with_stores(c))
            } else {
                larp_shader::emit::translate_with_stores(c)
            }
        };
        if applied_strips.any() {
            larp_shader::emit::with_postfx_strips(applied_strips, run)
        } else {
            run()
        }
        .map_err(|e| e.to_string())
    };
    let Some(cache) = CACHE.get() else {
        let (shader, stores) = translate(container)?;
        return Ok((shader, Some(stores), None));
    };
    let wave32 = larp_shader::emit::host_uses_wave32();
    let diagnostics = larp_shader::emit::differs_by_diagnostics(container);
    let rules = mix_program_tags(larp_shader::emit::rules_for(container), container, applied_strips);
    let flags = [u8::from(wave32), u8::from(diagnostics)];
    let eff_build = effective_build_for(container);
    let key = CacheKey::from_parts(id, CACHE_VERSION, &[&eff_build[..], &flags[..], &rules[..], container]);
    let path = cache.path_for(&key);
    let decode_required = |b: &[u8]| {
        let (shader, stores) = decode_with_stores(b)?;
        Some((shader, stores?))
    };
    if !disk_space_allows_write() {
        if let Some((shader, stores)) = cache.read_verified(&path).and_then(|b| decode_required(&b)) {
            HITS.fetch_add(1, Ordering::Relaxed);
            return Ok((shader, Some(stores), verified_disk_path(path)));
        }
        let (shader, stores) = translate(container)?;
        MISSES.fetch_add(1, Ordering::Relaxed);
        return Ok((shader, Some(stores), None));
    }
    let ((shader, stores), hit) = cache
        .get_or_insert_with(&key, decode_required, || {
            clear_unusable_disk_entry(&path);
            let (shader, stores) = translate(container).map_err(anyhow::Error::msg)?;
            let encoded = encode_with_stores(&shader, Some(&stores));
            Ok(((shader, stores), encoded))
        })
        .map_err(|e| e.to_string())?;
    if hit {
        HITS.fetch_add(1, Ordering::Relaxed);
        Ok((shader, Some(stores), verified_disk_path(path)))
    } else {
        MISSES.fetch_add(1, Ordering::Relaxed);
        Ok((shader, Some(stores), None))
    }
}

/// Mesh-linked pixel consumer variant (`37-legend fc9bb4c`, `W8D-5`): strips unused
/// generic pixel inputs so an oversized mesh producer fits under 32 KiB.
pub(crate) fn linked_pixel(container: &[u8], quad: bool) -> Result<HostShader, String> {
    let name = if quad { "mesh-pixel-quad.dxil" } else { "mesh-pixel.dxil" };
    translation(container, name, |c| {
        larp_shader::emit::mesh_link::pixel(c, quad).map_err(|e| e.to_string())
    })
    .map(|(s, _)| s)
}

fn mesh_rules(rules: &[u8; 32], pixel: Option<&[u8]>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(rules);
    hash.update(&[u8::from(pixel.is_some())]);
    if let Some(ps) = pixel {
        hash.update(ps);
    }
    *hash.finalize().as_bytes()
}

/// Mesh-linked producer variant (`37-legend fc9bb4c`, `W8D-5`): prunes unconsumed
/// vertex outputs against the exact linked pixel consumer (or depth-only when `None`).
pub(crate) fn linked_mesh(container: &[u8], pixel: Option<&[u8]>) -> Result<HostShader, String> {
    let translate =
        |c: &[u8]| larp_shader::emit::mesh_link::mesh(c, pixel).map_err(|e| e.to_string());
    let Some(cache) = CACHE.get() else {
        return translate(container);
    };
    let eff_build = effective_build_for(container);
    cached(
        cache,
        "mesh-linked.dxil",
        eff_build.as_ref(),
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::differs_by_diagnostics(container),
        &mesh_rules(&larp_shader::emit::rules_for(container), pixel),
        container,
        translate,
    )
    .map(|(s, _)| s)
}

/// Uncached translation of a console shader container with assumed root-constant
/// user-data dwords (`Whiskey` `LARP_SHADER_SPECIALIZE`), returning the host
/// shader, number of assumed reads folded, and branch-gating flag reports.
pub(crate) fn host_shader_assuming(
    container: &[u8],
    assumed: &[(u32, u32)],
) -> Result<(HostShader, u32, Vec<larp_shader::emit::FlagGate>), String> {
    let _ = larp_shader::emit::flag_gates_lowered();
    let (host, replaced) =
        larp_shader::emit::translate_assuming(container, assumed).map_err(|e| e.to_string())?;
    let gates = larp_shader::emit::flag_gates_lowered();
    Ok((host, replaced, gates))
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, Option<PathBuf>), String> {
    // Ensure HDR join settings are latched before reading rules or translating.
    let _ = crate::hdr::hdr_enabled();
    let asked = asked_shader_strips();
    let applied_strips = if asked.any() {
        larp_shader::emit::postfx_strips_for(container, asked)
    } else {
        larp_shader::emit::Strips::default()
    };
    let run_translate = |c: &[u8]| {
        if applied_strips.any() {
            larp_shader::emit::with_postfx_strips(applied_strips, || translate(c))
        } else {
            translate(c)
        }
    };
    let Some(cache) = CACHE.get() else {
        return run_translate(container).map(|s| (s, None));
    };
    let wave32 = larp_shader::emit::host_uses_wave32();
    let diagnostics = larp_shader::emit::differs_by_diagnostics(container);
    let rules = mix_program_tags(larp_shader::emit::rules_for(container), container, applied_strips);
    let rv = rv_key();
    if rv != RvKey::Off {
        let flags = [u8::from(wave32), u8::from(diagnostics)];
        let neutral_key = CacheKey::from_parts(
            id,
            VERSION_RV,
            &[&rv_neutral_build()[..], &flags[..], &rules[..], container],
        );
        let neutral_path = cache.path_for(&neutral_key);
        let neutral_existed = neutral_path.is_file();
        if let Some(bytes) = cache.read_verified(&neutral_path).filter(|b| !b.is_empty())
            && let Some(shader) = decode(&bytes)
        {
            HITS.fetch_add(1, Ordering::Relaxed);
            RV_HITS.fetch_add(1, Ordering::Relaxed);
            if rv == RvKey::Check {
                let fresh = run_translate(container)?;
                RV_CHECKED.fetch_add(1, Ordering::Relaxed);
                if encode(&fresh) != bytes {
                    RV_DIFFERED.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        path = %neutral_path.display(),
                        "shader cache (LARP_CACHE_KEY_RV=check): neutral entry differed from fresh translation"
                    );
                    return Ok((fresh, None));
                }
            }
            return Ok((shader, verified_disk_path(neutral_path)));
        }
        let state = std::sync::atomic::AtomicU8::new(0);
        let eff_build = effective_build_for(container);
        let (shader, path) = cached(
            cache,
            id,
            eff_build.as_ref(),
            wave32,
            diagnostics,
            &rules,
            container,
            |c: &[u8]| {
                larp_shader::emit::rv_free_begin();
                let made = run_translate(c);
                let free = larp_shader::emit::rv_free_end() == Some(true);
                state.store(if free { 1 } else { 2 }, Ordering::Relaxed);
                made
            },
        )?;
        match state.load(Ordering::Relaxed) {
            1 => {
                if disk_space_allows_write() {
                    if neutral_existed {
                        clear_unusable_disk_entry(&neutral_path);
                    }
                    let encoded = encode(&shader);
                    cache.store_at_async(&neutral_path, encoded, neutral_existed);
                    RV_KEPT.fetch_add(1, Ordering::Relaxed);
                }
            }
            2 => {
                RV_NOT_FREE.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
        return Ok((shader, path));
    }
    let eff_build = effective_build_for(container);
    cached(cache, id, eff_build.as_ref(), wave32, diagnostics, &rules, container, run_translate)
}

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<(HostShader, Option<PathBuf>), String> {
    cached_with_cert(cache, id, build, wave32, diagnostics, rules, container, translate, armed_cert)
}

fn cached_with_cert(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
    cert: impl FnOnce() -> Option<&'static Armed>,
) -> Result<(HostShader, Option<PathBuf>), String> {
    let flags = [u8::from(wave32), u8::from(diagnostics)];
    let (key, path) = {
        let _zone = larp_tracy::zone!("shader cache: look up");
        let key = CacheKey::from_parts(id, CACHE_VERSION, &[&build[..], &flags[..], &rules[..], container]);
        let path = cache.path_for(&key);
        (key, path)
    };
    if !disk_space_allows_write() {
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            cache.read_verified(&path).and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            HITS.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: from the cache");
            return Ok((shader, verified_disk_path(path)));
        }
        if let Some(armed) = cert()
            && let Some((shader, _)) = rekey_from_cert(cache, armed, id, build, wave32, diagnostics, rules, container)
        {
            HITS.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: certified hit via VICCERT1");
            return Ok((shader, None));
        }
        let shader = translate(container)?;
        MISSES.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(path = %path.display(), "shader cache: translated (writes paused)");
        return Ok((shader, None));
    }
    let mut rekeyed = false;
    let (shader, hit) = cache
        .get_or_insert_with(&key, decode, || {
            clear_unusable_disk_entry(&path);
            if let Some(armed) = cert()
                && let Some((shader, certified)) =
                    rekey_from_cert(cache, armed, id, build, wave32, diagnostics, rules, container)
            {
                rekeyed = true;
                return Ok((shader, certified));
            }
            let shader = translate(container).map_err(anyhow::Error::msg)?;
            let encoded = {
                let _zone = larp_tracy::zone!("shader cache: encode");
                encode(&shader)
            };
            Ok((shader, encoded))
        })
        .map_err(|e| e.to_string())?;
    if hit {
        HITS.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(path = %path.display(), "shader cache: from the cache");
        Ok((shader, verified_disk_path(path)))
    } else if rekeyed {
        HITS.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(path = %path.display(), "shader cache: certified hit via VICCERT1");
        Ok((shader, None))
    } else {
        MISSES.fetch_add(1, Ordering::Relaxed);
        tracing::trace!(path = %path.display(), "shader cache: translated and queued for cache");
        Ok((shader, None))
    }
}

const LEGACY_CORNER_ID: &str = "legacy-corner-v1";
const LEGACY_CORNER_VERSION: u32 = 2;
const LEGACY_CORNER_FILTERED_ID: &str = "legacy-corner-ps-v1";
const LEGACY_CORNER_MAGIC: &[u8; 4] = b"MCN1";
const LEGACY_EXPANDED_ID: &str = "legacy-expanded-v1";
const LEGACY_EXPANDED_VERSION: u32 = 1;
const LEGACY_EXPANDED_MAGIC: &[u8; 4] = b"LEX1";

fn legacy_mesh_flags(bary_mode: crate::legacy::LegacyBaryMode, nan_scrub: bool) -> [u8; 2] {
    let bary = match bary_mode {
        crate::legacy::LegacyBaryMode::Fast => 0u8,
        crate::legacy::LegacyBaryMode::Exact => 1u8,
    };
    [bary, u8::from(nan_scrub)]
}

fn legacy_corner_key(
    build: &[u8; 32],
    bary_mode: crate::legacy::LegacyBaryMode,
    nan_scrub: bool,
    container: &[u8],
) -> CacheKey {
    let flags = legacy_mesh_flags(bary_mode, nan_scrub);
    CacheKey::from_parts(
        LEGACY_CORNER_ID,
        LEGACY_CORNER_VERSION,
        &[&build[..], &flags[..], container],
    )
}

/// Separate cache key for output-pruned `MeshCorner` variants (`PositionOnly` / `KeepOutputs`),
/// ensuring full G-buffer and depth-only variants never collide on disk.
/// Returns the standard [`legacy_corner_key`] when `filter_tag == [0]` (`CornerOutputFilter::All`).
fn legacy_corner_filtered_key(
    build: &[u8; 32],
    bary_mode: crate::legacy::LegacyBaryMode,
    nan_scrub: bool,
    filter_tag: &[u8],
    container: &[u8],
) -> CacheKey {
    if filter_tag == [0] {
        return legacy_corner_key(build, bary_mode, nan_scrub, container);
    }
    let flags = legacy_mesh_flags(bary_mode, nan_scrub);
    CacheKey::from_parts(
        LEGACY_CORNER_FILTERED_ID,
        LEGACY_CORNER_VERSION,
        &[&build[..], &flags[..], filter_tag, container],
    )
}

/// Encodes a `MeshCorner` vertex shader using the standard `VSH1` layout
/// (keeping DXIL at [`DXIL_OFFSET`] for `reload_dxil_at` / `LARP_SHED_DXIL`)
/// followed by an 8-byte `MCN1` + `vertices_per_group` trailer.
fn encode_legacy_corner(vertex: &HostShader, vertices_per_group: u32) -> Vec<u8> {
    let mut out = encode(vertex);
    out.extend_from_slice(LEGACY_CORNER_MAGIC);
    out.extend_from_slice(&vertices_per_group.to_le_bytes());
    out
}

fn decode_legacy_corner(bytes: &[u8]) -> Option<(HostShader, u32)> {
    let tail_start = bytes.len().checked_sub(8)?;
    if &bytes[tail_start..tail_start + 4] != LEGACY_CORNER_MAGIC {
        return None;
    }
    let vertices_per_group = u32::from_le_bytes(bytes[tail_start + 4..].try_into().ok()?);
    if vertices_per_group == 0 || !vertices_per_group.is_multiple_of(3) {
        return None;
    }
    let vertex = decode(&bytes[..tail_start])?;
    Some((vertex, vertices_per_group))
}

fn legacy_corner_filtered_cached_in(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    bary_mode: crate::legacy::LegacyBaryMode,
    nan_scrub: bool,
    filter_tag: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<(HostShader, u32), String>,
) -> Result<(HostShader, u32, Option<PathBuf>), String> {
    let key = legacy_corner_filtered_key(build, bary_mode, nan_scrub, filter_tag, container);
    let path = cache.path_for(&key);
    if !disk_space_allows_write() {
        if let Some((vertex, vertices_per_group)) =
            cache.read_verified(&path).and_then(|b| decode_legacy_corner(&b))
        {
            note_legacy_corner_hit();
            return Ok((vertex, vertices_per_group, verified_disk_path(path)));
        }
        let (vertex, vertices_per_group) = translate(container)?;
        note_legacy_corner_miss();
        return Ok((vertex, vertices_per_group, None));
    }
    let ((vertex, vertices_per_group), hit) = cache
        .get_or_insert_with(&key, decode_legacy_corner, || {
            clear_unusable_disk_entry(&path);
            let (vertex, vertices_per_group) = translate(container).map_err(anyhow::Error::msg)?;
            let encoded = encode_legacy_corner(&vertex, vertices_per_group);
            Ok(((vertex, vertices_per_group), encoded))
        })
        .map_err(|e| e.to_string())?;
    if hit {
        note_legacy_corner_hit();
        Ok((vertex, vertices_per_group, verified_disk_path(path)))
    } else {
        note_legacy_corner_miss();
        Ok((vertex, vertices_per_group, None))
    }
}

#[cfg(test)]
fn legacy_corner_cached_in(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    bary_mode: crate::legacy::LegacyBaryMode,
    nan_scrub: bool,
    translate: impl FnOnce(&[u8]) -> Result<(HostShader, u32), String>,
) -> Result<(HostShader, u32, Option<PathBuf>), String> {
    legacy_corner_filtered_cached_in(cache, build, container, bary_mode, nan_scrub, &[0], translate)
}

/// Disk-cached `MeshCorner` `vs_6_6` translation (`VSH1` + `MCN1` trailer),
/// keyed by [`build`] (which includes `LARP_CORNER_OPT` via `SWITCHES`),
/// `bary_mode`, `nan_scrub`, and console mesh container bytes.
pub(crate) fn legacy_corner_cached(
    container: &[u8],
    bary_mode: crate::legacy::LegacyBaryMode,
    translate: impl FnOnce(&[u8]) -> Result<(HostShader, u32), String>,
) -> Result<(HostShader, u32, Option<PathBuf>), String> {
    legacy_corner_filtered_cached(container, bary_mode, &[0], translate)
}

/// Disk-cached output-pruned `MeshCorner` `vs_6_6` translation keyed separately by
/// `filter_tag` (`CornerOutputFilter::cache_tag`).
pub(crate) fn legacy_corner_filtered_cached(
    container: &[u8],
    bary_mode: crate::legacy::LegacyBaryMode,
    filter_tag: &[u8],
    translate: impl FnOnce(&[u8]) -> Result<(HostShader, u32), String>,
) -> Result<(HostShader, u32, Option<PathBuf>), String> {
    let Some(cache) = CACHE.get() else {
        let (vertex, vertices_per_group) = translate(container)?;
        return Ok((vertex, vertices_per_group, None));
    };
    let nan_scrub = crate::legacy::compat().nan_scrub;
    legacy_corner_filtered_cached_in(
        cache,
        build(),
        container,
        bary_mode,
        nan_scrub,
        filter_tag,
        translate,
    )
}

/// Read-only disk lookup for an output-pruned `MeshCorner` variant (used during
/// `cached_only` hydration so warm replay never triggers translation).
pub(crate) fn legacy_corner_filtered_read_only(
    container: &[u8],
    bary_mode: crate::legacy::LegacyBaryMode,
    filter_tag: &[u8],
) -> Option<(HostShader, u32, Option<PathBuf>)> {
    let cache = CACHE.get()?;
    let nan_scrub = crate::legacy::compat().nan_scrub;
    let key = legacy_corner_filtered_key(build(), bary_mode, nan_scrub, filter_tag, container);
    let path = cache.path_for(&key);
    let (vertex, vertices_per_group) = cache.read_verified(&path).and_then(|b| decode_legacy_corner(&b))?;
    note_legacy_corner_hit();
    Some((vertex, vertices_per_group, verified_disk_path(path)))
}

/// Fixed-size key shared by the in-RAM `ExpandedMeshArtifact` cache and its
/// on-disk `shader_cache` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExpandedMeshCacheKey {
    pub(crate) build: [u8; 32],
    pub(crate) flags: [u8; 2],
    pub(crate) container_hash: [u8; 32],
    pub(crate) has_ps: bool,
    pub(crate) ps_hash: [u8; 32],
}

impl ExpandedMeshCacheKey {
    pub(crate) fn new(
        build: [u8; 32],
        bary_mode: crate::legacy::LegacyBaryMode,
        nan_scrub: bool,
        container: &[u8],
        ps_dxil: Option<&[u8]>,
    ) -> Self {
        let (has_ps, ps_hash) = match ps_dxil {
            Some(bytes) => (true, *blake3::hash(bytes).as_bytes()),
            None => (false, [0u8; 32]),
        };
        Self {
            build,
            flags: legacy_mesh_flags(bary_mode, nan_scrub),
            container_hash: *blake3::hash(container).as_bytes(),
            has_ps,
            ps_hash,
        }
    }

    pub(crate) fn to_cache_key(&self) -> CacheKey {
        let has_ps = [u8::from(self.has_ps)];
        CacheKey::from_parts(
            LEGACY_EXPANDED_ID,
            LEGACY_EXPANDED_VERSION,
            &[
                &self.build[..],
                &self.flags[..],
                &self.container_hash[..],
                &has_ps[..],
                &self.ps_hash[..],
            ],
        )
    }
}

fn encode_legacy_expanded(a: &crate::legacy::mesh_expand::ExpandedMeshArtifact) -> Vec<u8> {
    let mut out = LEGACY_EXPANDED_MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
    let list = |out: &mut Vec<u8>, b: &[u8]| {
        word(out, b.len() as u32);
        out.extend_from_slice(b);
    };
    list(&mut out, &a.cs_dxil);
    list(&mut out, &a.vs_dxil);
    word(&mut out, a.cs_bindings.user_data_dwords);
    word(&mut out, u32::from(a.cs_bindings.user_data_reg));
    list(&mut out, &a.cs_bindings.root_cbvs);
    list(&mut out, &a.cs_bindings.root_srvs);
    list(&mut out, &a.cs_bindings.root_uavs);
    word(&mut out, a.cs_bindings.static_samplers.len() as u32);
    for t in &a.cs_bindings.static_samplers {
        write_static_sampler(&mut out, t);
    }
    word(&mut out, a.cs_bindings.global_samplers_mask);
    word(&mut out, a.max_vertices);
    word(&mut out, a.max_primitives);
    word(&mut out, a.threads_per_group);
    word(&mut out, a.record_bytes_per_group);
    out
}

fn decode_legacy_expanded(
    bytes: &[u8],
) -> Option<crate::legacy::mesh_expand::ExpandedMeshArtifact> {
    let mut r = ByteReader(bytes);
    if r.take(4)? != LEGACY_EXPANDED_MAGIC {
        return None;
    }
    let cs_dxil = r.list()?;
    let vs_dxil = r.list()?;
    let user_data_dwords = r.word()?;
    let user_data_reg = u8::try_from(r.word()?).ok()?;
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let sampler_count = r.word()? as usize;
    if sampler_count > 256 {
        return None;
    }
    let mut static_samplers = Vec::with_capacity(sampler_count);
    for _ in 0..sampler_count {
        static_samplers.push(read_static_sampler(&mut r)?);
    }
    let global_samplers_mask = r.word()?;
    let max_vertices = r.word()?;
    let max_primitives = r.word()?;
    let threads_per_group = r.word()?;
    let record_bytes_per_group = r.word()?;
    if threads_per_group == 0 || !r.0.is_empty() {
        return None;
    }
    Some(crate::legacy::mesh_expand::ExpandedMeshArtifact {
        cs_dxil,
        vs_dxil,
        ps_dxil: None,
        cs_bindings: crate::legacy::mesh_expand::ExpandedCsBindings {
            user_data_dwords,
            user_data_reg,
            root_cbvs,
            root_srvs,
            root_uavs,
            static_samplers,
            global_samplers_mask,
        },
        max_vertices,
        max_primitives,
        threads_per_group,
        record_bytes_per_group,
    })
}

pub(crate) fn legacy_expanded_disk_cached_in(
    cache: &Cache,
    key: &ExpandedMeshCacheKey,
    translate: impl FnOnce() -> Result<crate::legacy::mesh_expand::ExpandedMeshArtifact, String>,
) -> Result<crate::legacy::mesh_expand::ExpandedMeshArtifact, String> {
    let cache_key = key.to_cache_key();
    let path = cache.path_for(&cache_key);
    if !disk_space_allows_write() {
        if let Some(artifact) =
            cache.read_verified(&path).and_then(|b| decode_legacy_expanded(&b))
        {
            note_legacy_expanded_hit();
            return Ok(artifact);
        }
        let artifact = translate()?;
        note_legacy_expanded_miss();
        return Ok(artifact);
    }
    let (artifact, hit) = cache
        .get_or_insert_with(&cache_key, decode_legacy_expanded, || {
            clear_unusable_disk_entry(&path);
            let artifact = translate().map_err(anyhow::Error::msg)?;
            let encoded = encode_legacy_expanded(&artifact);
            Ok((artifact, encoded))
        })
        .map_err(|e| e.to_string())?;
    if hit {
        note_legacy_expanded_hit();
    } else {
        note_legacy_expanded_miss();
    }
    Ok(artifact)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

fn write_static_sampler(out: &mut Vec<u8>, t: &StaticSampler) {
    let [u, v, w] = t.address;
    let words = [
        t.filter,
        u,
        v,
        w,
        t.mip_lod_bias.to_bits(),
        t.max_anisotropy,
        t.comparison,
        t.border,
        t.min_lod.to_bits(),
        t.max_lod.to_bits(),
    ];
    for v in words {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct ByteReader<'a>(&'a [u8]);
impl<'a> ByteReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn list(&mut self) -> Option<Vec<u8>> {
        let n = self.word()? as usize;
        Some(self.take(n)?.to_vec())
    }
}

fn read_static_sampler(r: &mut ByteReader<'_>) -> Option<StaticSampler> {
    Some(StaticSampler {
        filter: r.word()?,
        address: [r.word()?, r.word()?, r.word()?],
        mip_lod_bias: f32::from_bits(r.word()?),
        max_anisotropy: r.word()?,
        comparison: r.word()?,
        border: r.word()?,
        min_lod: f32::from_bits(r.word()?),
        max_lod: f32::from_bits(r.word()?),
    })
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        write_static_sampler(&mut out, t);
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    word(&mut out, s.global_samplers_mask);
    word(&mut out, u32::from(s.user_data_reg) | (u32::from(s.packed_t252) << 8));
    word(&mut out, s.direct_constants.len() as u32);
    for d in &s.direct_constants {
        word(&mut out, u32::from(d.root_slot));
        word(&mut out, u32::from(d.table_param));
        word(&mut out, d.entry);
        word(&mut out, d.end);
    }
    match &s.direct_manifest {
        None => word(&mut out, 0),
        Some(m) => {
            word(&mut out, 1);
            let m_stage = STAGES.iter().position(|&x| x == m.stage).unwrap_or(0) as u32;
            word(&mut out, m_stage);
            word(&mut out, m.cbvs.len() as u32);
            for &((tp, entry), slot) in &m.cbvs {
                word(&mut out, u32::from(tp) | (u32::from(slot) << 8));
                word(&mut out, entry);
            }
            word(&mut out, m.root_srvs.len() as u32);
            for &((tp, entry), slot, max_bytes) in &m.root_srvs {
                word(&mut out, u32::from(tp) | (u32::from(slot) << 8));
                word(&mut out, entry);
                word(&mut out, max_bytes);
            }
            word(&mut out, m.views.len() as u32);
            for &((tp, entry), reg, shape, props1) in &m.views {
                word(&mut out, u32::from(tp) | (u32::from(reg) << 8));
                word(&mut out, entry);
                word(&mut out, shape);
                word(&mut out, props1);
            }
            match m.shared_from {
                None => word(&mut out, u32::MAX),
                Some(sf) => word(&mut out, u32::from(sf)),
            }
            word(&mut out, u32::from(m.bundle_raw) | (u32::from(m.unordered_shift_base) << 8));
            word(&mut out, m.unordered.len() as u32);
            for &((tp, entry), reg, shape, props1) in &m.unordered {
                word(&mut out, u32::from(tp) | (u32::from(reg) << 8));
                word(&mut out, entry);
                word(&mut out, shape);
                word(&mut out, props1);
            }
            word(&mut out, m.sampler_runs.len() as u32);
            for &(base_reg, first, count) in &m.sampler_runs {
                word(&mut out, u32::from(base_reg) | (u32::from(count) << 8));
                word(&mut out, first);
            }
            word(&mut out, m.raw_shifts.len() as u32);
            for &((tp, entry), idx) in &m.raw_shifts {
                word(&mut out, u32::from(tp) | (u32::from(idx) << 8));
                word(&mut out, entry);
            }
            word(&mut out, m.dwords);
        }
    }
    out
}

/// Encodes `s` with an optional trailing `STP1` [`StoreProvenance`] block
/// while preserving [`DXIL_OFFSET`] and backward compatibility with [`decode`].
fn encode_with_stores(s: &HostShader, stores: Option<&StoreProvenance>) -> Vec<u8> {
    let mut out = encode(s);
    if let Some(sp) = stores {
        out.extend_from_slice(STORE_PROVENANCE_MAGIC);
        let flags_and_access = u32::from(sp.store_flags) | (u32::from(sp.accesses_resources) << 16);
        out.extend_from_slice(&flags_and_access.to_le_bytes());
        out.extend_from_slice(&(sp.written_table_uavs.len() as u32).to_le_bytes());
        for &(slot, dword, kind) in &sp.written_table_uavs {
            let k = match kind {
                StoreKind::Buffer => 0u32,
                StoreKind::Image => 1u32,
            };
            out.extend_from_slice(&(u32::from(slot) | (k << 8)).to_le_bytes());
            out.extend_from_slice(&dword.to_le_bytes());
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    decode_with_stores(bytes).map(|(shader, _)| shader)
}

fn decode_with_stores(bytes: &[u8]) -> Option<(HostShader, Option<StoreProvenance>)> {
    let mut r = ByteReader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(read_static_sampler(&mut r)?);
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let global_samplers_mask = r.word()?;
    let meta = r.word()?;
    let user_data_reg = (meta & 0xFF) as u8;
    let packed_t252 = (meta >> 8) & 1 != 0;
    let n = r.word()? as usize;
    let mut direct_constants = Vec::with_capacity(n.min(32));
    for _ in 0..n {
        direct_constants.push(DirectConstant {
            root_slot: u8::try_from(r.word()?).ok()?,
            table_param: u8::try_from(r.word()?).ok()?,
            entry: r.word()?,
            end: r.word()?,
        });
    }
    let direct_manifest = match r.word()? {
        0 => None,
        1 => {
            let m_stage = *STAGES.get(r.word()? as usize)?;
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut cbvs = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                cbvs.push((((p & 0xFF) as u8, r.word()?), ((p >> 8) & 0xFF) as u8));
            }
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut root_srvs = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                root_srvs.push((((p & 0xFF) as u8, r.word()?), ((p >> 8) & 0xFF) as u8, r.word()?));
            }
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut views = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                views.push((((p & 0xFF) as u8, r.word()?), ((p >> 8) & 0xFF) as u8, r.word()?, r.word()?));
            }
            let shared_from = match r.word()? {
                u32::MAX => None,
                v => Some(u8::try_from(v).ok()?),
            };
            let flags = r.word()?;
            if flags >> 16 != 0 || (flags & 0xFE) != 0 {
                return None;
            }
            let bundle_raw = (flags & 1) != 0;
            let unordered_shift_base = ((flags >> 8) & 0xFF) as u8;
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut unordered = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                unordered.push((((p & 0xFF) as u8, r.word()?), ((p >> 8) & 0xFF) as u8, r.word()?, r.word()?));
            }
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut sampler_runs = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                sampler_runs.push(((p & 0xFF) as u8, r.word()?, ((p >> 8) & 0xFF) as u8));
            }
            let n = r.word()? as usize;
            if n > 256 {
                return None;
            }
            let mut raw_shifts = Vec::with_capacity(n);
            for _ in 0..n {
                let p = r.word()?;
                if p >> 16 != 0 {
                    return None;
                }
                raw_shifts.push((((p & 0xFF) as u8, r.word()?), ((p >> 8) & 0xFF) as u8));
            }
            let dwords = r.word()?;
            Some(DirectBindingManifest {
                stage: m_stage,
                cbvs,
                root_srvs,
                views,
                shared_from,
                bundle_raw,
                unordered,
                unordered_shift_base,
                sampler_runs,
                raw_shifts,
                dwords,
            })
        }
        _ => return None,
    };
    let stores = if r.0.is_empty() {
        None
    } else {
        if r.take(4)? != STORE_PROVENANCE_MAGIC {
            return None;
        }
        let flags_and_access = r.word()?;
        let store_flags = (flags_and_access & 0xFFFF) as u16;
        let accesses_resources = ((flags_and_access >> 16) & 1) != 0;
        let count = r.word()? as usize;
        if count > 4096 {
            return None;
        }
        let mut written_table_uavs = Vec::with_capacity(count.min(256));
        for _ in 0..count {
            let meta = r.word()?;
            let slot = (meta & 0xFF) as u8;
            let kind = match (meta >> 8) & 0xFF {
                0 => StoreKind::Buffer,
                1 => StoreKind::Image,
                _ => return None,
            };
            let dword = r.word()?;
            written_table_uavs.push((slot, dword, kind));
        }
        if !r.0.is_empty() {
            return None;
        }
        Some(StoreProvenance { store_flags, accesses_resources, written_table_uavs })
    };
    // Restore (or clear) the thread-local direct-binding manifest on every valid
    // cache decode so `capture_last_direct_manifest` works on warm caches and never
    // leaks a prior shader's manifest.
    if let Some(ref m) = direct_manifest {
        larp_shader::emit::set_last_direct_binding_manifest(Some(m.clone()));
        WARM_CACHE_MANIFESTS_RESTORED.fetch_add(1, Ordering::Relaxed);
    } else {
        larp_shader::emit::set_last_direct_binding_manifest(None);
    }
    Some((
        HostShader {
            stage,
            dxil,
            user_data,
            user_data_reg,
            packed_t252,
            direct_constants,
            direct_manifest,
            samplers,
            static_samplers,
            global_samplers_mask,
            root_cbvs,
            root_srvs,
            root_uavs,
            root_indexed_views,
            half_views,
            half_accesses,
            lds_meetings,
            constant_reads,
            slot_views,
        },
        stores,
    ))
}

#[cfg(test)]
#[test]
fn store_provenance_trailer_and_direct_dxil_reload_roundtrip() {
    let payload: Vec<u8> = (0u8..=255).cycle().take(384).collect();
    let hs = HostShader {
        stage: HwStage::Cs,
        dxil: payload.clone(),
        user_data: Vec::new(),
        user_data_reg: 0,
        packed_t252: false,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    let sp = StoreProvenance {
        store_flags: StoreProvenance::STORES_FIXED_TABLE_BUF | StoreProvenance::HAS_ATOMICS,
        accesses_resources: true,
        written_table_uavs: vec![(1, 16, StoreKind::Buffer), (2, 48, StoreKind::Image)],
    };
    let enc = encode_with_stores(&hs, Some(&sp));
    let (dec, dec_sp) = decode_with_stores(&enc).expect("decode with stores");
    assert_eq!(dec, hs);
    assert_eq!(dec_sp, Some(sp));
    assert_eq!(decode(&enc), Some(hs.clone()), "plain decode ignores STP1 trailer cleanly");

    let dir = std::env::temp_dir().join(format!("larp-shader-reload-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("entry.bin");
    std::fs::write(&p, &enc).unwrap();
    assert_eq!(reload_dxil_at(&p).as_deref(), Some(payload.as_slice()));

    // Verify async framed write (`LRPCHK1\0` trailer) preserves `decode_with_stores`,
    // `reload_dxil_at`, and rejects tampered framed payloads.
    let cache = Cache::open(&dir).unwrap();
    let key = CacheKey::from_parts("shader-stores.dxil", CACHE_VERSION, &[b"framed-test"]);
    let framed_path = cache.path_for(&key);
    cache.store_at_async(&framed_path, enc.clone(), true);
    cache.wait_for_writes_for_test();
    assert!(framed_path.is_file());
    let disk_bytes = std::fs::read(&framed_path).unwrap();
    assert!(disk_bytes.ends_with(b"LRPCHK1\0"));
    assert_eq!(reload_dxil_at(&framed_path).as_deref(), Some(payload.as_slice()));
    let verified = cache.read_verified(&framed_path).expect("verified framed read");
    assert_eq!(verified, enc, "read_verified strips LRPCHK1\\0 trailer verbatim");
    let (dec_f, dec_sp_f) = decode_with_stores(&verified).expect("decode framed stores");
    assert_eq!(dec_f, hs);
    assert_eq!(dec_sp_f, dec_sp);
    let mut bad = disk_bytes;
    bad[DXIL_OFFSET as usize] ^= 0x5A;
    std::fs::write(&framed_path, &bad).unwrap();
    assert!(cache.read_verified(&framed_path).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn viccert1_rekeys_certified_entry_and_rejects_tampered_payload() {
    use larp_pipeline::cert::CertEntry;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-viccert-test-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).unwrap();
    let old_build = [0x11u8; 32];
    let new_build = [0x22u8; 32];
    let host_profile = [0x33u8; 32];
    let rules_old = [0x44u8; 32];
    let rules_new = [0x55u8; 32];
    let container = b"dummy-console-container-bytes";
    let hs = HostShader {
        stage: HwStage::Ps,
        dxil: vec![0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4],
        user_data: Vec::new(),
        user_data_reg: 0,
        packed_t252: false,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    let encoded = encode(&hs);
    let flags = [1u8, 0u8];
    let old_key = CacheKey::from_parts(
        "shader.dxil",
        CACHE_VERSION,
        &[&old_build[..], &flags[..], &rules_old[..], container],
    );
    cache.store_at(&cache.path_for(&old_key), &encoded).unwrap();

    let cert = Cert {
        old_build,
        new_build,
        host_profile_digest: host_profile,
        entries: vec![CertEntry {
            container_blake3: *blake3::hash(container).as_bytes(),
            wave32: 1,
            flags: 0,
            rules_old,
            rules_new,
            translated_blake3: *blake3::hash(&encoded).as_bytes(),
        }],
    };
    let armed: &'static Armed = Box::leak(Box::new(cert.arm(&new_build, &host_profile).unwrap()));

    // Certified lookup must serve old_build's payload without invoking translate.
    let (served, path) = cached_with_cert(
        &cache,
        "shader.dxil",
        &new_build,
        true,
        false,
        &rules_new,
        container,
        |_| panic!("VICCERT1 should have rekeyed without translating"),
        || Some(armed),
    )
    .unwrap();
    assert_eq!(served, hs);
    assert!(path.is_none(), "freshly queued async rekey must not be marked DiskBacked yet");
    cache.wait_for_writes_for_test();
    let new_key = CacheKey::from_parts(
        "shader.dxil",
        CACHE_VERSION,
        &[&new_build[..], &flags[..], &rules_new[..], container],
    );
    let new_path = cache.path_for(&new_key);
    assert!(new_path.is_file());
    let (served_disk, disk_path) = cached_with_cert(
        &cache,
        "shader.dxil",
        &new_build,
        true,
        false,
        &rules_new,
        container,
        |_| panic!("flushed rekeyed entry must hit disk"),
        || Some(armed),
    )
    .unwrap();
    assert_eq!(served_disk, hs);
    assert_eq!(disk_path.as_deref(), Some(new_path.as_path()));

    // Tampered old payload must be rejected (falls back to translate).
    let mut tampered = encoded.clone();
    tampered[DXIL_OFFSET as usize] ^= 0xFF;
    cache.store_at(&cache.path_for(&old_key), &tampered).unwrap();
    let _ = std::fs::remove_file(&new_path);
    let called = std::sync::atomic::AtomicBool::new(false);
    let (rebuilt, _) = cached_with_cert(
        &cache,
        "shader.dxil",
        &new_build,
        true,
        false,
        &rules_new,
        container,
        |_| {
            called.store(true, Ordering::Relaxed);
            Ok(hs.clone())
        },
        || Some(armed),
    )
    .unwrap();
    assert!(called.load(Ordering::Relaxed), "tampered certified entry must fall back to translation");
    assert_eq!(rebuilt, hs);
    cache.wait_for_writes_for_test();

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn active_switches_hash_ignores_unset_and_empty_switches() {
    let digest = |switches: &[&str], vars: &[(&str, &str)]| {
        let mut h = blake3::Hasher::new();
        hash_active_switches_from(&mut h, switches, false, |name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| std::ffi::OsString::from(v))
        });
        *h.finalize().as_bytes()
    };

    let base = digest(&["LARP_FOO"], &[]);
    // Adding an unset or empty switch must NOT change the digest.
    assert_eq!(base, digest(&["LARP_FOO", "LARP_NEW_DEFAULT_OFF"], &[]));
    assert_eq!(base, digest(&["LARP_FOO", "LARP_NEW_DEFAULT_OFF"], &[("LARP_NEW_DEFAULT_OFF", "")]));
    // Setting a non-empty value MUST change the digest, independent of slice order.
    let with_bar = digest(&["LARP_FOO", "LARP_BAR"], &[("LARP_BAR", "1")]);
    assert_ne!(base, with_bar);
    assert_eq!(with_bar, digest(&["LARP_BAR", "LARP_FOO"], &[("LARP_BAR", "1")]));
    assert_ne!(with_bar, digest(&["LARP_FOO", "LARP_BAR"], &[("LARP_BAR", "2")]));
}

#[cfg(test)]
#[test]
fn encoded_dxil_starts_at_fixed_dxil_offset() {
    let payload: Vec<u8> = (0u8..=255).cycle().take(512).collect();
    let hs = HostShader {
        stage: HwStage::Ps,
        dxil: payload.clone(),
        user_data: Vec::new(),
        user_data_reg: larp_shader::emit::PS_USER_DATA_REG as u8,
        packed_t252: true,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        direct_manifest: None,
    };
    let enc = encode(&hs);
    let off = DXIL_OFFSET as usize;
    assert_eq!(&enc[0..4], MAGIC);
    assert_eq!(u32::from_le_bytes(enc[8..12].try_into().unwrap()) as usize, payload.len());
    assert_eq!(&enc[off..off + payload.len()], payload.as_slice());
    let dec = decode(&enc).expect("decode round-trip");
    assert_eq!(dec.dxil, payload);
    assert_eq!(u32::from(dec.user_data_reg), larp_shader::emit::PS_USER_DATA_REG);
    assert!(dec.packed_t252);
}

#[cfg(test)]
#[test]
fn direct_binding_manifest_roundtrip_and_warm_cache_restore() {
    let manifest = DirectBindingManifest {
        stage: HwStage::Ps,
        cbvs: vec![((0, 0), 128), ((0, 1), 129)],
        root_srvs: vec![((1, 0), 130, 256)],
        views: vec![((1, 1), 0, 11, 0), ((2, 0), 1, 2, 0x409)],
        shared_from: Some(0),
        bundle_raw: true,
        unordered: vec![((3, 0), 0, 0x100b, 0)],
        unordered_shift_base: 1,
        sampler_runs: vec![(0, 4, 3)],
        raw_shifts: vec![((1, 0), 2), ((1, 1), 15), ((3, 0), 14)],
        dwords: 10,
    };
    let hs_with = HostShader {
        stage: HwStage::Ps,
        dxil: vec![1, 2, 3, 4],
        user_data: Vec::new(),
        user_data_reg: 1,
        packed_t252: false,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        global_samplers_mask: 0,
        root_cbvs: vec![128, 129],
        root_srvs: vec![130],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        direct_manifest: Some(manifest.clone()),
    };
    let hs_none = HostShader {
        direct_manifest: None,
        ..hs_with.clone()
    };

    assert_eq!(FORMAT_VERSION, 6);
    // Clear thread-local state first, then decode `Some(manifest)` and verify counter + restore.
    larp_shader::emit::set_last_direct_binding_manifest(None);
    let before = warm_cache_manifests_restored();
    let enc_with = encode(&hs_with);
    assert_eq!(&enc_with[0..4], MAGIC);
    assert_eq!(&enc_with[DXIL_OFFSET as usize..DXIL_OFFSET as usize + 4], &[1, 2, 3, 4]);
    let dec_with = decode(&enc_with).expect("decode with manifest");
    assert_eq!(dec_with, hs_with);
    assert_eq!(larp_shader::emit::last_direct_binding_manifest(), Some(manifest.clone()));
    assert_eq!(warm_cache_manifests_restored(), before + 1);

    // Decoding an entry with `direct_manifest: None` must clear the stale manifest on this thread.
    let enc_none = encode(&hs_none);
    let dec_none = decode(&enc_none).expect("decode without manifest");
    assert_eq!(dec_none, hs_none);
    assert_eq!(larp_shader::emit::last_direct_binding_manifest(), None);
    assert_eq!(warm_cache_manifests_restored(), before + 1);

    // Also verify `encode_with_stores` / `decode_with_stores` preserves `direct_manifest` + `STP1`.
    let sp = StoreProvenance {
        store_flags: StoreProvenance::STORES_FIXED_TABLE_BUF,
        accesses_resources: true,
        written_table_uavs: vec![(3, 0, StoreKind::Buffer)],
    };
    let enc_sp = encode_with_stores(&hs_with, Some(&sp));
    let (dec_sp_hs, dec_sp) = decode_with_stores(&enc_sp).expect("decode with manifest + stores");
    assert_eq!(dec_sp_hs, hs_with);
    assert_eq!(dec_sp, Some(sp));
    assert_eq!(larp_shader::emit::last_direct_binding_manifest(), Some(manifest));
    assert_eq!(warm_cache_manifests_restored(), before + 2);

    // Invalid manifest tag must be rejected without touching the last valid manifest.
    let mut bad = enc_with;
    let tag_pos = bad.len() - (enc_with_tail_len(&hs_with));
    bad[tag_pos] = 2;
    assert!(decode(&bad).is_none());
}

#[cfg(test)]
fn enc_with_tail_len(s: &HostShader) -> usize {
    let m = s.direct_manifest.as_ref().expect("manifest");
    4 // tag
        + 4 // stage
        + 4 + m.cbvs.len() * 8
        + 4 + m.root_srvs.len() * 12
        + 4 + m.views.len() * 16
        + 4 // shared_from
        + 4 // bundle_raw | unordered_shift_base
        + 4 + m.unordered.len() * 16
        + 4 + m.sampler_runs.len() * 8
        + 4 + m.raw_shifts.len() * 8
        + 4 // dwords
}

#[cfg(test)]
#[test]
fn epoch_manifest_format_2_per_profile_isolates_vendors_and_reads_format_1() {
    const P: u64 = 0x0000_0000_0000_0001;
    const Q: u64 = 0x00ff_0000_0000_0000;
    const R: u64 = 0xffff_ffff_ffff_ffff;

    let key = |m: &EpochManifest, sources: &str, signature: &str, program: u64| -> Option<[u8; 32]> {
        let base = epoch_base_for(m, sources, signature)?;
        let profile = m.profiles.iter().find(|p| p.signature == signature)?;
        Some(epoch_key_for(&base, m.epoch_for(program, &profile.name)?))
    };

    // Format-1 manifest (no per-profile epoch overrides) reads cleanly.
    let f1_text = "\
format 1
sources s1
baseline base0
epoch 3
profile amd sig-amd amd=1
profile amd-rdna2 sig-rdna2 amd=1 rdna2=1
profile nvidia sig-nv nvidia=1
programs 3
0000000000000001
00ff000000000000 3
ffffffffffffffff 1
";
    let f1 = EpochManifest::parse(f1_text);
    assert_eq!(f1.epoch_for(P, "nvidia"), Some(0));
    assert_eq!(f1.epoch_for(Q, "amd"), Some(3));
    assert_eq!(f1.epoch_for(R, "amd-rdna2"), Some(1));
    assert_eq!(f1.epoch_for(2, "nvidia"), None);
    assert_eq!(f1.changed_for(Some("nvidia")), vec![(1, 1), (3, 1)]);

    // Format-2 manifest with per-profile epochs (`nvidia=14`, `amd-rdna2=12`) round-trips
    // and keeps unaffected vendors' cache keys bit-for-bit identical to format-1!
    let mut f2 = f1.clone();
    f2.sources = "s2".to_owned();
    f2.epoch = 14;
    f2.by_profile.insert(R, vec![("nvidia".to_owned(), 14), ("amd-rdna2".to_owned(), 12)]);
    let rendered = f2.render();
    let reparsed = EpochManifest::parse(&rendered);
    assert_eq!(reparsed, f2);
    assert_eq!(reparsed.epoch_for(R, "amd"), Some(1));
    assert_eq!(reparsed.epoch_for(R, "amd-rdna2"), Some(12));
    assert_eq!(reparsed.epoch_for(R, "nvidia"), Some(14));
    assert_eq!(reparsed.changed_for(Some("amd")), vec![(1, 1), (3, 1)]);
    assert_eq!(reparsed.changed_for(Some("amd-rdna2")), vec![(3, 1), (12, 1)]);
    assert_eq!(reparsed.changed_for(Some("nvidia")), vec![(3, 1), (14, 1)]);

    // AMD RDNA3/4 (`sig-amd`) keeps EVERY key identical across the NVIDIA/RDNA2-only bump!
    assert_eq!(key(&reparsed, "s2", "sig-amd", P), key(&f1, "s1", "sig-amd", P));
    assert_eq!(key(&reparsed, "s2", "sig-amd", Q), key(&f1, "s1", "sig-amd", Q));
    assert_eq!(key(&reparsed, "s2", "sig-amd", R), key(&f1, "s1", "sig-amd", R));
    // NVIDIA & RDNA2 re-key ONLY R, keeping P and Q cached!
    assert_ne!(key(&reparsed, "s2", "sig-nv", R), key(&f1, "s1", "sig-nv", R));
    assert_ne!(key(&reparsed, "s2", "sig-rdna2", R), key(&f1, "s1", "sig-rdna2", R));
    assert_eq!(key(&reparsed, "s2", "sig-nv", Q), key(&f1, "s1", "sig-nv", Q));
    assert_eq!(key(&reparsed, "s2", "sig-rdna2", Q), key(&f1, "s1", "sig-rdna2", Q));

    // Damaged / invalid manifests reject cleanly (including format-2 syntax in format 1).
    for damaged in [
        rendered.replace("format 2", "format 3"),
        rendered.replace("format 2", "format 1"),
        rendered.replace("format 2\n", ""),
        rendered.replace("nvidia=14", "nvidia=bad"),
        rendered.replace("ffffffffffffffff 1 nvidia=14", "ffffffffffffffff nvidia=14 1"),
        rendered.replace("00ff000000000000 3", "00ff00000000000 3"),
    ] {
        assert_eq!(EpochManifest::parse(&damaged), EpochManifest::default(), "must reject:\n{damaged}");
    }
}

#[cfg(test)]
#[test]
fn legacy_corner_disk_cache_roundtrip_and_key_separation() {
    use crate::legacy::LegacyBaryMode;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-legacy-corner-cache-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).unwrap();
    let build = [0xA1u8; 32];
    let container = b"dummy-mesh-container-corner-cache";
    let dxil: Vec<u8> = (0u8..=255).cycle().take(192).collect();
    let vertex = HostShader {
        stage: HwStage::Vs,
        dxil: dxil.clone(),
        user_data: Vec::new(),
        user_data_reg: 0,
        packed_t252: false,
        samplers: Vec::new(),
        static_samplers: vec![StaticSampler {
            filter: 0x15,
            address: [1, 2, 3],
            mip_lod_bias: 0.25,
            max_anisotropy: 4,
            comparison: 0,
            border: 1,
            min_lod: 0.0,
            max_lod: 13.0,
        }],
        global_samplers_mask: 0x3,
        root_cbvs: vec![0, 2],
        root_srvs: vec![1],
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        lds_meetings: [0, 0],
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        direct_constants: Vec::new(),
        direct_manifest: None,
    };

    let before = legacy_corner_counts();
    let (v1, vpg1, p1) = legacy_corner_cached_in(
        &cache,
        &build,
        container,
        LegacyBaryMode::Fast,
        false,
        |_| Ok((vertex.clone(), 96)),
    )
    .unwrap();
    assert_eq!(v1, vertex);
    assert_eq!(vpg1, 96);
    assert!(p1.is_none(), "fresh async write must not return disk path before flush");
    assert_eq!(legacy_corner_counts(), (before.0, before.1 + 1));

    cache.wait_for_writes_for_test();
    let expected_path = cache.path_for(&legacy_corner_key(&build, LegacyBaryMode::Fast, false, container));
    assert!(expected_path.is_file());
    assert_eq!(
        reload_dxil_at(&expected_path).as_deref(),
        Some(dxil.as_slice()),
        "MCN1 trailer must preserve DXIL_OFFSET for direct shed-DXIL reload"
    );

    let (v2, vpg2, p2) = legacy_corner_cached_in(
        &cache,
        &build,
        container,
        LegacyBaryMode::Fast,
        false,
        |_| panic!("warm MeshCorner lookup must hit disk cache"),
    )
    .unwrap();
    assert_eq!(v2, vertex);
    assert_eq!(vpg2, 96);
    assert_eq!(p2.as_deref(), Some(expected_path.as_path()));
    assert_eq!(legacy_corner_counts(), (before.0 + 1, before.1 + 1));

    // bary_mode and nan_scrub must produce distinct keys.
    assert_ne!(
        legacy_corner_key(&build, LegacyBaryMode::Fast, false, container),
        legacy_corner_key(&build, LegacyBaryMode::Exact, false, container),
    );
    assert_ne!(
        legacy_corner_key(&build, LegacyBaryMode::Fast, false, container),
        legacy_corner_key(&build, LegacyBaryMode::Fast, true, container),
    );
    let mut exact_called = false;
    let (_, vpg_exact, _) = legacy_corner_cached_in(
        &cache,
        &build,
        container,
        LegacyBaryMode::Exact,
        false,
        |_| {
            exact_called = true;
            Ok((vertex.clone(), 48))
        },
    )
    .unwrap();
    assert!(exact_called, "Exact bary_mode must miss Fast entry");
    assert_eq!(vpg_exact, 48);

    // Output-filter tags (`All`, `PositionOnly`, `KeepOutputs`) must stay cleanly separated.
    assert_eq!(
        legacy_corner_filtered_key(&build, LegacyBaryMode::Fast, false, &[0], container),
        legacy_corner_key(&build, LegacyBaryMode::Fast, false, container),
        "All filter tag [0] must match base legacy_corner_key"
    );
    assert_ne!(
        legacy_corner_filtered_key(&build, LegacyBaryMode::Fast, false, &[0], container),
        legacy_corner_filtered_key(&build, LegacyBaryMode::Fast, false, &[1], container),
    );
    assert_ne!(
        legacy_corner_filtered_key(&build, LegacyBaryMode::Fast, false, &[1], container),
        legacy_corner_filtered_key(&build, LegacyBaryMode::Fast, false, &[2, 1, 1], container),
    );
    let mut pos_only_called = false;
    let (_, vpg_pos, _) = legacy_corner_filtered_cached_in(
        &cache,
        &build,
        container,
        LegacyBaryMode::Fast,
        false,
        &[1],
        |_| {
            pos_only_called = true;
            Ok((vertex.clone(), 24))
        },
    )
    .unwrap();
    assert!(pos_only_called, "PositionOnly filter must miss All entry");
    assert_eq!(vpg_pos, 24);
    cache.wait_for_writes_for_test();
    let (_, vpg_pos_hit, _) = legacy_corner_filtered_cached_in(
        &cache,
        &build,
        container,
        LegacyBaryMode::Fast,
        false,
        &[1],
        |_| panic!("warm PositionOnly lookup must hit disk cache"),
    )
    .unwrap();
    assert_eq!(vpg_pos_hit, 24);

    // LARP_CORNER_OPT is covered by `build()` via `larp_shader::SWITCHES`.
    assert!(
        larp_shader::SWITCHES.contains(&"LARP_CORNER_OPT"),
        "LARP_CORNER_OPT must stay registered in larp_shader::SWITCHES"
    );
    let switch_digest = |val: Option<&str>| {
        let mut h = blake3::Hasher::new();
        hash_active_switches_from(&mut h, larp_shader::SWITCHES, false, |name| {
            (name == "LARP_CORNER_OPT").then_some(val?).map(std::ffi::OsString::from)
        });
        *h.finalize().as_bytes()
    };
    let sw_unset = switch_digest(None);
    assert_eq!(sw_unset, switch_digest(Some("")));
    assert_ne!(sw_unset, switch_digest(Some("0")));
    assert_ne!(switch_digest(Some("0")), switch_digest(Some("1")));

    // Invalid trailer or vertices_per_group must be rejected cleanly.
    let mut bad_vpg = encode_legacy_corner(&vertex, 96);
    let len = bad_vpg.len();
    bad_vpg[len - 4..].copy_from_slice(&5u32.to_le_bytes());
    assert!(decode_legacy_corner(&bad_vpg).is_none());
    let mut bad_magic = encode_legacy_corner(&vertex, 96);
    bad_magic[len - 8] ^= 0xFF;
    assert!(decode_legacy_corner(&bad_magic).is_none());

    cache.wait_for_writes_for_test();
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[test]
fn legacy_expanded_disk_cache_roundtrip_and_key_separation() {
    use crate::legacy::LegacyBaryMode;
    use crate::legacy::mesh_expand::{ExpandedCsBindings, ExpandedMeshArtifact};

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-legacy-expanded-cache-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).unwrap();
    let build = [0xB2u8; 32];
    let container = b"dummy-mesh-container-expanded-cache";
    let ps_a = b"pixel-dxil-a";
    let ps_b = b"pixel-dxil-b";
    let k_none = ExpandedMeshCacheKey::new(build, LegacyBaryMode::Fast, false, container, None);
    let k_a = ExpandedMeshCacheKey::new(build, LegacyBaryMode::Fast, false, container, Some(ps_a));
    let k_b = ExpandedMeshCacheKey::new(build, LegacyBaryMode::Fast, false, container, Some(ps_b));
    let k_exact = ExpandedMeshCacheKey::new(build, LegacyBaryMode::Exact, false, container, Some(ps_a));
    let k_empty = ExpandedMeshCacheKey::new(build, LegacyBaryMode::Fast, false, container, Some(&[]));
    assert_ne!(k_none, k_a);
    assert_ne!(k_none, k_empty);
    assert_ne!(k_a, k_b);
    assert_ne!(k_a, k_exact);
    assert_ne!(k_a.to_cache_key(), k_b.to_cache_key());
    assert_ne!(k_a.to_cache_key(), k_exact.to_cache_key());

    let sample = ExpandedMeshArtifact {
        cs_dxil: vec![1, 2, 3, 4, 5, 6],
        vs_dxil: vec![7, 8, 9, 10],
        ps_dxil: None,
        cs_bindings: ExpandedCsBindings {
            user_data_dwords: 12,
            user_data_reg: 3,
            root_cbvs: vec![0, 1],
            root_srvs: vec![2],
            root_uavs: vec![4],
            static_samplers: vec![StaticSampler {
                filter: 0x15,
                address: [1, 1, 1],
                mip_lod_bias: -0.5,
                max_anisotropy: 8,
                comparison: 0,
                border: 0,
                min_lod: 0.0,
                max_lod: 10.0,
            }],
            global_samplers_mask: 0x5,
        },
        max_vertices: 128,
        max_primitives: 64,
        threads_per_group: 128,
        record_bytes_per_group: 4096,
    };

    let before = legacy_expanded_counts();
    let cold = legacy_expanded_disk_cached_in(&cache, &k_a, || Ok(sample.clone())).unwrap();
    assert_eq!(cold.cs_dxil, sample.cs_dxil);
    assert_eq!(cold.vs_dxil, sample.vs_dxil);
    assert!(cold.ps_dxil.is_none());
    assert_eq!(legacy_expanded_counts(), (before.0, before.1 + 1));

    cache.wait_for_writes_for_test();
    let warm = legacy_expanded_disk_cached_in(&cache, &k_a, || {
        panic!("warm ExpandedMesh lookup must hit disk cache")
    })
    .unwrap();
    assert_eq!(warm.cs_dxil, sample.cs_dxil);
    assert_eq!(warm.vs_dxil, sample.vs_dxil);
    assert!(warm.ps_dxil.is_none());
    assert_eq!(warm.cs_bindings.user_data_dwords, 12);
    assert_eq!(warm.cs_bindings.user_data_reg, 3);
    assert_eq!(warm.cs_bindings.root_cbvs, vec![0, 1]);
    assert_eq!(warm.cs_bindings.root_srvs, vec![2]);
    assert_eq!(warm.cs_bindings.root_uavs, vec![4]);
    assert_eq!(warm.cs_bindings.static_samplers.len(), 1);
    assert_eq!(warm.cs_bindings.global_samplers_mask, 0x5);
    assert_eq!(warm.max_vertices, 128);
    assert_eq!(warm.max_primitives, 64);
    assert_eq!(warm.threads_per_group, 128);
    assert_eq!(warm.record_bytes_per_group, 4096);
    assert_eq!(legacy_expanded_counts(), (before.0 + 1, before.1 + 1));

    let mut bad = encode_legacy_expanded(&sample);
    bad[0] ^= 0xFF;
    assert!(decode_legacy_expanded(&bad).is_none());
    let mut trunc = encode_legacy_expanded(&sample);
    trunc.pop();
    assert!(decode_legacy_expanded(&trunc).is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(test)]
#[path = "../../larp-shader/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use larp_shader::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-shader-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir).expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            emit::differs_by_diagnostics(container),
            &emit::rules_for(container),
            container,
            translate,
        )
        .expect("load shader translation")
        .0
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");
    cache.wait_for_writes_for_test();

    let cache = Cache::open(&dir).expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

#[cfg(test)]
#[test]
fn mix_program_tags_ignores_heat_haze() {
    let base = [0x42u8; 32];
    let container = b"PS_EarlyComposite_HeatHaze";
    let with_haze = larp_shader::emit::Strips {
        heat_haze: true,
        ..larp_shader::emit::Strips::default()
    };
    assert_eq!(
        mix_program_tags(base, container, larp_shader::emit::Strips::default()),
        mix_program_tags(base, container, with_haze)
    );
    let vig = larp_shader::emit::Strips {
        vignette: true,
        heat_haze: false,
        ..larp_shader::emit::Strips::default()
    };
    let vig_haze = larp_shader::emit::Strips {
        vignette: true,
        heat_haze: true,
        ..larp_shader::emit::Strips::default()
    };
    assert_eq!(
        mix_program_tags(base, container, vig),
        mix_program_tags(base, container, vig_haze)
    );
    assert_ne!(
        mix_program_tags(base, container, larp_shader::emit::Strips::default()),
        mix_program_tags(base, container, vig)
    );
}

#[cfg(test)]
#[test]
fn postfx_scoped_digest_only_keys_stripped_programs() {
    assert_eq!(FORMAT_VERSION, 6);
    assert_eq!(source_split_counts(), (larp_shader::CORE_SOURCE_FILES, larp_shader::PATCH_SCOPED_FILES.len()));
    assert_eq!(larp_shader::CORE_SOURCE_FILES, 94);
    assert_eq!(larp_shader::PATCH_SCOPED_FILES.len(), 33);
    assert!(larp_shader::scoped_digest("emit/postfx.rs").is_some());

    let base = [0x42u8; 32];
    let container = b"PS_Composite_Test";
    let d1 = [0x11u8; 32];
    let d2 = [0x22u8; 32];
    let none = larp_shader::emit::Strips::default();
    let haze_only = larp_shader::emit::Strips {
        heat_haze: true,
        ..none
    };
    let vig = larp_shader::emit::Strips {
        vignette: true,
        ..none
    };

    assert_eq!(
        mix_program_tags_with_postfx(base, container, none, d1),
        mix_program_tags_with_postfx(base, container, none, d2),
        "default non-stripped shaders must ignore emit/postfx.rs digest edits"
    );
    assert_eq!(
        mix_program_tags_with_postfx(base, container, haze_only, d1),
        mix_program_tags_with_postfx(base, container, haze_only, d2),
        "heat_haze-only strips must ignore emit/postfx.rs digest edits"
    );
    assert_ne!(
        mix_program_tags_with_postfx(base, container, vig, d1),
        mix_program_tags_with_postfx(base, container, vig, d2),
        "active postfx strips must invalidate when emit/postfx.rs digest changes"
    );
}

#[cfg(test)]
#[test]
fn console_layout_cache_ids_are_distinct_and_backward_compatible() {
    assert_eq!(shader_cache_id(false, false, false), "shader.dxil");
    assert_eq!(shader_cache_id(false, true, false), "shader-s0.dxil");
    assert_eq!(shader_cache_id(true, false, false), "shader-lists.dxil");
    assert_eq!(shader_cache_id(true, true, false), "shader-lists-s0.dxil");

    let mut seen = std::collections::HashSet::new();
    for with_lists in [false, true] {
        for force_space0 in [false, true] {
            for console_layout in [false, true] {
                let id = shader_cache_id(with_lists, force_space0, console_layout);
                assert!(seen.insert(id), "duplicate cache id {id}");
                if console_layout {
                    assert!(id.contains("-console"), "console layout must separate cache key: {id}");
                }
            }
        }
    }
    assert_eq!(seen.len(), 8);
}
