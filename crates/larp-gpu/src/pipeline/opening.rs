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
const GFX_DIRECTORY: &str = "opening-graphics-v1";
const SLOW_FILE: &str = "slow-compute-keys.txt";
const SLOW_GFX_FILE: &str = "slow-graphics-keys.txt";
const D3DSCACHE_WARM_FILE: &str = "d3dscache-warm.bin";
const D3DSCACHE_WARM_MAGIC: &[u8; 8] = b"BCW3D1\0\0";
const LAZY_COMPUTE_MAX_VRAM_BYTES: u64 = 4_608 << 20;

fn parse_bg_compute(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// A1 (`LARP_WARM_BG_GFX`, default ON; `=0` disables): keeps only observed
/// opening-scene + slow + cull + lasting graphics PSOs inside blocking `HOLD`
/// and streams the remaining cached `used` graphics PSOs in background right
/// after `finish_warm_hold()`.
pub(super) fn bg_gfx_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bg_compute(std::env::var("LARP_WARM_BG_GFX").ok().as_deref()))
}

/// Pure predicate deciding whether a cached `used` graphics PSO may skip
/// blocking `HOLD` and warm asynchronously right after `finish_warm_hold()`.
/// Only activates once `opening-graphics-v1` has recorded at least one opening
/// session (`has_opening_set = true`), keeping cull/lasting/opening/slow and
/// uncached PSOs inside `HOLD`.
pub(super) fn should_defer_gfx_to_bg(
    bg_enabled: bool,
    has_opening_set: bool,
    has_blob: bool,
    is_keep_eager: bool,
    is_cull_or_lasting: bool,
    is_offline: bool,
    holding: bool,
) -> bool {
    bg_enabled
        && has_opening_set
        && has_blob
        && !is_keep_eager
        && !is_cull_or_lasting
        && !is_offline
        && holding
}

/// Cycle 9 Lane 2 (`LARP_WARM_BG_COMPUTE`, default ON; `=0` restores
/// synchronous blocking preload of all compute PSOs inside `HOLD` on
/// `>= 16 GiB RAM` / `> 4.5 GiB VRAM` PCs).
pub(super) fn bg_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_bg_compute(std::env::var("LARP_WARM_BG_COMPUTE").ok().as_deref()))
}

/// Pure predicate deciding whether a compute PSO should skip synchronous
/// blocking `HOLD` and warm asynchronously immediately at `finish_warm_hold()`.
/// Preserves the low-RAM/low-VRAM `LARP_LAZY_COMPUTE` policy (`lazy_policy=true`)
/// untouched, keeps uncached and opening/slow compute PSOs blocking `HOLD`, and
/// respects `LARP_WARM_BG_COMPUTE=0`.
pub(super) fn should_defer_compute_to_bg(
    bg_enabled: bool,
    lazy_policy: bool,
    has_blob: bool,
    is_keep_eager: bool,
    is_offline: bool,
    holding: bool,
) -> bool {
    bg_enabled && !lazy_policy && !is_offline && holding && has_blob && !is_keep_eager
}

/// Resolves whether a non-opening compute PSO candidate counts as warm for
/// post-`HOLD` background warming. Uses exact per-PSO manifest hits whenever the
/// current build's warm manifest has matching compute entries, and falls back to
/// `vault_pipeline_count > 0` when the manifest has zero matching compute entries
/// (for example on a fresh build/settings boot over an already-warm sharded
/// `LibShardVault` / `PackVault`).
pub(super) fn bg_compute_candidate_is_warm(
    exact_hit: bool,
    exact_hits: usize,
    vault_pipeline_count: usize,
) -> bool {
    exact_hit || (exact_hits == 0 && vault_pipeline_count > 0)
}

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

fn read_slow(dir: &Path) -> HashSet<String> {
    let Ok(slow) = fs::read_to_string(dir.join(SLOW_FILE)) else {
        return HashSet::new();
    };
    slow.lines()
        .filter(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned)
        .collect()
}

fn read_keep_eager(dir: &Path) -> HashSet<String> {
    let mut keys = read(&dir.join(DIRECTORY));
    keys.extend(read_slow(dir));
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
            keys.extend(read_slow(dir));
            tracing::info!(
                opening_compute = keys.len(),
                "startup: lazy compute preload active (preloading observed opening + slow compute PSOs; LARP_LAZY_COMPUTE=0 to preload all)"
            );
        }
        keys
    });
    (!keys.is_empty()).then_some(keys)
}

/// Returns the set of compute keys that must stay blocking inside `HOLD` on
/// eager-compute hosts (`>= 16 GiB RAM` and `> 4.5 GiB VRAM`) when
/// `LARP_WARM_BG_COMPUTE` is active (`Some(empty)` when enabled but no opening
/// or slow compute keys have been recorded yet; `None` when lazy mode or `=0`).
pub(super) fn bg_keep_eager() -> Option<&'static HashSet<String>> {
    if enabled() || !bg_compute_enabled() {
        return None;
    }
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    let dir = super::blobs::dir()?;
    Some(KEYS.get_or_init(|| {
        let keys = read_keep_eager(dir);
        tracing::info!(
            keep_eager_compute = keys.len(),
            "startup: post-HOLD background compute warming active (keeping opening + slow compute PSOs in HOLD; LARP_WARM_BG_COMPUTE=0 disables)"
        );
        keys
    }))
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
    if !enabled() && !bg_compute_enabled() {
        return;
    }
    let Some(dir) = super::blobs::dir() else { return };
    let known = previous().or_else(|| bg_keep_eager().filter(|s| !s.is_empty()));
    if keys.is_empty() || known.is_some_and(|known| keys.iter().all(|key| known.contains(key))) {
        return;
    }
    let compute = keys.len();
    match write(&dir.join(DIRECTORY), keys) {
        Ok(()) => tracing::info!(compute, "startup: saved compute pipelines used in the opening scene"),
        Err(error) => tracing::warn!(%error, "startup: could not save the opening scene's compute pipelines"),
    }
}

static FRESH_SLOW: Mutex<Vec<String>> = Mutex::new(Vec::new());
static FRESH_SLOW_GFX: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn read_slow_from(dir: &Path, file: &str) -> HashSet<String> {
    let Ok(slow) = fs::read_to_string(dir.join(file)) else {
        return HashSet::new();
    };
    slow.lines()
        .filter(|k| k.len() == 32 && k.bytes().all(|b| b.is_ascii_hexdigit()))
        .map(str::to_owned)
        .collect()
}

fn read_keep_eager_graphics(dir: &Path) -> HashSet<String> {
    let mut keys = read(&dir.join(GFX_DIRECTORY));
    if !keys.is_empty() {
        keys.extend(read_slow_from(dir, SLOW_GFX_FILE));
    }
    keys
}

/// Returns the set of graphics keys that must stay blocking inside `HOLD` when
/// `LARP_WARM_BG_GFX` is active (`None` until at least one opening session has
/// been recorded into `opening-graphics-v1/`, or when disabled via `=0`).
pub(super) fn bg_keep_eager_graphics() -> Option<&'static HashSet<String>> {
    if !bg_gfx_enabled() {
        return None;
    }
    static KEYS: OnceLock<HashSet<String>> = OnceLock::new();
    let dir = super::blobs::dir()?;
    let keys = KEYS.get_or_init(|| {
        let keys = read_keep_eager_graphics(dir);
        tracing::info!(
            keep_eager_graphics = keys.len(),
            active = !keys.is_empty(),
            "startup: post-HOLD background graphics warming configured (LARP_WARM_BG_GFX=0 disables)"
        );
        keys
    });
    (!keys.is_empty()).then_some(keys)
}

pub(super) fn record_graphics(keys: Vec<String>) {
    if !bg_gfx_enabled() || keys.is_empty() {
        return;
    }
    let Some(dir) = super::blobs::dir() else { return };
    if bg_keep_eager_graphics().is_some_and(|known| keys.iter().all(|k| known.contains(k))) {
        return;
    }
    let graphics = keys.len();
    match write(&dir.join(GFX_DIRECTORY), keys) {
        Ok(()) => tracing::info!(graphics, "startup: saved graphics pipelines used in the opening scene"),
        Err(error) => tracing::warn!(%error, "startup: could not save the opening scene's graphics pipelines"),
    }
}

pub(super) fn note_slow(key: &str) {
    if previous().is_some_and(|known| !known.contains(key))
        || bg_keep_eager().is_some_and(|known| !known.contains(key))
    {
        FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()).push(key.to_owned());
    }
}

pub(super) fn note_slow_graphics(key: &str) {
    if bg_gfx_enabled()
        && bg_keep_eager_graphics().is_none_or(|known| !known.contains(key))
    {
        FRESH_SLOW_GFX.lock().unwrap_or_else(|e| e.into_inner()).push(key.to_owned());
    }
}

pub(super) fn slow_waiting() -> bool {
    !FRESH_SLOW.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || !FRESH_SLOW_GFX.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || d3dscache_warm_dirty()
}

fn append_slow_keys(dir: &Path, file: &str, queue: &Mutex<Vec<String>>, label: &str) {
    let mut keys = std::mem::take(&mut *queue.lock().unwrap_or_else(|e| e.into_inner()));
    if keys.is_empty() {
        return;
    }
    keys.sort_unstable();
    keys.dedup();
    let batch = format!("\n{}\n", keys.join("\n"));
    let result = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(file))
        .and_then(|mut f| f.write_all(batch.as_bytes()));
    if let Err(error) = result {
        queue.lock().unwrap_or_else(|e| e.into_inner()).extend(keys);
        tracing::warn!(%error, "could not save {label} pipeline keys");
    }
}

pub(super) fn save_slow() {
    let Some(dir) = super::blobs::dir() else { return };
    append_slow_keys(dir, SLOW_FILE, &FRESH_SLOW, "slow compute");
    append_slow_keys(dir, SLOW_GFX_FILE, &FRESH_SLOW_GFX, "slow graphics");
    save_d3dscache_warm();
}

// --- B4: Per-key D3DSCache warmth tracking (`d3dscache-warm.bin`) -------------

fn parse_d3dscache_warm_track(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(super) fn d3dscache_warm_track_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_d3dscache_warm_track(std::env::var("LARP_D3DSCACHE_WARM_TRACK").ok().as_deref())
    })
}

struct D3dCacheWarmState {
    bucket_hash: u64,
    file_made: u64,
    loaded: bool,
    dirty: bool,
    keys: Option<crate::host::FastSet<[u8; 16]>>,
}

static D3DSCACHE_WARM: Mutex<D3dCacheWarmState> = Mutex::new(D3dCacheWarmState {
    bucket_hash: 0,
    file_made: 0,
    loaded: false,
    dirty: false,
    keys: None,
});

fn d3dscache_warm_dirty() -> bool {
    D3DSCACHE_WARM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .dirty
}

fn encode_d3dscache_warm(bucket_hash: u64, file_made: u64, keys: &crate::host::FastSet<[u8; 16]>) -> Vec<u8> {
    let mut sorted: Vec<[u8; 16]> = keys.iter().copied().collect();
    sorted.sort_unstable();
    let mut out = Vec::with_capacity(24 + sorted.len() * 16);
    out.extend_from_slice(D3DSCACHE_WARM_MAGIC);
    out.extend_from_slice(&bucket_hash.to_le_bytes());
    out.extend_from_slice(&file_made.to_le_bytes());
    for k in sorted {
        out.extend_from_slice(&k);
    }
    out
}

fn decode_d3dscache_warm(bytes: &[u8], expected_bucket: u64, expected_made: u64) -> Option<crate::host::FastSet<[u8; 16]>> {
    let rest = bytes.strip_prefix(D3DSCACHE_WARM_MAGIC)?;
    let (b_raw, rest) = rest.split_first_chunk::<8>()?;
    let (m_raw, rest) = rest.split_first_chunk::<8>()?;
    let bucket = u64::from_le_bytes(*b_raw);
    let made = u64::from_le_bytes(*m_raw);
    if bucket != expected_bucket || made != expected_made || !rest.len().is_multiple_of(16) {
        return None;
    }
    let mut set = crate::host::FastSet::with_capacity_and_hasher(rest.len() / 16, Default::default());
    for chunk in rest.chunks_exact(16) {
        let mut key = [0u8; 16];
        key.copy_from_slice(chunk);
        set.insert(key);
    }
    Some(set)
}

/// Loads `d3dscache-warm.bin` scoped to this executable's active Windows
/// `D3DSCache` bucket `(bucket_hash, file_creation_time)` so stale entries
/// auto-reset if the user clears `D3DSCache` or moves `larp.exe`.
pub(crate) fn init_d3dscache_warm(bucket_hash: u64, file_made: u64) {
    if !d3dscache_warm_track_enabled() || bucket_hash == 0 {
        return;
    }
    let loaded_keys = super::blobs::entries_dir()
        .and_then(|dir| fs::read(dir.join(D3DSCACHE_WARM_FILE)).ok())
        .and_then(|bytes| decode_d3dscache_warm(&bytes, bucket_hash, file_made));
    let mut state = D3DSCACHE_WARM.lock().unwrap_or_else(|e| e.into_inner());
    state.bucket_hash = bucket_hash;
    state.file_made = file_made;
    state.loaded = true;
    let restored = loaded_keys.as_ref().map_or(0, |s| s.len());
    if let Some(prev) = loaded_keys {
        state.keys.get_or_insert_with(crate::host::FastSet::default).extend(prev);
    }
    tracing::info!(
        d3dscache_warm_keys = restored,
        bucket_hash = format_args!("{bucket_hash:016x}"),
        "D3DSCache per-key warmth index initialized (LARP_D3DSCACHE_WARM_TRACK=0 disables)"
    );
}

pub(super) fn is_d3dscache_warm(key: &[u8; 16]) -> bool {
    if !d3dscache_warm_track_enabled() {
        return false;
    }
    let state = D3DSCACHE_WARM.lock().unwrap_or_else(|e| e.into_inner());
    state.loaded && state.keys.as_ref().is_some_and(|s| s.contains(key))
}

pub(super) fn d3dscache_warm_count() -> usize {
    if !d3dscache_warm_track_enabled() {
        return 0;
    }
    D3DSCACHE_WARM
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .keys
        .as_ref()
        .map_or(0, |s| s.len())
}

#[inline]
fn insert_d3dscache_warm(state: &mut D3dCacheWarmState, key: [u8; 16]) -> bool {
    if state.keys.get_or_insert_with(crate::host::FastSet::default).insert(key) {
        state.dirty = true;
        true
    } else {
        false
    }
}

pub(super) fn note_d3dscache_warm(key: [u8; 16]) {
    if !d3dscache_warm_track_enabled() {
        return;
    }
    let mut state = D3DSCACHE_WARM.lock().unwrap_or_else(|e| e.into_inner());
    insert_d3dscache_warm(&mut state, key);
}

pub(super) fn save_d3dscache_warm() {
    if !d3dscache_warm_track_enabled() {
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else { return };
    let payload = {
        let mut state = D3DSCACHE_WARM.lock().unwrap_or_else(|e| e.into_inner());
        if !state.dirty || !state.loaded || state.bucket_hash == 0 {
            return;
        }
        state.dirty = false;
        let Some(ref keys) = state.keys else { return };
        encode_d3dscache_warm(state.bucket_hash, state.file_made, keys)
    };
    let tmp = dir.join(format!("{D3DSCACHE_WARM_FILE}.{}.tmp", std::process::id()));
    if fs::write(&tmp, &payload).is_ok() {
        let _ = fs::rename(&tmp, dir.join(D3DSCACHE_WARM_FILE));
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

    #[test]
    fn bg_compute_policy_defers_only_cached_non_opening_compute_outside_lazy_mode() {
        assert!(parse_bg_compute(None));
        assert!(parse_bg_compute(Some("1")));
        assert!(parse_bg_compute(Some("true")));
        assert!(!parse_bg_compute(Some("0")));
        assert!(!parse_bg_compute(Some("off")));
        assert!(!parse_bg_compute(Some("false")));
        assert!(!parse_bg_compute(Some("NO")));

        // Eligible cached non-opening compute during HOLD on eager (>4.5 GiB) host.
        assert!(should_defer_compute_to_bg(true, false, true, false, false, true));
        // Kill-switch =0.
        assert!(!should_defer_compute_to_bg(false, false, true, false, false, true));
        // Low-VRAM/RAM lazy policy keeps existing opening::previous() path untouched.
        assert!(!should_defer_compute_to_bg(true, true, true, false, false, true));
        // Uncached compute stays in HOLD.
        assert!(!should_defer_compute_to_bg(true, false, false, false, false, true));
        // Opening + slow compute keys stay blocking HOLD.
        assert!(!should_defer_compute_to_bg(true, false, true, true, false, true));
        // Offline precompile and post-HOLD skip deferral.
        assert!(!should_defer_compute_to_bg(true, false, true, false, true, true));
        assert!(!should_defer_compute_to_bg(true, false, true, false, false, false));
    }

    #[test]
    fn bg_compute_candidate_is_warm_uses_vault_fallback_only_when_manifest_empty() {
        // Fresh build/settings (empty manifest: exact_hits == 0) over a warm >4.5 GiB vault.
        assert!(bg_compute_candidate_is_warm(false, 0, 30_301));
        assert!(should_defer_compute_to_bg(
            true,
            false,
            bg_compute_candidate_is_warm(false, 0, 30_301),
            false,
            false,
            true,
        ));
        // Truly cold boot (empty manifest and empty vault): keep blocking HOLD.
        assert!(!bg_compute_candidate_is_warm(false, 0, 0));
        assert!(!should_defer_compute_to_bg(
            true,
            false,
            bg_compute_candidate_is_warm(false, 0, 0),
            false,
            false,
            true,
        ));
        // Populated manifest (exact_hits > 0): strictly trust per-PSO exact hits.
        assert!(bg_compute_candidate_is_warm(true, 10, 30_301));
        assert!(!bg_compute_candidate_is_warm(false, 10, 30_301));
        // Kill-switch =0 and low-VRAM/RAM lazy policy still refuse deferral.
        assert!(!should_defer_compute_to_bg(false, false, true, false, false, true));
        assert!(!should_defer_compute_to_bg(true, true, true, false, false, true));
    }

    #[test]
    fn read_keep_eager_reads_slow_keys_even_without_opening_dir() {
        let dir = std::env::temp_dir().join(format!("larp-opening-eager-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let slow = "c".repeat(32);
        let open = "d".repeat(32);
        fs::write(dir.join(SLOW_FILE), format!("{slow}\nnot-a-key\n")).unwrap();
        assert_eq!(read_keep_eager(&dir), HashSet::from([slow.clone()]));
        write(&dir.join(DIRECTORY), vec![open.clone()]).unwrap();
        assert_eq!(read_keep_eager(&dir), HashSet::from([slow, open]));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bg_gfx_policy_defers_only_cached_non_opening_non_cull_graphics_in_hold() {
        assert!(should_defer_gfx_to_bg(true, true, true, false, false, false, true));
        assert!(!should_defer_gfx_to_bg(false, true, true, false, false, false, true));
        assert!(!should_defer_gfx_to_bg(true, false, true, false, false, false, true));
        assert!(!should_defer_gfx_to_bg(true, true, false, false, false, false, true));
        assert!(!should_defer_gfx_to_bg(true, true, true, true, false, false, true));
        assert!(!should_defer_gfx_to_bg(true, true, true, false, true, false, true));
        assert!(!should_defer_gfx_to_bg(true, true, true, false, false, true, true));
        assert!(!should_defer_gfx_to_bg(true, true, true, false, false, false, false));
    }

    #[test]
    fn d3dscache_warm_round_trips_and_rejects_mismatched_bucket() {
        let mut set = crate::host::FastSet::default();
        let k1 = [0x11u8; 16];
        let k2 = [0x22u8; 16];
        set.insert(k1);
        set.insert(k2);
        let bytes = encode_d3dscache_warm(0xCAFE_BABE, 123_456, &set);
        let ok = decode_d3dscache_warm(&bytes, 0xCAFE_BABE, 123_456).unwrap();
        assert_eq!(ok.len(), 2);
        assert!(ok.contains(&k1) && ok.contains(&k2));
        assert!(decode_d3dscache_warm(&bytes, 0xDEAD_BEEF, 123_456).is_none());
        assert!(decode_d3dscache_warm(&bytes, 0xCAFE_BABE, 999_999).is_none());
        assert!(decode_d3dscache_warm(&bytes[..bytes.len() - 3], 0xCAFE_BABE, 123_456).is_none());
    }

    #[test]
    fn insert_d3dscache_warm_marks_dirty_only_on_new_keys() {
        let mut state = D3dCacheWarmState {
            bucket_hash: 1,
            file_made: 2,
            loaded: true,
            dirty: false,
            keys: None,
        };
        let key = [0xABu8; 16];
        assert!(insert_d3dscache_warm(&mut state, key));
        assert!(state.dirty);
        state.dirty = false;
        assert!(!insert_d3dscache_warm(&mut state, key));
        assert!(!state.dirty);
    }
}
