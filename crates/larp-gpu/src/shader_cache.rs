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

use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use larp_pipeline::cert::{Armed, Cert, CertError, CertLookup, FLAG_QUAD_MASK};
use larp_pipeline::{Cache, CacheKey};
use larp_shader::emit::{DirectConstant, HostShader, StaticSampler, StoreKind, StoreProvenance, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

/// On-disk encoding version of [`HostShader`] (`encode` / `decode` below).
/// Bump whenever the encoded layout changes instead of hashing `shader_cache.rs`
/// source text (which would unnecessarily invalidate the entire shader cache on
/// unrelated edits to lookup logic or comments).
const FORMAT_VERSION: u32 = 5;
/// Converter version for [`CacheKey`] (v1 lacked wave32 host separation; v3 covers
/// the coordinated Wave 11D+11D+ translator changes and `LRPCHK1\0` async framing).
const CACHE_VERSION: u32 = 3;
/// Separate cache key version for `LARP_CACHE_KEY_RV` neutral entries (`Mangrove` `11d`).
const VERSION_RV: u32 = 5;

/// Root-view switches omitted from the `LARP_CACHE_KEY_RV` neutral key (`11d`).
const RV_SWITCHES: [&str; 5] = [
    "LARP_ROOT_VIEWS",
    "LARP_DIRECT_CBV",
    "LARP_DIRECT_BUFFERS",
    "LARP_DIRECT_ALONE",
    "LARP_DIRECT_BUFFERS_SRV",
];
const RV_TAG: &[u8] = b"COMPILE-SPEED-1 rv-neutral key v1";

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
const QUAD_MASK_ID: &str = "shader-quad-mask.dxil";
const STORE_PROVENANCE_MAGIC: &[u8; 4] = b"STP1";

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
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Configured translated-shader cache folder, if any.
pub(crate) fn dir() -> Option<PathBuf> {
    CACHE_DIR.get().cloned()
}

/// Drains pending asynchronous shader-cache writes (bounded 2 s wait) for
/// process shutdown (`W11C-8b`).
#[allow(dead_code)]
pub(crate) fn flush() {
    if let Some(cache) = CACHE.get() {
        cache.flush();
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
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

fn host_profile_hash(omit_rv_switches: bool) -> [u8; 32] {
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
        u8::from(larp_shader::emit::host_ultra_gi_reflections()),
    ]);
    for name in larp_shader::SWITCHES {
        if *name == "LARP_HOST_NATIVE16" {
            continue;
        }
        if omit_rv_switches && RV_SWITCHES.contains(name) {
            continue;
        }
        hash.update(name.as_bytes());
        hash.update(b"=");
        if let Some(value) = std::env::var_os(name) {
            hash.update(value.as_encoded_bytes());
        }
        hash.update(&[0]);
    }
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    *hash.finalize().as_bytes()
}

fn build_hash_of(omit_rv_switches: bool) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    if omit_rv_switches {
        hash.update(RV_TAG);
    }
    for source in [larp_shader::SOURCES, env!("LARP_SHADER_CACHE_SOURCE")] {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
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

/// Mixes `hdr_join::cache_tag(hash)` and active per-program `postfx::Strips` into a
/// per-program rules digest ONLY when active for this container (zero cache impact for
/// SDR runs and non-matching shaders).
fn mix_program_tags(
    mut rules: [u8; 32],
    container: &[u8],
    applied_strips: larp_shader::emit::Strips,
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
    if applied_strips.any() {
        let mut h = blake3::Hasher::new();
        h.update(&rules);
        h.update(b"postfx_strips=");
        h.update(&[
            u8::from(applied_strips.vignette),
            u8::from(applied_strips.gradient),
            u8::from(applied_strips.dof),
            u8::from(applied_strips.heat_haze),
        ]);
        rules = *h.finalize().as_bytes();
    }
    rules
}

/// Content-addressed translation inputs digest for a single shader container
/// (used by offline `pipeline::precompile` to detect rule/postfx/HDR-join changes).
pub(crate) fn program_inputs(container: &[u8]) -> [u8; 32] {
    let _ = crate::hdr::hdr_enabled();
    let asked = crate::postfx::asked_strips();
    let applied = if asked.any() {
        larp_shader::emit::postfx_strips_for(container, asked)
    } else {
        larp_shader::emit::Strips::default()
    };
    let rules = mix_program_tags(larp_shader::emit::rules_for(container), container, applied);
    let mut h = blake3::Hasher::new();
    h.update(b"larp-program-inputs-v1\0");
    h.update(&rules);
    h.update(blake3::hash(container).as_bytes());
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
    host_shader_cached_opts(container, false)
}

/// Like [`host_shader_cached`], optionally forcing `space0` immediate samplers
/// so pre-compiled `shader-replace` DXIL files binding `s<n> space0` validate.
pub(crate) fn host_shader_cached_opts(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    if force_space0 {
        let translate = |c: &[u8]| {
            larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate(c)).map_err(|e| e.to_string())
        };
        translation(container, "shader-s0.dxil", translate)
    } else {
        let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
        translation(container, "shader.dxil", translate)
    }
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
pub(crate) fn host_shader_with_lists_cached(
    container: &[u8],
    force_space0: bool,
) -> Result<(HostShader, Option<PathBuf>), String> {
    if force_space0 {
        let translate = |c: &[u8]| {
            larp_shader::emit::with_space0_samplers(|| larp_shader::emit::translate_with_lists(c))
                .map_err(|e| e.to_string())
        };
        translation(container, "shader-lists-s0.dxil", translate)
    } else {
        let translate = |c: &[u8]| larp_shader::emit::translate_with_lists(c).map_err(|e| e.to_string());
        translation(container, "shader-lists.dxil", translate)
    }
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
        let (shader, path) = host_shader_cached_opts(container, force_space0)?;
        return Ok((shader, None, path));
    }
    let _ = crate::hdr::hdr_enabled();
    let asked = crate::postfx::asked_strips();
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
    let key = CacheKey::from_parts(id, CACHE_VERSION, &[&build()[..], &flags[..], &rules[..], container]);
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
    cached(
        cache,
        "mesh-linked.dxil",
        build(),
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
    let asked = crate::postfx::asked_strips();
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
        let (shader, path) = cached(
            cache,
            id,
            build(),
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
    cached(cache, id, build(), wave32, diagnostics, &rules, container, run_translate)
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
            word(&mut out, v);
        }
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
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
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
    let mut r = Reader(bytes);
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
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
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
    Some((
        HostShader {
            stage,
            dxil,
            user_data,
            user_data_reg,
            packed_t252,
            direct_constants,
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
