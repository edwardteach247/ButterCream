//! Best-effort idle-priority maintenance after a clean startup checkpoint
//! (`01-vodka` `cache_gc.rs`). No directory walk, payload read, or delete runs
//! on the writer or progress thread.
//!
//! Refuses partial manifest unions, deletes strictly by handle with
//! `FILE_FLAG_OPEN_REPARSE_POINT` (never following symlinks), tracks verified
//! graphics blobs via `VICGFX01`, and prunes only `VSH1..VSH4` shader files
//! (never `VSH5`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Read;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Once, OnceLock, RwLock};
use std::time::{Duration, SystemTime};

use windows_sys::Win32::Foundation::GENERIC_READ;
use windows_sys::Win32::Storage::FileSystem::{
    DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_INFO, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FileDispositionInfo, SetFileInformationByHandle,
};

type Key = [u8; 16];
/// Actual manifest decoder callback (digest, identity, and ordering checks).
pub type Decode = fn(&[u8], &[u8; 32]) -> Option<HashMap<Key, Key>>;
pub type Publish = fn(&Path, &[u8]) -> std::io::Result<()>;
type GcResult<T> = Result<T, &'static str>;

/// Fast non-cryptographic hasher for fixed 16-byte BLAKE3-derived cache keys.
#[derive(Default)]
pub(crate) struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 16 {
            let lo = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            self.0 = lo ^ hi.rotate_left(17);
        } else {
            for &b in bytes {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
}

type KeySet = HashSet<Key, BuildHasherDefault<KeyHasher>>;

/// Indexed metadata for a persisted graphics pipeline binary entry (`W20C-9`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryMeta {
    /// Entry byte size when known (`0` when loaded from legacy key-only `VICGFX01`).
    pub size: u64,
    /// Whether the entry belongs to the current live retained manifest union.
    pub live: bool,
}

/// O(1) in-memory hash index (`binaries_by_key`) backed cleanly by the persisted
/// `VICGFX01` graphics-history file (`gc-graphics-v1.bin`) so GC checks and lookups
/// avoid linearly scanning up to `MAX_HISTORY` (2,000,000) entries.
#[derive(Debug, Default)]
pub(crate) struct CacheGcIndex {
    pub(crate) binaries_by_key: HashMap<Key, BinaryMeta, BuildHasherDefault<KeyHasher>>,
}

impl CacheGcIndex {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            binaries_by_key: HashMap::with_capacity_and_hasher(cap, Default::default()),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.binaries_by_key.len()
    }

    #[inline]
    pub(crate) fn contains_key(&self, key: &Key) -> bool {
        self.binaries_by_key.contains_key(key)
    }

    #[inline]
    pub(crate) fn get(&self, key: &Key) -> Option<&BinaryMeta> {
        self.binaries_by_key.get(key)
    }

    #[inline]
    pub(crate) fn insert(&mut self, key: Key, meta: BinaryMeta) {
        self.binaries_by_key.insert(key, meta);
    }

    #[inline]
    pub(crate) fn remove(&mut self, key: &Key) -> Option<BinaryMeta> {
        self.binaries_by_key.remove(key)
    }

    #[inline]
    pub(crate) fn is_subset_of(&self, live: &KeySet) -> bool {
        self.binaries_by_key.keys().all(|k| live.contains(k))
    }

    #[inline]
    pub(crate) fn same_keys(&self, other: &Self) -> bool {
        self.binaries_by_key.len() == other.binaries_by_key.len()
            && self
                .binaries_by_key
                .keys()
                .all(|k| other.binaries_by_key.contains_key(k))
    }

    pub(crate) fn from_live(live: &KeySet) -> Self {
        let mut idx = Self::with_capacity(live.len());
        let prev = global_index().read().unwrap_or_else(|e| e.into_inner());
        for &key in live {
            let prev_size = prev.get(&key).map_or(0, |m| m.size);
            idx.insert(key, BinaryMeta { size: prev_size, live: true });
        }
        idx
    }

    pub(crate) fn load_persisted(path: &Path) -> GcResult<Self> {
        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(_) => return Err("unreadable graphics history"),
        };
        if !ordinary(&meta) || !meta.is_file() || meta.len() > (MAX_HISTORY * 16 + 40) as u64 {
            return Err("unexpected graphics history type or size");
        }
        let bytes = fs::read(path).map_err(|_| "unreadable graphics history")?;
        let (body, digest) = bytes
            .split_last_chunk::<32>()
            .ok_or("truncated graphics history")?;
        let (keys, tail) = body
            .strip_prefix(HISTORY_TAG)
            .ok_or("unknown graphics history format")?
            .as_chunks::<16>();
        if !tail.is_empty() || blake3::hash(body).as_bytes() != digest {
            return Err("damaged graphics history");
        }
        let mut idx = Self::with_capacity(keys.len());
        for &key in keys {
            idx.insert(key, BinaryMeta::default());
        }
        Ok(idx)
    }

    pub(crate) fn save_persisted(&self, path: &Path, publish: Publish) -> GcResult<()> {
        if self.binaries_by_key.len() > MAX_HISTORY {
            return Err("graphics history too large");
        }
        let mut bytes = Vec::with_capacity(40 + 16 * self.binaries_by_key.len());
        bytes.extend_from_slice(HISTORY_TAG);
        for key in self.binaries_by_key.keys() {
            bytes.extend_from_slice(key);
        }
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        publish(path, &bytes).map_err(|_| "unable to publish graphics history")
    }
}

static BINARY_INDEX: OnceLock<RwLock<CacheGcIndex>> = OnceLock::new();

fn global_index() -> &'static RwLock<CacheGcIndex> {
    BINARY_INDEX.get_or_init(|| RwLock::new(CacheGcIndex::default()))
}

/// O(1) lookup against the persisted `binaries_by_key` cache GC index.
pub fn lookup_binary(key: &[u8; 16]) -> Option<BinaryMeta> {
    global_index()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(key)
        .copied()
}

/// Number of entries currently indexed in `binaries_by_key`.
pub fn indexed_binary_count() -> usize {
    global_index()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .len()
}

/// Inserts or updates `key` in the in-memory `binaries_by_key` index in O(1).
pub fn note_indexed(key: [u8; 16], size: u64, live: bool) {
    let mut idx = global_index().write().unwrap_or_else(|e| e.into_inner());
    let merged_size = if size > 0 {
        size
    } else {
        idx.get(&key).map_or(0, |m| m.size)
    };
    idx.insert(key, BinaryMeta { size: merged_size, live });
}

/// Bulk-seeds `binaries_by_key` from startup on-disk blob discovery under one lock.
pub fn note_indexed_batch<'a>(keys: impl IntoIterator<Item = &'a [u8; 16]>) {
    let mut idx = global_index().write().unwrap_or_else(|e| e.into_inner());
    for &key in keys {
        if !idx.contains_key(&key) {
            idx.insert(key, BinaryMeta { size: 0, live: true });
        }
    }
}

/// Bulk-seeds `binaries_by_key` with known byte sizes (e.g. `PackVault` startup
/// index) under a single write lock, preserving any existing non-zero size when
/// `size == 0`.
pub fn note_indexed_batch_with_sizes(entries: impl IntoIterator<Item = ([u8; 16], u64)>) {
    let mut idx = global_index().write().unwrap_or_else(|e| e.into_inner());
    for (key, size) in entries {
        let merged_size = if size > 0 {
            size
        } else {
            idx.get(&key).map_or(0, |m| m.size)
        };
        idx.insert(key, BinaryMeta { size: merged_size, live: true });
    }
}

/// Removes `key` from the in-memory `binaries_by_key` index in O(1).
pub fn notify_removed(key: &[u8; 16]) {
    global_index()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .remove(key);
}

fn grace(enabled: Option<&str>, days: Option<&str>) -> Option<Duration> {
    if enabled.is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|w| v.trim().eq_ignore_ascii_case(w))
    }) {
        return None;
    }
    let days = days.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(7);
    Some(Duration::from_secs(days.checked_mul(86400)?))
}

static GRACE: LazyLock<Option<Duration>> = LazyLock::new(|| {
    grace(
        std::env::var("LARP_CACHE_GC").ok().as_deref(),
        std::env::var("LARP_CACHE_GC_GRACE_DAYS").ok().as_deref(),
    )
});
static DRAINED: AtomicBool = AtomicBool::new(false);
static START: Once = Once::new();

pub fn startup_drained() -> bool {
    DRAINED.store(true, Ordering::Release);
    GRACE.is_some()
}

pub fn ready() -> bool {
    DRAINED.load(Ordering::Acquire) && GRACE.is_some() && !START.is_completed()
}

struct BgPriorityGuard {
    #[cfg(windows)]
    prev_priority: i32,
}

impl BgPriorityGuard {
    fn enter() -> Option<Self> {
        #[cfg(windows)]
        unsafe {
            use windows::Win32::System::Threading::{
                GetCurrentThread, GetThreadPriority, SetThreadPriority,
                THREAD_MODE_BACKGROUND_BEGIN, THREAD_PRIORITY, THREAD_PRIORITY_IDLE,
            };
            let thread = GetCurrentThread();
            let prev_priority = GetThreadPriority(thread);
            if SetThreadPriority(thread, THREAD_PRIORITY_IDLE).is_err()
                || SetThreadPriority(thread, THREAD_MODE_BACKGROUND_BEGIN).is_err()
            {
                if prev_priority != i32::MAX {
                    let _ = SetThreadPriority(thread, THREAD_PRIORITY(prev_priority));
                }
                return None;
            }
            Some(Self { prev_priority })
        }
        #[cfg(not(windows))]
        {
            Some(Self {})
        }
    }
}

impl Drop for BgPriorityGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            use windows::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_END, THREAD_PRIORITY,
            };
            let thread = GetCurrentThread();
            let _ = SetThreadPriority(thread, THREAD_MODE_BACKGROUND_END);
            if self.prev_priority != i32::MAX {
                let _ = SetThreadPriority(thread, THREAD_PRIORITY(self.prev_priority));
            }
        }
    }
}

fn run_collection(
    path: &Path,
    grace: Duration,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
    removed: fn(&Key),
) {
    let Some(_guard) = BgPriorityGuard::enter() else {
        tracing::info!("cache gc: skipped, background priority unavailable");
        return;
    };
    let mut stats = Stats::default();
    let result = collect(path, grace, decode, publish, idle, removed, &mut stats);
    if let Err(reason) = result {
        tracing::info!(
            "cache gc: stopped, {reason} ({} blobs and {} shaders reclaimed, binaries_by_key={})",
            stats.blobs,
            stats.shaders,
            indexed_binary_count()
        );
    } else {
        tracing::info!(
            "cache gc: reclaimed {} MB across {} stale pipeline blobs and {} stale shaders (binaries_by_key={})",
            stats.bytes / 1_000_000,
            stats.blobs,
            stats.shaders,
            indexed_binary_count()
        );
    }
}

/// Schedules cache GC once startup has drained. When the unified work pool is
/// installed (`FN2-CPU.1`), polls `idle()` on the shared `TimerWheel` and runs
/// `collect` once on the unified Background tier (`0` dedicated `"cache gc"` OS
/// threads), restoring the worker's priority and I/O mode via [`BgPriorityGuard`].
/// Falls back to a standalone `THREAD_PRIORITY_IDLE` worker when unified pool is off.
pub fn schedule(
    current: &Path,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
    removed: fn(&Key),
) {
    let Some(grace) = *GRACE else { return };
    START.call_once(|| {
        let path = current.to_owned();
        if crate::gpu_decomp::global_pool::is_installed() {
            let mut ticks = 0u32;
            let scheduled = crate::gpu_decomp::global_pool::schedule_periodic(
                "cache-gc-wait",
                Duration::from_millis(500),
                move || {
                    if idle() {
                        let job_path = path.clone();
                        if !crate::gpu_decomp::global_pool::submit_bg(move || {
                            run_collection(&job_path, grace, decode, publish, idle, removed);
                        }) {
                            tracing::info!("cache gc: skipped, unified BG pool unavailable");
                        }
                        return false;
                    }
                    ticks += 1;
                    if ticks >= 60 {
                        tracing::info!(
                            "cache gc: stopped, pipeline queue or cache writes did not settle (0 blobs and 0 shaders reclaimed)"
                        );
                        return false;
                    }
                    true
                },
            );
            if scheduled {
                crate::gpu_decomp::global_pool::note_threads_avoided(1);
                tracing::info!("cache gc: routed onto shared TimerWheel + UnifiedWorkPool background tier (0 dedicated cache gc threads)");
                return;
            }
        }
        let path = current.to_owned();
        let worker = std::thread::Builder::new()
            .name("cache gc".into())
            .spawn(move || {
                let Some(_guard) = BgPriorityGuard::enter() else {
                    tracing::info!("cache gc: skipped, background priority unavailable");
                    return;
                };
                // A save can jump ahead of queued blob writes. Let them drain.
                if (0..60).any(|_| {
                    std::thread::sleep(Duration::from_millis(500));
                    idle()
                }) {
                    drop(_guard);
                    run_collection(&path, grace, decode, publish, idle, removed);
                } else {
                    tracing::info!(
                        "cache gc: stopped, pipeline queue or cache writes did not settle (0 blobs and 0 shaders reclaimed)"
                    );
                }
            });
        if let Err(error) = worker {
            tracing::info!(%error, "cache gc: could not start worker");
        }
    });
}

fn ordinary(meta: &fs::Metadata) -> bool {
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
}

fn parse_hex_prefix8(hex: &str) -> Option<[u8; 8]> {
    if hex.len() != 16 {
        return None;
    }
    let mut out = [0u8; 8];
    for (i, chunk) in hex.as_bytes().chunks_exact(2).enumerate() {
        let s = std::str::from_utf8(chunk).ok()?;
        out[i] = u8::from_str_radix(s, 16).ok()?;
    }
    Some(out)
}

// Refuse a partial union. Even one unreadable or invalid retained profile
// may be the sole owner of a blob. An empty current manifest is not proof
// that the title's graphics pipelines were successfully described.
fn live_set(current: &Path, decode: Decode, idle: fn() -> bool) -> GcResult<KeySet> {
    let mut live = KeySet::default();
    let mut found = false;
    let root = current.parent().ok_or("missing blob directory")?;
    for file in fs::read_dir(root).map_err(|_| "unreadable manifest directory")? {
        let file = file.map_err(|_| "unreadable directory entry")?;
        let name = file.file_name();
        let Some(hex) = name
            .to_str()
            .ok_or("unrecognized filename")?
            .strip_prefix("warm-manifest-v2-")
            .and_then(|n| n.strip_suffix(".bin"))
        else {
            continue;
        };
        let full_id = blake3::Hash::from_hex(hex).ok().map(|h| *h.as_bytes());
        let short_prefix = if full_id.is_none() {
            parse_hex_prefix8(hex)
        } else {
            None
        };
        if full_id.is_none() && short_prefix.is_none() {
            return Err("invalid manifest identity");
        }
        let meta = file
            .metadata()
            .map_err(|_| "unreadable manifest metadata")?;
        if !idle() {
            return Err("pipeline work resumed");
        }
        if !meta.is_file() || !ordinary(&meta) || meta.len() > 64 << 20 {
            return Err("unexpected manifest type or size");
        }
        let bytes = fs::read(file.path()).map_err(|_| "unreadable retained manifest")?;
        let identity: [u8; 32] = if let Some(id) = full_id {
            id
        } else {
            let prefix = short_prefix.unwrap();
            // ButterCream identity manifests (`warm-manifest-v2-<16hex>.bin`) store
            // 8-byte magic + 32-byte identity whose leading 8 bytes match `<16hex>`.
            if bytes.len() < 40 || bytes[8..16] != prefix[..] {
                return Err("invalid manifest identity");
            }
            bytes[8..40].try_into().map_err(|_| "invalid manifest identity")?
        };
        let entries = decode(&bytes, &identity).ok_or("invalid retained manifest")?;
        if file.path() == current {
            if entries.is_empty() {
                return Err("empty current manifest");
            }
            found = true;
        }
        live.extend(entries.into_values());
    }
    if !found {
        return Err("missing current manifest");
    }
    Ok(live)
}

// Negative evidence alone cannot distinguish an orphan from another build's
// compute PSO. Only names previously decoded from a verified graphics/mesh
// manifest qualify. This index is expendable; losing it postpones collection.
const HISTORY_TAG: &[u8; 8] = b"VICGFX01";
const MAX_HISTORY: usize = 2_000_000;

#[derive(Default)]
struct Stats {
    bytes: u64,
    blobs: usize,
    shaders: usize,
}

fn is_hex(s: &str, digits: usize) -> bool {
    s.len() == digits && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn blob_key(prefix: &str, name: &str) -> Option<Key> {
    let suffix = name.strip_suffix(".bin").unwrap_or(name);
    if !is_hex(suffix, 30) {
        return None;
    }
    let mut key = [0; 16];
    key[0] = u8::from_str_radix(prefix, 16).ok()?;
    for (i, byte) in key[1..].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&suffix[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(key)
}

fn old_shader(file: &mut File) -> bool {
    // Even an ancient VSH5 may serve another profile; only VSH1..VSH4 qualify.
    let mut magic = [0; 4];
    file.read_exact(&mut magic).is_ok() && matches!(&magic, b"VSH1" | b"VSH2" | b"VSH3" | b"VSH4")
}

fn delete_stale(
    path: &Path,
    cutoff: SystemTime,
    shader: bool,
    safe: impl Fn() -> bool,
) -> Option<u64> {
    // Delete by the same handle we validate. Never follow file links, race
    // pathname replacement, or remove a newly written VSH5 entry.
    let mut file = File::options()
        .access_mode(GENERIC_READ | DELETE)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !ordinary(&meta) || !meta.is_file() || meta.modified().ok()? >= cutoff {
        return None;
    }
    if shader {
        if !old_shader(&mut file) {
            return None;
        }
    } else {
        let mut header = [0; 16];
        file.read_exact(&mut header).ok()?;
        if &header[..8] != b"VICBLOB1"
            || meta.len() <= 32
            || u64::from_le_bytes(header[8..].try_into().ok()?) != meta.len() - 32
        {
            return None;
        }
    }
    if !safe() {
        return None;
    }
    let disposition = FILE_DISPOSITION_INFO { DeleteFile: true };
    // SAFETY: live file opened with DELETE access and correctly sized input
    // for `FileDispositionInfo`. No shared writer can replace its contents.
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            std::ptr::from_ref(&disposition).cast(),
            std::mem::size_of_val(&disposition) as u32,
        )
    };
    (ok != 0).then_some(meta.len())
}

fn collect(
    current: &Path,
    grace: Duration,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
    removed: fn(&Key),
    stats: &mut Stats,
) -> GcResult<()> {
    let root = current.parent().ok_or("missing blob directory")?;
    let cutoff = SystemTime::now()
        .checked_sub(grace)
        .ok_or("grace period out of range")?;
    let stamp = || {
        fs::symlink_metadata(root)
            .ok()
            .filter(ordinary)?
            .modified()
            .ok()
    };
    let before = stamp().ok_or("unreadable or linked blob directory")?;
    let live = live_set(current, decode, idle)?;
    let history = root.join("gc-graphics-v1.bin");
    let known = CacheGcIndex::load_persisted(&history)?;
    let check = || {
        if !idle() {
            Err("pipeline work resumed")
        } else if stamp() != Some(before) {
            Err("manifest directory changed")
        } else {
            Ok(())
        }
    };
    check()?;
    let mut next = CacheGcIndex::from_live(&live);
    if !known.is_subset_of(&live) {
        scan(
            root,
            cutoff,
            &check,
            |prefix, name| {
                let key = blob_key(prefix, name)?;
                (known.contains_key(&key) && !live.contains(&key)).then_some(key)
            },
            |key, file_len, reclaimed| {
                if let Some(bytes) = reclaimed {
                    removed(&key);
                    notify_removed(&key);
                    stats.bytes += bytes;
                    stats.blobs += 1;
                } else {
                    next.insert(key, BinaryMeta { size: file_len, live: false });
                }
            },
            false,
        )?;
    }
    check()?;
    let changed = !next.same_keys(&known);
    if changed {
        next.save_persisted(&history, publish)?;
    }
    *global_index().write().unwrap_or_else(|e| e.into_inner()) = next;
    // Shader eligibility is independent of graphics history and manifests.
    if let Some(parent) = root.parent().filter(|p| p.ends_with("pipelines")) {
        let shaders = parent.with_file_name("shaders");
        if fs::symlink_metadata(&shaders).is_ok_and(|m| ordinary(&m) && m.is_dir()) {
            scan(
                &shaders,
                cutoff,
                &|| idle().then_some(()).ok_or("pipeline work resumed"),
                |_, name| is_hex(name, 62).then_some(()),
                |_, _, reclaimed| {
                    if let Some(bytes) = reclaimed {
                        stats.bytes += bytes;
                        stats.shaders += 1;
                    }
                },
                true,
            )?;
        }
    }
    Ok(())
}

fn scan<T>(
    dir: &Path,
    cutoff: SystemTime,
    check: &impl Fn() -> GcResult<()>,
    candidate: impl Fn(&str, &str) -> Option<T>,
    mut finish: impl FnMut(T, u64, Option<u64>),
    shader: bool,
) -> GcResult<()> {
    let mut scanned = 0;
    let mut probes = 0;
    for bucket in fs::read_dir(dir).map_err(|_| "unreadable cache directory")? {
        let bucket = bucket.map_err(|_| "unreadable bucket entry")?;
        let prefix = bucket.file_name();
        let Some(prefix) = prefix.to_str().filter(|s| is_hex(s, 2)) else {
            continue;
        };
        check()?;
        if !bucket.metadata().is_ok_and(|m| m.is_dir() && ordinary(&m)) {
            continue;
        }
        for file in fs::read_dir(bucket.path()).map_err(|_| "unreadable cache bucket")? {
            let file = file.map_err(|_| "unreadable cache entry")?;
            scanned += 1;
            if scanned % 128 == 0 || probes == 8 {
                std::thread::sleep(Duration::from_millis(20));
                probes = 0;
                check()?;
            }
            let Some(key) = file.file_name().to_str().and_then(|n| candidate(prefix, n)) else {
                continue;
            };
            let mut reclaimed = None;
            let mut file_len = 0u64;
            if let Ok(m) = file.metadata()
                && ordinary(&m)
                && m.is_file()
            {
                file_len = m.len();
                if m.modified().is_ok_and(|t| t < cutoff) {
                    check()?;
                    probes += 1;
                    reclaimed = delete_stale(&file.path(), cutoff, shader, || check().is_ok());
                }
            }
            finish(key, file_len, reclaimed);
        }
    }
    check()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn opt_out_and_grace_days() {
        for disabled in ["0", " OFF ", "false", "No"] {
            assert_eq!(grace(Some(disabled), Some("0")), None);
        }
        assert_eq!(grace(None, Some("0")), Some(Duration::ZERO));
        assert_eq!(grace(None, None), Some(Duration::from_secs(7 * 86400)));
        assert_eq!(grace(None, Some("bad")), grace(None, None));
        assert_eq!(
            grace(Some("1"), Some(" 30 ")),
            Some(Duration::from_secs(30 * 86400))
        );
        assert_eq!(grace(None, Some("18446744073709551615")), None);
    }

    #[test]
    fn only_sharded_blob_names_match() {
        assert_eq!(blob_key("ff", &"ff".repeat(15)), Some([255; 16]));
        for name in [
            "warm-manifest-v2-test.bin",
            "abc.tmp",
            "index.bin",
            "unrelated",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.1.tmp",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin.bin",
        ] {
            assert!(blob_key("ff", name).is_none());
        }
    }

    #[test]
    fn old_shader_rejects_vsh5_and_accepts_vsh1_to_vsh4() {
        let dir = std::env::temp_dir().join(format!("bc_cache_gc_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (magic, expect) in [
            (b"VSH1", true),
            (b"VSH2", true),
            (b"VSH3", true),
            (b"VSH4", true),
            (b"VSH5", false),
            (b"XXXX", false),
        ] {
            let p = dir.join(format!("s_{}", std::str::from_utf8(magic).unwrap()));
            let mut f = File::create(&p).unwrap();
            f.write_all(magic).unwrap();
            f.write_all(&[0u8; 16]).unwrap();
            drop(f);
            let mut rf = File::open(&p).unwrap();
            assert_eq!(old_shader(&mut rf), expect, "{:?}", magic);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn binaries_by_key_persisted_roundtrip_and_o1_lookup() {
        let dir = std::env::temp_dir().join(format!("bc_cache_gc_idx_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("gc-graphics-v1.bin");

        let mut idx = CacheGcIndex::with_capacity(10_000);
        for i in 0u64..10_000 {
            let mut key = [0u8; 16];
            key[..8].copy_from_slice(&i.to_le_bytes());
            key[8..].copy_from_slice(&(i ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
            idx.insert(key, BinaryMeta { size: i * 16, live: i % 2 == 0 });
        }
        let probe_key = {
            let mut k = [0u8; 16];
            k[..8].copy_from_slice(&4242u64.to_le_bytes());
            k[8..].copy_from_slice(&(4242u64 ^ 0xA5A5_5A5A_1234_5678).to_le_bytes());
            k
        };
        assert_eq!(idx.get(&probe_key), Some(&BinaryMeta { size: 4242 * 16, live: true }));
        assert!(idx.contains_key(&probe_key));

        idx.save_persisted(&path, |p, bytes| fs::write(p, bytes))
            .expect("save persisted VICGFX01");
        let loaded = CacheGcIndex::load_persisted(&path).expect("load persisted VICGFX01");
        assert_eq!(loaded.len(), 10_000);
        assert!(loaded.same_keys(&idx));
        assert!(loaded.contains_key(&probe_key));

        // Removing a key updates O(1) lookup and `same_keys`.
        let mut trimmed = loaded;
        assert!(trimmed.remove(&probe_key).is_some());
        assert!(!trimmed.contains_key(&probe_key));
        assert!(!trimmed.same_keys(&idx));

        // Global lookup + note_indexed + indexed_binary_count + notify_removed stay synchronized.
        *global_index().write().unwrap() = idx;
        assert_eq!(indexed_binary_count(), 10_000);
        assert_eq!(lookup_binary(&probe_key), Some(BinaryMeta { size: 4242 * 16, live: true }));
        let extra = [0xABu8; 16];
        note_indexed(extra, 8192, true);
        assert_eq!(indexed_binary_count(), 10_001);
        assert_eq!(lookup_binary(&extra), Some(BinaryMeta { size: 8192, live: true }));
        // Batch seeding preserves existing known sizes and adds missing keys.
        let extra2 = [0xCDu8; 16];
        note_indexed_batch([&extra, &extra2]);
        assert_eq!(lookup_binary(&extra), Some(BinaryMeta { size: 8192, live: true }));
        assert_eq!(lookup_binary(&extra2), Some(BinaryMeta { size: 0, live: true }));
        // Sized batch seeding (PackVault startup) records exact byte sizes and survives `from_live`.
        let packed = [0xEFu8; 16];
        note_indexed_batch_with_sizes([(packed, 65_536), (extra, 0)]);
        assert_eq!(lookup_binary(&packed), Some(BinaryMeta { size: 65_536, live: true }));
        assert_eq!(lookup_binary(&extra), Some(BinaryMeta { size: 8192, live: true }));
        let mut live = KeySet::default();
        live.insert(packed);
        let rebuilt = CacheGcIndex::from_live(&live);
        assert_eq!(rebuilt.get(&packed), Some(&BinaryMeta { size: 65_536, live: true }));
        notify_removed(&probe_key);
        assert!(lookup_binary(&probe_key).is_none());

        // Corrupted digest is rejected cleanly.
        let mut bad = fs::read(&path).unwrap();
        bad[HISTORY_TAG.len()] ^= 0xFF;
        fs::write(&path, bad).unwrap();
        assert!(CacheGcIndex::load_persisted(&path).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
