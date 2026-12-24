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
use std::io::Read;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Once};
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
            "cache gc: stopped, {reason} ({} blobs and {} shaders reclaimed)",
            stats.blobs,
            stats.shaders
        );
    } else {
        tracing::info!(
            "cache gc: reclaimed {} MB across {} stale pipeline blobs and {} stale shaders",
            stats.bytes / 1_000_000,
            stats.blobs,
            stats.shaders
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
fn live_set(current: &Path, decode: Decode, idle: fn() -> bool) -> GcResult<HashSet<Key>> {
    let mut live = HashSet::new();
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

fn graphics_history(path: &Path) -> GcResult<HashSet<Key>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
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
    Ok(keys.iter().copied().collect())
}

fn save_history(path: &Path, known: &HashSet<Key>, publish: Publish) -> GcResult<()> {
    if known.len() > MAX_HISTORY {
        return Err("graphics history too large");
    }
    let mut bytes = Vec::with_capacity(40 + 16 * known.len());
    bytes.extend_from_slice(HISTORY_TAG);
    for key in known {
        bytes.extend_from_slice(key);
    }
    bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
    publish(path, &bytes).map_err(|_| "unable to publish graphics history")
}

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
    let known = graphics_history(&history)?;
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
    let mut next = live.clone();
    if !known.is_subset(&live) {
        scan(
            root,
            cutoff,
            &check,
            |prefix, name| {
                let key = blob_key(prefix, name)?;
                (known.contains(&key) && !live.contains(&key)).then_some(key)
            },
            |key, reclaimed| {
                if let Some(bytes) = reclaimed {
                    removed(&key);
                    stats.bytes += bytes;
                    stats.blobs += 1;
                } else {
                    next.insert(key);
                }
            },
            false,
        )?;
    }
    check()?;
    if next != known {
        save_history(&history, &next, publish)?;
    }
    // Shader eligibility is independent of graphics history and manifests.
    if let Some(parent) = root.parent().filter(|p| p.ends_with("pipelines")) {
        let shaders = parent.with_file_name("shaders");
        if fs::symlink_metadata(&shaders).is_ok_and(|m| ordinary(&m) && m.is_dir()) {
            scan(
                &shaders,
                cutoff,
                &|| idle().then_some(()).ok_or("pipeline work resumed"),
                |_, name| is_hex(name, 62).then_some(()),
                |_, reclaimed| {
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
    mut finish: impl FnMut(T, Option<u64>),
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
            if file.metadata().is_ok_and(|m| {
                ordinary(&m) && m.is_file() && m.modified().is_ok_and(|t| t < cutoff)
            }) {
                check()?;
                probes += 1;
                reclaimed = delete_stale(&file.path(), cutoff, shader, || check().is_ok());
            }
            finish(key, reclaimed);
        }
    }
    check()
}

#[cfg(test)]
pub(crate) fn test_collect(
    current: &Path,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
) -> GcResult<(usize, usize)> {
    let mut stats = Stats::default();
    collect(
        current,
        grace(None, None).unwrap(),
        decode,
        publish,
        idle,
        |_| {},
        &mut stats,
    )?;
    Ok((stats.blobs, stats.shaders))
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
}
