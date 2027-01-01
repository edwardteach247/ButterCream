// Bounded async disk writer and `LRPCHK1\0` integrity trailer adapted from
// `larpcity/larp` (`1304d86e`, GPL-3.0-or-later).

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        Self::from_parts(converter.id(), converter.version(), &[input])
    }

    pub fn from_parts(id: &str, version: u32, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(id.as_bytes());
        h.update(&[0]);
        h.update(&version.to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Maximum queued entries for the background disk writer.
/// [`PENDING_BYTES`] independently caps total queued and in-flight payload memory.
const WRITER_QUEUE_CAP: usize = 1024;
const PENDING_BYTES: usize = 32 << 20;

/// Marks an entry written by the background writer with an integrity trailer:
/// `[payload][blake3(payload): 32 bytes][INTEGRITY_TRAILER_MAGIC]`.
const INTEGRITY_TRAILER_MAGIC: &[u8; 8] = b"LRPCHK1\0";
const INTEGRITY_HASH_LEN: usize = 32;
const INTEGRITY_TRAILER_LEN: usize = INTEGRITY_HASH_LEN + INTEGRITY_TRAILER_MAGIC.len();

enum WriteJob {
    Entry {
        path: PathBuf,
        bytes: Arc<[u8]>,
        replace: bool,
    },
    Flush(SyncSender<()>),
}

/// What an on-disk entry's integrity trailer says about its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Integrity {
    /// Trailer matched and was stripped; `bytes` holds only the payload.
    Verified,
    /// No trailer: legacy entry from a build that synced raw bytes before renaming.
    Legacy,
    /// Trailer magic present, but BLAKE3 digest did not match the payload.
    Corrupt,
}

/// Checks and strips the integrity trailer in place without copying the payload.
fn verify_trailer(bytes: &mut Vec<u8>) -> Integrity {
    let len = bytes.len();
    if len < INTEGRITY_TRAILER_LEN || !bytes.ends_with(INTEGRITY_TRAILER_MAGIC) {
        return Integrity::Legacy;
    }
    let payload_len = len - INTEGRITY_TRAILER_LEN;
    let stored = &bytes[payload_len..payload_len + INTEGRITY_HASH_LEN];
    if blake3::hash(&bytes[..payload_len]).as_bytes()[..] != *stored {
        return Integrity::Corrupt;
    }
    bytes.truncate(payload_len);
    Integrity::Verified
}

fn integrity_trailer(payload: &[u8]) -> [u8; INTEGRITY_TRAILER_LEN] {
    let mut trailer = [0u8; INTEGRITY_TRAILER_LEN];
    trailer[..INTEGRITY_HASH_LEN].copy_from_slice(blake3::hash(payload).as_bytes());
    trailer[INTEGRITY_HASH_LEN..].copy_from_slice(INTEGRITY_TRAILER_MAGIC);
    trailer
}

enum DiskRead<T> {
    Hit(T),
    Missing,
    Unusable,
    Corrupt,
}

#[derive(Debug, Default)]
struct Pending {
    entries: HashMap<PathBuf, Arc<[u8]>>,
    bytes: usize,
}

#[derive(Debug)]
struct CacheInner {
    root: PathBuf,
    pending: Arc<Mutex<Pending>>,
    writer: OnceLock<Option<SyncSender<WriteJob>>>,
    dropped_writes: AtomicU64,
    warned_drop: AtomicBool,
    corrupt_reads: AtomicU64,
    warned_corrupt: AtomicBool,
}

impl CacheInner {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            pending: Arc::default(),
            writer: OnceLock::new(),
            dropped_writes: AtomicU64::new(0),
            warned_drop: AtomicBool::new(false),
            corrupt_reads: AtomicU64::new(0),
            warned_corrupt: AtomicBool::new(false),
        }
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    inner: Arc<CacheInner>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            inner: Arc::new(CacheInner::new(root)),
        })
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.0.to_hex();
        self.inner.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Best-effort bounded drain (2 s) for process exit. Never blocks on a stalled writer.
    pub fn flush(&self) {
        self.flush_for(Duration::from_secs(2));
    }

    /// Converted entries dropped before reaching the background writer (queue full,
    /// memory budget spent, or writer thread unavailable).
    pub fn dropped_writes(&self) -> u64 {
        self.inner.dropped_writes.load(Ordering::Relaxed)
    }

    /// Disk entries whose `LRPCHK1\0` integrity trailer did not match their payload.
    pub fn corrupt_reads(&self) -> u64 {
        self.inner.corrupt_reads.load(Ordering::Relaxed)
    }

    /// Verifies and strips a trailing `LRPCHK1\0` integrity trailer in place.
    /// Returns `true` for verified framed payloads and legacy untagged payloads,
    /// or `false` (leaving `bytes` untouched) when the trailer digest mismatches.
    pub fn verify_and_strip(bytes: &mut Vec<u8>) -> bool {
        verify_trailer(bytes) != Integrity::Corrupt
    }

    /// Reads `path` from the pending async write buffer or disk, verifying and
    /// stripping any `LRPCHK1\0` trailer (while remaining compatible with legacy
    /// untagged files). Returns `None` if missing, unreadable, or corrupt.
    pub fn read_verified(&self, path: &Path) -> Option<Vec<u8>> {
        if let Some(arc) = self
            .inner
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .get(path)
            .cloned()
        {
            return Some(arc.to_vec());
        }
        let mut bytes = std::fs::read(path).ok()?;
        if verify_trailer(&mut bytes) == Integrity::Corrupt {
            self.note_corrupt_read(path);
            return None;
        }
        Some(bytes)
    }

    /// Enqueues `output` to be written at `path` by the bounded background writer
    /// with an `LRPCHK1\0` integrity trailer (no blocking `sync_data()`).
    pub fn store_at_async(&self, path: &Path, output: Vec<u8>, replace: bool) {
        self.enqueue_write(path.to_path_buf(), output, replace);
    }

    /// Test barrier across crates waiting for prior background write attempts.
    /// Never use on the exit path.
    #[doc(hidden)]
    pub fn wait_for_writes_for_test(&self) {
        let sender = self
            .inner
            .writer
            .get()
            .and_then(Option::as_ref)
            .expect("cache writer");
        let (tx, rx) = sync_channel(1);
        sender.send(WriteJob::Flush(tx)).expect("queue write barrier");
        rx.recv().expect("writer acknowledged prior jobs");
    }

    /// Atomically writes raw `output` to `path` (write + sync_data + rename so
    /// direct file readers never see partial output). Transient Windows
    /// AV/sharing rename collisions degrade cleanly with a warning instead of
    /// failing callers. Use [`Self::store_at_async`] or
    /// [`Self::get_or_insert_with`] for the framed, non-blocking writer path.
    pub fn store_at(&self, path: &Path, output: &[u8]) -> Result<()> {
        if let Err(e) = self.store_at_inner(path, output) {
            if is_transient_rename_error(&e) {
                tracing::warn!(
                    error = %e,
                    path = %path.display(),
                    "cache: transient rename collision; continuing in-memory without failing write"
                );
                return Ok(());
            }
            return Err(e.into());
        }
        Ok(())
    }

    fn store_at_inner(&self, path: &Path, output: &[u8]) -> std::io::Result<()> {
        let _zone = larp_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        let (tmp, mut file) = create_tempfile_in(dir)?;
        let written = file.write_all(output).and_then(|()| file.sync_data());
        drop(file);
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        publish_staging(&tmp, path, false)
    }

    /// Returns a cached value for `key` (pending in-memory write or verified disk
    /// read, accepting legacy untagged files) or computes `(value, encoded_bytes)`
    /// once, returning `value` immediately while persisting `encoded_bytes` with
    /// an `LRPCHK1\0` integrity trailer on the bounded background writer.
    /// Returns `(value, hit)`.
    pub fn get_or_insert_with<T>(
        &self,
        key: &CacheKey,
        decode: impl Fn(&[u8]) -> Option<T>,
        convert: impl FnOnce() -> Result<(T, Vec<u8>)>,
    ) -> Result<(T, bool)> {
        let path = self.path_for(key);
        let try_pending = || -> Option<T> {
            let arc = self
                .inner
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entries
                .get(&path)
                .cloned()?;
            decode(&arc)
        };
        let read_disk = || -> DiskRead<T> {
            match std::fs::read(&path) {
                Ok(mut bytes) => {
                    if verify_trailer(&mut bytes) == Integrity::Corrupt {
                        return DiskRead::Corrupt;
                    }
                    match decode(&bytes) {
                        Some(value) => DiskRead::Hit(value),
                        None => DiskRead::Unusable,
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => DiskRead::Missing,
                Err(_) => DiskRead::Unusable,
            }
        };
        {
            let _looking = larp_tracy::zone!("cache: look up");
            if let Some(value) = try_pending() {
                tracing::trace!(key = %key.0.to_hex(), "cache: pending hit");
                return Ok((value, true));
            }
            if let DiskRead::Hit(value) = read_disk() {
                tracing::trace!(key = %key.0.to_hex(), "cache: hit");
                return Ok((value, true));
            }
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = try_pending() {
            return Ok((value, true));
        }
        // Count a corrupt file once under the flight lock.
        let replace = match read_disk() {
            DiskRead::Hit(value) => return Ok((value, true)),
            DiskRead::Missing => false,
            DiskRead::Unusable => true,
            DiskRead::Corrupt => {
                self.note_corrupt_read(&path);
                true
            }
        };
        let (value, output) = convert()?;
        self.enqueue_write(path.clone(), output, replace);
        Ok((value, false))
    }

    /// Returns the cached raw output path for `input`, converting it first if needed.
    /// Keeps the raw unframed format and `sync_data()` because callers read the file directly.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let key = CacheKey::new(converter, input);
        let path = self.path_for(&key);
        let found = has_cached_file(&path);
        drop(looking);
        if found {
            tracing::trace!(converter = converter.id(), key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        {
            let flight = Flight::new(&path);
            let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
            if has_cached_file(&path) {
                return Ok(path.clone());
            }
            if is_empty_file(&path) {
                let _ = std::fs::remove_file(&path);
            }
            let output = converter
                .convert(input)
                .with_context(|| format!("converter {} v{}", converter.id(), converter.version()))?;
            self.store_at_inner(&path, &output)?;
        }
        Ok(path)
    }

    fn enqueue_write(&self, path: PathBuf, output: Vec<u8>, replace: bool) {
        let Some(sender) = self.inner.writer.get_or_init(|| spawn_writer(&self.inner)) else {
            self.note_dropped_write("no background writer thread", output.len());
            return;
        };
        let mut pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
        if !replace && pending.entries.contains_key(&path) {
            return;
        }
        if output.len() > PENDING_BYTES.saturating_sub(pending.bytes) {
            drop(pending);
            self.note_dropped_write("background writer behind, memory budget spent", output.len());
            return;
        }
        let bytes: Arc<[u8]> = output.into();
        let job = WriteJob::Entry {
            path: path.clone(),
            bytes: Arc::clone(&bytes),
            replace,
        };
        if sender.try_send(job).is_ok() {
            pending.bytes = pending.bytes.saturating_add(bytes.len());
            pending.entries.insert(path, bytes);
        } else {
            drop(pending);
            self.note_dropped_write("background writer behind, queue full", bytes.len());
        }
    }

    fn flush_for(&self, timeout: Duration) {
        let Some(Some(sender)) = self.inner.writer.get() else {
            self.report_unsaved(timeout);
            return;
        };
        let start = Instant::now();
        let (tx, rx) = sync_channel(1);
        let mut barrier = WriteJob::Flush(tx);
        loop {
            match sender.try_send(barrier) {
                Ok(()) => {
                    let _ = rx.recv_timeout(timeout.saturating_sub(start.elapsed()));
                    break;
                }
                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => break,
                Err(std::sync::mpsc::TrySendError::Full(job)) => barrier = job,
            }
            if start.elapsed() >= timeout {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.report_unsaved(timeout);
    }

    fn report_unsaved(&self, timeout: Duration) {
        let dropped = self.dropped_writes();
        let (waiting, waiting_bytes) = {
            let pending = self.inner.pending.lock().unwrap_or_else(|e| e.into_inner());
            (pending.entries.len(), pending.bytes)
        };
        if dropped == 0 && waiting == 0 {
            return;
        }
        tracing::warn!(
            "cache: {dropped} entries dropped this run (expected 0) and {waiting} entries \
             ({waiting_bytes} bytes) still waiting to be written when the wait of {} ms ended; \
             these are converted again on the next start",
            timeout.as_millis()
        );
    }

    fn note_dropped_write(&self, reason: &str, bytes: usize) {
        let dropped = self.inner.dropped_writes.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.inner.warned_drop.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                "cache: an entry of {bytes} bytes was not saved ({reason}); {dropped} dropped \
                 so far (expected 0), dropped entries are converted again on the next start \
                 (said once)"
            );
        }
    }

    fn note_corrupt_read(&self, path: &Path) {
        let corrupt = self.inner.corrupt_reads.fetch_add(1, Ordering::Relaxed) + 1;
        if !self.inner.warned_corrupt.swap(true, Ordering::Relaxed) {
            let name = path.strip_prefix(&self.inner.root).unwrap_or(path);
            tracing::warn!(
                entry = %name.display(),
                "cache: an entry on disk failed its integrity check, likely a write cut short by a \
                 crash or power loss; {corrupt} so far (expected 0), it is converted again and \
                 replaced (said once)"
            );
        }
    }
}

fn spawn_writer(inner: &CacheInner) -> Option<SyncSender<WriteJob>> {
    let (sender, rx) = sync_channel(WRITER_QUEUE_CAP);
    let pending = Arc::clone(&inner.pending);
    let spawned = std::thread::Builder::new()
        .name("larp-pipeline-cache".into())
        .spawn(move || {
            let mut warned_write_fail = false;
            for job in rx {
                match job {
                    WriteJob::Entry { path, bytes, replace } => {
                        if let Err(e) = write_entry(&path, &bytes, replace) {
                            if !warned_write_fail {
                                warned_write_fail = true;
                                tracing::warn!(
                                    error = %e,
                                    path = %path.display(),
                                    "cache: background write failed; keeping translated entries in memory (further failures suppressed)"
                                );
                            }
                        }
                        let mut state = pending.lock().unwrap_or_else(|e| e.into_inner());
                        if state.entries.get(&path).is_some_and(|cur| Arc::ptr_eq(cur, &bytes)) {
                            state.entries.remove(&path);
                        }
                        state.bytes = state.bytes.saturating_sub(bytes.len());
                    }
                    WriteJob::Flush(done) => {
                        let _ = done.send(());
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(
            error = %e,
            "cache: could not start the background writer; converted entries are not saved this run"
        );
        return None;
    }
    Some(sender)
}

fn write_entry(path: &Path, output: &[u8], replace: bool) -> Result<()> {
    if !replace && has_cached_file(path) {
        return Ok(());
    }
    let dir = path.parent().expect("hashed path has a parent");
    std::fs::create_dir_all(dir)?;
    let (tmp, mut file) = create_tempfile_in(dir)?;
    // Skip per-file `sync_data()`: the `LRPCHK1\0` BLAKE3 trailer catches torn
    // writes on subsequent loads, while zeroed pages rely on the caller's decoder.
    let written = file
        .write_all(output)
        .and_then(|()| file.write_all(&integrity_trailer(output)));
    drop(file);
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = publish_staging(&tmp, path, replace) {
        if is_transient_rename_error(&e) {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "cache: transient rename collision during background write; keeping in-memory result"
            );
            return Ok(());
        }
        return Err(e.into());
    }
    Ok(())
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        // Release our Arc under the registry lock, otherwise two departing callers
        // could both see a remaining caller and neither remove the entry.
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

fn has_cached_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn is_empty_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == 0)
}

const ERROR_ACCESS_DENIED: i32 = 5;
const ERROR_SHARING_VIOLATION: i32 = 32;
const RENAME_MAX_ATTEMPTS: usize = 5;
const RENAME_BASE_BACKOFF_MS: u64 = 4;

fn is_transient_rename_error(err: &std::io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)
    )
}

fn publish_staging_with<R, S>(
    tmp: &Path,
    path: &Path,
    replace: bool,
    mut rename_fn: R,
    mut sleep_fn: S,
) -> std::io::Result<()>
where
    R: FnMut(&Path, &Path) -> std::io::Result<()>,
    S: FnMut(Duration),
{
    let mut last_err = None;
    for attempt in 0..RENAME_MAX_ATTEMPTS {
        match rename_fn(tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                if !replace && has_cached_file(path) {
                    let _ = std::fs::remove_file(tmp);
                    return Ok(());
                }
                let transient = is_transient_rename_error(&e);
                last_err = Some(e);
                if !transient || attempt + 1 >= RENAME_MAX_ATTEMPTS {
                    break;
                }
                sleep_fn(Duration::from_millis(RENAME_BASE_BACKOFF_MS << attempt));
            }
        }
    }
    let _ = std::fs::remove_file(tmp);
    if !replace && has_cached_file(path) {
        return Ok(());
    }
    Err(last_err.expect("at least one rename attempt"))
}

fn publish_staging(tmp: &Path, path: &Path, replace: bool) -> std::io::Result<()> {
    publish_staging_with(tmp, path, replace, |from, to| std::fs::rename(from, to), std::thread::sleep)
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-process startup nonce mixed via splitmix64 to avoid temp-file
/// collisions after OS PID reuse across restarts.
fn process_nonce() -> u64 {
    static NONCE: OnceLock<u64> = OnceLock::new();
    *NONCE.get_or_init(|| {
        let mut z = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u64, |d| d.as_nanos() as u64);
        z = (z ^ (std::process::id() as u64).rotate_left(17))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}

fn current_thread_tag() -> u32 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::thread::current().id().hash(&mut h);
    h.finish() as u32
}

fn tempfile_in(dir: &Path) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nonce = process_nonce();
    let tid = current_thread_tag();
    dir.join(format!(
        ".tmp-{}-{nonce:016x}-{tid:08x}-{n}",
        std::process::id()
    ))
}

fn create_tempfile_in(dir: &Path) -> std::io::Result<(PathBuf, std::fs::File)> {
    for _ in 0..128 {
        let tmp = tempfile_in(dir);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("exhausted temporary file names in {}", dir.display()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Barrier, Condvar};

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            let root = tempfile_in(&std::env::temp_dir());
            std::fs::create_dir(&root).unwrap();
            Self(Cache {
                inner: Arc::new(CacheInner::new(root)),
            })
        }

        fn reopen(&self) -> Cache {
            Cache {
                inner: Arc::new(CacheInner::new(self.0.inner.root.clone())),
            }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.inner.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    fn framed(payload: &[u8]) -> Vec<u8> {
        let mut bytes = payload.to_vec();
        bytes.extend_from_slice(blake3::hash(payload).as_bytes());
        bytes.extend_from_slice(b"LRPCHK1\0");
        bytes
    }

    fn utf8(bytes: &[u8]) -> Option<String> {
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!flights().lock().unwrap().contains_key(&warm));
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    #[test]
    fn zero_length_entry_is_reconverted() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(input.iter().rev().copied().collect())
        });
        let key = CacheKey::new(&converter, b"torn");
        let path = cache.path_for(&key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"").unwrap();
        let published = cache.get_or_convert(&converter, b"torn").unwrap();
        assert_eq!(std::fs::read(&published).unwrap(), b"nrot");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn store_at_remains_raw_and_immediately_readable() {
        let dir = TestDir::new();
        let key = CacheKey::from_parts("test.raw", 1, &[b"k"]);
        let path = dir.0.path_for(&key);
        dir.0.store_at(&path, b"raw-bytes").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"raw-bytes");
        assert_eq!(dir.0.read_verified(&path).unwrap(), b"raw-bytes");
    }

    #[test]
    fn framed_async_round_trip_and_pending_hit() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let (sender, receiver) = sync_channel(4);
        assert!(cache.inner.writer.set(Some(sender)).is_ok());

        let key = CacheKey::from_parts("test.framed", 1, &[b"part-a", b"part-b"]);
        let (v1, hit1) = cache
            .get_or_insert_with(&key, utf8, || Ok(("hello".to_owned(), b"hello".to_vec())))
            .unwrap();
        assert_eq!((v1.as_str(), hit1), ("hello", false));
        // Still queued, not yet on disk — hits pending buffer directly.
        let path = cache.path_for(&key);
        assert!(!path.exists());
        let (v2, hit2) = cache
            .get_or_insert_with(&key, utf8, || panic!("must hit pending buffer"))
            .unwrap();
        assert_eq!((v2.as_str(), hit2), ("hello", true));
        assert_eq!(cache.read_verified(&path).unwrap(), b"hello");
        drop(receiver);

        // Live writer test on a fresh Cache handle.
        let live = dir.reopen();
        let (v3, hit3) = live
            .get_or_insert_with(&key, utf8, || Ok(("payload-one".to_owned(), b"payload-one".to_vec())))
            .unwrap();
        assert_eq!((v3.as_str(), hit3), ("payload-one", false));
        live.wait_for_writes_for_test();
        assert_eq!(live.inner.pending.lock().unwrap().bytes, 0);
        assert_eq!(std::fs::read(&path).unwrap(), framed(b"payload-one"));

        let reopened = dir.reopen();
        let (v4, hit4) = reopened
            .get_or_insert_with(&key, utf8, || panic!("must hit framed disk entry"))
            .unwrap();
        assert_eq!((v4.as_str(), hit4), ("payload-one", true));
        assert_eq!(reopened.corrupt_reads(), 0);
        assert_eq!(reopened.read_verified(&path).unwrap(), b"payload-one");
    }

    #[test]
    fn legacy_untagged_and_corrupt_trailer_handling() {
        let dir = TestDir::new();
        let legacy_key = CacheKey::from_parts("test.legacy", 1, &[b"long"]);
        let legacy_bytes = b"a legacy entry well over forty bytes long without trailer";
        let legacy_path = dir.0.path_for(&legacy_key);
        std::fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        std::fs::write(&legacy_path, legacy_bytes).unwrap();
        let (val, hit) = dir
            .0
            .get_or_insert_with(&legacy_key, utf8, || panic!("legacy entry must hit"))
            .unwrap();
        assert!(hit);
        assert_eq!(val.as_bytes(), legacy_bytes);
        assert_eq!(dir.0.corrupt_reads(), 0);

        let short_key = CacheKey::from_parts("test.legacy", 1, &[b"short"]);
        let short_path = dir.0.path_for(&short_key);
        std::fs::create_dir_all(short_path.parent().unwrap()).unwrap();
        std::fs::write(&short_path, b"LRPCHK1\0").unwrap();
        assert_eq!(dir.0.read_verified(&short_path).unwrap(), b"LRPCHK1\0");

        let corrupt_key = CacheKey::from_parts("test.corrupt", 1, &[b"bitflip"]);
        let corrupt_path = dir.0.path_for(&corrupt_key);
        std::fs::create_dir_all(corrupt_path.parent().unwrap()).unwrap();
        let mut damaged = framed(b"good-payload");
        damaged[2] ^= 0x01;
        std::fs::write(&corrupt_path, &damaged).unwrap();
        assert!(!Cache::verify_and_strip(&mut damaged.clone()));

        let calls = AtomicUsize::new(0);
        let (healed, hit_c) = dir
            .0
            .get_or_insert_with(&corrupt_key, utf8, || {
                calls.fetch_add(1, Ordering::Relaxed);
                Ok(("healed".to_owned(), b"healed".to_vec()))
            })
            .unwrap();
        assert_eq!((healed.as_str(), hit_c), ("healed", false));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(dir.0.corrupt_reads(), 1);
        dir.0.wait_for_writes_for_test();
        assert_eq!(std::fs::read(&corrupt_path).unwrap(), framed(b"healed"));
    }

    #[test]
    fn writer_queue_and_pending_bytes_drop_without_blocking() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let (sender, receiver) = sync_channel(1);
        assert!(cache.inner.writer.set(Some(sender)).is_ok());

        cache.store_at_async(Path::new("held"), vec![1; 16], false);
        cache.store_at_async(Path::new("held"), vec![1; 16], false);
        assert_eq!(cache.dropped_writes(), 0);

        cache.store_at_async(Path::new("full"), vec![2; 16], false);
        assert_eq!(cache.dropped_writes(), 1);

        let _held = receiver.try_recv().unwrap();
        cache.store_at_async(Path::new("too-big"), vec![3; PENDING_BYTES], false);
        assert_eq!(cache.dropped_writes(), 2);
        assert_eq!(cache.inner.pending.lock().unwrap().bytes, 16);

        cache.flush_for(Duration::ZERO);
        let WriteJob::Flush(ack) = receiver.try_recv().unwrap() else {
            panic!("expected flush barrier");
        };
        assert!(ack.send(()).is_err());
    }

    #[test]
    fn tempfile_names_are_unique_across_parallel_threads() {
        use std::collections::HashSet;
        let dir = Path::new("cache-tmp-test");
        let pid_prefix = format!(".tmp-{}-", std::process::id());
        let names = Mutex::new(HashSet::new());
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let names = &names;
                let pid_prefix = pid_prefix.as_str();
                scope.spawn(move || {
                    for _ in 0..16 {
                        let name = tempfile_in(dir)
                            .file_name()
                            .unwrap()
                            .to_string_lossy()
                            .into_owned();
                        assert!(name.starts_with(pid_prefix), "unexpected temp name: {name}");
                        assert!(
                            names.lock().unwrap().insert(name.clone()),
                            "duplicate temp name: {name}"
                        );
                    }
                });
            }
        });
        assert_eq!(names.into_inner().unwrap().len(), 128);
    }

    #[test]
    fn publish_staging_retries_transient_errors_and_handles_collisions() {
        assert!(is_transient_rename_error(&std::io::Error::from_raw_os_error(
            ERROR_ACCESS_DENIED
        )));
        assert!(is_transient_rename_error(&std::io::Error::from_raw_os_error(
            ERROR_SHARING_VIOLATION
        )));
        assert!(!is_transient_rename_error(&std::io::Error::from_raw_os_error(2)));

        let dir = TestDir::new();
        let root = &dir.0.inner.root;

        // Retries transient sharing violation and succeeds on 3rd attempt.
        let tmp_ok = root.join("stage-ok.tmp");
        let dst_ok = root.join("dst-ok.bin");
        std::fs::write(&tmp_ok, b"payload").unwrap();
        let mut attempts = 0usize;
        let mut sleeps = Vec::new();
        publish_staging_with(
            &tmp_ok,
            &dst_ok,
            true,
            |t, p| {
                attempts += 1;
                if attempts < 3 {
                    Err(std::io::Error::from_raw_os_error(ERROR_SHARING_VIOLATION))
                } else {
                    std::fs::rename(t, p)
                }
            },
            |d| sleeps.push(d),
        )
        .unwrap();
        assert_eq!(attempts, 3);
        assert_eq!(sleeps, [Duration::from_millis(4), Duration::from_millis(8)]);
        assert_eq!(std::fs::read(&dst_ok).unwrap(), b"payload");
        assert!(!tmp_ok.exists());

        // Concurrent winner already published `dst_peer`: collision is non-fatal.
        let tmp_peer = root.join("stage-peer.tmp");
        let dst_peer = root.join("dst-peer.bin");
        std::fs::write(&tmp_peer, b"ours").unwrap();
        std::fs::write(&dst_peer, b"winner").unwrap();
        let mut peer_sleeps = Vec::new();
        publish_staging_with(
            &tmp_peer,
            &dst_peer,
            false,
            |_, _| Err(std::io::Error::from_raw_os_error(ERROR_ACCESS_DENIED)),
            |d| peer_sleeps.push(d),
        )
        .unwrap();
        assert!(peer_sleeps.is_empty());
        assert!(!tmp_peer.exists());
        assert_eq!(std::fs::read(&dst_peer).unwrap(), b"winner");

        // Exhausted transient error removes temp file and sleeps with bounded backoff.
        let tmp_fail = root.join("stage-fail.tmp");
        let dst_fail = root.join("dst-fail.bin");
        std::fs::write(&tmp_fail, b"data").unwrap();
        let mut fail_sleeps = Vec::new();
        let err = publish_staging_with(
            &tmp_fail,
            &dst_fail,
            true,
            |_, _| Err(std::io::Error::from_raw_os_error(ERROR_ACCESS_DENIED)),
            |d| fail_sleeps.push(d),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(ERROR_ACCESS_DENIED));
        assert_eq!(
            fail_sleeps,
            [
                Duration::from_millis(4),
                Duration::from_millis(8),
                Duration::from_millis(16),
                Duration::from_millis(32),
            ]
        );
        assert!(!tmp_fail.exists());

        // Non-transient error stops immediately without sleeping.
        let tmp_perm = root.join("stage-perm.tmp");
        std::fs::write(&tmp_perm, b"data").unwrap();
        let mut perm_attempts = 0usize;
        let mut perm_sleeps = Vec::new();
        let err = publish_staging_with(
            &tmp_perm,
            &root.join("dst-perm.bin"),
            true,
            |_, _| {
                perm_attempts += 1;
                Err(std::io::Error::from_raw_os_error(2))
            },
            |d| perm_sleeps.push(d),
        )
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2));
        assert_eq!(perm_attempts, 1);
        assert!(perm_sleeps.is_empty());
        assert!(!tmp_perm.exists());

        // `write_entry` treats already-present path as non-fatal success.
        let existing = root.join("existing.bin");
        std::fs::write(&existing, b"kept").unwrap();
        write_entry(&existing, b"ignored", false).unwrap();
        assert_eq!(std::fs::read(&existing).unwrap(), b"kept");
    }
}
