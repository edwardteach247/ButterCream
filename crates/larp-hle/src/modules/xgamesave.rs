//! XGameSave: the user's game saves, kept on the host under the title's
//! data directory, next to persistent local storage (`runtime::Title::
//! saves`), never in the cache. A provider is a folder per user and
//! service configuration, a container a folder in it.
//!
//! An update is all or nothing, as documented: each one writes a complete
//! new version of the container (`v<N>.new/`, unchanged blobs hard-linked
//! from the previous version), flushed to disk, and one directory rename
//! commits it (`v<N>`); the highest committed version is the container.
//! A crash leaves the old version or the new one, never a mix; leftovers
//! are removed on sight. Deleting a container renames it away first.
//!
//! Names are exact: a version's `manifest` holds the container's name, its
//! display name and the blob names (blob `i` is the file `i`), so case,
//! characters the host forbids, reserved device names and length never
//! reach a file name. A container's folder is its name made safe (and
//! shortened) plus a hash of the exact name, so names differing only in
//! case get different folders. Offline there is no cloud copy, so nothing
//! ever needs a sync.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};

mod journal;
mod order;

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};
use super::{storage, xuser};
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// As the title (2026) asks for it; every slot it calls takes
/// the public API's arguments in the same order as under the provider's
/// own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

pub static OBJECT: Object = Object::new("game save", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

// The public API's error codes.
pub const INVALID_CONTAINER_NAME: HRESULT = 0x8083_0001_u32 as i32;
pub const NO_ACCESS: HRESULT = 0x8083_0002_u32 as i32;
pub const OUT_OF_LOCAL_STORAGE: HRESULT = 0x8083_0003_u32 as i32;
pub const UPDATE_TOO_BIG: HRESULT = 0x8083_0005_u32 as i32;
pub const QUOTA_EXCEEDED: HRESULT = 0x8083_0006_u32 as i32;
pub const BUFFER_TOO_SMALL: HRESULT = 0x8083_0007_u32 as i32;
pub const BLOB_NOT_FOUND: HRESULT = 0x8083_0008_u32 as i32;

/// Per user and title, as documented.
const QUOTA: u64 = 256 << 20;
/// What one update may write in all, as documented.
const MAX_UPDATE: usize = 16 << 20;
const MANIFEST: &str = "manifest";
/// The number of blob names in the version's manifest (u32 LE, `#5264`).
/// Not a number, so no blob file can have this name.
const BLOB_COUNT: &str = "blobs";
/// Readable part of a container's folder name, at most.
const READABLE: usize = 100;

/// Backoff schedule (~1.54 s total across 12 retries) for transient Windows AV /
/// Defender / OneDrive / Search Indexer sharing, access, or delete-pending locks
/// during heavy NVMe streaming (stays well inside `shutdown()`'s 3 s grace window).
const TRANSIENT_FS_WAITS_MS: [u64; 12] = [5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 350];

fn note_transient_fs_retry(error: &std::io::Error) {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!(
            %error,
            "game save: transient host filesystem lock; retrying after short backoff (said once)"
        );
    }
}

fn retry_transient_fs_with_waits<T>(
    waits_ms: &[u64],
    mut op: impl FnMut() -> std::io::Result<T>,
) -> std::io::Result<T> {
    let mut attempt = 0usize;
    loop {
        match op() {
            Ok(v) => return Ok(v),
            Err(e) if attempt < waits_ms.len() && is_transient_fs_err(&e) => {
                if attempt == 0 {
                    note_transient_fs_retry(&e);
                }
                let wait = waits_ms[attempt];
                attempt += 1;
                if wait > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(wait));
                }
            }
            Err(e) => return Err(e),
        }
    }
}

/// Retries a filesystem operation on transient Windows AV / OneDrive / Defender
/// sharing-violation, access-denied, or delete-pending errors (`14-minixs` / `12-funk-larp`).
fn retry_transient_fs<T>(op: impl FnMut() -> std::io::Result<T>) -> std::io::Result<T> {
    retry_transient_fs_with_waits(&TRANSIENT_FS_WAITS_MS, op)
}

fn is_transient_fs_err(e: &std::io::Error) -> bool {
    // Win32: 5=ACCESS_DENIED, 32=SHARING_VIOLATION, 33=LOCK_VIOLATION,
    // 145=DIR_NOT_EMPTY (delete-pending child under NTFS filter driver),
    // 1224=USER_MAPPED_FILE (scanner/indexer mapped view).
    matches!(e.kind(), std::io::ErrorKind::PermissionDenied)
        || matches!(e.raw_os_error(), Some(5 | 32 | 33 | 145 | 1224))
}

const TRASH_QUEUE_CAP: usize = 128;
static TRASH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TRASH_RENAMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TRASH_DELETED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TRASH_DEFERRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct TrashQueue {
    tx: Mutex<Option<std::sync::mpsc::SyncSender<PathBuf>>>,
    state: Arc<(Mutex<usize>, std::sync::Condvar)>,
}

impl TrashQueue {
    fn new(cap: usize, name: &str) -> Self {
        Self::new_with(cap, name, |p| {
            let _ = std::fs::remove_dir_all(p);
        })
    }

    fn new_with(
        cap: usize,
        name: &str,
        deleter: impl Fn(PathBuf) + Send + 'static,
    ) -> Self {
        let state = Arc::new((Mutex::new(0usize), std::sync::Condvar::new()));
        let (tx, rx) = std::sync::mpsc::sync_channel::<PathBuf>(cap);
        let worker_state = Arc::clone(&state);
        let spawned = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                for path in rx {
                    deleter(path);
                    TRASH_DELETED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let (lock, cv) = &*worker_state;
                    let mut left = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *left = left.saturating_sub(1);
                    if *left == 0 {
                        cv.notify_all();
                    }
                }
            });
        Self {
            tx: Mutex::new(spawned.is_ok().then_some(tx)),
            state,
        }
    }

    /// Enqueues an already-renamed `.trash-*` directory without blocking autosave.
    /// If the bounded queue is full or unavailable, the unique `.trash-*` sibling
    /// remains safely outside live version names for the next scan/load to reap.
    fn enqueue_trash_dir(&self, trash_path: PathBuf) -> bool {
        let tx_guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tx) = tx_guard.as_ref() else {
            TRASH_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        };
        {
            let mut left = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
            *left += 1;
        }
        match tx.try_send(trash_path) {
            Ok(()) => true,
            Err(std::sync::mpsc::TrySendError::Full(_))
            | Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                let (lock, cv) = &*self.state;
                let mut left = lock.lock().unwrap_or_else(|e| e.into_inner());
                *left = left.saturating_sub(1);
                if *left == 0 {
                    cv.notify_all();
                }
                TRASH_DEFERRED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                false
            }
        }
    }

    /// Atomically renames `path` to a unique `.trash-<pid>-<seq>` sibling so a
    /// subsequent save can reuse `path` immediately with zero name collision,
    /// then offloads recursive deletion to the bounded background worker (`W23C-6(a)`).
    fn schedule_delete(&self, path: &Path) {
        let Some(trash_path) = unique_trash_path(path) else {
            let _ = std::fs::remove_dir_all(path);
            return;
        };
        match std::fs::rename(path, &trash_path) {
            Ok(()) => {
                let renamed = TRASH_RENAMED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if renamed == 1 {
                    tracing::info!(
                        from = %path.display(),
                        to = %trash_path.display(),
                        "game save: offloaded old save directory delete to background trash worker (W23C-6(a))"
                    );
                }
                let _ = self.enqueue_trash_dir(trash_path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                let _ = std::fs::remove_dir_all(path);
            }
        }
    }

    /// Waits up to `timeout` for queued background deletions to finish.
    fn flush(&self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let (lock, cv) = &*self.state;
        let mut left = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *left > 0 {
            let now = std::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, res) = cv
                .wait_timeout(left, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            left = guard;
            if res.timed_out() && *left > 0 {
                return false;
            }
        }
        true
    }
}

fn trash_queue() -> &'static TrashQueue {
    static TRASH: std::sync::OnceLock<TrashQueue> = std::sync::OnceLock::new();
    TRASH.get_or_init(|| TrashQueue::new(TRASH_QUEUE_CAP, "xgamesave-trash"))
}

fn unique_trash_path(path: &Path) -> Option<PathBuf> {
    let pid = std::process::id();
    for _ in 0..1024 {
        let seq = TRASH_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = append_suffix(path, &format!("trash-{pid}-{seq}"));
        match std::fs::symlink_metadata(&candidate) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(candidate),
            Ok(_) => continue,
            Err(_) => return None,
        }
    }
    None
}

fn schedule_delete_dir(path: &Path) {
    trash_queue().schedule_delete(path);
}

fn enqueue_existing_trash_dir(path: PathBuf) {
    let _ = trash_queue().enqueue_trash_dir(path);
}

fn is_trash_suffix(file: &str, valid_stem: impl Fn(&str) -> bool) -> bool {
    let Some((stem, rest)) = file.rsplit_once(".trash-") else {
        return false;
    };
    let Some((pid, seq)) = rest.split_once('-') else {
        return false;
    };
    !pid.is_empty()
        && !seq.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && seq.bytes().all(|b| b.is_ascii_digit())
        && valid_stem(stem)
}

fn is_version_trash_dir(file: &str) -> bool {
    is_trash_suffix(file, |stem| version_number(stem).is_some() || is_staging_dir(stem))
}

fn is_root_trash_dir(file: &str) -> bool {
    is_trash_suffix(file, |stem| is_container_dir(stem) || is_gone_dir(stem))
}

fn remove_dir_all_if_exists(path: &Path) -> std::io::Result<()> {
    retry_transient_fs(|| match std::fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    })
}

/// Extra host-disk free-space margin required before falling back from
/// `hard_link` to a full save blob copy so NTFS metadata/journal growth
/// never produces a truncated save on a full drive (`WL2-A5`, `skuza-oss/vodka #4881`).
const COPY_SAFETY_MARGIN: u64 = 4 << 20;

fn check_copy_space(blob_bytes: u64, free: Option<u64>) -> std::io::Result<()> {
    let needed = blob_bytes.saturating_add(COPY_SAFETY_MARGIN);
    if let Some(avail) = free
        && avail < needed
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::StorageFull,
            format!(
                "insufficient disk space for save copy fallback: need {needed} bytes ({blob_bytes} + {COPY_SAFETY_MARGIN} margin), {avail} free"
            ),
        ));
    }
    Ok(())
}

fn link_or_copy_kept_with(
    from: &Path,
    to: &Path,
    free_at: impl FnOnce(&Path) -> Option<u64>,
    force_copy: bool,
) -> std::io::Result<()> {
    if !force_copy && retry_transient_fs(|| std::fs::hard_link(from, to)).is_ok() {
        return Ok(());
    }
    let blob_bytes = retry_transient_fs(|| std::fs::metadata(from))?.len();
    let probe_dir = to.parent().unwrap_or(to);
    check_copy_space(blob_bytes, free_at(probe_dir))?;
    let result = retry_transient_fs(|| {
        let _ = std::fs::remove_file(to);
        std::fs::copy(from, to).map(drop)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(to);
    }
    result
}

fn link_or_copy_kept(from: &Path, to: &Path) -> std::io::Result<()> {
    link_or_copy_kept_with(from, to, storage::disk_free, false)
}

/// Legacy zero title-ID folders that older launcher/runtime builds wrote before
/// retail `7952987A` manifest fallback (`W19Q-2E`, `01-vodka v0.9.0`).
const LEGACY_ZERO_IDS: [&str; 2] = ["00000000", "00000000-0000-0000-0000-000000000000"];

fn dir_has_any_file(dir: &Path) -> std::io::Result<bool> {
    let entries = match retry_transient_fs(|| std::fs::read_dir(dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let kind = match entry.file_type() {
            Ok(k) => k,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if kind.is_file() {
            return Ok(true);
        }
        if kind.is_dir() && dir_has_any_file(&entry.path())? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn dir_total_file_bytes(dir: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    let entries = match retry_transient_fs(|| std::fs::read_dir(dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let meta = match retry_transient_fs(|| entry.metadata()) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            total = total.saturating_add(dir_total_file_bytes(&path)?);
        }
    }
    Ok(total)
}

fn copy_tree_non_destructive(src: &Path, dst: &Path) -> std::io::Result<usize> {
    let mut copied = 0usize;
    for entry in retry_transient_fs(|| std::fs::read_dir(src))? {
        let entry = entry?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let kind = entry.file_type()?;
        if kind.is_dir() {
            if dir_has_any_file(&from)? {
                copied += copy_tree_non_destructive(&from, &to)?;
            }
        } else if kind.is_file() {
            if let Some(parent) = to.parent() {
                retry_transient_fs(|| std::fs::create_dir_all(parent))?;
            }
            if to.exists() {
                continue;
            }
            retry_transient_fs(|| std::fs::copy(&from, &to).map(drop))?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Non-destructively recovers orphaned `data/00000000` or
/// `data/00000000-0000-0000-0000-000000000000` saves into `data/7952987A/saves`
/// when the active `7952987A` save folder is empty (`W19Q-2E`).
/// Originals are NEVER deleted or modified.
fn recover_zero_id_saves(saves: &Path) -> std::io::Result<usize> {
    let Some(title_dir) = saves.parent() else {
        return Ok(0);
    };
    if !title_dir
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("7952987A"))
    {
        return Ok(0);
    }
    let Some(data_dir) = title_dir.parent() else {
        return Ok(0);
    };
    if dir_has_any_file(saves)? {
        return Ok(0);
    }
    for legacy_id in LEGACY_ZERO_IDS {
        let legacy_saves = data_dir.join(legacy_id).join("saves");
        if !dir_has_any_file(&legacy_saves)? {
            continue;
        }
        let needed = dir_total_file_bytes(&legacy_saves)?;
        check_copy_space(needed, storage::disk_free(saves))?;
        let copied = copy_tree_non_destructive(&legacy_saves, saves)?;
        if copied > 0 {
            tracing::info!(
                from = %legacy_saves.display(),
                to = %saves.display(),
                files_copied = copied,
                "game save: recovered orphaned legacy zero-ID saves into 7952987A (originals preserved)"
            );
            return Ok(copied);
        }
    }
    Ok(0)
}

/// FIFO order for synchronous access and accepted background save commits
/// (`01-vodka` `xgamesave/order.rs`): mutex never wraps disk I/O.
static SAVES: LazyLock<Arc<order::Order>> = LazyLock::new(Arc::default);
/// Per-container session-start committed version retained alongside the latest
/// version so one session's saves never wipe out the pre-session rollback point
/// (`121-cointosser` `saves.rs:34,365-371`).
static AS_IT_BEGAN: Mutex<BTreeMap<PathBuf, u64>> = Mutex::new(BTreeMap::new());
/// Containers quarantined after a Windows OS I/O error (locked/unreadable on
/// disk) so one inaccessible slot never blocks enumeration of healthy slots
/// (`121-cointosser` `saves.rs:222-267`).
static OUT_OF_REACH: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

fn is_windows_io_err(e: &std::io::Error) -> bool {
    e.raw_os_error().is_some()
}

fn note_out_of_reach(dir: &Path, e: &std::io::Error) {
    if is_windows_io_err(e) {
        OUT_OF_REACH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(dir.to_path_buf());
    }
}

fn version_of(v: &Version) -> u64 {
    v.dir
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(version_number)
        .unwrap_or(0)
}

fn readable_version(v: &Version) -> std::io::Result<()> {
    for i in 0..v.blobs.len() {
        let _ = std::fs::read(v.blob(i))?;
    }
    Ok(())
}

/// Whether version folder `version` inside container folder `dir` has a
/// readable manifest naming that container (`02-larpcity e55155691`, `#499`).
fn names_this(dir: &Path, version: &Path) -> bool {
    let Some(name) = std::fs::read(version.join(MANIFEST))
        .ok()
        .and_then(|b| parse_manifest(&b))
        .map(|mut n| n.swap_remove(0))
    else {
        return false;
    };
    let expected = container_dir(Path::new(""), &name);
    dir.file_name()
        .zip(expected.file_name())
        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
}

/// Checks whether committed version `number` inside `dir` has a valid manifest,
/// matching sentinel count, matching container folder name, and all blob files.
fn is_whole_version(dir: &Path, number: u64) -> bool {
    let path = dir.join(format!("v{number}"));
    let Ok(bytes) = std::fs::read(path.join(MANIFEST)) else {
        return false;
    };
    let Some(mut names) = parse_manifest(&bytes) else {
        return false;
    };
    let blobs = names.split_off(2);
    let Ok([name, _display]) = <[String; 2]>::try_from(names) else {
        return false;
    };
    match std::fs::read(path.join(BLOB_COUNT)) {
        Ok(count) if count == (blobs.len() as u32).to_le_bytes() => {}
        Ok(_) => return false,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return false,
    }
    let expected = container_dir(Path::new(""), &name);
    if !dir
        .file_name()
        .zip(expected.file_name())
        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
    {
        return false;
    }
    (0..blobs.len()).all(|b| std::fs::metadata(path.join(b.to_string())).is_ok_and(|m| m.is_file()))
}

/// Moves unreadable corrupt `v<n>` version directories aside to `v<n>.broken`
/// (using numbered fallback if already occupied) without ever deleting user saves.
fn set_aside_broken(dir: &Path) -> std::io::Result<u64> {
    let mut nums = Vec::new();
    for entry in retry_transient_fs(|| std::fs::read_dir(dir))? {
        let entry = entry?;
        if let Some(n) = version_number(&entry.file_name().to_string_lossy()) {
            nums.push(n);
        }
    }
    nums.sort_unstable_by(|a, b| b.cmp(a));
    for n in &nums {
        let from = dir.join(format!("v{n}"));
        let to = unused_save_path(&from, "broken")?;
        retry_transient_fs(|| std::fs::rename(&from, &to))?;
    }
    tracing::warn!(
        dir = %dir.display(),
        versions = nums.len(),
        "game save: no readable version found; moved unreadable version(s) aside to .broken (never deleted)"
    );
    Ok(nums.first().copied().unwrap_or(0))
}

/// Retains the newly committed version (`new_number`), the immediately preceding
/// version (`last`), and the session-start snapshot (`AS_IT_BEGAN`); corrupt older
/// versions are renamed aside to `.broken` rather than deleted.
fn prune_old_versions(
    dir: &Path,
    new_number: u64,
    last: u64,
    began_map: &Mutex<BTreeMap<PathBuf, u64>>,
) {
    let began = *began_map
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(dir.to_path_buf())
        .or_insert(last);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut nums = Vec::new();
    for entry in entries.flatten() {
        if let Some(n) = version_number(&entry.file_name().to_string_lossy()) {
            nums.push(n);
        }
    }
    for old in nums {
        if old >= new_number || old == last || old == began {
            continue;
        }
        let path = dir.join(format!("v{old}"));
        if is_whole_version(dir, old) {
            schedule_delete_dir(&path);
        } else if let Ok(broken) = unused_save_path(&path, "broken") {
            let _ = std::fs::rename(&path, &broken);
            tracing::warn!(
                from = %path.display(),
                to = %broken.display(),
                "game save: moved unreadable older version aside to .broken (never deleted)"
            );
        }
    }
}

fn saves_lock() -> order::Turn<'static> {
    SAVES.enter()
}

pub(crate) fn with_save_guard(f: &mut dyn FnMut()) {
    let _turn = SAVES.enter();
    f();
}

pub(super) fn flush_on_console_event() {
    if !SAVES.flush(std::time::Duration::from_secs(3)) {
        tracing::warn!("game save: console close timed out waiting for pending updates");
    }
}

/// Waits up to `timeout` for all currently accepted save commits to finish
/// without sealing admission (`WL-B14`, save-safe F10 restart helper).
#[allow(dead_code)]
pub(crate) fn wait_for_pending_saves(timeout: std::time::Duration) -> bool {
    SAVES.flush(timeout)
}

/// Splits the 4.5 s total shutdown budget (staying cleanly inside `lifecycle`'s
/// 5 s exit watchdog) so committed saves get up to 4.0 s priority and leftover
/// `.trash-*` background reaping receives only the remaining budget (<= 1.0 s).
fn shutdown_budgets(save_elapsed: std::time::Duration) -> (std::time::Duration, std::time::Duration) {
    const TOTAL_BUDGET: std::time::Duration = std::time::Duration::from_millis(4_500);
    const SAVE_GRACE: std::time::Duration = std::time::Duration::from_millis(4_000);
    const TRASH_CAP: std::time::Duration = std::time::Duration::from_millis(1_000);
    let trash_grace = TOTAL_BUDGET.saturating_sub(save_elapsed).min(TRASH_CAP);
    (SAVE_GRACE, trash_grace)
}

/// Allow accepted commits a shared grace period across orderly exit & F10
/// restart paths (`WL-B14`), prioritizing user saves over `.trash-*` reaping.
/// A stalled writer can leave a `.new` directory; the previous committed
/// version stays readable until the atomic rename publishes its replacement.
pub(crate) fn shutdown() {
    let (save_grace, _) = shutdown_budgets(std::time::Duration::ZERO);
    let started = std::time::Instant::now();
    if !SAVES.shutdown(save_grace) {
        tracing::warn!("game save: shutdown grace expired, pending updates may be lost");
    }
    let (_, trash_grace) = shutdown_budgets(started.elapsed());
    if !trash_grace.is_zero() && !trash_queue().flush(trash_grace) {
        tracing::warn!("game save: background trash drain timed out; leftover .trash-* dirs will be reaped on next launch");
    }
}

/// `name` as a file name: letters, digits, `-` and `_` stay, every other
/// byte becomes `%XX`. The result never contains a dot.
fn file_name(name: &str) -> String {
    name.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The name behind a file name from [`file_name`]; `None` for other files.
fn decode(file: &str) -> Option<String> {
    if file.contains('.') {
        return None;
    }
    let mut out = Vec::new();
    let mut bytes = file.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex = [bytes.next()?, bytes.next()?];
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return None;
            }
            out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

/// The container's folder: its name made safe, cut short, then `~` and a
/// hash of the exact name (64-bit FNV-1a, stable across builds).
fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = file_name(name);
    readable.truncate(READABLE); // ASCII only
    root.join(format!("{readable}~{hash:016x}"))
}

/// Documented: the path part (up to the last `/`) letters, digits, `_` and
/// `/`; the file part letters, digits, `_`, `.` and `-`, not empty, not
/// ending in `.`, no `..`; 256 characters at most.
fn valid_container(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= 256
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A committed version of a container.
struct Version {
    dir: PathBuf,
    /// Includes occupied newer numbers whose version could not be read.
    highest: u64,
    name: String,
    display: String,
    /// Blob names; blob `i` is the file `i`.
    blobs: Vec<String>,
    /// Validated byte lengths parallel to [`Self::blobs`] (`02-larpcity #246`).
    blob_sizes: Vec<u64>,
}

impl Version {
    fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    fn total_size(&self) -> u64 {
        self.blob_sizes
            .iter()
            .copied()
            .fold(0u64, u64::saturating_add)
    }

    fn sizes(&self) -> Vec<(String, u64)> {
        self.blobs
            .iter()
            .cloned()
            .zip(self.blob_sizes.iter().copied())
            .collect()
    }
}

/// Metadata retained once a container version has been validated so quota and
/// enumeration never reopen manifests or blobs under `SAVES` (`02-larpcity #246`).
struct Summary {
    name: String,
    dir: PathBuf,
    version_dir: PathBuf,
    display: String,
    blob_count: u32,
    total_size: u64,
}

impl Summary {
    fn from_version(dir: PathBuf, v: &Version) -> Self {
        Self {
            name: v.name.clone(),
            dir,
            version_dir: v.dir.clone(),
            display: v.display.clone(),
            blob_count: v.blobs.len() as u32,
            total_size: v.total_size(),
        }
    }
}

/// The manifest: length-prefixed strings (u32 LE): container name, display
/// name, then each blob name.
fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?;
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Appends `.suffix` directly to a path without replacing any existing extension.
fn append_suffix(base: &Path, suffix: &str) -> PathBuf {
    let mut name = base.as_os_str().to_os_string();
    name.push(".");
    name.push(suffix);
    PathBuf::from(name)
}

/// Selects an unused staging (`.new`) or deletion (`.gone`) sibling path beside
/// an abandoned directory another process holds (`59-vine-xmem ffacb300`):
/// tries `<base>.<suffix>`, `<base>.1.<suffix>`, `<base>.2.<suffix>`, ...
fn unused_save_path(base: &Path, suffix: &str) -> std::io::Result<PathBuf> {
    for attempt in 0..=u32::MAX {
        let path = if attempt == 0 {
            append_suffix(base, suffix)
        } else {
            append_suffix(base, &format!("{attempt}.{suffix}"))
        };
        match std::fs::symlink_metadata(&path) {
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(path),
            Err(e) => return Err(e),
        }
    }
    Err(std::io::ErrorKind::AlreadyExists.into())
}

/// Parses the version number from a primary (`v<N>.new`) or numbered fallback
/// (`v<N>.<attempt>.new`) staging directory name.
fn staging_version(file: &str) -> Option<u64> {
    let stem = file.strip_suffix(".new")?;
    if let Some(n) = version_number(stem) {
        return Some(n);
    }
    let (ver, attempt) = stem.rsplit_once('.')?;
    if !attempt.is_empty() && attempt.bytes().all(|b| b.is_ascii_digit()) {
        version_number(ver)
    } else {
        None
    }
}

/// Matches both primary (`v<N>.new`) and numbered fallback (`v<N>.<attempt>.new`) staging dirs.
fn is_staging_dir(file: &str) -> bool {
    staging_version(file).is_some()
}

/// Matches a quarantined all-corrupt container directory (`<container>.damaged<N>`).
fn is_damaged_dir(file: &str) -> bool {
    let Some((base, num)) = file.rsplit_once(".damaged") else {
        return false;
    };
    is_container_dir(base) && !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit())
}

/// Renames an unlocked, fully corrupt container directory aside to
/// `<slot>.damaged<N>` without ever deleting user save data (`[CLEAN-ROOM]`).
fn quarantine_damaged_slot(dir: &Path) -> Option<PathBuf> {
    let mut target = None;
    for n in 1..=u32::MAX {
        let candidate = append_suffix(dir, &format!("damaged{n}"));
        match std::fs::symlink_metadata(&candidate) {
            Ok(_) => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                target = Some(candidate);
                break;
            }
            Err(e) => {
                tracing::warn!(
                    dir = %dir.display(),
                    %e,
                    "game save: could not pick .damaged<N> quarantine path; leaving slot in place"
                );
                return None;
            }
        }
    }
    let target = target?;
    match std::fs::rename(dir, &target) {
        Ok(()) => {
            tracing::warn!(
                from = %dir.display(),
                to = %target.display(),
                "game save: all versions unreadable; renamed unlocked slot aside to .damaged<N> (never deleted)"
            );
            Some(target)
        }
        Err(e) => {
            tracing::warn!(
                dir = %dir.display(),
                %e,
                "game save: all versions unreadable, but could not rename slot aside to .damaged<N>; left in place"
            );
            None
        }
    }
}

/// Validates that `path` holds a complete, name-matching save version (manifest,
/// blob-count sentinel, and every numbered blob file). Staging-dir rescues
/// pass `require_blob_count = true` so pre-sentinel partial writes are rejected.
fn validate_version_dir(
    dir: &Path,
    path: &Path,
    waits: &[u64],
    require_blob_count: bool,
) -> std::io::Result<Option<(String, String, Vec<String>, Vec<u64>)>> {
    let manifest = match retry_transient_fs_with_waits(waits, || std::fs::read(path.join(MANIFEST))) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let Some(mut names) = parse_manifest(&manifest) else {
        return Ok(None);
    };
    let blobs = names.split_off(2);
    let Ok([name, display]) = <[String; 2]>::try_from(names) else {
        return Ok(None);
    };
    // A manifest truncated at a string boundary can still parse with fewer blob
    // names whose files exist; `blobs` (written before `manifest`, `#5264`)
    // catches torn manifests while leaving older pre-sentinel committed saves readable.
    match retry_transient_fs_with_waits(waits, || std::fs::read(path.join(BLOB_COUNT))) {
        Ok(count) if count == (blobs.len() as u32).to_le_bytes() => {}
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !require_blob_count => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let expected = container_dir(Path::new(""), &name);
    if !dir
        .file_name()
        .zip(expected.file_name())
        .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b))
    {
        return Ok(None);
    }
    // Check every blob file even if one is missing so an access error still fails closed (`#246`).
    let mut blob_sizes = Vec::with_capacity(blobs.len());
    let mut complete = true;
    for b in 0..blobs.len() {
        match retry_transient_fs_with_waits(waits, || std::fs::metadata(path.join(b.to_string()))) {
            Ok(m) if m.is_file() => blob_sizes.push(m.len()),
            Ok(_) => complete = false,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => complete = false,
            Err(e) => return Err(e),
        }
    }
    if !complete || blob_sizes.len() != blobs.len() {
        return Ok(None);
    }
    Ok(Some((name, display, blobs, blob_sizes)))
}

/// Matches both primary (`<container>.gone`) and numbered fallback (`<container>.<attempt>.gone`) dirs.
fn is_gone_dir(file: &str) -> bool {
    let Some(stem) = file.strip_suffix(".gone") else {
        return false;
    };
    if is_container_dir(stem) {
        return true;
    }
    stem.rsplit_once('.').is_some_and(|(base, attempt)| {
        is_container_dir(base)
            && !attempt.is_empty()
            && attempt.bytes().all(|b| b.is_ascii_digit())
    })
}

/// VIctory's recovery rule: establish a readable version before pruning
/// any older one. A broken newer directory keeps its number, not its priority.
fn current(dir: &Path) -> std::io::Result<Option<Version>> {
    current_inner(dir, true, &AS_IT_BEGAN)
}

fn current_no_retry(dir: &Path) -> std::io::Result<Option<Version>> {
    current_inner(dir, false, &AS_IT_BEGAN)
}

fn current_inner(
    dir: &Path,
    retry: bool,
    began_map: &Mutex<BTreeMap<PathBuf, u64>>,
) -> std::io::Result<Option<Version>> {
    let waits: &[u64] = if retry { &TRANSIENT_FS_WAITS_MS } else { &[] };
    let mut committed = Vec::new();
    let mut staged = Vec::new();
    let mut highest = 0;
    for entry in retry_transient_fs_with_waits(waits, || std::fs::read_dir(dir))? {
        let entry = entry?;
        let file = entry.file_name();
        let file = file.to_string_lossy();
        if let Some(n) = version_number(&file) {
            highest = highest.max(n);
            // Follow symlinks/junctions on save version folders (`c230027`),
            // retrying metadata on transient AV locks so a valid version is never skipped.
            match retry_transient_fs_with_waits(waits, || std::fs::metadata(entry.path())) {
                Ok(m) if m.is_dir() => committed.push(n),
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        } else if let Some(sv) = staging_version(&file) {
            staged.push((sv, entry.path()));
        } else if is_version_trash_dir(&file) {
            enqueue_existing_trash_dir(entry.path());
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    let mut found_committed: Option<(usize, u64, Version)> = None;
    for (i, &number) in committed.iter().enumerate() {
        let path = dir.join(format!("v{number}"));
        if let Some((name, display, blobs, blob_sizes)) =
            validate_version_dir(dir, &path, waits, false)?
        {
            found_committed = Some((
                i,
                number,
                Version { dir: path, highest, name, display, blobs, blob_sizes },
            ));
            break;
        }
    }

    // `[CLEAN-ROOM]` Rescue the newest intact staged `v<N>.new` (with valid manifest,
    // matching blob-count sentinel, and all blob files) before discarding leftover
    // staging directories, so a crash right before the final rename never loses a save.
    staged.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    let min_rescue = found_committed.as_ref().map(|(_, n, _)| *n);
    let mut rescued: Option<Version> = None;
    let mut stale_stages = Vec::new();
    for (sv, spath) in staged {
        if rescued.is_none() && min_rescue.is_none_or(|best| sv > best) {
            match validate_version_dir(dir, &spath, waits, true) {
                Ok(Some((name, display, blobs, blob_sizes))) => {
                    let preferred = dir.join(format!("v{sv}"));
                    let target_num = match std::fs::symlink_metadata(&preferred) {
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(sv),
                        Ok(_) => highest.checked_add(1),
                        Err(_) => None,
                    };
                    if let Some(num) = target_num {
                        let target = dir.join(format!("v{num}"));
                        match retry_transient_fs_with_waits(waits, || std::fs::rename(&spath, &target)) {
                            Ok(()) => {
                                highest = highest.max(num);
                                tracing::info!(
                                    from = %spath.display(),
                                    to = %target.display(),
                                    previous = ?min_rescue,
                                    "game save: rescued intact staged version"
                                );
                                rescued = Some(Version {
                                    dir: target,
                                    highest,
                                    name,
                                    display,
                                    blobs,
                                    blob_sizes,
                                });
                                continue;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    path = %spath.display(),
                                    %e,
                                    "game save: intact staged version could not be renamed; leaving in place"
                                );
                                continue;
                            }
                        }
                    }
                    // Could not allocate a non-colliding version dir right now; keep staged save intact.
                    continue;
                }
                Ok(None) => stale_stages.push(spath),
                Err(_) => {
                    // Temporarily unreadable staging folder: leave in place instead of deleting or hiding a healthy committed save.
                }
            }
        } else {
            stale_stages.push(spath);
        }
    }
    for stale in stale_stages {
        schedule_delete_dir(&stale);
    }

    if let Some(mut v) = rescued {
        v.highest = highest;
        return Ok(Some(v));
    }
    if let Some((i, _, v)) = found_committed {
        let began = began_map
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(dir)
            .copied();
        for old in &committed[i + 1..] {
            if Some(*old) == began {
                continue;
            }
            let old = dir.join(format!("v{old}"));
            if names_this(dir, &old) {
                schedule_delete_dir(&old);
            } else {
                // Only remove an empty leftover directory; never wipe a foreign/unreadable folder.
                let _ = std::fs::remove_dir(&old);
            }
        }
        return Ok(Some(v));
    }
    if highest == 0 {
        Ok(None)
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "no complete committed save version",
        ))
    }
}

/// The version of container `name` in `dir`; none for a missing container
/// or another name that hashes alike.
fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    match current(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// A blob of a new version: new data, or the previous version's file.
enum Source<'a> {
    Data(&'a [u8]),
    Kept(PathBuf),
}

/// Writes version `number` of the container in `dir` and commits it.
fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> std::io::Result<()> {
    retry_transient_fs(|| std::fs::create_dir_all(dir))?;
    let base = dir.join(format!("v{number}"));
    // Best-effort non-blocking cleanup of any stale primary stage; if held by a
    // scanner/backup, `unused_save_path` selects `v{N}.1.new` immediately.
    let _ = std::fs::remove_dir_all(append_suffix(&base, "new"));
    let staged = unused_save_path(&base, "new")?;
    retry_transient_fs(|| std::fs::create_dir(&staged))?;
    let write = |path: PathBuf, data: &[u8]| -> std::io::Result<()> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_WRITE_THROUGH: u32 = 0x8000_0000;
        retry_transient_fs(|| {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .custom_flags(FILE_FLAG_WRITE_THROUGH)
                .open(&path)?;
            file.write_all(data)?;
            file.sync_all()
        })
    };
    for (i, (_, source)) in blobs.iter().enumerate() {
        let path = staged.join(i.to_string());
        match source {
            Source::Data(data) => write(path, data)?,
            // Files are never changed in place, so sharing one is safe.
            Source::Kept(from) => link_or_copy_kept(from, &path)?,
        }
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    write(staged.join(BLOB_COUNT), &(names.len() as u32).to_le_bytes())?;
    write(staged.join(MANIFEST), &manifest(name, display, &names))?;
    let committed_dir = dir.join(format!("v{number}"));
    retry_transient_fs(|| std::fs::rename(&staged, &committed_dir))?;
    Ok(())
}

/// Why a folder under a provider's root is not read as a container (names only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Skip {
    NoVersion,
    NoWholeVersion,
    OldLayoutKept,
    NotConverted,
    NotASave(&'static str),
}

impl Skip {
    fn why(self) -> &'static str {
        match self {
            Skip::NoVersion => "no save version in it",
            Skip::NoWholeVersion => "no whole save version of its name",
            Skip::OldLayoutKept => "old layout, not converted (LARP_SAVE_MIGRATE=0)",
            Skip::NotConverted => "old layout, not converted",
            Skip::NotASave(why) => why,
        }
    }
}

struct Scan {
    found: Vec<Summary>,
    skipped: Vec<(String, Skip)>,
}

enum OldLayoutErr {
    NotASave(&'static str),
    Io(std::io::Error),
}

/// `LARP_SAVE_MIGRATE=0` (on by default): leave old one-file-per-blob save folders untouched (`05-larp-dilih #350`).
fn migrate_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_SAVE_MIGRATE").is_ok_and(|v| v.trim() == "0"))
}

fn say_once(folder: &str, line: impl FnOnce() -> String, warn: bool) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.iter().any(|f| f == folder) || said.len() >= 256 {
        return;
    }
    said.push(folder.to_owned());
    if warn {
        tracing::warn!("{}", line());
    } else {
        tracing::info!("{}", line());
    }
}

fn say_opened(config: &str, scan: &Scan) {
    static LAST: Mutex<String> = Mutex::new(String::new());
    const MOST: usize = 40;
    let list = |names: Vec<String>| {
        let more = names.len().saturating_sub(MOST);
        let mut text = names.into_iter().take(MOST).collect::<Vec<_>>().join(", ");
        if more > 0 {
            text.push_str(&format!(" and {more} more"));
        }
        text
    };
    let found = list(scan.found.iter().map(|s| s.name.clone()).collect());
    let mut line = format!("saves: configuration {config}: {} save slot(s) found ({found})", scan.found.len());
    if !scan.skipped.is_empty() {
        let skipped = list(scan.skipped.iter().map(|(folder, why)| format!("{folder} ({})", why.why())).collect());
        line.push_str(&format!("; {} folder(s) not read as a save: {skipped}", scan.skipped.len()));
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != line {
        tracing::info!("{line}");
        *last = line;
    }
}

fn is_container_dir(folder: &str) -> bool {
    folder.rsplit_once('~').is_some_and(|(_, hash)| hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn migration_stamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let h = rem / 3600;
    let m = (rem % 3600) / 60;
    let s = rem % 60;
    // Civil date from Unix days (Howard Hinnant algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mo <= 2 { y + 1 } else { y };
    format!("{y:04}{mo:02}{d:02}-{h:02}{m:02}{s:02}")
}

/// Scans containers under `root`, propagating the first Windows I/O error for
/// a newly locked slot fail-closed while quarantining it in `OUT_OF_REACH` so
/// subsequent scans keep healthy slots accessible (`121-cointosser` `saves.rs`,
/// `02-larpcity #246`).
fn scan_result(
    root: &Path,
    do_migrate: bool,
    checked: Option<(&Path, Option<&Version>)>,
) -> std::io::Result<Scan> {
    scan_result_with(root, do_migrate, checked, &OUT_OF_REACH)
}

fn scan_result_with(
    root: &Path,
    do_migrate: bool,
    checked: Option<(&Path, Option<&Version>)>,
    out_of_reach: &Mutex<BTreeSet<PathBuf>>,
) -> std::io::Result<Scan> {
    let mut scan = Scan { found: Vec::new(), skipped: Vec::new() };
    let mut first_err: Option<std::io::Error> = None;
    let entries = match retry_transient_fs(|| std::fs::read_dir(root)) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(scan),
        Err(e) => return Err(e),
    };
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        let is_dir = match entry.file_type() {
            Ok(t) => t.is_dir(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e),
        };
        if !is_dir {
            continue;
        }
        if is_gone_dir(&file) {
            schedule_delete_dir(&path);
        } else if is_root_trash_dir(&file) {
            enqueue_existing_trash_dir(path);
        } else if file.contains(".migrated-") || is_damaged_dir(&file) {
            // Converted old-layout and quarantined all-corrupt folders preserved as backups.
        } else if file.contains('~') {
            if let Some((checked_dir, version)) = checked
                && checked_dir == path
            {
                if let Some(v) = version {
                    scan.found.push(Summary::from_version(path, v));
                }
                continue;
            }
            let quarantined = out_of_reach
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&path);
            let look = if quarantined {
                current_no_retry(&path).and_then(|v| {
                    if let Some(ref ver) = v {
                        readable_version(ver)?;
                    }
                    Ok(v)
                })
            } else {
                current(&path)
            };
            match look {
                Ok(Some(v)) => {
                    if quarantined {
                        out_of_reach
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&path);
                    }
                    scan.found.push(Summary::from_version(path, &v));
                }
                Ok(None) => {
                    if quarantined {
                        out_of_reach
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&path);
                    }
                    scan.skipped.push((file, Skip::NoVersion));
                }
                Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                    if quarantined {
                        out_of_reach
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&path);
                    }
                    quarantine_damaged_slot(&path);
                    scan.skipped.push((file, Skip::NoWholeVersion));
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) if is_windows_io_err(&e) => {
                    tracing::warn!(
                        dir = %path.display(),
                        %e,
                        quarantined,
                        "game save: slot inaccessible (quarantined in OUT_OF_REACH)"
                    );
                    if !quarantined {
                        out_of_reach
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(path);
                        first_err = first_err.or(Some(e));
                    }
                }
                Err(e) => return Err(e),
            }
        } else {
            let layout = match decode(&file) {
                Some(name) => old_layout(&path, &name).map(|blobs| (blobs, name)),
                None => Err(OldLayoutErr::NotASave("not a save layout")),
            };
            match layout {
                Err(OldLayoutErr::NotASave(why)) => {
                    say_once(&file, || format!("saves: left alone (not a save layout): {file} ({why})"), true);
                    scan.skipped.push((file, Skip::NotASave(why)));
                }
                Err(OldLayoutErr::Io(e)) => return Err(e),
                Ok(_) if !do_migrate => {
                    say_once(&file, || format!("saves: an old-layout save folder left as it is (LARP_SAVE_MIGRATE=0): {file}"), false);
                    scan.skipped.push((file, Skip::OldLayoutKept));
                }
                Ok((blobs, name)) => match migrate(root, &name, &path, &blobs)? {
                    Some((dir, v)) => scan.found.push(Summary::from_version(dir, &v)),
                    None => scan.skipped.push((file, Skip::NotConverted)),
                },
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    scan.found.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.dir.cmp(&b.dir)));
    scan.found.dedup_by(|a, b| a.name == b.name && a.dir == b.dir);
    scan.skipped.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(scan)
}

#[cfg(test)]
fn scan(root: &Path, do_migrate: bool) -> Scan {
    scan_result(root, do_migrate, None).unwrap_or(Scan { found: Vec::new(), skipped: Vec::new() })
}

/// Validates that `dir` has strictly the old one-file-per-blob save layout
/// (no subdirectories, no `manifest`, at least one encoded blob file).
fn old_layout(dir: &Path, name: &str) -> Result<Vec<(String, PathBuf)>, OldLayoutErr> {
    if !valid_container(name) {
        return Err(OldLayoutErr::NotASave("not a container's name"));
    }
    if version_number(name).is_some() {
        return Err(OldLayoutErr::NotASave("a save version's folder"));
    }
    let entries = match retry_transient_fs(|| std::fs::read_dir(dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(OldLayoutErr::NotASave("missing"));
        }
        Err(e) => return Err(OldLayoutErr::Io(e)),
    };
    let mut blobs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(OldLayoutErr::Io)?;
        let kind = match entry.file_type() {
            Ok(k) => k,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(OldLayoutErr::Io(e)),
        };
        if !kind.is_file() {
            return Err(OldLayoutErr::NotASave("holds folders"));
        }
        let file = entry.file_name();
        let file = file.to_str().ok_or(OldLayoutErr::NotASave("holds files of another kind"))?;
        if file == ".display" {
            continue;
        }
        if file == MANIFEST {
            return Err(OldLayoutErr::NotASave("holds a save version's manifest"));
        }
        let blob = decode(file).ok_or(OldLayoutErr::NotASave("holds files of another kind"))?;
        blobs.push((blob, entry.path()));
    }
    if blobs.is_empty() {
        return Err(OldLayoutErr::NotASave("holds no save files"));
    }
    blobs.sort();
    Ok(blobs)
}

/// Copies an old-layout container into a committed version, verifies the
/// committed bytes match 100%, then renames `old` to `<name>.migrated-<stamp>`
/// (best-effort after commit; never calling `remove_dir_all` on user files).
/// Propagates I/O failures before commit so quota accounting fails closed (`#246`).
fn migrate(
    root: &Path,
    name: &str,
    old: &Path,
    blobs: &[(String, PathBuf)],
) -> std::io::Result<Option<(PathBuf, Version)>> {
    let Some(folder_os) = old.file_name() else {
        return Ok(None);
    };
    let folder = folder_os.to_string_lossy().into_owned();
    let failed = |why: String| {
        say_once(&folder, || format!("saves: an old-layout save folder not converted, left as it is: {folder} ({why})"), true);
        None
    };
    let display = match retry_transient_fs(|| std::fs::read_to_string(old.join(".display"))) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            failed(format!("its .display: {e}"));
            return Err(e);
        }
    };
    let mut data = Vec::with_capacity(blobs.len());
    for (blob, path) in blobs {
        match retry_transient_fs(|| std::fs::read(path)) {
            Ok(bytes) => data.push((blob.as_str(), bytes)),
            Err(e) => {
                failed(format!("a save file: {e}"));
                return Err(e);
            }
        }
    }
    let dir = container_dir(root, name);
    let existing = match current_named(&dir, name) {
        Ok(v) => v,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => None,
        Err(e) => {
            failed(format!("its converted folder: {e}"));
            return Err(e);
        }
    };
    let had = existing.is_some();
    if !had {
        let sources: Vec<_> = data.iter().map(|(n, d)| (*n, Source::Data(d))).collect();
        if let Err(e) = commit(&dir, 1, name, &display, &sources) {
            failed(format!("the copy: {e}"));
            return Err(e);
        }
    }
    let v = match existing {
        Some(v) => v,
        None => match current_named(&dir, name)? {
            Some(v) => v,
            None => return Ok(failed("the copy is not readable".to_owned())),
        },
    };
    let mut same = v.display == display && v.blobs.len() == data.len();
    if same {
        for (n, d) in &data {
            let Some(i) = v.blobs.iter().position(|b| b == n) else {
                same = false;
                break;
            };
            let got = retry_transient_fs(|| std::fs::read(v.blob(i)))?;
            if got != *d {
                same = false;
                break;
            }
        }
    }
    if !same {
        return Ok(failed(if had {
            "a save of that name is there already and differs; both kept".to_owned()
        } else {
            "the copy differs".to_owned()
        }));
    }
    let base = format!("{folder}.migrated-{}", migration_stamp());
    let mut kept = old.with_file_name(&base);
    let mut n = 2u32;
    while kept.exists() {
        kept = old.with_file_name(format!("{base}-{n}"));
        n += 1;
    }
    match retry_transient_fs(|| std::fs::rename(old, &kept)) {
        Ok(()) => tracing::info!(
            "saves: an old-layout save folder converted to the versioned layout, kept as {}: {folder}",
            kept.file_name().map_or(String::new(), |f| f.to_string_lossy().into_owned())
        ),
        Err(e) => say_once(
            &folder,
            || format!("saves: an old-layout save folder converted, but not renamed ({e}); kept as it is: {folder}"),
            true,
        ),
    }
    Ok(Some((dir, v)))
}

/// Queries a single container without scanning unrelated sibling folders, so an
/// unreadable sibling never hides a readable slot (`02-larpcity #246`).
fn container_summary(root: &Path, name: &str) -> std::io::Result<Option<Summary>> {
    let dir = container_dir(root, name);
    match current_named(&dir, name) {
        Ok(Some(v)) => return Ok(Some(Summary::from_version(dir, &v))),
        Ok(None) => {}
        Err(e) if e.kind() == std::io::ErrorKind::InvalidData => return Ok(None),
        Err(e) => return Err(e),
    }
    if !migrate_on() {
        return Ok(None);
    }
    let old = root.join(file_name(name));
    match std::fs::metadata(&old) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => return Ok(None),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let blobs = match old_layout(&old, name) {
        Ok(blobs) => blobs,
        Err(OldLayoutErr::NotASave(_)) => return Ok(None),
        Err(OldLayoutErr::Io(e)) => return Err(e),
    };
    Ok(migrate(root, name, &old, &blobs)?.map(|(dir, v)| Summary::from_version(dir, &v)))
}

fn used_bytes(
    root: &Path,
    checked: Option<(&Path, Option<&Version>)>,
) -> std::io::Result<u64> {
    let scan = scan_result(root, migrate_on(), checked)?;
    Ok(scan
        .found
        .iter()
        .map(|s| s.total_size)
        .fold(0u64, u64::saturating_add))
}

struct Provider {
    root: PathBuf,
}
struct Container {
    name: String,
    dir: PathBuf,
}
#[derive(Clone)]
struct Update {
    name: String,
    dir: PathBuf,
    display: Option<String>,
    /// Blob writes (`Some`) and deletions (`None`), in order.
    changes: Vec<(String, Option<Vec<u8>>)>,
}

/// A handle we gave out.
fn get<'a, T>(handle: *const T) -> Option<&'a T> {
    // SAFETY: handles are boxes we created and the title has not closed.
    unsafe { handle.as_ref() }
}
fn give<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}
fn take<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: as in `get`; closing ends the handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

impl Provider {
    /// The provider for the only user and `config` (the service
    /// configuration id), under `saves`. An empty id names no
    /// configuration, like none: as a folder name it would be the user's
    /// folder itself, where the other configurations' folders are.
    fn open(saves: &Path, config: Option<&str>) -> Result<Provider, HRESULT> {
        let config = config.filter(|c| !c.is_empty()).unwrap_or("default");
        let root = saves
            .join(format!("{:016X}", xuser::XUID))
            .join(file_name(config));
        retry_transient_fs(|| std::fs::create_dir_all(&root)).map_err(|_| NO_ACCESS)?;
        let _saves = saves_lock();
        if let Err(e) = recover_zero_id_saves(saves) {
            tracing::warn!(
                saves = %saves.display(),
                %e,
                "game save: legacy zero-ID save recovery skipped due to I/O error"
            );
        }
        match scan_result(&root, migrate_on(), None) {
            Ok(scan) => say_opened(&file_name(config), &scan),
            Err(e) => tracing::warn!(
                root = %root.display(),
                %e,
                "game save: some containers could not be scanned during provider open"
            ),
        }
        Ok(Provider { root })
    }

    fn remaining(&self) -> u64 {
        let _saves = saves_lock();
        let used = match used_bytes(&self.root, None) {
            Ok(used) => used,
            Err(e) => {
                tracing::warn!(
                    root = %self.root.display(),
                    %e,
                    "game save: quota scan failed; reporting zero remaining quota"
                );
                return 0;
            }
        };
        remaining(used, disk_free(&self.root))
    }

    fn container(&self, name: &str) -> Container {
        Container {
            name: name.to_owned(),
            dir: container_dir(&self.root, name),
        }
    }
}

/// Quota left under a provider's root, or less if the host disk is fuller.
fn remaining(used: u64, free: Option<u64>) -> u64 {
    let quota = QUOTA.saturating_sub(used);
    free.map_or(quota, |bytes| quota.min(bytes))
}

fn disk_free(root: &Path) -> Option<u64> {
    let free = storage::disk_free(root);
    if free.is_none() {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| {
            tracing::warn!(root = %root.display(), "game save: disk space unknown, relying on provider quota and write errors");
        });
    }
    free
}

/// Why an update writing `written` bytes, `replaced` of them over blobs it
/// replaces, does not fit: past the per-user quota (`used` bytes kept), or
/// past the host disk's `free` bytes, which is not the user's quota (the
/// new version is written before the old one goes, so nothing it replaces
/// counts there).
fn no_room(written: u64, replaced: u64, used: u64, free: Option<u64>) -> Option<HRESULT> {
    if written > replaced && written - replaced > QUOTA.saturating_sub(used) {
        Some(QUOTA_EXCEEDED)
    } else if free.is_some_and(|bytes| written > bytes) {
        Some(OUT_OF_LOCAL_STORAGE)
    } else {
        None
    }
}

fn save_status(op: &str, container: &str, hr: HRESULT, cause: impl std::fmt::Display) -> HRESULT {
    if hr != S_OK {
        tracing::warn!(op, container, hresult = format_args!("0x{hr:08X}"), %cause, "game save failed");
    }
    hr
}

fn io_error(op: &str, name: &str, dir: &Path, e: &std::io::Error) -> HRESULT {
    let hr = if e.kind() == std::io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    };
    save_status(op, name, hr, format_args!("{}: {e}", dir.display()))
}

impl Update {
    /// Applies the update as one new version of the container under the caller's FIFO turn.
    fn submit(&self, turn: order::Turn<'_>) -> HRESULT {
        self.submit_with_space(turn, |root, checked| {
            Ok((used_bytes(root, checked)?, disk_free(root)))
        })
    }

    fn submit_with_space(
        &self,
        _turn: order::Turn<'_>,
        space: impl FnOnce(&Path, Option<(&Path, Option<&Version>)>) -> std::io::Result<(u64, Option<u64>)>,
    ) -> HRESULT {
        let (current, highest) = match current(&self.dir) {
            Ok(v) => {
                let highest = v.as_ref().map_or(0, |v| v.highest);
                (v, highest)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (None, 0),
            // Move unreadable corrupt versions aside to `.broken` (never delete saves)
            // so the slot remains writable (`121-cointosser` `saves.rs:334-396`).
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => match set_aside_broken(&self.dir) {
                Ok(highest) => (None, highest),
                Err(err) => return io_error("submit", &self.name, &self.dir, &err),
            },
            Err(e) => {
                note_out_of_reach(&self.dir, &e);
                return io_error("submit", &self.name, &self.dir, &e);
            }
        };
        if current.as_ref().is_some_and(|v| v.name != self.name) {
            // Another container's name hashes alike: never mix the two.
            return save_status("submit", &self.name, NO_ACCESS, "container name hash collision");
        }
        // The blobs after the update: name → new data or the kept file.
        let mut blobs: Vec<(&str, Source<'_>)> = current
            .iter()
            .flat_map(|v| {
                let kept = v.blobs.iter().enumerate();
                kept.map(|(i, n)| (n.as_str(), Source::Kept(v.blob(i))))
            })
            .collect();
        for (name, data) in &self.changes {
            blobs.retain(|(n, _)| n != name);
            if let Some(data) = data {
                blobs.push((name, Source::Data(data)));
            }
        }
        blobs.sort_by(|a, b| a.0.cmp(b.0));
        let written: usize = blobs
            .iter()
            .map(|(_, s)| match s {
                Source::Data(d) => d.len(),
                Source::Kept(_) => 0,
            })
            .fold(0usize, usize::saturating_add);
        if written > MAX_UPDATE {
            return save_status("submit", &self.name, UPDATE_TOO_BIG, "update exceeds 16 MiB");
        }
        let replaced: u64 = current.as_ref().map_or(0, |v| {
            v.blobs
                .iter()
                .zip(v.blob_sizes.iter().copied())
                .filter(|(n, _)| self.changes.iter().any(|(c, _)| c == *n))
                .map(|(_, size)| size)
                .fold(0u64, u64::saturating_add)
        });
        let root = self.dir.parent().unwrap_or(&self.dir);
        let (used, free) = match space(root, Some((&self.dir, current.as_ref()))) {
            Ok(pair) => pair,
            Err(e) => return io_error("submit", &self.name, root, &e),
        };
        if let Some(hr) = no_room(written as u64, replaced, used, free) {
            let reason = if hr == QUOTA_EXCEEDED { "provider quota exceeded" } else { "insufficient disk space" };
            return save_status(
                "submit",
                &self.name,
                hr,
                format_args!("{reason}: written={written} replaced={replaced} used={used} free={free:?}"),
            );
        }
        let display = self.display.as_deref();
        let display = display.or(current.as_ref().map(|v| v.display.as_str()));
        let Some(number) = highest.checked_add(1) else {
            return save_status("submit", &self.name, NO_ACCESS, "version number overflow");
        };
        if let Err(e) = commit(&self.dir, number, &self.name, display.unwrap_or(""), &blobs) {
            return io_error("submit", &self.name, &self.dir, &e);
        }
        // Retain latest committed version + session-start snapshot (`AS_IT_BEGAN`);
        // rename unreadable older versions aside to `.broken` instead of deleting.
        let last = current.as_ref().map_or(0, version_of);
        prune_old_versions(&self.dir, number, last, &AS_IT_BEGAN);
        S_OK
    }
}

#[cfg(test)]
#[test]
fn a_bad_newer_version_does_not_displace_the_last_complete_save() {
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("larp-recover-{}-{unique}", std::process::id()));
    let dir = container_dir(&root, "test");
    commit(&dir, 1, "test", "", &[("checkpoint", Source::Data(b"last good"))]).unwrap();
    std::fs::create_dir(dir.join("v2")).unwrap();
    std::fs::write(dir.join("v2/manifest"), b"torn").unwrap();
    std::fs::create_dir(dir.join("v3")).unwrap();
    std::fs::write(dir.join("v3/manifest"), manifest("test", "", &["missing"])).unwrap();
    commit(&dir, 4, "another slot", "", &[("checkpoint", Source::Data(b"wrong slot"))]).unwrap();
    std::fs::create_dir(dir.join("v09")).unwrap();
    let c = Container { dir: dir.clone(), name: "test".into() };
    assert_eq!(read(&c, None).unwrap()[0].1, b"last good");
    let update = Update { dir: dir.clone(), name: "test".into(), display: None,
        changes: vec![("checkpoint".into(), Some(b"next".to_vec()))] };
    assert_eq!(update.submit(saves_lock()), S_OK);
    assert!(dir.join("v5/manifest").is_file());
    assert_eq!(read(&c, None).unwrap()[0].1, b"next");
    assert!(dir.join("v09").is_dir());
    std::fs::remove_dir_all(root).unwrap();
}

/// Deletes a container: renamed away (one step), then removed.
fn delete(root: &Path, name: &str) -> HRESULT {
    let _saves = saves_lock();
    let dir = container_dir(root, name);
    match current_named(&dir, name) {
        Ok(Some(_)) => {}
        Ok(None) => return S_OK,
        Err(e) => return io_error("delete", name, &dir, &e),
    }
    let _ = std::fs::remove_dir_all(append_suffix(&dir, "gone"));
    let gone = match unused_save_path(&dir, "gone") {
        Ok(path) => path,
        Err(e) => return io_error("delete", name, &dir, &e),
    };
    if let Err(e) = retry_transient_fs(|| std::fs::rename(&dir, &gone)) {
        return io_error("delete", name, &dir, &e);
    }
    let _ = remove_dir_all_if_exists(&gone);
    S_OK
}

#[inline]
fn reportable_size(size: u64) -> Option<u32> {
    u32::try_from(size).ok()
}

fn read_blob(dir: &Path, path: &Path, name: &str) -> Result<Vec<u8>, HRESULT> {
    let mut file = retry_transient_fs(|| std::fs::File::open(path)).map_err(|e| {
        note_out_of_reach(dir, &e);
        io_error("read", name, path, &e)
    })?;
    let len = retry_transient_fs(|| file.metadata())
        .map_err(|e| {
            note_out_of_reach(dir, &e);
            io_error("read", name, path, &e)
        })?
        .len();
    #[cfg(test)]
    read_tests::resize_after_metadata(path).map_err(|e| io_error("read", name, path, &e))?;
    read_blob_from(&mut file, len, dir, name)
}

fn read_blob_from<R: std::io::Read>(
    mut reader: R,
    expected_len: u64,
    dir: &Path,
    name: &str,
) -> Result<Vec<u8>, HRESULT> {
    use std::io::Read as _;
    use std::sync::Once;

    if reportable_size(expected_len).is_none() {
        static TOO_LARGE: Once = Once::new();
        TOO_LARGE.call_once(|| {
            tracing::warn!(
                dir = %dir.display(),
                blob = name,
                bytes = expected_len,
                "game save: blob too large to read (said once)"
            );
        });
        return Err(NO_ACCESS);
    }

    // Reserve the probe byte too: appending it to a full buffer in
    // read_to_end could otherwise abort on allocation failure (#6905).
    let expected = usize::try_from(expected_len).map_err(|_| NO_ACCESS)?;
    let cap = expected.checked_add(1).ok_or(NO_ACCESS)?;
    let mut data = Vec::new();
    data.try_reserve_exact(cap).map_err(|e| {
        static NO_MEMORY: Once = Once::new();
        NO_MEMORY.call_once(|| {
            tracing::warn!(
                dir = %dir.display(),
                blob = name,
                bytes = cap,
                %e,
                "game save: could not reserve the blob buffer (said once)"
            );
        });
        NO_ACCESS
    })?;
    std::io::Read::by_ref(&mut reader)
        .take(expected_len.saturating_add(1))
        .read_to_end(&mut data)
        .map_err(|e| io_error("read", name, dir, &e))?;
    if data.len() != expected {
        static RESIZED: Once = Once::new();
        RESIZED.call_once(|| {
            tracing::warn!(
                dir = %dir.display(),
                blob = name,
                expected = expected_len,
                actual = data.len(),
                "game save: blob length in bytes changed during read (said once)"
            );
        });
        return Err(NO_ACCESS);
    }
    Ok(data)
}

/// Reads the named blobs (all of them for `None`) of a container.
fn read(c: &Container, names: Option<Vec<String>>) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _saves = saves_lock();
    let version = current_named(&c.dir, &c.name)
        .map_err(|e| {
            note_out_of_reach(&c.dir, &e);
            io_error("read", &c.name, &c.dir, &e)
        })?
        .ok_or_else(|| save_status("read", &c.name, BLOB_NOT_FOUND, "container missing"))?;
    let names = names.unwrap_or_else(|| version.blobs.clone());
    names
        .into_iter()
        .map(|name| {
            let i = version.blobs.iter().position(|b| *b == name).ok_or_else(|| {
                save_status("read", &c.name, BLOB_NOT_FOUND, format_args!("missing blob {name:?}"))
            })?;
            let data = read_blob(&c.dir, &version.blob(i), &name)?;
            Ok((name, data))
        })
        .collect()
}

/// One blob as the public API lays it out: name, size, data.
const BLOB: usize = 24;

/// Blobs laid out as the title reads them: the blob array, then each name
/// (NUL-terminated) and its data, with pointers `base` plus offset.
fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Result<Vec<u8>, HRESULT> {
    let mut out = vec![0u8; blobs.len() * BLOB];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let size = reportable_size(data.len() as u64).ok_or(NO_ACCESS)?;
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB..(i + 1) * BLOB];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        entry[8..12].copy_from_slice(&size.to_le_bytes());
        entry[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    Ok(out)
}

/// The names a title passes (`count` strings, or all blobs if null).
fn names(names: *const *const c_char, count: u32) -> Option<Vec<String>> {
    if names.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` strings.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    Some(names.iter().map(|&n| text(n).unwrap_or_default()).collect())
}

type This = *const Object;
type ContainerCallback = extern "system" fn(*const ContainerInfo, *mut c_void) -> bool;
type BlobCallback = extern "system" fn(*const BlobInfo, *mut c_void) -> bool;

#[repr(C)]
pub struct ContainerInfo {
    pub name: *const c_char,
    pub display_name: *const c_char,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: bool,
}

#[repr(C)]
pub struct BlobInfo {
    pub name: *const c_char,
    pub size: u32,
}

fn summary_entry(s: Summary) -> (CString, CString, u32, u64, i64) {
    let modified = retry_transient_fs(|| std::fs::metadata(s.version_dir.join(MANIFEST)))
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64);
    (cstring(&s.name), cstring(&s.display), s.blob_count, s.total_size, modified)
}

/// Calls `callback` with the information of each container that passes
/// `keep` until it returns false; never under our lock (it may call us).
/// Propagates scan I/O errors via [`io_error`] with zero partial callbacks (`#246`).
fn report(
    root: &Path,
    keep: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerCallback,
) -> HRESULT {
    let infos: Vec<(CString, CString, u32, u64, i64)> = {
        let _saves = saves_lock();
        let scan = match scan_result(root, migrate_on(), None) {
            Ok(scan) => scan,
            Err(e) => return io_error("enumerate", "<all>", root, &e),
        };
        scan.found
            .into_iter()
            .filter(|s| keep(&s.name))
            .map(summary_entry)
            .collect()
    };
    for (name, display, blob_count, total_size, last_modified) in &infos {
        let info = ContainerInfo {
            name: name.as_ptr(),
            display_name: display.as_ptr(),
            blob_count: *blob_count,
            total_size: *total_size,
            last_modified: *last_modified,
            needs_sync: false,
        };
        if !callback(&info, context) {
            break;
        }
    }
    S_OK
}

fn cstring(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

static INIT: u8 = 0;
static QUOTA_CALL: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

extern "system" fn initialize_async(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    _sync_on_demand: bool,
    block: *mut AsyncBlock,
) -> HRESULT {
    let saves = runtime::title().saves();
    let result = if saves.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        Err(NO_ACCESS)
    } else {
        Provider::open(&saves, text(config).as_deref()).map(|p| xasync::bytes(give(p)))
    };
    xasync::finished_with(block, (&raw const INIT).cast(), result)
}
extern "system" fn initialize_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *mut Provider,
) -> HRESULT {
    xasync::result(block, (&raw const INIT).cast(), out)
}
extern "system" fn close_provider(_: This, provider: *mut Provider) {
    take(provider);
}

extern "system" fn quota_async(
    _: This,
    provider: *const Provider,
    block: *mut AsyncBlock,
) -> HRESULT {
    let result = get(provider)
        .ok_or(E_INVALIDARG)
        .map(|p| xasync::bytes(p.remaining() as i64));
    journal::note(|j, now| j.room_asked(now));
    xasync::finished_with(block, (&raw const QUOTA_CALL).cast(), result)
}
extern "system" fn quota_result(_: This, block: *mut AsyncBlock, out: *mut i64) -> HRESULT {
    xasync::result(block, (&raw const QUOTA_CALL).cast(), out)
}

extern "system" fn delete_async(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    let name = text(name);
    let hr = match (get(provider), name.as_deref()) {
        (Some(p), Some(n)) if valid_container(n) => delete(&p.root, n),
        (Some(_), Some(n)) => save_status("delete", n, INVALID_CONTAINER_NAME, "invalid container name"),
        (_, n) => save_status("delete", n.unwrap_or("<unknown>"), E_INVALIDARG, "invalid provider or name"),
    };
    if let Some(n) = name.as_deref() {
        journal::note(|j, now| j.deleted(n, hr, now));
    }
    let started = xasync::finished(block, (&raw const DELETE).cast(), hr);
    save_status("delete", name.as_deref().unwrap_or("<unknown>"), started, "XAsyncBegin failed")
}
fn result_status(op: &str, block: *mut AsyncBlock, hr: HRESULT) -> HRESULT {
    match hr {
        S_OK | NO_ACCESS | OUT_OF_LOCAL_STORAGE | QUOTA_EXCEEDED | UPDATE_TOO_BIG
        | BLOB_NOT_FOUND | INVALID_CONTAINER_NAME => hr,
        _ => save_status(op, "<unknown>", hr, format_args!("XAsyncGetResult failed for block {block:p}")),
    }
}
extern "system" fn delete_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    let hr = xasync::XAsyncGetResult(block, (&raw const DELETE).cast(), 0, none, none.cast());
    result_status("delete result", block, hr)
}

/// Reports the named container if it exists (queried in isolation so an unreadable
/// sibling folder does not hide a readable slot, `02-larpcity #246`).
extern "system" fn container_info(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    let (Some(p), Some(name), Some(callback)) = (get(provider), text(name), callback) else {
        return E_INVALIDARG;
    };
    if !valid_container(&name) {
        return INVALID_CONTAINER_NAME;
    }
    let entry = {
        let _saves = saves_lock();
        match container_summary(&p.root, &name) {
            Ok(Some(s)) => Some(summary_entry(s)),
            Ok(None) => None,
            Err(e) => return io_error("container_info", &name, &container_dir(&p.root, &name), &e),
        }
    };
    if let Some((cname, display, blob_count, total_size, last_modified)) = entry {
        let info = ContainerInfo {
            name: cname.as_ptr(),
            display_name: display.as_ptr(),
            blob_count,
            total_size,
            last_modified,
            needs_sync: false,
        };
        callback(&info, context);
    }
    S_OK
}

extern "system" fn enumerate_containers(
    _: This,
    provider: *const Provider,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        return E_INVALIDARG;
    };
    report(&p.root, |_| true, context, callback)
}

/// The container exists once an update to it is submitted.
extern "system" fn create_container(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    out: *mut *mut Container,
) -> HRESULT {
    let (Some(p), Some(name)) = (get(provider), text(name)) else {
        return E_INVALIDARG;
    };
    if !valid_container(&name) {
        return INVALID_CONTAINER_NAME;
    }
    journal::note(|j, now| j.opened(&name, now));
    put(out, give(p.container(&name)))
}
extern "system" fn close_container(_: This, container: *mut Container) {
    take(container);
}

extern "system" fn enumerate_blobs(
    _: This,
    container: *const Container,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    let (Some(c), Some(callback)) = (get(container), callback) else {
        return E_INVALIDARG;
    };
    let prefix = text(prefix).unwrap_or_default();
    let blobs = {
        let _saves = saves_lock();
        let version = current_named(&c.dir, &c.name).ok().flatten();
        version.map(|v| v.sizes()).unwrap_or_default()
    };
    for (name, size) in blobs.into_iter().filter(|(n, _)| n.starts_with(&prefix)) {
        let Ok(size) = u32::try_from(size) else {
            tracing::warn!(blob = %name, size, "game save: skipping blob larger than 4 GiB");
            continue;
        };
        let name = cstring(&name);
        let info = BlobInfo {
            name: name.as_ptr(),
            size,
        };
        if !callback(&info, context) {
            break;
        }
    }
    S_OK
}

extern "system" fn read_blobs(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut u8,
) -> HRESULT {
    let Some(c) = get(container) else {
        return save_status("read", "<unknown>", E_INVALIDARG, "invalid container handle");
    };
    // SAFETY: the title passes its count.
    let wanted = unsafe { count.as_ref() }.copied().unwrap_or(0);
    let blobs = match read(c, names(blob_names, wanted)) {
        Ok(blobs) => blobs,
        Err(hr) => return hr,
    };
    let bytes = match layout(&blobs, out as usize) {
        Ok(bytes) => bytes,
        Err(hr) => return hr,
    };
    if out.is_null() || size < bytes.len() {
        return save_status("read", &c.name, BUFFER_TOO_SMALL, "null or undersized blob buffer");
    }
    // SAFETY: the buffer holds `size` bytes, checked above.
    unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    save_status("read", &c.name, put(count, blobs.len() as u32), "invalid count pointer")
}

/// Read at once; the result holds the layout with pointers relative to the
/// title's buffer, fixed up when the title takes it.
extern "system" fn read_async(
    _: This,
    container: *const Container,
    blob_names: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    let container = get(container);
    let result = match container {
        Some(c) => read(c, names(blob_names, count)).and_then(|blobs| layout(&blobs, 0)),
        None => Err(save_status("read", "<unknown>", E_INVALIDARG, "invalid container handle")),
    };
    // Completion may close the handle before `finished_with` returns.
    let name = container.map(|c| c.name.clone());
    let started = xasync::finished_with(block, (&raw const READ).cast(), result);
    save_status("read", name.as_deref().unwrap_or("<unknown>"), started, "XAsyncBegin failed")
}
extern "system" fn read_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut u8,
    count: *mut u32,
) -> HRESULT {
    let mut used = 0;
    let hr = xasync::XAsyncGetResult(block, (&raw const READ).cast(), size, out.cast(), &mut used);
    // The documented error for a small buffer; the result stays for a
    // retry with a larger one.
    if hr == xasync::E_NOT_SUFFICIENT_BUFFER {
        return save_status("read result", "<unknown>", BUFFER_TOO_SMALL, "null or undersized blob buffer");
    }
    if hr < 0 {
        return result_status("read result", block, hr);
    }
    // The first name follows the blob array, so its offset gives the count.
    let blobs = if used == 0 {
        0
    } else {
        // SAFETY: the result holds at least one blob entry.
        unsafe { out.cast::<usize>().read_unaligned() / BLOB }
    };
    for i in 0..blobs {
        for field in [0, 16] {
            // SAFETY: within the blob array just written.
            unsafe {
                let p = out.add(i * BLOB + field).cast::<usize>();
                p.write_unaligned(p.read_unaligned() + out as usize);
            }
        }
    }
    save_status("read result", "<unknown>", put(count, blobs as u32), "invalid count pointer")
}

extern "system" fn create_update(
    _: This,
    container: *const Container,
    display: *const c_char,
    out: *mut *mut Arc<Update>,
) -> HRESULT {
    let Some(c) = get(container) else {
        return E_INVALIDARG;
    };
    put(
        out,
        give(Arc::new(Update {
            name: c.name.clone(),
            dir: c.dir.clone(),
            display: text(display),
            changes: Vec::new(),
        })),
    )
}
extern "system" fn close_update(_: This, update: *mut Arc<Update>) {
    take(update);
}

extern "system" fn write_blob(
    _: This,
    update: *mut Arc<Update>,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> HRESULT {
    // SAFETY: a handle we gave out; the title does not use it concurrently.
    let (Some(update), Some(name)) = (unsafe { update.as_mut() }, text(name)) else {
        return E_INVALIDARG;
    };
    if name.is_empty() || (data.is_null() && size > 0) {
        return E_INVALIDARG;
    }
    if size > MAX_UPDATE {
        return UPDATE_TOO_BIG;
    }
    let data = if size == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `size` bytes.
        unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
    };
    Arc::make_mut(update).changes.push((name, Some(data)));
    S_OK
}

extern "system" fn delete_blob(_: This, update: *mut Arc<Update>, name: *const c_char) -> HRESULT {
    // SAFETY: as in `write_blob`.
    match (unsafe { update.as_mut() }, text(name)) {
        (Some(update), Some(name)) if !name.is_empty() => {
            Arc::make_mut(update).changes.push((name, None));
            S_OK
        }
        (update, _) => save_status(
            "delete blob",
            update.map_or("<unknown>", |u| u.name.as_str()),
            E_INVALIDARG,
            "invalid update handle or blob name",
        ),
    }
}

extern "system" fn submit_async(_: This, update: *const Arc<Update>, block: *mut AsyncBlock) -> HRESULT {
    let identity = (&raw const SUBMIT).cast();
    let Some(snapshot) = get(update).cloned() else {
        let hr = save_status("submit", "<unknown>", E_INVALIDARG, "invalid update handle");
        let started = xasync::finished(block, identity, hr);
        return save_status("submit", "<unknown>", started, "XAsyncBegin failed");
    };
    let name = snapshot.name.clone();
    // Run disk commit and `sync_all()` off the title thread in strict FIFO order
    // (`01-vodka` `xgamesave/order.rs`). Cancellation ends the wait, not the
    // accepted commit; any subsequent read/delete acquires a later FIFO ticket.
    let started = SAVES.schedule(
        || xasync::pending_status(block, identity),
        move |turn| {
            let started = std::time::Instant::now();
            let hr = snapshot.submit(turn);
            let bytes: usize = snapshot
                .changes
                .iter()
                .filter_map(|(_, d)| d.as_ref())
                .map(Vec::len)
                .sum();
            journal::note(|j, now| {
                j.written(&snapshot.name, bytes, hr, now.saturating_duration_since(started), now)
            });
            hr
        },
    );
    save_status("submit", &name, started, "XAsyncBegin failed")
}
extern "system" fn submit_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    let hr = xasync::XAsyncGetResult(block, (&raw const SUBMIT).cast(), 0, none, none.cast());
    result_status("submit result", block, hr)
}

static VTABLE: Methods<41> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),         // 0x18 initialize (blocking)
    initialize_async as *const (),     // 0x20
    initialize_result as *const (),    // 0x28
    close_provider as *const (),       // 0x30
    missing::<7> as *const (),         // 0x38 remaining quota (blocking)
    quota_async as *const (),          // 0x40
    quota_result as *const (),         // 0x48
    missing::<10> as *const (),        // 0x50 delete (blocking)
    delete_async as *const (),         // 0x58
    delete_result as *const (),        // 0x60
    container_info as *const (),       // 0x68
    enumerate_containers as *const (), // 0x70
    missing::<15> as *const (),        // 0x78 by name prefix
    create_container as *const (),     // 0x80
    close_container as *const (),      // 0x88
    missing::<18> as *const (),        // 0x90 all blob info
    enumerate_blobs as *const (),      // 0x98 by name prefix
    read_blobs as *const (),           // 0xa0
    read_async as *const (),           // 0xa8
    read_result as *const (),          // 0xb0
    create_update as *const (),        // 0xb8
    close_update as *const (),         // 0xc0
    write_blob as *const (),           // 0xc8
    delete_blob as *const (),          // 0xd0
    missing::<27> as *const (),        // 0xd8 submit (blocking)
    submit_async as *const (),         // 0xe0
    submit_result as *const (),        // 0xe8
    missing::<30> as *const (),
    missing::<31> as *const (),
    missing::<32> as *const (),
    missing::<33> as *const (),
    missing::<34> as *const (),
    missing::<35> as *const (),
    missing::<36> as *const (),
    missing::<37> as *const (),
    missing::<38> as *const (),
    missing::<39> as *const (),
    missing::<40> as *const (),
]);

#[cfg(test)]
mod migrate_tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "larp-xgamesave-migrate-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn migrate_converts_readable_legacy_container_and_renames_backup() {
        let root = temp_root("ok");
        let name = "save0";
        let old = root.join(file_name(name));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join(".display"), "Slot 0").unwrap();
        std::fs::write(old.join(file_name("data")), b"hello-save").unwrap();

        let s = scan(&root, true);
        assert_eq!(s.found.len(), 1);
        assert!(s.skipped.is_empty());
        assert!(!old.exists(), "legacy folder renamed after verified commit");
        let kept = std::fs::read_dir(&root)
            .unwrap()
            .flatten()
            .any(|e| e.file_name().to_string_lossy().starts_with("save0.migrated-"));
        assert!(kept, "legacy folder preserved under .migrated-* backup name");
        let v = current_named(&s.found[0].dir, name).unwrap().expect("version 1 committed");
        assert_eq!(v.blobs, ["data"]);
        assert_eq!(std::fs::read(v.blob(0)).unwrap(), b"hello-save");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn scan_leaves_unknown_and_user_backup_folders_untouched() {
        let root = temp_root("unknown");
        let backup = root.join("my_backup");
        std::fs::create_dir_all(backup.join("subdir")).unwrap();
        std::fs::write(backup.join("notes.txt"), b"important").unwrap();
        std::fs::write(backup.join("subdir").join("save.dat"), b"keep").unwrap();

        let s = scan(&root, true);
        assert!(s.found.is_empty());
        assert_eq!(s.skipped.len(), 1);
        assert_eq!(std::fs::read(backup.join("notes.txt")).unwrap(), b"important");
        assert_eq!(std::fs::read(backup.join("subdir").join("save.dat")).unwrap(), b"keep");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn torn_manifest_never_displaces_last_complete_save() {
        let root = temp_root("torn");
        let full = manifest("slot", "Slot", &["a", "b", "c"]);
        for cut in 0..full.len() {
            let sub = root.join(cut.to_string());
            let dir = container_dir(&sub, "slot");
            commit(
                &dir,
                1,
                "slot",
                "Slot",
                &[("a", Source::Data(b"old a")), ("b", Source::Data(b"old b")), ("c", Source::Data(b"old c"))],
            )
            .unwrap();
            commit(
                &dir,
                2,
                "slot",
                "Slot",
                &[("a", Source::Data(b"new a")), ("b", Source::Data(b"new b")), ("c", Source::Data(b"new c"))],
            )
            .unwrap();
            std::fs::write(dir.join("v2").join(MANIFEST), &full[..cut]).unwrap();
            let v = current_named(&dir, "slot").unwrap().expect("v1 preserved");
            assert_eq!(v.blobs, ["a", "b", "c"], "cut={cut}");
            assert_eq!(std::fs::read(v.blob(0)).unwrap(), b"old a", "cut={cut}");
            assert!(dir.join("v1").is_dir(), "v1 not pruned at cut={cut}");
        }
        // Pre-sentinel saves (without `blobs` file) stay readable.
        let legacy_dir = container_dir(&root.join("legacy"), "slot");
        commit(&legacy_dir, 1, "slot", "Slot", &[("a", Source::Data(b"ok"))]).unwrap();
        std::fs::remove_file(legacy_dir.join("v1").join(BLOB_COUNT)).unwrap();
        let v = current_named(&legacy_dir, "slot").unwrap().expect("pre-sentinel readable");
        assert_eq!(v.blobs, ["a"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn wlb14_shutdown_budgets_prioritize_saves_within_exit_watchdog() {
        let ms = std::time::Duration::from_millis;
        assert_eq!(shutdown_budgets(ms(0)), (ms(4_000), ms(1_000)));
        assert_eq!(shutdown_budgets(ms(3_500)), (ms(4_000), ms(1_000)));
        assert_eq!(shutdown_budgets(ms(4_000)), (ms(4_000), ms(500)));
        assert_eq!(shutdown_budgets(ms(4_600)), (ms(4_000), ms(0)));
        assert!(wait_for_pending_saves(ms(10)));
    }
}

#[cfg(test)]
mod read_tests {
    use std::io::Read;
    use super::*;

    struct Counted<'a> {
        bytes: &'a [u8],
        consumed: usize,
    }

    impl Read for Counted<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.bytes.read(buf)?;
            self.consumed += n;
            Ok(n)
        }
    }

    thread_local! {
        static RESIZE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    }

    pub(super) fn resize_after_metadata(path: &Path) -> std::io::Result<()> {
        if let Some(len) = RESIZE.take() {
            std::fs::OpenOptions::new().write(true).open(path)?.set_len(len)?;
        }
        Ok(())
    }

    #[test]
    fn exact_truncated_and_grown_blobs_handled() {
        let dir = Path::new(".");
        assert_eq!(read_blob_from(&b""[..], 0, dir, "a"), Ok(vec![]));
        assert_eq!(read_blob_from(&b"abc"[..], 3, dir, "a"), Ok(b"abc".to_vec()));
        assert_eq!(read_blob_from(&b"ab"[..], 3, dir, "a"), Err(NO_ACCESS));
        assert_eq!(read_blob_from(&b"a"[..], 0, dir, "a"), Err(NO_ACCESS));
        assert_eq!(read_blob_from(&b"abcd"[..], 3, dir, "a"), Err(NO_ACCESS));
        let mut reader = Counted { bytes: &[7; 3 + 4096], consumed: 0 };
        assert_eq!(read_blob_from(&mut reader, 3, dir, "a"), Err(NO_ACCESS));
        assert_eq!(reader.consumed, 4);
        let mut huge = Counted { bytes: b"abc", consumed: 0 };
        assert_eq!(read_blob_from(&mut huge, u64::from(u32::MAX) + 1, dir, "a"), Err(NO_ACCESS));
        assert_eq!(huge.consumed, 0);
    }

    #[test]
    fn transient_fs_retries_recover_windows_locks_and_stop_immediately_on_fatal() {
        for code in [5, 32, 33, 145, 1224] {
            assert!(is_transient_fs_err(&std::io::Error::from_raw_os_error(code)), "code={code}");
        }
        assert!(is_transient_fs_err(&std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied")));
        assert!(!is_transient_fs_err(&std::io::Error::new(std::io::ErrorKind::NotFound, "missing")));
        assert!(!is_transient_fs_err(&std::io::Error::new(std::io::ErrorKind::StorageFull, "full")));

        // Recovers after multiple transient sharing/access/dir-not-empty errors.
        let mut calls = 0usize;
        let ok = retry_transient_fs_with_waits(&[0, 0, 0, 0], || {
            calls += 1;
            match calls {
                1 => Err(std::io::Error::from_raw_os_error(32)),
                2 => Err(std::io::Error::from_raw_os_error(5)),
                3 => Err(std::io::Error::from_raw_os_error(145)),
                _ => Ok(42usize),
            }
        });
        assert_eq!(ok.unwrap(), 42);
        assert_eq!(calls, 4);

        // Fatal errors never retry.
        let mut fatal_calls = 0usize;
        let fatal = retry_transient_fs_with_waits::<()>(&[0, 0, 0], || {
            fatal_calls += 1;
            Err(std::io::Error::new(std::io::ErrorKind::StorageFull, "disk full"))
        });
        assert_eq!(fatal.unwrap_err().kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(fatal_calls, 1);

        // Bounded failure once retries are exhausted.
        let mut exhaust_calls = 0usize;
        let exhausted = retry_transient_fs_with_waits::<()>(&[0, 0], || {
            exhaust_calls += 1;
            Err(std::io::Error::from_raw_os_error(32))
        });
        assert_eq!(exhausted.unwrap_err().raw_os_error(), Some(32));
        assert_eq!(exhaust_calls, 3);
    }

    #[test]
    fn commit_and_read_recover_from_transient_exclusive_sharing_lock() {
        use std::os::windows::fs::OpenOptionsExt;

        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-retry-{}-{unique}", std::process::id()));
        let dir = container_dir(&root, "autosave");
        commit(
            &dir,
            1,
            "autosave",
            "Autosave",
            &[("a_kept", Source::Data(b"keep-me")), ("b_state", Source::Data(b"v1"))],
        )
        .unwrap();

        // Simulate a brief AV/Defender exclusive handle (`share_mode(0)`) on a
        // leftover `v2.new/0` file and on `v1/manifest` while an autosave update runs.
        let stale = dir.join("v2.new");
        std::fs::create_dir_all(&stale).unwrap();
        let stale_file = stale.join("0");
        std::fs::write(&stale_file, b"leftover").unwrap();
        let lock_stale = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&stale_file)
            .unwrap();
        let lock_manifest = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(dir.join("v1").join(MANIFEST))
            .unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(25));
            drop(lock_manifest);
            std::thread::sleep(std::time::Duration::from_millis(60));
            drop(lock_stale);
        });

        let update = Update {
            dir: dir.clone(),
            name: "autosave".into(),
            display: Some("Autosave".into()),
            changes: vec![("b_state".into(), Some(b"v2".to_vec()))],
        };
        assert_eq!(update.submit(saves_lock()), S_OK);
        releaser.join().unwrap();

        let c = Container { dir: dir.clone(), name: "autosave".into() };
        let blobs = read(&c, None).unwrap();
        assert_eq!(blobs, vec![("a_kept".to_owned(), b"keep-me".to_vec()), ("b_state".to_owned(), b"v2".to_vec())]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn held_abandoned_stage_and_delete_bypass_via_unused_save_path() {
        use std::os::windows::fs::OpenOptionsExt;

        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-unused-{}-{unique}", std::process::id()));
        let dir = container_dir(&root, "Slot");
        commit(&dir, 1, "Slot", "One", &[("a", Source::Data(b"old"))]).unwrap();

        // Hold v2.new open without delete sharing; next commit must stage in v2.1.new cleanly.
        let abandoned_stage = dir.join("v2.new");
        std::fs::create_dir(&abandoned_stage).unwrap();
        let held_stage_file = abandoned_stage.join("held");
        std::fs::write(&held_stage_file, b"lock").unwrap();
        let held_stage = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&held_stage_file)
            .unwrap();
        let update = Update {
            dir: dir.clone(),
            name: "Slot".into(),
            display: Some("Two".into()),
            changes: vec![("a".into(), Some(b"new".to_vec()))],
        };
        assert_eq!(update.submit(saves_lock()), S_OK);
        let c = Container { dir: dir.clone(), name: "Slot".into() };
        assert_eq!(read(&c, None).unwrap(), vec![("a".to_owned(), b"new".to_vec())]);
        assert!(abandoned_stage.is_dir());
        drop(held_stage);
        assert!(current(&dir).unwrap().is_some());
        assert!(!abandoned_stage.exists(), "released v2.new cleaned up by current()");

        // Hold Slot.gone open; delete must rename to Slot.1.gone without failing.
        let abandoned_gone = append_suffix(&dir, "gone");
        std::fs::create_dir(&abandoned_gone).unwrap();
        let held_gone_file = abandoned_gone.join("held");
        std::fs::write(&held_gone_file, b"lock").unwrap();
        let held_gone = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&held_gone_file)
            .unwrap();
        assert_eq!(delete(&root, "Slot"), S_OK);
        assert!(current_named(&dir, "Slot").unwrap().is_none());
        assert!(abandoned_gone.is_dir());
        drop(held_gone);
        let s = scan_result(&root, true, None).unwrap();
        assert!(s.found.is_empty());
        assert!(!abandoned_gone.exists(), "released .gone cleaned up by scan_result()");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn saturating_totals_never_overflow_u64() {
        let v = Version {
            dir: PathBuf::new(),
            highest: 1,
            name: "slot".into(),
            display: String::new(),
            blobs: vec!["a".into(), "b".into()],
            blob_sizes: vec![u64::MAX - 10, 100],
        };
        assert_eq!(v.total_size(), u64::MAX);
        assert!(is_staging_dir("v3.new"));
        assert!(is_staging_dir("v3.1.new"));
        assert!(!is_staging_dir("v3.abc.new"));
        assert!(is_gone_dir("Slot~0123456789abcdef.gone"));
        assert!(is_gone_dir("Slot~0123456789abcdef.2.gone"));
        assert!(!is_gone_dir("notacontainer.gone"));
        assert!(is_version_trash_dir("v3.trash-42-7"));
        assert!(is_version_trash_dir("v3.1.new.trash-42-8"));
        assert!(!is_version_trash_dir("notes.trash-42-8"));
        assert!(is_root_trash_dir("Slot~0123456789abcdef.trash-42-9"));
        assert!(is_root_trash_dir("Slot~0123456789abcdef.gone.trash-42-10"));
        assert!(!is_root_trash_dir("random.trash-42-10"));
    }

    #[test]
    fn background_trash_renames_immediately_avoids_collision_and_drains_cleanly() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-bg-trash-{}-{unique}", std::process::id()));
        let old_v1 = root.join("v1");
        std::fs::create_dir_all(&old_v1).unwrap();
        std::fs::write(old_v1.join("0"), b"old-save-payload").unwrap();

        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Mutex::new(release_rx);
        let queue = TrashQueue::new_with(1, "xgamesave-trash-test", move |p| {
            let _ = started_tx.send(p.clone());
            let _ = release_rx.lock().unwrap().recv();
            let _ = std::fs::remove_dir_all(p);
        });

        // 1. Rename happens synchronously before background delete finishes; `v1` is freed immediately.
        queue.schedule_delete(&old_v1);
        let trashed_v1 = started_rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert!(!old_v1.exists(), "original v1 must be moved aside immediately");
        assert!(trashed_v1.exists(), "renamed .trash-* sibling should still exist while worker is paused");
        assert!(is_version_trash_dir(&trashed_v1.file_name().unwrap().to_string_lossy()));

        // 2. Recreate `v1` immediately with zero name collision while old trash is still pending.
        std::fs::create_dir_all(&old_v1).unwrap();
        std::fs::write(old_v1.join("0"), b"new-save-payload").unwrap();
        assert_eq!(std::fs::read(old_v1.join("0")).unwrap(), b"new-save-payload");

        // 3. Verify bounded queue never blocks when saturated (worker paused, queue cap=1).
        let v2 = root.join("v2");
        let v3 = root.join("v3");
        std::fs::create_dir_all(&v2).unwrap();
        std::fs::create_dir_all(&v3).unwrap();
        let deferred_before = TRASH_DEFERRED.load(std::sync::atomic::Ordering::Relaxed);
        queue.schedule_delete(&v2);
        queue.schedule_delete(&v3);
        assert!(!v2.exists());
        assert!(!v3.exists());
        assert!(TRASH_DEFERRED.load(std::sync::atomic::Ordering::Relaxed) >= deferred_before + 1);

        // 4. Unblock worker and verify clean shutdown drain removes queued trash while preserving new `v1`.
        release_tx.send(()).unwrap();
        release_tx.send(()).unwrap();
        assert!(queue.flush(std::time::Duration::from_secs(2)));
        assert!(!trashed_v1.exists(), "old trashed v1 must be deleted asynchronously");
        assert_eq!(std::fs::read(old_v1.join("0")).unwrap(), b"new-save-payload");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn quota_and_submit_fail_closed_while_container_info_stays_isolated() {
        use std::os::windows::fs::OpenOptionsExt;

        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-failclosed-{}-{unique}", std::process::id()));
        let bad_dir = container_dir(&root, "LockedSlot");
        let good_dir = container_dir(&root, "GoodSlot");
        commit(&bad_dir, 1, "LockedSlot", "Locked", &[("a", Source::Data(b"occupied"))]).unwrap();
        commit(&good_dir, 1, "GoodSlot", "Good", &[("a", Source::Data(b"readable"))]).unwrap();

        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(bad_dir.join("v1").join(MANIFEST))
            .unwrap();

        // First encounter with a locked slot fails closed and quarantines it in `OUT_OF_REACH`.
        let provider = Provider { root: root.clone() };
        assert_eq!(provider.remaining(), 0);
        assert!(OUT_OF_REACH.lock().unwrap().contains(&bad_dir));

        // Subsequent enumeration and writes isolate the quarantined slot so healthy slots proceed.
        extern "system" fn count_cb(_info: *const ContainerInfo, ctx: *mut c_void) -> bool {
            // SAFETY: pointer to local usize counter.
            unsafe { *(ctx.cast::<usize>()) += 1 };
            true
        }
        let mut enum_hits = 0usize;
        assert_eq!(
            report(&root, |_| true, (&raw mut enum_hits).cast(), count_cb),
            S_OK
        );
        assert_eq!(enum_hits, 1, "GoodSlot enumerated while LockedSlot quarantined");

        let new_update = Update {
            dir: container_dir(&root, "NewSlot"),
            name: "NewSlot".into(),
            display: None,
            changes: vec![("a".into(), Some(b"new".to_vec()))],
        };
        assert_eq!(new_update.submit(saves_lock()), S_OK);
        assert!(new_update.dir.join("v1").join(MANIFEST).is_file());

        // Single-container query on GoodSlot stays isolated and succeeds despite LockedSlot.
        let good = container_summary(&root, "GoodSlot").unwrap().expect("GoodSlot readable");
        assert_eq!(good.name, "GoodSlot");
        assert_eq!(good.total_size, 8);
        assert!(container_summary(&root, "LockedSlot").is_err());

        // Releasing the lock lifts the quarantine automatically on the next scan.
        drop(held);
        assert!(provider.remaining() > 0);
        assert!(!OUT_OF_REACH.lock().unwrap().contains(&bad_dir));
        assert_eq!(used_bytes(&root, None).unwrap(), 19);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn copy_fallback_refuses_low_disk_with_out_of_local_storage() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-space-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let from = root.join("0");
        let to = root.join("1");
        std::fs::write(&from, vec![0xABu8; 4096]).unwrap();

        let err = link_or_copy_kept_with(
            &from,
            &to,
            |_| Some(COPY_SAFETY_MARGIN + 4095),
            true,
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::StorageFull);
        assert_eq!(io_error("submit", "slot", &root, &err), OUT_OF_LOCAL_STORAGE);
        assert!(!to.exists(), "refused fallback leaves no truncated destination file");

        link_or_copy_kept_with(&from, &to, |_| Some(COPY_SAFETY_MARGIN + 4096), true).unwrap();
        assert_eq!(std::fs::read(&to).unwrap().len(), 4096);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn zero_id_save_recovery_is_non_destructive_and_skips_populated_target() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let data = std::env::temp_dir().join(format!("larp-xgamesave-zero-{}-{unique}", std::process::id()));
        let target_saves = data.join("7952987A").join("saves");
        let legacy_saves = data.join("00000000").join("saves");
        let legacy_cfg = legacy_saves.join(format!("{:016X}", xuser::XUID)).join("default");
        let legacy_slot = container_dir(&legacy_cfg, "save0");
        commit(&legacy_slot, 1, "save0", "Legacy", &[("blob", Source::Data(b"legacy-progress"))]).unwrap();
        // Empty dir alone must not be copied.
        std::fs::create_dir_all(legacy_saves.join("empty")).unwrap();

        let provider = Provider::open(&target_saves, Some("default")).unwrap();
        let recovered = scan_result(&provider.root, true, None).unwrap();
        assert_eq!(recovered.found.len(), 1);
        assert_eq!(recovered.found[0].name, "save0");
        assert!(legacy_slot.join("v1").join(MANIFEST).is_file(), "original legacy save preserved");
        assert!(!target_saves.join("empty").exists(), "empty legacy folder skipped");

        // Second legacy folder must NOT overwrite/merge once 7952987A already has saves.
        let guid_saves = data.join("00000000-0000-0000-0000-000000000000").join("saves");
        let guid_cfg = guid_saves.join(format!("{:016X}", xuser::XUID)).join("default");
        let guid_slot = container_dir(&guid_cfg, "extra");
        commit(&guid_slot, 1, "extra", "Extra", &[("blob", Source::Data(b"do-not-merge"))]).unwrap();
        assert_eq!(recover_zero_id_saves(&target_saves).unwrap(), 0);
        let after = scan_result(&provider.root, true, None).unwrap();
        assert_eq!(after.found.len(), 1);
        assert_eq!(after.found[0].name, "save0");

        // GUID zero-ID folder also recovers when 7952987A is empty.
        let data2 = std::env::temp_dir().join(format!("larp-xgamesave-zeroguid-{}-{unique}", std::process::id()));
        let target2 = data2.join("7952987A").join("saves");
        let guid2_cfg = data2
            .join("00000000-0000-0000-0000-000000000000")
            .join("saves")
            .join(format!("{:016X}", xuser::XUID))
            .join("default");
        let guid2_slot = container_dir(&guid2_cfg, "guidslot");
        commit(&guid2_slot, 1, "guidslot", "Guid", &[("blob", Source::Data(b"guid-progress"))]).unwrap();
        let p2 = Provider::open(&target2, Some("default")).unwrap();
        let rec2 = scan_result(&p2.root, true, None).unwrap();
        assert_eq!(rec2.found.len(), 1);
        assert_eq!(rec2.found[0].name, "guidslot");
        assert!(guid2_slot.join("v1").join(MANIFEST).is_file(), "GUID original preserved");

        let _ = std::fs::remove_dir_all(&data);
        let _ = std::fs::remove_dir_all(&data2);
    }

    #[test]
    fn session_start_snapshot_retained_and_middle_versions_pruned() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-began-{}-{unique}", std::process::id()));
        let dir = container_dir(&root, "Campaign");
        commit(&dir, 1, "Campaign", "One", &[("s", Source::Data(b"v1"))]).unwrap();
        let began = Mutex::new(BTreeMap::new());
        for (n, payload) in [(2u64, &b"v2"[..]), (3, b"v3"), (4, b"v4")] {
            commit(&dir, n, "Campaign", "Next", &[("s", Source::Data(payload))]).unwrap();
            prune_old_versions(&dir, n, n - 1, &began);
        }
        assert!(dir.join("v1").is_dir(), "AS_IT_BEGAN snapshot v1 preserved");
        assert!(!dir.join("v2").exists(), "superseded middle version v2 pruned");
        assert!(dir.join("v3").is_dir(), "previous committed version v3 preserved");
        assert!(dir.join("v4").is_dir(), "latest committed version v4 preserved");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn unreadable_versions_are_set_aside_to_broken_without_deletion() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-broken-{}-{unique}", std::process::id()));
        let dir = container_dir(&root, "CorruptSlot");
        std::fs::create_dir_all(dir.join("v1")).unwrap();
        std::fs::write(dir.join("v1").join(MANIFEST), b"bad-manifest-1").unwrap();
        std::fs::create_dir_all(dir.join("v2")).unwrap();
        std::fs::write(dir.join("v2").join(MANIFEST), b"bad-manifest-2").unwrap();
        // Pre-existing v2.broken must never be overwritten.
        std::fs::create_dir_all(dir.join("v2.broken")).unwrap();
        std::fs::write(dir.join("v2.broken").join("old"), b"keep").unwrap();

        let update = Update {
            dir: dir.clone(),
            name: "CorruptSlot".into(),
            display: Some("Fresh".into()),
            changes: vec![("blob".into(), Some(b"recovered".to_vec()))],
        };
        assert_eq!(update.submit(saves_lock()), S_OK);
        assert_eq!(std::fs::read(dir.join("v1.broken").join(MANIFEST)).unwrap(), b"bad-manifest-1");
        assert_eq!(std::fs::read(dir.join("v2.broken").join("old")).unwrap(), b"keep");
        assert_eq!(std::fs::read(dir.join("v2.1.broken").join(MANIFEST)).unwrap(), b"bad-manifest-2");
        assert_eq!(
            read(&Container { dir: dir.clone(), name: "CorruptSlot".into() }, None).unwrap(),
            vec![("blob".to_owned(), b"recovered".to_vec())]
        );
        assert!(dir.join("v3").is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn out_of_reach_quarantines_locked_slot_and_recovers_on_unlock() {
        use std::os::windows::fs::OpenOptionsExt;

        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-oor-{}-{unique}", std::process::id()));
        let bad = container_dir(&root, "BadSlot");
        let ok = container_dir(&root, "OkSlot");
        commit(&bad, 1, "BadSlot", "Bad", &[("b", Source::Data(b"locked"))]).unwrap();
        commit(&ok, 1, "OkSlot", "Ok", &[("b", Source::Data(b"healthy"))]).unwrap();

        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(bad.join("v1").join(MANIFEST))
            .unwrap();
        let oor = Mutex::new(BTreeSet::new());
        assert!(scan_result_with(&root, true, None, &oor).is_err());
        assert!(oor.lock().unwrap().contains(&bad));
        let second = scan_result_with(&root, true, None, &oor).unwrap();
        assert_eq!(second.found.len(), 1);
        assert_eq!(second.found[0].name, "OkSlot");
        drop(held);
        let recovered = scan_result_with(&root, true, None, &oor).unwrap();
        assert_eq!(recovered.found.len(), 2);
        assert!(oor.lock().unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn current_prunes_only_matching_old_versions_or_empty_leftovers() {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("larp-xgamesave-names-{}-{unique}", std::process::id()));
        let dir = container_dir(&root, "Campaign");
        commit(&dir, 1, "Campaign", "One", &[("s", Source::Data(b"old-own"))]).unwrap();
        commit(&dir, 2, "OtherSlot", "Foreign", &[("s", Source::Data(b"keep-foreign"))]).unwrap();
        std::fs::create_dir_all(dir.join("v3")).unwrap();
        commit(&dir, 4, "Campaign", "Latest", &[("s", Source::Data(b"cur"))]).unwrap();
        let began = Mutex::new(BTreeMap::new());
        let cur = current_inner(&dir, false, &began).unwrap().unwrap();
        assert_eq!(cur.name, "Campaign");
        assert!(!dir.join("v1").exists(), "matching older version pruned");
        assert!(dir.join("v2").join("0").is_file(), "foreign older version preserved");
        assert!(!dir.join("v3").exists(), "empty leftover directory removed");
        assert!(dir.join("v4").is_dir(), "latest version kept");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn intact_newer_staging_dir_is_rescued_and_corrupt_slot_moves_to_damaged() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "larp-xgamesave-rescue-{}-{unique}",
            std::process::id()
        ));

        // 1. Intact `v2.new` newer than committed `v1` is promoted to `v2` before cleanup.
        let rescued_dir = container_dir(&root, "RescuedSlot");
        commit(&rescued_dir, 1, "RescuedSlot", "One", &[("s", Source::Data(b"v1"))]).unwrap();
        let stage = rescued_dir.join("v2.new");
        std::fs::create_dir_all(&stage).unwrap();
        std::fs::write(stage.join("0"), b"v2-rescued").unwrap();
        std::fs::write(stage.join(BLOB_COUNT), &1u32.to_le_bytes()).unwrap();
        std::fs::write(stage.join(MANIFEST), manifest("RescuedSlot", "Two", &["s"])).unwrap();
        // Incomplete `v3.new` missing `BLOB_COUNT` must NOT be rescued and must be discarded.
        let partial = rescued_dir.join("v3.new");
        std::fs::create_dir_all(&partial).unwrap();
        std::fs::write(partial.join("0"), b"partial").unwrap();
        std::fs::write(partial.join(MANIFEST), manifest("RescuedSlot", "Three", &["s"])).unwrap();

        let v = current(&rescued_dir).unwrap().unwrap();
        assert_eq!(v.highest, 2);
        assert_eq!(v.display, "Two");
        assert_eq!(
            read(&Container { dir: rescued_dir.clone(), name: "RescuedSlot".into() }, None).unwrap(),
            vec![("s".to_owned(), b"v2-rescued".to_vec())]
        );
        assert!(rescued_dir.join("v2").is_dir());
        assert!(!stage.exists());
        assert!(!partial.exists());

        // 2. Corrupt slot with no valid version or intact staging dir is renamed to `.damaged<N>`.
        let bad_dir = container_dir(&root, "BrokenSlot");
        std::fs::create_dir_all(bad_dir.join("v1")).unwrap();
        std::fs::write(bad_dir.join("v1").join(MANIFEST), b"corrupt").unwrap();
        let existing_damaged = append_suffix(&bad_dir, "damaged1");
        std::fs::create_dir_all(&existing_damaged).unwrap();
        std::fs::write(existing_damaged.join("keep"), b"prior").unwrap();

        let oor = Mutex::new(BTreeSet::new());
        let scan = scan_result_with(&root, false, None, &oor).unwrap();
        assert_eq!(scan.found.len(), 1);
        assert_eq!(scan.found[0].name, "RescuedSlot");
        assert!(!bad_dir.exists(), "all-corrupt unlocked slot must be moved aside");
        assert!(existing_damaged.join("keep").is_file(), "existing .damaged1 preserved");
        let moved = append_suffix(&bad_dir, "damaged2");
        assert_eq!(
            std::fs::read(moved.join("v1").join(MANIFEST)).unwrap(),
            b"corrupt"
        );
        assert!(is_damaged_dir(&moved.file_name().unwrap().to_string_lossy()));
        assert!(!is_damaged_dir("random.damaged1"));

        // Rescanning ignores `.damaged<N>` backup directories without re-reporting them.
        let rescan = scan_result_with(&root, false, None, &oor).unwrap();
        assert_eq!(rescan.found.len(), 1);
        assert!(rescan.skipped.is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }
}
