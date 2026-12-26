//! Warm pipeline manifest (`warm-manifest-v2.bin`): maps each title pipeline
//! key + per-pipeline `entry_scope` to its on-disk blob name (`super::blobs::name`)
//! so warm starts skip re-translating shaders and re-describing host pipelines
//! for cached PSOs.
//!
//! Ported from `larpcity/larp` (`manifest.rs`, `#5011`, `#5003`, `#5890`, `#5983`)
//! and `12-funk-larp` (`d84cc6ed` source-closure fingerprint), with `RwLock` read
//! concurrency and per-pipeline replacement/rule scoping so non-pipeline rebuilds
//! and single-shader replacement edits keep all unaffected manifest entries warm.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

const FILE: &str = "warm-manifest-v2.bin";
const IDENTITY_FILE_PREFIX: &str = "warm-manifest-v2-";
const IDENTITY_FILE_SUFFIX: &str = ".bin";
const IDENTITY_FILE_HEX_BYTES: usize = 8;
/// Maximum number of per-identity warm manifests retained on disk
/// (including the active run's manifest; `02-larpcity a54a203a3`, `#257`).
/// Raised 16 -> 64 so bisect/flag sweeps never evict the clean baseline or full catalog.
const MAX_MANIFESTS: usize = 64;
/// Byte threshold identifying a full-catalog manifest (`> 20,000` entries),
/// protected from eviction when pruning smaller `used_only`/bisect manifests.
const FULL_MANIFEST_MIN_BYTES: u64 = (HEADER + 20_000 * RECORD) as u64;
const MAGIC: &[u8; 8] = b"BCMAN002";
const SHARD_MAGIC: &[u8; 8] = b"BCMSH001";
const SHARD_PREFIX: &str = "warm-manifest.shard-";
const SHARD_SUFFIX: &str = ".bin";
const VERSION: &[u8] = b"warm-manifest-v2-bc";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
/// 16B pipeline key + 16B per-pipeline entry_scope + 16B on-disk blob name.
const RECORD: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DiskSource {
    Identity,
    Legacy,
    None,
    Stale,
    Unreadable,
}

impl DiskSource {
    fn label(self) -> &'static str {
        match self {
            Self::Identity => "this build's",
            Self::Legacy => "legacy",
            Self::None => "none",
            Self::Stale => "another build's, kept alongside the new one",
            Self::Unreadable => "unreadable",
        }
    }
}

struct DiskManifest {
    entries: Entries,
    source: DiskSource,
}

fn empty_disk(source: DiskSource) -> DiskManifest {
    DiskManifest { entries: Entries::new(), source }
}

/// Per-identity manifest path under `dir` using the 64-bit prefix of `identity`
/// (`warm-manifest-v2-<16hex>.bin`). [`decode`] still verifies all [`IDENTITY`]
/// bytes in the file header (`02-larpcity a54a203a3`, `#257`, `ExzoTikStyle`, GPL-3.0-or-later).
fn identity_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    use std::fmt::Write;
    let mut name = String::with_capacity(
        IDENTITY_FILE_PREFIX.len() + IDENTITY_FILE_HEX_BYTES * 2 + IDENTITY_FILE_SUFFIX.len(),
    );
    name.push_str(IDENTITY_FILE_PREFIX);
    for b in &identity[..IDENTITY_FILE_HEX_BYTES] {
        let _ = write!(name, "{b:02x}");
    }
    name.push_str(IDENTITY_FILE_SUFFIX);
    dir.join(name)
}

fn is_identity_manifest_name(name: &str) -> bool {
    let Some(hex) = name
        .strip_prefix(IDENTITY_FILE_PREFIX)
        .and_then(|rest| rest.strip_suffix(IDENTITY_FILE_SUFFIX))
    else {
        return false;
    };
    hex.len() == IDENTITY_FILE_HEX_BYTES * 2
        && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn touch_modified(path: &Path) {
    if let Ok(file) = std::fs::OpenOptions::new().write(true).open(path) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

fn other_identity_manifest_meta(
    entry: &std::fs::DirEntry,
    own_name: Option<&OsStr>,
) -> Option<std::fs::Metadata> {
    let file_name = entry.file_name();
    if Some(file_name.as_os_str()) == own_name
        || !file_name.to_str().is_some_and(is_identity_manifest_name)
    {
        return None;
    }
    let meta = entry.metadata().ok()?;
    meta.is_file().then_some(meta)
}

fn has_other_identity_manifest(dir: &Path, own: &Path) -> bool {
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return false;
    };
    read.filter_map(Result::ok)
        .any(|entry| other_identity_manifest_meta(&entry, own_name).is_some())
}

fn load_from_dir(dir: &Path, identity: &[u8; IDENTITY]) -> DiskManifest {
    let path = identity_path(dir, identity);
    match std::fs::read(&path) {
        Ok(bytes) => match decode(&bytes, identity) {
            Some(entries) => {
                touch_modified(&path);
                DiskManifest { entries, source: DiskSource::Identity }
            }
            None => empty_disk(DiskSource::Stale),
        },
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let legacy = dir.join(FILE);
            match std::fs::read(&legacy) {
                Ok(bytes) => match decode(&bytes, identity) {
                    Some(entries) => DiskManifest { entries, source: DiskSource::Legacy },
                    None => empty_disk(DiskSource::Stale),
                },
                Err(le) if le.kind() == io::ErrorKind::NotFound => {
                    let source = if has_other_identity_manifest(dir, &path) {
                        DiskSource::Stale
                    } else {
                        DiskSource::None
                    };
                    empty_disk(source)
                }
                Err(le) => {
                    tracing::warn!(
                        error = %le,
                        path = %legacy.display(),
                        "pipeline warm manifest: not read, written anew"
                    );
                    empty_disk(DiskSource::Unreadable)
                }
            }
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "pipeline warm manifest: not read, written anew"
            );
            empty_disk(DiskSource::Unreadable)
        }
    }
}

/// Removes the oldest per-identity manifests past `max_kept` (including `own`),
/// evicting small (`used_only`/bisect) manifests before full-catalog manifests.
fn prune_manifests(dir: &Path, own: &Path, max_kept: usize) {
    let keep_others = max_kept.saturating_sub(1);
    let own_name = own.file_name();
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    let mut others: Vec<(bool, std::time::SystemTime, OsString, PathBuf)> = read
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let meta = other_identity_manifest_meta(&entry, own_name)?;
            let is_full = meta.len() >= FULL_MANIFEST_MIN_BYTES;
            let modified = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((is_full, modified, entry.file_name(), entry.path()))
        })
        .collect();
    if others.len() <= keep_others {
        return;
    }
    // Keep full-catalog manifests ahead of smaller manifests; newest first within each tier.
    others.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)).then_with(|| b.2.cmp(&a.2)));
    for (_, _, _, path) in others.into_iter().skip(keep_others) {
        let _ = std::fs::remove_file(path);
    }
}

/// Single authoritative zero-cache runtime-only slice shared identically with
/// `apps/larp/src/precompile.rs` (NS3-0.6).
#[cfg(test)]
use larp_game::flags::{PLACE_ENV_VARS as PLACES, RUNTIME_ONLY_ENV_VARS as RUNTIME_ONLY, RUNTIME_ONLY_PREFIXES};

/// Returns the authoritative shared runtime-only slice pointer.
#[inline]
pub fn runtime_only_slice() -> &'static [&'static str] {
    larp_game::flags::RUNTIME_ONLY_ENV_VARS
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(raw) = value else { return Mode::On };
    let lowered = raw.to_string_lossy().trim().to_ascii_lowercase();
    match lowered.as_str() {
        "" | "1" | "on" | "true" | "yes" => Mode::On,
        "0" | "off" | "false" | "no" => Mode::Off,
        "verify" => Mode::Verify,
        other => {
            tracing::warn!(value = other, "LARP_WARM_MANIFEST: unrecognized value, using on");
            Mode::On
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    Normal,
    Skip,
    Verify,
}

pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], ([u8; 16], [u8; 16])>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    state: RwLock<State>,
}

struct State {
    entries: Entries,
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
static FLUSHING: Mutex<()> = Mutex::new(());

fn state_read(loaded: &Loaded) -> std::sync::RwLockReadGuard<'_, State> {
    loaded.state.read().unwrap_or_else(|e| e.into_inner())
}

fn state_write(loaded: &Loaded) -> std::sync::RwLockWriteGuard<'_, State> {
    loaded.state.write().unwrap_or_else(|e| e.into_inner())
}

/// Reads the warm manifest for this build (`make::listed` / `make::precompile`).
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    let path = identity_path(dir, &identity);
    let disk = load_from_dir(dir, &identity);
    let entries = disk.entries;
    let source = disk.source;
    let count = entries.len();
    // Migrate non-empty legacy single-file manifests into their per-identity
    // file on next flush without clobbering legacy `warm-manifest-v2.bin`.
    let dirty = source == DiskSource::Legacy && count > 0;
    let loaded = Loaded { mode, path, identity, state: RwLock::new(State { entries, dirty }) };
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            source = source.label(),
            ?mode,
            ms,
            "pipeline warm manifest: loaded, cached warm pipelines pass over undescribed"
        );
    } else if source == DiskSource::Stale {
        tracing::info!(
            ?mode,
            ms,
            "pipeline warm manifest: none for this build, driver or settings; other identities' manifests kept, writing a new one"
        );
    } else {
        tracing::debug!(file = source.label(), ?mode, ms, "pipeline warm manifest: no entries");
    }
}

pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

pub(crate) fn has_unsaved() -> bool {
    MANIFEST.get().is_some_and(|loaded| state_read(loaded).dirty)
}

pub(crate) fn expected(key: &str, scope: [u8; 16]) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let &(stored_scope, name) = state_read(loaded).entries.get(&key)?;
    (stored_scope == scope).then(|| to_hex(&name))
}

/// Fast O(1) presence test in the active-fingerprint warm manifest (used by
/// `precompile::ScopeHold::compiled` to avoid decoding `GraphicsState` for
/// records not present in the current build's manifest).
pub(crate) fn contains_key(key: &str) -> bool {
    let Some(loaded) = MANIFEST.get() else {
        return false;
    };
    let Some(key) = hex16(key) else {
        return false;
    };
    state_read(loaded).entries.contains_key(&key)
}

/// Returns sorted, deduplicated 16-byte on-disk blob keys recorded in the loaded
/// warm manifest for `pipeline_keys` (used by `blobs::warm_driver_blobs` in `Early` mode).
pub(super) fn blob_keys_for(pipeline_keys: &std::collections::HashSet<String>) -> Vec<[u8; 16]> {
    let Some(loaded) = MANIFEST.get() else {
        return Vec::new();
    };
    let state = state_read(loaded);
    let mut out = Vec::with_capacity(pipeline_keys.len().min(state.entries.len()));
    for key in pipeline_keys {
        if let Some(raw) = hex16(key)
            && let Some(&(_, blob_name)) = state.entries.get(&raw)
        {
            out.push(blob_name);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns sorted, deduplicated 16-byte on-disk blob keys recorded anywhere in
/// the loaded active build's warm manifest so `LibShardVault` GC never deletes
/// full-catalog shards belonging to the current build.
pub(super) fn all_blob_keys() -> Vec<[u8; 16]> {
    let Some(loaded) = MANIFEST.get() else {
        return Vec::new();
    };
    let state = state_read(loaded);
    let mut out: Vec<[u8; 16]> = state.entries.values().map(|&(_, blob_name)| blob_name).collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns whether raw 16-byte `pipeline_key` already has an entry recorded in
/// the loaded warm manifest (used by `make::prewarm_for_hashes` deduplication).
pub(super) fn has_entry(pipeline_key: &[u8; 16]) -> bool {
    let Some(loaded) = MANIFEST.get() else {
        return false;
    };
    state_read(loaded).entries.contains_key(pipeline_key)
}

pub(crate) fn note(key: &str, scope: [u8; 16], name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    if !run_own {
        // Lock-free fast check under shared read lock when already recorded with same scope & blob name.
        if let (Some(k), Some(n)) = (hex16(key), name.as_deref().and_then(hex16))
            && state_read(loaded).entries.get(&k) == Some(&(scope, n))
        {
            return;
        }
    }
    let mut state = state_write(loaded);
    if described_into(&mut state.entries, key, scope, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

fn described_into(
    entries: &mut Entries,
    key: &str,
    scope: [u8; 16],
    name: Option<&str>,
    run_own: bool,
) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, scope, name))
}

fn note_into(entries: &mut Entries, key: &str, scope: [u8; 16], name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, (scope, name)) != Some((scope, name))
}

pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    if !state_read(loaded).entries.contains_key(&key) {
        return;
    }
    let mut state = state_write(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    if actual == Some(expected) {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: entry mismatch (LARP_WARM_MANIFEST=verify), replacing"
        );
    }
    false
}

fn save_to_path(
    path: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; 16], [u8; 16])>,
    max_kept: usize,
) -> io::Result<()> {
    let bytes = encode(identity, entries);
    write_whole(path, &bytes)?;
    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        prune_manifests(dir, path, max_kept);
    }
    Ok(())
}

pub(crate) fn flush() -> Option<io::Result<usize>> {
    let loaded = MANIFEST.get()?;
    let result = flush_loaded(loaded, MAX_MANIFESTS);
    if !matches!(result, Some(Err(_))) && !state_read(loaded).dirty {
        let _ = crate::cache_gc::startup_drained();
        if crate::cache_gc::ready() {
            super::blobs::schedule_cache_gc(&loaded.path, decode_for_gc, write_whole, |_| {});
        }
    }
    result
}

fn flush_loaded(loaded: &Loaded, max_kept: usize) -> Option<io::Result<usize>> {
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let entries: Vec<([u8; 16], [u8; 16], [u8; 16])> = {
        let mut state = state_write(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        state.entries.iter().map(|(k, (s, n))| (*k, *s, *n)).collect()
    };
    let count = entries.len();
    match save_to_path(&loaded.path, &loaded.identity, entries, max_kept) {
        Ok(()) => {
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state_write(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

#[cfg(test)]
fn save_to_dir(
    dir: &Path,
    identity: &[u8; IDENTITY],
    entries: Vec<([u8; 16], [u8; 16], [u8; 16])>,
    max_kept: usize,
) -> io::Result<()> {
    save_to_path(&identity_path(dir, identity), identity, entries, max_kept)
}

fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    if bytes.len() < HEADER || &bytes[..MAGIC.len()] != MAGIC || bytes[MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let mut entries = Entries::new();
    for record in bytes[HEADER..].chunks_exact(RECORD) {
        let key: [u8; 16] = record[0..16].try_into().ok()?;
        let scope: [u8; 16] = record[16..32].try_into().ok()?;
        let name: [u8; 16] = record[32..48].try_into().ok()?;
        entries.insert(key, (scope, name));
    }
    Some(entries)
}

fn decode_for_gc(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<HashMap<[u8; 16], [u8; 16]>> {
    decode(bytes, identity).map(|entries| entries.into_iter().map(|(k, (_, name))| (k, name)).collect())
}

fn encode(identity: &[u8; IDENTITY], mut entries: Vec<([u8; 16], [u8; 16], [u8; 16])>) -> Vec<u8> {
    entries.sort_unstable();
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(identity);
    for (key, scope, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&scope);
        bytes.extend_from_slice(&name);
    }
    bytes
}

fn encode_shard(identity: &[u8; IDENTITY], entries: &[([u8; 16], [u8; 16], [u8; 16])]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(HEADER + entries.len() * RECORD);
    bytes.extend_from_slice(SHARD_MAGIC);
    bytes.extend_from_slice(identity);
    for &(key, scope, name) in entries {
        bytes.extend_from_slice(&key);
        bytes.extend_from_slice(&scope);
        bytes.extend_from_slice(&name);
    }
    bytes
}

fn decode_shard(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Vec<([u8; 16], [u8; 16], [u8; 16])>> {
    if bytes.len() < HEADER || &bytes[..SHARD_MAGIC.len()] != SHARD_MAGIC || bytes[SHARD_MAGIC.len()..HEADER] != identity[..] {
        return None;
    }
    let body = &bytes[HEADER..];
    if body.len() % RECORD != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() / RECORD);
    for record in body.chunks_exact(RECORD) {
        let key: [u8; 16] = record[0..16].try_into().ok()?;
        let scope: [u8; 16] = record[16..32].try_into().ok()?;
        let name: [u8; 16] = record[32..48].try_into().ok()?;
        out.push((key, scope, name));
    }
    Some(out)
}

/// Writes an atomic offline-precompile warm-manifest shard into `dir` so
/// concurrent worker processes populate `warm-manifest-v2` without clobbering
/// one another. Parent merges shards cleanly via [`merge_shards`].
pub(crate) fn write_shard(
    dir: &Path,
    tag: &str,
    entries: &[([u8; 16], [u8; 16], [u8; 16])],
) -> io::Result<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let Some(identity) = MANIFEST.get().map(|l| l.identity).or_else(|| identity_now(dir)) else {
        return Ok(0);
    };
    let path = dir.join(format!("{SHARD_PREFIX}{tag}{SHARD_SUFFIX}"));
    let bytes = encode_shard(&identity, entries);
    write_whole(&path, &bytes)?;
    Ok(entries.len())
}

/// Merges all `warm-manifest.shard-*.bin` files in `dir` matching the current
/// build/driver/env identity into `warm-manifest-v2-<id>.bin` and removes the
/// consumed shard files. Stale shards from other identities are removed cleanly.
pub(crate) fn merge_shards(dir: &Path) -> io::Result<usize> {
    if parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref()) == Mode::Off {
        return Ok(0);
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e),
    };
    let mut shard_paths = Vec::new();
    for entry in rd.flatten() {
        let Ok(name) = entry.file_name().into_string() else { continue };
        if name.starts_with(SHARD_PREFIX) && name.ends_with(SHARD_SUFFIX) {
            shard_paths.push(entry.path());
        }
    }
    if shard_paths.is_empty() {
        return Ok(0);
    }
    let Some(identity) = MANIFEST.get().map(|l| l.identity).or_else(|| identity_now(dir)) else {
        return Ok(0);
    };
    let mut disk = load_from_dir(dir, &identity);
    let mut merged = 0usize;
    let mut dirty = false;
    let mut to_remove = Vec::new();
    for path in shard_paths {
        match std::fs::read(&path) {
            Ok(bytes) => match decode_shard(&bytes, &identity) {
                Some(recs) => {
                    for (k, s, n) in recs {
                        if disk.entries.insert(k, (s, n)) != Some((s, n)) {
                            dirty = true;
                        }
                        merged += 1;
                    }
                    to_remove.push(path);
                }
                None => {
                    // Remove finished shard from a superseded identity/corrupt tail so it cannot linger forever.
                    to_remove.push(path);
                }
            },
            Err(e) => {
                tracing::debug!(error = %e, path = %path.display(), "pipeline warm manifest: shard unreadable");
            }
        }
    }
    if dirty {
        let out: Vec<([u8; 16], [u8; 16], [u8; 16])> =
            disk.entries.iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
        let path = identity_path(dir, &identity);
        save_to_path(&path, &identity, out, MAX_MANIFESTS)?;
        if let Some(loaded) = MANIFEST.get()
            && loaded.identity == identity
        {
            let mut state = state_write(loaded);
            state.entries = disk.entries;
            state.dirty = false;
        }
    }
    for path in to_remove {
        let _ = std::fs::remove_file(&path);
    }
    if merged > 0 {
        tracing::info!(merged, dir = %dir.display(), "pipeline warm manifest: merged offline precompile shards");
    }
    Ok(merged)
}

/// Parses a 32-hex-digit string into raw 16 bytes (exposed for `pipeline::precompile`).
pub(super) fn parse_key16(text: &str) -> Option<[u8; 16]> {
    hex16(text)
}

fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let base = path.file_name().and_then(|n| n.to_str()).unwrap_or(FILE);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!("{base}.{}.{seq}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| rename_retried(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// AV-safe rename with short exponential backoff (`25/50/100 ms`, `26-mandy 1520c8932`, W9A+-7).
pub(super) fn rename_retried(from: &Path, to: &Path) -> io::Result<()> {
    let delays_ms = [25u64, 50, 100];
    let mut attempt = 0usize;
    loop {
        match std::fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if attempt < delays_ms.len() && is_transient_rename_err(&e) => {
                std::thread::sleep(std::time::Duration::from_millis(delays_ms[attempt]));
                attempt += 1;
            }
            Err(e) => return Err(e),
        }
    }
}

fn is_transient_rename_err(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

#[derive(Clone)]
struct Parts {
    dir: Vec<u8>,
    sources: [u8; 32],
    translation: [u8; 32],
    diagnostics: bool,
    driver: Option<u32>,
    blackwell: bool,
    sm_6_10: bool,
    dxr12_ser: bool,
    samplers: Vec<u8>,
    modules: [Vec<u8>; 2],
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(&self.sources);
        part(&self.translation);
        part(&[u8::from(self.diagnostics), u8::from(self.sm_6_10), u8::from(self.dxr12_ser)]);
        let mut driver = vec![u8::from(self.driver.is_some())];
        driver.extend_from_slice(&self.driver.unwrap_or(0).to_le_bytes());
        driver.push(u8::from(self.blackwell));
        part(&driver);
        part(&self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// Deterministic build-time fingerprint of the pipeline/shader source closure,
/// build config, and `rustc` version (`crates/larp-gpu/build.rs`), replacing
/// whole-exe hashing so non-pipeline CPU/HLE rebuilds keep warm manifests valid.
fn pipeline_sources_fingerprint() -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(env!("LARP_PIPELINE_SOURCES").as_bytes());
    h.update(b"\0");
    h.update(env!("LARP_BUILD_CONFIG").as_bytes());
    h.update(b"\0");
    h.update(env!("LARP_RUSTC_VERSION").as_bytes());
    *h.finalize().as_bytes()
}

fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    // Ensure HDR join settings are latched before hashing any per-entry scopes or settings.
    let _ = crate::hdr::hdr_enabled();
    let host = crate::host::host();
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        sources: pipeline_sources_fingerprint(),
        translation: translation_settings(),
        diagnostics: cfg!(feature = "diagnostics"),
        driver: host.and_then(|h| h.nvidia_driver_version()),
        blackwell: host.is_some_and(|h| h.is_nvidia_blackwell()),
        sm_6_10: crate::shader_replace::triangle_positions_supported(),
        dxr12_ser: crate::shader_replace::dxr12_ser_supported(),
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        env: blob_env(std::env::vars_os()),
    };
    Some(parts.identity())
}

/// Mirrors EVERY translation input in `crate::shader_cache::build()` so any
/// compiler/GPU capability/switch change invalidates the manifest cleanly.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::indirection_table_enabled())]);
    hash.update(&larp_shader::emit::target_shader_model().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&float_bits.to_le_bytes());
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
        // Scoped per-shader via `by_hash::rules_for` (tag 12) -> `entry_scope_for` +
        // `created::emit_rules_stamp`; constant `0u8` keeps existing warm manifests intact.
        0u8,
    ]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    crate::shader_cache::hash_active_switches(&mut hash, false);
    *hash.finalize().as_bytes()
}

fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: terminated string; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: module handle and buffer of length ROOM.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

fn module_bytes(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    (key.starts_with("LARP_") || key.starts_with("VKD3D_"))
        && !larp_game::flags::is_runtime_only(&key)
}

fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| affects_blobs(key))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_encode_decode_and_warm_decision() {
        let id = [0x5Au8; 32];
        let k1 = hex16("0123456789abcdef0123456789abcdef").unwrap();
        let s1 = [0xA5u8; 16];
        let n1 = hex16("fedcba9876543210fedcba9876543210").unwrap();
        let mut bytes = encode(&id, vec![(k1, s1, n1)]);
        bytes.extend_from_slice(&[0xFF; 7]); // torn tail ignored
        let decoded = decode(&bytes, &id).unwrap();
        assert_eq!(decoded.get(&k1), Some(&(s1, n1)));
        assert!(decode(&bytes, &[0x11; 32]).is_none());

        // Per-pipeline entry_scope mismatch must reject stale blob even when key matches.
        let mut entries = Entries::new();
        assert!(described_into(&mut entries, "0123456789abcdef0123456789abcdef", s1, Some("fedcba9876543210fedcba9876543210"), false));
        assert_eq!(entries.get(&k1), Some(&(s1, n1)));
        let s2 = [0x3Cu8; 16];
        assert!(entries.get(&k1).is_some_and(|&(stored, _)| stored != s2));
        assert!(described_into(&mut entries, "0123456789abcdef0123456789abcdef", s2, Some("fedcba9876543210fedcba9876543210"), false));
        assert_eq!(entries.get(&k1), Some(&(s2, n1)));

        assert_eq!(warm_decision(Mode::On, true, true, true), Warm::Skip);
        assert_eq!(warm_decision(Mode::Verify, true, true, true), Warm::Verify);
        assert_eq!(warm_decision(Mode::On, true, true, false), Warm::Normal);
        assert_eq!(warm_decision(Mode::Off, true, true, true), Warm::Normal);
        assert_eq!(warm_decision(Mode::On, false, true, true), Warm::Normal);
    }

    #[test]
    fn runtime_only_and_float_mode_affect_identity_properly() {
        assert!(!affects_blobs(OsStr::new("LARP_WARM")));
        assert!(!affects_blobs(OsStr::new("LARP_CONTROLS")));
        assert!(!affects_blobs(OsStr::new("LARP_SUBRENDER_WORKERS")));
        assert!(!affects_blobs(OsStr::new("LARP_CACHE_DIR")));
        assert!(!affects_blobs(OsStr::new("LARP_BENCH")));
        assert!(!affects_blobs(OsStr::new("LARP_CAPTURE_HUDLESS")));
        assert!(!affects_blobs(OsStr::new("LARP_CAPTURE_BURST")));
        assert!(!affects_blobs(OsStr::new("LARP_RESOLUTION")));
        assert!(!affects_blobs(OsStr::new("LARP_UPSCALER_SCALE")));
        assert!(!affects_blobs(OsStr::new("LARP_PERF_OVERLAY")));
        assert!(!affects_blobs(OsStr::new("LARP_OVERLAY_THEME")));
        assert!(!affects_blobs(OsStr::new("LARP_LOOSE_WINDOW_KB")));
        assert!(!affects_blobs(OsStr::new("LARP_PROACTIVE_WAKE")));
        assert!(!affects_blobs(OsStr::new("LARP_GPU_DETILE")));
        assert!(affects_blobs(OsStr::new("LARP_GLOBAL_ROOT_SIG")));
        assert!(affects_blobs(OsStr::new("LARP_DISTANT_RT_SHADOWS")));
        assert!(affects_blobs(OsStr::new("LARP_SHADER_REPLACE")));
        assert!(!affects_blobs(OsStr::new("LARP_HEAT_HAZE")), "LARP_HEAT_HAZE is live via effects.rs (+0xAA_1290), zero shader-cache impact");
        for var in [
            "LARP_SHADOW_CLASSIFIER_EXT",
            "LARP_NATIVE_QUAD",
            "LARP_INTEL_LOW_SCRATCH",
            "LARP_BATTLEMAGE_RT_COPIES",
            "LARP_INTEL_FAMILY",
            "LARP_SPLIT_UNREAD",
            "LARP_DISCARD_ZERO",
            "LARP_S3_FAST_CLEAR",
            "LARP_LIST_TYPE_GUARD",
            "LARP_COPY_FIRST_FEED",
            "LARP_WATER_CLEAR",
            "LARP_RT_REFIT_LEASE",
            "LARP_RT_LEAF_OPAQUE",
            "LARP_RT_REHYDRATE_COMPACT",
            "LARP_RT_RECORD_SCRATCH",
            "LARP_RT_OMM",
            "LARP_RT_MEGAKERNEL",
            "LARP_PIX",
            "LARP_CAPTURE_FULL",
            "LARP_CAPTURE_FULLRES",
            "LARP_PRESENT_VSYNC",
            "LARP_VSYNC",
            "LARP_COMMIT_PRESSURE",
            "LARP_RT_SER",
            "LARP_WORK_GRAPHS",
            "LARP_REFLECTION_RATES",
            "LARP_FG_NOTICE",
            "LARP_STAGE_CACHE_WAYS",
            "LARP_WAR_NO_ACCESS",
            "LARP_DISCARD_POISON",
            "LARP_DISCARD_CLASSIFY",
            "LARP_DISCARD_WHITELIST",
            "LARP_ASYNC_RESIDENT",
            "LARP_AGS",
            "LARP_FSR_CYBOMAN_PATH",
            "LARP_TITLEFIXES",
            "LARP_STAGING_KEEP_S",
            "LARP_AUTO_DETILE_BYTES",
            "LARP_D3D_BG_CORES",
            "LARP_DSTORAGE_UNBUFFERED",
            "LARP_SCOPED_SENDS",
            "LARP_XMEM_LARGE_PAGES",
            "LARP_RECOMP_BUILD_B",
            "LARP_BARRIER_GRAPH",
            "LARP_VM_BUDGET_MB",
            "LARP_POOL_ROOM",
            "LARP_VIEW_FINISH_GUARD",
            "LARP_INSTANCE_LIST_GUARD",
            "LARP_MOUSE_TURN_FREE",
            "LARP_LOADED_DETILE",
            "LARP_FILLED_LEVELS",
            "LARP_DSTORAGE_STORE_ZLIB",
            "LARP_DSTORAGE_ZLIB_CAP_MB",
            "LARP_DSTORAGE_TAIL_SMT",
            "LARP_OVERLAY_PAD_CHORD",
            "LARP_SDL",
            "LARP_MIXED_INPUT",
            "LARP_TRUEKEYS",
            "LARP_PAD_PARTIAL_TRIGGER",
            "LARP_PREFER_DUALSENSE",
            "LARP_DS_POLICE_RADIO",
            "LARP_DS_SPEAKER_GAIN_DB",
            "LARP_FOV_ZOOM",
            "LARP_ZOOM_SENS",
            "LARP_RT_COPY_DISJOINT",
            "LARP_RT_COMPACT_TITLE_SPILLS",
            "LARP_COPY_SLAB_BUDGET_GATE",
            "LARP_KEEP_COMPUTE",
            "LARP_PSO_IDLE_HYDRATE",
            "LARP_XEFG_UI_MODE",
            "LARP_RR_HIT_DISTANCE",
            "LARP_DLSS_RR_SCALE",
            "LARP_DOF",
            "LARP_IA_DEDUP",
            "LARP_RT_GATHER_BARRIER",
            "LARP_RT_PRIMARY_ISOLATE",
            "LARP_AMD_REPLACE_EXCLUDE",
            "LARP_COMMITTED_GUARD",
            "LARP_PHONE_SCREEN",
            "LARP_COMMAND_MEMORY",
            "LARP_BIND_SPARE_TRIM",
            "LARP_CARD_WAIT_BOUND_S",
            "LARP_SEND_AS_PREPARED",
            "LARP_SEND_AS_PREPARED_PARTS",
            "LARP_HOST_NATIVE16",
            "LARP_FG_VBLANK_PACE",
            "LARP_HDR_WHITE_CLIP",
            "LARP_HDR_DITHER",
            "LARP_AMBIENT_RED_SCRUB",
            "LARP_CS_SPIN_FLOOR",
            "LARP_NO_LETTERBOX",
            "LARP_FLIGHT_RECORDER",
            "LARP_FRAME_AHEAD",
            "LARP_FRAME_PACING",
            "LARP_EVEN_PACING",
            "LARP_WAITABLE_LATENCY",
            "LARP_DISPLAY_MODE",
            "LARP_D3D12_DRED",
            "LARP_ANTILAG2",
            "LARP_PARALLEL_ENCODE_WORKERS",
        ] {
            assert!(!affects_blobs(OsStr::new(var)), "{var} must be zero-cache runtime-only");
        }
        assert_ne!(translation_settings_for(0), translation_settings_for(1));
    }

    /// Scans a Rust source file for quoted uppercase env-var-like string literals
    /// (`"LARP_..."`, `"RAVANA_..."`, etc.) in a single O(n) pass.
    fn collect_quoted_env_tokens(bytes: &[u8], out: &mut std::collections::HashSet<String>) {
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let start = i + 1;
                let mut j = start;
                let mut valid = j < bytes.len() && bytes[j].is_ascii_uppercase();
                let mut has_underscore = false;
                while j < bytes.len() && bytes[j] != b'"' {
                    let b = bytes[j];
                    if b == b'_' {
                        has_underscore = true;
                    } else if !b.is_ascii_uppercase() && !b.is_ascii_digit() {
                        valid = false;
                        break;
                    }
                    j += 1;
                }
                if valid && has_underscore && j < bytes.len() && bytes[j] == b'"' && j - start >= 5 {
                    if let Ok(token) = std::str::from_utf8(&bytes[start..j]) {
                        out.insert(token.to_owned());
                    }
                    i = j + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    /// Scans only explicit `var("...")` / `var_os("...")` calls (used for `manifest.rs`
    /// and `precompile.rs` so mirror constant tables cannot hide phantom entries).
    fn collect_direct_env_reads(text: &str, out: &mut std::collections::HashSet<String>) {
        for needle in ["var(\"", "var_os(\""] {
            let mut rest = text;
            while let Some(pos) = rest.find(needle) {
                rest = &rest[pos + needle.len()..];
                if let Some(end) = rest.find('"') {
                    let token = &rest[..end];
                    if token.len() >= 5
                        && token.contains('_')
                        && token.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
                    {
                        out.insert(token.to_owned());
                    }
                }
            }
        }
    }

    fn walk_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n == "target" || n == ".git") {
                    continue;
                }
                walk_rs_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    #[test]
    fn runtime_only_entries_all_have_live_code_references() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/larp-gpu must live under workspace root");
        let mut files = Vec::new();
        walk_rs_files(&root.join("crates"), &mut files);
        walk_rs_files(&root.join("apps"), &mut files);
        assert!(files.len() > 50, "expected workspace Rust sources under {}", root.display());

        let mut live = std::collections::HashSet::with_capacity(2048);
        for file in files {
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let norm = file.to_string_lossy().replace('\\', "/");
            if norm.ends_with("crates/larp-gpu/src/pipeline/manifest.rs")
                || norm.ends_with("apps/larp/src/precompile.rs")
            {
                collect_direct_env_reads(&text, &mut live);
            } else {
                collect_quoted_env_tokens(text.as_bytes(), &mut live);
            }
        }

        let missing_runtime: Vec<&str> = RUNTIME_ONLY
            .iter()
            .copied()
            .filter(|&k| !live.contains(k))
            .collect();
        assert!(
            missing_runtime.is_empty(),
            "phantom entries in manifest::RUNTIME_ONLY with zero live references: {missing_runtime:?}"
        );

        let missing_places: Vec<&str> = PLACES
            .iter()
            .copied()
            .filter(|&k| !live.contains(k))
            .collect();
        assert!(
            missing_places.is_empty(),
            "phantom entries in manifest::PLACES with zero live references: {missing_places:?}"
        );

        let dead_prefixes: Vec<&str> = RUNTIME_ONLY_PREFIXES
            .iter()
            .copied()
            .filter(|&p| !live.iter().any(|k| k.starts_with(p)))
            .collect();
        assert!(
            dead_prefixes.is_empty(),
            "phantom prefixes in manifest::RUNTIME_ONLY_PREFIXES matching zero live vars: {dead_prefixes:?}"
        );
    }

    #[test]
    fn runtime_only_has_no_duplicates_or_shader_keyed_overlap() {
        let mut seen = std::collections::HashSet::with_capacity(RUNTIME_ONLY.len() + PLACES.len());
        for &key in RUNTIME_ONLY {
            assert!(seen.insert(key), "duplicate key in manifest::RUNTIME_ONLY: {key}");
        }
        for &key in PLACES {
            assert!(
                seen.insert(key),
                "duplicate key in manifest::PLACES or overlap with RUNTIME_ONLY: {key}"
            );
        }
        let mut seen_prefixes = std::collections::HashSet::with_capacity(RUNTIME_ONLY_PREFIXES.len());
        for &prefix in RUNTIME_ONLY_PREFIXES {
            assert!(
                seen_prefixes.insert(prefix),
                "duplicate prefix in manifest::RUNTIME_ONLY_PREFIXES: {prefix}"
            );
        }

        // No exact entry in RUNTIME_ONLY or PLACES may shadow a shader-keyed switch
        // (except `LARP_HOST_NATIVE16`, which is explicitly hashed via resolved
        // `native_f16()` in `translation_settings_for`).
        let switches: std::collections::HashSet<&str> = larp_shader::SWITCHES.iter().copied().collect();
        let bad_overlap: Vec<&str> = RUNTIME_ONLY
            .iter()
            .chain(PLACES.iter())
            .copied()
            .filter(|&k| k != "LARP_HOST_NATIVE16" && switches.contains(k))
            .collect();
        assert!(
            bad_overlap.is_empty(),
            "shader-keyed larp_shader::SWITCHES entries must not appear in RUNTIME_ONLY/PLACES: {bad_overlap:?}"
        );

        // Critical non-SWITCHES shader-keyed vars must remain cache-affecting (`affects_blobs == true`).
        for shader_keyed in [
            "LARP_HOST_FLOAT",
            "LARP_PS_UNIFORM_SKIP",
            "LARP_GLOBAL_ROOT_SIG",
            "LARP_DISTANT_RT_SHADOWS",
            "LARP_SHADER_REPLACE",
            "LARP_SCENE_OPT",
            "LARP_ULTRA_GI_REFLECTIONS",
        ] {
            assert!(
                affects_blobs(OsStr::new(shader_keyed)),
                "shader-keyed env var {shader_keyed} must NOT be excluded from warm manifest identity"
            );
        }
    }

    fn temp_manifest_dir(label: &str) -> PathBuf {
        static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let seq = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-manifest-{label}-{}-{nonce}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn per_identity_manifests_survive_toggle_lru_prune_and_legacy_fallback() {
        assert!(is_identity_manifest_name("warm-manifest-v2-0123456789abcdef.bin"));
        for bad in [
            FILE,
            "warm-manifest-v2-0123456789ABCDEF.bin",
            "warm-manifest-v2-0123456789abcde.bin",
            "warm-manifest-v2-0123456789abcdef0.bin",
            "warm-manifest-v2-0123456789abcdeg.bin",
            "warm-manifest-v2-0123456789abcdef.bin.1.0.tmp",
        ] {
            assert!(!is_identity_manifest_name(bad), "unexpected match for {bad}");
        }

        let dir = temp_manifest_dir("lru-and-legacy");
        let make_id = |tag: u8| {
            let mut id = [tag; IDENTITY];
            id[31] = tag.wrapping_add(1);
            id
        };
        let (id1, id2, id3, id4) = (make_id(0x10), make_id(0x20), make_id(0x30), make_id(0x40));
        let entry = |t: u8| vec![([t; 16], [t + 1; 16], [t + 2; 16])];

        // Legacy fallback loads without clobbering warm-manifest-v2.bin.
        let legacy_path = dir.join(FILE);
        let legacy_bytes = encode(&id1, entry(1));
        std::fs::write(&legacy_path, &legacy_bytes).unwrap();
        let hit_legacy = load_from_dir(&dir, &id1);
        assert_eq!(hit_legacy.source, DiskSource::Legacy);
        assert_eq!(hit_legacy.entries.get(&[1; 16]), Some(&([2; 16], [3; 16])));

        // Saving id2..id4 writes per-identity files and leaves legacy file untouched.
        save_to_dir(&dir, &id1, entry(1), 3).unwrap();
        save_to_dir(&dir, &id2, entry(2), 3).unwrap();
        save_to_dir(&dir, &id3, entry(3), 3).unwrap();
        assert_eq!(std::fs::read(&legacy_path).unwrap(), legacy_bytes);

        let set_mtime = |id: &[u8; IDENTITY], secs: u64| {
            let t = std::time::SystemTime::now() - std::time::Duration::from_secs(secs);
            std::fs::OpenOptions::new()
                .write(true)
                .open(identity_path(&dir, id))
                .unwrap()
                .set_modified(t)
                .unwrap();
        };
        set_mtime(&id1, 300);
        set_mtime(&id2, 200);
        set_mtime(&id3, 100);
        // Touching id1 on load makes id2 the oldest, so saving id4 prunes id2.
        assert_eq!(load_from_dir(&dir, &id1).source, DiskSource::Identity);
        save_to_dir(&dir, &id4, entry(4), 3).unwrap();
        assert!(!identity_path(&dir, &id2).exists());
        assert!(identity_path(&dir, &id1).is_file());
        assert!(identity_path(&dir, &id3).is_file());
        assert!(identity_path(&dir, &id4).is_file());

        // 64-bit prefix collision rejects full 32-byte header mismatch.
        let mut id_coll = id1;
        id_coll[8] ^= 0xFF;
        assert_eq!(identity_path(&dir, &id_coll), identity_path(&dir, &id1));
        assert_eq!(load_from_dir(&dir, &id_coll).source, DiskSource::Stale);

        // Failed flush leaves dirty = true, zero .tmp leftovers, and does not prune.
        let blocked = dir.join("blocked-dir");
        std::fs::create_dir_all(&blocked).unwrap();
        let mut entries = Entries::new();
        entries.insert([9; 16], ([8; 16], [7; 16]));
        let failing = Loaded {
            mode: Mode::On,
            path: blocked,
            identity: [0x99; IDENTITY],
            state: RwLock::new(State { entries, dirty: true }),
        };
        assert!(flush_loaded(&failing, 2).expect("dirty flush").is_err());
        assert!(state_read(&failing).dirty);
        let has_tmp = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
        assert!(!has_tmp, "no .tmp left after write/failure");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_manifest_shards_encode_decode_roundtrip() {
        let id = [0x42u8; IDENTITY];
        let recs = vec![
            ([1u8; 16], [2u8; 16], [3u8; 16]),
            ([4u8; 16], [5u8; 16], [6u8; 16]),
        ];
        let raw = encode_shard(&id, &recs);
        assert_eq!(decode_shard(&raw, &id), Some(recs));
        assert_eq!(decode_shard(&raw, &[0x99u8; IDENTITY]), None);
        assert_eq!(decode_shard(&raw[..raw.len() - 1], &id), None);
    }

    #[test]
    fn prune_manifests_keeps_full_catalog_ahead_of_small_manifests() {
        let dir = std::env::temp_dir().join(format!(
            "larp-manifest-prune-full-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let full_id = [0x11u8; IDENTITY];
        let full_entries: Vec<_> = (0..20_001u32)
            .map(|i| {
                let mut k = [0u8; 16];
                k[..4].copy_from_slice(&i.to_le_bytes());
                (k, [0x22; 16], [0x33; 16])
            })
            .collect();
        let full_path = identity_path(&dir, &full_id);
        save_to_path(&full_path, &full_id, full_entries, MAX_MANIFESTS).unwrap();

        // Write 3 newer small manifests and prune down to max_kept = 3 (own + 2 others).
        // The older full-catalog manifest must survive ahead of the older small manifest.
        let small1 = identity_path(&dir, &[0x21; IDENTITY]);
        let small2 = identity_path(&dir, &[0x22; IDENTITY]);
        let own = identity_path(&dir, &[0x23; IDENTITY]);
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&small1, &[0x21; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 64).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&small2, &[0x22; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 64).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        save_to_path(&own, &[0x23; IDENTITY], vec![([1; 16], [2; 16], [3; 16])], 3).unwrap();

        assert!(full_path.exists(), "full-catalog manifest must survive small-manifest churn");
        assert!(small2.exists(), "newest small manifest kept");
        assert!(own.exists(), "own manifest kept");
        assert!(!small1.exists(), "oldest small manifest pruned first");
        assert_eq!(MAX_MANIFESTS, 64);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn switching_the_mesh_link_rejects_a_stale_warm_manifest() {
        assert!(!affects_blobs(OsStr::new("LARP_BG_THREAD_STATS")));
        assert!(!RUNTIME_ONLY.contains(&"LARP_MESH_LINK"));
        assert!(affects_blobs(OsStr::new("LARP_MESH_LINK")));
        let identity = |value: Option<&str>| {
            let p = Parts {
                dir: b"test".to_vec(),
                sources: [1u8; 32],
                translation: [2u8; 32],
                diagnostics: false,
                driver: Some(58_000),
                blackwell: false,
                sm_6_10: false,
                dxr12_ser: false,
                samplers: vec![3u8; 32],
                modules: [vec![4u8; 32], vec![5u8; 32]],
                env: blob_env(
                    value
                        .map(|v| (OsString::from("LARP_MESH_LINK"), OsString::from(v)))
                        .into_iter(),
                ),
            };
            p.identity()
        };
        let recs = vec![([1u8; 16], [2u8; 16], [3u8; 16])];
        let linked = encode(&identity(None), recs.clone());
        assert!(decode(&linked, &identity(None)).is_some());
        assert!(decode(&linked, &identity(Some("0"))).is_none());
        let unlinked = encode(&identity(Some("0")), recs);
        assert!(decode(&unlinked, &identity(None)).is_none());
    }

    #[test]
    fn settings_schema_cache_flags_match_manifest() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("crates/larp-gpu must live under workspace root");
        let path = root.join("crates/larp-game/src/settings.rs");
        let src = std::fs::read_to_string(&path).expect("read larp-game/src/settings.rs");
        let start = src
            .find("pub const SETTINGS_SCHEMA: &[SettingDef] = &[")
            .expect("SETTINGS_SCHEMA declaration");
        let rest = &src[start..];
        let end = rest.find("\n];").expect("SETTINGS_SCHEMA closing bracket");
        let body = &rest[..end];

        let mut seen_keys = std::collections::HashSet::new();
        let mut count = 0usize;
        let mut cache_affecting = Vec::new();

        for line in body.lines() {
            let trimmed = line.trim();
            if !trimmed.starts_with("SettingDef {") {
                continue;
            }
            let field = |name: &str| -> String {
                let needle = format!("{name}: \"");
                let i = trimmed
                    .find(&needle)
                    .unwrap_or_else(|| panic!("missing {name} in: {trimmed}"))
                    + needle.len();
                let j = trimmed[i..]
                    .find('"')
                    .unwrap_or_else(|| panic!("unterminated {name} in: {trimmed}"));
                trimmed[i..i + j].to_owned()
            };
            let key = field("key");
            let env = field("env");
            let affects = if trimmed.contains("affects_shader_cache: true") {
                true
            } else if trimmed.contains("affects_shader_cache: false") {
                false
            } else {
                panic!("missing affects_shader_cache bool in: {trimmed}");
            };
            assert!(
                seen_keys.insert(key.clone()),
                "duplicate key in SETTINGS_SCHEMA: {key}"
            );
            count += 1;
            if affects {
                cache_affecting.push(key.clone());
            }
            if !env.is_empty() {
                assert_eq!(
                    affects,
                    affects_blobs(OsStr::new(&env)),
                    "manifest drift for {key} ({env}): schema affects_shader_cache={affects} vs manifest affects_blobs={}",
                    affects_blobs(OsStr::new(&env))
                );
            }
        }

        assert!(count >= 197, "expected >= 197 SETTINGS_SCHEMA entries, found {count}");
        assert_eq!(
            cache_affecting,
            vec!["distant_rt_shadows".to_owned()]
        );
        for drifted in [
            "panel_advanced_info",
            "upscaler_sharpener",
            "raw_reflections",
            "texture_sharpness",
            "color_filter",
            "phone_touch",
            "advisor",
        ] {
            assert!(seen_keys.contains(drifted), "missing key in SETTINGS_SCHEMA: {drifted}");
        }
        assert!(!affects_blobs(OsStr::new("LARP_NO_ADVISOR")));
    }

    #[test]
    fn runtime_only_slice_is_single_source_of_truth_with_larp_game_flags() {
        assert_eq!(
            runtime_only_slice().as_ptr(),
            larp_game::flags::RUNTIME_ONLY_ENV_VARS.as_ptr()
        );
        assert!(std::ptr::eq(
            runtime_only_slice(),
            larp_game::flags::RUNTIME_ONLY_ENV_VARS
        ));
        assert_eq!(
            larp_game::flags::FLAGS_REGISTRY.len(),
            runtime_only_slice().len()
        );
        for &var in runtime_only_slice() {
            assert!(
                !affects_blobs(OsStr::new(var)),
                "RUNTIME_ONLY_ENV_VARS entry {var} must not affect blobs"
            );
        }
    }
}
