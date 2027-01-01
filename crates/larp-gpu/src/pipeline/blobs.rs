//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s under Proton, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry's name is split into its first two hex digits and the rest.
//!   Native Windows uses a directory for the adapter, driver and PIX mode,
//!   or keeps blobs in process if that identity is unavailable.
//!   Each file has a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter, driver or vkd3d-proton
//!   build (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`): vkd3d-proton's `d3d12_cached_pipeline_state_validate`.
//!   The pipeline is then created without it, the code counted, and the
//!   entry replaced.
//!   Under vkd3d-proton each such host has a folder of its own
//!   ([`vkd3d_host`]), so only a blob it finds damaged is refused there.
//! - Under vkd3d-proton a pipeline made without a library has a
//!   `VkPipelineCache` of its own, and its blob holds that cache's data and
//!   the pipeline's SPIR-V, while vkd3d-proton keeps no cache of its own
//!   ([`prepare_host`]); with its own cache a blob holds no driver data.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_DRIVER_INTERNAL_ERROR,
};
use windows::core::{Error, HRESULT};

#[path = "replaced.rs"]
#[allow(dead_code)]
pub(crate) mod replaced;

#[cfg(test)]
#[path = "blobs/hardware_test.rs"]
mod hardware_test;
#[cfg(test)]
#[path = "blobs/tests.rs"]
mod tests;

/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    // The launcher can point elsewhere and process-local PSOs never create a
    // blob shard; ensure the root directory exists for `created::save` (W11E-6f).
    if let Err(error) = std::fs::create_dir_all(&dir) {
        tracing::warn!(%error, path = %dir.display(), "pipeline cache directory unavailable");
    }
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
    pub(crate) pix: bool,
    /// The D3D12 runtime's SDK version (`ID3D12DeviceConfiguration`): a
    /// blob made under one runtime is refused by another with
    /// `D3D12_ERROR_DRIVER_VERSION_MISMATCH`, so runs with and without a
    /// preview runtime must keep separate folders.
    pub(crate) sdk: u32,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device and its capture mode have been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

enum Scope<'a> {
    NativeWindows(Option<WindowsIdentity>),
    Wine { pix: bool, vkd3d: Option<&'a str> },
}

/// Whether PIX's GPU capture library is active in this process (either loaded
/// by [`crate::pix::load`] or injected externally by `pixtool`). PIX hooks
/// `ID3D12PipelineLibrary1::StorePipeline` and can return `S_OK` while
/// serializing header-only empty shards, so `LibShardVault` skips it.
fn pix_loaded() -> bool {
    if crate::pix::capturing() {
        return true;
    }
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::core::w;
    // SAFETY: read-only lookup for an already-loaded module; refcount unchanged.
    unsafe { GetModuleHandleW(w!("WinPixGpuCapturer.dll")) }.is_ok()
}

/// Rejects empty or header-only `ID3D12PipelineLibrary1` blobs (e.g. a
/// 16-byte GUID followed exclusively by zero bytes when a capture hook
/// intercepts `StorePipeline` and returns `S_OK` without retaining PSOs).
fn is_valid_lib_shard_blob(buf: &[u8]) -> bool {
    buf.len() > 16 && (buf.len() > 1024 || buf[16..].iter().any(|&b| b != 0))
}

/// Whether `renderdoc.dll` is injected into this process (checked once via
/// `GetModuleHandleW` without incrementing its refcount). RenderDoc wraps
/// `ID3D12Device1::CreatePipelineLibrary` and rejects native `-plain` shards,
/// so it must stay isolated in its own `-rdoc` scope.
pub(super) fn renderdoc_loaded() -> bool {
    static LOADED: OnceLock<bool> = OnceLock::new();
    *LOADED.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::core::w;
        // SAFETY: read-only lookup for an already-loaded module; refcount unchanged.
        unsafe { GetModuleHandleW(w!("renderdoc.dll")) }.is_ok()
    })
}

/// Mode suffix embedded in native Windows pipeline-blob scope directories
/// (`blobs-windows-v1-<adapter>-<driver>-<mode>-sdk<sdk>`).
pub(super) fn native_scope_mode(pix: bool, renderdoc: bool) -> &'static str {
    match (pix, renderdoc) {
        (true, true) => "pix-rdoc",
        (true, false) => "pix",
        (false, true) => "rdoc",
        (false, false) => "plain",
    }
}

/// Native Windows pipeline-blob scope directory for `identity` and `renderdoc`.
pub(super) fn native_scope_dir(root: &Path, identity: WindowsIdentity, renderdoc: bool) -> PathBuf {
    let adapter = blake3::Hash::from_bytes(identity.adapter);
    let mode = native_scope_mode(identity.pix, renderdoc);
    root.join(format!("blobs-windows-v1-{adapter}-{:016x}-{mode}-sdk{}", identity.driver, identity.sdk))
}

/// Appends `-compat{:02x}` to `base` strictly when `legacy_mask != 0`, leaving
/// native modern-GPU cache directories byte-for-byte identical (`NM-0f`).
pub(super) fn scope_dir_with_legacy(base: PathBuf, legacy_mask: u8) -> PathBuf {
    if legacy_mask == 0 {
        return base;
    }
    let mut name = base.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(format!("-compat{legacy_mask:02x}"));
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn scope_entries_dir_for_legacy(
    root: &Path,
    scope: &Scope<'_>,
    renderdoc: bool,
    legacy_mask: u8,
) -> Option<PathBuf> {
    let base = match scope {
        Scope::NativeWindows(Some(identity)) => Some(native_scope_dir(root, *identity, renderdoc)),
        Scope::NativeWindows(None) => None,
        Scope::Wine { pix: true, .. } if renderdoc => Some(root.join("blobs-pix-rdoc")),
        Scope::Wine { pix: false, .. } if renderdoc => Some(root.join("blobs-rdoc")),
        Scope::Wine { pix: true, .. } => Some(root.join("blobs-pix")),
        Scope::Wine { pix: false, vkd3d: Some(host) } => Some(root.join(format!("blobs-{host}"))),
        Scope::Wine { pix: false, vkd3d: None } => Some(root.join("blobs")),
    }?;
    Some(scope_dir_with_legacy(base, legacy_mask))
}

fn scope_entries_dir(root: &Path, scope: &Scope<'_>, renderdoc: bool) -> Option<PathBuf> {
    scope_entries_dir_for_legacy(root, scope, renderdoc, crate::legacy::mask())
}

/// Whether `LibShardVault::open` may unlink a shard whose index is invalid or
/// whose `CreatePipelineLibrary` call returned `Err(_)`. Under RenderDoc, the
/// wrapped device rejects native shards, so we never delete shard files on disk.
#[inline]
fn should_prune_failed_lib_shard(renderdoc: bool) -> bool {
    !renderdoc
}

type Pending = Mutex<HashMap<String, Arc<[u8]>>>;

fn parse_hex_pair(prefix: &str, rest: &str) -> Option<[u8; 16]> {
    let pb = prefix.as_bytes();
    let rb = rest.as_bytes();
    if pb.len() != 2 || rb.len() != 30 {
        return None;
    }
    let hex = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 16];
    out[0] = (hex(pb[0])? << 4) | hex(pb[1])?;
    for i in 0..15 {
        out[i + 1] = (hex(rb[2 * i])? << 4) | hex(rb[2 * i + 1])?;
    }
    Some(out)
}

fn parse_blob_key(name: &str) -> Option<[u8; 16]> {
    if name.len() != 32 {
        return None;
    }
    parse_hex_pair(&name[..2], &name[2..])
}

fn format_blob_key(key: &[u8; 16]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(32);
    for b in key {
        let _ = write!(out, "{b:02x}");
    }
    out
}

struct Store {
    entries: Option<PathBuf>,
    /// Optional append-only memory-mapped packed blob vault (`blobs.pack` +
    /// `blobs.pack.idx`, Stage 2.1 Wall 20) replacing ~95k loose NTFS opens
    /// with O(1) zero-copy mmap reads while staying 100% backward-compatible
    /// with existing loose caches.
    pack: Option<Arc<PackVault>>,
    /// Wave E.2 (Wall V2-24): append-only 64-128 MiB mmap-backed sharded
    /// `ID3D12PipelineLibrary1` vault (`lib/shard-NNNN.lib` + `.idx`) initialized
    /// lazily once the D3D12 device is alive. Unlocks cross-PSO driver SASS stage
    /// deduplication and 5-10x faster `Load*Pipeline` without monolithic rewrite stalls.
    lib_vault: OnceLock<Option<Arc<LibShardVault>>>,
    /// Entries awaiting the writer, or retained for this process when the
    /// native device's identity could not be established.
    pending: Arc<Pending>,
    /// Number of entries currently in `pending`: lets hot lookups skip the
    /// `pending` mutex completely when no blob writes are in flight.
    pending_count: Arc<AtomicUsize>,
    /// One-time parallel `read_dir` snapshot of valid blob names on disk behind
    /// a `RwLock` as packed 16-byte keys (zero per-entry `String` heap allocs
    /// across ~95,000 cached blobs).
    disk_index: OnceLock<RwLock<crate::host::FastSet<[u8; 16]>>>,
}

const PACK_FILE: &str = "blobs.pack";
const PACK_IDX_FILE: &str = "blobs.pack.idx";
const PACK_LOCK_FILE: &str = "blobs.pack.lock";
const PACK_SHARD_PREFIX: &str = "blobs.pack.shard-";
const PACK_SHARD_SUFFIX: &str = ".bin";
const PACK_SHARD_MAGIC: &[u8; 8] = b"VICPSH01";
const PACK_MAGIC: &[u8; 8] = b"VICPACK1";
const PACK_IDX_MAGIC: &[u8; 8] = b"VICPIDX1";
const PACK_REC_HDR: usize = 16 + 8 + 16; // key + len + blake3_16
const PACK_IDX_HDR: usize = 8 + 8 + 8;   // magic + pack_len + count
const PACK_IDX_REC: usize = 16 + 8 + 8 + 16; // key + offset + len + blake3_16
const PACK_IDX_TRAILER: usize = 16;      // blake3_16 of header+records

/// Outcome of loading `blobs.pack.idx` (adapted from `111-robo/packfile.rs`,
/// `GPL-3.0-or-later`), separating missing, corrupt, and transient I/O errors
/// so corrupt headers or transient lock errors never silently wipe the cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackIndexOutcome {
    Loaded(u64),
    Missing,
    Corrupt,
    IoError,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackEntry {
    /// Byte offset of payload inside `blobs.pack` (past record header).
    offset: u64,
    /// Byte length of payload.
    len: u64,
    /// First 16 bytes of `blake3::hash(payload)`.
    hash16: [u8; 16],
}

/// Read-only Windows memory mapping of the initial immutable prefix of `blobs.pack`.
struct PackMapping {
    mapping: windows_sys::Win32::Foundation::HANDLE,
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    _file: std::fs::File,
}

// SAFETY: `PackMapping` exposes an immutable read-only OS file mapping whose
// handles are owned exclusively by this struct and released once on `Drop`.
unsafe impl Send for PackMapping {}
unsafe impl Sync for PackMapping {}

impl PackMapping {
    fn open(path: &Path, map_len: usize) -> std::io::Result<Self> {
        use std::os::windows::fs::OpenOptionsExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};
        if map_len == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty pack"));
        }
        let file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(path)?;
        let max = u64::try_from(map_len).unwrap_or(u64::MAX);
        // SAFETY: `file` is a valid open handle; `max` is within file bounds.
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle().cast(),
                std::ptr::null(),
                PAGE_READONLY,
                (max >> 32) as u32,
                max as u32,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: `mapping` is valid and `map_len <= max`.
        let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, map_len) };
        if view.Value.is_null() {
            // SAFETY: closing newly created mapping on MapViewOfFile failure.
            unsafe { CloseHandle(mapping) };
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self { mapping, view, len: map_len, _file: file })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `view.Value` is mapped read-only for `self.len` bytes until `Drop`.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast::<u8>(), self.len) }
    }
}

impl Drop for PackMapping {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: handles created by `PackMapping::open` and released once here.
        unsafe {
            UnmapViewOfFile(self.view);
            CloseHandle(self.mapping);
        }
    }
}

/// Wave E.2: 16-way sharded `FastMap` index for `PackVault` so 16 parallel PSO
/// warmup threads never contend on a single global `RwLock`.
const PACK_INDEX_SHARDS: usize = 16;

struct ShardedPackIndex {
    shards: [RwLock<crate::host::FastMap<[u8; 16], PackEntry>>; PACK_INDEX_SHARDS],
}

impl ShardedPackIndex {
    fn from_flat(flat: crate::host::FastMap<[u8; 16], PackEntry>) -> Self {
        let mut maps: [crate::host::FastMap<[u8; 16], PackEntry>; PACK_INDEX_SHARDS] =
            std::array::from_fn(|_| crate::host::FastMap::default());
        for (k, v) in flat {
            maps[(k[0] as usize) & (PACK_INDEX_SHARDS - 1)].insert(k, v);
        }
        Self {
            shards: maps.map(RwLock::new),
        }
    }

    #[inline]
    fn shard(&self, key: &[u8; 16]) -> &RwLock<crate::host::FastMap<[u8; 16], PackEntry>> {
        &self.shards[(key[0] as usize) & (PACK_INDEX_SHARDS - 1)]
    }

    #[inline]
    fn contains_key(&self, key: &[u8; 16]) -> bool {
        self.shard(key).read().unwrap_or_else(|e| e.into_inner()).contains_key(key)
    }

    #[inline]
    fn get(&self, key: &[u8; 16]) -> Option<PackEntry> {
        self.shard(key).read().unwrap_or_else(|e| e.into_inner()).get(key).copied()
    }

    #[inline]
    fn insert(&self, key: [u8; 16], entry: PackEntry) {
        self.shard(&key).write().unwrap_or_else(|e| e.into_inner()).insert(key, entry);
    }

    fn is_empty(&self) -> bool {
        self.shards
            .iter()
            .all(|s| s.read().unwrap_or_else(|e| e.into_inner()).is_empty())
    }

    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    fn snapshot(&self) -> Vec<([u8; 16], PackEntry)> {
        let mut out = Vec::new();
        for s in &self.shards {
            let guard = s.read().unwrap_or_else(|e| e.into_inner());
            out.reserve(guard.len());
            for (&k, &v) in guard.iter() {
                out.push((k, v));
            }
        }
        out
    }
}

/// Wave E.2: skip foreground full-payload BLAKE3 hashing on every `blobs.pack`
/// mmap read (`LARP_BLOB_VERIFY=1` restores paranoid pre-load hashing; tests keep it on).
/// D3D12 validates `CachedPSO` natively and `pipeline_in` transparently recompiles
/// and replaces any refused blob.
fn blob_verify_on_read() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if cfg!(test) {
            return true;
        }
        matches!(
            std::env::var("LARP_BLOB_VERIFY").ok().as_deref().map(str::trim),
            Some("1" | "on" | "ON" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

/// Wave E.2 (Wall V2-24): append-only sharded mmap-backed `ID3D12PipelineLibrary1`
/// vault (native Windows only).
#[inline]
fn pipeline_library_enabled() -> bool {
    !cfg!(test) && !crate::host::on_wine()
}

const LIB_DIR_NAME: &str = "lib";
const LIB_IDX_MAGIC: &[u8; 8] = b"VICPLIB1";
const LIB_IDX_HDR: usize = 8 + 8; // magic + count
const LIB_IDX_TRAILER: usize = 16; // blake3_16
const LIB_EPOCH_FILE: &str = "shard-epochs.bin";
const LIB_EPOCH_MAGIC: &[u8; 8] = b"VICSHRD1";
const LIB_EPOCH_HDR: usize = 8 + 8 + 8; // magic + session_seq + count
const LIB_EPOCH_REC: usize = 8 + 8; // shard_id + last_hit_session
const LIB_EPOCH_TRAILER: usize = 16; // blake3_16
/// Minimum successful pipeline-library hits in a session before epoch GC advances
/// the session counter or prunes stale shards (protects short aborts and crashes).
const LIB_GC_MIN_SESSION_HITS: u64 = 500;
/// Sealed shards untouched for >= 12 consecutive clean sessions are eligible
/// for age pruning on clean shutdown (raised 2 -> 12 so infrequent areas and
/// alternate presets stay warm).
const LIB_GC_STALE_SESSIONS: u64 = 12;
/// Default soft sealed-shard disk budget (`8 GiB`, matching `cacheprune.rs`
/// `DEFAULT_PIPELINE_MAX_GB`, overridable via `LARP_PIPELINE_CACHE_MAX_GB`).
/// Raising from `1 GiB` prevents self-deleting a full ~94k catalog (~5.3 GiB).
const LIB_GC_BUDGET_BYTES: u64 = 8 << 30;
const LIB_GC_MIN_BUDGET_BYTES: u64 = 1 << 30;
const LIB_GC_MAX_BUDGET_BYTES: u64 = 64 << 30;

fn parse_lib_gc_budget_bytes(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .map_or(LIB_GC_BUDGET_BYTES, |gb| (gb << 30).clamp(LIB_GC_MIN_BUDGET_BYTES, LIB_GC_MAX_BUDGET_BYTES))
}

fn lib_gc_budget_bytes() -> u64 {
    parse_lib_gc_budget_bytes(std::env::var("LARP_PIPELINE_CACHE_MAX_GB").ok().as_deref())
}
/// Pass 3 sparse-shard compaction cap: maximum total live PSO hits evicted across
/// sparse (`< 25%` live density) shards in a single session so bloated historical
/// shards self-compact without ever causing a next-boot compile storm.
const LIB_GC_MAX_SPARSE_EVICT_KEYS: u32 = 256;
/// Soft cap on total sealed shard count: Pass 3 also compacts sparse (`< 25%`
/// live density) shards when shard count exceeds this even below `8 GiB` so
/// hundreds of tiny historical shards never drag warm HOLD or cold compiles.
const LIB_GC_MAX_SHARDS: usize = 256;
const LIB_SHARD_SEAL_COUNT: usize = 2048;
const LIB_SHARD_MAX_BYTES: usize = 96 << 20;
/// Minimum active keys before `finish_warm()` seals a partial shard mid-session
/// (clean exit `end()` / `finish_offline_writes()` still flush `min_keys = 1`).
const LIB_SHARD_FLUSH_WARM_MIN_KEYS: usize = 64;
/// Keys-per-shard threshold for `tiny_shards` fragmentation telemetry in `open_indexed`.
const LIB_TINY_SHARD_KEYS: u32 = 64;
/// Cap on speculative `CreatePipelineLibrary` opens during empty-manifest fallback
/// (matches full-catalog shard counts; remaining shards lazy-load on key hit).
const PREMAP_EMPTY_MANIFEST_MAX_SHARDS: usize = 64;

/// Respects the existing `LARP_CACHE_PRUNE` and `LARP_CACHE_CLEANUP` kill switches
/// (no new env vars).
fn cache_prune_enabled_for(prune_env: Option<&str>, cleanup_env: Option<&str>) -> bool {
    fn parse(val: Option<&str>) -> bool {
        match val.map(str::trim).filter(|s| !s.is_empty()) {
            None => true,
            Some(v)
                if v == "0"
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
                    || v.eq_ignore_ascii_case("no") =>
            {
                false
            }
            Some(_) => true,
        }
    }
    parse(prune_env) && parse(cleanup_env)
}

fn cache_prune_enabled() -> bool {
    cache_prune_enabled_for(
        std::env::var("LARP_CACHE_PRUNE").ok().as_deref(),
        std::env::var("LARP_CACHE_CLEANUP")
            .or_else(|_| std::env::var("LEONIDA_CACHE_CLEANUP"))
            .ok()
            .as_deref(),
    )
}

/// Persistent per-shard hit/epoch ledger (`lib/shard-epochs.bin`) tracking which
/// clean session (`lib_hits >= LIB_GC_MIN_SESSION_HITS`) last hit each sealed shard.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ShardEpochLedger {
    session_seq: u64,
    last_hit: BTreeMap<u64, u64>,
}

impl ShardEpochLedger {
    fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < LIB_EPOCH_HDR + LIB_EPOCH_TRAILER || &bytes[..8] != LIB_EPOCH_MAGIC {
            return None;
        }
        let body_len = bytes.len() - LIB_EPOCH_TRAILER;
        if blake3::hash(&bytes[..body_len]).as_bytes()[..16] != bytes[body_len..] {
            return None;
        }
        let session_seq = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
        let count = u64::from_le_bytes(bytes[16..24].try_into().ok()?) as usize;
        if body_len != LIB_EPOCH_HDR.checked_add(count.checked_mul(LIB_EPOCH_REC)?)? {
            return None;
        }
        let mut last_hit = BTreeMap::new();
        let mut cursor = LIB_EPOCH_HDR;
        for _ in 0..count {
            let shard_id = u64::from_le_bytes(bytes[cursor..cursor + 8].try_into().ok()?);
            let session = u64::from_le_bytes(bytes[cursor + 8..cursor + 16].try_into().ok()?);
            cursor += LIB_EPOCH_REC;
            last_hit.insert(shard_id, session);
        }
        Some(Self { session_seq, last_hit })
    }

    fn read(path: &Path) -> Self {
        std::fs::read(path)
            .ok()
            .and_then(|bytes| Self::decode(&bytes))
            .unwrap_or_default()
    }

    fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(
            LIB_EPOCH_HDR + self.last_hit.len() * LIB_EPOCH_REC + LIB_EPOCH_TRAILER,
        );
        buf.extend_from_slice(LIB_EPOCH_MAGIC);
        buf.extend_from_slice(&self.session_seq.to_le_bytes());
        buf.extend_from_slice(&(self.last_hit.len() as u64).to_le_bytes());
        for (&shard_id, &session) in &self.last_hit {
            buf.extend_from_slice(&shard_id.to_le_bytes());
            buf.extend_from_slice(&session.to_le_bytes());
        }
        let hash = blake3::hash(&buf);
        buf.extend_from_slice(&hash.as_bytes()[..16]);
        buf
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        use std::io::Write;
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let bytes = self.encode();
        let seq = SEQ.fetch_add(1, Relaxed);
        let tmp = path.with_extension(format!("bin.{}.{seq}.tmp", std::process::id()));
        let res = std::fs::File::create(&tmp)
            .and_then(|mut f| {
                f.write_all(&bytes)?;
                f.sync_data()
            })
            .and_then(|()| super::manifest::rename_retried(&tmp, path));
        if res.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        res
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShardGcInfo {
    id: u64,
    len: u64,
    key_count: u32,
    hits_this_session: u32,
    in_active_manifest: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ShardGcPlan {
    next_ledger: ShardEpochLedger,
    prune_ids: Vec<u64>,
    pruned_by_age: usize,
    pruned_by_budget: usize,
    pruned_by_sparse: usize,
}

/// Pure conservative sealed-shard GC planner (`V5-A3`):
/// - Advances `session_seq` by 1 and stamps shards hit (or newly sealed) this session.
/// - Always protects shards hit in the current session (`next_session`) or the
///   previous clean session (`next_session - 1`), preserving alternate-preset shards.
/// - Pass 1 prunes unprotected shards untouched for `>= stale_sessions` clean sessions.
/// - Pass 2 LRU-evicts oldest unprotected 0-hit shards (0-manifest-overlap first,
///   then lowest `shard_id`) while total kept bytes exceed `budget_bytes`.
/// - Pass 3 compacts sparse historical shards (`0 < hits_this_session && hits * 4 < key_count`)
///   when kept bytes still exceed `budget_bytes`, sparsest then oldest first, capped at
///   `LIB_GC_MAX_SPARSE_EVICT_KEYS` live keys per session so fragmented shards self-compact
///   without triggering a cold-compile storm.
#[cfg(test)]
fn plan_shard_gc(
    prev: &ShardEpochLedger,
    shards: &[ShardGcInfo],
    stale_sessions: u64,
    budget_bytes: u64,
) -> ShardGcPlan {
    let none = crate::host::FastSet::default();
    plan_shard_gc_with_pinned_and_limit(prev, shards, &none, stale_sessions, budget_bytes, LIB_GC_MAX_SHARDS)
}

fn plan_shard_gc_with_pinned(
    prev: &ShardEpochLedger,
    shards: &[ShardGcInfo],
    pinned_ids: &crate::host::FastSet<u64>,
    stale_sessions: u64,
    budget_bytes: u64,
) -> ShardGcPlan {
    plan_shard_gc_with_pinned_and_limit(prev, shards, pinned_ids, stale_sessions, budget_bytes, LIB_GC_MAX_SHARDS)
}

fn plan_shard_gc_with_pinned_and_limit(
    prev: &ShardEpochLedger,
    shards: &[ShardGcInfo],
    pinned_ids: &crate::host::FastSet<u64>,
    stale_sessions: u64,
    budget_bytes: u64,
    max_shards: usize,
) -> ShardGcPlan {
    let next_session = prev.session_seq.saturating_add(1);
    let is_protected = |id: u64, last_hit: u64| -> bool {
        pinned_ids.contains(&id)
            || last_hit == next_session
            || (next_session >= 2 && last_hit == next_session - 1)
    };

    let mut prune_ids = Vec::new();
    let mut kept: Vec<(ShardGcInfo, u64)> = Vec::with_capacity(shards.len());
    let mut pruned_by_age = 0usize;
    let mut pruned_by_budget = 0usize;
    let mut pruned_by_sparse = 0usize;

    for &info in shards {
        let last_hit = if info.hits_this_session > 0 {
            next_session
        } else {
            prev.last_hit.get(&info.id).copied().unwrap_or(0)
        };
        if !is_protected(info.id, last_hit) && next_session.saturating_sub(last_hit) >= stale_sessions {
            prune_ids.push(info.id);
            pruned_by_age += 1;
        } else {
            kept.push((info, last_hit));
        }
    }

    let mut kept_bytes: u64 = kept.iter().map(|(i, _)| i.len).sum();
    if kept_bytes > budget_bytes {
        let mut evictable: Vec<usize> = kept
            .iter()
            .enumerate()
            .filter_map(|(idx, &(info, last_hit))| (!is_protected(info.id, last_hit)).then_some(idx))
            .collect();
        evictable.sort_unstable_by_key(|&idx| {
            let (info, last_hit) = kept[idx];
            (last_hit, info.in_active_manifest, info.id)
        });
        let mut evicted = vec![false; kept.len()];
        for idx in evictable {
            if kept_bytes <= budget_bytes {
                break;
            }
            let (info, _) = kept[idx];
            evicted[idx] = true;
            kept_bytes = kept_bytes.saturating_sub(info.len);
            prune_ids.push(info.id);
            pruned_by_budget += 1;
        }
        let mut retained = Vec::with_capacity(kept.len().saturating_sub(pruned_by_budget));
        for (idx, item) in kept.into_iter().enumerate() {
            if !evicted[idx] {
                retained.push(item);
            }
        }
        kept = retained;
    }

    if kept_bytes > budget_bytes || kept.len() > max_shards {
        let mut kept_count = kept.len();
        let mut sparse: Vec<usize> = kept
            .iter()
            .enumerate()
            .filter_map(|(idx, &(info, _))| {
                (!pinned_ids.contains(&info.id)
                    && info.key_count > 0
                    && info.hits_this_session > 0
                    && info.hits_this_session <= LIB_GC_MAX_SPARSE_EVICT_KEYS
                    && u64::from(info.hits_this_session).saturating_mul(4) < u64::from(info.key_count))
                .then_some(idx)
            })
            .collect();
        sparse.sort_unstable_by_key(|&idx| {
            let (info, _) = kept[idx];
            let density_permille =
                u64::from(info.hits_this_session).saturating_mul(1000) / u64::from(info.key_count.max(1));
            (density_permille, info.id)
        });
        let mut evicted = vec![false; kept.len()];
        let mut evicted_live_keys = 0u32;
        for idx in sparse {
            if kept_bytes <= budget_bytes && kept_count <= max_shards {
                break;
            }
            let (info, _) = kept[idx];
            if evicted_live_keys.saturating_add(info.hits_this_session) > LIB_GC_MAX_SPARSE_EVICT_KEYS {
                continue;
            }
            evicted[idx] = true;
            evicted_live_keys = evicted_live_keys.saturating_add(info.hits_this_session);
            kept_bytes = kept_bytes.saturating_sub(info.len);
            kept_count = kept_count.saturating_sub(1);
            prune_ids.push(info.id);
            pruned_by_sparse += 1;
        }
        if pruned_by_sparse > 0 {
            let mut retained = Vec::with_capacity(kept.len().saturating_sub(pruned_by_sparse));
            for (idx, item) in kept.into_iter().enumerate() {
                if !evicted[idx] {
                    retained.push(item);
                }
            }
            kept = retained;
        }
    }

    let mut last_hit = BTreeMap::new();
    for (info, session) in kept {
        last_hit.insert(info.id, session);
    }

    ShardGcPlan {
        next_ledger: ShardEpochLedger {
            session_seq: next_session,
            last_hit,
        },
        prune_ids,
        pruned_by_age,
        pruned_by_budget,
        pruned_by_sparse,
    }
}
/// V3-1.1.6: 8 shader-stage-hash-partitioned active `ID3D12PipelineLibrary1` buckets so
/// state permutations of the same shader hash into the SAME library shard (real NVIDIA SASS
/// deduplication) AND concurrent PSO build threads see 8x lower lock contention.
const LIB_ACTIVE_BUCKETS: usize = 8;

thread_local! {
    /// Shader-stage bucket `0..LIB_ACTIVE_BUCKETS` computed in [`name()`] from the shader
    /// stage bytecodes alone (independent of blend/depth/RT state).
    static LAST_STAGE_BUCKET: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[inline]
fn current_stage_bucket() -> usize {
    (LAST_STAGE_BUCKET.get() as usize) & (LIB_ACTIVE_BUCKETS - 1)
}

/// Encodes an ASCII hex pipeline key (`<= 47` chars) as a stack-allocated
/// null-terminated UTF-16 buffer for `ID3D12PipelineLibrary1` (zero heap alloc).
#[inline]
fn encode_wide_key(name: &str) -> Option<[u16; 48]> {
    let b = name.as_bytes();
    if b.is_empty() || b.len() >= 48 || !b.is_ascii() {
        return None;
    }
    let mut out = [0u16; 48];
    for (dst, &src) in out.iter_mut().zip(b.iter()) {
        *dst = u16::from(src);
    }
    Some(out)
}

/// One immutable sealed `ID3D12PipelineLibrary1` shard backed by a zero-copy
/// read-only Windows file mapping.
///
/// Field drop order is safety-critical: `lib` MUST appear before `_mapping` so
/// D3D12 releases the COM `ID3D12PipelineLibrary1` strictly BEFORE `PackMapping`
/// unmaps the backing view.
struct SealedLibShard {
    lib: ID3D12PipelineLibrary1,
    _mapping: PackMapping,
}

// SAFETY: `ID3D12PipelineLibrary1::Load*Pipeline` is free-threaded per D3D12 spec,
// and `PackMapping` is an immutable read-only OS mapping dropped after `lib`.
unsafe impl Send for SealedLibShard {}
unsafe impl Sync for SealedLibShard {}

struct ActiveLibShard {
    lib: ID3D12PipelineLibrary1,
    keys: crate::host::FastSet<[u8; 16]>,
}

// SAFETY: `ActiveLibShard` is exclusively accessed under `LibShardVault::active` mutex
// or moved single-owner to the background writer thread for serialization.
unsafe impl Send for ActiveLibShard {}

/// One sealed shard slot that is indexed at boot without mmapping (`loaded = None`)
/// and lazily mapped/opened via `CreatePipelineLibrary` only on first key hit
/// (`V5-A3`), and can also be evicted under pressure (`V3-4.5`).
struct ShardSlot {
    /// On-disk shard number (`shard-{id:04}.lib` / `.idx`).
    id: u64,
    path: PathBuf,
    idx_path: PathBuf,
    len: usize,
    /// Number of PSO keys indexed in this sealed shard (`shard-*.idx`).
    key_count: u32,
    loaded: RwLock<Option<Arc<SealedLibShard>>>,
    /// Latched true once lazy open fails permanently or the shard is pruned.
    failed: AtomicBool,
    /// Successful PSO load hits from this shard in the current session
    /// (initialized to `key_count` on freshly sealed shards so Pass 3 never evicts them).
    hits_this_session: AtomicU32,
    last_used_frame: AtomicU64,
}

struct LibShardVault {
    dir: PathBuf,
    /// Sealed immutable mmap-backed shard slots, indexed by `shard_id: u32`.
    sealed: RwLock<Vec<Arc<ShardSlot>>>,
    /// 16-way sharded map `[u8; 16] -> sealed shard_id`.
    index: [RwLock<crate::host::FastMap<[u8; 16], u32>>; PACK_INDEX_SHARDS],
    /// Next sequential on-disk shard number (`shard-NNNN.lib`).
    next_id: AtomicU64,
    /// Stage-hash-partitioned active mutable shards (`LIB_ACTIVE_BUCKETS`), sealed async
    /// every `LIB_SHARD_SEAL_COUNT` PSOs (`V3-1.1.6`).
    active: [Mutex<Option<ActiveLibShard>>; LIB_ACTIVE_BUCKETS],
    /// Set of keys already stored in the active or in-flight sealing shards (avoids duplicate stores).
    claimed: [RwLock<crate::host::FastSet<[u8; 16]>>; PACK_INDEX_SHARDS],
    /// Keys whose sealed shard entry was refused by the driver in this session;
    /// `store_pso` bypasses `contains` / `claimed` so a fresh PSO is written into
    /// a newer shard that supersedes the stale entry on seal and next boot.
    refused: [RwLock<crate::host::FastSet<[u8; 16]>>; PACK_INDEX_SHARDS],
    /// Ensures `prune_stale_shards` advances `shard-epochs.bin` at most once per process.
    epochs_pruned: AtomicBool,
    lib_hits: AtomicU64,
    lib_misses: AtomicU64,
    lib_refused: AtomicU64,
    slow_lib_loads: AtomicU64,
    lib_stored: AtomicU64,
    lib_sealed: AtomicU64,
}

impl LibShardVault {
    fn open(entries_dir: &Path, device: &ID3D12Device) -> Option<Arc<Self>> {
        use windows::core::Interface;
        let _device1: ID3D12Device1 = device.cast().ok()?;
        let dir = entries_dir.join(LIB_DIR_NAME);
        let prune_on_err = should_prune_failed_lib_shard(renderdoc_loaded());
        Some(Arc::new(Self::open_indexed(dir, prune_on_err)))
    }

    /// Scans `shard-*.lib` + `shard-*.idx` and populates only the lightweight
    /// in-memory key index (`loaded = None`), deferring `PackMapping::open` and
    /// `ID3D12Device1::CreatePipelineLibrary` until a shard's key is actually hit.
    fn open_indexed(dir: PathBuf, prune_on_err: bool) -> Self {
        let mut shard_files: Vec<(u64, PathBuf, PathBuf)> = Vec::new();
        let mut max_id: u64 = 0;

        if let Ok(rd) = std::fs::read_dir(&dir) {
            for entry in rd.flatten() {
                let Ok(fname) = entry.file_name().into_string() else { continue };
                if let Some(rest) = fname.strip_prefix("shard-").and_then(|s| s.strip_suffix(".lib"))
                    && let Ok(id) = rest.parse::<u64>()
                {
                    let lib_path = entry.path();
                    let idx_path = dir.join(format!("shard-{id:04}.idx"));
                    max_id = max_id.max(id + 1);
                    if idx_path.is_file() {
                        shard_files.push((id, lib_path, idx_path));
                    }
                }
            }
        }
        shard_files.sort_unstable_by_key(|(id, _, _)| *id);

        enum ScannedShard {
            Ok {
                id: u64,
                lib_path: PathBuf,
                idx_path: PathBuf,
                map_len: usize,
                keys: Vec<[u8; 16]>,
            },
            Bad {
                lib_path: PathBuf,
                idx_path: PathBuf,
            },
            Skip,
        }
        let scan_one = |item: &(u64, PathBuf, PathBuf)| -> ScannedShard {
            let (id, lib_path, idx_path) = item;
            let Some(keys) = Self::read_idx(idx_path) else {
                return ScannedShard::Bad {
                    lib_path: lib_path.clone(),
                    idx_path: idx_path.clone(),
                };
            };
            let Ok(meta) = std::fs::metadata(lib_path) else {
                return ScannedShard::Skip;
            };
            let Ok(map_len) = usize::try_from(meta.len()) else {
                return ScannedShard::Skip;
            };
            if !meta.is_file() || map_len == 0 {
                return ScannedShard::Bad {
                    lib_path: lib_path.clone(),
                    idx_path: idx_path.clone(),
                };
            }
            ScannedShard::Ok {
                id: *id,
                lib_path: lib_path.clone(),
                idx_path: idx_path.clone(),
                map_len,
                keys,
            }
        };
        let scan_t0 = Instant::now();
        let scanned: Vec<ScannedShard> = if shard_files.len() >= 16 {
            let workers = crate::cpus::usable().clamp(1, 8).min(shard_files.len());
            let next = AtomicUsize::new(0);
            let mut results: Vec<Option<ScannedShard>> = (0..shard_files.len()).map(|_| None).collect();
            let slots: Vec<Mutex<Option<ScannedShard>>> =
                results.drain(..).map(Mutex::new).collect();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    let next = &next;
                    let shard_files = &shard_files;
                    let slots = &slots;
                    scope.spawn(move || loop {
                        let i = next.fetch_add(1, Relaxed);
                        let Some(item) = shard_files.get(i) else { break };
                        let out = scan_one(item);
                        *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
                    });
                }
            });
            slots
                .into_iter()
                .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()).unwrap_or(ScannedShard::Skip))
                .collect()
        } else {
            shard_files.iter().map(scan_one).collect()
        };

        let mut sealed = Vec::with_capacity(shard_files.len());
        let mut idx_maps: [crate::host::FastMap<[u8; 16], u32>; PACK_INDEX_SHARDS] =
            std::array::from_fn(|_| crate::host::FastMap::default());
        let mut total_keys = 0usize;
        let mut total_bytes = 0usize;
        let mut stale_removed = 0u32;
        let mut skipped_unloaded = 0u32;
        let mut tiny_shards = 0u32;

        for item in scanned {
            match item {
                ScannedShard::Bad { lib_path, idx_path } => {
                    if prune_on_err {
                        let _ = std::fs::remove_file(&lib_path);
                        let _ = std::fs::remove_file(&idx_path);
                        stale_removed += 1;
                    } else {
                        skipped_unloaded += 1;
                    }
                }
                ScannedShard::Skip => {}
                ScannedShard::Ok { id, lib_path, idx_path, map_len, keys } => {
                    let shard_idx = sealed.len() as u32;
                    let key_count = u32::try_from(keys.len()).unwrap_or(u32::MAX);
                    if key_count < LIB_TINY_SHARD_KEYS {
                        tiny_shards += 1;
                    }
                    total_keys += keys.len();
                    total_bytes += map_len;
                    for k in keys {
                        idx_maps[(k[0] as usize) & (PACK_INDEX_SHARDS - 1)].insert(k, shard_idx);
                    }
                    sealed.push(Arc::new(ShardSlot {
                        id,
                        path: lib_path,
                        idx_path,
                        len: map_len,
                        key_count,
                        loaded: RwLock::new(None),
                        failed: AtomicBool::new(false),
                        hits_this_session: AtomicU32::new(0),
                        last_used_frame: AtomicU64::new(0),
                    }));
                }
            }
        }
        let scan_ms = scan_t0.elapsed().as_millis() as u64;

        if skipped_unloaded > 0 {
            tracing::warn!(
                skipped_unloaded,
                dir = %dir.display(),
                "pipeline library: skipped incompatible shards without deleting (renderdoc.dll loaded)"
            );
        }

        if !sealed.is_empty() || stale_removed > 0 {
            tracing::info!(
                shards = sealed.len(),
                tiny_shards,
                pipelines = total_keys,
                mb = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
                stale_removed,
                scan_ms,
                "pipeline library: indexed sharded ID3D12PipelineLibrary1 vault (lazy-mapped on hit)"
            );
        }

        Self {
            dir,
            sealed: RwLock::new(sealed),
            index: idx_maps.map(RwLock::new),
            next_id: AtomicU64::new(max_id),
            active: std::array::from_fn(|_| Mutex::new(None)),
            claimed: std::array::from_fn(|_| RwLock::new(crate::host::FastSet::default())),
            refused: std::array::from_fn(|_| RwLock::new(crate::host::FastSet::default())),
            epochs_pruned: AtomicBool::new(false),
            lib_hits: AtomicU64::new(0),
            lib_misses: AtomicU64::new(0),
            lib_refused: AtomicU64::new(0),
            slow_lib_loads: AtomicU64::new(0),
            lib_stored: AtomicU64::new(0),
            lib_sealed: AtomicU64::new(0),
        }
    }

    fn read_idx(path: &Path) -> Option<Vec<[u8; 16]>> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < LIB_IDX_HDR + LIB_IDX_TRAILER || &bytes[..8] != LIB_IDX_MAGIC {
            return None;
        }
        let body_len = bytes.len() - LIB_IDX_TRAILER;
        if blake3::hash(&bytes[..body_len]).as_bytes()[..16] != bytes[body_len..] {
            return None;
        }
        let count = u64::from_le_bytes(bytes[8..16].try_into().ok()?) as usize;
        if body_len != LIB_IDX_HDR.checked_add(count.checked_mul(16)?)? {
            return None;
        }
        let mut keys = Vec::with_capacity(count);
        let mut cursor = LIB_IDX_HDR;
        for _ in 0..count {
            let mut k = [0u8; 16];
            k.copy_from_slice(&bytes[cursor..cursor + 16]);
            cursor += 16;
            keys.push(k);
        }
        Some(keys)
    }

    fn write_idx_bytes(keys: &[[u8; 16]]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(LIB_IDX_HDR + keys.len() * 16 + LIB_IDX_TRAILER);
        buf.extend_from_slice(LIB_IDX_MAGIC);
        buf.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for k in keys {
            buf.extend_from_slice(k);
        }
        let hash = blake3::hash(&buf);
        buf.extend_from_slice(&hash.as_bytes()[..16]);
        buf
    }

    #[inline]
    fn contains(&self, key: &[u8; 16]) -> bool {
        self.shard_of(key).is_some()
    }

    /// Returns the sealed `shard_id` holding `key` if present and healthy (O(1)
    /// lock-sharded lookup used by `make.rs` to group warm loads by shard).
    fn shard_of(&self, key: &[u8; 16]) -> Option<u32> {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        let &shard_idx = self.index[s].read().unwrap_or_else(|e| e.into_inner()).get(key)?;
        self.sealed
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(shard_idx as usize)
            .is_some_and(|slot| !slot.failed.load(Acquire))
            .then_some(shard_idx)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.sealed
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .all(|slot| slot.failed.load(Acquire))
    }

    fn indexed_key_count(&self) -> usize {
        self.index
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }

    /// Returns sorted, deduplicated sealed shard indices owning any key in `keys`
    /// (skipping failed/pruned shards) so `warm_driver_blobs` warms ONLY shards
    /// needed by the active manifest rather than all historical dead shards.
    fn shard_indices_for_keys(&self, keys: &[[u8; 16]]) -> Vec<usize> {
        let mut out = Vec::new();
        for key in keys {
            let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
            if let Some(&shard_idx) = self.index[s].read().unwrap_or_else(|e| e.into_inner()).get(key) {
                out.push(shard_idx as usize);
            }
        }
        out.sort_unstable();
        out.dedup();
        let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
        out.retain(|&idx| sealed.get(idx).is_some_and(|slot| !slot.failed.load(Acquire)));
        out
    }

    /// Returns all non-failed sealed shard indices ordered largest-first so
    /// parallel pre-mapping overlaps the heaviest `CreatePipelineLibrary` opens
    /// first when the current build's warm manifest has no matching entries yet.
    fn all_shard_indices(&self) -> Vec<usize> {
        let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<(usize, usize)> = sealed
            .iter()
            .enumerate()
            .filter(|(_, slot)| !slot.failed.load(Acquire))
            .map(|(idx, slot)| (idx, slot.len))
            .collect();
        out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.into_iter().map(|(idx, _)| idx).collect()
    }

    fn mark_slot_failed(slot: &ShardSlot, remove_files: bool) {
        slot.failed.store(true, Release);
        if remove_files && (std::fs::remove_file(&slot.path).is_ok() || !slot.path.exists()) {
            let _ = std::fs::remove_file(&slot.idx_path);
        }
    }

    fn load_slot(&self, slot: &ShardSlot) -> Option<Arc<SealedLibShard>> {
        if slot.failed.load(Acquire) {
            return None;
        }
        let frame = crate::frame::current();
        if let Some(loaded) = slot.loaded.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
            slot.last_used_frame.store(frame, Relaxed);
            return Some(Arc::clone(loaded));
        }
        // Double-checked lazy open on first key hit (`V5-A3`) or post-eviction reload (`V3-4.5`).
        let mut w = slot.loaded.write().unwrap_or_else(|e| e.into_inner());
        if slot.failed.load(Acquire) {
            return None;
        }
        if let Some(loaded) = w.as_ref() {
            slot.last_used_frame.store(frame, Relaxed);
            return Some(Arc::clone(loaded));
        }
        let host = crate::host::host()?;
        use windows::core::Interface;
        let device1 = host.device.cast::<ID3D12Device1>().ok()?;
        let open_t0 = Instant::now();
        let mapping = match PackMapping::open(&slot.path, slot.len) {
            Ok(m) => m,
            Err(err) => {
                if matches!(err.kind(), std::io::ErrorKind::NotFound | std::io::ErrorKind::InvalidInput) {
                    Self::mark_slot_failed(slot, should_prune_failed_lib_shard(renderdoc_loaded()));
                }
                return None;
            }
        };
        let slice = mapping.as_slice();
        // SAFETY: `lib` drops strictly before `_mapping` inside `SealedLibShard`.
        let result = unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(slice) };
        LOAD_SLOT_CALLS.fetch_add(1, Relaxed);
        LOAD_SLOT_NS.fetch_add(open_t0.elapsed().as_nanos() as u64, Relaxed);
        match result {
            Ok(lib) => {
                let arc = Arc::new(SealedLibShard { lib, _mapping: mapping });
                slot.last_used_frame.store(frame, Relaxed);
                *w = Some(Arc::clone(&arc));
                Some(arc)
            }
            Err(err) => {
                drop(mapping);
                let renderdoc = renderdoc_loaded();
                let prune = should_prune_failed_lib_shard(renderdoc) && !device_lost(err.code());
                Self::mark_slot_failed(slot, prune);
                if prune {
                    tracing::debug!(
                        shard = slot.id,
                        error = %err,
                        "pipeline library: pruned incompatible sealed shard on lazy open"
                    );
                } else if renderdoc {
                    tracing::warn!(
                        shard = slot.id,
                        error = %err,
                        "pipeline library: skipped incompatible shard without deleting (renderdoc.dll loaded)"
                    );
                }
                None
            }
        }
    }

    /// Ensures sealed shard `shard_idx` is mapped and registered with D3D12 via
    /// `ID3D12Device1::CreatePipelineLibrary` (loading lazily on first hit or after eviction).
    fn ensure_sealed_loaded(&self, shard_idx: usize) -> bool {
        let slot = {
            let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
            let Some(slot) = sealed.get(shard_idx) else { return false };
            Arc::clone(slot)
        };
        self.load_slot(&slot).is_some()
    }

    /// Parallel pre-maps and opens sealed shards via `CreatePipelineLibrary`
    /// using atomic work-stealing across `1..=8` threads, preserving
    /// `SealedLibShard`'s safety-critical drop order (`lib` before `_mapping`).
    fn premap_shards(&self, shard_indices: &[usize]) -> usize {
        let threads = crate::cpus::usable().clamp(1, 8);
        premap_indices_parallel(shard_indices, threads, |idx| self.ensure_sealed_loaded(idx))
    }

    fn lookup_slot_and_load(&self, key: &[u8; 16]) -> Option<(Arc<ShardSlot>, Arc<SealedLibShard>)> {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        let shard_idx = *self.index[s].read().unwrap_or_else(|e| e.into_inner()).get(key)?;
        let slot = {
            let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
            sealed.get(shard_idx as usize)?.clone()
        };
        let shard = self.load_slot(&slot)?;
        Some((slot, shard))
    }

    /// Evicts loaded `ID3D12PipelineLibrary1` + file-mapping handles for all sealed
    /// shards (or only those idle for `>= idle_frames` when `idle_frames > 0`),
    /// reclaiming mapped/driver RAM while keeping the tiny key index in RAM for
    /// transparent lazy reload (`V3-4.5`).
    fn evict_sealed(&self, idle_frames: u64) -> (usize, usize) {
        let slots: Vec<Arc<ShardSlot>> = self.sealed.read().unwrap_or_else(|e| e.into_inner()).clone();
        let now_frame = crate::frame::current();
        let mut evicted = 0usize;
        let mut bytes = 0usize;
        for slot in slots {
            if idle_frames > 0 {
                let last = slot.last_used_frame.load(Relaxed);
                if now_frame.saturating_sub(last) < idle_frames {
                    continue;
                }
            }
            let prev = slot.loaded.write().unwrap_or_else(|e| e.into_inner()).take();
            if prev.is_some() {
                drop(prev);
                evicted += 1;
                bytes += slot.len;
            }
        }
        (evicted, bytes)
    }

    fn lookup_slot_if_loaded(&self, key: &[u8; 16]) -> Option<(Arc<ShardSlot>, Arc<SealedLibShard>)> {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        let shard_idx = *self.index[s].try_read().ok()?.get(key)?;
        let slot = {
            let sealed = self.sealed.try_read().ok()?;
            sealed.get(shard_idx as usize)?.clone()
        };
        if slot.failed.load(Acquire) {
            return None;
        }
        let loaded = slot.loaded.try_read().ok()?.as_ref()?.clone();
        Some((slot, loaded))
    }

    fn mapped_summary(&self) -> (usize, usize, u64) {
        let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
        let mut total_shards = 0usize;
        let mut mapped_shards = 0usize;
        let mut mapped_bytes = 0u64;
        for slot in sealed.iter() {
            if slot.failed.load(Acquire) {
                continue;
            }
            total_shards += 1;
            if slot.loaded.read().unwrap_or_else(|e| e.into_inner()).is_some() {
                mapped_shards += 1;
                mapped_bytes = mapped_bytes.saturating_add(slot.len as u64);
            }
        }
        (total_shards, mapped_shards, mapped_bytes)
    }

    fn record_lib_refusal(&self, key: [u8; 16], name: &str, shard_id: u64, err: &windows::core::Error) {
        if device_lost(err.code()) || compiler_fault_caught() {
            return;
        }
        self.record_lib_refusal_code(key, name, shard_id, err.code().0, err);
    }

    fn record_lib_refusal_code(
        &self,
        key: [u8; 16],
        name: &str,
        shard_id: u64,
        code: i32,
        detail: &dyn std::fmt::Display,
    ) {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        let first_for_key = self.refused[s].write().unwrap_or_else(|e| e.into_inner()).insert(key);
        self.lib_refused.fetch_add(1, Release);
        LIB_REFUSED.fetch_add(1, Relaxed);
        {
            let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
            *refused.entry(code).or_default() += 1;
        }
        static LIB_REFUSED_WARNS: AtomicU64 = AtomicU64::new(0);
        if first_for_key && LIB_REFUSED_WARNS.fetch_add(1, Relaxed) < MAX_LIB_REFUSAL_WARNS {
            tracing::warn!(
                name,
                shard_id,
                hresult = %format_args!("{:#010x}", code as u32),
                error = %detail,
                "pipeline library: driver refused cached pipeline from sealed shard; scheduling replacement"
            );
        }
    }

    fn claim_store_slot(&self, key: [u8; 16]) -> Option<bool> {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        let replacing = if self.lib_refused.load(Acquire) == 0 {
            false
        } else {
            self.refused[s].write().unwrap_or_else(|e| e.into_inner()).remove(&key)
        };
        if !replacing && self.contains(&key) {
            return None;
        }
        let mut claimed = self.claimed[s].write().unwrap_or_else(|e| e.into_inner());
        if replacing {
            claimed.insert(key);
            Some(true)
        } else if claimed.insert(key) {
            Some(false)
        } else {
            None
        }
    }

    fn restore_refused(&self, key: [u8; 16]) {
        let s = (key[0] as usize) & (PACK_INDEX_SHARDS - 1);
        self.refused[s].write().unwrap_or_else(|e| e.into_inner()).insert(key);
    }

    fn register_sealed_slot(&self, id: u64, lib_path: PathBuf, idx_path: PathBuf, len: usize, keys: Vec<[u8; 16]>) {
        // Register the newly sealed shard in the index (lazy-mapped on next hit,
        // marked 100% live for this session so epoch/sparse GC never prunes freshly sealed PSOs).
        let key_count = u32::try_from(keys.len()).unwrap_or(u32::MAX);
        let shard_idx = {
            let mut sealed = self.sealed.write().unwrap_or_else(|e| e.into_inner());
            let idx = sealed.len() as u32;
            sealed.push(Arc::new(ShardSlot {
                id,
                path: lib_path,
                idx_path,
                len,
                key_count,
                loaded: RwLock::new(None),
                failed: AtomicBool::new(false),
                hits_this_session: AtomicU32::new(key_count),
                last_used_frame: AtomicU64::new(crate::frame::current()),
            }));
            idx
        };
        // Hold `sealed` read lock while updating `index` (all other callers drop `index[s]`
        // before reading `sealed`, keeping lock order strictly `sealed` -> `index[s]`) so
        // newer `slot.id` replacement shards strictly win even under concurrent seals.
        let sealed = self.sealed.read().unwrap_or_else(|e| e.into_inner());
        for k in keys {
            let s = (k[0] as usize) & (PACK_INDEX_SHARDS - 1);
            let mut map = self.index[s].write().unwrap_or_else(|e| e.into_inner());
            let should_replace = match map.get(&k).copied() {
                None => true,
                Some(prev_idx) => sealed
                    .get(prev_idx as usize)
                    .is_none_or(|prev| prev.failed.load(Acquire) || id >= prev.id),
            };
            if should_replace {
                map.insert(k, shard_idx);
            }
        }
    }

    fn try_load_if_loaded(
        &self,
        key: &[u8; 16],
        name: &str,
        load_lib: &impl Fn(&ID3D12PipelineLibrary1, windows::core::PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    ) -> Option<ID3D12PipelineState> {
        let (slot, shard) = self.lookup_slot_if_loaded(key)?;
        let wname = encode_wide_key(name)?;
        let load_t0 = Instant::now();
        match load_lib(&shard.lib, windows::core::PCWSTR(wname.as_ptr())) {
            Ok(pso) => {
                if is_slow_lib_load(load_t0.elapsed()) {
                    self.slow_lib_loads.fetch_add(1, Relaxed);
                    SLOW_LIB_LOADS.fetch_add(1, Relaxed);
                }
                super::opening::note_d3dscache_warm(*key);
                slot.hits_this_session.fetch_add(1, Relaxed);
                slot.last_used_frame.store(crate::frame::current(), Relaxed);
                self.lib_hits.fetch_add(1, Relaxed);
                Some(pso)
            }
            Err(err) => {
                self.record_lib_refusal(*key, name, slot.id, &err);
                None
            }
        }
    }

    fn try_load(
        &self,
        key: &[u8; 16],
        name: &str,
        load_lib: &impl Fn(&ID3D12PipelineLibrary1, windows::core::PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    ) -> Option<ID3D12PipelineState> {
        let (slot, shard) = self.lookup_slot_and_load(key)?;
        let wname = encode_wide_key(name)?;
        let load_t0 = Instant::now();
        match load_lib(&shard.lib, windows::core::PCWSTR(wname.as_ptr())) {
            Ok(pso) => {
                if is_slow_lib_load(load_t0.elapsed()) {
                    self.slow_lib_loads.fetch_add(1, Relaxed);
                    SLOW_LIB_LOADS.fetch_add(1, Relaxed);
                }
                super::opening::note_d3dscache_warm(*key);
                slot.hits_this_session.fetch_add(1, Relaxed);
                self.lib_hits.fetch_add(1, Relaxed);
                Some(pso)
            }
            Err(err) => {
                self.lib_misses.fetch_add(1, Relaxed);
                self.record_lib_refusal(*key, name, slot.id, &err);
                None
            }
        }
    }

    /// Active-epoch shard auto-GC (`V5-A3`): after a clean gameplay session with
    /// `lib_hits >= LIB_GC_MIN_SESSION_HITS`, updates `lib/shard-epochs.bin` and
    /// safely removes unpinned sealed shards untouched for `>= 12` clean sessions
    /// or oldest unprotected `0`-hit shards exceeding `LARP_PIPELINE_CACHE_MAX_GB`
    /// (default `8 GiB`). Shards referenced by the active warm manifest or
    /// `precompile-markers.bin` are pinned so a full ~94k warmup never deletes itself.
    /// Never runs under RenderDoc, offline `precompile`, or `LARP_CACHE_PRUNE=0`.
    fn prune_stale_shards(&self) {
        if OFFLINE.load(Relaxed) || renderdoc_loaded() || !cache_prune_enabled() {
            return;
        }
        let hits = self.lib_hits.load(Relaxed);
        if hits < LIB_GC_MIN_SESSION_HITS {
            return;
        }
        let mut active_pipe_keys = super::created::used_all();
        active_pipe_keys.extend(super::created::dispatched());
        active_pipe_keys.extend(super::created::quads());
        let manifest_blob_keys = super::manifest::blob_keys_for(&active_pipe_keys);
        let manifest_shards: crate::host::FastSet<usize> = self
            .shard_indices_for_keys(&manifest_blob_keys)
            .into_iter()
            .collect();
        let mut pinned_blob_keys = super::manifest::all_blob_keys();
        if let Some(scope) = self.dir.parent() {
            pinned_blob_keys.extend(super::precompile::made_blob_keys(scope));
        }
        pinned_blob_keys.extend(manifest_blob_keys);
        let pinned_shards: crate::host::FastSet<usize> = self
            .shard_indices_for_keys(&pinned_blob_keys)
            .into_iter()
            .collect();
        self.prune_stale_shards_with_pinned(
            &manifest_shards,
            &pinned_shards,
            LIB_GC_STALE_SESSIONS,
            lib_gc_budget_bytes(),
        );
    }

    #[cfg(test)]
    fn prune_stale_shards_with(
        &self,
        manifest_shards: &crate::host::FastSet<usize>,
        stale_sessions: u64,
        budget_bytes: u64,
    ) -> (usize, u64) {
        let none = crate::host::FastSet::default();
        self.prune_stale_shards_with_pinned(manifest_shards, &none, stale_sessions, budget_bytes)
    }

    fn prune_stale_shards_with_pinned(
        &self,
        manifest_shards: &crate::host::FastSet<usize>,
        pinned_shards: &crate::host::FastSet<usize>,
        stale_sessions: u64,
        budget_bytes: u64,
    ) -> (usize, u64) {
        if self.epochs_pruned.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return (0, 0);
        }
        let slots: Vec<Arc<ShardSlot>> = self.sealed.read().unwrap_or_else(|e| e.into_inner()).clone();
        if slots.is_empty() {
            return (0, 0);
        }
        let mut infos = Vec::with_capacity(slots.len());
        let mut pinned_ids = crate::host::FastSet::default();
        let mut id_to_slot: HashMap<u64, Arc<ShardSlot>> = HashMap::with_capacity(slots.len());
        for (idx, slot) in slots.iter().enumerate() {
            if slot.failed.load(Acquire) {
                continue;
            }
            if pinned_shards.contains(&idx) {
                pinned_ids.insert(slot.id);
            }
            infos.push(ShardGcInfo {
                id: slot.id,
                len: slot.len as u64,
                key_count: slot.key_count,
                hits_this_session: slot.hits_this_session.load(Relaxed),
                in_active_manifest: manifest_shards.contains(&idx),
            });
            id_to_slot.insert(slot.id, Arc::clone(slot));
        }
        if infos.is_empty() {
            return (0, 0);
        }

        let ledger_path = self.dir.join(LIB_EPOCH_FILE);
        let prev = ShardEpochLedger::read(&ledger_path);
        let plan = plan_shard_gc_with_pinned(&prev, &infos, &pinned_ids, stale_sessions, budget_bytes);

        let mut removed = 0usize;
        let mut removed_bytes = 0u64;
        for id in &plan.prune_ids {
            if let Some(slot) = id_to_slot.get(id) {
                slot.failed.store(true, Release);
                // Release COM library + OS mapping before unlinking on Windows.
                let prev_loaded = slot.loaded.write().unwrap_or_else(|e| e.into_inner()).take();
                drop(prev_loaded);
                if std::fs::remove_file(&slot.path).is_ok() || !slot.path.exists() {
                    let _ = std::fs::remove_file(&slot.idx_path);
                    removed += 1;
                    removed_bytes = removed_bytes.saturating_add(slot.len as u64);
                }
            }
        }

        if std::fs::create_dir_all(&self.dir).is_ok() {
            let _ = plan.next_ledger.write(&ledger_path);
        }

        if removed > 0 {
            tracing::info!(
                session = plan.next_ledger.session_seq,
                lib_hits = self.lib_hits.load(Relaxed),
                removed,
                pruned_by_age = plan.pruned_by_age,
                pruned_by_budget = plan.pruned_by_budget,
                pruned_by_sparse = plan.pruned_by_sparse,
                freed_mb = format_args!("{:.1}", removed_bytes as f64 / (1024.0 * 1024.0)),
                kept_shards = plan.next_ledger.last_hit.len(),
                "pipeline library: pruned stale sealed shards"
            );
        }
        (removed, removed_bytes)
    }

    fn store_pso(self: &Arc<Self>, key: [u8; 16], name: &str, pso: &ID3D12PipelineState, bucket: usize) -> bool {
        if pix_loaded() {
            return false;
        }
        let Some(wname) = encode_wide_key(name) else { return false };
        let Some(replacing) = self.claim_store_slot(key) else { return true };
        let b = bucket & (LIB_ACTIVE_BUCKETS - 1);
        let mut ok = false;
        let to_seal: Option<ActiveLibShard> = {
            let mut active = self.active[b].lock().unwrap_or_else(|e| e.into_inner());
            if active.is_none() {
                let Some(host) = crate::host::host() else {
                    if replacing {
                        self.restore_refused(key);
                    }
                    return false;
                };
                use windows::core::Interface;
                let Ok(device1) = host.device.cast::<ID3D12Device1>() else {
                    if replacing {
                        self.restore_refused(key);
                    }
                    return false;
                };
                // SAFETY: empty initial blob creates a new mutable pipeline library.
                let Ok(lib) = (unsafe { device1.CreatePipelineLibrary::<ID3D12PipelineLibrary1>(&[]) }) else {
                    if replacing {
                        self.restore_refused(key);
                    }
                    return false;
                };
                *active = Some(ActiveLibShard {
                    lib,
                    keys: crate::host::FastSet::default(),
                });
            }
            let Some(cur) = active.as_mut() else {
                if replacing {
                    self.restore_refused(key);
                }
                return false;
            };
            if cur.keys.contains(&key) {
                ok = true;
                None
            } else {
                // SAFETY: valid null-terminated UTF-16 key and live PSO from the same device.
                let stored = unsafe { cur.lib.StorePipeline(windows::core::PCWSTR(wname.as_ptr()), pso) };
                if stored.is_ok() {
                    cur.keys.insert(key);
                    self.lib_stored.fetch_add(1, Relaxed);
                    ok = true;
                }
                let over_count = cur.keys.len() >= LIB_SHARD_SEAL_COUNT;
                let over_bytes = !over_count
                    && cur.keys.len().is_multiple_of(64)
                    // SAFETY: live pipeline library query.
                    && unsafe { cur.lib.GetSerializedSize() } >= LIB_SHARD_MAX_BYTES;
                if over_count || over_bytes {
                    active.take()
                } else {
                    None
                }
            }
        };
        if !ok && replacing {
            self.restore_refused(key);
        }
        if let Some(shard) = to_seal {
            self.enqueue_seal(shard);
        }
        ok
    }

    fn flush_active(self: &Arc<Self>, min_keys: usize) {
        for slot in &self.active {
            let to_seal = {
                let mut active = slot.lock().unwrap_or_else(|e| e.into_inner());
                if active.as_ref().is_some_and(|a| a.keys.len() >= min_keys) {
                    active.take()
                } else {
                    None
                }
            };
            if let Some(shard) = to_seal {
                self.enqueue_seal(shard);
            }
        }
    }

    fn enqueue_seal(self: &Arc<Self>, shard: ActiveLibShard) {
        if shard.keys.is_empty() {
            return;
        }
        if OFFLINE.load(Relaxed) {
            self.seal_on_writer(shard);
            return;
        }
        // V3-1.1.6: Track pending seal jobs in `COUNTS.queue` so `end()` /
        // `finish_offline_writes()` wait for the final unsealed shard instead of
        // racing exit and losing up to 511 PSOs.
        COUNTS.queue.fetch_add(1, Relaxed);
        if !send(Job::SealLibShard {
            vault: Arc::clone(self),
            shard,
        }) {
            COUNTS.queue.fetch_sub(1, Relaxed);
        }
    }

    fn seal_on_writer(&self, shard: ActiveLibShard) {
        let _zone = larp_tracy::zone!("pipeline library: seal shard");
        if shard.keys.is_empty() {
            return;
        }
        // SAFETY: live pipeline library exclusively owned here.
        let size = unsafe { shard.lib.GetSerializedSize() };
        if size == 0 {
            return;
        }
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` has exact `GetSerializedSize()` capacity.
        if unsafe { shard.lib.Serialize(&mut buf) }.is_err() {
            return;
        }
        if !is_valid_lib_shard_blob(&buf) {
            static SAID_EMPTY: AtomicBool = AtomicBool::new(false);
            if !SAID_EMPTY.swap(true, Relaxed) {
                tracing::warn!(
                    bytes = size,
                    keys = shard.keys.len(),
                    "pipeline library: skipped empty/header-only serialized shard (capture hook or driver quirk; said once)"
                );
            }
            return;
        }
        let keys: Vec<[u8; 16]> = shard.keys.into_iter().collect();
        drop(shard.lib);

        if std::fs::create_dir_all(&self.dir).is_err() {
            return;
        }
        let pid = std::process::id();
        let idx_bytes = Self::write_idx_bytes(&keys);
        // Atomically claim a unique `shard-{id:04}.lib` via `CREATE_NEW` so concurrent
        // multiprocess `precompile` workers never overwrite each other's shards.
        // Readers require `shard-{id:04}.idx` to exist (`open()` line 456), so publishing
        // `.idx` via atomic rename last keeps partially written shards invisible.
        let mut claimed = None;
        for _ in 0..65_536u32 {
            let id = self.next_id.fetch_add(1, Relaxed);
            let lib_path = self.dir.join(format!("shard-{id:04}.lib"));
            let idx_path = self.dir.join(format!("shard-{id:04}.idx"));
            if idx_path.exists() {
                continue;
            }
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lib_path) {
                Ok(file) => {
                    claimed = Some((id, file, lib_path, idx_path));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => return,
            }
        }
        let Some((id, mut lib_file, lib_path, idx_path)) = claimed else {
            return;
        };
        static IDX_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let idx_tmp = self
            .dir
            .join(format!("shard-{id:04}.idx.{pid}.{}.tmp", IDX_TMP_SEQ.fetch_add(1, Relaxed)));
        let wrote = std::io::Write::write_all(&mut lib_file, &buf)
            .and_then(|()| {
                drop(lib_file);
                std::fs::write(&idx_tmp, &idx_bytes)
            })
            .and_then(|()| std::fs::rename(&idx_tmp, &idx_path));
        drop(buf);
        if wrote.is_err() {
            let _ = std::fs::remove_file(&idx_tmp);
            let _ = std::fs::remove_file(&lib_path);
            return;
        }
        self.lib_sealed.fetch_add(1, Relaxed);

        self.register_sealed_slot(id, lib_path, idx_path, size, keys);
    }
}

struct PackWriterState {
    lock: Option<std::fs::File>,
    file: Option<std::fs::File>,
    write_offset: u64,
    dirty: bool,
}

struct ShardWriterState {
    path: PathBuf,
    file: std::fs::File,
    write_offset: u64,
}

struct PackVault {
    dir: PathBuf,
    pack_path: PathBuf,
    idx_path: PathBuf,
    lock_path: PathBuf,
    mapped: Option<Arc<PackMapping>>,
    reader: OnceLock<std::fs::File>,
    index: ShardedPackIndex,
    writer: Mutex<PackWriterState>,
    shard_writer: Mutex<Option<ShardWriterState>>,
    shard_entries: RwLock<crate::host::FastMap<[u8; 16], (PathBuf, PackEntry)>>,
    shard_count: AtomicUsize,
    read_only: AtomicBool,
    warned_read_only: AtomicBool,
    migrating: Mutex<crate::host::FastSet<[u8; 16]>>,
    pack_hits: AtomicU64,
    pack_appends: AtomicU64,
    pack_migrated: AtomicU64,
    packvault_lookups: AtomicU64,
    packvault_loose_fallbacks: AtomicU64,
    packfile_shard_writes: AtomicU64,
    packfile_shard_merged: AtomicU64,
    packfile_corrupt_preserved: AtomicU64,
    packfile_index_hits: AtomicU64,
}

static PACKVAULT_SHARDS_MERGED_GLOBAL: AtomicU64 = AtomicU64::new(0);

/// Acquires an exclusive non-blocking OS lock on the sidecar `blobs.pack.lock`
/// file (`57-larp-more-better af6892c`, W11C+-2). Locking a sidecar rather than
/// `blobs.pack` avoids Windows mandatory-lock interference with concurrent
/// `seek_read` and `PackMapping` reads.
fn acquire_pack_lock(lock_path: &Path) -> Option<std::fs::File> {
    let file = match std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
    {
        Ok(file) => file,
        Err(err) => {
            tracing::warn!(error = %err, path = %lock_path.display(), "pipeline blobs: pack lock file unavailable, opening read-only");
            return None;
        }
    };
    match file.try_lock() {
        Ok(()) => Some(file),
        Err(std::fs::TryLockError::WouldBlock) => None,
        Err(std::fs::TryLockError::Error(err)) => {
            tracing::warn!(error = %err, path = %lock_path.display(), "pipeline blobs: pack lock failed, opening read-only");
            None
        }
    }
}

#[inline]
fn align8(n: u64) -> u64 {
    (n + 7) & !7
}

#[inline]
fn blobs_pack_enabled() -> bool {
    !cfg!(test)
}

impl PackVault {
    fn open(dir: &Path) -> Arc<Self> {
        Self::open_inner(dir, true)
    }

    fn open_inner(dir: &Path, map_view: bool) -> Arc<Self> {
        let pack_path = dir.join(PACK_FILE);
        let idx_path = dir.join(PACK_IDX_FILE);
        let lock_path = dir.join(PACK_LOCK_FILE);
        // Only acquire eagerly when `dir` already exists so `open()` never creates
        // empty directories prematurely; `append()` acquires lazily after `create_dir_all`.
        let (lock, read_only) = if dir.is_dir() {
            match acquire_pack_lock(&lock_path) {
                Some(file) => (Some(file), false),
                None => (None, true),
            }
        } else {
            (None, false)
        };
        if read_only {
            tracing::warn!(
                path = %lock_path.display(),
                "pipeline blobs: blobs.pack lock held by another handle, opening read-only"
            );
        }
        let mut index = crate::host::FastMap::default();
        let mut valid_len = 0u64;
        let mut dirty = false;
        let mut index_hits = 0u64;
        let mut corrupt_preserved = 0u64;
        let mut shard_merged = 0u64;
        let mut writer_file = None;

        if let Ok(meta) = std::fs::metadata(&pack_path)
            && meta.is_file()
            && meta.len() >= PACK_MAGIC.len() as u64
        {
            let file_len = meta.len();
            // Fast path: load verified `blobs.pack.idx`, distinguishing missing
            // vs corrupt vs transient I/O errors so errors never wipe `blobs.pack`.
            match Self::try_load_index(&idx_path, file_len, &mut index) {
                PackIndexOutcome::Loaded(indexed_len) => {
                    index_hits = 1;
                    valid_len = indexed_len;
                    if indexed_len < file_len {
                        // Crash recovery: scan any tail records appended after last idx flush.
                        valid_len = Self::scan_tail(&pack_path, indexed_len, file_len, &mut index);
                        dirty = true;
                    }
                }
                PackIndexOutcome::Missing => {
                    // No index yet: recover full index directly from `blobs.pack`.
                    valid_len = Self::scan_tail(&pack_path, 0, file_len, &mut index);
                    dirty = valid_len > 0;
                }
                PackIndexOutcome::Corrupt => {
                    corrupt_preserved = 1;
                    tracing::warn!(
                        idx_path = %idx_path.display(),
                        pack_path = %pack_path.display(),
                        "pipeline blobs: blobs.pack.idx corrupt (magic/version/CRC mismatch); preserving cache and rebuilding index from verified pack tail"
                    );
                    if !read_only {
                        let backup = idx_path.with_extension("idx.corrupt");
                        if !backup.exists() {
                            let _ = std::fs::copy(&idx_path, &backup);
                        }
                    }
                    valid_len = Self::scan_tail(&pack_path, 0, file_len, &mut index);
                    dirty = valid_len > 0 && !read_only;
                }
                PackIndexOutcome::IoError => {
                    // Transient I/O / AV / sharing error: recover read view in memory
                    // without marking dirty so we never overwrite a potentially valid index.
                    tracing::warn!(
                        idx_path = %idx_path.display(),
                        pack_path = %pack_path.display(),
                        "pipeline blobs: transient I/O error reading blobs.pack.idx; preserving on-disk index"
                    );
                    valid_len = Self::scan_tail(&pack_path, 0, file_len, &mut index);
                    dirty = false;
                }
            }
        }

        if !read_only && dir.is_dir() {
            let merged = Self::merge_shards(
                dir,
                &pack_path,
                &mut writer_file,
                &mut valid_len,
                &mut index,
            );
            if merged > 0 {
                shard_merged = merged;
                PACKVAULT_SHARDS_MERGED_GLOBAL.fetch_add(merged, Relaxed);
                dirty = true;
                tracing::info!(
                    merged_records = merged,
                    dir = %dir.display(),
                    "pipeline blobs: merged contended blobs.pack.shard-*.bin entries"
                );
            }
        }

        let mapped = if map_view
            && valid_len > PACK_MAGIC.len() as u64
            && let Ok(map_len) = usize::try_from(valid_len)
        {
            PackMapping::open(&pack_path, map_len).ok().map(Arc::new)
        } else {
            None
        };

        let entries = index.len();
        if entries > 0 {
            crate::cache_gc::note_indexed_batch_with_sizes(index.iter().map(|(&k, e)| (k, e.len)));
            tracing::info!(
                entries,
                mb = format_args!("{:.1}", valid_len as f64 / (1024.0 * 1024.0)),
                mapped = mapped.is_some(),
                shard_merged,
                corrupt_preserved,
                "pipeline blobs: opened packed mmap vault (blobs.pack)"
            );
        }

        let vault = Arc::new(Self {
            dir: dir.to_path_buf(),
            pack_path,
            idx_path,
            lock_path,
            mapped,
            reader: OnceLock::new(),
            index: ShardedPackIndex::from_flat(index),
            writer: Mutex::new(PackWriterState {
                lock,
                file: writer_file,
                write_offset: valid_len,
                dirty: dirty && !read_only,
            }),
            shard_writer: Mutex::new(None),
            shard_entries: RwLock::new(crate::host::FastMap::default()),
            shard_count: AtomicUsize::new(0),
            read_only: AtomicBool::new(read_only),
            warned_read_only: AtomicBool::new(read_only),
            migrating: Mutex::new(crate::host::FastSet::default()),
            pack_hits: AtomicU64::new(0),
            pack_appends: AtomicU64::new(0),
            pack_migrated: AtomicU64::new(0),
            packvault_lookups: AtomicU64::new(0),
            packvault_loose_fallbacks: AtomicU64::new(0),
            packfile_shard_writes: AtomicU64::new(0),
            packfile_shard_merged: AtomicU64::new(shard_merged),
            packfile_corrupt_preserved: AtomicU64::new(corrupt_preserved),
            packfile_index_hits: AtomicU64::new(index_hits),
        });
        if shard_merged > 0 && !read_only {
            vault.flush_index();
        }
        vault
    }

    #[inline]
    fn is_read_only(&self) -> bool {
        self.read_only.load(Acquire)
    }

    fn mark_read_only(&self) {
        self.read_only.store(true, Release);
        if !self.warned_read_only.swap(true, Relaxed) {
            tracing::warn!(
                path = %self.lock_path.display(),
                "pipeline blobs: blobs.pack lock held by another handle, routing appends to .shard-<pid>.bin"
            );
        }
    }

    fn try_load_index(
        idx_path: &Path,
        actual_pack_len: u64,
        out: &mut crate::host::FastMap<[u8; 16], PackEntry>,
    ) -> PackIndexOutcome {
        let bytes = match std::fs::read(idx_path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return PackIndexOutcome::Missing;
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    path = %idx_path.display(),
                    "pipeline blobs: failed reading blobs.pack.idx"
                );
                return PackIndexOutcome::IoError;
            }
        };
        if bytes.len() < PACK_IDX_HDR + PACK_IDX_TRAILER {
            return PackIndexOutcome::Corrupt;
        }
        if &bytes[..8] != PACK_IDX_MAGIC {
            return PackIndexOutcome::Corrupt;
        }
        let body_len = bytes.len() - PACK_IDX_TRAILER;
        if blake3::hash(&bytes[..body_len]).as_bytes()[..16] != bytes[body_len..] {
            return PackIndexOutcome::Corrupt;
        }
        let Ok(pack_len_bytes) = bytes[8..16].try_into() else {
            return PackIndexOutcome::Corrupt;
        };
        let Ok(count_bytes) = bytes[16..24].try_into() else {
            return PackIndexOutcome::Corrupt;
        };
        let pack_len = u64::from_le_bytes(pack_len_bytes);
        let count = u64::from_le_bytes(count_bytes) as usize;
        if pack_len > actual_pack_len || pack_len < PACK_MAGIC.len() as u64 {
            return PackIndexOutcome::Corrupt;
        }
        let Some(expected_len) = count
            .checked_mul(PACK_IDX_REC)
            .and_then(|n| PACK_IDX_HDR.checked_add(n))
        else {
            return PackIndexOutcome::Corrupt;
        };
        if body_len != expected_len {
            return PackIndexOutcome::Corrupt;
        }
        out.reserve(count);
        let mut cursor = PACK_IDX_HDR;
        for _ in 0..count {
            let mut key = [0u8; 16];
            key.copy_from_slice(&bytes[cursor..cursor + 16]);
            let Ok(off_bytes) = bytes[cursor + 16..cursor + 24].try_into() else {
                out.clear();
                return PackIndexOutcome::Corrupt;
            };
            let Ok(len_bytes) = bytes[cursor + 24..cursor + 32].try_into() else {
                out.clear();
                return PackIndexOutcome::Corrupt;
            };
            let offset = u64::from_le_bytes(off_bytes);
            let len = u64::from_le_bytes(len_bytes);
            let mut hash16 = [0u8; 16];
            hash16.copy_from_slice(&bytes[cursor + 32..cursor + 48]);
            cursor += PACK_IDX_REC;
            if len == 0 || offset.checked_add(len).is_none_or(|end| end > pack_len) {
                out.clear();
                return PackIndexOutcome::Corrupt;
            }
            out.insert(key, PackEntry { offset, len, hash16 });
        }
        PackIndexOutcome::Loaded(pack_len)
    }

    fn scan_shard_valid_end(file: &mut std::fs::File, file_len: u64) -> u64 {
        use std::io::{Read, Seek, SeekFrom};
        if file_len < PACK_SHARD_MAGIC.len() as u64 {
            return 0;
        }
        let mut magic = [0u8; 8];
        if file.seek(SeekFrom::Start(0)).is_err() || file.read_exact(&mut magic).is_err() || &magic != PACK_SHARD_MAGIC {
            return 0;
        }
        let mut pos = PACK_SHARD_MAGIC.len() as u64;
        let mut hdr = [0u8; PACK_REC_HDR];
        while pos + PACK_REC_HDR as u64 <= file_len {
            if file.read_exact(&mut hdr).is_err() {
                break;
            }
            let len = u64::from_le_bytes(hdr[16..24].try_into().unwrap_or_default());
            let payload_off = pos + PACK_REC_HDR as u64;
            let Some(payload_end) = payload_off.checked_add(len) else {
                break;
            };
            let next_pos = align8(payload_end);
            if len == 0 || next_pos > file_len {
                break;
            }
            if file.seek(SeekFrom::Start(next_pos)).is_err() {
                break;
            }
            pos = next_pos;
        }
        pos
    }

    fn merge_shards(
        dir: &Path,
        pack_path: &Path,
        writer_file: &mut Option<std::fs::File>,
        valid_len: &mut u64,
        index: &mut crate::host::FastMap<[u8; 16], PackEntry>,
    ) -> u64 {
        use std::io::{Read, Seek, SeekFrom, Write};
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        let Ok(rd) = std::fs::read_dir(dir) else {
            return 0;
        };
        let mut shard_paths: Vec<PathBuf> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                (name.starts_with(PACK_SHARD_PREFIX) && name.ends_with(PACK_SHARD_SUFFIX))
                    .then(|| e.path())
            })
            .collect();
        if shard_paths.is_empty() {
            return 0;
        }
        shard_paths.sort();

        let mut merged_total = 0u64;
        let pad = [0u8; 8];
        for shard_path in shard_paths {
            let mut shard = match std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(&shard_path)
            {
                Ok(f) => f,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    tracing::warn!(error = %err, shard = %shard_path.display(), "pipeline blobs: shard open failed during merge");
                    continue;
                }
            };
            if shard.try_lock().is_err() {
                continue;
            }
            let Ok(meta) = shard.metadata() else {
                continue;
            };
            let shard_len = meta.len();
            if shard_len < PACK_SHARD_MAGIC.len() as u64 {
                continue;
            }
            let mut magic = [0u8; 8];
            if shard.read_exact(&mut magic).is_err() || &magic != PACK_SHARD_MAGIC {
                tracing::warn!(shard = %shard_path.display(), "pipeline blobs: shard magic mismatch, keeping untouched");
                continue;
            }

            let mut pos = PACK_SHARD_MAGIC.len() as u64;
            let mut hdr = [0u8; PACK_REC_HDR];
            let mut payload = Vec::new();
            let mut shard_merged = 0u64;
            let mut write_failed = false;

            while pos + PACK_REC_HDR as u64 <= shard_len {
                if shard.seek(SeekFrom::Start(pos)).is_err() || shard.read_exact(&mut hdr).is_err() {
                    break;
                }
                let mut key = [0u8; 16];
                key.copy_from_slice(&hdr[0..16]);
                let len = u64::from_le_bytes(hdr[16..24].try_into().unwrap_or_default());
                let mut hash16 = [0u8; 16];
                hash16.copy_from_slice(&hdr[24..40]);
                let payload_off = pos + PACK_REC_HDR as u64;
                let Some(payload_end) = payload_off.checked_add(len) else {
                    break;
                };
                let next_pos = align8(payload_end);
                if len == 0 || next_pos > shard_len {
                    break;
                }
                let Ok(len_usize) = usize::try_from(len) else {
                    break;
                };
                payload.resize(len_usize, 0);
                if shard.read_exact(&mut payload).is_err() {
                    break;
                }
                if blake3::hash(&payload).as_bytes()[..16] != hash16 {
                    tracing::warn!(shard = %shard_path.display(), offset = pos, "pipeline blobs: shard record CRC mismatch; stopping shard replay");
                    break;
                }
                if !index.contains_key(&key) {
                    if writer_file.is_none() {
                        match std::fs::OpenOptions::new()
                            .read(true)
                            .write(true)
                            .create(true)
                            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                            .open(pack_path)
                        {
                            Ok(mut f) => {
                                if *valid_len == 0 {
                                    if f.seek(SeekFrom::Start(0)).is_err() || f.write_all(PACK_MAGIC).is_err() {
                                        write_failed = true;
                                        break;
                                    }
                                    *valid_len = PACK_MAGIC.len() as u64;
                                }
                                *writer_file = Some(f);
                            }
                            Err(err) => {
                                tracing::warn!(error = %err, path = %pack_path.display(), "pipeline blobs: failed opening pack during shard merge");
                                write_failed = true;
                                break;
                            }
                        }
                    }
                    let dst = writer_file.as_mut().unwrap();
                    let write_offset = *valid_len;
                    let dst_payload_off = write_offset + PACK_REC_HDR as u64;
                    let dst_payload_end = dst_payload_off + len;
                    let dst_next = align8(dst_payload_end);
                    let pad_len = (dst_next - dst_payload_end) as usize;
                    if dst.seek(SeekFrom::Start(write_offset)).is_err()
                        || dst.write_all(&hdr).is_err()
                        || dst.write_all(&payload).is_err()
                        || (pad_len > 0 && dst.write_all(&pad[..pad_len]).is_err())
                    {
                        write_failed = true;
                        break;
                    }
                    *valid_len = dst_next;
                    index.insert(key, PackEntry { offset: dst_payload_off, len, hash16 });
                    shard_merged += 1;
                }
                pos = next_pos;
            }

            if write_failed {
                break;
            }
            if shard_merged > 0
                && let Some(dst) = writer_file.as_ref()
                && let Err(err) = dst.sync_data()
            {
                tracing::warn!(error = %err, path = %pack_path.display(), "pipeline blobs: syncing pack after shard merge failed; retaining shard");
                break;
            }
            merged_total += shard_merged;
            drop(shard);
            if let Err(err) = std::fs::remove_file(&shard_path) {
                tracing::warn!(error = %err, shard = %shard_path.display(), "pipeline blobs: failed removing merged shard");
            }
        }
        merged_total
    }

    fn scan_tail(
        pack_path: &Path,
        from_offset: u64,
        file_len: u64,
        out: &mut crate::host::FastMap<[u8; 16], PackEntry>,
    ) -> u64 {
        use std::io::{Read, Seek, SeekFrom};
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        let Ok(mut file) = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .open(pack_path)
        else {
            return from_offset;
        };
        let mut pos = from_offset;
        if pos == 0 {
            let mut magic = [0u8; 8];
            if file.read_exact(&mut magic).is_err() || &magic != PACK_MAGIC {
                return 0;
            }
            pos = PACK_MAGIC.len() as u64;
        } else if file.seek(SeekFrom::Start(pos)).is_err() {
            return from_offset;
        }
        let mut hdr = [0u8; PACK_REC_HDR];
        while pos + PACK_REC_HDR as u64 <= file_len {
            if file.read_exact(&mut hdr).is_err() {
                break;
            }
            let mut key = [0u8; 16];
            key.copy_from_slice(&hdr[0..16]);
            let len = u64::from_le_bytes(hdr[16..24].try_into().unwrap_or_default());
            let mut hash16 = [0u8; 16];
            hash16.copy_from_slice(&hdr[24..40]);
            let payload_off = pos + PACK_REC_HDR as u64;
            let Some(payload_end) = payload_off.checked_add(len) else {
                break;
            };
            let next_pos = align8(payload_end);
            if len == 0 || next_pos > file_len {
                break;
            }
            if file.seek(SeekFrom::Start(next_pos)).is_err() {
                break;
            }
            out.insert(key, PackEntry { offset: payload_off, len, hash16 });
            pos = next_pos;
        }
        pos
    }

    #[inline]
    fn contains(&self, key: &[u8; 16]) -> bool {
        if self.index.contains_key(key) {
            return true;
        }
        if self.shard_count.load(Relaxed) > 0 {
            return self.shard_entries.read().unwrap_or_else(|e| e.into_inner()).contains_key(key);
        }
        false
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    fn sorted_keys(&self) -> Vec<[u8; 16]> {
        let mut keys: Vec<[u8; 16]> = self.index.snapshot().into_iter().map(|(k, _)| k).collect();
        keys.sort_unstable();
        keys
    }

    /// Touches the blob's backing pages inside the initial mmap prefix without
    /// allocating or incrementing runtime `COUNTS.read`.
    fn touch_key(&self, key: &[u8; 16]) -> bool {
        let Some(entry) = self.index.get(key) else {
            return false;
        };
        let (Ok(offset), Ok(len)) = (usize::try_from(entry.offset), usize::try_from(entry.len)) else {
            return false;
        };
        if len == 0 {
            return false;
        }
        if let Some(map) = &self.mapped
            && offset.checked_add(len).is_some_and(|end| end <= map.len)
        {
            let slice = &map.as_slice()[offset..offset + len];
            let mut acc = slice[slice.len() - 1];
            let mut i = 0usize;
            while i < slice.len() {
                acc ^= slice[i];
                i += 4096;
            }
            std::hint::black_box(acc);
        }
        true
    }

    fn read_bounded(&self, key: &[u8; 16], max_payload: usize) -> Option<BlobData> {
        let Some(entry) = self.index.get(key) else {
            self.packvault_lookups.fetch_add(1, Relaxed);
            return None;
        };
        let len = usize::try_from(entry.len).ok()?;
        if len == 0 || len > max_payload {
            self.packvault_lookups.fetch_add(1, Relaxed);
            return None;
        }
        match self.read(key) {
            Found::Blob(blob) => Some(blob),
            Found::Absent | Found::Damaged | Found::Locked => None,
        }
    }

    fn read_from_shard(&self, key: &[u8; 16]) -> Found {
        use std::os::windows::fs::{FileExt, OpenOptionsExt};
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        let Some((path, entry)) = self
            .shard_entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
        else {
            return Found::Absent;
        };
        let Ok(len) = usize::try_from(entry.len) else {
            return Found::Damaged;
        };
        let mut buf = vec![0u8; len];
        let mut filled = 0usize;
        // Read through the owning `shard_writer` handle first to avoid Windows
        // mandatory-lock `ERROR_LOCK_VIOLATION` on a second handle to the same file.
        let read_via_writer = {
            let sw = self.shard_writer.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = sw.as_ref().filter(|s| s.path == path) {
                let mut ok = true;
                while filled < len {
                    match state.file.seek_read(&mut buf[filled..], entry.offset + filled as u64) {
                        Ok(0) | Err(_) => {
                            ok = false;
                            break;
                        }
                        Ok(n) => filled += n,
                    }
                }
                Some(ok)
            } else {
                None
            }
        };
        if let Some(ok) = read_via_writer {
            if !ok {
                return Found::Damaged;
            }
        } else {
            let Ok(file) = std::fs::OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(path)
            else {
                return Found::Damaged;
            };
            while filled < len {
                match file.seek_read(&mut buf[filled..], entry.offset + filled as u64) {
                    Ok(0) | Err(_) => return Found::Damaged,
                    Ok(n) => filled += n,
                }
            }
        }
        if !blob_verify_on_read() || blake3::hash(&buf).as_bytes()[..16] == entry.hash16 {
            self.pack_hits.fetch_add(1, Relaxed);
            Found::Blob(BlobData::Raw(buf))
        } else {
            Found::Damaged
        }
    }

    fn read(&self, key: &[u8; 16]) -> Found {
        self.packvault_lookups.fetch_add(1, Relaxed);
        let Some(entry) = self.index.get(key) else {
            if self.shard_count.load(Relaxed) > 0 {
                return self.read_from_shard(key);
            }
            return Found::Absent;
        };
        let Ok(offset) = usize::try_from(entry.offset) else {
            return Found::Damaged;
        };
        let Ok(len) = usize::try_from(entry.len) else {
            return Found::Damaged;
        };
        let verify = blob_verify_on_read();
        if let Some(map) = &self.mapped
            && offset.checked_add(len).is_some_and(|end| end <= map.len)
        {
            if !verify || blake3::hash(&map.as_slice()[offset..offset + len]).as_bytes()[..16] == entry.hash16 {
                self.pack_hits.fetch_add(1, Relaxed);
                return Found::Blob(BlobData::Mapped {
                    map: Arc::clone(map),
                    offset,
                    len,
                });
            }
            return Found::Damaged;
        }
        // Entry was appended during this process past the initial mmap prefix:
        // read directly via positional `seek_read` on a shared file handle.
        let reader = self.reader.get_or_init(|| {
            use std::os::windows::fs::OpenOptionsExt;
            use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
            std::fs::OpenOptions::new()
                .read(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(&self.pack_path)
                .expect("blobs.pack readable after append")
        });
        let mut buf = vec![0u8; len];
        let mut filled = 0usize;
        while filled < len {
            use std::os::windows::fs::FileExt;
            match reader.seek_read(&mut buf[filled..], entry.offset + filled as u64) {
                Ok(0) | Err(_) => return Found::Damaged,
                Ok(n) => filled += n,
            }
        }
        if !verify || blake3::hash(&buf).as_bytes()[..16] == entry.hash16 {
            self.pack_hits.fetch_add(1, Relaxed);
            Found::Blob(BlobData::Raw(buf))
        } else {
            Found::Damaged
        }
    }

    fn open_shard_writer(dir: &Path) -> std::io::Result<ShardWriterState> {
        use std::io::{Seek, SeekFrom, Write};
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        static SHARD_SEQ: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(dir)?;
        let pid = std::process::id();
        for attempt in 0..16u64 {
            let path = if attempt == 0 {
                dir.join(format!("{PACK_SHARD_PREFIX}{pid}{PACK_SHARD_SUFFIX}"))
            } else {
                let seq = SHARD_SEQ.fetch_add(1, Relaxed);
                dir.join(format!("{PACK_SHARD_PREFIX}{pid}-{seq}{PACK_SHARD_SUFFIX}"))
            };
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(&path)?;
            match file.try_lock() {
                Ok(()) => {
                    let file_len = file.metadata()?.len();
                    let write_offset = if file_len == 0 {
                        file.seek(SeekFrom::Start(0))?;
                        file.write_all(PACK_SHARD_MAGIC)?;
                        PACK_SHARD_MAGIC.len() as u64
                    } else {
                        let valid_end = Self::scan_shard_valid_end(&mut file, file_len);
                        if valid_end == 0 {
                            continue;
                        }
                        file.seek(SeekFrom::Start(valid_end))?;
                        valid_end
                    };
                    return Ok(ShardWriterState { path, file, write_offset });
                }
                Err(std::fs::TryLockError::WouldBlock) => continue,
                Err(std::fs::TryLockError::Error(err)) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::WouldBlock,
            "could not acquire a packfile shard writer",
        ))
    }

    fn append_shard(&self, key: [u8; 16], blob: &[u8], replace: bool) -> std::io::Result<bool> {
        use std::io::{Seek, SeekFrom, Write};
        if blob.is_empty() {
            return Ok(false);
        }
        if !replace && self.contains(&key) {
            return Ok(false);
        }
        let mut sw = self.shard_writer.lock().unwrap_or_else(|e| e.into_inner());
        if !replace && self.contains(&key) {
            return Ok(false);
        }
        if sw.is_none() {
            *sw = Some(Self::open_shard_writer(&self.dir)?);
        }
        let state = sw.as_mut().unwrap();
        let hash16: [u8; 16] = blake3::hash(blob).as_bytes()[..16].try_into().unwrap();
        let mut hdr = [0u8; PACK_REC_HDR];
        hdr[0..16].copy_from_slice(&key);
        hdr[16..24].copy_from_slice(&(blob.len() as u64).to_le_bytes());
        hdr[24..40].copy_from_slice(&hash16);
        let write_offset = state.write_offset;
        let payload_off = write_offset + PACK_REC_HDR as u64;
        let payload_end = payload_off + blob.len() as u64;
        let next_off = align8(payload_end);
        let pad_len = (next_off - payload_end) as usize;
        let pad = [0u8; 8];
        state.file.seek(SeekFrom::Start(write_offset))?;
        state.file.write_all(&hdr)?;
        state.file.write_all(blob)?;
        if pad_len > 0 {
            state.file.write_all(&pad[..pad_len])?;
        }
        state.write_offset = next_off;
        let path = state.path.clone();
        drop(sw);
        {
            let mut entries = self.shard_entries.write().unwrap_or_else(|e| e.into_inner());
            entries.insert(
                key,
                (
                    path,
                    PackEntry {
                        offset: payload_off,
                        len: blob.len() as u64,
                        hash16,
                    },
                ),
            );
            self.shard_count.store(entries.len(), Relaxed);
        }
        self.packfile_shard_writes.fetch_add(1, Relaxed);
        Ok(true)
    }

    /// Appends `(key, blob)` to `blobs.pack` and updates the in-memory index.
    /// When `blobs.pack.lock` is held by another handle, falls back to an
    /// append-only `.shard-<pid>.bin` file merged automatically on the next
    /// writer open (`111-robo/packfile.rs`, `GPL-3.0-or-later`).
    /// Returns `Ok(true)` if written, `Ok(false)` if already present and `!replace`.
    fn append(&self, key: [u8; 16], blob: &[u8], replace: bool) -> std::io::Result<bool> {
        use std::io::{Seek, SeekFrom, Write};
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE};
        if blob.is_empty() {
            return Ok(false);
        }
        if self.is_read_only() {
            return self.append_shard(key, blob, replace);
        }
        if !replace && self.contains(&key) {
            return Ok(false);
        }
        let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_read_only() {
            drop(ws);
            return self.append_shard(key, blob, replace);
        }
        if !replace && self.contains(&key) {
            return Ok(false);
        }
        if ws.lock.is_none() {
            std::fs::create_dir_all(&self.dir)?;
            match acquire_pack_lock(&self.lock_path) {
                Some(lock) => ws.lock = Some(lock),
                None => {
                    self.mark_read_only();
                    drop(ws);
                    return self.append_shard(key, blob, replace);
                }
            }
        }
        if ws.file.is_none() {
            std::fs::create_dir_all(&self.dir)?;
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
                .open(&self.pack_path)?;
            if ws.write_offset == 0 {
                file.seek(SeekFrom::Start(0))?;
                file.write_all(PACK_MAGIC)?;
                ws.write_offset = PACK_MAGIC.len() as u64;
            } else {
                file.seek(SeekFrom::Start(ws.write_offset))?;
            }
            ws.file = Some(file);
        }
        let hash16: [u8; 16] = blake3::hash(blob).as_bytes()[..16].try_into().unwrap();
        let mut hdr = [0u8; PACK_REC_HDR];
        hdr[0..16].copy_from_slice(&key);
        hdr[16..24].copy_from_slice(&(blob.len() as u64).to_le_bytes());
        hdr[24..40].copy_from_slice(&hash16);
        let write_offset = ws.write_offset;
        let payload_off = write_offset + PACK_REC_HDR as u64;
        let payload_end = payload_off + blob.len() as u64;
        let next_off = align8(payload_end);
        let pad_len = (next_off - payload_end) as usize;
        let pad = [0u8; 8];
        let file = ws.file.as_mut().unwrap();
        file.seek(SeekFrom::Start(write_offset))?;
        file.write_all(&hdr)?;
        file.write_all(blob)?;
        if pad_len > 0 {
            file.write_all(&pad[..pad_len])?;
        }
        ws.write_offset = next_off;
        ws.dirty = true;
        self.index.insert(
            key,
            PackEntry {
                offset: payload_off,
                len: blob.len() as u64,
                hash16,
            },
        );
        self.pack_appends.fetch_add(1, Relaxed);
        Ok(true)
    }

    fn flush_index(&self) {
        let _ = self.flush_index_with(|file| file.sync_data());
    }

    fn flush_index_with(
        &self,
        mut sync_pack: impl FnMut(&std::fs::File) -> std::io::Result<()>,
    ) -> std::io::Result<bool> {
        use std::io::Write;
        static IDX_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        if self.is_read_only() {
            if let Some(shard) = self.shard_writer.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                let _ = shard.file.sync_data();
            }
            return Ok(false);
        }
        let pack_len = {
            let ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            if !ws.dirty || ws.write_offset <= PACK_MAGIC.len() as u64 {
                return Ok(false);
            }
            // Flush appended `.pack` payload bytes to disk before publishing any
            // `.idx` entry that references them (`57-larp-more-better af6892c`, W11C+-2).
            if let Some(file) = ws.file.as_ref()
                && let Err(err) = sync_pack(file)
            {
                tracing::warn!(
                    error = %err,
                    path = %self.pack_path.display(),
                    "pipeline blobs: syncing blobs.pack before index flush failed; keeping previous index"
                );
                return Err(err);
            }
            ws.write_offset
        };
        let snapshot: Vec<([u8; 16], PackEntry)> = self
            .index
            .snapshot()
            .into_iter()
            .filter(|(_, entry)| entry.offset.checked_add(entry.len).is_some_and(|end| end <= pack_len))
            .collect();
        let body_len = PACK_IDX_HDR + snapshot.len() * PACK_IDX_REC;
        let mut buf = Vec::with_capacity(body_len + PACK_IDX_TRAILER);
        buf.extend_from_slice(PACK_IDX_MAGIC);
        buf.extend_from_slice(&pack_len.to_le_bytes());
        buf.extend_from_slice(&(snapshot.len() as u64).to_le_bytes());
        for (key, entry) in snapshot {
            buf.extend_from_slice(&key);
            buf.extend_from_slice(&entry.offset.to_le_bytes());
            buf.extend_from_slice(&entry.len.to_le_bytes());
            buf.extend_from_slice(&entry.hash16);
        }
        let trailer = blake3::hash(&buf);
        buf.extend_from_slice(&trailer.as_bytes()[..16]);
        let seq = IDX_TMP_SEQ.fetch_add(1, Relaxed);
        let tmp = self.idx_path.with_extension(format!("idx.{}.{seq}.tmp", std::process::id()));
        let write_tmp = || -> std::io::Result<()> {
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&buf)?;
            file.sync_data()?;
            drop(file);
            std::fs::rename(&tmp, &self.idx_path)
        };
        match write_tmp() {
            Ok(()) => {
                let mut ws = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                if ws.write_offset == pack_len {
                    ws.dirty = false;
                }
                Ok(true)
            }
            Err(err) => {
                let _ = std::fs::remove_file(&tmp);
                Err(err)
            }
        }
    }

    fn mark_migrating(&self, key: [u8; 16]) -> bool {
        self.migrating.lock().unwrap_or_else(|e| e.into_inner()).insert(key)
    }

    fn unmark_migrating(&self, key: &[u8; 16]) {
        self.migrating.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
    }
}

impl Store {
    #[cfg_attr(not(test), allow(dead_code))]
    fn new(root: &Path, scope: Scope<'_>) -> Self {
        Self::new_with_pack(root, scope, blobs_pack_enabled())
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn new_with_pack(root: &Path, scope: Scope<'_>, use_pack: bool) -> Self {
        Self::new_with_options(root, scope, use_pack, renderdoc_loaded())
    }

    fn new_with_options(root: &Path, scope: Scope<'_>, use_pack: bool, renderdoc: bool) -> Self {
        let entries = scope_entries_dir(root, &scope, renderdoc);
        let pack = if use_pack {
            entries.as_deref().map(PackVault::open)
        } else {
            None
        };
        Self {
            entries,
            pack,
            lib_vault: OnceLock::new(),
            pending: Arc::default(),
            pending_count: Arc::new(AtomicUsize::new(0)),
            disk_index: OnceLock::new(),
        }
    }

    fn lib_vault(&self) -> Option<&Arc<LibShardVault>> {
        if !pipeline_library_enabled() || renderdoc_loaded() || pix_loaded() {
            return None;
        }
        let entries = self.entries.as_deref()?;
        self.lib_vault
            .get_or_init(|| {
                let host = crate::host::host()?;
                LibShardVault::open(entries, &host.device)
            })
            .as_ref()
    }

    fn scan_buckets(buckets: &[(String, PathBuf)]) -> Vec<[u8; 16]> {
        let mut names = Vec::with_capacity(buckets.len() * 384);
        for (prefix, bucket_path) in buckets {
            let Ok(files) = std::fs::read_dir(bucket_path) else { continue };
            for entry in files.flatten() {
                let Ok(rest) = entry.file_name().into_string() else { continue };
                if rest.ends_with(".tmp") {
                    continue;
                }
                if let Some(key) = parse_hex_pair(prefix, &rest)
                    && entry.metadata().is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
                {
                    names.push(key);
                }
            }
        }
        names
    }

    fn scan_disk(dir: &Path) -> crate::host::FastSet<[u8; 16]> {
        let Ok(top) = std::fs::read_dir(dir) else {
            return crate::host::FastSet::default();
        };
        let mut buckets: Vec<(String, PathBuf)> = Vec::with_capacity(256);
        for bucket in top.flatten() {
            let Ok(prefix) = bucket.file_name().into_string() else { continue };
            if prefix.len() == 2 {
                buckets.push((prefix, bucket.path()));
            }
        }
        if buckets.is_empty() {
            return crate::host::FastSet::default();
        }
        let threads = crate::cpus::usable().min(16).min(buckets.len()).max(1);
        if threads == 1 || buckets.len() < 16 {
            let names = Self::scan_buckets(&buckets);
            let mut set = crate::host::FastSet::with_capacity_and_hasher(names.len(), Default::default());
            set.extend(names);
            return set;
        }
        let chunk_size = buckets.len().div_ceil(threads);
        let parts: Vec<Vec<[u8; 16]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = buckets
                .chunks(chunk_size)
                .map(|chunk| scope.spawn(move || Self::scan_buckets(chunk)))
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let total: usize = parts.iter().map(Vec::len).sum();
        let mut set = crate::host::FastSet::with_capacity_and_hasher(total, Default::default());
        for part in parts {
            set.extend(part);
        }
        set
    }

    fn warm_disk_index(&self) {
        if let Some(dir) = self.entries.as_ref() {
            let idx = self.disk_index.get_or_init(|| RwLock::new(Self::scan_disk(dir)));
            let guard = idx.read().unwrap_or_else(|e| e.into_inner());
            crate::cache_gc::note_indexed_batch(guard.iter());
        }
    }

    fn on_disk(&self, name: &str) -> bool {
        if self.pending_count.load(Acquire) > 0
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name)
        {
            return true;
        }
        let Some(dir) = self.entries.as_ref() else {
            return false;
        };
        let Some(key) = parse_blob_key(name) else {
            return path_of(dir, name).metadata().is_ok_and(|m| m.is_file() && m.len() > HEADER as u64);
        };
        if self.pack.as_ref().is_some_and(|p| p.contains(&key)) {
            return true;
        }
        if self.lib_vault().is_some_and(|v| v.contains(&key)) {
            return true;
        }
        let index = self.disk_index.get_or_init(|| RwLock::new(Self::scan_disk(dir)));
        index.read().unwrap_or_else(|e| e.into_inner()).contains(&key)
    }
}

/// True when the scoped on-disk pipeline blob cache exists and holds entries
/// (guards `LARP_WARM=auto` against a stale `shaders-ready.txt` after cache wipe).
pub(super) fn cache_present() -> bool {
    let Some(s) = store() else { return false };
    if s.pack.as_ref().is_some_and(|p| !p.is_empty()) {
        return true;
    }
    if s.lib_vault().is_some_and(|v| !v.is_empty()) {
        return true;
    }
    let Some(dir) = s.entries.as_ref() else { return false };
    if let Some(index) = s.disk_index.get() {
        return !index.read().unwrap_or_else(|e| e.into_inner()).is_empty();
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return false };
    for bucket in rd.flatten() {
        if bucket.file_name().len() == 2
            && let Ok(mut sub) = std::fs::read_dir(bucket.path())
            && sub.next().is_some()
        {
            return true;
        }
    }
    false
}

/// Starts populating the on-disk blob index asynchronously so the NTFS scan
/// overlaps with startup catalog loading (`make::listed`).
pub(crate) fn prewarm_disk_index() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-blob-index".into()).spawn(|| {
            if let Some(s) = store() {
                s.warm_disk_index();
            }
            if cfg!(not(test)) {
                let _ = maybe_spawn_warm_driver_blobs();
            }
        });
    });
}

fn premap_indices_parallel(
    shard_indices: &[usize],
    max_threads: usize,
    load_one: impl Fn(usize) -> bool + Sync,
) -> usize {
    if shard_indices.is_empty() {
        return 0;
    }
    let workers = max_threads.clamp(1, shard_indices.len());
    if workers == 1 {
        return shard_indices.iter().filter(|&&idx| load_one(idx)).count();
    }
    let next = AtomicUsize::new(0);
    let loaded = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let next = &next;
            let loaded = &loaded;
            let load_one = &load_one;
            scope.spawn(move || loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(&shard_idx) = shard_indices.get(i) else { break };
                if load_one(shard_idx) {
                    loaded.fetch_add(1, Relaxed);
                }
            });
        }
    });
    loaded.load(Relaxed)
}

static SHARDS_PREMAPPED: AtomicU64 = AtomicU64::new(0);
static LOAD_SLOT_CALLS: AtomicU64 = AtomicU64::new(0);
static LOAD_SLOT_NS: AtomicU64 = AtomicU64::new(0);
static HOLD_LOAD_COMPUTE_NS: AtomicU64 = AtomicU64::new(0);
static HOLD_LOAD_COMPUTE_N: AtomicU64 = AtomicU64::new(0);
static HOLD_LOAD_GFX_NS: AtomicU64 = AtomicU64::new(0);
static HOLD_LOAD_GFX_N: AtomicU64 = AtomicU64::new(0);
static HOLD_CREATE_PIPE_NS: AtomicU64 = AtomicU64::new(0);
static HOLD_CREATE_PIPE_N: AtomicU64 = AtomicU64::new(0);
static PREMAP_LOCK: Mutex<()> = Mutex::new(());

#[inline]
fn record_hold_load(kind_idx: usize, elapsed: Duration) {
    if !super::make::holding_input() {
        return;
    }
    let ns = elapsed.as_nanos() as u64;
    if kind_idx == 0 {
        HOLD_LOAD_COMPUTE_NS.fetch_add(ns, Relaxed);
        HOLD_LOAD_COMPUTE_N.fetch_add(1, Relaxed);
    } else {
        HOLD_LOAD_GFX_NS.fetch_add(ns, Relaxed);
        HOLD_LOAD_GFX_N.fetch_add(1, Relaxed);
    }
}

#[inline]
fn record_hold_create(elapsed: Duration) {
    if !super::make::holding_input() {
        return;
    }
    HOLD_CREATE_PIPE_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
    HOLD_CREATE_PIPE_N.fetch_add(1, Relaxed);
}

/// Returns `(load_compute_ms, load_compute_n, load_gfx_ms, load_gfx_n, create_pipe_ms, create_pipe_n)`
/// accumulated while `HOLD` was active.
pub(super) fn hold_pipe_timing_stats() -> (u64, u64, u64, u64, u64, u64) {
    (
        HOLD_LOAD_COMPUTE_NS.load(Relaxed) / 1_000_000,
        HOLD_LOAD_COMPUTE_N.load(Relaxed),
        HOLD_LOAD_GFX_NS.load(Relaxed) / 1_000_000,
        HOLD_LOAD_GFX_N.load(Relaxed),
        HOLD_CREATE_PIPE_NS.load(Relaxed) / 1_000_000,
        HOLD_CREATE_PIPE_N.load(Relaxed),
    )
}

/// Total indexed pipelines across `PackVault` and `LibShardVault` (0 when cold
/// or before the device is published).
pub(super) fn warm_vault_pipeline_count() -> usize {
    let Some(s) = store() else { return 0 };
    let pack = s.pack.as_ref().map_or(0, |p| p.len());
    let lib = s.lib_vault().map_or(0, |v| v.indexed_key_count());
    pack.saturating_add(lib)
}

/// Selects manifest-referenced sealed shards when present, falling back to the
/// largest `PREMAP_EMPTY_MANIFEST_MAX_SHARDS` non-failed sealed shards when the
/// current build's warm manifest is empty (remaining shards lazy-map on hit).
fn select_premap_shard_indices(
    manifest_indices: Vec<usize>,
    all_indices: impl FnOnce() -> Vec<usize>,
) -> Vec<usize> {
    if !manifest_indices.is_empty() {
        manifest_indices
    } else {
        let mut fallback = all_indices();
        fallback.truncate(PREMAP_EMPTY_MANIFEST_MAX_SHARDS);
        fallback
    }
}

/// Minimum free physical RAM left unallocated while speculatively pre-mapping
/// sealed `ID3D12PipelineLibrary1` shards (`2 GiB` floor protects 16-24 GB PCs).
const PREMAP_MIN_FREE_RAM_BYTES: u64 = 2 << 30;
const PREMAP_UNKNOWN_RAM_BUDGET_BYTES: u64 = 512 << 20;

fn premap_byte_budget(available_ram_bytes: Option<u64>) -> u64 {
    match available_ram_bytes {
        Some(avail) => avail.saturating_sub(PREMAP_MIN_FREE_RAM_BYTES) / 2,
        None => PREMAP_UNKNOWN_RAM_BUDGET_BYTES,
    }
}

/// Filters sorted/deduped shard indices to unloaded, non-failed shards whose
/// cumulative mapped size fits within `byte_budget`.
fn filter_premap_shards(
    shard_indices: &[usize],
    slot_info: impl Fn(usize) -> Option<(u64, bool, bool)>,
    byte_budget: u64,
) -> Vec<usize> {
    if byte_budget == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(shard_indices.len());
    let mut used = 0u64;
    for &idx in shard_indices {
        let Some((len, failed, loaded)) = slot_info(idx) else { continue };
        if failed || loaded {
            continue;
        }
        if len > 0 && used.saturating_add(len) > byte_budget {
            continue;
        }
        used = used.saturating_add(len);
        out.push(idx);
    }
    out
}

/// Returns `(shards_premapped, load_slot_calls, load_slot_ms)` for Stage 0 `HOLD` logging.
pub(super) fn premap_and_load_slot_stats() -> (u64, u64, u64) {
    (
        SHARDS_PREMAPPED.load(Relaxed),
        LOAD_SLOT_CALLS.load(Relaxed),
        LOAD_SLOT_NS.load(Relaxed) / 1_000_000,
    )
}

/// Parallel pre-opens and maps manifest-active `ID3D12PipelineLibrary1` shards
/// (`shard_indices_for_keys`). Skips cleanly under RenderDoc or when disabled,
/// respects a free-RAM budget cap so 16-24 GB systems never OOM, and never
/// latches `lib_vault` before the host device is published.
pub(super) fn premap_manifest_shards(active_pipe_keys: &std::collections::HashSet<String>) -> usize {
    if !super::make::warm_replay_opt_enabled()
        || renderdoc_loaded()
        || pix_loaded()
        || !pipeline_library_enabled()
        || active_pipe_keys.is_empty()
        || crate::host::host().is_none()
    {
        return 0;
    }
    let _serial = PREMAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = store() else { return 0 };
    let Some(vault) = s.lib_vault() else { return 0 };
    let manifest_keys = super::manifest::blob_keys_for(active_pipe_keys);
    let manifest_shards = vault.shard_indices_for_keys(&manifest_keys);
    let used_fallback = manifest_shards.is_empty();
    let shard_indices = select_premap_shard_indices(manifest_shards, || vault.all_shard_indices());
    if shard_indices.is_empty() {
        return 0;
    }
    let budget = premap_byte_budget(crate::host::available_physical_ram());
    let filtered = {
        let sealed = vault.sealed.read().unwrap_or_else(|e| e.into_inner());
        filter_premap_shards(
            &shard_indices,
            |idx| {
                sealed.get(idx).map(|slot| {
                    (
                        slot.len as u64,
                        slot.failed.load(Acquire),
                        slot.loaded.read().unwrap_or_else(|e| e.into_inner()).is_some(),
                    )
                })
            },
            budget,
        )
    };
    if filtered.is_empty() {
        tracing::debug!(
            shards = shard_indices.len(),
            budget_mb = budget >> 20,
            fallback = used_fallback,
            "pipeline library: skipped pre-mapping manifest shards (already loaded or tight free RAM)"
        );
        return 0;
    }
    let began = Instant::now();
    let loaded = vault.premap_shards(&filtered);
    SHARDS_PREMAPPED.fetch_add(loaded as u64, Relaxed);
    tracing::debug!(
        requested_shards = shard_indices.len(),
        selected_shards = filtered.len(),
        loaded,
        fallback = used_fallback,
        budget_mb = budget >> 20,
        ms = began.elapsed().as_millis() as u64,
        "pipeline library: parallel pre-mapped manifest-active shards"
    );
    loaded
}

/// Spawns [`premap_manifest_shards`] on a background thread right after
/// `manifest::load()` so shard mapping overlaps with catalog scanning and early
/// worker dispatch.
pub(super) fn spawn_premap_manifest_shards(active_pipe_keys: std::collections::HashSet<String>) {
    if !super::make::warm_replay_opt_enabled()
        || renderdoc_loaded()
        || pix_loaded()
        || !pipeline_library_enabled()
        || active_pipe_keys.is_empty()
        || crate::host::host().is_none()
    {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-shard-premap".into())
        .spawn(move || {
            let _ = premap_manifest_shards(&active_pipe_keys);
        });
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Store> = OnceLock::new();
    let dir = DIR.get()?;
    let native = if crate::host::on_wine() { None } else { Some(WINDOWS_IDENTITY.get()?) };
    Some(STORE.get_or_init(|| {
        let scope = match native {
            Some(identity) => Scope::NativeWindows(*identity),
            None => {
                let pix = crate::pix::capturing();
                let vkd3d = if pix { None } else { vkd3d_host() };
                Scope::Wine { pix, vkd3d }
            }
        };
        let renderdoc = renderdoc_loaded();
        let adopt = !renderdoc && matches!(scope, Scope::NativeWindows(Some(WindowsIdentity { pix: false, .. })));
        let store = Store::new_with_options(dir, scope, blobs_pack_enabled(), renderdoc);
        if let Some(entries) = &store.entries {
            let adopted = adopt && adopt_legacy(dir, entries);
            tracing::debug!(folder = %entries.display(), adopted_legacy_blobs = adopted, "pipeline blobs: scoped entries");
        } else {
            tracing::warn!("pipeline blobs: the native adapter or driver identity is unavailable, blobs are kept in this process");
        }
        store
    }));
    let s = STORE.get()?;
    if cfg!(not(test)) && !OFFLINE.load(Relaxed) && !renderdoc_loaded() {
        crate::cacheprune::spawn_background(
            dir.clone(),
            s.entries.clone(),
            native.is_some(),
            crate::shader_cache::dir(),
            &s.disk_index,
        );
        spawn_legacy_loose_gc(dir.clone(), s, native.is_some());
    }
    Some(s)
}

const LEGACY_GC_STARTUP_DELAY: Duration = Duration::from_secs(15);
/// Minimum combined entries in `PackVault` + `LibShardVault` before unreferenced
/// aged loose files (`>= LEGACY_LOOSE_STALE_AGE`) are swept as legacy blobs.
const LEGACY_LOOSE_VAULT_MIN_KEYS: usize = 500;
/// Superseded loose files (already present in `blobs.pack` or `lib/`) must be
/// at least this old before unlinking so concurrent in-flight writes never race.
const LEGACY_LOOSE_SUPERSEDED_MIN_AGE: Duration = Duration::from_secs(60);
/// Unreferenced loose files when `PackVault`/`LibShardVault` is populated are
/// reclaimed once untouched for >= 48 hours (`touch_if_stale` refreshes live hits).
const LEGACY_LOOSE_STALE_AGE: Duration = Duration::from_secs(48 * 3600);
/// Stale `.tmp` files inside `00..ff` older than 1 hour.
const LEGACY_LOOSE_TMP_AGE: Duration = Duration::from_secs(3600);
/// Abort age-based deletion if any file's mtime is > 5 minutes in the future.
const LEGACY_GC_CLOCK_SKEW: Duration = Duration::from_secs(5 * 60);
/// Hard bound on loose files unlinked per background pass so GC never stalls I/O.
const LEGACY_GC_MAX_FILES_PER_PASS: usize = 4_096;
/// Soft wall-clock budget per background pass.
const LEGACY_GC_MAX_DURATION: Duration = Duration::from_secs(20);
/// Yield/sleep cadence during background unlinking so gameplay frame times stay flat.
const LEGACY_GC_PACE_BATCH: usize = 32;
const LEGACY_GC_PACE_SLEEP: Duration = Duration::from_millis(20);

static LEGACY_GC_STOP: AtomicBool = AtomicBool::new(false);

fn is_lower_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Parses `blobs-windows-v1-<64hex-adapter>-<16hex-driver>-<mode>[-sdk<N>]`
/// including RenderDoc modes (`rdoc`, `pix-rdoc`) that `cacheprune.rs` ignores.
fn parse_windows_scope_dir(name: &str) -> Option<(&str, &str, &str, Option<&str>)> {
    let rest = name.strip_prefix("blobs-windows-v1-")?;
    let (adapter, rest) = rest.split_once('-')?;
    let (driver, tail) = rest.split_once('-')?;
    if !is_lower_hex(adapter, 64) || !is_lower_hex(driver, 16) {
        return None;
    }
    let (mode, sdk) = if let Some((m, digits)) = tail.rsplit_once("-sdk")
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        (m, Some(&tail[m.len() + 1..]))
    } else {
        (tail, None)
    };
    matches!(mode, "plain" | "pix" | "rdoc" | "pix-rdoc").then_some((adapter, driver, mode, sdk))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct LegacyLooseGcStats {
    removed_files: usize,
    removed_superseded: usize,
    removed_stale: usize,
    removed_tmp: usize,
    removed_empty_dirs: usize,
    removed_scope_dirs: usize,
    freed_bytes: u64,
    hit_limit: bool,
    clock_skew_aborted: bool,
}

/// Bounded background pruner for legacy loose per-PSO files under `00..ff` (`V5-A3`):
/// - Unlinks loose blobs already superseded by `PackVault` (`blobs.pack`) or
///   `LibShardVault` (`lib/`) once older than `superseded_min_age`.
/// - When `vault_populated` (`pack + lib >= 500` keys), unlinks unreferenced aged
///   loose blobs (`>= stale_age`) that are neither pending nor referenced by the
///   current build's active warm manifest.
/// - Cleans stale `.tmp` files (`>= tmp_age`) and removes emptied `00..ff` dirs.
/// - Aborts immediately on clock skew (`> 5 min` future mtime), `stop()`, or `max_files`.
#[allow(clippy::too_many_arguments)]
fn prune_legacy_loose_blobs_in(
    entries_dir: &Path,
    now: std::time::SystemTime,
    vault_populated: bool,
    max_files: usize,
    superseded_min_age: Duration,
    stale_age: Duration,
    tmp_age: Duration,
    is_superseded: impl Fn(&[u8; 16]) -> bool,
    is_pending: impl Fn(&[u8; 16]) -> bool,
    is_manifest_active: impl Fn(&[u8; 16]) -> bool,
    stop: impl Fn() -> bool,
    mut on_batch_removed: impl FnMut(&[[u8; 16]]),
    mut on_pace: impl FnMut(),
) -> LegacyLooseGcStats {
    let mut stats = LegacyLooseGcStats::default();
    if max_files == 0 || stop() {
        return stats;
    }
    let Ok(top) = std::fs::read_dir(entries_dir) else {
        return stats;
    };
    let mut buckets: Vec<(String, PathBuf)> = Vec::new();
    for entry in top.flatten() {
        if !entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            continue;
        }
        let Ok(prefix) = entry.file_name().into_string() else {
            continue;
        };
        if is_lower_hex(&prefix, 2) {
            buckets.push((prefix, entry.path()));
        }
    }
    buckets.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    for (prefix, bucket_path) in buckets {
        if stop() {
            break;
        }
        if stats.removed_files >= max_files {
            stats.hit_limit = true;
            break;
        }
        let Ok(files) = std::fs::read_dir(&bucket_path) else {
            continue;
        };
        let mut removed_keys: Vec<[u8; 16]> = Vec::new();
        let mut kept_any = false;
        let mut scanned = 0usize;

        for entry in files.flatten() {
            scanned += 1;
            if scanned.is_multiple_of(32) && stop() {
                kept_any = true;
                break;
            }
            if stats.removed_files >= max_files {
                stats.hit_limit = true;
                kept_any = true;
                break;
            }
            let Ok(meta) = entry.metadata() else {
                kept_any = true;
                continue;
            };
            if !meta.is_file() {
                kept_any = true;
                continue;
            }
            let mtime = meta.modified().unwrap_or(now);
            if mtime.duration_since(now).is_ok_and(|ahead| ahead > LEGACY_GC_CLOCK_SKEW) {
                stats.clock_skew_aborted = true;
                if !removed_keys.is_empty() {
                    on_batch_removed(&removed_keys);
                }
                return stats;
            }
            let age = now.duration_since(mtime).unwrap_or(Duration::ZERO);
            let Ok(fname) = entry.file_name().into_string() else {
                kept_any = true;
                continue;
            };
            if fname.starts_with(".tmp") || fname.ends_with(".tmp") {
                if age >= tmp_age && std::fs::remove_file(entry.path()).is_ok() {
                    stats.removed_files += 1;
                    stats.removed_tmp += 1;
                    stats.freed_bytes = stats.freed_bytes.saturating_add(meta.len());
                    if stats.removed_files.is_multiple_of(LEGACY_GC_PACE_BATCH) {
                        on_pace();
                    }
                } else {
                    kept_any = true;
                }
                continue;
            }
            if !is_lower_hex(&fname, 30) {
                kept_any = true;
                continue;
            }
            let Some(key) = parse_hex_pair(&prefix, &fname) else {
                kept_any = true;
                continue;
            };
            if is_pending(&key) {
                kept_any = true;
                continue;
            }
            let superseded = is_superseded(&key);
            let remove_superseded = superseded && age >= superseded_min_age;
            let remove_stale =
                !superseded && vault_populated && age >= stale_age && !is_manifest_active(&key);
            if remove_superseded || remove_stale {
                if std::fs::remove_file(entry.path()).is_ok() {
                    stats.removed_files += 1;
                    if remove_superseded {
                        stats.removed_superseded += 1;
                    } else {
                        stats.removed_stale += 1;
                    }
                    stats.freed_bytes = stats.freed_bytes.saturating_add(meta.len());
                    removed_keys.push(key);
                    if stats.removed_files.is_multiple_of(LEGACY_GC_PACE_BATCH) {
                        on_pace();
                    }
                } else {
                    kept_any = true;
                }
            } else {
                kept_any = true;
            }
        }

        if !removed_keys.is_empty() {
            on_batch_removed(&removed_keys);
        }
        if !kept_any && !stop() && std::fs::remove_dir(&bucket_path).is_ok() {
            stats.removed_empty_dirs += 1;
        }
    }

    stats
}

fn remove_dir_tree_bounded(
    dir: &Path,
    remaining_files: &mut usize,
    stop: &dyn Fn() -> bool,
    on_pace: &mut dyn FnMut(),
) -> (usize, u64) {
    let mut removed = 0usize;
    let mut freed = 0u64;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut complete = true;
    for entry in rd.flatten() {
        if stop() || *remaining_files == 0 {
            complete = false;
            break;
        }
        let path = entry.path();
        if let Ok(ft) = entry.file_type() {
            if ft.is_dir() {
                let (sub_f, sub_b) = remove_dir_tree_bounded(&path, remaining_files, stop, on_pace);
                removed += sub_f;
                freed = freed.saturating_add(sub_b);
                if path.exists() {
                    complete = false;
                }
            } else if ft.is_file() {
                let len = entry.metadata().map_or(0, |m| m.len());
                if std::fs::remove_file(&path).is_ok() {
                    removed += 1;
                    freed = freed.saturating_add(len);
                    *remaining_files = remaining_files.saturating_sub(1);
                    if removed.is_multiple_of(LEGACY_GC_PACE_BATCH) {
                        on_pace();
                    }
                } else {
                    complete = false;
                }
            }
        }
    }
    if complete && !stop() {
        let _ = std::fs::remove_dir(dir);
    }
    (removed, freed)
}

/// Cleans obsolete Windows scope directories that `cacheprune.rs` skips:
/// - Old-driver `-rdoc` / `-pix-rdoc` dirs for the same adapter (`driver != active_driver`).
/// - Stale `-sdk0` fallback dirs for the same adapter + mode when active SDK is non-zero
///   and the `-sdk0` dir is older than `stale_age`.
fn prune_obsolete_windows_scope_dirs_in(
    pipelines_root: &Path,
    active_dir_name: &str,
    now: std::time::SystemTime,
    stale_age: Duration,
    max_files: usize,
    stop: &dyn Fn() -> bool,
    on_pace: &mut dyn FnMut(),
) -> (usize, usize, u64) {
    let Some((active_adapter, active_driver, active_mode, active_sdk)) =
        parse_windows_scope_dir(active_dir_name)
    else {
        return (0, 0, 0);
    };
    let Ok(entries) = std::fs::read_dir(pipelines_root) else {
        return (0, 0, 0);
    };
    let mut targets: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        if stop() {
            return (0, 0, 0);
        }
        let Ok(meta) = entry.metadata() else { continue };
        if let Ok(mt) = meta.modified()
            && mt.duration_since(now).is_ok_and(|ahead| ahead > LEGACY_GC_CLOCK_SKEW)
        {
            return (0, 0, 0);
        }
        if !meta.is_dir() {
            continue;
        }
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else { continue };
        if name == active_dir_name {
            continue;
        }
        let Some((adapter, driver, mode, sdk)) = parse_windows_scope_dir(name) else {
            continue;
        };
        if adapter != active_adapter {
            continue;
        }
        let stale_rdoc_driver = matches!(mode, "rdoc" | "pix-rdoc") && driver != active_driver;
        let stale_sdk0 = mode == active_mode
            && sdk == Some("sdk0")
            && active_sdk.is_some_and(|s| s != "sdk0")
            && meta
                .modified()
                .ok()
                .and_then(|mt| now.duration_since(mt).ok())
                .is_some_and(|age| age >= stale_age);
        if stale_rdoc_driver || stale_sdk0 {
            targets.push(entry.path());
        }
    }
    let mut remaining = max_files;
    let mut removed_dirs = 0usize;
    let mut removed_files = 0usize;
    let mut freed_bytes = 0u64;
    for path in targets {
        if stop() || remaining == 0 {
            break;
        }
        let (files, bytes) = remove_dir_tree_bounded(&path, &mut remaining, stop, on_pace);
        removed_files += files;
        freed_bytes = freed_bytes.saturating_add(bytes);
        if !path.exists() {
            removed_dirs += 1;
        }
    }
    (removed_dirs, removed_files, freed_bytes)
}

fn spawn_legacy_loose_gc(pipelines_root: PathBuf, store_ref: &'static Store, is_native_windows: bool) {
    static STARTED: OnceLock<()> = OnceLock::new();
    if !cache_prune_enabled() || OFFLINE.load(Relaxed) || renderdoc_loaded() {
        return;
    }
    let Some(entries_dir) = store_ref.entries.clone() else {
        return;
    };
    if STARTED.set(()).is_err() {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-loose-gc".into())
        .spawn(move || {
            let stopping = || crate::pipeline::exiting() || LEGACY_GC_STOP.load(Acquire);
            for _ in 0..(LEGACY_GC_STARTUP_DELAY.as_millis() / 250) {
                if stopping() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            while super::make::bulk_building() {
                if stopping() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            crate::host::bulk_thread("loose-blob-gc");
            struct BackgroundIoGuard(bool);
            impl Drop for BackgroundIoGuard {
                fn drop(&mut self) {
                    if self.0 {
                        // SAFETY: exits background I/O mode on the same thread that entered it.
                        unsafe {
                            use windows::Win32::System::Threading::*;
                            let _ = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_END);
                        }
                    }
                }
            }
            // SAFETY: lowers CPU, memory, and I/O priority (`IoPriorityVeryLow`) on this
            // dedicated background thread so NTFS metadata unlinks never preempt gameplay I/O.
            let _bg_io_guard = unsafe {
                use windows::Win32::System::Threading::*;
                let bg = SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN).is_ok();
                if !bg {
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
                }
                BackgroundIoGuard(bg)
            };
            if stopping() {
                return;
            }
            let started = Instant::now();
            let now = std::time::SystemTime::now();
            let pack = store_ref.pack.clone();
            let vault = if crate::host::host().is_some() {
                store_ref.lib_vault().cloned()
            } else {
                store_ref.lib_vault.get().and_then(|v| v.as_ref()).cloned()
            };
            let vault_keys = pack.as_ref().map_or(0, |p| p.len())
                + vault.as_ref().map_or(0, |v| v.indexed_key_count());
            let vault_populated = vault_keys >= LEGACY_LOOSE_VAULT_MIN_KEYS;

            let mut active_pipe_keys = super::created::used_all();
            active_pipe_keys.extend(super::created::dispatched());
            active_pipe_keys.extend(super::created::quads());
            let manifest_keys: crate::host::FastSet<[u8; 16]> = super::manifest::blob_keys_for(&active_pipe_keys)
                .into_iter()
                .collect();

            let stop = || stopping() || started.elapsed() >= LEGACY_GC_MAX_DURATION;
            let mut stats = prune_legacy_loose_blobs_in(
                &entries_dir,
                now,
                vault_populated,
                LEGACY_GC_MAX_FILES_PER_PASS,
                LEGACY_LOOSE_SUPERSEDED_MIN_AGE,
                LEGACY_LOOSE_STALE_AGE,
                LEGACY_LOOSE_TMP_AGE,
                |k| {
                    pack.as_ref().is_some_and(|p| p.contains(k))
                        || vault.as_ref().is_some_and(|v| v.contains(k))
                },
                |k| {
                    store_ref.pending_count.load(Acquire) > 0
                        && store_ref
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .contains_key(&format_blob_key(k))
                },
                |k| manifest_keys.contains(k),
                stop,
                |removed_keys| {
                    if let Some(index) = store_ref.disk_index.get() {
                        let mut guard = index.write().unwrap_or_else(|e| e.into_inner());
                        for k in removed_keys {
                            guard.remove(k);
                        }
                    }
                    for k in removed_keys {
                        crate::cache_gc::notify_removed(k);
                    }
                },
                || {
                    if !stop() {
                        std::thread::sleep(LEGACY_GC_PACE_SLEEP);
                    }
                },
            );

            if is_native_windows
                && !stop()
                && !stats.clock_skew_aborted
                && let Some(active_name) = entries_dir.file_name().and_then(|n| n.to_str())
            {
                let remaining = LEGACY_GC_MAX_FILES_PER_PASS.saturating_sub(stats.removed_files);
                let mut pace = || {
                    if !stop() {
                        std::thread::sleep(LEGACY_GC_PACE_SLEEP);
                    }
                };
                let (dirs, files, bytes) = prune_obsolete_windows_scope_dirs_in(
                    &pipelines_root,
                    active_name,
                    now,
                    LEGACY_LOOSE_STALE_AGE,
                    remaining,
                    &stop,
                    &mut pace,
                );
                stats.removed_scope_dirs += dirs;
                stats.removed_files += files;
                stats.freed_bytes = stats.freed_bytes.saturating_add(bytes);
            }

            if stats.removed_files > 0 || stats.removed_empty_dirs > 0 || stats.removed_scope_dirs > 0 {
                tracing::info!(
                    removed_files = stats.removed_files,
                    superseded = stats.removed_superseded,
                    legacy_stale = stats.removed_stale,
                    stale_tmp = stats.removed_tmp,
                    empty_buckets = stats.removed_empty_dirs,
                    obsolete_scopes = stats.removed_scope_dirs,
                    freed_mb = format_args!("{:.1}", stats.freed_bytes as f64 / (1024.0 * 1024.0)),
                    hit_limit = stats.hit_limit,
                    "pipeline blobs: reclaimed legacy loose blob files"
                );
            }
        });
}

/// The first native scope opened takes over the unscoped `blobs` folder
/// of earlier builds (renamed, nothing copied), so the update costs no
/// cold start.
fn adopt_legacy(root: &Path, entries: &Path) -> bool {
    let legacy = root.join("blobs");
    !entries.exists() && legacy.is_dir() && std::fs::rename(&legacy, entries).is_ok()
}

/// Under vkd3d-proton, what it takes a cached blob by, as 16 hex digits:
/// a hash of the blob header's version, vendor and device, its build, its
/// shader interface key and the driver's cache UUID
/// (`struct vkd3d_pipeline_blob`, `d3d12_cached_pipeline_state_validate`:
/// a blob that differs in one of them is refused), read from the blob of
/// a pipeline of our own (`crate::indirect::own_pipeline`). `None` on
/// Windows, where a blob's layout is the driver's own, and if that
/// pipeline or its blob is not to be had.
///
/// The entries of each such host are in a folder of their own, so a run
/// of one neither is refused the other's nor writes its own over them:
/// the interface key differs by `VKD3D_CONFIG` (`fault`,
/// `descriptor_qa_checks`) and by the extensions left to vkd3d-proton
/// (`VKD3D_DISABLE_EXTENSIONS`), the UUID by driver version. In one folder,
/// 818 compute pipelines of one run were refused the blobs an earlier run
/// of another interface key had written under their names, and compiled
/// for 5 s each at the load.
/// Builds a byte slice from a raw blob pointer and length: empty when `ptr` is null, `len` is
/// 0, or `len` exceeds `isize::MAX` (more than a Rust slice may hold).
///
/// # Safety
/// When `ptr` is non-null and `0 < len <= isize::MAX as usize`, `ptr` must point to `len`
/// readable, initialized bytes valid for `'a`.
unsafe fn raw_blob_bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 || len > isize::MAX as usize {
        &[]
    } else {
        // SAFETY: caller guarantees `ptr` is valid for `len` initialized bytes.
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// `blob`'s bytes while borrowed: empty when its pointer is null or its size is 0 or exceeds
/// `isize::MAX`. Callers treat empty as no blob (`#3518`).
///
/// # Safety
/// `blob` must be a live `ID3DBlob` whose non-empty buffer stays readable while borrowed.
unsafe fn blob_bytes(blob: &windows::Win32::Graphics::Direct3D::ID3DBlob) -> &[u8] {
    // SAFETY: caller ensures `blob` is live; null/zero/oversize pointers yield `&[]`.
    unsafe { raw_blob_bytes(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) }
}

fn vkd3d_host() -> Option<&'static str> {
    static HOST: OnceLock<Option<String>> = OnceLock::new();
    HOST.get_or_init(|| {
        if !crate::host::on_wine() {
            return None;
        }
        let Some(pso) = crate::indirect::own_pipeline() else {
            tracing::warn!("pipeline blobs: no pipeline of ours to read the host from, the entries are in `blobs`");
            return None;
        };
        // SAFETY: a live pipeline; the header is copied out before the blob is let go.
        let header = unsafe { pso.GetCachedBlob() }.ok().and_then(|blob| {
            // SAFETY: the blob's own bytes, alive until it is released.
            let bytes = unsafe { blob_bytes(&blob) };
            // Version, vendor, device (12 bytes), a checksum of the
            // contents (4), then build, interface key and UUID (32).
            (bytes.len() >= 48).then(|| [&bytes[..12], &bytes[16..48]].concat())
        });
        let Some(header) = header else {
            tracing::warn!("pipeline blobs: no cached blob of our own pipeline to read the host from, the entries are in `blobs`");
            return None;
        };
        // FNV-1a, 64 bits.
        let hash = header.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        let host = format!("{hash:016x}");
        tracing::info!(
            folder = %format!("blobs-{host}"),
            build = %format!("{:x}", word(12)),
            interface_key = %format!("{:x}", word(20)),
            cache_uuid = %header[28..44].iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "pipeline blobs: this host's entries (vkd3d-proton's build, its shader interface key and the driver's cache UUID)"
        );
        Some(host)
    })
    .as_deref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), flushes the warm manifest, and says so.
/// Serialized through a single save mutex (`113-build-z3r0` `6e2f3a6`) so
/// periodic background saves and shutdown flushes never race on the same files.
pub(crate) fn save_created() {
    static SAVING: Mutex<()> = Mutex::new(());
    let _saving = SAVING.lock().unwrap_or_else(|e| e.into_inner());
    super::opening::save_slow();
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
    match super::manifest::flush() {
        Some(Ok(entries)) => tracing::debug!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
    super::make::save_stall_history();
    if let Some(pack) = store().and_then(|s| s.pack.as_ref()) {
        pack.flush_index();
    }
    super::flush_store_flags_cache();
}

/// The option of vkd3d-proton's `VKD3D_CONFIG` that has it keep compiled
/// pipelines in the application's library.
const APP_CACHE: &str = "pipeline_library_app_cache";

/// Called before the host device is made: under Wine (vkd3d-proton), with
/// pipelines kept on disk, asks vkd3d-proton to keep no cache of its own,
/// so that a pipeline's cached blob holds what it is made from.
///
/// vkd3d-proton keeps a shader cache of its own (`vkd3d-proton.cache` in
/// the working folder) and then gives the application a library of names
/// only: it enforces `global_pipeline_cache` (`device_workarounds.c`,
/// "shader_cache is used, global_pipeline_cache is enforced"), with which
/// `CreatePipelineLibrary` stores neither the SPIR-V nor the driver's
/// compiled pipeline (`d3d12_device_CreatePipelineLibrary`). Its own cache
/// on an NVIDIA card holds shader module identifiers only (2,407 entries of
/// 200 bytes in one), which answer only while the driver's cache
/// still has the pipeline; else the DXIL is converted and compiled again.
/// Measured offline under Proton on the RTX 5090 with the driver's cache
/// off, 11 compute pipelines, made by one process and loaded by the next:
/// as before, a library of 1,816 bytes and every load as slow as a compile
/// (1.7-2.6 s for the 300 KB programs); with this option, 4.2 MB and each
/// load 1-23 ms. A pipeline made without a library then has a
/// `VkPipelineCache` of its own, and its cached blob holds that cache's
/// data and the pipeline's SPIR-V (`vkd3d_serialize_pipeline_state`).
/// vkd3d-proton reads `VKD3D_CONFIG` once, when the first
/// device is made, from this process's environment.
fn vkd3d_fault_config(config: &str) -> Option<&str> {
    config
        .split([',', ';'])
        .map(str::trim)
        .find(|opt| matches!(*opt, "fault" | "breadcrumbs" | "breadcrumbs_sync" | "breadcrumbs_trace"))
}

pub(crate) fn prepare_host() {
    if !crate::host::on_wine() {
        return;
    }
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    if let Some(opt) = vkd3d_fault_config(&config) {
        tracing::warn!(
            config,
            opt,
            "vkd3d-proton: with fault or breadcrumbs in VKD3D_CONFIG it gives up on a wait for the card \
             after 5 s and reports the device lost; keep it for a capture run, not for play (#4896)"
        );
    }
    if DIR.get().is_none() {
        return;
    }
    if config.split([',', ';']).any(|o| o.trim() == APP_CACHE) {
        return;
    }
    let config = if config.trim().is_empty() { APP_CACHE.to_owned() } else { format!("{config},{APP_CACHE}") };
    // SAFETY: on Windows the standard library sets the variable under its
    // own lock with SetEnvironmentVariableW, which is safe to call while
    // other threads run; nothing holds a pointer into the environment.
    unsafe { std::env::set_var("VKD3D_CONFIG", &config) };
    tracing::info!(
        config,
        "vkd3d-proton: keeps compiled pipelines in their cached blobs, not in a cache of its own"
    );
}

/// Idle gate for pipeline-blob garbage collection (`01-vodka d6cfdf4`, `W16C-6` / `W17C-3`).
pub(super) fn gc_idle() -> bool {
    super::make::waiting() == 0
        && super::make::making_now() == 0
        && !super::make::bulk_building()
        && COUNTS.queue.load(Acquire) == 0
}

/// Schedules background `THREAD_PRIORITY_IDLE` cache GC (`crate::cache_gc`)
/// wired directly to [`gc_idle`]. Coordinator passes `manifest::decode`,
/// atomic publish, and removal callback.
pub(crate) fn schedule_cache_gc(
    current_manifest: &Path,
    decode: crate::cache_gc::Decode,
    publish: crate::cache_gc::Publish,
    removed: fn(&[u8; 16]),
) {
    crate::cache_gc::schedule(current_manifest, decode, publish, gc_idle, removed);
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
/// `ID3D12PipelineLibrary1::Load*` calls taking `>= SLOW_LIB_LOAD_MS` (AMD cold
/// `D3DSCache` synchronous driver compile returning `Ok`).
pub(crate) static SLOW_LIB_LOADS: AtomicU64 = AtomicU64::new(0);
/// `ID3D12PipelineLibrary1::Load*` driver refusals (excluding `device_lost` /
/// `compiler_fault_caught`).
pub(crate) static LIB_REFUSED: AtomicU64 = AtomicU64::new(0);
const MAX_LIB_REFUSAL_WARNS: u64 = 8;
pub(super) const SLOW_LIB_LOAD_MS: u64 = 25;

#[inline]
fn is_slow_lib_load(elapsed: std::time::Duration) -> bool {
    elapsed >= std::time::Duration::from_millis(SLOW_LIB_LOAD_MS)
}

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        let mut calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = calls.iter().rposition(|c| (c.0, c.3) == (self.0, self.1)) {
            calls.swap_remove(pos);
        }
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    text
}

#[inline]
fn update_part(h: &mut blake3::Hasher, part: &[u8]) {
    h.update(&(part.len() as u64).to_le_bytes());
    h.update(part);
}

/// V3-1.1.6: Hash shader stage bytecodes alone so state permutations of the same
/// shader(s) partition into the same `LibShardVault` bucket for SASS deduplication.
fn stage_bucket(code: &[&[u8]]) -> u8 {
    let mut stage_h: u64 = 0xcbf2_9ce4_8422_2325;
    for c in code {
        stage_h ^= c.len() as u64;
        stage_h = stage_h.wrapping_mul(0x100_0000_01b3);
        let head = &c[..c.len().min(64)];
        for &b in head {
            stage_h ^= u64::from(b);
            stage_h = stage_h.wrapping_mul(0x100_0000_01b3);
        }
        if c.len() > 64 {
            for &b in &c[c.len() - 64..] {
                stage_h ^= u64::from(b);
                stage_h = stage_h.wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    ((stage_h ^ (stage_h >> 32)) as u8) & ((LIB_ACTIVE_BUCKETS as u8) - 1)
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    LAST_STAGE_BUCKET.set(stage_bucket(code));

    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        update_part(&mut h, part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// [`name`] over `[root, places].concat()` without allocating a concatenated buffer
/// (`error_890/mothercore 741cd28`, W11C-4).
pub(crate) fn name_root_places(
    kind: &str,
    root: &[u8],
    places: &[u8],
    code: &[&[u8]],
    state: &str,
) -> String {
    LAST_STAGE_BUCKET.set(stage_bucket(code));
    let mut h = blake3::Hasher::new();
    update_part(&mut h, kind.as_bytes());
    h.update(&((root.len() + places.len()) as u64).to_le_bytes());
    h.update(root);
    h.update(places);
    for part in code.iter().copied().chain([state.as_bytes()]) {
        update_part(&mut h, part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

#[derive(PartialEq, Eq, Hash)]
struct NameKey {
    kind: &'static str,
    keyed: bool,
    root_ptr: usize,
    root_len: usize,
    places: Box<[u8]>,
    code: Box<[(usize, usize)]>,
}

const NAME_PREFIX_CAP: usize = 4096;
static NAME_PREFIXES: OnceLock<RwLock<crate::host::FastMap<NameKey, (blake3::Hasher, u8)>>> = OnceLock::new();

#[inline(always)]
fn name_prefix_enabled() -> bool {
    true
}

fn name_cached_inner(
    kind: &'static str,
    root: &[u8],
    places: &[u8],
    keyed: bool,
    parts: &[(usize, &[u8])],
    state: &str,
) -> String {
    if !name_prefix_enabled() {
        let mut slices = [&[][..]; 4];
        if parts.len() <= slices.len() {
            for (dst, &(_, src)) in slices.iter_mut().zip(parts) {
                *dst = src;
            }
            return name_root_places(kind, root, places, &slices[..parts.len()], state);
        }
        let vec: Vec<&[u8]> = parts.iter().map(|&(_, s)| s).collect();
        return name_root_places(kind, root, places, &vec, state);
    }
    let (root_ptr, root_len) = if root.is_empty() {
        (0, 0)
    } else {
        (root.as_ptr() as usize, root.len())
    };
    let key = NameKey {
        kind,
        keyed,
        root_ptr,
        root_len,
        places: places.to_vec().into_boxed_slice(),
        code: parts
            .iter()
            .map(|&(id, part)| if part.is_empty() { (0, 0) } else { (id, part.len()) })
            .collect(),
    };
    let map = NAME_PREFIXES.get_or_init(|| RwLock::new(crate::host::FastMap::default()));
    let cached = map.read().unwrap_or_else(|e| e.into_inner()).get(&key).cloned();
    let (mut h, bucket) = match cached {
        Some(hit) => hit,
        None => {
            let mut slices = [&[][..]; 4];
            let bucket = if parts.len() <= slices.len() {
                for (dst, &(_, src)) in slices.iter_mut().zip(parts) {
                    *dst = src;
                }
                stage_bucket(&slices[..parts.len()])
            } else {
                let vec: Vec<&[u8]> = parts.iter().map(|&(_, s)| s).collect();
                stage_bucket(&vec)
            };
            let mut h = blake3::Hasher::new();
            update_part(&mut h, kind.as_bytes());
            h.update(&((root.len() + places.len()) as u64).to_le_bytes());
            h.update(root);
            h.update(places);
            for &(_, part) in parts {
                update_part(&mut h, part);
            }
            let mut cache = map.write().unwrap_or_else(|e| e.into_inner());
            if cache.len() >= NAME_PREFIX_CAP {
                cache.clear();
            }
            cache.insert(key, (h.clone(), bucket));
            (h, bucket)
        }
    };
    LAST_STAGE_BUCKET.set(bucket);
    update_part(&mut h, state.as_bytes());
    h.finalize().to_hex()[..32].to_owned()
}

/// [`name_root_places`] caching the BLAKE3 hasher state and `LibShardVault` stage
/// bucket before `state`. Callers must only pass process-lifetime immutable slices
/// (cached root signatures and pinned `Code::Borrowed` DXIL).
pub(crate) fn name_cached(
    kind: &'static str,
    root: &[u8],
    places: &[u8],
    code: &[&[u8]],
    state: &str,
) -> String {
    let mut parts = [(0usize, &[][..]); 4];
    if code.len() <= parts.len() {
        for (dst, &src) in parts.iter_mut().zip(code) {
            *dst = (src.as_ptr() as usize, src);
        }
        return name_cached_inner(kind, root, places, false, &parts[..code.len()], state);
    }
    let vec: Vec<(usize, &[u8])> = code.iter().map(|&s| (s.as_ptr() as usize, s)).collect();
    name_cached_inner(kind, root, places, false, &vec, state)
}

/// Like [`name_cached`], keyed by stable caller-supplied process-lifetime IDs
/// (e.g. `&Translated as *const _ as usize`) for spillable `Code::Shared` DXIL
/// whose backing `Arc<[u8]>` may be evicted and reloaded at a different address.
pub(crate) fn name_cached_keyed(
    kind: &'static str,
    root: &[u8],
    places: &[u8],
    parts: &[(usize, &[u8])],
    state: &str,
) -> String {
    name_cached_inner(kind, root, places, true, parts, state)
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

#[derive(Clone, Copy)]
struct CacheOnly {
    remaining: usize,
    idle: fn() -> bool,
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// Idle hydration mode ([`cached_only`], `57-larp-more-better af6892c`, W11C+-3):
    /// loads persisted blobs only within `remaining` bytes while `idle()` stays true.
    static CACHE_ONLY: std::cell::Cell<Option<CacheOnly>> = const { std::cell::Cell::new(None) };
    /// The blob name of the pipeline [`pipeline`] (or the `SHADOWS` cache)
    /// last saw on this thread ([`take_last_name`]), for `super::manifest`.
    static LAST_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// Per-worker driver-accept result (`102-radeonturbo 399845c`, `W15E-1`).
    static LAST_LOADED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[allow(dead_code)]
pub(super) fn last_loaded() -> bool {
    LAST_LOADED.get()
}

/// Records the blob name for this thread's last pipeline creation or shadow
/// cache hit (`super::host::HostPipeline::new`), for `super::manifest`.
pub(crate) fn note_last_name(name: &str) {
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
}

/// Takes the blob name of the pipeline last described on this thread
/// (returns `None` until another pipeline is described).
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|last| last.borrow_mut().take())
}

/// The scoped directory where this run's pipeline blobs are stored on disk.
pub(super) fn entries_dir() -> Option<&'static Path> {
    store()?.entries.as_deref()
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    LAST_LOADED.set(false);
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Runs `make` loading persisted blobs only (no cold compile, no shader
/// translation, no cache writes or migrations), bounded by `*limit` bytes and
/// aborted early whenever `idle()` returns `false`.
pub(super) fn cached_only<T>(limit: &mut usize, idle: fn() -> bool, make: impl FnOnce() -> T) -> T {
    struct Reset<'a> {
        limit: &'a mut usize,
        prev: Option<CacheOnly>,
        prev_warming: (bool, bool),
    }
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            if let Some(cur) = CACHE_ONLY.replace(self.prev) {
                *self.limit = cur.remaining;
            }
            WARMING.set(self.prev_warming);
        }
    }
    let prev = CACHE_ONLY.replace(Some(CacheOnly { remaining: *limit, idle }));
    let prev_warming = WARMING.replace((false, false));
    let _reset = Reset { limit, prev, prev_warming };
    make()
}

/// Whether the current thread is inside [`cached_only`] idle hydration.
pub(super) fn is_cached_only() -> bool {
    CACHE_ONLY.get().is_some()
}

fn defer_cached<T>() -> windows::core::Result<T> {
    WARMING.set((false, true));
    Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT))
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Count of graphics/mesh root-signature creations skipped during warm passes
/// because a cached PSO blob was already present (`38-neon-tequila 24042d6`).
pub(super) static WARMING_ROOT_SIG_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when a speculative non-compute warm pass can skip creating
/// the D3D12 root signature (and PSO) because `name` already exists in
/// `LibShardVault` or `PackVault`/disk (`38-neon-tequila 24042d6`).
/// Marks `WARMING` as passed without double-incrementing `PASSED_OVER`
/// (`make.rs` increments `PASSED_OVER` when `unless_on_disk` returns `passed=true`).
pub(super) fn warming_pass_over(name: &str, kind: &str) -> bool {
    if !WARMING.get().0 || kind == "compute" {
        return false;
    }
    let Some(s) = store() else {
        return false;
    };
    let in_lib = parse_blob_key(name)
        .and_then(|k| s.lib_vault.get().and_then(|v| v.as_ref()).map(|v| v.contains(&k)))
        .unwrap_or(false);
    if in_lib || s.on_disk(name) {
        WARMING.set((true, true));
        WARMING_ROOT_SIG_SKIPPED.fetch_add(1, Relaxed);
        return true;
    }
    false
}

/// Whether the current thread is warming graphics/mesh pipelines only for
/// their disk blob (`unless_on_disk(true, ...)`).
pub(crate) fn is_warming() -> bool {
    WARMING.get().0
}

/// Whether `name` already has a cached blob in flight or on disk.
pub(crate) fn has_blob_on_disk(name: &str) -> bool {
    store().is_some_and(|s| s.on_disk(name))
}

/// Returns the `LibShardVault` sealed shard ID containing `name` (if indexed),
/// allowing warm startup queues to group consecutive PSO loads by shard (`A3`).
pub(crate) fn shard_id_for_blob(name: &str) -> Option<u32> {
    let key = parse_blob_key(name)?;
    store()?
        .lib_vault
        .get()
        .and_then(|v| v.as_ref())
        .and_then(|v| v.shard_of(&key))
}

/// Zero-copy blob storage returned by [`read`]: either an in-flight writer
/// `Arc<[u8]>` or the raw file bytes read from disk (avoiding a redundant
/// `Arc::from(&bytes[HEADER..])` full-blob copy on every cached PSO load).
enum BlobData {
    Pending(Arc<[u8]>),
    File(Vec<u8>),
    Mapped { map: Arc<PackMapping>, offset: usize, len: usize },
    Raw(Vec<u8>),
}

impl BlobData {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pending(b) => b,
            Self::File(v) => &v[HEADER..],
            Self::Mapped { map, offset, len } => &map.as_slice()[*offset..*offset + *len],
            Self::Raw(v) => v,
        }
    }
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(BlobData),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
    /// Windows denied this read (sharing/lock/access). Leave the existing blob intact
    /// during uncached creation (`W14A-15`, `67-moist-larp 076e279b`).
    Locked,
}

fn blocked_read(error: &std::io::Error) -> bool {
    use windows::Win32::Foundation::{
        ERROR_ACCESS_DENIED, ERROR_LOCK_VIOLATION, ERROR_SHARING_VIOLATION,
    };
    error.raw_os_error().is_some_and(|code| {
        [ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, ERROR_ACCESS_DENIED]
            .iter()
            .any(|e| e.0 == code as u32)
    })
}

/// Reads a persisted blob for idle hydration without inspecting `pending`,
/// triggering `PackMigrate`, or touching loose-file timestamps, and checks
/// `max_payload` before reading/allocating the payload.
fn read_for_hydration(store: &Store, name: &str, max_payload: usize) -> Option<BlobData> {
    if max_payload == 0 {
        return None;
    }
    if store.pending_count.load(Acquire) > 0
        && store.pending.try_lock().is_ok_and(|p| p.contains_key(name))
    {
        return None;
    }
    let dir = store.entries.as_ref()?;
    if let Some(pack) = &store.pack
        && let Some(key) = parse_blob_key(name)
    {
        if let Some(blob) = pack.read_bounded(&key, max_payload) {
            return Some(blob);
        }
        if pack.contains(&key) {
            return None;
        }
    }
    let path = path_of(dir, name);
    let meta = std::fs::metadata(&path).ok()?;
    let file_len = meta.len();
    if !meta.is_file() || file_len <= HEADER as u64 || file_len - HEADER as u64 > max_payload as u64 {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    let payload_len = bytes.len().checked_sub(HEADER)?;
    if payload_len == 0
        || payload_len > max_payload
        || &bytes[..8] != TAG
        || u64::from_le_bytes(bytes[8..16].try_into().ok()?) != payload_len as u64
        || bytes[16..HEADER] != blake3::hash(&bytes[HEADER..]).as_bytes()[..16]
    {
        return None;
    }
    if let Some(pack) = &store.pack {
        pack.packvault_loose_fallbacks.fetch_add(1, Relaxed);
    }
    Some(BlobData::File(bytes))
}

/// The entry named `name`: still in the writer's queue, in the mmap `blobs.pack`
/// vault, or in a legacy loose file on disk.
fn read(store: &Store, name: &str) -> Found {
    if store.pending_count.load(Acquire) > 0
        && let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name)
    {
        return Found::Blob(BlobData::Pending(blob.clone()));
    }
    let Some(dir) = &store.entries else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let began = Instant::now();
    if let Some(pack) = &store.pack
        && let Some(key) = parse_blob_key(name)
    {
        match pack.read(&key) {
            found @ (Found::Blob(_) | Found::Damaged | Found::Locked) => {
                COUNTS.read.add(began.elapsed());
                return found;
            }
            Found::Absent => {}
        }
    }
    let path = path_of(dir, name);
    let bytes = std::fs::read(&path);
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(e) if blocked_read(&e) => Found::Locked,
        Err(_) => Found::Damaged,
        Ok(bytes) => {
            let whole = bytes.len() > HEADER
                && &bytes[..8] == TAG
                && u64::from_le_bytes(bytes[8..16].try_into().unwrap_or_default()) == (bytes.len() - HEADER) as u64
                && bytes[16..HEADER] == blake3::hash(&bytes[HEADER..]).as_bytes()[..16];
            if whole {
                // Transparently compact accessed loose blobs into `blobs.pack`
                // on the background writer thread so subsequent runs read via
                // zero-copy mmap with zero NTFS opens or cache invalidation.
                if let Some(pack) = &store.pack {
                    pack.packvault_loose_fallbacks.fetch_add(1, Relaxed);
                    if !pack.is_read_only()
                        && let Some(key) = parse_blob_key(name)
                        && pack.mark_migrating(key)
                    {
                        let copy: Arc<[u8]> = Arc::from(&bytes[HEADER..]);
                        if !send(Job::PackMigrate { pack: Arc::clone(pack), key, blob: copy }) {
                            pack.unmark_migrating(&key);
                        }
                    } else {
                        crate::cacheprune::touch_if_stale(&path);
                    }
                } else {
                    crate::cacheprune::touch_if_stale(&path);
                }
                Found::Blob(BlobData::File(bytes))
            } else {
                Found::Damaged
            }
        }
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    locked: AtomicU64,
    /// Entries written, and their bytes (header included); entries already
    /// published by another process (`Placed::There`); writes that failed;
    /// `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    there: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    write: Timed,
    get_blob: Timed,
    read: Timed,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

static COUNTS: Counts = Counts {
    absent: AtomicU64::new(0),
    damaged: AtomicU64::new(0),
    locked: AtomicU64::new(0),
    written: AtomicU64::new(0),
    written_bytes: AtomicU64::new(0),
    there: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    blob_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
    queue_peak: AtomicU64::new(0),
    write: Timed::new(),
    get_blob: Timed::new(),
    read: Timed::new(),
    with_blob: [const { Timed::new() }; 3],
    without: [const { Timed::new() }; 3],
    blob_bytes: [const { AtomicU64::new(0) }; 3],
};

/// Startup totals for an opt-in compile benchmark or offline `larp precompile`.
pub(crate) fn report_warmup() {
    tracing::info!(
        cold_compute = %COUNTS.without[0].text(),
        cold_graphics = %COUNTS.without[1].text(),
        cold_mesh = %COUNTS.without[2].text(),
        cached_compute = %COUNTS.with_blob[0].text(),
        cached_graphics = %COUNTS.with_blob[1].text(),
        cached_mesh = %COUNTS.with_blob[2].text(),
        read_blobs = %COUNTS.read.text(),
        extract_blobs = %COUNTS.get_blob.text(),
        write_blobs = %COUNTS.write.text(),
        queued_writes = COUNTS.queue.load(Relaxed),
        "pipeline warmup: calls and summed milliseconds by stage"
    );
}

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
#[derive(Default)]
struct CompilerFault {
    instruction: usize,
    module_base: usize,
    read_address: usize,
}

unsafe extern "C" {
    fn larp_guard_compute(
        device: *mut std::ffi::c_void,
        desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
        fault: *mut CompilerFault,
    ) -> windows::core::HRESULT;
    fn larp_guard_graphics(
        device: *mut std::ffi::c_void,
        desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
        fault: *mut CompilerFault,
    ) -> windows::core::HRESULT;
    fn larp_guard_stream(
        device: *mut std::ffi::c_void,
        desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
        fault: *mut CompilerFault,
    ) -> windows::core::HRESULT;
}

/// Whether the host's `Create*PipelineState` runs under our direct-C SEH guard
/// (`LARP_COMPILER_GUARD`: default ON on native Windows AMD and Intel Arc GPUs,
/// never unwinding across Rust frames, `01-vodka ad61e45` / `05-larp-dilih`).
fn compiler_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if crate::host::on_wine() {
            return false;
        }
        match std::env::var("LARP_COMPILER_GUARD").ok().as_deref().map(str::trim) {
            Some("1" | "on" | "true") => true,
            Some("0" | "off" | "false") => false,
            _ => crate::host::host().is_some_and(|h| h.is_amd() || h.is_intel()),
        }
    })
}

/// The module and offset of `address` (`amdxc64.dll+0x861b9f`).
fn module_offset(address: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: a query of the module holding `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return format!("{address:#x}");
    }
    let mut path = [0u16; 260];
    // SAFETY: a loaded module and the buffer's length.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    format!(
        "{}+{:#x}",
        path.rsplit('\\').next().unwrap_or(&path),
        address.saturating_sub(module as usize)
    )
}

thread_local! {
    /// Set by [`finish_guarded`] when the direct-C SEH compiler guard caught an
    /// access violation inside a vendor shader compiler DLL (`amdxc64.dll` etc.).
    /// After a SEH unwind out of a vendor compiler, the driver's thread-local or
    /// internal compiler lock may be left held, so callers MUST NOT immediately
    /// retry `Create*PipelineState` on the same thread (prevents RDNA2 `amdxc64`
    /// deadlock on `"linked mesh pipeline refused, retrying original stages"`).
    static COMPILER_FAULT_CAUGHT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Returns whether the most recent guarded `Create*PipelineState` call on this
/// thread caught a vendor shader compiler SEH fault (`LARP_COMPILER_GUARD`).
#[inline]
pub(super) fn compiler_fault_caught() -> bool {
    COMPILER_FAULT_CAUGHT.with(|c| c.get())
}

unsafe fn finish_guarded(
    hr: windows::core::HRESULT,
    out: *mut std::ffi::c_void,
    fault: &CompilerFault,
    mode: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    let faulted = fault.module_base != 0;
    COMPILER_FAULT_CAUGHT.with(|c| c.set(faulted));
    if faulted {
        tracing::error!(
            mode,
            shaders = %label_now(),
            at = %module_offset(fault.instruction),
            read = %format_args!("{:#x}", fault.read_address),
            "host pipeline: driver shader compiler fault caught by LARP_COMPILER_GUARD (0xc0000005)"
        );
    }
    hr.ok()?;
    // SAFETY: successful COM creation returned a live ID3D12PipelineState.
    unsafe { <ID3D12PipelineState as windows::core::Type<ID3D12PipelineState>>::from_abi(out) }
}

/// Direct C-SEH-guarded `CreateComputePipelineState` (zero Rust frames inside `__try`).
pub(crate) unsafe fn create_compute_pso(
    device: &ID3D12Device,
    desc: &D3D12_COMPUTE_PIPELINE_STATE_DESC,
    mode: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    COMPILER_FAULT_CAUGHT.with(|c| c.set(false));
    if !compiler_guard() {
        // SAFETY: caller upholds D3D12 preconditions.
        return unsafe { device.CreateComputePipelineState(desc) };
    }
    use windows::core::Interface;
    let mut fault = CompilerFault::default();
    let mut out = std::ptr::null_mut();
    // SAFETY: C shim invokes ID3D12Device_CreateComputePipelineState directly inside __try.
    let hr = unsafe { larp_guard_compute(device.as_raw(), desc, &ID3D12PipelineState::IID, &mut out, &mut fault) };
    unsafe { finish_guarded(hr, out, &fault, mode) }
}

/// Direct C-SEH-guarded `CreateGraphicsPipelineState` (zero Rust frames inside `__try`).
pub(crate) unsafe fn create_graphics_pso(
    device: &ID3D12Device,
    desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    mode: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    COMPILER_FAULT_CAUGHT.with(|c| c.set(false));
    if !compiler_guard() {
        // SAFETY: caller upholds D3D12 preconditions.
        return unsafe { device.CreateGraphicsPipelineState(desc) };
    }
    use windows::core::Interface;
    let mut fault = CompilerFault::default();
    let mut out = std::ptr::null_mut();
    // SAFETY: C shim invokes ID3D12Device_CreateGraphicsPipelineState directly inside __try.
    let hr = unsafe { larp_guard_graphics(device.as_raw(), desc, &ID3D12PipelineState::IID, &mut out, &mut fault) };
    unsafe { finish_guarded(hr, out, &fault, mode) }
}

/// Direct C-SEH-guarded `ID3D12Device2::CreatePipelineState` (zero Rust frames inside `__try`).
pub(crate) unsafe fn create_stream_pso(
    device: &ID3D12Device2,
    desc: &D3D12_PIPELINE_STATE_STREAM_DESC,
    mode: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    COMPILER_FAULT_CAUGHT.with(|c| c.set(false));
    if !compiler_guard() {
        // SAFETY: caller upholds D3D12 preconditions.
        return unsafe { device.CreatePipelineState(desc) };
    }
    use windows::core::Interface;
    let mut fault = CompilerFault::default();
    let mut out = std::ptr::null_mut();
    // SAFETY: C shim invokes ID3D12Device2_CreatePipelineState directly inside __try.
    let hr = unsafe { larp_guard_stream(device.as_raw(), desc, &ID3D12PipelineState::IID, &mut out, &mut fault) };
    unsafe { finish_guarded(hr, out, &fault, mode) }
}

/// Errors that make further creation attempts on the same device futile (`#4682`).
pub(super) fn device_lost(code: HRESULT) -> bool {
    matches!(
        code,
        DXGI_ERROR_DEVICE_HUNG
            | DXGI_ERROR_DEVICE_REMOVED
            | DXGI_ERROR_DEVICE_RESET
            | DXGI_ERROR_DRIVER_INTERNAL_ERROR
    )
}

/// The error of a failed creation, `error`, or the device's removal reason
/// (`removed_reason`) when that says so (`26-mandy 8737d35d2`).
///
/// `DXGI_ERROR_DEVICE_REMOVED` is taken as it is, the device not asked. A
/// hung, reset, or driver-internal-error code returned by creation says the
/// device is gone ONLY if `removed_reason` does not answer `S_OK`; with a
/// living device it is downgraded to an ordinary refusal (`E_FAIL`), so cold
/// compilation without the blob and the no-GS fallback are still tried.
pub(super) fn creation_failure(
    error: Error,
    removed_reason: impl FnOnce() -> windows::core::Result<()>,
) -> Error {
    let code = error.code();
    if code == DXGI_ERROR_DEVICE_REMOVED {
        return error;
    }
    match removed_reason() {
        Ok(()) if device_lost(code) => {
            tracing::debug!(
                creation_error = %error,
                "pipeline creation: a device-lost code with the device still alive, taken as a refusal"
            );
            Error::new(
                windows::Win32::Foundation::E_FAIL,
                format!("{error} ({:#010x}), device still alive: refused", code.0 as u32),
            )
        }
        Ok(()) => error,
        Err(reason) if device_lost(reason.code()) => reason,
        Err(reason) => {
            tracing::debug!(
                creation_error = %error,
                removal_reason = %reason,
                "pipeline creation: unrecognized GetDeviceRemovedReason result, keeping creation error"
            );
            error
        }
    }
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses the blob) by `create(None)`,
/// its blob then queued for the writer. `cache` must be false when the
/// pipeline's static sampler slots are not stable across runs.
#[allow(dead_code)]
pub(crate) fn pipeline(
    device: &ID3D12Device,
    name: &str,
    kind: &str,
    cache: bool,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(
        cache.then(store).flatten(),
        name,
        kind,
        |blob| {
            // SAFETY: reads the status of the device that just rejected creation.
            create(blob).map_err(|error| creation_failure(error, || unsafe { device.GetDeviceRemovedReason() }))
        },
        cached_blob,
    )
}

/// Wave E.2 (Wall V2-24): sharded mmap `ID3D12PipelineLibrary1`-accelerated
/// pipeline creation. Fast path loads directly from the matching sealed shard
/// (`LoadComputePipeline` / `LoadGraphicsPipeline` / `LoadPipeline`), unlocking
/// driver-level SASS stage deduplication; misses fall back cleanly to `blobs.pack`
/// / cold compile and transparently store into the active mutable shard for
/// asynchronous sealing.
pub(crate) fn pipeline_with_lib(
    device: &ID3D12Device,
    name: &str,
    kind: &str,
    cache: bool,
    load_lib: impl Fn(&ID3D12PipelineLibrary1, windows::core::PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let wrapped_create = |blob: Option<&[u8]>| {
        // SAFETY: reads the status of the device that just rejected creation.
        create(blob).map_err(|error| creation_failure(error, || unsafe { device.GetDeviceRemovedReason() }))
    };
    let store = cache.then(store).flatten();
    if let Some(pass) = CACHE_ONLY.get() {
        note_last_name(name);
        if !(pass.idle)() {
            return defer_cached();
        }
        if let Some(s) = store
            && let Some(key) = parse_blob_key(name)
            && let Some(Some(vault)) = s.lib_vault.get()
        {
            let kind_idx = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
            let created = Instant::now();
            let loaded_pso = {
                let _call = call("hydrate", name);
                vault.try_load_if_loaded(&key, name, &load_lib)
            };
            if let Some(pso) = loaded_pso {
                COUNTS.with_blob[kind_idx].add(created.elapsed());
                LOADED.fetch_add(1, Relaxed);
                LAST_LOADED.set(true);
                return Ok(pso);
            }
        }
        return pipeline_in_mode(store, name, kind, &wrapped_create, cached_blob, false);
    }
    if let Some(s) = store
        && let Some(dir) = s.entries.as_deref()
        && let Some(h) = crate::host::host()
    {
        super::samplers::verify_probes_once(&h.device, dir);
    }
    if super::samplers::drifted() {
        return create(None);
    }
    if let Some(s) = store
        && let Some(key) = parse_blob_key(name)
        && let Some(vault) = s.lib_vault()
    {
        // V3-1.1.6: Warmup / offline `precompile` now participate in `LibShardVault`
        // (no `!WARMING.get().0` bypass), always call `note_last_name(name)` + Tracy
        // `call("load", name)` on hits, and avoid double-writing `blobs.pack` when
        // stored cleanly in a stage-partitioned shard!
        note_last_name(name);
        if WARMING.get().0 && (vault.contains(&key) || s.on_disk(name)) {
            WARMING.set((true, true));
            return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
        }
        let kind_idx = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
        let created = Instant::now();
        let loaded_pso = {
            let _call = call("load", name);
            vault.try_load(&key, name, &load_lib)
        };
        if let Some(pso) = loaded_pso {
            let elapsed = created.elapsed();
            COUNTS.with_blob[kind_idx].add(elapsed);
            record_hold_load(kind_idx, elapsed);
            LOADED.fetch_add(1, Relaxed);
            LAST_LOADED.set(true);
            return Ok(pso);
        }
        let bucket = current_stage_bucket();
        let pso = pipeline_in_mode(Some(s), name, kind, &wrapped_create, cached_blob, false)?;
        if !vault.store_pso(key, name, &pso, bucket)
            && let Ok(blob) = cached_blob(&pso)
            && !blob.is_empty()
        {
            keep(s, name, blob, true);
        }
        return Ok(pso);
    }
    pipeline_in(store, name, kind, wrapped_create, cached_blob)
}

/// Once, on the first cached graphics/mesh pipeline loaded from its blob during
/// startup warmup on native Windows NVIDIA, compiles the same pipeline once
/// without its blob and discards it so NVIDIA's driver maps `%LOCALAPPDATA%\NVIDIA\DXCache`
/// at the menu instead of stalling 2+ s on the first cold draw mid-gameplay
/// (`gimzzy-larp-src` `LARP_DRIVER_CACHE_OPEN=0` to disable).
fn open_driver_cache<T>(create: &impl Fn(Option<&[u8]>) -> windows::core::Result<T>) {
    if OFFLINE.load(Relaxed)
        || !super::make::bulk_building()
        || crate::host::on_wine()
        || !crate::host::host().is_some_and(|h| h.adapter_vendor() == Some(0x10DE))
    {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var("LARP_DRIVER_CACHE_OPEN").as_deref() == Ok("0")
            || std::env::var("LARP_DRIVER_CACHE_AT_MENU").as_deref() == Ok("0")
        {
            return;
        }
        let began = Instant::now();
        let made = {
            let _legacy_cold = acquire_legacy_cold_gate();
            create(None).is_ok()
        };
        tracing::info!(
            made,
            ms = began.elapsed().as_millis() as u64,
            "pipeline blobs: one pipeline compiled without its blob at the start, for the driver to open its disk cache \
             before play (LARP_DRIVER_CACHE_OPEN)"
        );
    });
}

fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    pipeline_in_mode(store, name, kind, create, cached_blob, true)
}

fn pipeline_in_mode<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
    write_pack: bool,
) -> windows::core::Result<T> {
    note_last_name(name);
    if WARMING.get().0 && store.is_some_and(|store| store.on_disk(name)) {
        WARMING.set((true, true));
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    let began = Instant::now();
    if let Some(mut pass) = CACHE_ONLY.get() {
        let left = pass.remaining.min(16 << 20);
        if left == 0 || !(pass.idle)() {
            return defer_cached();
        }
        let Some(blob) = store.and_then(|s| read_for_hydration(s, name, left)) else {
            return defer_cached();
        };
        let slice = blob.as_slice();
        if !(pass.idle)() {
            return defer_cached();
        }
        pass.remaining = pass.remaining.saturating_sub(slice.len());
        CACHE_ONLY.set(Some(pass));
        let started = Instant::now();
        let made = {
            let _call = call("hydrate", name);
            create(Some(slice))
        };
        if made.is_ok() {
            COUNTS.with_blob[kind].add(started.elapsed());
            COUNTS.blob_bytes[kind].fetch_add(slice.len() as u64, Relaxed);
            LOADED.fetch_add(1, Relaxed);
            LAST_LOADED.set(true);
            return made;
        }
        return defer_cached();
    }
    let mut persist = store;
    let (found, replace) = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            let slice = blob.as_slice();
            if cfg!(not(test)) && KINDS[kind] != "compute" {
                open_driver_cache(&create);
            }
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                create(Some(slice))
            };
            match made {
                Ok(pso) => {
                    let elapsed = created.elapsed();
                    COUNTS.with_blob[kind].add(elapsed);
                    record_hold_load(kind, elapsed);
                    COUNTS.blob_bytes[kind].fetch_add(slice.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    LAST_LOADED.set(true);
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) if device_lost(e.code()) || compiler_fault_caught() => return Err(e),
                Err(e) => {
                    {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        *refused.entry(e.code().0).or_default() += 1;
                    }
                    static WARNED_BLOB_REFUSAL: AtomicBool = AtomicBool::new(false);
                    if !WARNED_BLOB_REFUSAL.swap(true, Relaxed) {
                        tracing::warn!(
                            name,
                            hresult = %format_args!("{:#010x}", e.code().0 as u32),
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver, adapter or vkd3d-proton \
                             build, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Locked => {
            // A temporary Windows lock can clear before the writer runs: keep the
            // existing blob intact and compile uncached without scheduling a replace.
            COUNTS.locked.fetch_add(1, Relaxed);
            persist = None;
            ("its blob locked".to_owned(), false)
        }
        Found::Damaged => {
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _igc = acquire_igc_gate();
        let _legacy_cold = acquire_legacy_cold_gate();
        let _call = call("make", name);
        create(None)?
    };
    let elapsed = created.elapsed();
    COUNTS.without[kind].add(elapsed);
    record_hold_create(elapsed);
    MADE.fetch_add(1, Relaxed);
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    let Some(store) = persist.filter(|_| write_pack) else { return Ok(pso) };
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    let blob = cached_blob(&pso);
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => keep(store, name, blob, replace),
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    // SAFETY: the blob's own bytes, alive until it is released.
    Ok(Arc::from(unsafe { blob_bytes(&blob) }))
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry {
        dir: PathBuf,
        pack: Option<Arc<PackVault>>,
        pending: Arc<Pending>,
        pending_count: Arc<AtomicUsize>,
        name: String,
        blob: Arc<[u8]>,
        replace: bool,
    },
    /// Background loose-to-pack compaction (zero-backpressure upgrade).
    PackMigrate {
        pack: Arc<PackVault>,
        key: [u8; 16],
        blob: Arc<[u8]>,
    },
    /// Wave E.2: serialize and atomically seal an `ID3D12PipelineLibrary1` shard
    /// onto disk, then reopen read-only via zero-copy mmap.
    SealLibShard {
        vault: Arc<LibShardVault>,
        shard: ActiveLibShard,
    },
    /// The list of the title's creations, and the counts' line after it.
    Created,
    /// FIFO flush barrier after startup warm: commits `shaders-ready.txt`
    /// atomically only after all earlier queued blobs and `save_created()` succeed.
    WarmComplete {
        path: PathBuf,
        stamp: String,
    },
}

/// Dynamic byte-budget backpressure gate (`15-larpception PR #153`): bounds
/// queued blob bytes to `min(256 MiB, commit_left / 8)` (floor `16 MiB`).
/// Pipeline compile workers wait on `room` via condvar (zero sleep-polling),
/// while title threads use non-blocking `try_acquire` and never stall.
struct ByteGate {
    bytes: Mutex<u64>,
    room: Condvar,
}

impl ByteGate {
    const fn new() -> Self {
        Self { bytes: Mutex::new(0), room: Condvar::new() }
    }

    fn acquire(&self, len: u64, cap: u64, patience: Duration) -> bool {
        let deadline = Instant::now() + patience;
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *bytes == 0 || bytes.saturating_add(len) <= cap {
                *bytes += len;
                return true;
            }
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (next, _) = self.room.wait_timeout(bytes, left).unwrap_or_else(|e| e.into_inner());
            bytes = next;
        }
    }

    fn try_acquire(&self, len: u64, cap: u64) -> bool {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if *bytes == 0 || bytes.saturating_add(len) <= cap {
            *bytes += len;
            true
        } else {
            false
        }
    }

    fn release(&self, len: u64) {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *bytes = bytes.saturating_sub(len);
        self.room.notify_all();
    }

    fn current(&self) -> u64 {
        *self.bytes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

const MAX_WRITER_BYTES: u64 = 256 << 20;
const MIN_WRITER_BYTES: u64 = 16 << 20;
const MAX_WRITER_JOBS: usize = 4096;
static QUEUED_BYTES: ByteGate = ByteGate::new();
static WRITER_SKIPPED: AtomicU64 = AtomicU64::new(0);
static CREATED_WANTED: AtomicBool = AtomicBool::new(false);
static OFFLINE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static WAITS_FOR_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling pipeline worker thread as willing to wait on [`QUEUED_BYTES`]
/// for blob-writer room (`15-larpception PR #153`). Title threads never call this.
pub(crate) fn waits_for_room() {
    WAITS_FOR_ROOM.set(true);
}

fn queue_bytes_cap() -> u64 {
    super::make::commit_left()
        .map_or(MAX_WRITER_BYTES, |h| (h / 8).clamp(MIN_WRITER_BYTES, MAX_WRITER_BYTES))
}

/// Unlike gameplay, the offline `larp precompile` command can wait for room
/// in the bounded writer so no newly compiled blob is skipped.
pub(super) fn offline_writes() -> Result<(), &'static str> {
    if store().is_none_or(|s| s.entries.is_none()) {
        return Err("the driver-scoped pipeline cache is not available");
    }
    OFFLINE.store(true, Relaxed);
    Ok(())
}

/// Publishes the blob for this process and, when scoped, queues it for the
/// bounded async disk writer (capped dynamically at `min(256 MiB, commit_left/8)`).
fn keep(store: &Store, name: &str, blob: Arc<[u8]>, replace: bool) {
    let Some(dir) = &store.entries else {
        // Incomplete native identity: retain in-process only.
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.insert(name.to_owned(), blob).is_none() {
            store.pending_count.fetch_add(1, Release);
        }
        return;
    };
    let bytes = blob.len() as u64;
    // W23C-5(b) (11-larp-rtx e321a01a): publish the finished PSO blob in memory
    // BEFORE waiting up to 5 s for bounded async disk-writer queue space so
    // foreground draws never stall behind a full cache-writer queue.
    let earlier = {
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        let earlier = pending.insert(name.to_owned(), blob.clone());
        if earlier.is_none() {
            store.pending_count.fetch_add(1, Release);
        }
        earlier
    };
    let offline = OFFLINE.load(Relaxed);
    let cap = queue_bytes_cap();
    let acquired = if offline || WAITS_FOR_ROOM.get() {
        let patience = if offline { Duration::from_secs(30) } else { Duration::from_secs(5) };
        QUEUED_BYTES.acquire(bytes, cap, patience)
    } else {
        QUEUED_BYTES.try_acquire(bytes, cap)
    };
    if !acquired {
        WRITER_SKIPPED.fetch_add(1, Relaxed);
        // Keep the published blob in memory if no writer slot is available?
        // Roll back only if this job was never replaced by a newer entry so
        // `store.pending` doesn't grow unboundedly when disk saving is dropped.
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, &blob)) {
            if let Some(earlier) = earlier {
                pending.insert(name.to_owned(), earlier);
            } else {
                pending.remove(name);
                store.pending_count.fetch_sub(1, Release);
            }
        }
        return;
    }
    COUNTS.queue_peak.fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    if !send(Job::Entry {
        dir: dir.clone(),
        pack: store.pack.clone(),
        pending: store.pending.clone(),
        pending_count: store.pending_count.clone(),
        name: name.to_owned(),
        blob: blob.clone(),
        replace,
    }) {
        let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, &blob)) {
            if let Some(earlier) = earlier {
                pending.insert(name.to_owned(), earlier);
            } else {
                pending.remove(name);
                store.pending_count.fetch_sub(1, Release);
            }
        }
        QUEUED_BYTES.release(bytes);
        WRITER_SKIPPED.fetch_add(1, Relaxed);
        COUNTS.queue.fetch_sub(1, Relaxed);
    }
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(pending: &Pending, pending_count: &AtomicUsize, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
        pending_count.fetch_sub(1, Release);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
    QUEUED_BYTES.release(blob.len() as u64);
}

/// Sends `job` to the bounded writer, started on first use; whether it went.
fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<std::sync::mpsc::SyncSender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = std::sync::mpsc::sync_channel::<Job>(MAX_WRITER_JOBS);
        let spawned = std::thread::Builder::new().name("larp-pipeline-blobs".into()).spawn(move || {
            // Match compile workers (`NORMAL`) during startup bulk warm so the
            // single writer is never starved behind compile threads; drop to
            // `BELOW_NORMAL` in gameplay.
            let mut bulk_prio = super::make::bulk_building();
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let prio = if bulk_prio {
                    THREAD_PRIORITY_NORMAL
                } else {
                    THREAD_PRIORITY_BELOW_NORMAL
                };
                let _ = SetThreadPriority(GetCurrentThread(), prio);
            }
            let mut offloaded = false;
            for job in jobs {
                let now_bulk = super::make::bulk_building();
                if now_bulk != bulk_prio {
                    bulk_prio = now_bulk;
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let prio = if bulk_prio {
                            THREAD_PRIORITY_NORMAL
                        } else {
                            THREAD_PRIORITY_BELOW_NORMAL
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), prio);
                    }
                }
                if !now_bulk && !offloaded {
                    crate::host::bulk_thread("pipeline-blobs");
                    offloaded = true;
                }
                if CREATED_WANTED.swap(false, std::sync::atomic::Ordering::AcqRel) {
                    save_created();
                    say("a save of the list");
                }
                match job {
                    Job::Entry { dir, pack, pending, pending_count, name, blob, replace } => {
                        if let Some(pack) = &pack
                            && let Some(key) = parse_blob_key(&name)
                        {
                            write_packed(pack, &dir, key, &name, &blob, replace);
                        } else {
                            write(&dir, &name, &blob, replace);
                        }
                        forget(&pending, &pending_count, &name, &blob);
                    }
                    Job::PackMigrate { pack, key, blob } => {
                        if pack.append(key, &blob, false).unwrap_or(false) {
                            pack.pack_migrated.fetch_add(1, Relaxed);
                        }
                        pack.unmark_migrating(&key);
                    }
                    Job::SealLibShard { vault, shard } => {
                        vault.seal_on_writer(shard);
                        COUNTS.queue.fetch_sub(1, Relaxed);
                    }
                    Job::Created => {
                        save_created();
                        say("a save of the list");
                    }
                    Job::WarmComplete { path, stamp } => {
                        save_created();
                        let skipped = WRITER_SKIPPED.load(Relaxed);
                        let failed = COUNTS.write_failed.load(Relaxed);
                        if skipped > 0 || failed > 0 {
                            tracing::warn!(
                                skipped,
                                failed,
                                "warm: holding back shaders-ready.txt after async writer flush errors"
                            );
                            continue;
                        }
                        static READY_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
                        let tmp = path.with_extension(format!(
                            "{}.{}.tmp",
                            std::process::id(),
                            READY_TMP_SEQ.fetch_add(1, Relaxed)
                        ));
                        let wrote = std::fs::write(&tmp, &stamp)
                            .and_then(|()| std::fs::rename(&tmp, &path));
                        if let Err(e) = wrote {
                            let _ = std::fs::remove_file(&tmp);
                            tracing::warn!(error = %e, "warm: shaders-ready.txt not written");
                        }
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).try_send(job).is_ok())
}

/// Appends a compiled blob into `blobs.pack` (single append syscall instead of
/// NTFS create+write+rename per PSO), retrying through a lock-free
/// `.shard-<pid>.bin` file on transient `blobs.pack` errors before ever falling
/// back to a loose file.
fn write_packed(pack: &PackVault, dir: &Path, key: [u8; 16], name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write packed");
    let began = Instant::now();
    let result = match pack.append(key, blob, replace) {
        Ok(written) => Ok(written),
        Err(e) if !pack.is_read_only() => match pack.append_shard(key, blob, replace) {
            Ok(written) => {
                tracing::warn!(error = %e, path = %pack.pack_path.display(), "pipeline blobs: packed append failed; routed to .shard-<pid>.bin");
                Ok(written)
            }
            Err(_) => Err(e),
        },
        Err(e) => Err(e),
    };
    match result {
        Ok(true) => {
            COUNTS.write.add(began.elapsed());
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((PACK_REC_HDR + blob.len()) as u64, Relaxed);
            if replace {
                let loose = path_of(dir, name);
                if loose.is_file() {
                    let _ = std::fs::remove_file(loose);
                }
            }
            if let Some(s) = store()
                && let Some(index) = s.disk_index.get()
            {
                index.write().unwrap_or_else(|e| e.into_inner()).insert(key);
            }
            crate::cache_gc::note_indexed(key, blob.len() as u64, true);
        }
        Ok(false) => {}
        Err(e) => {
            COUNTS.write.add(began.elapsed());
            pack.packvault_loose_fallbacks.fetch_add(1, Relaxed);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %pack.pack_path.display(), "pipeline blobs: packed append + shard failed; falling back to loose file");
            }
            write(dir, name, blob, replace);
        }
    }
}

/// Merges any finished `blobs.pack.shard-*.bin` files inside `dir` into
/// `blobs.pack` + `blobs.pack.idx` without creating a read-only memory mapping.
/// Returns the number of merged records (0 if no shards exist or the pack lock is held).
pub(super) fn merge_pack_shards(dir: &Path) -> u64 {
    let has_shards = std::fs::read_dir(dir).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            e.file_name().into_string().is_ok_and(|name| {
                name.starts_with(PACK_SHARD_PREFIX) && name.ends_with(PACK_SHARD_SUFFIX)
            })
        })
    });
    if !has_shards {
        return 0;
    }
    let vault = PackVault::open_inner(dir, false);
    if vault.is_read_only() {
        return 0;
    }
    vault.packfile_shard_merged.load(Relaxed)
}

/// How [`place`] put a written blob in place (`26-mandy 1520c8932`).
#[derive(Debug, PartialEq, Eq)]
enum Placed {
    /// Renamed over its target path.
    Renamed,
    /// Rename refused because another process published and holds the same
    /// non-empty blob; temporary file removed and existing file kept whole.
    There,
}

/// Retries a file rename after 25, 50, then 100 ms while Windows refuses it
/// with `ERROR_ACCESS_DENIED` (5) or `ERROR_SHARING_VIOLATION` (32).
pub(super) fn retried(
    mut op: impl FnMut() -> std::io::Result<()>,
    mut wait: impl FnMut(Duration),
) -> std::io::Result<()> {
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_SHARING_VIOLATION: i32 = 32;
    let mut pause = Duration::from_millis(25);
    for attempt in 0..4 {
        match op() {
            Ok(()) => return Ok(()),
            Err(e) if attempt < 3 && matches!(e.raw_os_error(), Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)) => {
                wait(pause);
                pause *= 2;
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

/// True when `path` is a regular file strictly larger than [`HEADER`], matching
/// [`read`]'s minimum valid loose-blob size so zero-byte or truncated files are
/// overwritten instead of treated as valid cache entries (`A-39`).
#[inline]
fn has_valid_loose_entry(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
}

/// Renames `tmp` over `path` using [`retried`]. If still held by another
/// process and `!replace` with a valid (`> HEADER` byte) file already at
/// `path`, removes `tmp` and returns [`Placed::There`].
fn place(tmp: &Path, path: &Path, replace: bool, wait: impl FnMut(Duration)) -> std::io::Result<Placed> {
    match retried(|| std::fs::rename(tmp, path), wait) {
        Ok(()) => Ok(Placed::Renamed),
        Err(e) => {
            let _ = std::fs::remove_file(tmp);
            if !replace && has_valid_loose_entry(path) {
                Ok(Placed::There)
            } else {
                Err(e)
            }
        }
    }
}

/// Writes the entry named `name` (the writer's thread): to a temporary
/// name beside it, renamed over it when whole.
fn write(dir: &Path, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    if !replace && has_valid_loose_entry(&path) {
        return;
    }
    let began = Instant::now();
    static BLOB_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        BLOB_TMP_SEQ.fetch_add(1, Relaxed)
    ));
    thread_local! {
        static MADE_DIRS: std::cell::RefCell<crate::host::FastSet<PathBuf>> =
            std::cell::RefCell::new(crate::host::FastSet::default());
    }
    let dir_ok = path.parent().map_or(Ok(()), |parent| {
        let seen = MADE_DIRS.with(|s| s.borrow().contains(parent));
        if seen {
            Ok(())
        } else {
            let res = std::fs::create_dir_all(parent);
            if res.is_ok() {
                MADE_DIRS.with(|s| s.borrow_mut().insert(parent.to_path_buf()));
            }
            res
        }
    });
    let written = dir_ok
        .and_then(|()| {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&header(blob))?;
            file.write_all(blob)
        })
        .and_then(|()| place(&tmp, &path, replace, std::thread::sleep));
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(Placed::Renamed) => {
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
            // Insert into `disk_index` ONLY after the disk rename succeeds so
            // failed writes never poison `on_disk()`.
            if let Some(key) = parse_blob_key(name) {
                if let Some(s) = store()
                    && let Some(index) = s.disk_index.get()
                {
                    index.write().unwrap_or_else(|e| e.into_inner()).insert(key);
                }
                crate::cache_gc::note_indexed(key, blob.len() as u64, true);
            }
        }
        Ok(Placed::There) => {
            COUNTS.there.fetch_add(1, Relaxed);
            if let Some(key) = parse_blob_key(name) {
                if let Some(s) = store()
                    && let Some(index) = s.disk_index.get()
                {
                    index.write().unwrap_or_else(|e| e.into_inner()).insert(key);
                }
                crate::cache_gc::note_indexed(key, blob.len() as u64, true);
            }
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// Enqueues a FIFO flush barrier onto the async blob writer to commit
/// `shaders-ready.txt` once all earlier blobs and `save_created()` succeed.
pub(super) fn finish_warm(path: PathBuf, stamp: String) {
    if let Some(vault) = store().and_then(|s| s.lib_vault.get()).and_then(|v| v.as_ref()) {
        // Avoid mid-session tiny-shard sprawl; `end()` still flushes `min_keys = 1`.
        vault.flush_active(LIB_SHARD_FLUSH_WARM_MIN_KEYS);
        let hits = vault.lib_hits.load(Relaxed);
        let misses = vault.lib_misses.load(Relaxed);
        let refused = vault.lib_refused.load(Relaxed);
        let stored = vault.lib_stored.load(Relaxed);
        let sealed = vault.lib_sealed.load(Relaxed);
        if hits > 0 || refused > 0 || stored > 0 || sealed > 0 {
            let (total_shards, mapped_shards, mapped_bytes) = vault.mapped_summary();
            tracing::info!(
                lib_hits = hits,
                lib_misses = misses,
                lib_refused = refused,
                lib_stored = stored,
                lib_sealed = sealed,
                total_shards,
                mapped_shards,
                mapped_mb = format_args!("{:.1}", mapped_bytes as f64 / (1024.0 * 1024.0)),
                "pipeline library: sharded mmap ID3D12PipelineLibrary1 session totals"
            );
        }
    }
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        if send(Job::WarmComplete {
            path: path.clone(),
            stamp: stamp.clone(),
        }) {
            return;
        }
        if Instant::now() >= until {
            tracing::warn!("warm: async blob writer busy; shaders-ready.txt deferred");
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list and says the counts.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let interval = if super::created::waiting_used() { 5_000 } else { 20_000 };
    if now < LAST.load(Relaxed) + interval {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting()
        && !super::opening::slow_waiting()
        && !super::manifest::has_unsaved()
        && WRITTEN.load(Relaxed) == written
    {
        return;
    }
    CREATED_WANTED.store(true, Release);
    // Wake the writer if idle; if its channel is busy, the writer checks
    // `CREATED_WANTED` before its next entry job so list saves never starve.
    let _ = send(Job::Created);
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
}

/// `V3-4.5`: Unmaps sealed `ID3D12PipelineLibrary1` shards on RAM-constrained hosts
/// (`available_physical_ram < 4 GiB` or explicit `LARP_EVICT_PIPELINE_LIB=1`),
/// reclaiming ~540 MB of mapped/driver RAM while preserving lazy re-open on miss.
/// On 16–32+ GB hosts with ample free RAM, keeping read-only file-backed shards
/// mapped costs `0 MB` Private Commit and prevents 40–82 ms `CreatePipelineLibrary`
/// reload hitches when entering new districts (4-Bucket Triage, V3 §8).
pub(crate) fn evict_sealed_shards(idle_frames: u64) {
    if matches!(std::env::var("LARP_KEEP_PIPELINE_LIB").ok().as_deref(), Some("1" | "true" | "on")) {
        return;
    }
    let force = matches!(std::env::var("LARP_EVICT_PIPELINE_LIB").ok().as_deref(), Some("1" | "true" | "on"));
    if !force {
        // File-backed mmap shards cost 0 MB Private Commit and Windows automatically pages
        // clean file pages out under RAM pressure. Unmapping `ID3D12PipelineLibrary1` forces
        // synchronous 40–85 ms `CreatePipelineLibrary` re-parses on the next district miss,
        // so only evict under true commit+RAM pressure (`avail_phys < 1.5 GiB && commit_pct >= 92`).
        const LOW_RAM_EVICT_BYTES: u64 = 1536 << 20;
        let low_ram = crate::host::available_physical_ram().is_some_and(|avail| avail < LOW_RAM_EVICT_BYTES);
        let high_commit = crate::host::system_commit()
            .is_some_and(|(used, limit)| limit > 0 && used.saturating_mul(100) / limit >= 92);
        if !(low_ram && high_commit) {
            return;
        }
    }
    if let Some(vault) = store().and_then(|s| s.lib_vault.get()).and_then(|v| v.as_ref()) {
        let (shards, bytes) = vault.evict_sealed(idle_frames);
        if shards > 0 {
            tracing::info!(
                shards,
                mb = format_args!("{:.1}", bytes as f64 / (1024.0 * 1024.0)),
                idle_frames,
                "pipeline library: evicted sealed mmap shards from RAM (lazy re-open on miss; LARP_KEEP_PIPELINE_LIB=1 to retain)"
            );
        }
    }
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    WARM_DRIVER_BLOBS_STOP.store(true, Release);
    LEGACY_GC_STOP.store(true, Release);
    if let Some(vault) = store().and_then(|s| s.lib_vault.get()).and_then(|v| v.as_ref()) {
        vault.flush_active(1);
        let hits = vault.lib_hits.load(Relaxed);
        let misses = vault.lib_misses.load(Relaxed);
        let refused = vault.lib_refused.load(Relaxed);
        let stored = vault.lib_stored.load(Relaxed);
        let sealed = vault.lib_sealed.load(Relaxed);
        if hits > 0 || refused > 0 || stored > 0 || sealed > 0 {
            let (total_shards, mapped_shards, mapped_bytes) = vault.mapped_summary();
            tracing::info!(
                lib_hits = hits,
                lib_misses = misses,
                lib_refused = refused,
                lib_stored = stored,
                lib_sealed = sealed,
                total_shards,
                mapped_shards,
                mapped_mb = format_args!("{:.1}", mapped_bytes as f64 / (1024.0 * 1024.0)),
                "pipeline library: sharded mmap ID3D12PipelineLibrary1 session totals"
            );
        }
    }
    if super::created::waiting() || super::opening::slow_waiting() || super::manifest::has_unsaved() {
        save_created();
    }
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    if let Some(vault) = store().and_then(|s| s.lib_vault.get()).and_then(|v| v.as_ref()) {
        vault.prune_stale_shards();
    }
    if let Some(pack) = store().and_then(|s| s.pack.as_ref()) {
        pack.flush_index();
    }
    log_packvault_summary();
    log_translator_stage0_totals();
    say("the end");
}

fn packvault_counters() -> (u64, u64, u64, u64) {
    let merged = PACKVAULT_SHARDS_MERGED_GLOBAL.load(Relaxed);
    match store().and_then(|s| s.pack.as_ref()) {
        Some(p) => (
            p.packvault_lookups.load(Relaxed),
            p.pack_hits.load(Relaxed),
            p.packvault_loose_fallbacks.load(Relaxed),
            merged,
        ),
        None => (0, 0, 0, merged),
    }
}

fn log_packvault_summary() {
    let (packvault_lookups, packvault_hits, packvault_loose_fallbacks, packvault_shards_merged) =
        packvault_counters();
    if packvault_lookups > 0
        || packvault_hits > 0
        || packvault_loose_fallbacks > 0
        || packvault_shards_merged > 0
    {
        tracing::info!(
            "packvault: packvault_lookups={} packvault_hits={} packvault_loose_fallbacks={} packvault_shards_merged={}",
            packvault_lookups,
            packvault_hits,
            packvault_loose_fallbacks,
            packvault_shards_merged
        );
    }
}

fn log_translator_stage0_totals() {
    let (flm3_guards, flm3_fmads) = larp_shader::emit::flm3_stage0_stats();
    let (sm120_picks, use_recompute) = larp_shader::emit::b2_blackwell_stage0_stats();
    let (wavec_barriers, wavec_lds, cbuffer_rows_fused, loop_guard_breaks) =
        larp_shader::emit::wavec_ir_stage0_stats();
    let abi = larp_shader::emit::abi_stage0_stats();
    let direct = larp_shader::emit::direct_binding_stats();
    let road_sample_grad_bias = larp_shader::emit::road_sample_grad_bias_applied();
    let sm66_direct_heap_ops = larp_shader::emit::sm66_direct_heap_ops();
    if flm3_guards > 0
        || flm3_fmads > 0
        || sm120_picks > 0
        || use_recompute > 0
        || wavec_barriers > 0
        || wavec_lds > 0
        || cbuffer_rows_fused > 0
        || loop_guard_breaks > 0
        || abi.plans_built > 0
        || abi.promoted_cbvs > 0
        || abi.promoted_srvs > 0
        || abi.bundled_views > 0
        || direct.direct_manifests > 0
        || road_sample_grad_bias > 0
        || sm66_direct_heap_ops > 0
    {
        tracing::info!(
            flm3_guards,
            flm3_fmads,
            sm120_picks,
            use_recompute,
            wavec_barriers,
            wavec_lds,
            cbuffer_rows_fused,
            loop_guard_breaks,
            abi_plans = abi.plans_built,
            abi_cbvs = abi.promoted_cbvs,
            abi_srvs = abi.promoted_srvs,
            abi_bundled = abi.bundled_views,
            direct_manifests = direct.direct_manifests,
            direct_cbv_slots = direct.direct_cbv_slots,
            direct_root_srv_slots = direct.direct_root_srv_slots,
            direct_bundled_views = direct.direct_bundled_views,
            direct_sampler_runs = direct.direct_sampler_runs,
            road_sample_grad_bias,
            sm66_direct_heap_ops,
            "shader translator: Audit Wave B session totals (FLM3/Blackwell-4K/WaveC-IR/ABI)"
        );
    }
    let (rust_finalized, dxc_fallback, double_write_saved) = larp_shader::emit::dxc_finalize_stats();
    let (auto_budget, cfg_reused, cfg_rebuilt) = larp_shader::emit::opt_stage0_stats();
    let bvh = larp_shader::emit::bvh_lift_stats();
    let sampler_refusals = larp_shader::emit::sampler_as_data_refusals();
    let sampler_resolved = larp_shader::emit::sampler_as_data_resolved();
    if rust_finalized > 0
        || dxc_fallback > 0
        || bvh.lifted > 0
        || bvh.rejected > 0
        || sampler_refusals > 0
        || sampler_resolved > 0
        || cfg_reused > 0
        || auto_budget > 0
    {
        tracing::info!(
            rust_finalized,
            dxc_fallback,
            double_write_saved,
            cfg_reused,
            cfg_rebuilt,
            auto_budget,
            bvh_lifted = bvh.lifted,
            bvh_rejected = bvh.rejected,
            bvh_reject_region = bvh.reject_region,
            bvh_reject_ray = bvh.reject_ray,
            bvh_reject_view = bvh.reject_view,
            bvh_reject_roots = bvh.reject_roots,
            bvh_reject_tmin = bvh.reject_tmin,
            bvh_reject_mask = bvh.reject_mask,
            bvh_reject_outputs = bvh.reject_outputs,
            bvh_reject_flags = bvh.reject_flags,
            bvh_reject_heap_view_only = bvh.reject_heap_view_only,
            bvh_reject_verify = bvh.reject_verify,
            bvh_wave64 = bvh.wave64_lifted,
            bvh_multiblock = bvh.multiblock_lifted,
            bvh_dynamic_ssa = bvh.dynamic_ssa_lifted,
            bvh_pair = bvh.pair_lifted,
            sampler_as_data_refusals = sampler_refusals,
            sampler_as_data_resolved = sampler_resolved,
            "shader translator: Wave D session totals (V7-D1/V7-D2/W15D-4)"
        );
    }
}

pub(super) fn finish_offline_writes() -> Result<(), &'static str> {
    if let Some(vault) = store().and_then(|s| s.lib_vault.get()).and_then(|v| v.as_ref()) {
        vault.flush_active(1);
        let hits = vault.lib_hits.load(Relaxed);
        let misses = vault.lib_misses.load(Relaxed);
        let refused = vault.lib_refused.load(Relaxed);
        let stored = vault.lib_stored.load(Relaxed);
        let sealed = vault.lib_sealed.load(Relaxed);
        if hits > 0 || refused > 0 || stored > 0 || sealed > 0 {
            let (total_shards, mapped_shards, mapped_bytes) = vault.mapped_summary();
            tracing::info!(
                lib_hits = hits,
                lib_misses = misses,
                lib_refused = refused,
                lib_stored = stored,
                lib_sealed = sealed,
                total_shards,
                mapped_shards,
                mapped_mb = format_args!("{:.1}", mapped_bytes as f64 / (1024.0 * 1024.0)),
                "pipeline library: sharded mmap ID3D12PipelineLibrary1 session totals"
            );
        }
    }
    let until = Instant::now() + Duration::from_secs(30);
    while COUNTS.queue.load(Relaxed) != 0 && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(10));
    }
    if let Some(pack) = store().and_then(|s| s.pack.as_ref()) {
        pack.flush_index();
    }
    log_packvault_summary();
    crate::shader_cache::flush();
    log_translator_stage0_totals();
    if COUNTS.queue.load(Relaxed) != 0
        || WRITER_SKIPPED.load(Relaxed) != 0
        || COUNTS.write_failed.load(Relaxed) != 0
    {
        return Err("some pipeline blobs were not saved; rerun precompile to resume");
    }
    Ok(())
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let by_kind = |timed: &[Timed; 3]| {
        KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    let (
        pack_hits,
        pack_appends,
        pack_migrated,
        packfile_shard_writes,
        packfile_shard_merged,
        packfile_corrupt_preserved,
        packfile_index_hits,
    ) = store()
        .and_then(|s| s.pack.as_ref())
        .map_or((0, 0, 0, 0, 0, 0, 0), |p| {
            (
                p.pack_hits.load(Relaxed),
                p.pack_appends.load(Relaxed),
                p.pack_migrated.load(Relaxed),
                p.packfile_shard_writes.load(Relaxed),
                p.packfile_shard_merged.load(Relaxed),
                p.packfile_corrupt_preserved.load(Relaxed),
                p.packfile_index_hits.load(Relaxed),
            )
        });
    let (
        stream_prewarm_chunks,
        stream_prewarm_hashes,
        stream_prewarm_queued,
        stream_prewarm_materialized,
        stream_prewarm_resident,
        stream_prewarm_skipped_budget,
    ) = super::make::stream_prewarm_stats_full();
    let cache_gc_indexed = crate::cache_gc::indexed_binary_count();
    let (recent_runs_in, recent_runs_kept, recent_runs_dropped, recent_run_id) =
        super::recent::stats();
    let (lib_hits, lib_misses, lib_refused, slow_lib_loads, lib_stored, lib_sealed) = store()
        .and_then(|s| s.lib_vault.get())
        .and_then(|v| v.as_ref())
        .map_or((0, 0, 0, 0, 0, 0), |v| {
            (
                v.lib_hits.load(Relaxed),
                v.lib_misses.load(Relaxed),
                v.lib_refused.load(Relaxed),
                v.slow_lib_loads.load(Relaxed),
                v.lib_stored.load(Relaxed),
                v.lib_sealed.load(Relaxed),
            )
        });
    let (packvault_lookups, packvault_hits, packvault_loose_fallbacks, packvault_shards_merged) =
        packvault_counters();
    let warming_root_sig_skipped = WARMING_ROOT_SIG_SKIPPED.load(Relaxed);
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        warming_root_sig_skipped,
        lib_hits,
        lib_misses,
        lib_refused,
        slow_lib_loads,
        lib_stored,
        lib_sealed,
        pack_hits,
        pack_appends,
        pack_migrated,
        packvault_lookups,
        packvault_hits,
        packvault_loose_fallbacks,
        packvault_shards_merged,
        packfile_shard_writes,
        packfile_shard_merged,
        packfile_corrupt_preserved,
        packfile_index_hits,
        stream_prewarm_chunks,
        stream_prewarm_hashes,
        stream_prewarm_queued,
        stream_prewarm_materialized,
        stream_prewarm_resident,
        stream_prewarm_skipped_budget,
        cache_gc_indexed,
        recent_runs_in,
        recent_runs_kept,
        recent_runs_dropped,
        recent_run_id,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        locked = COUNTS.locked.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        already_there = COUNTS.there.load(Relaxed),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queued_mb = QUEUED_BYTES.current() >> 20,
        skipped_at_writer_limit = WRITER_SKIPPED.load(Relaxed),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most, and the times: writes, GetCachedBlob, reads, creation \
         with a blob and without by kind, and the MB of the blobs created with by kind"
    );
}

/// Intel Arc RAM-scaled IGC compile concurrency throttling (`52-larp-on-arc`,
/// strictly `crate::vendor::is_intel_native()` gated: returns 0 / no-op on
/// NVIDIA, AMD, and Wine unless `LARP_IGC_CONCURRENCY` is explicitly set).
const INTEL_IGC_LIMIT: usize = 6;

fn intel_igc_limit_for(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(g) if g <= 16 => 3,
        Some(g) if g <= 24 => 4,
        _ => INTEL_IGC_LIMIT,
    }
}

fn igc_concurrency_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if let Ok(raw) = std::env::var("LARP_IGC_CONCURRENCY")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            return n;
        }
        if crate::vendor::is_intel_native() {
            let ram_gib = crate::host::total_physical_ram().map(|b| (b + (1 << 29)) >> 30);
            let limit = intel_igc_limit_for(ram_gib);
            tracing::info!(
                limit,
                bg_limit = limit.saturating_sub(1).max(1),
                ram_gib = ?ram_gib,
                min_free_mb = igc_free_floor() >> 20,
                "pipeline blobs: capping concurrent runtime Intel IGC compiles by host RAM (LARP_IGC_CONCURRENCY / LARP_IGC_MIN_FREE_MB)"
            );
            limit
        } else {
            0
        }
    })
}

/// Optional Intel IGC concurrency cap for `drivercomp::configure` (`None` on NVIDIA/AMD/Wine).
pub(super) fn intel_igc_cap() -> Option<usize> {
    let limit = igc_concurrency_limit();
    (limit > 0).then_some(limit)
}

fn igc_free_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("LARP_IGC_MIN_FREE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(2560)
            << 20
    })
}

fn igc_memory_short() -> bool {
    let floor = igc_free_floor();
    floor != 0 && crate::host::available_physical_ram().is_some_and(|free| free < floor)
}

fn igc_background_limit(limit: usize, holding: bool) -> usize {
    if limit <= 1 || holding { limit.max(1) } else { limit - 1 }
}

struct IgcGateState {
    active: usize,
    bg_active: usize,
}

struct IgcGateGuard {
    gated: bool,
    background: bool,
}

static IGC_GATE: OnceLock<(Mutex<IgcGateState>, Condvar)> = OnceLock::new();

fn igc_gate() -> &'static (Mutex<IgcGateState>, Condvar) {
    IGC_GATE.get_or_init(|| (Mutex::new(IgcGateState { active: 0, bg_active: 0 }), Condvar::new()))
}

impl Drop for IgcGateGuard {
    fn drop(&mut self) {
        if !self.gated {
            return;
        }
        let (lock, cv) = igc_gate();
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_sub(1);
        if self.background {
            state.bg_active = state.bg_active.saturating_sub(1);
        }
        cv.notify_all();
    }
}

fn acquire_igc_gate() -> IgcGateGuard {
    if OFFLINE.load(Relaxed) {
        return IgcGateGuard { gated: false, background: false };
    }
    let limit = igc_concurrency_limit();
    if limit == 0 {
        return IgcGateGuard { gated: false, background: false };
    }
    let holding = super::make::bulk_building();
    let bg_limit = igc_background_limit(limit, holding);
    let (lock, cv) = igc_gate();
    let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if state.bg_active >= bg_limit || state.active >= limit {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if state.active > 0 && igc_memory_short() {
            state = cv.wait(state).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        break;
    }
    state.active += 1;
    state.bg_active += 1;
    IgcGateGuard { gated: true, background: true }
}

/// Strict bounded concurrency gate (`<= LEGACY_COLD_CAP = 3`) applied ONLY to
/// uncached `create(None)` driver compiles on compact legacy GPUs, preserving
/// `nvgpucomp64` `E_OUTOFMEMORY` protection while cached `Load*Pipeline` replay
/// runs at full CPU/RAM-safe concurrency.
struct ColdCompileGate {
    active: Mutex<usize>,
    cv: Condvar,
}

struct ColdCompileGateGuard<'a> {
    gate: &'a ColdCompileGate,
}

impl ColdCompileGate {
    const fn new() -> Self {
        Self {
            active: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, limit: usize) -> Option<ColdCompileGateGuard<'_>> {
        if limit == 0 {
            return None;
        }
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= limit {
            active = self.cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        Some(ColdCompileGateGuard { gate: self })
    }
}

impl Drop for ColdCompileGateGuard<'_> {
    fn drop(&mut self) {
        let mut active = self.gate.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        self.gate.cv.notify_one();
    }
}

fn acquire_legacy_cold_gate() -> Option<ColdCompileGateGuard<'static>> {
    if !super::make::warm_replay_opt_enabled() || !super::make::legacy_compact_compile_cap() {
        return None;
    }
    static GATE: ColdCompileGate = ColdCompileGate::new();
    GATE.acquire(super::make::LEGACY_COLD_CAP)
}

/// Default wall-clock budget for one resumable `LARP_WARM_DRIVER_BLOBS` pass.
pub const WARM_DRIVER_BLOBS_BUDGET: Duration = Duration::from_secs(120);
const WARM_DRIVER_BLOBS_MARK_FILE: &str = "warm-driver-blobs.txt";
const WARM_DRIVER_BLOBS_CURSOR_FILE: &str = "warm-driver-blobs.cursor";
const WARM_DRIVER_BLOBS_INTERRUPT: &str = "0xc000013a";
const WARM_DRIVER_BLOBS_CHECKPOINT_STRIDE: usize = 64;

static WARM_DRIVER_BLOBS_STOP: AtomicBool = AtomicBool::new(false);
static WARM_DRIVER_BLOBS_RUNNING: AtomicBool = AtomicBool::new(false);
static WARM_DRIVER_BLOBS_SPAWNED: AtomicBool = AtomicBool::new(false);
static WARM_DRIVER_BLOBS_EXE: OnceLock<PathBuf> = OnceLock::new();

/// `LARP_WARM_DRIVER_BLOBS` (`26-mandy 532e68d6c..073940bd8`): hands kept PSO
/// blobs to the driver once per `(exe_identity, blobs_folder)` mark so a new
/// executable never hits a cold NVIDIA driver cache on cached blobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmDriverBlobsMode {
    Off,
    Early,
    All,
}

/// Outcome of a bounded `LARP_WARM_DRIVER_BLOBS` pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmDriverBlobsStatus {
    Off,
    AlreadyDone,
    GaveUp,
    Unavailable,
    Completed,
    BudgetReached,
    Interrupted,
}

/// Summary of one bounded, resumable driver-blob warm pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmDriverBlobsReport {
    pub mode: WarmDriverBlobsMode,
    pub status: WarmDriverBlobsStatus,
    pub mark: Option<String>,
    pub total: usize,
    pub warmed: usize,
    pub skipped: usize,
    pub resumed_from: usize,
    pub cursor: usize,
    pub elapsed: Duration,
}

impl WarmDriverBlobsReport {
    fn empty(mode: WarmDriverBlobsMode, status: WarmDriverBlobsStatus, mark: Option<String>, elapsed: Duration) -> Self {
        Self { mode, status, mark, total: 0, warmed: 0, skipped: 0, resumed_from: 0, cursor: 0, elapsed }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WarmDriverBlobsDue {
    Due,
    Done(&'static str),
    GaveUp,
}

pub fn parse_warm_driver_blobs_mode(raw: Option<&str>) -> WarmDriverBlobsMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => WarmDriverBlobsMode::Off,
        Some("all" | "full") => WarmDriverBlobsMode::All,
        _ => WarmDriverBlobsMode::Early,
    }
}

pub fn warm_driver_blobs_mode() -> WarmDriverBlobsMode {
    static MODE: OnceLock<WarmDriverBlobsMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        parse_warm_driver_blobs_mode(
            std::env::var("LARP_WARM_DRIVER_BLOBS")
                .or_else(|_| std::env::var("LEONIDA_WARM_DRIVER_BLOBS"))
                .ok()
                .as_deref(),
        )
    })
}

/// Computes the deterministic per-(exe, blobs_dir) mark written to
/// `warm-driver-blobs.txt` (`26-mandy 532e68d6c`).
pub fn warm_driver_blobs_mark(exe_path: &Path, exe_len: u64, exe_mtime_secs: u64, blobs_folder: &str) -> String {
    let mut h = blake3::Hasher::new();
    h.update(exe_path.to_string_lossy().as_bytes());
    h.update(&[0]);
    h.update(&exe_len.to_le_bytes());
    h.update(&exe_mtime_secs.to_le_bytes());
    h.update(blobs_folder.as_bytes());
    h.finalize().to_hex()[..16].to_owned()
}

fn warm_scope_tag(mode: WarmDriverBlobsMode) -> Option<&'static str> {
    match mode {
        WarmDriverBlobsMode::Off => None,
        WarmDriverBlobsMode::Early => Some("early"),
        WarmDriverBlobsMode::All => Some("all"),
    }
}

/// Matches `apps/larp/src/precompile.rs::driver_blobs::due`.
fn warm_driver_blobs_due(text: &str, mark: &str, mode: WarmDriverBlobsMode) -> WarmDriverBlobsDue {
    if mode == WarmDriverBlobsMode::Off {
        return WarmDriverBlobsDue::Done("off");
    }
    let mut failures = 0u32;
    let mut done: Option<&'static str> = None;
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let Some((line_mark, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        if line_mark != mark {
            continue;
        }
        let rest = rest.trim();
        if rest == "all" {
            done = Some("all");
        } else if rest == "early" && done.is_none() {
            done = Some("early");
        } else if rest.starts_with("failed") && !rest.contains(WARM_DRIVER_BLOBS_INTERRUPT) {
            failures = failures.saturating_add(1);
        }
    }
    match (done, mode) {
        (Some("all"), _) => WarmDriverBlobsDue::Done("all"),
        (Some("early"), WarmDriverBlobsMode::Early) => WarmDriverBlobsDue::Done("early"),
        _ if failures >= 2 => WarmDriverBlobsDue::GaveUp,
        _ => WarmDriverBlobsDue::Due,
    }
}

fn warm_exe_identity(exe: &Path) -> Option<(PathBuf, u64, u64)> {
    let meta = std::fs::metadata(exe).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let norm = std::fs::canonicalize(exe).unwrap_or_else(|_| exe.to_path_buf());
    Some((PathBuf::from(norm.to_string_lossy().to_ascii_lowercase()), meta.len(), mtime))
}

fn read_warm_cursor(pipelines_dir: &Path, mark: &str, scope: &str) -> usize {
    let Ok(text) = std::fs::read_to_string(pipelines_dir.join(WARM_DRIVER_BLOBS_CURSOR_FILE)) else {
        return 0;
    };
    let mut parts = text.split_whitespace();
    match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(s), Some(n)) if m == mark && s == scope => n.parse().unwrap_or(0),
        _ => 0,
    }
}

fn write_warm_cursor(pipelines_dir: &Path, mark: &str, scope: &str, next_idx: usize) {
    if std::fs::create_dir_all(pipelines_dir).is_err() {
        return;
    }
    let path = pipelines_dir.join(WARM_DRIVER_BLOBS_CURSOR_FILE);
    static CURSOR_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = pipelines_dir.join(format!(
        "{WARM_DRIVER_BLOBS_CURSOR_FILE}.{}.{}.tmp",
        std::process::id(),
        CURSOR_TMP_SEQ.fetch_add(1, Relaxed)
    ));
    let body = format!("{mark} {scope} {next_idx}\n");
    if std::fs::write(&tmp, body).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    if std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&path);
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }
}

fn clear_warm_cursor(pipelines_dir: &Path) {
    let _ = std::fs::remove_file(pipelines_dir.join(WARM_DRIVER_BLOBS_CURSOR_FILE));
}

fn append_warm_mark(pipelines_dir: &Path, mark: &str, scope: &str) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(pipelines_dir)?;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(pipelines_dir.join(WARM_DRIVER_BLOBS_MARK_FILE))?;
    writeln!(f, "{mark} {scope}")
}

fn warm_memory_pressure() -> bool {
    const MIN_AVAIL_BYTES: u64 = 2 << 30;
    let low_ram = crate::host::available_physical_ram().is_some_and(|avail| avail < MIN_AVAIL_BYTES);
    let high_commit = crate::host::system_commit()
        .is_some_and(|(used, limit)| limit > 0 && used.saturating_mul(100) / limit >= 88);
    low_ram || high_commit
}

fn resolve_warm_target(exe: Option<&Path>) -> Option<(&'static Path, &'static Store, String)> {
    let root = DIR.get()?;
    if !crate::host::on_wine() && WINDOWS_IDENTITY.get().is_none() {
        return None;
    }
    let s = store()?;
    let entries = s.entries.as_deref()?;
    let folder = entries.file_name()?.to_string_lossy();
    let owned;
    let exe_path = match exe.or_else(|| WARM_DRIVER_BLOBS_EXE.get().map(PathBuf::as_path)) {
        Some(p) => p,
        None => {
            owned = std::env::current_exe().ok()?;
            owned.as_path()
        }
    };
    let (norm_exe, len, mtime) = warm_exe_identity(exe_path)?;
    let mark = warm_driver_blobs_mark(&norm_exe, len, mtime, &folder);
    Some((root.as_path(), s, mark))
}

#[allow(clippy::too_many_arguments)]
fn run_warm_driver_blobs_loop(
    pipelines_dir: &Path,
    mark: &str,
    mode: WarmDriverBlobsMode,
    total: usize,
    budget: Duration,
    mut elapsed_now: impl FnMut() -> Duration,
    mut should_stop: impl FnMut() -> bool,
    mut warm_one: impl FnMut(usize) -> bool,
) -> WarmDriverBlobsReport {
    let Some(scope) = warm_scope_tag(mode) else {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Off, None, elapsed_now());
    };
    let ledger = std::fs::read_to_string(pipelines_dir.join(WARM_DRIVER_BLOBS_MARK_FILE)).unwrap_or_default();
    match warm_driver_blobs_due(&ledger, mark, mode) {
        WarmDriverBlobsDue::Done(_) => {
            clear_warm_cursor(pipelines_dir);
            return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::AlreadyDone, Some(mark.to_owned()), elapsed_now());
        }
        WarmDriverBlobsDue::GaveUp => {
            return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::GaveUp, Some(mark.to_owned()), elapsed_now());
        }
        WarmDriverBlobsDue::Due => {}
    }

    let resumed_from = read_warm_cursor(pipelines_dir, mark, scope).min(total);
    let mut cursor = resumed_from;
    let mut warmed = 0usize;
    let mut skipped = 0usize;
    let mut status = WarmDriverBlobsStatus::Completed;

    for idx in resumed_from..total {
        if elapsed_now() >= budget {
            write_warm_cursor(pipelines_dir, mark, scope, idx);
            status = WarmDriverBlobsStatus::BudgetReached;
            cursor = idx;
            break;
        }
        if should_stop() {
            write_warm_cursor(pipelines_dir, mark, scope, idx);
            status = WarmDriverBlobsStatus::Interrupted;
            cursor = idx;
            break;
        }
        if warm_one(idx) {
            warmed += 1;
        } else {
            skipped += 1;
        }
        cursor = idx + 1;
        if cursor < total && cursor.is_multiple_of(WARM_DRIVER_BLOBS_CHECKPOINT_STRIDE) {
            write_warm_cursor(pipelines_dir, mark, scope, cursor);
        }
    }

    if status == WarmDriverBlobsStatus::Completed {
        if append_warm_mark(pipelines_dir, mark, scope).is_ok() {
            clear_warm_cursor(pipelines_dir);
        } else {
            write_warm_cursor(pipelines_dir, mark, scope, cursor);
        }
    }

    WarmDriverBlobsReport {
        mode,
        status,
        mark: Some(mark.to_owned()),
        total,
        warmed,
        skipped,
        resumed_from,
        cursor,
        elapsed: elapsed_now(),
    }
}

fn warm_driver_blobs_inner(exe: Option<&Path>, budget: Duration, background: bool) -> WarmDriverBlobsReport {
    let started = Instant::now();
    let mode = warm_driver_blobs_mode();
    if mode == WarmDriverBlobsMode::Off {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Off, None, started.elapsed());
    }
    if OFFLINE.load(Relaxed) || renderdoc_loaded() {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Unavailable, None, started.elapsed());
    }
    let Some((root, s, mark)) = resolve_warm_target(exe) else {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Unavailable, None, started.elapsed());
    };
    let ledger = std::fs::read_to_string(root.join(WARM_DRIVER_BLOBS_MARK_FILE)).unwrap_or_default();
    match warm_driver_blobs_due(&ledger, &mark, mode) {
        WarmDriverBlobsDue::Done(_) => {
            clear_warm_cursor(root);
            return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::AlreadyDone, Some(mark), started.elapsed());
        }
        WarmDriverBlobsDue::GaveUp => {
            return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::GaveUp, Some(mark), started.elapsed());
        }
        WarmDriverBlobsDue::Due => {}
    }

    if WARM_DRIVER_BLOBS_RUNNING.compare_exchange(false, true, Acquire, Relaxed).is_err() {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Interrupted, Some(mark), started.elapsed());
    }
    struct RunningGuard;
    impl Drop for RunningGuard {
        fn drop(&mut self) {
            WARM_DRIVER_BLOBS_RUNNING.store(false, Release);
        }
    }
    let _running = RunningGuard;

    if WARM_DRIVER_BLOBS_STOP.load(Acquire) || warm_memory_pressure() {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Interrupted, Some(mark), started.elapsed());
    }

    // Avoid latching `s.lib_vault` to `None` if called before the host device is published.
    let vault = if crate::host::host().is_some() { s.lib_vault().cloned() } else { None };

    let (shard_indices, mut blob_keys): (Vec<usize>, Vec<[u8; 16]>) = match mode {
        WarmDriverBlobsMode::Off => (Vec::new(), Vec::new()),
        WarmDriverBlobsMode::Early => {
            let used = super::created::used();
            let manifest_keys = super::manifest::blob_keys_for(&used);
            let shards = vault
                .as_ref()
                .map_or_else(Vec::new, |v| v.shard_indices_for_keys(&manifest_keys));
            let disk_idx = s.disk_index.get();
            let blobs = manifest_keys
                .into_iter()
                .filter(|k| {
                    !vault.as_ref().is_some_and(|v| v.contains(k))
                        && (s.pack.as_ref().is_some_and(|p| p.contains(k))
                            || disk_idx.is_some_and(|idx| idx.read().unwrap_or_else(|e| e.into_inner()).contains(k)))
                })
                .collect();
            (shards, blobs)
        }
        WarmDriverBlobsMode::All => {
            let mut active = super::created::used_all();
            active.extend(super::created::dispatched());
            active.extend(super::created::quads());
            let manifest_keys = super::manifest::blob_keys_for(&active);
            let shards = vault
                .as_ref()
                .map_or_else(Vec::new, |v| v.shard_indices_for_keys(&manifest_keys));
            if s.disk_index.get().is_none() && s.pack.as_ref().is_none_or(|p| p.is_empty()) {
                s.warm_disk_index();
            }
            let mut keys = s.pack.as_ref().map_or_else(Vec::new, |p| p.sorted_keys());
            if let Some(idx) = s.disk_index.get() {
                let guard = idx.read().unwrap_or_else(|e| e.into_inner());
                keys.reserve(guard.len());
                keys.extend(guard.iter().copied());
            }
            keys.sort_unstable();
            keys.dedup();
            if let Some(v) = &vault {
                keys.retain(|k| !v.contains(k));
            }
            (shards, keys)
        }
    };
    blob_keys.shrink_to_fit();

    let sealed_shards = shard_indices.len();
    let total = sealed_shards + blob_keys.len();
    if total == 0 {
        return WarmDriverBlobsReport::empty(mode, WarmDriverBlobsStatus::Unavailable, Some(mark), started.elapsed());
    }

    let report = run_warm_driver_blobs_loop(
        root,
        &mark,
        mode,
        total,
        budget,
        || started.elapsed(),
        || WARM_DRIVER_BLOBS_STOP.load(Acquire) || warm_memory_pressure(),
        |idx| {
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if idx < sealed_shards {
                    vault.as_ref().is_some_and(|v| v.ensure_sealed_loaded(shard_indices[idx]))
                } else {
                    let key = &blob_keys[idx - sealed_shards];
                    if let Some(pack) = &s.pack
                        && pack.contains(key)
                    {
                        pack.touch_key(key)
                    } else {
                        let name = format_blob_key(key);
                        matches!(read(s, &name), Found::Blob(_))
                    }
                }
            }))
            .unwrap_or(false);
            if background && crate::hitch::world_frames_drawn() > 0 && !super::make::bulk_building() {
                if idx & 15 == 15 {
                    std::thread::sleep(Duration::from_millis(1));
                } else {
                    std::thread::yield_now();
                }
            }
            ok
        },
    );

    tracing::info!(
        mode = ?report.mode,
        status = ?report.status,
        mark = %mark,
        warmed = report.warmed,
        skipped = report.skipped,
        resumed_from = report.resumed_from,
        cursor = report.cursor,
        total = report.total,
        elapsed_ms = report.elapsed.as_millis() as u64,
        "driver blobs: resumable warm pass finished"
    );
    report
}

/// Runs one resumable, bounded-duration `LARP_WARM_DRIVER_BLOBS` pass (pass
/// [`WARM_DRIVER_BLOBS_BUDGET`] for the default 120 s budget). Safe to invoke
/// at any point: never panics, stops on shutdown or memory pressure, and saves
/// its resume cursor in `warm-driver-blobs.cursor`.
pub fn warm_driver_blobs(exe: Option<&Path>, budget: Duration) -> WarmDriverBlobsReport {
    if let Some(path) = exe {
        let _ = WARM_DRIVER_BLOBS_EXE.set(path.to_path_buf());
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        warm_driver_blobs_inner(exe, budget, false)
    }))
    .unwrap_or_else(|_| WarmDriverBlobsReport::empty(warm_driver_blobs_mode(), WarmDriverBlobsStatus::Interrupted, None, Duration::ZERO))
}

/// Records `exe` (if given) and launches the at-most-once lowest-priority
/// 120 s background driver-blob warm thread when the blob store is ready and a
/// mark is due. If called before the D3D12 device sets the store identity, the
/// recorded executable path is picked up automatically by [`prewarm_disk_index`].
pub fn spawn_warm_driver_blobs(exe: Option<PathBuf>) -> bool {
    if let Some(path) = exe {
        let _ = WARM_DRIVER_BLOBS_EXE.set(path);
    }
    maybe_spawn_warm_driver_blobs()
}

fn maybe_spawn_warm_driver_blobs() -> bool {
    let mode = warm_driver_blobs_mode();
    if mode == WarmDriverBlobsMode::Off
        || OFFLINE.load(Relaxed)
        || renderdoc_loaded()
        || WARM_DRIVER_BLOBS_STOP.load(Acquire)
    {
        return false;
    }
    let Some((root, _, mark)) = resolve_warm_target(None) else {
        return false;
    };
    let ledger = std::fs::read_to_string(root.join(WARM_DRIVER_BLOBS_MARK_FILE)).unwrap_or_default();
    if warm_driver_blobs_due(&ledger, &mark, mode) != WarmDriverBlobsDue::Due {
        return false;
    }
    if WARM_DRIVER_BLOBS_SPAWNED.compare_exchange(false, true, Acquire, Relaxed).is_err() {
        return false;
    }
    let spawned = std::thread::Builder::new().name("larp-blob-warm".into()).spawn(|| {
        use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
        // SAFETY: pseudo-handle for the calling thread.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
        let _ = std::panic::catch_unwind(|| {
            warm_driver_blobs_inner(None, WARM_DRIVER_BLOBS_BUDGET, true);
        });
    });
    if let Err(error) = spawned {
        WARM_DRIVER_BLOBS_SPAWNED.store(false, Release);
        tracing::debug!(%error, "driver blobs: could not spawn background warm thread");
        return false;
    }
    true
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod w9_blobs_tests {
    use super::*;

    #[test]
    fn device_lost_code_on_living_device_becomes_ordinary_refusal() {
        use windows::Win32::Foundation::E_FAIL;
        for code in [
            DXGI_ERROR_DRIVER_INTERNAL_ERROR,
            DXGI_ERROR_DEVICE_HUNG,
            DXGI_ERROR_DEVICE_RESET,
        ] {
            let asked = std::cell::Cell::new(false);
            let refused = creation_failure(code.into(), || {
                asked.set(true);
                Ok(())
            });
            assert!(asked.get(), "{code:?}: must query GetDeviceRemovedReason");
            assert_eq!(refused.code(), E_FAIL);
            assert!(!device_lost(refused.code()));

            let gone = creation_failure(code.into(), || Err(DXGI_ERROR_DEVICE_REMOVED.into()));
            assert_eq!(gone.code(), DXGI_ERROR_DEVICE_REMOVED);

            let unknown = creation_failure(code.into(), || Err(E_FAIL.into()));
            assert_eq!(unknown.code(), code);
        }
        // `DXGI_ERROR_DEVICE_REMOVED` is taken directly without querying the device.
        let asked = std::cell::Cell::new(false);
        let removed = creation_failure(DXGI_ERROR_DEVICE_REMOVED.into(), || {
            asked.set(true);
            Ok(())
        });
        assert!(!asked.get());
        assert_eq!(removed.code(), DXGI_ERROR_DEVICE_REMOVED);
    }

    #[cfg(windows)]
    fn hold_exclusive(path: &Path) -> std::fs::File {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().read(true).share_mode(0).open(path).unwrap()
    }

    #[cfg(windows)]
    #[test]
    fn place_handles_held_existing_blob_replacement_and_transient_hold() {
        let dir = std::env::temp_dir().join(format!("larp-blobs-place-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Held existing valid (> HEADER byte) file + !replace -> Placed::There, tmp removed.
        let path = dir.join("blob1");
        let tmp = dir.join("blob1.tmp");
        let theirs = vec![b't'; HEADER + 8];
        std::fs::write(&path, &theirs).unwrap();
        std::fs::write(&tmp, b"mine").unwrap();
        let holder = hold_exclusive(&path);
        let mut waits = Vec::new();
        assert_eq!(place(&tmp, &path, false, |d| waits.push(d)).unwrap(), Placed::There);
        assert_eq!(
            waits,
            [Duration::from_millis(25), Duration::from_millis(50), Duration::from_millis(100)]
        );
        drop(holder);
        assert!(!tmp.exists());
        assert_eq!(std::fs::read(&path).unwrap(), theirs);

        // Held file + replace=true -> Err, tmp removed, original preserved.
        std::fs::write(&tmp, b"new").unwrap();
        let holder = hold_exclusive(&path);
        assert!(place(&tmp, &path, true, |_| ()).is_err());
        drop(holder);
        assert!(!tmp.exists());
        assert_eq!(std::fs::read(&path).unwrap(), theirs);

        // Transient hold released on first retry -> Placed::Renamed.
        std::fs::write(&tmp, b"fresh").unwrap();
        let mut holder = Some(hold_exclusive(&path));
        assert_eq!(place(&tmp, &path, true, |_| drop(holder.take())).unwrap(), Placed::Renamed);
        assert!(!tmp.exists());
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh");

        // Empty or truncated (<= HEADER) held file is never accepted as Placed::There.
        let empty = dir.join("empty");
        let empty_tmp = dir.join("empty.tmp");
        std::fs::write(&empty, b"").unwrap();
        std::fs::write(&empty_tmp, b"data").unwrap();
        let holder = hold_exclusive(&empty);
        assert!(place(&empty_tmp, &empty, false, |_| ()).is_err());
        drop(holder);

        let trunc = dir.join("trunc");
        let trunc_tmp = dir.join("trunc.tmp");
        std::fs::write(&trunc, vec![b'x'; HEADER]).unwrap();
        std::fs::write(&trunc_tmp, b"data").unwrap();
        let holder = hold_exclusive(&trunc);
        assert!(place(&trunc_tmp, &trunc, false, |_| ()).is_err());
        drop(holder);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn intel_igc_concurrency_scales_with_ram_and_leaves_foreground_slot() {
        assert_eq!(intel_igc_limit_for(Some(8)), 3);
        assert_eq!(intel_igc_limit_for(Some(16)), 3);
        assert_eq!(intel_igc_limit_for(Some(24)), 4);
        assert_eq!(intel_igc_limit_for(Some(32)), INTEL_IGC_LIMIT);
        assert_eq!(intel_igc_limit_for(None), INTEL_IGC_LIMIT);
        assert_eq!(igc_background_limit(6, false), 5);
        assert_eq!(igc_background_limit(6, true), 6);
        assert_eq!(igc_background_limit(3, false), 2);
        assert_eq!(igc_background_limit(1, false), 1);

        assert_eq!(parse_warm_driver_blobs_mode(None), WarmDriverBlobsMode::Early);
        assert_eq!(parse_warm_driver_blobs_mode(Some("all")), WarmDriverBlobsMode::All);
        assert_eq!(parse_warm_driver_blobs_mode(Some("0")), WarmDriverBlobsMode::Off);
        let m1 = warm_driver_blobs_mark(Path::new("larp.exe"), 1024, 100, "blobs-a");
        let m2 = warm_driver_blobs_mark(Path::new("larp.exe"), 1024, 101, "blobs-a");
        assert_eq!(m1.len(), 16);
        assert_ne!(m1, m2);
    }

    #[test]
    fn warm_driver_blobs_is_resumable_bounded_and_matches_mark_ledger() {
        assert_eq!(WARM_DRIVER_BLOBS_BUDGET, Duration::from_secs(120));
        let key_hex = "0123456789abcdef0123456789abcdef";
        assert_eq!(format_blob_key(&parse_blob_key(key_hex).unwrap()), key_hex);

        let dir = std::env::temp_dir().join(format!(
            "larp-warm-driver-blobs-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let mark = warm_driver_blobs_mark(Path::new("larp.exe"), 2048, 42, "blobs-a");
        let other = warm_driver_blobs_mark(Path::new("larp.exe"), 2048, 43, "blobs-a");

        // Off mode returns immediately without touching disk.
        let off = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::Off,
            5,
            WARM_DRIVER_BLOBS_BUDGET,
            || Duration::ZERO,
            || false,
            |_| panic!("off mode must not run"),
        );
        assert_eq!(off.status, WarmDriverBlobsStatus::Off);
        assert!(!dir.exists());

        // Ledger rules: early satisfies Early only, all satisfies both, 2 non-interrupt failures give up.
        assert_eq!(warm_driver_blobs_due("", &mark, WarmDriverBlobsMode::Early), WarmDriverBlobsDue::Due);
        assert_eq!(warm_driver_blobs_due(&format!("{mark} early # ok\n"), &mark, WarmDriverBlobsMode::Early), WarmDriverBlobsDue::Done("early"));
        assert_eq!(warm_driver_blobs_due(&format!("{mark} early\n"), &mark, WarmDriverBlobsMode::All), WarmDriverBlobsDue::Due);
        assert_eq!(warm_driver_blobs_due(&format!("{mark} all\n"), &mark, WarmDriverBlobsMode::All), WarmDriverBlobsDue::Done("all"));
        let fail = format!("{mark} failed exit code: 0xc0000005\n");
        let intr = format!("{mark} failed exit code: 0xc000013a\n");
        assert_eq!(warm_driver_blobs_due(&format!("{fail}{intr}"), &mark, WarmDriverBlobsMode::Early), WarmDriverBlobsDue::Due);
        assert_eq!(warm_driver_blobs_due(&format!("{fail}{fail}"), &mark, WarmDriverBlobsMode::Early), WarmDriverBlobsDue::GaveUp);

        // Pass 1: hits 120 s budget after 2 items and writes cursor = 2.
        let mut seen = Vec::new();
        let fake_secs = std::cell::Cell::new(0u64);
        let r1 = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::Early,
            5,
            Duration::from_secs(120),
            || Duration::from_secs(fake_secs.get()),
            || false,
            |i| {
                seen.push(i);
                if seen.len() == 2 {
                    fake_secs.set(120);
                }
                true
            },
        );
        assert_eq!(r1.status, WarmDriverBlobsStatus::BudgetReached);
        assert_eq!((r1.resumed_from, r1.cursor, r1.warmed, r1.total), (0, 2, 2, 5));
        assert!(dir.join(WARM_DRIVER_BLOBS_CURSOR_FILE).is_file());
        assert!(!dir.join(WARM_DRIVER_BLOBS_MARK_FILE).exists());

        // Pass 2: resumes at 2, stops on interruption before item 4.
        let ran = std::cell::Cell::new(0usize);
        let r2 = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::Early,
            5,
            Duration::from_secs(120),
            || Duration::ZERO,
            || ran.get() == 2,
            |i| {
                seen.push(i);
                ran.set(ran.get() + 1);
                i.is_multiple_of(2)
            },
        );
        assert_eq!(r2.status, WarmDriverBlobsStatus::Interrupted);
        assert_eq!((r2.resumed_from, r2.cursor, r2.warmed, r2.skipped), (2, 4, 1, 1));

        // Different mark ignores the stale cursor and starts from 0.
        assert_eq!(read_warm_cursor(&dir, &other, "early"), 0);

        // Pass 3: resumes at 4, finishes, appends mark, clears cursor.
        let r3 = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::Early,
            5,
            Duration::from_secs(120),
            || Duration::ZERO,
            || false,
            |i| {
                seen.push(i);
                true
            },
        );
        assert_eq!(r3.status, WarmDriverBlobsStatus::Completed);
        assert_eq!((r3.resumed_from, r3.cursor, r3.warmed), (4, 5, 1));
        assert_eq!(seen, [0, 1, 2, 3, 4]);
        assert!(!dir.join(WARM_DRIVER_BLOBS_CURSOR_FILE).exists());
        assert!(std::fs::read_to_string(dir.join(WARM_DRIVER_BLOBS_MARK_FILE)).unwrap().contains(&format!("{mark} early")));

        // Pass 4: Early is already done, All still runs from 0 and writes `all`.
        let r4 = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::Early,
            5,
            Duration::from_secs(120),
            || Duration::ZERO,
            || false,
            |_| panic!("already done"),
        );
        assert_eq!(r4.status, WarmDriverBlobsStatus::AlreadyDone);

        let r5 = run_warm_driver_blobs_loop(
            &dir,
            &mark,
            WarmDriverBlobsMode::All,
            2,
            Duration::from_secs(120),
            || Duration::ZERO,
            || false,
            |_| true,
        );
        assert_eq!(r5.status, WarmDriverBlobsStatus::Completed);
        assert_eq!(r5.warmed, 2);
        assert!(std::fs::read_to_string(dir.join(WARM_DRIVER_BLOBS_MARK_FILE)).unwrap().contains(&format!("{mark} all")));

        // Public wrapper never panics regardless of whether a sibling test
        // initialized the process-global store (`DIR` / `WINDOWS_IDENTITY`).
        let probe = warm_driver_blobs(None, Duration::ZERO);
        assert_eq!(probe.mode, warm_driver_blobs_mode());
        if DIR.get().is_none() || (!crate::host::on_wine() && WINDOWS_IDENTITY.get().is_none()) {
            assert!(matches!(probe.status, WarmDriverBlobsStatus::Off | WarmDriverBlobsStatus::Unavailable));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod w11_blobs_tests {
    use super::*;

    #[test]
    fn renderdoc_scope_mode_and_shard_pruning_isolate_plain_cache() {
        assert_eq!(native_scope_mode(false, false), "plain");
        assert_eq!(native_scope_mode(true, false), "pix");
        assert_eq!(native_scope_mode(false, true), "rdoc");
        assert_eq!(native_scope_mode(true, true), "pix-rdoc");

        let root = Path::new("cache-root");
        let id_plain = WindowsIdentity { adapter: [0x11; 32], driver: 0x1234, pix: false, sdk: 620 };
        let id_pix = WindowsIdentity { pix: true, ..id_plain };
        let plain_dir = scope_entries_dir(root, &Scope::NativeWindows(Some(id_plain)), false).unwrap();
        let rdoc_dir = scope_entries_dir(root, &Scope::NativeWindows(Some(id_plain)), true).unwrap();
        let pix_dir = scope_entries_dir(root, &Scope::NativeWindows(Some(id_pix)), false).unwrap();
        let pix_rdoc_dir = scope_entries_dir(root, &Scope::NativeWindows(Some(id_pix)), true).unwrap();
        assert!(plain_dir.to_string_lossy().ends_with("-plain-sdk620"));
        assert!(rdoc_dir.to_string_lossy().ends_with("-rdoc-sdk620"));
        assert!(pix_dir.to_string_lossy().ends_with("-pix-sdk620"));
        assert!(pix_rdoc_dir.to_string_lossy().ends_with("-pix-rdoc-sdk620"));
        assert_ne!(plain_dir, rdoc_dir);
        assert_ne!(pix_dir, pix_rdoc_dir);
        assert_eq!(scope_entries_dir(root, &Scope::NativeWindows(None), true), None);

        assert_eq!(
            scope_entries_dir(root, &Scope::Wine { pix: false, vkd3d: None }, false),
            Some(root.join("blobs"))
        );
        assert_eq!(
            scope_entries_dir(root, &Scope::Wine { pix: false, vkd3d: Some("abc") }, false),
            Some(root.join("blobs-abc"))
        );
        assert_eq!(
            scope_entries_dir(root, &Scope::Wine { pix: false, vkd3d: Some("abc") }, true),
            Some(root.join("blobs-rdoc"))
        );
        assert_eq!(
            scope_entries_dir(root, &Scope::Wine { pix: true, vkd3d: None }, false),
            Some(root.join("blobs-pix"))
        );
        assert_eq!(
            scope_entries_dir(root, &Scope::Wine { pix: true, vkd3d: Some("abc") }, true),
            Some(root.join("blobs-pix-rdoc"))
        );

        assert!(should_prune_failed_lib_shard(false));
        assert!(!should_prune_failed_lib_shard(true));

        let store_plain = Store::new_with_options(root, Scope::NativeWindows(Some(id_plain)), false, false);
        let store_rdoc = Store::new_with_options(root, Scope::NativeWindows(Some(id_plain)), false, true);
        assert_ne!(store_plain.entries, store_rdoc.entries);
    }

    #[test]
    fn legacy_compat_scope_is_identical_at_zero_and_isolated_when_nonzero() {
        let root = Path::new("cache-root");
        let id = WindowsIdentity { adapter: [0x22; 32], driver: 0x5678, pix: false, sdk: 620 };
        let native = scope_entries_dir_for_legacy(root, &Scope::NativeWindows(Some(id)), false, 0).unwrap();
        let baseline = native_scope_dir(root, id, false);
        assert_eq!(native, baseline, "mask == 0 must stay byte-for-byte identical");

        let fast = scope_entries_dir_for_legacy(root, &Scope::NativeWindows(Some(id)), false, 0x0f).unwrap();
        let exact = scope_entries_dir_for_legacy(root, &Scope::NativeWindows(Some(id)), false, 0x1f).unwrap();
        let rt_only = scope_entries_dir_for_legacy(root, &Scope::NativeWindows(Some(id)), false, 0x04).unwrap();
        assert_ne!(fast, native);
        assert_ne!(exact, fast);
        assert_ne!(rt_only, native);
        assert!(fast.to_string_lossy().ends_with("-plain-sdk620-compat0f"));
        assert!(exact.to_string_lossy().ends_with("-plain-sdk620-compat1f"));
        assert!(rt_only.to_string_lossy().ends_with("-plain-sdk620-compat04"));
        assert_eq!(
            scope_entries_dir_for_legacy(root, &Scope::Wine { pix: false, vkd3d: None }, false, 0),
            Some(root.join("blobs"))
        );
        assert_eq!(
            scope_entries_dir_for_legacy(root, &Scope::Wine { pix: false, vkd3d: None }, false, 0x07),
            Some(root.join("blobs-compat07"))
        );
    }

    #[test]
    fn blocked_windows_blob_read_returns_locked_and_recovers_after_unlock() {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;

        let dir = temp_dir("locked-blob");
        let name = "ab0123456789abcdef0123456789abcd";
        let path = path_of(&dir, name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let payload = b"valid-blob-payload";
        let mut bytes = Vec::with_capacity(HEADER + payload.len());
        bytes.extend_from_slice(TAG);
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&blake3::hash(payload).as_bytes()[..16]);
        bytes.extend_from_slice(payload);
        std::fs::File::create(&path).unwrap().write_all(&bytes).unwrap();

        let store = Store {
            entries: Some(dir.clone()),
            pack: None,
            lib_vault: OnceLock::new(),
            pending: Arc::default(),
            pending_count: Arc::new(AtomicUsize::new(0)),
            disk_index: OnceLock::new(),
        };

        // Hold an exclusive Windows handle (`share_mode(0)`) to induce ERROR_SHARING_VIOLATION.
        let lock = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&path)
            .expect("open exclusive lock");
        assert!(matches!(read(&store, name), Found::Locked));
        drop(lock);
        assert!(matches!(read(&store, name), Found::Blob(b) if b.as_slice() == payload));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp_dir(label: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Relaxed);
        let dir = std::env::temp_dir().join(format!("larp-w11-blobs-{label}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn pack_vault_lock_contention_falls_back_to_read_only() {
        let dir = temp_dir("pack-lock");
        let first = PackVault::open(&dir);
        assert!(!dir.exists(), "open must not create missing dir eagerly");
        assert!(!first.is_read_only());

        let k1 = [0x11u8; 16];
        let k2 = [0x22u8; 16];
        assert!(first.append(k1, b"blob-one", false).unwrap());
        first.flush_index();
        assert!(dir.join(PACK_LOCK_FILE).exists());

        let second = PackVault::open(&dir);
        assert!(second.is_read_only(), "contended handle must fall back to shard writer");
        assert_eq!(second.packfile_index_hits.load(Relaxed), 1);
        match second.read(&k1) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"blob-one"),
            _ => panic!("contended handle must still read existing packed blob"),
        }
        let idx_before = std::fs::read(dir.join(PACK_IDX_FILE)).unwrap();
        let pack_len_before = std::fs::metadata(dir.join(PACK_FILE)).unwrap().len();
        assert!(second.append(k2, b"via-shard", false).unwrap());
        assert_eq!(second.packfile_shard_writes.load(Relaxed), 1);
        assert!(second.contains(&k2));
        match second.read(&k2) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"via-shard"),
            _ => panic!("contended handle must read its own shard write"),
        }
        assert!(!second.flush_index_with(|_| panic!("read-only flush must not sync")).unwrap());
        assert_eq!(std::fs::read(dir.join(PACK_IDX_FILE)).unwrap(), idx_before);
        assert_eq!(std::fs::metadata(dir.join(PACK_FILE)).unwrap().len(), pack_len_before);
        let shard_files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with(PACK_SHARD_PREFIX) && n.ends_with(PACK_SHARD_SUFFIX))
            .collect();
        assert_eq!(shard_files.len(), 1, "expected one .shard-<pid>.bin fallback file");

        drop(second);
        drop(first);

        let third = PackVault::open(&dir);
        assert!(!third.is_read_only(), "lock must be released when owner drops");
        assert_eq!(third.packfile_shard_merged.load(Relaxed), 1);
        match third.read(&k1) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"blob-one"),
            _ => panic!("merged vault must preserve k1"),
        }
        match third.read(&k2) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"via-shard"),
            _ => panic!("merged vault must expose k2 from merged shard"),
        }
        let leftover_shards: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with(PACK_SHARD_PREFIX) && n.ends_with(PACK_SHARD_SUFFIX))
            .collect();
        assert!(leftover_shards.is_empty(), "merged shard must be removed");
        drop(third);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_vault_index_outcomes_missing_corrupt_io_error_preserve_cache() {
        let dir = temp_dir("pack-outcomes");
        let vault = PackVault::open(&dir);
        let k1 = [0x41u8; 16];
        let k2 = [0x42u8; 16];
        assert!(vault.append(k1, b"keep-me-one", false).unwrap());
        assert!(vault.append(k2, b"keep-me-two", false).unwrap());
        vault.flush_index();
        drop(vault);

        let idx_path = dir.join(PACK_IDX_FILE);
        let pack_path = dir.join(PACK_FILE);
        let pack_len = std::fs::metadata(&pack_path).unwrap().len();
        let mut out = crate::host::FastMap::default();

        // Missing index
        let missing_path = dir.join("missing.idx");
        assert_eq!(
            PackVault::try_load_index(&missing_path, pack_len, &mut out),
            PackIndexOutcome::Missing
        );

        // Corrupt index (flipped CRC byte)
        let saved_idx = std::fs::read(&idx_path).unwrap();
        let mut bad_crc = saved_idx.clone();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xFF;
        std::fs::write(&idx_path, &bad_crc).unwrap();
        assert_eq!(
            PackVault::try_load_index(&idx_path, pack_len, &mut out),
            PackIndexOutcome::Corrupt
        );

        // Corrupt magic
        let mut bad_magic = saved_idx.clone();
        bad_magic[0] ^= 0xFF;
        std::fs::write(&idx_path, &bad_magic).unwrap();
        assert_eq!(
            PackVault::try_load_index(&idx_path, pack_len, &mut out),
            PackIndexOutcome::Corrupt
        );

        // Reopening with corrupt index preserves cache entries & bumps counter.
        std::fs::write(&idx_path, &bad_crc).unwrap();
        let recovered = PackVault::open(&dir);
        assert_eq!(recovered.packfile_corrupt_preserved.load(Relaxed), 1);
        assert_eq!(recovered.packfile_index_hits.load(Relaxed), 0);
        assert!(dir.join("blobs.pack.idx.corrupt").exists());
        match recovered.read(&k1) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"keep-me-one"),
            _ => panic!("corrupt index must never wipe blobs.pack"),
        }
        match recovered.read(&k2) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"keep-me-two"),
            _ => panic!("corrupt index must recover all verified records"),
        }
        drop(recovered);

        // IoError (directory at idx path) returns IoError and never wipes pack.
        let io_dir = temp_dir("pack-io-err");
        let v2 = PackVault::open(&io_dir);
        assert!(v2.append(k1, b"still-here", false).unwrap());
        v2.flush_index();
        drop(v2);
        let io_idx = io_dir.join(PACK_IDX_FILE);
        std::fs::remove_file(&io_idx).unwrap();
        std::fs::create_dir(&io_idx).unwrap();
        let io_pack_len = std::fs::metadata(io_dir.join(PACK_FILE)).unwrap().len();
        assert_eq!(
            PackVault::try_load_index(&io_idx, io_pack_len, &mut out),
            PackIndexOutcome::IoError
        );
        let reopened_io = PackVault::open(&io_dir);
        assert_eq!(reopened_io.packfile_corrupt_preserved.load(Relaxed), 0);
        assert!(!reopened_io.writer.lock().unwrap().dirty);
        match reopened_io.read(&k1) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"still-here"),
            _ => panic!("IoError must keep blobs.pack readable"),
        }
        drop(reopened_io);
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&io_dir);
    }

    #[test]
    fn pack_vault_concurrent_shard_writes_and_merge() {
        let dir = temp_dir("pack-multi-shard");
        let owner = PackVault::open(&dir);
        let seed = [0x01u8; 16];
        assert!(owner.append(seed, b"owner-seed", false).unwrap());
        owner.flush_index();

        let s1 = PackVault::open(&dir);
        let s2 = PackVault::open(&dir);
        assert!(s1.is_read_only() && s2.is_read_only());

        let t1 = std::thread::spawn(move || {
            for i in 0u8..8 {
                let mut k = [0x10u8; 16];
                k[15] = i;
                assert!(s1.append(k, &[0xA0 + i; 16], false).unwrap());
            }
            assert_eq!(s1.packfile_shard_writes.load(Relaxed), 8);
        });
        let t2 = std::thread::spawn(move || {
            for i in 0u8..8 {
                let mut k = [0x20u8; 16];
                k[15] = i;
                assert!(s2.append(k, &[0xB0 + i; 16], false).unwrap());
            }
            assert_eq!(s2.packfile_shard_writes.load(Relaxed), 8);
        });
        t1.join().unwrap();
        t2.join().unwrap();
        drop(owner);

        let merged = PackVault::open(&dir);
        assert_eq!(merged.packfile_shard_merged.load(Relaxed), 16);
        for i in 0u8..8 {
            let mut k1 = [0x10u8; 16];
            k1[15] = i;
            let mut k2 = [0x20u8; 16];
            k2[15] = i;
            assert!(merged.contains(&k1));
            assert!(merged.contains(&k2));
        }
        drop(merged);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pack_vault_syncs_pack_before_writing_index() {
        let dir = temp_dir("pack-sync");
        let vault = PackVault::open(&dir);
        let k1 = [0x33u8; 16];
        assert!(vault.append(k1, b"durable-payload", false).unwrap());

        let idx_path = dir.join(PACK_IDX_FILE);
        assert!(!idx_path.exists());
        let err = vault.flush_index_with(|_| Err(std::io::Error::other("injected sync failure")));
        assert!(err.is_err());
        assert!(!idx_path.exists(), "failed pack sync must not publish index");
        assert!(vault.writer.lock().unwrap().dirty, "failed pack sync must keep dirty flag");

        let mut synced_before_idx = false;
        let flushed = vault
            .flush_index_with(|file| {
                assert!(!idx_path.exists(), "index must not exist before pack sync_data completes");
                synced_before_idx = true;
                file.sync_data()
            })
            .unwrap();
        assert!(flushed);
        assert!(synced_before_idx);
        assert!(idx_path.exists());
        assert!(!vault.writer.lock().unwrap().dirty);

        drop(vault);
        let reopened = PackVault::open(&dir);
        match reopened.read(&k1) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"durable-payload"),
            _ => panic!("reopened pack must read flushed entry"),
        }
        drop(reopened);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_cached_matches_plain_and_restores_stage_bucket() {
        static ROOT: [u8; 6] = [7, 1, 2, 3, 4, 5];
        static A: [u8; 256] = [0xA5; 256];
        static B: [u8; 19] = [0x5A; 19];
        let places = [9u8, 8, 7];
        let concat = [&ROOT[..], &places[..]].concat();

        let expected = name("graphics", &concat, &[&A, &B], "state-1");
        let expected_bucket = LAST_STAGE_BUCKET.get();
        let sentinel = expected_bucket ^ 0x05;

        LAST_STAGE_BUCKET.set(sentinel);
        assert_eq!(name_root_places("graphics", &ROOT, &places, &[&A, &B], "state-1"), expected);
        assert_eq!(LAST_STAGE_BUCKET.get(), expected_bucket);

        LAST_STAGE_BUCKET.set(sentinel);
        assert_eq!(name_cached("graphics", &ROOT, &places, &[&A, &B], "state-1"), expected);
        assert_eq!(LAST_STAGE_BUCKET.get(), expected_bucket);

        // Cache hit must still restore `LAST_STAGE_BUCKET` after another hash overwrites TLS.
        LAST_STAGE_BUCKET.set(sentinel);
        assert_eq!(name_cached("graphics", &ROOT, &places, &[&A, &B], "state-1"), expected);
        assert_eq!(LAST_STAGE_BUCKET.get(), expected_bucket);

        let expected_2 = name("graphics", &concat, &[&A, &[]], "state-2");
        let bucket_2 = LAST_STAGE_BUCKET.get();
        LAST_STAGE_BUCKET.set(bucket_2 ^ 0x03);
        let a_copy = A.to_vec();
        assert_eq!(name_cached_keyed("graphics", &ROOT, &places, &[(0x1000, &A), (0, &[])], "state-2"), expected_2);
        assert_eq!(LAST_STAGE_BUCKET.get(), bucket_2);
        LAST_STAGE_BUCKET.set(bucket_2 ^ 0x03);
        assert_eq!(
            name_cached_keyed("graphics", &ROOT, &places, &[(0x1000, &a_copy), (0x2000, &[])], "state-2"),
            expected_2
        );
        assert_eq!(LAST_STAGE_BUCKET.get(), bucket_2);
    }

    #[test]
    fn cached_only_reads_persisted_blobs_respects_budget_and_yields() {
        let dir = temp_dir("cached-only");
        let store = Store::new_with_options(&dir, Scope::Wine { pix: false, vkd3d: None }, false, false);
        let entries = store.entries.as_ref().unwrap();
        let key_ok = "0123456789abcdef0123456789abcdef";
        let key_miss = "fedcba9876543210fedcba9876543210";
        let payload = b"hydrated-pso-blob";
        write(entries, key_ok, payload, false);

        // Hit within budget deducts exact payload bytes and never calls cold create.
        let mut limit = 100usize;
        let res = cached_only(&mut limit, || true, || {
            pipeline_in_mode(
                Some(&store),
                key_ok,
                "graphics",
                |blob| {
                    assert_eq!(blob.expect("must supply persisted blob"), payload);
                    Ok(42u32)
                },
                |_| panic!("must not serialize cached blob during hydration"),
                true,
            )
        });
        assert_eq!(res.unwrap(), 42);
        assert_eq!(limit, 100 - payload.len());
        assert!(!is_cached_only());

        // Missing entry yields `Err` and sets `passed_over` without calling `create`.
        let mut limit_miss = 100usize;
        let res_miss = cached_only(&mut limit_miss, || true, || {
            let r = pipeline_in_mode::<u32>(
                Some(&store),
                key_miss,
                "graphics",
                |_| panic!("missing entry must not invoke create"),
                |_| unreachable!(),
                false,
            );
            assert!(passed_over());
            r
        });
        assert!(res_miss.is_err());
        assert_eq!(limit_miss, 100);

        // Oversized entry relative to remaining budget is skipped without creating.
        let mut tiny = payload.len() - 1;
        let res_tiny = cached_only(&mut tiny, || true, || {
            pipeline_in_mode::<u32>(
                Some(&store),
                key_ok,
                "graphics",
                |_| panic!("oversized entry must not invoke create"),
                |_| unreachable!(),
                false,
            )
        });
        assert!(res_tiny.is_err());
        assert_eq!(tiny, payload.len() - 1);

        // Non-idle predicate yields immediately.
        let mut limit_busy = 100usize;
        let res_busy = cached_only(&mut limit_busy, || false, || {
            pipeline_in_mode::<u32>(
                Some(&store),
                key_ok,
                "graphics",
                |_| panic!("non-idle pass must yield before create"),
                |_| unreachable!(),
                false,
            )
        });
        assert!(res_busy.is_err());
        assert_eq!(limit_busy, 100);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn write_test_shard(dir: &Path, id: u64, keys: &[[u8; 16]], payload: &[u8]) -> (PathBuf, PathBuf) {
        std::fs::create_dir_all(dir).unwrap();
        let lib_path = dir.join(format!("shard-{id:04}.lib"));
        let idx_path = dir.join(format!("shard-{id:04}.idx"));
        std::fs::write(&lib_path, payload).unwrap();
        std::fs::write(&idx_path, LibShardVault::write_idx_bytes(keys)).unwrap();
        (lib_path, idx_path)
    }

    #[test]
    fn lib_shard_lazy_open_indexes_without_mmapping_and_isolates_renderdoc_failures() {
        let dir = temp_dir("lib-shard-lazy");
        let k1 = [0x11u8; 16];
        let k2 = [0x22u8; 16];
        let k3 = [0x33u8; 16];
        let (lib1, idx1) = write_test_shard(&dir, 1, &[k1], b"fake-lib-1");
        let (lib2, idx2) = write_test_shard(&dir, 2, &[k2], b"fake-lib-2");
        let (lib_empty, idx_empty) = write_test_shard(&dir, 3, &[k3], b"");
        let bad_lib = dir.join("shard-0004.lib");
        let bad_idx = dir.join("shard-0004.idx");
        std::fs::write(&bad_lib, b"corrupt-lib").unwrap();
        std::fs::write(&bad_idx, b"not-a-valid-idx").unwrap();

        // Under RenderDoc (`prune_on_err = false`): corrupt/empty shards are skipped WITHOUT deleting files.
        let rdoc_vault = LibShardVault::open_indexed(dir.clone(), false);
        assert_eq!(rdoc_vault.sealed.read().unwrap().len(), 2);
        assert!(lib_empty.exists() && idx_empty.exists());
        assert!(bad_lib.exists() && bad_idx.exists());
        for slot in rdoc_vault.sealed.read().unwrap().iter() {
            assert!(slot.loaded.read().unwrap().is_none(), "open_indexed must stay strictly lazy (no mmap)");
            assert_eq!(slot.hits_this_session.load(Relaxed), 0);
            assert_eq!(slot.key_count, 1);
        }

        // Normal open (`prune_on_err = true`): corrupt/empty shards are pruned, valid shards stay lazy.
        let vault = LibShardVault::open_indexed(dir.clone(), true);
        assert_eq!(vault.sealed.read().unwrap().len(), 2);
        assert!(!lib_empty.exists() && !idx_empty.exists());
        assert!(!bad_lib.exists() && !bad_idx.exists());
        assert!(vault.contains(&k1));
        assert!(vault.contains(&k2));
        assert!(!vault.contains(&k3));
        assert_eq!(vault.indexed_key_count(), 2);
        // Active-key shard filter returns ONLY shard owning k2 (not all shards!).
        assert_eq!(vault.shard_indices_for_keys(&[k2]), vec![1]);
        assert_eq!(vault.shard_indices_for_keys(&[k3]), Vec::<usize>::new());

        // Simulating lazy-load failure with `remove_files = false` (RenderDoc / device-lost):
        // marks slot failed so `contains` returns false, while preserving disk files.
        let slot0 = vault.sealed.read().unwrap()[0].clone();
        LibShardVault::mark_slot_failed(&slot0, false);
        assert!(!vault.contains(&k1));
        assert!(lib1.exists() && idx1.exists());
        assert_eq!(vault.shard_indices_for_keys(&[k1, k2]), vec![1]);

        // Simulating lazy-load failure with `remove_files = true`: removes both .lib and .idx.
        let slot1 = vault.sealed.read().unwrap()[1].clone();
        LibShardVault::mark_slot_failed(&slot1, true);
        assert!(!vault.contains(&k2));
        assert!(!lib2.exists() && !idx2.exists());
        assert!(vault.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lib_shard_blob_validation_rejects_empty_and_zero_tail_headers() {
        assert!(!is_valid_lib_shard_blob(b""));
        assert!(!is_valid_lib_shard_blob(&[0xAAu8; 16]));
        // Exact 848-byte empty PipelineLibrary1 signature seen under PIX hook:
        // 16-byte GUID followed by 832 zero bytes.
        let mut header_848 = vec![0u8; 848];
        header_848[..16].copy_from_slice(&[
            0x9d, 0x5b, 0xf5, 0x86, 0x86, 0x14, 0x84, 0x4f,
            0xbd, 0x99, 0x49, 0x27, 0x76, 0x1e, 0xc8, 0xe8,
        ]);
        assert!(!is_valid_lib_shard_blob(&header_848));
        assert!(!is_valid_lib_shard_blob(&vec![0u8; 1024]));

        let mut small_nonzero = header_848.clone();
        small_nonzero[16] = 1;
        assert!(is_valid_lib_shard_blob(&small_nonzero));
        assert!(is_valid_lib_shard_blob(&vec![0u8; 1025]));
    }

    #[test]
    fn lib_shard_epoch_ledger_and_gc_plan_preserve_active_and_previous_sessions() {
        const MIB: u64 = 1 << 20;
        let dir = temp_dir("lib-shard-epoch");
        std::fs::create_dir_all(&dir).unwrap();
        let ledger_path = dir.join(LIB_EPOCH_FILE);

        // Session 1 (`maxfps`): shard 1 hit, shards 2..=5 untouched; total = 1200 MiB > 1024 MiB budget.
        // Shard 2 (0-manifest, lowest id) must be budget-evicted before shard 3 (in manifest) or shard 4 (newer id).
        let s1_shards = [
            ShardGcInfo { id: 1, len: 300 * MIB, key_count: 100, hits_this_session: 100, in_active_manifest: true },
            ShardGcInfo { id: 2, len: 250 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: false },
            ShardGcInfo { id: 3, len: 300 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: true },
            ShardGcInfo { id: 4, len: 200 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: false },
            ShardGcInfo { id: 5, len: 150 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: true },
        ];
        const TEST_STALE_SESSIONS: u64 = 2;
        const TEST_BUDGET_BYTES: u64 = 1024 * MIB;
        let p1 = plan_shard_gc(&ShardEpochLedger::default(), &s1_shards, TEST_STALE_SESSIONS, TEST_BUDGET_BYTES);
        assert_eq!(p1.next_ledger.session_seq, 1);
        assert_eq!(p1.pruned_by_age, 0, "first session must not age-prune untouched shards");
        assert_eq!(p1.pruned_by_budget, 1);
        assert_eq!(p1.pruned_by_sparse, 0);
        assert_eq!(p1.prune_ids, vec![2], "budget eviction picks 0-manifest oldest shard first");
        assert_eq!(p1.next_ledger.last_hit.get(&1), Some(&1));
        assert_eq!(p1.next_ledger.last_hit.get(&3), Some(&0));

        // Roundtrip ledger persistence + tamper rejection.
        p1.next_ledger.write(&ledger_path).unwrap();
        assert_eq!(ShardEpochLedger::read(&ledger_path), p1.next_ledger);
        let mut bad = std::fs::read(&ledger_path).unwrap();
        bad[LIB_EPOCH_HDR] ^= 0xFF;
        assert!(ShardEpochLedger::decode(&bad).is_none());

        // Session 2 (`1440p` preset switch): shard 3 hit, shard 1 (hit in Session 1) NOT hit,
        // shards 4 & 5 untouched for 2 sessions -> shard 1 PROTECTED (prev session), shard 3 PROTECTED (curr),
        // shards 4 & 5 pruned by age!
        let s2_shards = [
            ShardGcInfo { id: 1, len: 300 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: true },
            ShardGcInfo { id: 3, len: 300 * MIB, key_count: 100, hits_this_session: 100, in_active_manifest: true },
            ShardGcInfo { id: 4, len: 200 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: false },
            ShardGcInfo { id: 5, len: 150 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: true },
        ];
        let p2 = plan_shard_gc(&p1.next_ledger, &s2_shards, TEST_STALE_SESSIONS, TEST_BUDGET_BYTES);
        assert_eq!(p2.next_ledger.session_seq, 2);
        assert_eq!(p2.pruned_by_age, 2);
        assert_eq!(p2.prune_ids, vec![4, 5]);
        assert!(p2.next_ledger.last_hit.contains_key(&1), "previous-session preset shard must survive");
        assert_eq!(p2.next_ledger.last_hit.get(&3), Some(&2));

        // Dense current-session + previous-session shards exceeding budget are never evicted.
        let huge_s2 = [
            ShardGcInfo { id: 1, len: 700 * MIB, key_count: 100, hits_this_session: 0, in_active_manifest: true },
            ShardGcInfo { id: 3, len: 700 * MIB, key_count: 100, hits_this_session: 100, in_active_manifest: true },
        ];
        let p_huge = plan_shard_gc(&p1.next_ledger, &huge_s2, TEST_STALE_SESSIONS, TEST_BUDGET_BYTES);
        assert!(p_huge.prune_ids.is_empty(), "dense current and previous session shards are never evicted");

        // Pass 3 sparse-shard compaction: when total kept bytes still exceed budget, evict
        // sparsest (< 25% live density) shards up to LIB_GC_MAX_SPARSE_EVICT_KEYS live keys/session.
        let sparse_s3 = [
            ShardGcInfo { id: 10, len: 600 * MIB, key_count: 400, hits_this_session: 300, in_active_manifest: true },
            ShardGcInfo { id: 11, len: 300 * MIB, key_count: 400, hits_this_session: 4, in_active_manifest: true },
            ShardGcInfo { id: 12, len: 300 * MIB, key_count: 400, hits_this_session: 80, in_active_manifest: true },
            ShardGcInfo { id: 13, len: 300 * MIB, key_count: 1200, hits_this_session: 260, in_active_manifest: true },
            ShardGcInfo { id: 14, len: 250 * MIB, key_count: 400, hits_this_session: 20, in_active_manifest: true },
        ];
        let p_sparse = plan_shard_gc(&p2.next_ledger, &sparse_s3, TEST_STALE_SESSIONS, TEST_BUDGET_BYTES);
        assert_eq!(p_sparse.pruned_by_age, 0);
        assert_eq!(p_sparse.pruned_by_budget, 0);
        assert_eq!(p_sparse.pruned_by_sparse, 3, "evicts 11 (1%), 14 (5%), 12 (20%) to drop below 1024 MiB");
        assert_eq!(p_sparse.prune_ids, vec![11, 14, 12], "skips dense shard 10 (75%) and over-cap shard 13 (260 hits)");

        // Pass 3 shard-count compaction: even when kept bytes << budget, exceeding `max_shards`
        // compacts the sparsest (< 25%) shards down to `max_shards` while sparing dense shards.
        let many_tiny = [
            ShardGcInfo { id: 20, len: 2 * MIB, key_count: 100, hits_this_session: 80, in_active_manifest: true },
            ShardGcInfo { id: 21, len: 2 * MIB, key_count: 100, hits_this_session: 5, in_active_manifest: true },
            ShardGcInfo { id: 22, len: 2 * MIB, key_count: 100, hits_this_session: 15, in_active_manifest: true },
        ];
        let p_cnt = plan_shard_gc_with_pinned_and_limit(
            &p2.next_ledger,
            &many_tiny,
            &crate::host::FastSet::default(),
            TEST_STALE_SESSIONS,
            TEST_BUDGET_BYTES,
            2,
        );
        assert_eq!(p_cnt.pruned_by_sparse, 1, "only sparsest shard 21 (5%) needed to reach max_shards=2");
        assert_eq!(p_cnt.prune_ids, vec![21]);

        // End-to-end on-disk `prune_stale_shards_with` removes files and persists ledger once.
        let disk_dir = temp_dir("lib-shard-prune-disk");
        let k_keep = [0xAAu8; 16];
        let k_drop = [0xBBu8; 16];
        let (lib_keep, idx_keep) = write_test_shard(&disk_dir, 10, &[k_keep], b"active-shard");
        let (lib_drop, idx_drop) = write_test_shard(&disk_dir, 11, &[k_drop], b"dead-shard-bytes");
        ShardEpochLedger {
            session_seq: 1,
            last_hit: BTreeMap::from([(10, 1), (11, 0)]),
        }
        .write(&disk_dir.join(LIB_EPOCH_FILE))
        .unwrap();
        let vault = LibShardVault::open_indexed(disk_dir.clone(), true);
        vault.sealed.read().unwrap()[0].hits_this_session.store(1, Relaxed);
        let (removed, bytes) = vault.prune_stale_shards_with(
            &crate::host::FastSet::default(),
            TEST_STALE_SESSIONS,
            TEST_BUDGET_BYTES,
        );
        assert_eq!(removed, 1);
        assert_eq!(bytes, b"dead-shard-bytes".len() as u64);
        assert!(lib_keep.exists() && idx_keep.exists());
        assert!(!lib_drop.exists() && !idx_drop.exists());
        assert_eq!(ShardEpochLedger::read(&disk_dir.join(LIB_EPOCH_FILE)).session_seq, 2);
        // Second call in same session is a strict no-op (never double-advances session_seq).
        assert_eq!(
            vault.prune_stale_shards_with(
                &crate::host::FastSet::default(),
                LIB_GC_STALE_SESSIONS,
                LIB_GC_BUDGET_BYTES,
            ),
            (0, 0)
        );
        assert_eq!(ShardEpochLedger::read(&disk_dir.join(LIB_EPOCH_FILE)).session_seq, 2);

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&disk_dir);
    }

    #[test]
    fn lib_shard_pinned_full_catalog_survives_age_budget_and_sparse_gc() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(LIB_GC_STALE_SESSIONS, 12);
        assert_eq!(LIB_GC_BUDGET_BYTES, 8 * GIB);
        assert_eq!(parse_lib_gc_budget_bytes(None), 8 * GIB);
        assert_eq!(parse_lib_gc_budget_bytes(Some("0")), 8 * GIB);
        assert_eq!(parse_lib_gc_budget_bytes(Some("invalid")), 8 * GIB);
        assert_eq!(parse_lib_gc_budget_bytes(Some("12")), 12 * GIB);
        assert_eq!(parse_lib_gc_budget_bytes(Some("128")), 64 * GIB);

        // Full ~94k catalog (~5.3 GiB across shards untouched for 20 sessions)
        // must survive age pruning, budget eviction, and sparse compaction when pinned,
        // while unpinned dead old-build shards are still reclaimed.
        let prev = ShardEpochLedger {
            session_seq: 20,
            last_hit: BTreeMap::from([(1, 1), (2, 1), (3, 1)]),
        };
        let shards = [
            ShardGcInfo { id: 1, len: 3 * GIB, key_count: 400, hits_this_session: 0, in_active_manifest: true },
            ShardGcInfo { id: 2, len: 3 * GIB, key_count: 400, hits_this_session: 10, in_active_manifest: true },
            ShardGcInfo { id: 3, len: 500 * MIB, key_count: 400, hits_this_session: 0, in_active_manifest: false },
        ];
        let pinned = crate::host::FastSet::from_iter([1u64, 2u64]);
        let plan = plan_shard_gc_with_pinned(&prev, &shards, &pinned, LIB_GC_STALE_SESSIONS, 4 * GIB);
        assert_eq!(plan.prune_ids, vec![3]);
        assert!(plan.next_ledger.last_hit.contains_key(&1));
        assert!(plan.next_ledger.last_hit.contains_key(&2));
    }

    #[test]
    fn blobs_legacy_loose_gc_prunes_superseded_and_stale_bounded_respects_kill_switch_and_scopes() {
        assert!(cache_prune_enabled_for(None, None));
        assert!(!cache_prune_enabled_for(Some("0"), None));
        assert!(!cache_prune_enabled_for(Some("off"), None));
        assert!(!cache_prune_enabled_for(None, Some("false")));

        let adapter = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let drv_old = "0000000000000001";
        let drv_new = "0000000000000002";
        assert_eq!(
            parse_windows_scope_dir(&format!("blobs-windows-v1-{adapter}-{drv_new}-pix-rdoc-sdk620")),
            Some((adapter, drv_new, "pix-rdoc", Some("sdk620")))
        );
        assert_eq!(
            parse_windows_scope_dir(&format!("blobs-windows-v1-{adapter}-{drv_new}-rdoc-sdk620")),
            Some((adapter, drv_new, "rdoc", Some("sdk620")))
        );
        assert_eq!(
            parse_windows_scope_dir(&format!("blobs-windows-v1-{adapter}-{drv_new}-plain-sdk0")),
            Some((adapter, drv_new, "plain", Some("sdk0")))
        );
        assert!(parse_windows_scope_dir(&format!("blobs-windows-v1-{adapter}-{drv_new}-bogus-sdk620")).is_none());

        let root = temp_dir("legacy-loose-gc");
        let active_name = format!("blobs-windows-v1-{adapter}-{drv_new}-plain-sdk620");
        let entries = root.join(&active_name);
        std::fs::create_dir_all(&entries).unwrap();

        let k_superseded = "00aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let k_stale = "00bbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let k_manifest = "00cccccccccccccccccccccccccccccc";
        let k_pending = "01dddddddddddddddddddddddddddddd";
        let k_fresh = "01eeeeeeeeeeeeeeeeeeeeeeeeeeeeee";
        let k_empty_bucket = "02ffffffffffffffffffffffffffffff";

        for k in [k_superseded, k_stale, k_manifest, k_pending, k_fresh, k_empty_bucket] {
            write(&entries, k, b"legacy-blob-payload", false);
        }
        // Stale .tmp inside bucket 02.
        let tmp_file = entries.join("02").join("stale.123.tmp");
        std::fs::write(&tmp_file, b"partial").unwrap();

        let now = std::time::SystemTime::now();
        let set_age = |path: &Path, secs: u64| {
            let f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
            f.set_modified(now - Duration::from_secs(secs)).unwrap();
        };
        set_age(&path_of(&entries, k_superseded), 120);
        set_age(&path_of(&entries, k_stale), 72 * 3600);
        set_age(&path_of(&entries, k_manifest), 72 * 3600);
        set_age(&path_of(&entries, k_pending), 72 * 3600);
        set_age(&path_of(&entries, k_fresh), 10);
        set_age(&path_of(&entries, k_empty_bucket), 72 * 3600);
        set_age(&tmp_file, 7200);

        let key_sup = parse_blob_key(k_superseded).unwrap();
        let key_man = parse_blob_key(k_manifest).unwrap();
        let key_pend = parse_blob_key(k_pending).unwrap();

        // Bounded pass (`max_files = 2`): removes at most 2 files and reports `hit_limit = true`.
        let mut removed_batches = Vec::new();
        let s_bounded = prune_legacy_loose_blobs_in(
            &entries,
            now,
            true,
            2,
            LEGACY_LOOSE_SUPERSEDED_MIN_AGE,
            LEGACY_LOOSE_STALE_AGE,
            LEGACY_LOOSE_TMP_AGE,
            |k| *k == key_sup,
            |k| *k == key_pend,
            |k| *k == key_man,
            || false,
            |batch| removed_batches.extend_from_slice(batch),
            || {},
        );
        assert_eq!(s_bounded.removed_files, 2);
        assert!(s_bounded.hit_limit);
        assert_eq!(removed_batches.len(), 2);

        // Full pass cleans remaining eligible stale + tmp files and removes emptied bucket `02`.
        let s_rest = prune_legacy_loose_blobs_in(
            &entries,
            now,
            true,
            100,
            LEGACY_LOOSE_SUPERSEDED_MIN_AGE,
            LEGACY_LOOSE_STALE_AGE,
            LEGACY_LOOSE_TMP_AGE,
            |k| *k == key_sup,
            |k| *k == key_pend,
            |k| *k == key_man,
            || false,
            |_| {},
            || {},
        );
        assert!(!s_rest.hit_limit);
        assert_eq!(s_rest.removed_tmp, 1);
        assert_eq!(s_rest.removed_empty_dirs, 1);
        assert!(!path_of(&entries, k_superseded).exists(), "superseded loose blob removed");
        assert!(!path_of(&entries, k_stale).exists(), "unreferenced aged loose blob removed");
        assert!(!entries.join("02").exists(), "emptied 2-hex bucket removed");
        assert!(path_of(&entries, k_manifest).exists(), "active manifest loose-only blob preserved");
        assert!(path_of(&entries, k_pending).exists(), "pending blob preserved");
        assert!(path_of(&entries, k_fresh).exists(), "fresh loose blob preserved");

        // Clock-skew guard: future mtime aborts immediately without deleting files.
        let f_skew = std::fs::OpenOptions::new()
            .write(true)
            .open(path_of(&entries, k_fresh))
            .unwrap();
        f_skew.set_modified(now + Duration::from_secs(600)).unwrap();
        drop(f_skew);
        let s_skew = prune_legacy_loose_blobs_in(
            &entries,
            now,
            true,
            100,
            Duration::ZERO,
            Duration::ZERO,
            Duration::ZERO,
            |_| true,
            |_| false,
            |_| false,
            || false,
            |_| {},
            || {},
        );
        assert!(s_skew.clock_skew_aborted);
        assert!(path_of(&entries, k_fresh).exists());

        // Obsolete scope dir pruning: removes old-driver `-rdoc` and aged `-plain-sdk0`,
        // while keeping current `-plain-sdk620`, current `-rdoc-sdk620`, and current `-pix-sdk620`.
        let old_rdoc = root.join(format!("blobs-windows-v1-{adapter}-{drv_old}-rdoc-sdk620"));
        let cur_rdoc = root.join(format!("blobs-windows-v1-{adapter}-{drv_new}-rdoc-sdk620"));
        let cur_pix = root.join(format!("blobs-windows-v1-{adapter}-{drv_new}-pix-sdk620"));
        let old_sdk0 = root.join(format!("blobs-windows-v1-{adapter}-{drv_new}-plain-sdk0"));
        for d in [&old_rdoc, &cur_rdoc, &cur_pix, &old_sdk0] {
            std::fs::create_dir_all(d).unwrap();
            std::fs::write(d.join("dummy.bin"), b"data").unwrap();
        }
        // Pass a `now` 72 hours in the future so `old_sdk0` exceeds `LEGACY_LOOSE_STALE_AGE` cleanly.
        let future_now = now + Duration::from_secs(72 * 3600);
        let (r_dirs, r_files, _) = prune_obsolete_windows_scope_dirs_in(
            &root,
            &active_name,
            future_now,
            LEGACY_LOOSE_STALE_AGE,
            100,
            &|| false,
            &mut || {},
        );
        assert_eq!(r_dirs, 2);
        assert_eq!(r_files, 2);
        assert!(!old_rdoc.exists(), "old-driver rdoc scope dir pruned");
        assert!(!old_sdk0.exists(), "aged plain-sdk0 dir pruned");
        assert!(entries.exists(), "active plain-sdk620 preserved");
        assert!(cur_rdoc.exists(), "current-driver rdoc-sdk620 preserved");
        assert!(cur_pix.exists(), "current-driver pix-sdk620 preserved");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn legacy_cold_compile_gate_caps_concurrent_permits_at_three() {
        let gate = ColdCompileGate::new();
        assert!(gate.acquire(0).is_none());

        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let completed = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..12 {
                scope.spawn(|| {
                    let _guard = gate.acquire(super::super::make::LEGACY_COLD_CAP).unwrap();
                    let cur = active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    peak.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(12));
                    active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    completed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                });
            }
        });
        assert_eq!(completed.load(Relaxed), 12);
        assert_eq!(active.load(Relaxed), 0);
        assert!(peak.load(Relaxed) <= super::super::make::LEGACY_COLD_CAP);
        assert_eq!(peak.load(Relaxed), super::super::make::LEGACY_COLD_CAP);
    }

    #[test]
    fn premap_indices_parallel_fans_out_and_counts_loaded() {
        assert_eq!(premap_indices_parallel(&[], 4, |_| true), 0);
        assert_eq!(premap_indices_parallel(&[7], 4, |idx| idx == 7), 1);

        let indices: Vec<usize> = (0..16).collect();
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let loaded = premap_indices_parallel(&indices, 4, |idx| {
            let cur = active.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            peak.fetch_max(cur, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(8));
            active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            idx % 2 == 0
        });
        assert_eq!(loaded, 8);
        assert_eq!(active.load(Relaxed), 0);
        assert!(peak.load(Relaxed) > 1);
        assert!(peak.load(Relaxed) <= 4);
    }

    #[test]
    fn premap_byte_budget_and_filter_respect_ram_cap_failed_and_loaded() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        assert_eq!(premap_byte_budget(None), 512 * MIB);
        assert_eq!(premap_byte_budget(Some(1 * GIB)), 0);
        assert_eq!(premap_byte_budget(Some(2 * GIB)), 0);
        assert_eq!(premap_byte_budget(Some(4 * GIB)), 1 * GIB);
        assert_eq!(premap_byte_budget(Some(10 * GIB)), 4 * GIB);

        // (len_bytes, failed, already_loaded)
        let slots = [
            (200 * MIB, false, true),  // idx 0: already loaded -> skip
            (200 * MIB, true, false),  // idx 1: failed -> skip
            (300 * MIB, false, false), // idx 2: fits (300 / 500)
            (250 * MIB, false, false), // idx 3: exceeds (550 > 500) -> skip
            (200 * MIB, false, false), // idx 4: fits (500 / 500)
        ];
        let picked = filter_premap_shards(&[0, 1, 2, 3, 4], |i| slots.get(i).copied(), 500 * MIB);
        assert_eq!(picked, vec![2, 4]);
        assert!(filter_premap_shards(&[2, 4], |i| slots.get(i).copied(), 0).is_empty());
    }

    #[test]
    fn premap_fallback_selects_all_sealed_shards_largest_first_and_loads_nonzero() {
        // Explicit manifest shards win when non-empty.
        assert_eq!(
            select_premap_shard_indices(vec![2, 5], || panic!("must not scan all")),
            vec![2, 5]
        );
        // Empty manifest (new build/settings boot) falls back to all non-failed sealed shards.
        let dir = std::env::temp_dir().join(format!("larp-premap-fallback-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (id, pad_len) in [(0u64, 64usize), (1u64, 256usize), (2u64, 128usize)] {
            let key = [id as u8 + 1; 16];
            std::fs::write(dir.join(format!("shard-{id:04}.lib")), vec![0xAB; pad_len]).unwrap();
            std::fs::write(
                dir.join(format!("shard-{id:04}.idx")),
                LibShardVault::write_idx_bytes(&[key]),
            )
            .unwrap();
        }
        let vault = LibShardVault::open_indexed(dir.clone(), false);
        assert_eq!(vault.indexed_key_count(), 3);
        // Mark shard idx 2 (id 2, len 128) failed and confirm fallback skips it.
        vault.sealed.read().unwrap()[2].failed.store(true, Release);
        let picked = select_premap_shard_indices(Vec::new(), || vault.all_shard_indices());
        assert_eq!(picked, vec![1, 0]);
        let budget = premap_byte_budget(Some(10 << 30));
        let filtered = {
            let sealed = vault.sealed.read().unwrap();
            filter_premap_shards(
                &picked,
                |idx| {
                    sealed.get(idx).map(|slot| {
                        (
                            slot.len as u64,
                            slot.failed.load(Acquire),
                            slot.loaded.read().unwrap().is_some(),
                        )
                    })
                },
                budget,
            )
        };
        assert_eq!(filtered, vec![1, 0]);
        let premapped = premap_indices_parallel(&filtered, 4, |idx| {
            vault.sealed.read().unwrap().get(idx).is_some()
        });
        assert!(premapped > 0, "expected shards_premapped > 0 on empty-manifest fallback");
        assert_eq!(premapped, 2);
        // Empty-manifest fallback must cap speculative opens at PREMAP_EMPTY_MANIFEST_MAX_SHARDS
        // while keeping exact manifest hits uncapped.
        let many: Vec<usize> = (0..(PREMAP_EMPTY_MANIFEST_MAX_SHARDS + 25)).collect();
        assert_eq!(select_premap_shard_indices(Vec::new(), || many.clone()).len(), PREMAP_EMPTY_MANIFEST_MAX_SHARDS);
        assert_eq!(select_premap_shard_indices(many.clone(), || panic!("must not scan all")).len(), many.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_indexed_parallel_preserves_order_and_prunes_corrupt_idx() {
        let dir = temp_dir("open-indexed-parallel");
        std::fs::create_dir_all(&dir).unwrap();
        let total = 20u64;
        for id in 0..total {
            let key = [id as u8 + 10; 16];
            std::fs::write(dir.join(format!("shard-{id:04}.lib")), vec![0xCD; 64 + id as usize]).unwrap();
            if id == 7 {
                std::fs::write(dir.join(format!("shard-{id:04}.idx")), b"BADIDX").unwrap();
            } else {
                std::fs::write(dir.join(format!("shard-{id:04}.idx")), LibShardVault::write_idx_bytes(&[key])).unwrap();
            }
        }
        let vault = LibShardVault::open_indexed(dir.clone(), true);
        let sealed = vault.sealed.read().unwrap();
        assert_eq!(sealed.len(), (total - 1) as usize);
        assert!(sealed.windows(2).all(|w| w[0].id < w[1].id));
        assert_eq!(vault.indexed_key_count(), (total - 1) as usize);
        assert!(!dir.join("shard-0007.idx").exists());
        assert!(!dir.join("shard-0007.lib").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packvault_counters_track_lookups_hits_loose_fallbacks_and_shard_merges() {
        let root = temp_dir("packvault-telemetry");
        let store = Store::new_with_options(&root, Scope::Wine { pix: false, vkd3d: None }, true, false);
        let entries = store.entries.as_ref().unwrap().clone();
        let pack = store.pack.as_ref().unwrap();

        let k_pack = "11111111111111111111111111111111";
        let k_loose = "22222222222222222222222222222222";
        let k_miss = "33333333333333333333333333333333";
        let k_hyd = "44444444444444444444444444444444";

        // 1. Packed blob hit increments both lookups and hits, zero loose fallbacks.
        let kp = parse_blob_key(k_pack).unwrap();
        assert!(pack.append(kp, b"packed-blob-data", false).unwrap());
        pack.flush_index();
        match read(&store, k_pack) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"packed-blob-data"),
            _ => panic!("expected packed blob hit"),
        }
        assert_eq!(pack.packvault_lookups.load(Relaxed), 1);
        assert_eq!(pack.pack_hits.load(Relaxed), 1);
        assert_eq!(pack.packvault_loose_fallbacks.load(Relaxed), 0);

        // 2. Cold missing blob increments lookups, NOT hits or loose fallbacks.
        assert!(matches!(read(&store, k_miss), Found::Absent));
        assert_eq!(pack.packvault_lookups.load(Relaxed), 2);
        assert_eq!(pack.pack_hits.load(Relaxed), 1);
        assert_eq!(pack.packvault_loose_fallbacks.load(Relaxed), 0);

        // 3. Loose file read fallback increments lookups and loose fallbacks.
        write(&entries, k_loose, b"loose-fallback-data", false);
        match read(&store, k_loose) {
            Found::Blob(b) => assert_eq!(b.as_slice(), b"loose-fallback-data"),
            _ => panic!("expected loose fallback hit"),
        }
        assert_eq!(pack.packvault_lookups.load(Relaxed), 3);
        assert_eq!(pack.pack_hits.load(Relaxed), 1);
        assert_eq!(pack.packvault_loose_fallbacks.load(Relaxed), 1);

        // 4. Streaming hydration loose fallback increments lookups and loose fallbacks.
        write(&entries, k_hyd, b"hydrated-loose-data", false);
        assert!(read_for_hydration(&store, k_hyd, 1024).is_some());
        assert_eq!(pack.packvault_lookups.load(Relaxed), 4);
        assert_eq!(pack.packvault_loose_fallbacks.load(Relaxed), 2);

        // 5. write_packed routes into PackVault (zero loose file created for normal key).
        let k_wp = "55555555555555555555555555555555";
        let kwp = parse_blob_key(k_wp).unwrap();
        write_packed(pack, &entries, kwp, k_wp, b"written-packed", false);
        assert!(pack.contains(&kwp));
        assert!(!path_of(&entries, k_wp).exists());

        // 6. merge_pack_shards consolidates worker shards without mmap once owner drops.
        // Use a dedicated directory so Step 3's async `Job::PackMigrate` Arc clone
        // cannot hold `blobs.pack.lock` across `drop(store)`.
        drop(store);
        let shard_dir = temp_dir("packvault-merge-shards");
        let owner = PackVault::open(&shard_dir);
        let seed = [0x65u8; 16];
        assert!(owner.append(seed, b"owner-seed", false).unwrap());
        owner.flush_index();
        let contended = PackVault::open(&shard_dir);
        assert!(contended.is_read_only());
        let ks = [0x66u8; 16];
        assert!(contended.append(ks, b"precompile-worker-shard", false).unwrap());
        drop(contended);
        drop(owner);

        let before_global = PACKVAULT_SHARDS_MERGED_GLOBAL.load(Relaxed);
        let merged = merge_pack_shards(&shard_dir);
        assert_eq!(merged, 1);
        assert!(PACKVAULT_SHARDS_MERGED_GLOBAL.load(Relaxed) >= before_global + 1);
        assert_eq!(merge_pack_shards(&shard_dir), 0, "second merge finds no leftover shards");

        let reopened = PackVault::open(&shard_dir);
        assert!(reopened.contains(&seed));
        assert!(reopened.contains(&ks));
        assert_eq!(reopened.packfile_index_hits.load(Relaxed), 1);
        drop(reopened);
        let _ = std::fs::remove_dir_all(&shard_dir);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn slow_lib_load_threshold_classifies_cold_driver_stalls() {
        assert!(!is_slow_lib_load(std::time::Duration::ZERO));
        assert!(!is_slow_lib_load(std::time::Duration::from_millis(SLOW_LIB_LOAD_MS - 1)));
        assert!(is_slow_lib_load(std::time::Duration::from_millis(SLOW_LIB_LOAD_MS)));
        assert!(is_slow_lib_load(std::time::Duration::from_millis(SLOW_LIB_LOAD_MS + 1)));
    }

    #[test]
    fn lib_shard_refused_key_bypasses_dedup_and_newer_shard_wins() {
        let dir = temp_dir("lib-shard-refused-replace");
        let k_refused = [0xA1u8; 16];
        let k_clean = [0xB2u8; 16];
        let k_new = [0xC3u8; 16];
        let (lib1, idx1) = write_test_shard(&dir, 1, &[k_refused, k_clean], b"old-shard");
        let vault = LibShardVault::open_indexed(dir.clone(), false);
        assert_eq!(vault.shard_of(&k_refused), Some(0));
        assert_eq!(vault.shard_of(&k_clean), Some(0));
        assert_eq!(vault.lib_refused.load(Relaxed), 0);

        // (c) Non-refused sealed key and duplicate active claim still deduplicate cleanly.
        assert_eq!(vault.claim_store_slot(k_refused), None);
        assert_eq!(vault.claim_store_slot(k_clean), None);
        assert_eq!(vault.claim_store_slot(k_new), Some(false));
        assert_eq!(vault.claim_store_slot(k_new), None);

        // (d) Refusal increments vault + global lib_refused and records HRESULT in REFUSED.
        let global_before = LIB_REFUSED.load(Relaxed);
        let code = 0x80070057u32 as i32; // E_INVALIDARG
        let refused_code_before = REFUSED.lock().unwrap().get(&code).copied().unwrap_or(0);
        vault.record_lib_refusal_code(k_refused, "a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1", 1, code, &"E_INVALIDARG");
        assert_eq!(vault.lib_refused.load(Relaxed), 1);
        assert!(LIB_REFUSED.load(Relaxed) >= global_before + 1);
        assert!(REFUSED.lock().unwrap().get(&code).copied().unwrap_or(0) >= refused_code_before + 1);

        // (a) Refused key bypasses both contains(&key) and claimed[s], and restore_refused
        // keeps it replaceable if active-shard storage fails.
        let s_ref = (k_refused[0] as usize) & (PACK_INDEX_SHARDS - 1);
        vault.claimed[s_ref].write().unwrap().insert(k_refused);
        assert_eq!(vault.claim_store_slot(k_refused), Some(true));
        // Once claimed for replacement, a second concurrent non-refused store dedups.
        assert_eq!(vault.claim_store_slot(k_refused), None);
        // Failed active store restores refusal flag so a later attempt retries.
        vault.restore_refused(k_refused);
        assert_eq!(vault.claim_store_slot(k_refused), Some(true));
        // A non-refused key remains deduplicated.
        assert_eq!(vault.claim_store_slot(k_clean), None);

        // Sealing replacement shard with higher id updates index to newer shard.
        let (lib5, idx5) = write_test_shard(&dir, 5, &[k_refused], b"new-shard-5");
        vault.register_sealed_slot(5, lib5.clone(), idx5.clone(), 11, vec![k_refused]);
        assert_eq!(vault.shard_of(&k_refused), Some(1));
        assert_eq!(vault.sealed.read().unwrap()[1].id, 5);
        assert_eq!(vault.shard_of(&k_clean), Some(0));

        // Out-of-order registration of an older id must not clobber the newer shard id.
        let (lib3, idx3) = write_test_shard(&dir, 3, &[k_refused], b"stale-shard-3");
        vault.register_sealed_slot(3, lib3, idx3, 13, vec![k_refused]);
        assert_eq!(vault.shard_of(&k_refused), Some(1));
        assert_eq!(vault.sealed.read().unwrap()[1].id, 5);

        // (b) Reopening loads shards in ascending id order (1, 3, 5), so shard 5 wins.
        drop(vault);
        let _ = (lib1, idx1, lib5, idx5);
        let reopened = LibShardVault::open_indexed(dir.clone(), false);
        let ref_idx = reopened.shard_of(&k_refused).expect("refused key should be indexed") as usize;
        assert_eq!(reopened.sealed.read().unwrap()[ref_idx].id, 5);
        let clean_idx = reopened.shard_of(&k_clean).expect("clean key should be indexed") as usize;
        assert_eq!(reopened.sealed.read().unwrap()[clean_idx].id, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lib_shard_refusal_counter_tracks_repeated_refusals_across_keys() {
        let dir = temp_dir("lib-shard-refused-count");
        let k1 = [0x12u8; 16];
        let k2 = [0x34u8; 16];
        let _ = write_test_shard(&dir, 1, &[k1, k2], b"shard-data");
        let vault = LibShardVault::open_indexed(dir.clone(), false);
        let code = 0x80004005u32 as i32; // E_FAIL
        vault.record_lib_refusal_code(k1, "1212", 1, code, &"E_FAIL");
        vault.record_lib_refusal_code(k1, "1212", 1, code, &"E_FAIL");
        vault.record_lib_refusal_code(k2, "3434", 1, code, &"E_FAIL");
        assert_eq!(vault.lib_refused.load(Relaxed), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn loose_entry_rejects_zero_byte_and_truncated_files_on_write_and_place() {
        let dir = temp_dir("loose-entry-trunc");
        let name = "0123456789abcdef0123456789abcdef";
        let path = path_of(&dir, name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();

        for len in [0usize, 1, HEADER - 1, HEADER] {
            std::fs::write(&path, vec![0u8; len]).unwrap();
            assert!(!has_valid_loose_entry(&path), "len={len} must be rejected");
            // `write` with `replace = false` must repair truncated/0-byte files.
            write(&dir, name, b"valid-payload", false);
            let repaired = std::fs::read(&path).unwrap();
            assert_eq!(repaired.len(), HEADER + b"valid-payload".len());
            assert_eq!(&repaired[HEADER..], b"valid-payload");
        }

        // Valid (> HEADER) file is kept intact when `replace = false`.
        assert!(has_valid_loose_entry(&path));
        write(&dir, name, b"other-payload", false);
        assert_eq!(&std::fs::read(&path).unwrap()[HEADER..], b"valid-payload");

        // `place` refuses `Placed::There` when existing target is truncated (missing tmp triggers Err).
        let missing_tmp = dir.join("does-not-exist.tmp");
        std::fs::write(&path, vec![0u8; HEADER]).unwrap();
        assert!(place(&missing_tmp, &path, false, |_| {}).is_err());

        // `place` returns `Placed::There` on failed rename when existing target is > HEADER.
        std::fs::write(&path, vec![0u8; HEADER + 1]).unwrap();
        assert!(matches!(
            place(&missing_tmp, &path, false, |_| {}),
            Ok(Placed::There)
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
