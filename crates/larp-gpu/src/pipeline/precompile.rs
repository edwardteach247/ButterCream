//! Offline D3D12 pipeline shard precompiler (`57-larp-more-better`, `W9E+-1`):
//!
//! Works hand-in-hand with `apps/larp/src/precompile.rs` (`ShardRun` fault
//! isolation, LPT bin packing, `LARPPCM1` worker manifests, and `@pc ` worker
//! progress lines):
//! - Parent calls [`probe_scope`], [`hold_scope`], [`plan`], [`Plan::translate`],
//!   and [`ScopeHold::compiled`] to decide which ordinals still need compilation.
//! - Each worker process calls [`work`] with its assigned ordinals, optionally
//!   disabling NVIDIA's driver disk cache (`NvAPI_D3D1x_DisableShaderDiskCache`),
//!   emitting `@pc ` events via [`format_event`], writing compiled blobs into the
//!   scope's disk cache (`blobs::offline_writes`), and recording per-record
//!   markers in a shard file (`precompile-markers.shard-<tag>.bin`).
//! - Faulty ordinals isolated by `ShardRun` are recorded via [`mark_faulty`] so
//!   later precompile runs skip them.
//! - When workers finish, [`ScopeHold::merge`] / [`merge`] compacts all finished
//!   marker shards into `precompile-markers.bin` and [`merge_roots`] atomically
//!   merges each worker's `root-signatures.bin` under `root-signatures.lock`.

#[path = "costs.rs"]
pub(super) mod costs;

use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter3, IDXGIFactory6,
};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};
use windows::core::{Interface, PCSTR, w};

use super::Shader;
use super::blobs::WindowsIdentity;
use super::created::{self, ListedShaders};
use super::host::{GraphicsState, HostPipeline};
use super::roots::{FILE as ROOTS_FILE, TAG as ROOTS_TAG, parse as roots, with_list_lock};

const IDENTITY_DOMAIN: &[u8] = b"larp-precompile-identity-v1\0";
const MARKER_KEY_DOMAIN: &[u8] = b"larp-precompile-record-v4\0";
const MARKER_MAGIC: &[u8; 8] = b"LARPPMK1";
const MARKER_FILE: &str = "precompile-markers.bin";
const MARKER_LOCK: &str = "precompile-markers.lock";
const SHARD_PREFIX: &str = "precompile-markers.shard-";
const SHARD_SUFFIX: &str = ".bin";
const SHARD_TMP_SUFFIX: &str = ".bin.tmp";
const MANIFEST_MAGIC: &[u8; 8] = b"LARPPCM1";
const NVAPI_INITIALIZE: u32 = 0x0150_E828;
const NVAPI_D3D1X_DISABLE_SHADER_DISK_CACHE: u32 = 0xD0CB_CA7D;

static EXPECTED_SDK: AtomicU32 = AtomicU32::new(0);

/// Records the process's Agility SDK version (from `agility::D3D12SDKVersion`)
/// so [`probe_scope`] resolves the exact same `...-sdk<N>` directory before
/// device initialization that workers write into after device initialization.
pub fn set_expected_sdk_version(sdk: u32) {
    EXPECTED_SDK.store(sdk, Ordering::Relaxed);
}

/// Returns `true` when `scope` holds at least one persisted pipeline cache
/// vault (`blobs.pack`, `lib/shard-*.lib`, or a non-empty 2-hex bucket folder)
/// and has no unfinished `.bin.tmp` marker shards.
pub fn scope_has_cache(scope: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(scope) else {
        return false;
    };
    let mut has_data = false;
    for entry in rd.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if name.starts_with(SHARD_PREFIX) && name.ends_with(SHARD_TMP_SUFFIX) {
            return false;
        }
        if name == "blobs.pack" && entry.metadata().is_ok_and(|m| m.is_file() && m.len() > 0) {
            has_data = true;
        } else if name == "lib"
            && let Ok(libs) = std::fs::read_dir(entry.path())
            && libs.flatten().any(|f| {
                f.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("shard-") && n.ends_with(".lib"))
            })
        {
            has_data = true;
        } else if name.len() == 2
            && entry.path().is_dir()
            && std::fs::read_dir(entry.path()).is_ok_and(|mut sub| sub.next().is_some())
        {
            has_data = true;
        }
    }
    has_data
}

/// Initializes the D3D12 host device (if not already live) and returns the
/// exact active blob scope folder used by workers (`...-sdk<N>[-compatXX]`).
pub fn active_scope(pipelines: &Path) -> Result<PathBuf, String> {
    crate::host::host().ok_or("no D3D12 host device")?;
    super::blobs::entries_dir()
        .map(Path::to_path_buf)
        .or_else(|| probe_scope(pipelines))
        .ok_or_else(|| "no native adapter and driver identity".to_owned())
}

/// One recipe of `created-pipelines.bin` selected for offline compilation.
#[derive(Clone, Debug)]
pub struct Planned {
    pub ordinal: u32,
    pub key: String,
    pub primary: String,
    pub weight: u64,
    pub inputs: [u8; 32],
}

/// The recipes selected by [`plan`] along with their resolved shader handles.
pub struct Plan {
    pub records: Vec<Planned>,
    pub listed: usize,
    pub unresolved: usize,
    resolved: Vec<Vec<Arc<Shader>>>,
}

/// Picks, in file order, the recipes of `created-pipelines.bin` whose shaders
/// `created-shaders.bin` holds (with `essential`, only compute/cull/shadow
/// pipelines and pipelines earlier runs drew or quad-masked), at most `limit`.
/// Uses `created-shaders.idx` and `created-pipelines.idx` so filtering skips
/// unreferenced subobject decoding, `GraphicsState` interning, and container
/// re-hashing.
pub fn plan(essential: bool, limit: Option<usize>) -> Result<Plan, String> {
    crate::host::host().ok_or("no D3D12 host device")?;
    if essential && let Some(dir) = super::blobs::dir() {
        created::seed_missing_lists(dir);
    }
    let catalog = created::container_catalog();
    let shd_idx = created::open_shader_index(&catalog);
    let mut stored = ListedShaders::indexed(catalog.bytes(), &shd_idx);
    let pipe_cat = created::pipeline_catalog();
    let pipe_idx = created::open_pipeline_index(&pipe_cat);
    let mut important_raw: HashSet<[u8; 16]> = HashSet::new();
    let mut quads_raw: HashSet<[u8; 16]> = HashSet::new();
    let mut cull_pixels: HashSet<u64> = HashSet::new();
    if essential {
        for k in created::used().into_iter().chain(created::quads()) {
            if let Some(raw) = super::manifest::parse_key16(&k) {
                important_raw.insert(raw);
            }
        }
        for k in created::quads() {
            if let Some(raw) = super::manifest::parse_key16(&k) {
                quads_raw.insert(raw);
            }
        }
        for e in &shd_idx.entries {
            if e.is_cull_pixel() {
                cull_pixels.insert(e.short_hash);
            }
        }
    }
    let mut plan = Plan {
        records: Vec::new(),
        listed: pipe_idx.entries.len(),
        unresolved: 0,
        resolved: Vec::new(),
    };
    let mut programs = HashMap::new();
    for (ord_idx, entry) in pipe_idx.entries.iter().enumerate() {
        if limit.is_some_and(|l| plan.records.len() >= l) {
            break;
        }
        let Some(prepared) = created::prepare_at(pipe_cat.bytes(), entry) else {
            plan.unresolved += 1;
            continue;
        };
        if essential && !entry.is_compute() {
            let mut keep = important_raw.contains(&entry.pipeline_key);
            if !keep && quads_raw.contains(&entry.pipeline_key) {
                keep = important_raw.contains(&super::make::quad_key_bytes(entry.pipeline_key));
            }
            if !keep && !cull_pixels.is_empty() {
                keep = prepared
                    .shaders_slice()
                    .iter()
                    .any(|&(stage, h)| stage == "pixel" && cull_pixels.contains(&h));
            }
            if !keep {
                continue;
            }
        }
        let Some(shaders): Option<Vec<Arc<Shader>>> = prepared
            .shaders_slice()
            .iter()
            .map(|&(stage, hash)| stored.resolve_hash(stage, hash))
            .collect()
        else {
            plan.unresolved += 1;
            continue;
        };
        let key = hex16_string(&entry.pipeline_key);
        plan.records.push(Planned {
            ordinal: ord_idx as u32,
            primary: shaders.first().map(|s| s.hash.clone()).unwrap_or_default(),
            weight: shaders
                .iter()
                .map(|s| s.container_resident_len().max(1) as u64)
                .sum(),
            inputs: recipe_inputs(&shaders, &mut programs),
            key,
        });
        plan.resolved.push(shaders);
    }
    Ok(plan)
}

fn hex16_string(raw: &[u8; 16]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(32);
    for b in raw {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// All shader container hashes referenced by `created-pipelines.bin`.
pub fn named_shaders() -> HashSet<String> {
    let mut named = HashSet::new();
    created::visit_list(|listed| named.extend(listed.shaders.into_iter().map(|(_, hash)| hash)));
    named
}

fn recipe_inputs(
    shaders: &[Arc<Shader>],
    programs: &mut HashMap<*const Shader, [u8; 32]>,
) -> [u8; 32] {
    recipe_digest(shaders.iter().map(|shader| {
        let inputs = *programs
            .entry(Arc::as_ptr(shader))
            .or_insert_with(|| {
                let container = shader.container.get(crate::memman::Kind::Container);
                crate::shader_cache::program_inputs_with_hash(&container, shader.full_hash())
            });
        (shader.stage, inputs)
    }))
}

fn recipe_digest<'a>(programs: impl IntoIterator<Item = (&'a str, [u8; 32])>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for (stage, inputs) in programs {
        hash.update(&(stage.len() as u64).to_le_bytes());
        hash.update(stage.as_bytes());
        hash.update(&inputs);
    }
    *hash.finalize().as_bytes()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Translation {
    pub shaders: usize,
    pub translated: usize,
    pub failed: usize,
    pub quad_variants: usize,
}

impl Plan {
    /// Translates each distinct shader referenced by `indices` once across
    /// `threads` worker threads into the shader cache.
    pub fn translate(&self, indices: &[usize], threads: usize) -> Result<Translation, String> {
        crate::host::host().ok_or("no D3D12 host device")?;
        let quads = created::quads();
        let mut seen = HashSet::new();
        let mut unique: Vec<(&Arc<Shader>, bool)> = Vec::new();
        for &at in indices {
            let quad = self.records.get(at).is_some_and(|r| quads.contains(&r.key));
            for shader in self.resolved.get(at).into_iter().flatten() {
                if seen.insert((Arc::as_ptr(shader), false)) {
                    unique.push((shader, false));
                }
                if quad && seen.insert((Arc::as_ptr(shader), true)) {
                    unique.push((shader, true));
                }
            }
        }
        let next = AtomicUsize::new(0);
        let translated = AtomicUsize::new(0);
        let quad_variants = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..threads.clamp(1, unique.len().max(1)) {
                scope.spawn(|| {
                    while let Some(&(shader, quad)) =
                        unique.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        if quad {
                            if shader.quad_translated().is_some() {
                                quad_variants.fetch_add(1, Ordering::Relaxed);
                            }
                        } else if shader.translated().is_some() {
                            translated.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        let shaders = unique.iter().filter(|(_, quad)| !quad).count();
        let translated = translated.into_inner();
        Ok(Translation {
            shaders,
            translated,
            failed: shaders.saturating_sub(translated),
            quad_variants: quad_variants.into_inner(),
        })
    }
}

/// Computes the exact native Windows scope folder under `pipelines` matching
/// `pipeline::blobs`'s scope naming (`blobs-windows-v1-<adapter>-<driver>-<mode>-sdk<sdk>[-compatXX]`).
pub(crate) fn scope_dir(pipelines: &Path, identity: WindowsIdentity) -> PathBuf {
    super::blobs::scope_dir_with_legacy(
        super::blobs::native_scope_dir(pipelines, identity, super::blobs::renderdoc_loaded()),
        crate::legacy::mask(),
    )
}

/// The blob scope folder under `pipelines` of the active device (when live), or
/// the first high-performance hardware adapter discovered without creating a
/// D3D12 device (using [`set_expected_sdk_version`] to match `sdk<N>`).
pub fn probe_scope(pipelines: &Path) -> Option<PathBuf> {
    if let Some(dir) = super::blobs::entries_dir() {
        return Some(dir.to_path_buf());
    }
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let mut index = 0;
        while let Ok(adapter) = factory.EnumAdapterByGpuPreference::<IDXGIAdapter3>(
            index,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
        ) {
            index += 1;
            let software = adapter
                .GetDesc1()
                .is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
            if software {
                continue;
            }
            let base = crate::host::windows_pipeline_identity(&adapter, false)?;
            let sdk = EXPECTED_SDK.load(Ordering::Relaxed);
            let identity = if sdk != 0 && base.sdk == 0 {
                WindowsIdentity { sdk, ..base }
            } else {
                base
            };
            return Some(scope_dir(pipelines, identity));
        }
        None
    }
}

/// Decodes a binary `LARPPCM1` worker manifest written by `apps/larp/src/precompile.rs`.
pub fn decode_manifest(bytes: &[u8]) -> Option<Vec<u32>> {
    let rest = bytes.strip_prefix(MANIFEST_MAGIC)?;
    let (count, rest) = rest.split_first_chunk::<4>()?;
    let count = u32::from_le_bytes(*count) as usize;
    if rest.len() != count.checked_mul(4)? {
        return None;
    }
    Some(
        rest.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Encodes a binary `LARPPCM1` worker manifest.
pub fn encode_manifest(ordinals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + ordinals.len() * 4);
    out.extend_from_slice(MANIFEST_MAGIC);
    out.extend_from_slice(&(ordinals.len() as u32).to_le_bytes());
    for ordinal in ordinals {
        out.extend_from_slice(&ordinal.to_le_bytes());
    }
    out
}

/// Precompile marker payload: either `Made(blob_names)` (all referenced blobs
/// must exist on disk for the record to count as compiled) or `None` (faulty /
/// skipped recipe recorded so future precompile runs do not re-crash on it).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Marker {
    None,
    Made(Vec<String>),
}

fn encode_marker(marker: &Marker) -> Vec<u8> {
    match marker {
        Marker::None => vec![0u8],
        Marker::Made(names) => {
            let mut out = vec![1u8];
            out.extend_from_slice(&(names.len() as u32).to_le_bytes());
            for name in names {
                out.extend_from_slice(&(name.len() as u32).to_le_bytes());
                out.extend_from_slice(name.as_bytes());
            }
            out
        }
    }
}

fn decode_marker(bytes: &[u8]) -> Option<Marker> {
    let (&tag, mut rest) = bytes.split_first()?;
    match tag {
        0 => rest.is_empty().then_some(Marker::None),
        1 => {
            let (count, after) = rest.split_first_chunk::<4>()?;
            let count = u32::from_le_bytes(*count) as usize;
            rest = after;
            // Bound the capacity hint by what `rest` can hold (each name
            // needs at least a 4-byte length prefix): a corrupt `count`
            // must not abort the process before the loop's checks run.
            let mut names = Vec::with_capacity(count.min(rest.len() / 4));
            for _ in 0..count {
                let (len, after) = rest.split_first_chunk::<4>()?;
                let len = u32::from_le_bytes(*len) as usize;
                let (raw, tail) = after.split_at_checked(len)?;
                names.push(std::str::from_utf8(raw).ok()?.to_owned());
                rest = tail;
            }
            rest.is_empty().then_some(Marker::Made(names))
        }
        _ => None,
    }
}

fn marker_key(identity: &[u8; 32], quad: bool, key: &str, inputs: &[u8; 32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(MARKER_KEY_DOMAIN);
    h.update(identity);
    h.update(&[u8::from(quad)]);
    h.update(inputs);
    h.update(key.as_bytes());
    *h.finalize().as_bytes()
}

fn identity() -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(IDENTITY_DOMAIN);
    hash.update(crate::shader_cache::build_digest());
    hash.update(&crate::shader_replace::identity());
    *hash.finalize().as_bytes()
}

/// On-disk marker file (`LARPPMK1` + repeated `[key: 32B][len: u32][payload][blake3_16]`).
struct MarkerStore {
    entries: HashMap<[u8; 32], Marker>,
    data_bytes: u64,
}

impl MarkerStore {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let mut rest = bytes.strip_prefix(MARKER_MAGIC)?;
        let mut entries = HashMap::new();
        while !rest.is_empty() {
            let (key, after) = rest.split_first_chunk::<32>()?;
            let (len, after) = after.split_first_chunk::<4>()?;
            let len = u32::from_le_bytes(*len) as usize;
            let (payload, after) = after.split_at_checked(len)?;
            let (digest, tail) = after.split_first_chunk::<16>()?;
            let mut h = blake3::Hasher::new();
            h.update(key);
            h.update(&(len as u32).to_le_bytes());
            h.update(payload);
            if h.finalize().as_bytes()[..16] != *digest {
                return None;
            }
            if let Some(marker) = decode_marker(payload) {
                entries.insert(*key, marker);
            }
            rest = tail;
        }
        Some(Self {
            entries,
            data_bytes: bytes.len() as u64,
        })
    }

    fn load_file(path: &Path) -> std::io::Result<Self> {
        match std::fs::read(path) {
            Ok(bytes) if bytes.is_empty() => Ok(Self {
                entries: HashMap::new(),
                data_bytes: 0,
            }),
            Ok(bytes) => Self::parse(&bytes).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("damaged precompile marker store at {}", path.display()),
                )
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                entries: HashMap::new(),
                data_bytes: 0,
            }),
            Err(e) => Err(e),
        }
    }

    fn serialize(&self) -> Vec<u8> {
        let mut out = MARKER_MAGIC.to_vec();
        for (key, marker) in &self.entries {
            append_marker_record(&mut out, key, marker);
        }
        out
    }

    fn save_atomic(&self, path: &Path) -> std::io::Result<u64> {
        let bytes = self.serialize();
        let tmp = path.with_extension(format!(
            "bin.{}-{}.tmp",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let published = publish(&tmp, path, &bytes);
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        published.map(|()| bytes.len() as u64)
    }
}

fn append_marker_record(out: &mut Vec<u8>, key: &[u8; 32], marker: &Marker) {
    let payload = encode_marker(marker);
    let len = (payload.len() as u32).to_le_bytes();
    let mut h = blake3::Hasher::new();
    h.update(key);
    h.update(&len);
    h.update(&payload);
    out.extend_from_slice(key);
    out.extend_from_slice(&len);
    out.extend_from_slice(&payload);
    out.extend_from_slice(&h.finalize().as_bytes()[..16]);
}

/// Exclusive non-blocking OS lock file on `scope/precompile-markers.lock`.
struct ScopeLock {
    file: File,
}

impl ScopeLock {
    fn try_acquire(scope: &Path) -> Result<Self, String> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
        };
        use windows_sys::Win32::System::IO::OVERLAPPED;

        std::fs::create_dir_all(scope).map_err(|e| format!("{}: {e}", scope.display()))?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(scope.join(MARKER_LOCK))
            .map_err(|e| format!("{}: {e}", scope.display()))?;
        let handle = file.as_raw_handle().cast();
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        let ok = unsafe {
            LockFileEx(
                handle,
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut ov,
            )
        };
        if ok == 0 {
            return Err(format!(
                "{} is in use by another process (a running game or precompile); close it and run precompile again",
                scope.display()
            ));
        }
        Ok(Self { file })
    }
}

impl Drop for ScopeLock {
    fn drop(&mut self) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
        use windows_sys::Win32::System::IO::OVERLAPPED;

        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        unsafe {
            let _ = UnlockFileEx(self.file.as_raw_handle().cast(), 0, 1, 0, &mut ov);
        }
    }
}

/// Counts unfinished `.bin.tmp` shards and merges completed `.bin` marker shards
/// inside `scope`.
fn merge_marker_shards(scope: &Path) -> Result<(MarkerStore, Merged), String> {
    let main_path = scope.join(MARKER_FILE);
    let mut store = MarkerStore::load_file(&main_path).unwrap_or(MarkerStore {
        entries: HashMap::new(),
        data_bytes: 0,
    });
    let mut merged = Merged::default();
    let mut to_remove = Vec::new();
    let rd = match std::fs::read_dir(scope) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            merged.entries = store.entries.len();
            merged.data_bytes = store.data_bytes;
            return Ok((store, merged));
        }
        Err(e) => return Err(format!("{}: {e}", scope.display())),
    };
    for entry in rd.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.starts_with(SHARD_PREFIX) {
            continue;
        }
        if name.ends_with(SHARD_TMP_SUFFIX) {
            merged.unmerged_shards += 1;
            continue;
        }
        if !name.ends_with(SHARD_SUFFIX) {
            continue;
        }
        let path = entry.path();
        match MarkerStore::load_file(&path) {
            Ok(shard) => {
                merged.merged_shards += 1;
                merged.merged_records += shard.entries.len();
                store.entries.extend(shard.entries);
                to_remove.push(path);
            }
            Err(_) => {
                merged.unmerged_shards += 1;
            }
        }
    }
    if merged.merged_shards > 0 {
        store.data_bytes = store
            .save_atomic(&main_path)
            .map_err(|e| format!("{}: {e}", main_path.display()))?;
        for path in to_remove {
            if std::fs::remove_file(&path).is_err() {
                merged.unmerged_shards += 1;
            }
        }
    }
    if let Err(error) = super::manifest::merge_shards(scope) {
        tracing::warn!(%error, scope = %scope.display(), "precompile: could not merge warm-manifest shards");
    }
    let pack_merged = super::blobs::merge_pack_shards(scope);
    if pack_merged > 0 {
        tracing::info!(
            merged_records = pack_merged,
            scope = %scope.display(),
            "precompile: merged PackVault worker shards"
        );
    }
    merged.entries = store.entries.len();
    merged.data_bytes = store.data_bytes;
    Ok((store, merged))
}

/// Extracts all 16-byte on-disk blob keys recorded as `Marker::Made(names)` in
/// `scope/precompile-markers.bin` so `LibShardVault` GC pins full offline precompiles
/// even when the active `warm-manifest-v2-<id>.bin` only holds drawn pipelines.
pub(super) fn made_blob_keys(scope: &Path) -> Vec<[u8; 16]> {
    let Ok(store) = MarkerStore::load_file(&scope.join(MARKER_FILE)) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for marker in store.entries.values() {
        if let Marker::Made(names) = marker {
            for name in names {
                if let Some(key) = super::manifest::parse_key16(name) {
                    out.push(key);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Outcome of the post-full-precompile `used`/`dispatched`/`quad` tail re-warm
/// (`ReVIctory ca7681d` / PR `#250`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewarmSummary {
    pub selected: usize,
    pub loaded: usize,
    pub compiled: usize,
    pub missing: usize,
    pub elapsed_ms: u64,
    pub skipped_non_nvidia: bool,
}

const REWARM_TAIL_BUDGET: std::time::Duration = std::time::Duration::from_secs(120);

/// Re-opens `used` / `dispatched` / `quad` PSOs last after a full offline catalog
/// precompile so NVIDIA's LRU driver cache (`D3DSCache`) holds the active playing
/// set rather than the ~86k trailing unused permutations (`ReVIctory ca7681d`).
pub fn rewarm_used(threads: usize) -> Result<RewarmSummary, String> {
    rewarm_used_with_progress(threads, |_, _| {})
}

/// Removes only this process's mapped `NVIDIA\DXCache\<hex>.nvph` after offline
/// precompile finishes so a temporary multi-GiB `.nvph` is not left behind
/// (`B1` / `121-cointosser` `driver::forget`).
pub fn forget_app_nvph() -> u64 {
    crate::drivercache::forget_app_nvph()
}

/// Live progress snapshot reported by [`rewarm_used_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewarmProgress {
    pub done: usize,
    pub total: usize,
    pub loaded: usize,
    pub compiled: usize,
    pub missing: usize,
}

/// Like [`rewarm_used`], invoking `on_progress(done, total)` periodically so
/// CLI/Launcher UIs do not appear stalled during the bounded NVIDIA tail pass.
pub fn rewarm_used_with_progress(
    threads: usize,
    on_progress: impl Fn(usize, usize) + Sync,
) -> Result<RewarmSummary, String> {
    rewarm_used_with_stats(threads, |p| on_progress(p.done, p.total))
}

/// Like [`rewarm_used_with_progress`], also reporting live `loaded` (cache hit),
/// `compiled` (driver miss), and `missing` counts so UIs accurately distinguish
/// cache loads from actual recompilation.
pub fn rewarm_used_with_stats(
    threads: usize,
    on_progress: impl Fn(RewarmProgress) + Sync,
) -> Result<RewarmSummary, String> {
    let host = crate::host::host().ok_or("no D3D12 host device")?;
    if host.adapter_vendor() != Some(0x10DE) {
        return Ok(RewarmSummary { skipped_non_nvidia: true, ..Default::default() });
    }
    let started = std::time::Instant::now();
    let plan = plan(true, None)?;
    if plan.records.is_empty() {
        return Ok(RewarmSummary::default());
    }
    let quads = created::quads();
    let pipe_cat = created::pipeline_catalog();
    let pipe_idx = created::open_pipeline_index(&pipe_cat);
    let graphics_list: Vec<Option<Arc<GraphicsState>>> = plan
        .records
        .iter()
        .map(|rec| {
            pipe_idx
                .entries
                .get(rec.ordinal as usize)
                .and_then(|e| created::prepare_at(pipe_cat.bytes(), e))
                .and_then(|p| p.graphics())
        })
        .collect();
    drop(pipe_idx);
    drop(pipe_cat);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let loaded = AtomicUsize::new(0);
    let compiled = AtomicUsize::new(0);
    let missing = AtomicUsize::new(0);
    let deadline = started + REWARM_TAIL_BUDGET;
    let total = plan.records.len();
    on_progress(RewarmProgress { done: 0, total, ..Default::default() });
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, total.max(1)) {
            s.spawn(|| {
                loop {
                    if std::time::Instant::now() >= deadline {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let (Some(rec), Some(shaders), Some(gfx)) = (
                        plan.records.get(idx),
                        plan.resolved.get(idx),
                        graphics_list.get(idx),
                    ) else {
                        break;
                    };
                    let mut ok = false;
                    let mut from_cache = false;
                    if HostPipeline::new(shaders, gfx.as_deref(), false).is_some() {
                        ok = true;
                        from_cache = super::blobs::last_loaded();
                    }
                    if ok && quads.contains(&rec.key) && gfx.is_some() {
                        let _ = HostPipeline::new(shaders, gfx.as_deref(), true);
                    }
                    if !ok {
                        missing.fetch_add(1, Ordering::Relaxed);
                    } else if from_cache {
                        loaded.fetch_add(1, Ordering::Relaxed);
                    } else {
                        compiled.fetch_add(1, Ordering::Relaxed);
                    }
                    let finished = done.fetch_add(1, Ordering::Relaxed) + 1;
                    if finished == total || finished.is_multiple_of(64) {
                        on_progress(RewarmProgress {
                            done: finished,
                            total,
                            loaded: loaded.load(Ordering::Relaxed),
                            compiled: compiled.load(Ordering::Relaxed),
                            missing: missing.load(Ordering::Relaxed),
                        });
                    }
                }
            });
        }
    });
    let final_done = done.into_inner();
    let final_loaded = loaded.into_inner();
    let final_compiled = compiled.into_inner();
    let final_missing = missing.into_inner();
    if final_done < total {
        on_progress(RewarmProgress {
            done: final_done,
            total,
            loaded: final_loaded,
            compiled: final_compiled,
            missing: final_missing,
        });
    }
    Ok(RewarmSummary {
        selected: total,
        loaded: final_loaded,
        compiled: final_compiled,
        missing: final_missing,
        elapsed_ms: started.elapsed().as_millis() as u64,
        skipped_non_nvidia: false,
    })
}

/// Exclusive ownership of a blob scope for offline precompile coordination.
pub struct ScopeHold {
    scope: PathBuf,
    _lock: ScopeLock,
    store: MarkerStore,
}

/// Takes exclusive ownership of `scope` and merges any finished marker shards;
/// refuses if another process holds `scope` or busy worker shards remain.
pub fn hold_scope(scope: &Path) -> Result<ScopeHold, String> {
    let lock = ScopeLock::try_acquire(scope)?;
    let (store, merged) = merge_marker_shards(scope)?;
    if merged.unmerged_shards > 0 {
        return Err(format!(
            "{} has {} worker shards beside it that are still being written or could not be read; close any program writing them and run precompile again",
            scope.display(),
            merged.unmerged_shards
        ));
    }
    Ok(ScopeHold {
        scope: scope.to_path_buf(),
        _lock: lock,
        store,
    })
}

impl ScopeHold {
    pub fn scope(&self) -> &Path {
        &self.scope
    }

    /// Which of `plan`'s records already have a valid precompile marker whose
    /// referenced blobs exist on disk (or a faulty-skip marker), falling back
    /// to the active-fingerprint `warm-manifest-v2` + `LibShardVault` so PSOs
    /// already compiled during normal gameplay are recognized without needless
    /// recompilation.
    pub fn compiled(&self, plan: &Plan) -> Result<Vec<bool>, String> {
        crate::host::host().ok_or("no D3D12 host device")?;
        let quads = created::quads();
        let records: Vec<(&str, [u8; 32])> = plan
            .records
            .iter()
            .map(|r| (r.key.as_str(), r.inputs))
            .collect();
        let mut done = compiled_in(
            &self.store,
            &identity(),
            &quads,
            &records,
            super::blobs::has_blob_on_disk,
        );
        super::manifest::load();
        let any_manifest_candidates = done
            .iter()
            .enumerate()
            .any(|(i, &hit)| !hit && super::manifest::contains_key(&plan.records[i].key));
        if any_manifest_candidates {
            let pipe_cat = created::pipeline_catalog();
            let pipe_idx = created::open_pipeline_index(&pipe_cat);
            for (i, hit) in done.iter_mut().enumerate() {
                if *hit {
                    continue;
                }
                let rec = &plan.records[i];
                if !super::manifest::contains_key(&rec.key) {
                    continue;
                }
                let Some(shaders) = plan.resolved.get(i) else {
                    continue;
                };
                let gfx = pipe_idx
                    .entries
                    .get(rec.ordinal as usize)
                    .and_then(|e| created::prepare_at(pipe_cat.bytes(), e))
                    .and_then(|p| p.graphics());
                let scope = super::make::entry_scope_for(shaders, gfx.as_deref(), false);
                let base_ok = super::manifest::expected(&rec.key, scope)
                    .is_some_and(|blob| super::blobs::has_blob_on_disk(&blob));
                if !base_ok {
                    continue;
                }
                let quad_ok = if quads.contains(&rec.key) && gfx.is_some() {
                    super::manifest::parse_key16(&rec.key).is_some_and(|raw| {
                        let q_key = hex16_string(&super::make::quad_key_bytes(raw));
                        let q_scope = super::make::entry_scope_for(shaders, gfx.as_deref(), true);
                        super::manifest::expected(&q_key, q_scope)
                            .is_some_and(|blob| super::blobs::has_blob_on_disk(&blob))
                    })
                } else {
                    true
                };
                if quad_ok {
                    *hit = true;
                }
            }
        }
        Ok(done)
    }

    /// Releases the hold and merges all finished worker marker shards beside it.
    pub fn merge(self) -> Result<Merged, String> {
        let scope = self.scope;
        drop(self._lock);
        merge(&scope)
    }
}

fn compiled_in(
    store: &MarkerStore,
    identity: &[u8; 32],
    quads: &HashSet<String>,
    records: &[(&str, [u8; 32])],
    has_blob: impl Fn(&str) -> bool,
) -> Vec<bool> {
    records
        .iter()
        .map(|(key, inputs)| {
            let mk = marker_key(identity, quads.contains(*key), key, inputs);
            match store.entries.get(&mk) {
                Some(Marker::None) => true,
                Some(Marker::Made(blobs)) => {
                    !blobs.is_empty() && blobs.iter().all(|name| has_blob(name))
                }
                None => false,
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Merged {
    pub entries: usize,
    pub merged_shards: usize,
    pub merged_records: usize,
    pub data_bytes: u64,
    /// Shards left beside the store because one was still being written or unreadable.
    pub unmerged_shards: usize,
}

/// Acquires `scope` briefly and merges every finished worker marker shard into
/// `precompile-markers.bin`.
pub fn merge(scope: &Path) -> Result<Merged, String> {
    let _lock = ScopeLock::try_acquire(scope)?;
    let (_, merged) = merge_marker_shards(scope)?;
    Ok(merged)
}

fn shard_paths(scope: &Path, shard: &str) -> (PathBuf, PathBuf) {
    let final_path = scope.join(format!("{SHARD_PREFIX}{shard}{SHARD_SUFFIX}"));
    let tmp_path = scope.join(format!("{SHARD_PREFIX}{shard}{SHARD_TMP_SUFFIX}"));
    (final_path, tmp_path)
}

/// Records `records` that crashed their isolated worker as `Marker::None` in a
/// shard of `scope`, so later precompile runs skip them.
pub fn mark_faulty(scope: &Path, shard: &str, records: &[&Planned]) -> Result<(), String> {
    std::fs::create_dir_all(scope).map_err(|e| format!("{}: {e}", scope.display()))?;
    let id = identity();
    let quads = created::quads();
    let mut bytes = MARKER_MAGIC.to_vec();
    for record in records {
        let mk = marker_key(&id, quads.contains(&record.key), &record.key, &record.inputs);
        append_marker_record(&mut bytes, &mk, &Marker::None);
    }
    let (final_path, tmp_path) = shard_paths(scope, shard);
    let published = publish(&tmp_path, &final_path, &bytes);
    if published.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    published.map_err(|e| format!("{}: {e}", final_path.display()))
}

/// Worker configuration for [`work`].
pub struct Worker<'a> {
    /// Cache's pipelines root directory.
    pub pipelines: &'a Path,
    pub shard: &'a str,
    pub threads: usize,
    pub disable_disk_cache: bool,
}

/// Turns a transient OOM PSO waits before retrying inside [`work`] (`121-cointosser` `ANOTHER_TRY`).
pub(super) const ANOTHER_TRY: usize = 5;

/// Whether a precompile run is safe to stamp as complete (`121-cointosser` `is_whole`).
/// Refuses stamping when any PSO hit transient OOM (`another_time > 0`) or could
/// not be persisted (`not_kept > 0`), or the run did not finish `through` all shards.
#[cfg(test)]
pub(crate) fn is_whole(through: bool, another_time: u64, not_kept: u64) -> bool {
    through && another_time == 0 && not_kept == 0
}

/// Returns `true` for transient OOM / page-file commitment-limit HRESULTs.
#[cfg(test)]
#[inline]
pub(crate) const fn is_transient_oom_hr(hr: u32) -> bool {
    hr == 0x8007_000E || hr == 0x8007_05AF || hr == 1455
}

/// Events emitted by a precompile worker as it progresses (matches
/// `apps/larp/src/precompile.rs::parse_line` via [`format_event`]).
pub enum Event<'a> {
    Scope { scope: &'a Path, shard: &'a Path },
    DiskCache(Result<i32, String>),
    Start(u32),
    Done(u32, bool),
    Shaders { found: u64, translated: u64 },
    Eta { took_ms: u32, left_ms: u32 },
    Oom(u64),
    IoErr(u64),
}

/// Formats `event` into the `@pc ` line protocol parsed by `apps/larp/src/precompile.rs`.
pub fn format_event(event: &Event<'_>) -> String {
    match event {
        Event::Scope { scope, .. } => format!("@pc scope {}", scope.display()),
        Event::DiskCache(Ok(status)) => format!("@pc dxcache status {status}"),
        Event::DiskCache(Err(why)) => format!("@pc dxcache err {why}"),
        Event::Start(ordinal) => format!("@pc start {ordinal}"),
        Event::Done(ordinal, ok) => format!("@pc done {ordinal} {}", u8::from(*ok)),
        Event::Shaders { found, translated } => format!("@pc shaders {found} {translated}"),
        Event::Eta { took_ms, left_ms } => format!("@pc eta {took_ms} {left_ms}"),
        Event::Oom(count) => format!("@pc oom {count}"),
        Event::IoErr(count) => format!("@pc ioerr {count}"),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerSummary {
    pub made: usize,
    pub without: usize,
    pub blobs: u64,
    pub blob_bytes: u64,
    pub markers: u64,
    pub failed_writes: u64,
    pub transient_oom: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    Whole,
    WithoutQuadVariant,
    /// Transient OOM / commitment limit — retry after [`ANOTHER_TRY`] turns.
    Again,
    Nothing,
}

fn marker_for(made: Made, blobs: &[String]) -> Option<Marker> {
    match made {
        Made::Nothing | Made::WithoutQuadVariant | Made::Again => None,
        Made::Whole => (!blobs.is_empty()).then(|| Marker::Made(blobs.to_vec())),
    }
}

/// Compiles the recipes `ordinals` from `created-pipelines.bin` across
/// `worker.threads` threads, persists their D3D12 blobs via `blobs::offline_writes`,
/// and publishes a verified marker shard into the active scope folder.
pub fn work(
    worker: &Worker<'_>,
    ordinals: &[u32],
    report: &(dyn Fn(Event<'_>) + Sync),
) -> Result<WorkerSummary, String> {
    let host = crate::host::host().ok_or("no D3D12 host device")?;
    if worker.disable_disk_cache {
        report(Event::DiskCache(disable_shader_disk_cache(&host.device)));
    }
    super::blobs::offline_writes().map_err(str::to_owned)?;
    super::manifest::load();
    let scope = super::blobs::entries_dir()
        .map(Path::to_path_buf)
        .or_else(|| probe_scope(worker.pipelines))
        .ok_or("no native adapter and driver identity")?;
    std::fs::create_dir_all(&scope).map_err(|e| format!("{}: {e}", scope.display()))?;
    let (shard_path, shard_tmp) = shard_paths(&scope, worker.shard);
    report(Event::Scope {
        scope: &scope,
        shard: &shard_path,
    });

    struct Job {
        key: String,
        key_raw: [u8; 16],
        graphics: Option<Arc<GraphicsState>>,
        shaders: Option<Vec<Arc<Shader>>>,
    }
    let catalog = created::container_catalog();
    let shd_idx = created::open_shader_index(&catalog);
    let mut stored = ListedShaders::indexed(catalog.bytes(), &shd_idx);
    let pipe_cat = created::pipeline_catalog();
    let pipe_idx = created::open_pipeline_index(&pipe_cat);
    let mut jobs: Vec<Option<Job>> = Vec::with_capacity(ordinals.len());
    for &ordinal in ordinals {
        let Some(entry) = pipe_idx.entries.get(ordinal as usize) else {
            jobs.push(None);
            continue;
        };
        let Some(prepared) = created::prepare_at(pipe_cat.bytes(), entry) else {
            jobs.push(None);
            continue;
        };
        let shaders = prepared
            .shaders_slice()
            .iter()
            .map(|&(stage, hash)| stored.resolve_hash(stage, hash))
            .collect();
        let graphics = prepared.graphics();
        jobs.push(Some(Job {
            key: hex16_string(&entry.pipeline_key),
            key_raw: entry.pipeline_key,
            graphics,
            shaders,
        }));
    }

    let quads = created::quads();
    let mut programs = HashMap::new();
    let inputs: Vec<[u8; 32]> = jobs
        .iter()
        .map(|job| {
            let shaders = job.as_ref().and_then(|job| job.shaders.as_deref());
            recipe_inputs(shaders.unwrap_or_default(), &mut programs)
        })
        .collect();

    let id = identity();
    let mut seen_primaries = HashSet::new();
    let raw_turns: Vec<costs::Turn> = (0..ordinals.len())
        .map(|i| {
            let shaders = jobs[i].as_ref().and_then(|j| j.shaders.as_deref()).unwrap_or(&[]);
            let code_bytes: u64 = shaders.iter().map(|s| s.container_resident_len() as u64).sum();
            let whole = ((code_bytes / 1024).clamp(1, u32::MAX as u64)) as u32;
            let primary = jobs[i]
                .as_ref()
                .and_then(|j| j.shaders.as_deref())
                .and_then(|ss| ss.first())
                .map(|s| s.hash.as_str())
                .unwrap_or("");
            let again = !primary.is_empty() && !seen_primaries.insert(primary.to_owned());
            let work = if again { 3 } else { whole.clamp(1, 2_000) };
            costs::Turn {
                i,
                work,
                kind: costs::Kind { again, rest: false },
                whole,
            }
        })
        .collect();
    let turn_order = costs::some_first(raw_turns, &|i| {
        jobs[i]
            .as_ref()
            .and_then(|j| j.shaders.as_deref())
            .and_then(|ss| ss.first())
            .map(|s| s.hash.clone())
            .unwrap_or_default()
    });
    let eta = costs::Costs::of(&turn_order);

    #[derive(Default)]
    struct Scheduler {
        next_idx: usize,
        completed_turns: usize,
        deferred: VecDeque<(usize, usize, u8)>, // (due_turn, turn_pos, retries_done)
        in_flight: usize,
    }
    let sched = std::sync::Mutex::new(Scheduler::default());
    let made_count = AtomicUsize::new(0);
    let transient_oom_count = AtomicU64::new(0);
    let blob_count = AtomicUsize::new(0);
    let records = std::sync::Mutex::new(Vec::<([u8; 32], Marker)>::new());
    let manifest_records = std::sync::Mutex::new(Vec::<([u8; 16], [u8; 16], [u8; 16])>::new());
    // Serializes `@pc start`/`@pc done` emissions and device-removed exit so
    // no peer thread can emit `Event::Done(ord, false)` once the device is lost
    // and hide the culprit ordinal from parent `ShardRun` bisection (W11A-24f).
    let event_lock = std::sync::Mutex::new(());

    std::thread::scope(|s| {
        for _ in 0..worker.threads.clamp(1, jobs.len().max(1)) {
            s.spawn(|| {
                loop {
                    let (turn_pos, retries) = {
                        let mut st = sched.lock().unwrap_or_else(|e| e.into_inner());
                        let due = st
                            .deferred
                            .front()
                            .is_some_and(|&(due_turn, _, _)| due_turn <= st.completed_turns);
                        if due {
                            let (_, pos, r) = st.deferred.pop_front().unwrap();
                            st.in_flight += 1;
                            (pos, r)
                        } else if st.next_idx < turn_order.len() {
                            let pos = st.next_idx;
                            st.next_idx += 1;
                            st.in_flight += 1;
                            (pos, 0)
                        } else if let Some((_, pos, r)) = st.deferred.pop_front() {
                            st.in_flight += 1;
                            (pos, r)
                        } else {
                            break;
                        }
                    };
                    let turn = turn_order[turn_pos];
                    let at = turn.i;
                    let (Some(&ordinal), Some(job), Some(inp)) =
                        (ordinals.get(at), jobs.get(at), inputs.get(at))
                    else {
                        let mut st = sched.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = st.in_flight.saturating_sub(1);
                        st.completed_turns += 1;
                        continue;
                    };
                    {
                        let _guard = event_lock.lock().unwrap_or_else(|e| e.into_inner());
                        report(Event::Start(ordinal));
                    }
                    let began = Instant::now();
                    let (ok, retry_oom) = match job.as_ref() {
                        Some(job) => {
                            let quad = quads.contains(&job.key);
                            let (made, blobs, mf_entries) = job
                                .shaders
                                .as_deref()
                                .map_or((Made::Nothing, Vec::new(), Vec::new()), |shaders| {
                                    make_recording_blobs(shaders, job.graphics.as_deref(), job.key_raw, quad)
                                });
                            if made == Made::Again {
                                (false, true)
                            } else {
                                blob_count.fetch_add(blobs.len(), Ordering::Relaxed);
                                if !mf_entries.is_empty() {
                                    manifest_records
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .extend(mf_entries);
                                }
                                if let Some(marker) = marker_for(made, &blobs) {
                                    let mk = marker_key(&id, quad, &job.key, inp);
                                    records
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner())
                                        .push((mk, marker));
                                    (true, false)
                                } else {
                                    (false, false)
                                }
                            }
                        }
                        None => (false, false),
                    };
                    if retry_oom && retries == 0 {
                        let mut st = sched.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = st.in_flight.saturating_sub(1);
                        let due_turn = st.completed_turns + ANOTHER_TRY;
                        st.deferred.push_back((due_turn, turn_pos, retries + 1));
                        continue;
                    }
                    let took = began.elapsed();
                    eta.done(&turn, took);
                    if retry_oom {
                        transient_oom_count.fetch_add(1, Ordering::Relaxed);
                    }
                    if ok {
                        made_count.fetch_add(1, Ordering::Relaxed);
                    }
                    let completed = {
                        let mut st = sched.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_flight = st.in_flight.saturating_sub(1);
                        st.completed_turns += 1;
                        st.completed_turns
                    };
                    {
                        let _guard = event_lock.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: read-only device-removed query on the live precompile device.
                        if !ok
                            && !retry_oom
                            && let Err(reason) = unsafe { host.device.GetDeviceRemovedReason() }
                            && should_exit_on_device_removed(ok, true)
                        {
                            // Keep `_guard` held across `exit(4)` so the parent sees every
                            // active ordinal still in flight and isolates the offending one
                            // (`52-larp-on-arc dc77170a`, W11A-24f).
                            eprintln!(
                                "precompile [{}]: DEVICE REMOVED during ordinal {ordinal}: {reason}; exiting so parent isolates culprit",
                                worker.shard
                            );
                            std::process::exit(DEVICE_REMOVED_EXIT_CODE);
                        }
                        report(Event::Done(ordinal, ok));
                        if completed % 64 == 0 || completed == turn_order.len() {
                            let (took_ms, left_ms) = eta.far();
                            report(Event::Eta { took_ms, left_ms });
                        }
                    }
                }
            });
        }
    });

    super::blobs::finish_offline_writes().map_err(str::to_owned)?;
    let (found, translated) = crate::shader_cache::counts();
    report(Event::Shaders { found, translated });

    let recorded = records.into_inner().unwrap_or_else(|e| e.into_inner());
    let mf_entries = manifest_records.into_inner().unwrap_or_else(|e| e.into_inner());
    let mut failed_writes = 0u64;
    if !mf_entries.is_empty()
        && let Err(error) = super::manifest::write_shard(&scope, worker.shard, &mf_entries)
    {
        tracing::warn!(%error, shard = worker.shard, "precompile: could not write warm-manifest shard");
        failed_writes = failed_writes.saturating_add(1);
    }
    let markers = recorded.len() as u64;
    let mut shard_bytes = MARKER_MAGIC.to_vec();
    for (mk, marker) in &recorded {
        append_marker_record(&mut shard_bytes, mk, marker);
    }
    if publish(&shard_tmp, &shard_path, &shard_bytes).is_err() {
        let _ = std::fs::remove_file(&shard_tmp);
        failed_writes = failed_writes.saturating_add(1);
    }
    let transient_oom = transient_oom_count.into_inner();
    if transient_oom > 0 {
        report(Event::Oom(transient_oom));
    }
    if failed_writes > 0 {
        report(Event::IoErr(failed_writes));
    }
    let made = made_count.into_inner();
    Ok(WorkerSummary {
        made,
        without: jobs.len().saturating_sub(made),
        blobs: blob_count.into_inner() as u64,
        blob_bytes: 0,
        markers,
        failed_writes,
        transient_oom,
    })
}

const DEVICE_REMOVED_EXIT_CODE: i32 = 4;

#[inline]
fn should_exit_on_device_removed(ok: bool, device_removed: bool) -> bool {
    !ok && device_removed
}

fn make_recording_blobs(
    shaders: &[Arc<Shader>],
    graphics: Option<&GraphicsState>,
    key_raw: [u8; 16],
    quad: bool,
) -> (Made, Vec<String>, Vec<([u8; 16], [u8; 16], [u8; 16])>) {
    let mut blobs = Vec::new();
    let mut mf_entries = Vec::new();
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
    let _ = super::make::take_transient_oom();
    if HostPipeline::new(shaders, graphics, false).is_none() {
        return if super::make::take_transient_oom() {
            (Made::Again, blobs, mf_entries)
        } else {
            (Made::Nothing, blobs, mf_entries)
        };
    }
    let run_own = super::samplers::take_run_own();
    if let Some(name) = super::blobs::take_last_name() {
        if !run_own
            && let Some(blob_key) = super::manifest::parse_key16(&name)
        {
            let scope = super::make::entry_scope_for(shaders, graphics, false);
            mf_entries.push((key_raw, scope, blob_key));
        }
        blobs.push(name);
    }
    if !quad || graphics.is_none() {
        return (Made::Whole, blobs, mf_entries);
    }
    let _ = super::samplers::take_run_own();
    let _ = super::make::take_transient_oom();
    if HostPipeline::new(shaders, graphics, true).is_some() {
        let q_run_own = super::samplers::take_run_own();
        if let Some(name) = super::blobs::take_last_name() {
            if !q_run_own
                && let Some(blob_key) = super::manifest::parse_key16(&name)
            {
                let q_key = super::make::quad_key_bytes(key_raw);
                let q_scope = super::make::entry_scope_for(shaders, graphics, true);
                mf_entries.push((q_key, q_scope, blob_key));
            }
            blobs.push(name);
        }
        (Made::Whole, blobs, mf_entries)
    } else if super::make::take_transient_oom() {
        (Made::Again, blobs, mf_entries)
    } else {
        (Made::WithoutQuadVariant, blobs, mf_entries)
    }
}

fn disable_shader_disk_cache(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
) -> Result<i32, String> {
    type QueryInterface = unsafe extern "C" fn(u32) -> *mut c_void;
    type Initialize = unsafe extern "C" fn() -> i32;
    type DisableShaderDiskCache = unsafe extern "C" fn(*mut c_void) -> i32;
    unsafe {
        let dll = LoadLibraryExW(w!("nvapi64.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
            .map_err(|e| e.to_string())?;
        let query = GetProcAddress(
            dll,
            PCSTR::from_raw(c"nvapi_QueryInterface".as_ptr().cast()),
        )
        .ok_or("nvapi_QueryInterface is missing")?;
        let query =
            std::mem::transmute::<unsafe extern "system" fn() -> isize, QueryInterface>(query);
        let initialize = query(NVAPI_INITIALIZE);
        let disable = query(NVAPI_D3D1X_DISABLE_SHADER_DISK_CACHE);
        if initialize.is_null() || disable.is_null() {
            return Err("NvAPI_D3D1x_DisableShaderDiskCache is not exported".to_owned());
        }
        let status = std::mem::transmute::<*mut c_void, Initialize>(initialize)();
        if status != 0 {
            return Err(format!("NvAPI_Initialize returned {status}"));
        }
        Ok(std::mem::transmute::<*mut c_void, DisableShaderDiskCache>(
            disable,
        )(device.as_raw()))
    }
}

/// Appends to `main`'s `root-signatures.bin` those from `private` that it lacks,
/// preserving `private`'s order, coordinated under `root-signatures.lock`.
pub fn merge_roots(private: &Path, main: &Path) -> std::io::Result<usize> {
    let theirs = read_or_empty(&private.join(ROOTS_FILE))?;
    with_list_lock(main, || merge_locked(&theirs, main))
}

fn merge_locked(theirs: &[u8], main: &Path) -> std::io::Result<usize> {
    let path = main.join(ROOTS_FILE);
    let ours = read_or_empty(&path)?;
    let (known, whole) = roots(&ours);
    let known: HashSet<&[u8]> = known.into_iter().collect();
    let (fresh, _) = roots(theirs);
    let fresh: Vec<&[u8]> = fresh
        .into_iter()
        .filter(|root| !known.contains(root))
        .collect();
    if fresh.is_empty() {
        return Ok(0);
    }
    let mut out = if whole == 0 {
        ROOTS_TAG.to_vec()
    } else {
        ours[..whole].to_vec()
    };
    let mut seen = HashSet::new();
    let mut appended = 0;
    for root in fresh {
        if seen.insert(root) {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
            appended += 1;
        }
    }
    let staged = main.join(format!(
        "{ROOTS_FILE}.{}-{}.precompile",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let published = publish(&staged, &path, &out);
    if published.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    published.map(|()| appended)
}

fn publish(staged: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(staged)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(staged, path)
}

fn read_or_empty(path: &Path) -> std::io::Result<Vec<u8>> {
    match File::open(path) {
        Ok(mut f) => {
            let mut out = Vec::new();
            f.read_to_end(&mut out)?;
            Ok(out)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(roots: &[&[u8]]) -> Vec<u8> {
        let mut out = ROOTS_TAG.to_vec();
        for root in roots {
            out.extend_from_slice(&(root.len() as u32).to_le_bytes());
            out.extend_from_slice(root);
        }
        out
    }

    fn base(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!("larp-precompile-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        base
    }

    #[test]
    fn manifest_and_wire_events_match_parent_protocol() {
        let ordinals = vec![0, 7, u32::MAX, 3];
        let encoded = encode_manifest(&ordinals);
        assert_eq!(decode_manifest(&encoded), Some(ordinals));
        assert_eq!(decode_manifest(&encoded[..encoded.len() - 1]), None);
        assert_eq!(format_event(&Event::Start(42)), "@pc start 42");
        assert_eq!(format_event(&Event::Done(42, true)), "@pc done 42 1");
        assert_eq!(format_event(&Event::Done(43, false)), "@pc done 43 0");
        assert_eq!(
            format_event(&Event::Shaders { found: 120, translated: 3 }),
            "@pc shaders 120 3"
        );
        assert_eq!(
            format_event(&Event::DiskCache(Ok(0))),
            "@pc dxcache status 0"
        );
        assert_eq!(
            format_event(&Event::Eta { took_ms: 1200, left_ms: 3400 }),
            "@pc eta 1200 3400"
        );
        assert_eq!(format_event(&Event::Oom(3)), "@pc oom 3");
        assert_eq!(format_event(&Event::IoErr(2)), "@pc ioerr 2");
    }

    #[test]
    fn is_whole_refuses_stamp_on_transient_oom_or_disk_errors() {
        assert!(is_whole(true, 0, 0));
        assert!(!is_whole(false, 0, 0));
        assert!(!is_whole(true, 1, 0));
        assert!(!is_whole(true, 0, 1));
        assert!(!is_whole(true, 2, 3));
        assert!(is_transient_oom_hr(0x8007_000E));
        assert!(is_transient_oom_hr(0x8007_05AF));
        assert!(is_transient_oom_hr(1455));
        assert!(!is_transient_oom_hr(0x8007_0057));
        assert_eq!(marker_for(Made::Again, &["blob-a".to_owned()]), None);
    }

    #[test]
    fn decode_marker_rejects_huge_count_without_allocating() {
        // Tag 1 with count = u32::MAX and no name data: must return None,
        // not abort on `Vec::with_capacity(count)`.
        let mut bytes = vec![1u8];
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_marker(&bytes), None);
        // A count larger than the remaining bytes can hold also fails cleanly.
        let mut bytes = vec![1u8];
        bytes.extend_from_slice(&100u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(decode_marker(&bytes), None);
    }

    #[test]
    fn marker_shards_merge_and_respect_identity_quad_and_blob_presence() {
        let scope = base("markers").join("scope-a");
        std::fs::create_dir_all(&scope).unwrap();
        let id = [7u8; 32];
        let quads: HashSet<String> = ["q".to_owned()].into();
        let inputs = recipe_digest([("vertex", [1u8; 32]), ("pixel", [2u8; 32])]);

        let mut shard = MARKER_MAGIC.to_vec();
        append_marker_record(
            &mut shard,
            &marker_key(&id, false, "a", &inputs),
            &Marker::Made(vec!["blob-a".to_owned()]),
        );
        append_marker_record(
            &mut shard,
            &marker_key(&id, false, "c", &inputs),
            &Marker::None,
        );
        append_marker_record(
            &mut shard,
            &marker_key(&id, false, "q", &inputs),
            &Marker::Made(vec!["blob-a".to_owned()]),
        );
        append_marker_record(
            &mut shard,
            &marker_key(&id, false, "gone", &inputs),
            &Marker::Made(vec!["blob-missing".to_owned()]),
        );
        let (shard_path, _) = shard_paths(&scope, "w0");
        std::fs::write(&shard_path, &shard).unwrap();

        let merged = merge(&scope).unwrap();
        assert_eq!(merged.merged_shards, 1);
        assert_eq!(merged.merged_records, 4);
        assert_eq!(merged.unmerged_shards, 0);
        assert!(!shard_path.exists());

        let hold = hold_scope(&scope).unwrap();
        let records = [
            ("a", inputs),
            ("b", inputs),
            ("c", inputs),
            ("q", inputs),
            ("gone", inputs),
        ];
        assert_eq!(
            compiled_in(&hold.store, &id, &quads, &records, |b| b == "blob-a"),
            [true, false, true, false, false]
        );
        // Different identity misses everything.
        assert_eq!(
            compiled_in(&hold.store, &[8u8; 32], &quads, &[("a", inputs)], |_| true),
            [false]
        );
        // Busy `.bin.tmp` shard refuses hold_scope.
        let (_, tmp_path) = shard_paths(&scope, "busy");
        std::fs::write(&tmp_path, b"partial").unwrap();
        drop(hold);
        assert!(hold_scope(&scope).is_err());
        let _ = std::fs::remove_dir_all(scope.parent().unwrap());
    }

    #[test]
    fn concurrent_root_merges_keep_every_signature() {
        let base = base("roots-concurrent");
        let main = base.join("main");
        std::fs::create_dir_all(&main).unwrap();
        let privates: Vec<PathBuf> = (0..8u8)
            .map(|i| {
                let private = base.join(format!("w{i}"));
                std::fs::create_dir_all(&private).unwrap();
                std::fs::write(private.join(ROOTS_FILE), list(&[&[b'r', i]])).unwrap();
                private
            })
            .collect();
        for _ in 0..5 {
            let _ = std::fs::remove_file(main.join(ROOTS_FILE));
            std::thread::scope(|s| {
                for private in &privates {
                    s.spawn(|| merge_roots(private, &main).unwrap());
                }
            });
            let bytes = std::fs::read(main.join(ROOTS_FILE)).unwrap();
            let (merged, _) = roots(&bytes);
            let merged: HashSet<&[u8]> = merged.into_iter().collect();
            assert_eq!(merged.len(), 8);
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn unreadable_worker_root_list_leaves_main_list_untouched() {
        let base = base("roots-unreadable");
        let (main, private) = (base.join("main"), base.join("private"));
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(private.join(ROOTS_FILE)).unwrap();
        std::fs::write(main.join(ROOTS_FILE), list(&[b"a"])).unwrap();
        assert!(merge_roots(&private, &main).is_err());
        assert_eq!(std::fs::read(main.join(ROOTS_FILE)).unwrap(), list(&[b"a"]));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn device_removed_abort_triggers_only_on_failed_recipe() {
        assert_ne!(DEVICE_REMOVED_EXIT_CODE, 0);
        assert!(should_exit_on_device_removed(false, true));
        assert!(!should_exit_on_device_removed(false, false));
        assert!(!should_exit_on_device_removed(true, true));
        assert!(!should_exit_on_device_removed(true, false));
    }

    #[test]
    fn made_blob_keys_extracts_sorted_unique_valid_keys() {
        let scope = base("made-blob-keys");
        std::fs::create_dir_all(&scope).unwrap();
        let a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        let b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
        let mut bytes = MARKER_MAGIC.to_vec();
        append_marker_record(&mut bytes, &[1; 32], &Marker::Made(vec![b.to_owned(), a.to_owned(), "bad".to_owned()]));
        append_marker_record(&mut bytes, &[2; 32], &Marker::Made(vec![a.to_owned()]));
        append_marker_record(&mut bytes, &[3; 32], &Marker::None);
        std::fs::write(scope.join(MARKER_FILE), &bytes).unwrap();
        let keys = made_blob_keys(&scope);
        assert_eq!(keys, vec![[0xAA; 16], [0xBB; 16]]);
        let _ = std::fs::remove_dir_all(&scope);
    }

    #[test]
    fn merge_marker_shards_also_merges_packvault_shards() {
        let scope = base("merge-packvault-shards");
        std::fs::create_dir_all(&scope).unwrap();
        let shard_path = scope.join("blobs.pack.shard-99999.bin");
        let payload = b"worker-pso-blob";
        let hash16: [u8; 16] = blake3::hash(payload).as_bytes()[..16].try_into().unwrap();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"VICPSH01");
        bytes.extend_from_slice(&[0x77u8; 16]);
        bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&hash16);
        bytes.extend_from_slice(payload);
        while !bytes.len().is_multiple_of(8) {
            bytes.push(0);
        }
        std::fs::write(&shard_path, &bytes).unwrap();
        let _ = merge(&scope).unwrap();
        assert!(!shard_path.exists(), "PackVault shard must be merged and removed");
        assert!(scope.join("blobs.pack").is_file());
        assert!(scope.join("blobs.pack.idx").is_file());
        let _ = std::fs::remove_dir_all(&scope);
    }
}
