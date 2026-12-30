//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans the files
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::PCSTR;

use super::Shader;
use super::catalog::Catalog;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const FILE_IDX: &str = "created-pipelines.idx";
#[cfg(windows)]
const SAVE_LOCK_FILE: &str = "created-pipelines.lock";
const SAVE_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
#[cfg(windows)]
const SAVE_LOCK_RETRY: std::time::Duration = std::time::Duration::from_millis(25);
const FILE_IDX_MAGIC: &[u8; 8] = b"BCPIDX1\0";
const FILE_IDX_SCHEMA: u32 = 1;
const FILE_IDX_HDR: usize = 8 + 4 + 4 + 8 + 32 + 32 + 4 + 4; // 96 bytes
const FILE_IDX_REC: usize = 16 + 16 + 8 + 8 + 4 + 4; // 56 bytes
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_IDX_FILE: &str = "created-shaders.idx";
const SHADERS_IDX_MAGIC: &[u8; 8] = b"BCSHIDX1";
const SHADERS_IDX_HDR: usize = 8 + 8 + 32 + 32 + 4 + 4; // 88 bytes
const SHADERS_IDX_REC: usize = 8 + 32 + 8 + 4 + 4; // 56 bytes
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const RULES_IDX_FILE: &str = "created-rules.idx";
const RULES_IDX_MAGIC: &[u8; 8] = b"BCRULIDX";
const RULES_IDX_SCHEMA: u32 = 1;
const RULES_IDX_HDR: usize = 8 + 4 + 4 + 32 + 4 + 4; // 56 bytes
const RULES_IDX_REC: usize = 32 + 32; // 64 bytes
const IDX_TRAILER: usize = 16;
const IDX_SAMPLE_BYTES: usize = 64 * 1024;
pub(crate) const SHADER_FLAG_CULL_PIXEL: u32 = 1;
pub(crate) const PIPE_FLAG_COMPUTE: u32 = 1;
pub(crate) const PIPE_FLAG_HAS_STATE: u32 = 2;
pub(crate) const PIPE_FLAG_HAS_MESH: u32 = 4;
const CATALOG_BUFFER_CAPACITY: usize = 64 * 1024;
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// The keys of graphics pipelines actually drawn by the title, a line each.
/// Prewarmed and kept resident on subsequent runs so first-draw PSO creation
/// never stalls a recording thread mid-frame.
const USED_FILE: &str = "used-pipelines.txt";
/// The keys of compute pipelines actually dispatched by the title, a line each
/// (`note_dispatched`; `LARP_KEEP_COMPUTE=dispatched`, `larpcity/larp 28722094`).
const DISPATCHED_FILE: &str = "dispatched-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // WL-A14 (clean-room bounds/null hardening before `CStr::from_ptr`):
            // reject short subobjects, empty/null element arrays, and null semantic names.
            if size < 8 + std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>() {
                return;
            }
            // SAFETY: an input layout's description lies at +8 within `size`; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() || layout.NumElements == 0 {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = if e.SemanticName.0.is_null() {
                        &[][..]
                    } else {
                        CStr::from_ptr(e.SemanticName.0.cast()).to_bytes()
                    };
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// Packs `2 * N` lowercase ASCII hex digits into `N` bytes; any other text is
/// hashed with BLAKE3 so equal inputs still map to equal keys without heap
/// allocation (`recompdev/tequila fea934e`, W11C-8d).
fn packed<const N: usize>(text: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let hex = text.as_bytes();
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    if hex.len() == 2 * N
        && out.iter_mut().zip(hex.chunks_exact(2)).all(|(o, pair)| match (nibble(pair[0]), nibble(pair[1])) {
            (Some(hi), Some(lo)) => {
                *o = (hi << 4) | lo;
                true
            }
            _ => false,
        })
    {
        return out;
    }
    out.copy_from_slice(&blake3::hash(hex).as_bytes()[..N]);
    out
}

/// Compact 16-byte pipeline key (32 lowercase hex digits packed inline, no heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct CompactKey16([u8; 16]);

impl CompactKey16 {
    fn parse(s: &str) -> Self {
        Self(packed(s))
    }

    fn from_raw(raw: [u8; 16]) -> Self {
        Self(raw)
    }
}

impl std::fmt::Display for CompactKey16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// Compact 8-byte shader hash (16 lowercase hex digits packed inline, no heap allocation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CompactKey8([u8; 8]);

impl CompactKey8 {
    fn parse(s: &str) -> Self {
        Self(packed(s))
    }

    fn from_raw(raw: [u8; 8]) -> Self {
        Self(raw)
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw or dispatch asked for.
#[derive(Default)]
struct Noted {
    keys: crate::host::FastSet<CompactKey16>,
    fresh: Vec<(CompactKey16, Vec<u8>)>,
    shaders: crate::host::FastSet<CompactKey8>,
    fresh_shaders: Vec<Arc<Shader>>,
    quads: crate::host::FastSet<CompactKey16>,
    fresh_quads: Vec<CompactKey16>,
    used: crate::host::FastSet<CompactKey16>,
    fresh_used: Vec<CompactKey16>,
    dispatched: crate::host::FastSet<CompactKey16>,
    fresh_dispatched: Vec<CompactKey16>,
}

impl Noted {
    fn note(&mut self, key: &str, record: &Record, shaders: &[Arc<Shader>]) -> bool {
        let compact = CompactKey16::parse(key);
        if self.keys.insert(compact) {
            self.fresh.push((compact, record.body()));
            for shader in shaders {
                if self.shaders.insert(CompactKey8::parse(&shader.hash)) {
                    self.fresh_shaders.push(Arc::clone(shader));
                }
            }
            return true;
        }
        false
    }

    fn note_dispatched(&mut self, key: &str) {
        if !is_valid_dispatched_key(key) {
            return;
        }
        let compact = CompactKey16::parse(key);
        if self.dispatched.insert(compact) {
            self.fresh_dispatched.push(compact);
        }
    }
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let inserted = {
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        noted.get_or_insert_with(Noted::default).note(key, record, shaders)
    };
    if inserted {
        let mut prewarm_hashes = Vec::with_capacity(shaders.len());
        for s in shaders {
            if matches!(s.stage, "mesh" | "vertex" | "pixel")
                && let Ok(h) = u64::from_str_radix(&s.hash, 16)
            {
                prewarm_hashes.push(h);
            }
        }
        if !prewarm_hashes.is_empty() {
            prewarm_hashes.sort_unstable();
            prewarm_hashes.dedup();
            let self_key = CompactKey16::parse(key).0;
            let _ = super::make::queue_stream_prewarm_excluding(&prewarm_hashes, Some(self_key));
        }
    }
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    let compact = CompactKey16::parse(key);
    if noted.quads.insert(compact) {
        noted.fresh_quads.push(compact);
    }
}

/// A draw asked for the graphics pipeline with `key` (base or quad-mask variant).
pub(crate) fn note_used(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    let compact = CompactKey16::parse(key);
    if noted.used.insert(compact) {
        noted.fresh_used.push(compact);
    }
}

/// A dispatch asked for the compute pipeline with `key` (called at most once
/// per pipeline per run from `make::ready_slow`, W11C-8a).
pub(crate) fn note_dispatched(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    noted.get_or_insert_with(Noted::default).note_dispatched(key);
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|n| {
        !n.fresh.is_empty()
            || !n.fresh_shaders.is_empty()
            || !n.fresh_quads.is_empty()
            || !n.fresh_used.is_empty()
            || !n.fresh_dispatched.is_empty()
    })
}

/// Whether new drawn graphics pipeline keys wait to be appended to `USED_FILE`.
pub(crate) fn waiting_used() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| !n.fresh_used.is_empty())
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, and the pipelines with a quad mask variant.
struct Disk {
    keys: crate::host::FastSet<CompactKey16>,
    whole: u64,
    shaders: crate::host::FastSet<CompactKey8>,
    shaders_whole: u64,
    quads: crate::host::FastSet<CompactKey16>,
    quads_len: u64,
    used: crate::host::FastSet<CompactKey16>,
    used_len: u64,
    dispatched: crate::host::FastSet<CompactKey16>,
    dispatched_loaded: bool,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

impl Disk {
    fn read(dir: &Path) -> io::Result<Self> {
        let pipe_path = dir.join(FILE);
        let pipe_cat = Catalog::open(&pipe_path, list_whole)?;
        let pipe_idx = load_or_build_pipeline_index(pipe_cat.bytes(), Some(&dir.join(FILE_IDX)));
        let mut keys = crate::host::FastSet::with_capacity_and_hasher(pipe_idx.entries.len(), Default::default());
        for entry in &pipe_idx.entries {
            keys.insert(CompactKey16::from_raw(entry.pipeline_key));
        }
        let whole = pipe_idx.whole;
        drop(pipe_cat);
        let shd_cat = Catalog::open(&dir.join(SHADERS_FILE), shader_whole)?;
        let shd_idx = load_or_build_shader_index(shd_cat.bytes(), Some(&dir.join(SHADERS_IDX_FILE)));
        let mut shaders = crate::host::FastSet::with_capacity_and_hasher(shd_idx.entries.len(), Default::default());
        for entry in &shd_idx.entries {
            shaders.insert(CompactKey8::from_raw(entry.full_blake3[..8].try_into().unwrap()));
        }
        let shaders_whole = shd_idx.whole;
        let quads_len = std::fs::metadata(dir.join(QUADS_FILE)).map(|m| m.len()).unwrap_or(0);
        let used_len = std::fs::metadata(dir.join(USED_FILE)).map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: read_packed_lines(dir, QUADS_FILE),
            quads_len,
            used: read_packed_lines(dir, USED_FILE),
            used_len,
            dispatched: crate::host::FastSet::default(),
            dispatched_loaded: false,
        })
    }

    fn save_dispatched(&mut self, path: &Path, pending: &[CompactKey16]) -> io::Result<()> {
        let already_loaded = self.dispatched_loaded;
        if !already_loaded {
            let existing = match std::fs::read(path) {
                Ok(bytes) => dispatched_index(&bytes),
                Err(e) if e.kind() == io::ErrorKind::NotFound => crate::host::FastSet::default(),
                Err(e) => return Err(e),
            };
            self.dispatched = existing;
            self.dispatched_loaded = true;
        }
        if !pending.iter().any(|key| !self.dispatched.contains(key)) {
            return Ok(());
        }
        let mut merged = if already_loaded {
            let mut on_disk = match std::fs::read(path) {
                Ok(bytes) => dispatched_index(&bytes),
                Err(e) if e.kind() == io::ErrorKind::NotFound => crate::host::FastSet::default(),
                Err(e) => return Err(e),
            };
            on_disk.extend(self.dispatched.iter().copied());
            on_disk
        } else {
            self.dispatched.clone()
        };
        merged.extend(pending.iter().copied());
        let mut sorted: Vec<CompactKey16> = merged.iter().copied().collect();
        sorted.sort_unstable();
        let mut payload = String::with_capacity(sorted.len().saturating_mul(33));
        for key in sorted {
            use std::fmt::Write as _;
            let _ = writeln!(payload, "{key}");
        }
        write_dispatched_atomic(path, payload.as_bytes())?;
        self.dispatched = merged;
        Ok(())
    }
}

fn open_at(path: &Path, whole: u64) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.create(true).truncate(false).write(true);
    // Single-writer guard (`113-build-z3r0` `6e2f3a6`): allow concurrent readers
    // (including mmaps) while refusing a second process writing the same file.
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        opts.share_mode(FILE_SHARE_READ);
    }
    let mut file = opts.open(path)?;
    // Truncate a torn tail, but not a file that already ends at `whole`: a
    // clean catalog may be mapped while its append runs, and Windows
    // refuses to truncate a mapped file. A clean file is only extended.
    if file.metadata()?.len() != whole {
        file.set_len(whole)?;
    }
    file.seek(SeekFrom::Start(whole))?;
    Ok(file)
}

/// Appends `text` to `path` with single-writer protection (`FILE_SHARE_READ` on
/// Windows) and truncates back to `end` if `write_all`/`sync_data` fails partway,
/// preventing half-written entries from corrupting subsequent reads (`113-build-z3r0`
/// `6e2f3a6`/`1a29dd7`).
fn spawn_shader_resolve_scoped(
    jobs: &[(&'static str, &ShaderIdxEntry)],
    chunk_size: usize,
    bytes: &[u8],
    backing_path: Option<&Path>,
    cached_rules: &crate::host::FastMap<[u8; 32], [u8; 32]>,
    mut allow_spawn: impl FnMut(usize) -> bool,
) -> Option<Vec<(Vec<((&'static str, u64), Arc<Shader>)>, Vec<([u8; 32], [u8; 32])>, u64)>> {
    let chunks: Vec<&[(&'static str, &ShaderIdxEntry)]> = jobs.chunks(chunk_size).collect();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunks.len());
        for (i, chunk) in chunks.into_iter().enumerate() {
            if !allow_spawn(i) {
                tracing::warn!(worker = i, "shader catalog: worker start refused; falling back to sequential resolve");
                return None;
            }
            let spawned = std::thread::Builder::new()
                .name(format!("larp-shidx-{i}"))
                .spawn_scoped(scope, move || {
                    let backing_arc = backing_path.map(Arc::from);
                    let mut local = Vec::with_capacity(chunk.len());
                    let mut local_new = Vec::new();
                    let mut local_hits = 0u64;
                    for &(stage, entry) in chunk {
                        let start = entry.offset as usize;
                        let end = start + entry.len as usize;
                        let container = &bytes[start..end];
                        let backing = backing_arc.as_ref().map(|p| (Arc::clone(p), entry.offset));
                        let known_cull = (stage == "pixel").then_some(entry.is_cull_pixel());
                        let shader = super::shader_hashed_backed_with_cull(
                            stage,
                            container,
                            blake3::Hash::from_bytes(entry.full_blake3),
                            backing,
                            known_cull,
                        );
                        if let Some(&emit_rules) = cached_rules.get(&entry.full_blake3) {
                            let _ = shader.seed_emit_rules_hash(emit_rules);
                            local_hits += 1;
                        } else {
                            let emit_rules = shader.compute_and_seed_emit_rules_hash();
                            local_new.push((entry.full_blake3, emit_rules));
                        }
                        local.push(((stage, entry.short_hash), shader));
                    }
                    (local, local_new, local_hits)
                });
            match spawned {
                Ok(h) => handles.push(h),
                Err(error) => {
                    tracing::warn!(worker = i, %error, "shader catalog: spawn_scoped refused; falling back to sequential resolve");
                    return None;
                }
            }
        }
        let mut out = Vec::with_capacity(handles.len());
        for h in handles {
            out.push(h.join().ok()?);
        }
        Some(out)
    })
}

fn append_lines_checked(path: &Path, text: &str, sync: bool) -> io::Result<()> {
    let mut opts = OpenOptions::new();
    // Do not use `.append(true)`: Windows refuses `set_len` rollback on append handles.
    opts.create(true).write(true).truncate(false);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        opts.share_mode(FILE_SHARE_READ);
    }
    let mut file = opts.open(path)?;
    let end = file.seek(SeekFrom::End(0))?;
    let res = file.write_all(text.as_bytes()).and_then(|()| {
        if sync {
            file.sync_data()
        } else {
            Ok(())
        }
    });
    if res.is_err() {
        let _ = file.set_len(end);
    }
    res
}

fn buffered_writer<W: Write>(file: W) -> BufWriter<W> {
    BufWriter::with_capacity(CATALOG_BUFFER_CAPACITY, file)
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append<B: AsRef<[u8]>>(path: &Path, whole: u64, tag: &[u8; 8], bodies: impl Iterator<Item = B>) -> io::Result<u64> {
    let mut out = buffered_writer(open_at(path, whole)?);
    let end = write_records(&mut out, whole, tag, bodies).and_then(|end| {
        out.flush()?;
        Ok(end)
    });
    // Discard any unwritten buffer after an error. The next append starts
    // at the last synced boundary and rewrites the batch from there.
    let (file, _) = out.into_parts();
    let end = end?;
    file.sync_data()?;
    Ok(end)
}

fn write_records<B: AsRef<[u8]>>(
    out: &mut impl Write,
    mut whole: u64,
    tag: &[u8; 8],
    bodies: impl Iterator<Item = B>,
) -> io::Result<u64> {
    if whole == 0 {
        out.write_all(tag)?;
        whole = tag.len() as u64;
    }
    for body in bodies {
        let body = body.as_ref();
        let len = u32::try_from(body.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pipeline catalog record exceeds u32 length"))?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn append_shaders(path: &Path, whole: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    append(
        path,
        whole,
        SHADERS_TAG,
        shaders.iter().map(|shader| shader.container.get(crate::memman::Kind::Container)),
    )
}

/// Cross-process exclusive byte-range lock on `created-pipelines.lock` so
/// overlapping `larp.exe` processes never append duplicate catalog records or
/// truncate each other's writes.
struct SaveLock {
    #[cfg(windows)]
    file: File,
}

impl SaveLock {
    fn acquire(dir: &Path, timeout: std::time::Duration) -> io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
            use windows_sys::Win32::Storage::FileSystem::{
                LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
            };
            use windows_sys::Win32::System::IO::OVERLAPPED;

            let file = OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(dir.join(SAVE_LOCK_FILE))?;
            let handle = file.as_raw_handle().cast();
            let deadline = std::time::Instant::now() + timeout;
            loop {
                // SAFETY: plain zeroed `OVERLAPPED` locks byte 0 while `file` lives.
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
                if ok != 0 {
                    return Ok(Self { file });
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() != Some(ERROR_LOCK_VIOLATION as i32) {
                    return Err(err);
                }
                if std::time::Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::WouldBlock,
                        "timed out waiting for created-pipelines.lock",
                    ));
                }
                std::thread::sleep(SAVE_LOCK_RETRY);
            }
        }
        #[cfg(not(windows))]
        {
            let _ = (dir, timeout);
            Ok(Self {})
        }
    }
}

#[cfg(windows)]
impl Drop for SaveLock {
    fn drop(&mut self) {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
        use windows_sys::Win32::System::IO::OVERLAPPED;

        // SAFETY: unlocks byte 0 on the handle we locked before `self.file` closes.
        let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        unsafe {
            let _ = UnlockFileEx(self.file.as_raw_handle().cast(), 0, 1, 0, &mut ov);
        }
    }
}

fn has_pending_save(noted: &Mutex<Option<Noted>>) -> bool {
    let guard = noted.lock().unwrap_or_else(|e| e.into_inner());
    let Some(n) = guard.as_ref() else {
        return false;
    };
    !n.fresh.is_empty()
        || !n.fresh_shaders.is_empty()
        || !n.fresh_quads.is_empty()
        || !n.fresh_used.is_empty()
        || !n.fresh_dispatched.is_empty()
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time in-process and cross-process.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    if !has_pending_save(&NOTED) {
        return None;
    }
    if let Err(error) = std::fs::create_dir_all(dir) {
        return Some(Err(error));
    }
    let _lock = match SaveLock::acquire(dir, SAVE_LOCK_TIMEOUT) {
        Ok(lock) => lock,
        Err(error) => return Some(Err(error)),
    };
    save_to(dir, &mut disk, &NOTED, append_shaders)
}

fn save_to(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted: &Mutex<Option<Noted>>,
    append_shaders: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<io::Result<(usize, usize)>> {
    let (fresh, fresh_shaders, fresh_quads, fresh_used, fresh_dispatched) = {
        let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
            std::mem::take(&mut noted.fresh_used),
            std::mem::take(&mut noted.fresh_dispatched),
        )
    };
    if fresh.is_empty()
        && fresh_shaders.is_empty()
        && fresh_quads.is_empty()
        && fresh_used.is_empty()
        && fresh_dispatched.is_empty()
    {
        return None;
    }
    let put_back = |new_shaders, new, new_quads: Vec<CompactKey16>, new_used: Vec<CompactKey16>, new_dispatched: Vec<CompactKey16>| {
        if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend::<Vec<_>>(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
            noted.fresh_quads.extend(new_quads);
            noted.fresh_used.extend(new_used);
            noted.fresh_dispatched.extend(new_dispatched);
        }
    };
    if let Err(error) = std::fs::create_dir_all(dir) {
        put_back(fresh_shaders, fresh, fresh_quads, fresh_used, fresh_dispatched);
        return Some(Err(error));
    }
    let disk = match disk {
        Some(disk) => {
            let bin_len = std::fs::metadata(dir.join(FILE)).map(|m| m.len()).unwrap_or(0);
            let shd_len = std::fs::metadata(dir.join(SHADERS_FILE)).map(|m| m.len()).unwrap_or(0);
            if bin_len != disk.whole || shd_len != disk.shaders_whole {
                match Disk::read(dir) {
                    Ok(fresh_disk) => {
                        *disk = fresh_disk;
                        disk
                    }
                    Err(error) => {
                        put_back(fresh_shaders, fresh, fresh_quads, fresh_used, fresh_dispatched);
                        return Some(Err(error));
                    }
                }
            } else {
                disk
            }
        }
        slot => match Disk::read(dir) {
            Ok(index) => slot.insert(index),
            Err(error) => {
                put_back(fresh_shaders, fresh, fresh_quads, fresh_used, fresh_dispatched);
                return Some(Err(error));
            }
        },
    };
    if !fresh_quads.is_empty() {
        let quads_len = std::fs::metadata(dir.join(QUADS_FILE)).map(|m| m.len()).unwrap_or(0);
        if quads_len != disk.quads_len {
            disk.quads = read_packed_lines(dir, QUADS_FILE);
            disk.quads_len = quads_len;
        }
    }
    if !fresh_used.is_empty() {
        let used_len = std::fs::metadata(dir.join(USED_FILE)).map(|m| m.len()).unwrap_or(0);
        if used_len != disk.used_len {
            disk.used = read_packed_lines(dir, USED_FILE);
            disk.used_len = used_len;
        }
    }
    let new_shaders: Vec<_> = fresh_shaders
        .into_iter()
        .filter(|s| {
            !disk.shaders.contains(&CompactKey8::parse(&s.hash))
                && !s.container.get(crate::memman::Kind::Container).is_empty()
        })
        .collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let recent_used: Vec<String> = fresh_used.iter().map(ToString::to_string).collect();
    let new_used: Vec<_> = fresh_used.into_iter().filter(|key| !disk.used.contains(key)).collect();
    if !new_shaders.is_empty() {
        match append_shaders(&dir.join(SHADERS_FILE), disk.shaders_whole, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.iter().map(|s| CompactKey8::parse(&s.hash)));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_used, fresh_dispatched);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice())) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_used, fresh_dispatched);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        let text = new_quads.iter().map(|key| format!("{key}\n")).collect::<String>();
        match append_lines_checked(&dir.join(QUADS_FILE), &text, true) {
            Ok(()) => {
                disk.quads.extend(new_quads);
                disk.quads_len = std::fs::metadata(dir.join(QUADS_FILE))
                    .map(|m| m.len())
                    .unwrap_or(disk.quads_len + text.len() as u64);
            }
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_used, fresh_dispatched);
                return Some(Err(e));
            }
        }
    }
    if !new_used.is_empty() {
        let text = new_used.iter().map(|key| format!("{key}\n")).collect::<String>();
        match append_lines_checked(&dir.join(USED_FILE), &text, false) {
            Ok(()) => {
                let added = new_used.len();
                disk.used.extend(new_used);
                disk.used_len = std::fs::metadata(dir.join(USED_FILE))
                    .map(|m| m.len())
                    .unwrap_or(disk.used_len + text.len() as u64);
                tracing::info!(added, total_used = disk.used.len(), "pipelines: recorded drawn graphics keys for warm residency");
            }
            Err(e) => {
                put_back(Vec::new(), Vec::new(), Vec::new(), new_used, fresh_dispatched);
                return Some(Err(e));
            }
        }
    }
    // Refresh ALL drawn keys from this flush (even ones already in `used-pipelines.txt`)
    // so hot pipelines stay inside the rolling `LARP_RECENT_RUNS` preload window.
    if !recent_used.is_empty() {
        super::recent::note_used(dir, &recent_used);
    }
    if !fresh_dispatched.is_empty()
        && (!disk.dispatched_loaded || fresh_dispatched.iter().any(|key| !disk.dispatched.contains(key)))
        && let Err(e) = disk.save_dispatched(&dir.join(DISPATCHED_FILE), &fresh_dispatched)
    {
        put_back(Vec::new(), Vec::new(), Vec::new(), Vec::new(), fresh_dispatched);
        return Some(Err(e));
    }
    Some(Ok((count, disk.keys.len())))
}

/// The shader file's valid length: its tag and every whole container.
/// Allocation-free so [`Catalog`] can detect a torn tail before reading.
fn shader_whole(bytes: &[u8]) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(len) = at.u32() {
        if at.bytes(len as usize).is_none() {
            break;
        }
        whole += 4 + len as usize;
    }
    whole as u64
}

/// Indexed metadata row for one container inside `created-shaders.bin` (`created-shaders.idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShaderIdxEntry {
    pub(crate) short_hash: u64,
    pub(crate) full_blake3: [u8; 32],
    pub(crate) offset: u64,
    pub(crate) len: u32,
    pub(crate) flags: u32,
}

impl ShaderIdxEntry {
    #[inline]
    pub(crate) fn is_cull_pixel(self) -> bool {
        (self.flags & SHADER_FLAG_CULL_PIXEL) != 0
    }
}

/// Loaded or freshly built sidecar index for `created-shaders.bin`.
pub(crate) struct ShaderIndex {
    pub(crate) entries: Vec<ShaderIdxEntry>,
    pub(crate) whole: u64,
    pub(crate) from_cache: bool,
}

/// Indexed metadata row for one recipe inside `created-pipelines.bin` (`created-pipelines.idx`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PipelineIdxEntry {
    pub(crate) pipeline_key: [u8; 16],
    pub(crate) shader_set_sig: [u8; 16],
    pub(crate) primary_hash: u64,
    pub(crate) offset: u64,
    pub(crate) len: u32,
    pub(crate) flags: u32,
}

impl PipelineIdxEntry {
    #[inline]
    pub(crate) fn is_compute(self) -> bool {
        (self.flags & PIPE_FLAG_COMPUTE) != 0
    }

    #[inline]
    pub(crate) fn has_state(self) -> bool {
        (self.flags & PIPE_FLAG_HAS_STATE) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn has_mesh(self) -> bool {
        (self.flags & PIPE_FLAG_HAS_MESH) != 0
    }
}

/// Loaded or freshly built sidecar index for `created-pipelines.bin`.
pub(crate) struct PipelineIndex {
    pub(crate) entries: Vec<PipelineIdxEntry>,
    pub(crate) whole: u64,
    pub(crate) from_cache: bool,
}

/// Builds a shader-short-hash (`u64`) to pipeline-key (`[u8; 16]`) reverse index
/// from the mapped `created-pipelines.bin` catalog for stream-ahead PSO prewarming.
pub(crate) fn build_shader_to_pipelines(
    pipe_bytes: &[u8],
    pipe_idx: &PipelineIndex,
) -> crate::host::FastMap<u64, Vec<[u8; 16]>> {
    let mut reverse: crate::host::FastMap<u64, Vec<[u8; 16]>> = crate::host::FastMap::default();
    for entry in &pipe_idx.entries {
        let Some(listed) = prepare_at(pipe_bytes, entry) else {
            continue;
        };
        for &(_, shader_hash) in listed.shaders_slice() {
            let bucket = reverse.entry(shader_hash).or_default();
            if bucket.last() != Some(&entry.pipeline_key) && !bucket.contains(&entry.pipeline_key) {
                bucket.push(entry.pipeline_key);
            }
        }
    }
    reverse
}

fn slice_hashes(bytes: &[u8], valid_len: usize) -> ([u8; 32], [u8; 32]) {
    let prefix = &bytes[..valid_len];
    let head = *blake3::hash(&prefix[..prefix.len().min(IDX_SAMPLE_BYTES)]).as_bytes();
    let tail_start = prefix.len().saturating_sub(IDX_SAMPLE_BYTES);
    let tail = *blake3::hash(&prefix[tail_start..]).as_bytes();
    (head, tail)
}

fn write_idx_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("catalog.idx"),
        std::process::id()
    ));
    let res = File::create(&tmp)
        .and_then(|mut f| {
            f.write_all(bytes)?;
            f.sync_data()
        })
        .and_then(|()| super::manifest::rename_retried(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

fn decode_shader_idx(idx_bytes: &[u8], bin_bytes: &[u8]) -> Option<(Vec<ShaderIdxEntry>, u64)> {
    if idx_bytes.len() < SHADERS_IDX_HDR + IDX_TRAILER || &idx_bytes[..8] != SHADERS_IDX_MAGIC {
        return None;
    }
    let body_len = idx_bytes.len() - IDX_TRAILER;
    if blake3::hash(&idx_bytes[..body_len]).as_bytes()[..IDX_TRAILER] != idx_bytes[body_len..] {
        return None;
    }
    let source_len = u64::from_le_bytes(idx_bytes[8..16].try_into().ok()?);
    let head_hash: [u8; 32] = idx_bytes[16..48].try_into().ok()?;
    let tail_hash: [u8; 32] = idx_bytes[48..80].try_into().ok()?;
    let count = u32::from_le_bytes(idx_bytes[80..84].try_into().ok()?) as usize;
    let expected = SHADERS_IDX_HDR.checked_add(count.checked_mul(SHADERS_IDX_REC)?)?;
    if expected != body_len {
        return None;
    }
    let source_len_usize = usize::try_from(source_len).ok()?;
    if source_len_usize > bin_bytes.len() || (source_len_usize > 0 && !bin_bytes.starts_with(SHADERS_TAG)) {
        return None;
    }
    let (actual_head, actual_tail) = slice_hashes(bin_bytes, source_len_usize);
    if actual_head != head_hash || actual_tail != tail_hash {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    let mut cur = &idx_bytes[SHADERS_IDX_HDR..body_len];
    while !cur.is_empty() {
        let short_hash = u64::from_le_bytes(cur[0..8].try_into().ok()?);
        let full_blake3: [u8; 32] = cur[8..40].try_into().ok()?;
        let offset = u64::from_le_bytes(cur[40..48].try_into().ok()?);
        let len = u32::from_le_bytes(cur[48..52].try_into().ok()?);
        let flags = u32::from_le_bytes(cur[52..56].try_into().ok()?);
        let end = offset.checked_add(u64::from(len))?;
        if end > source_len {
            return None;
        }
        entries.push(ShaderIdxEntry { short_hash, full_blake3, offset, len, flags });
        cur = &cur[SHADERS_IDX_REC..];
    }
    Some((entries, source_len))
}

fn encode_shader_idx(bin_bytes: &[u8], whole: u64, entries: &[ShaderIdxEntry]) -> Option<Vec<u8>> {
    let whole_usize = usize::try_from(whole).ok()?;
    if whole_usize > bin_bytes.len() {
        return None;
    }
    let (head, tail) = slice_hashes(bin_bytes, whole_usize);
    let count = u32::try_from(entries.len()).ok()?;
    let mut out = Vec::with_capacity(SHADERS_IDX_HDR + entries.len() * SHADERS_IDX_REC + IDX_TRAILER);
    out.extend_from_slice(SHADERS_IDX_MAGIC);
    out.extend_from_slice(&whole.to_le_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(&tail);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.short_hash.to_le_bytes());
        out.extend_from_slice(&e.full_blake3);
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
    }
    let digest = blake3::hash(&out);
    out.extend_from_slice(&digest.as_bytes()[..IDX_TRAILER]);
    Some(out)
}

fn index_shaders_from(bin_bytes: &[u8], start_offset: u64, entries: &mut Vec<ShaderIdxEntry>) -> u64 {
    if !bin_bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let start = usize::try_from(start_offset).unwrap_or(bin_bytes.len()).max(SHADERS_TAG.len());
    if start > bin_bytes.len() {
        return start_offset;
    }
    let mut at = Reader(&bin_bytes[start..]);
    let mut whole = start;
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        let offset = (whole + 4) as u64;
        let len = match u32::try_from(container.len()) {
            Ok(l) => l,
            Err(_) => break,
        };
        whole += 4 + container.len();
        let full = blake3::hash(container);
        let flags = if crate::cullfirst::of_container("pixel", container) {
            SHADER_FLAG_CULL_PIXEL
        } else {
            0
        };
        entries.push(ShaderIdxEntry {
            short_hash: short_hash(full),
            full_blake3: *full.as_bytes(),
            offset,
            len,
            flags,
        });
    }
    whole as u64
}

fn load_or_build_shader_index(bin_bytes: &[u8], idx_path: Option<&Path>) -> ShaderIndex {
    if !bin_bytes.starts_with(SHADERS_TAG) {
        return ShaderIndex { entries: Vec::new(), whole: 0, from_cache: false };
    }
    let (mut entries, start_offset, from_cache) = idx_path
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|raw| decode_shader_idx(&raw, bin_bytes))
        .map_or_else(
            || (Vec::new(), SHADERS_TAG.len() as u64, false),
            |(e, w)| (e, w, true),
        );
    let whole = if (start_offset as usize) == bin_bytes.len() {
        start_offset
    } else {
        index_shaders_from(bin_bytes, start_offset, &mut entries)
    };
    let dirty = !from_cache || whole != start_offset;
    if dirty
        && let Some(path) = idx_path
        && let Some(encoded) = encode_shader_idx(bin_bytes, whole, &entries)
        && let Err(error) = write_idx_atomic(path, &encoded)
    {
        tracing::debug!(%error, path = %path.display(), "pipeline catalog: could not save created-shaders.idx");
    }
    ShaderIndex { entries, whole, from_cache: from_cache && whole == start_offset }
}

fn decode_pipeline_idx(idx_bytes: &[u8], bin_bytes: &[u8]) -> Option<(Vec<PipelineIdxEntry>, u64)> {
    if idx_bytes.len() < FILE_IDX_HDR + IDX_TRAILER || &idx_bytes[..8] != FILE_IDX_MAGIC {
        return None;
    }
    let body_len = idx_bytes.len() - IDX_TRAILER;
    if blake3::hash(&idx_bytes[..body_len]).as_bytes()[..IDX_TRAILER] != idx_bytes[body_len..] {
        return None;
    }
    let schema = u32::from_le_bytes(idx_bytes[8..12].try_into().ok()?);
    if schema != FILE_IDX_SCHEMA {
        return None;
    }
    let source_len = u64::from_le_bytes(idx_bytes[16..24].try_into().ok()?);
    let head_hash: [u8; 32] = idx_bytes[24..56].try_into().ok()?;
    let tail_hash: [u8; 32] = idx_bytes[56..88].try_into().ok()?;
    let count = u32::from_le_bytes(idx_bytes[88..92].try_into().ok()?) as usize;
    let expected = FILE_IDX_HDR.checked_add(count.checked_mul(FILE_IDX_REC)?)?;
    if expected != body_len {
        return None;
    }
    let source_len_usize = usize::try_from(source_len).ok()?;
    if source_len_usize > bin_bytes.len() || (source_len_usize > 0 && !bin_bytes.starts_with(TAG)) {
        return None;
    }
    let (actual_head, actual_tail) = slice_hashes(bin_bytes, source_len_usize);
    if actual_head != head_hash || actual_tail != tail_hash {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    let mut cur = &idx_bytes[FILE_IDX_HDR..body_len];
    while !cur.is_empty() {
        let pipeline_key: [u8; 16] = cur[0..16].try_into().ok()?;
        let shader_set_sig: [u8; 16] = cur[16..32].try_into().ok()?;
        let primary_hash = u64::from_le_bytes(cur[32..40].try_into().ok()?);
        let offset = u64::from_le_bytes(cur[40..48].try_into().ok()?);
        let len = u32::from_le_bytes(cur[48..52].try_into().ok()?);
        let flags = u32::from_le_bytes(cur[52..56].try_into().ok()?);
        let end = offset.checked_add(u64::from(len))?;
        if end > source_len {
            return None;
        }
        entries.push(PipelineIdxEntry {
            pipeline_key,
            shader_set_sig,
            primary_hash,
            offset,
            len,
            flags,
        });
        cur = &cur[FILE_IDX_REC..];
    }
    Some((entries, source_len))
}

fn encode_pipeline_idx(bin_bytes: &[u8], whole: u64, entries: &[PipelineIdxEntry]) -> Option<Vec<u8>> {
    let whole_usize = usize::try_from(whole).ok()?;
    if whole_usize > bin_bytes.len() {
        return None;
    }
    let (head, tail) = slice_hashes(bin_bytes, whole_usize);
    let count = u32::try_from(entries.len()).ok()?;
    let mut out = Vec::with_capacity(FILE_IDX_HDR + entries.len() * FILE_IDX_REC + IDX_TRAILER);
    out.extend_from_slice(FILE_IDX_MAGIC);
    out.extend_from_slice(&FILE_IDX_SCHEMA.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&whole.to_le_bytes());
    out.extend_from_slice(&head);
    out.extend_from_slice(&tail);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.pipeline_key);
        out.extend_from_slice(&e.shader_set_sig);
        out.extend_from_slice(&e.primary_hash.to_le_bytes());
        out.extend_from_slice(&e.offset.to_le_bytes());
        out.extend_from_slice(&e.len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
    }
    let digest = blake3::hash(&out);
    out.extend_from_slice(&digest.as_bytes()[..IDX_TRAILER]);
    Some(out)
}

fn format_hex_u64(v: u64) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    for (i, byte) in v.to_be_bytes().into_iter().enumerate() {
        buf[i * 2] = HEX[usize::from(byte >> 4)];
        buf[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
    }
    buf
}

fn key_bytes_of_prepared(prepared: &PreparedListed<'_>) -> [u8; 16] {
    let raw = prepared.shaders_slice();
    let mut hex_bufs = [[0u8; 16]; 8];
    for (slot, &(_, hash)) in hex_bufs.iter_mut().zip(raw.iter()) {
        *slot = format_hex_u64(hash);
    }
    let graphics = prepared.graphics_uninterned();
    let iter = raw.iter().enumerate().map(|(i, &(stage, _))| {
        // SAFETY: `format_hex_u64` emits strictly lowercase ASCII hex digits.
        let h = unsafe { std::str::from_utf8_unchecked(&hex_bufs[i]) };
        (stage, h)
    });
    super::make::key_bytes_of(iter, graphics.as_ref())
}

fn dedup_pipeline_entries(entries: &mut Vec<PipelineIdxEntry>) -> usize {
    let mut seen: crate::host::FastSet<[u8; 16]> =
        crate::host::FastSet::with_capacity_and_hasher(entries.len(), Default::default());
    let before = entries.len();
    entries.retain(|entry| seen.insert(entry.pipeline_key));
    before - entries.len()
}

fn index_pipelines_from(bin_bytes: &[u8], start_offset: u64, entries: &mut Vec<PipelineIdxEntry>) -> u64 {
    if !bin_bytes.starts_with(TAG) {
        return 0;
    }
    let start = usize::try_from(start_offset).unwrap_or(bin_bytes.len()).max(TAG.len());
    if start > bin_bytes.len() {
        return start_offset;
    }
    let mut seen: crate::host::FastSet<[u8; 16]> =
        crate::host::FastSet::with_capacity_and_hasher(entries.len(), Default::default());
    for existing in entries.iter() {
        seen.insert(existing.pipeline_key);
    }
    let mut at = Reader(&bin_bytes[start..]);
    let mut whole = start;
    let mut deduped = 0usize;
    while let Some(len) = at.u32() {
        let Some(body) = at.bytes(len as usize) else { break };
        let Some(prepared) = prepare_listed_body(body) else { break };
        let offset = (whole + 4) as u64;
        whole += 4 + len as usize;
        let pipeline_key = key_bytes_of_prepared(&prepared);
        if !seen.insert(pipeline_key) {
            deduped += 1;
            continue;
        }
        let raw = prepared.shaders_slice();
        let is_compute = raw.len() == 1 && raw[0].0 == "compute";
        let has_state = prepared.state.is_some();
        let has_mesh = raw.iter().any(|&(stage, _)| stage == "mesh");
        let mut flags = 0u32;
        if is_compute {
            flags |= PIPE_FLAG_COMPUTE;
        }
        if has_state {
            flags |= PIPE_FLAG_HAS_STATE;
        }
        if has_mesh {
            flags |= PIPE_FLAG_HAS_MESH;
        }
        let primary_hash = raw.first().map_or(0, |&(_, h)| h);
        entries.push(PipelineIdxEntry {
            pipeline_key,
            shader_set_sig: super::make::shader_set_sig_raw(raw),
            primary_hash,
            offset,
            len,
            flags,
        });
    }
    if deduped > 0 {
        tracing::info!(
            deduped,
            unique = entries.len(),
            "pipeline catalog: skipped duplicate pipeline keys"
        );
    }
    whole as u64
}

fn load_or_build_pipeline_index(bin_bytes: &[u8], idx_path: Option<&Path>) -> PipelineIndex {
    if !bin_bytes.starts_with(TAG) {
        return PipelineIndex { entries: Vec::new(), whole: 0, from_cache: false };
    }
    let (mut entries, start_offset, from_cache) = idx_path
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|raw| decode_pipeline_idx(&raw, bin_bytes))
        .map_or_else(
            || (Vec::new(), TAG.len() as u64, false),
            |(e, w)| (e, w, true),
        );
    let deduped_cached = if from_cache {
        dedup_pipeline_entries(&mut entries)
    } else {
        0
    };
    if deduped_cached > 0 {
        tracing::info!(
            deduped = deduped_cached,
            unique = entries.len(),
            "pipeline catalog: compacted duplicate keys from created-pipelines.idx"
        );
    }
    let whole = if (start_offset as usize) == bin_bytes.len() {
        start_offset
    } else {
        index_pipelines_from(bin_bytes, start_offset, &mut entries)
    };
    let dirty = !from_cache || deduped_cached > 0 || whole != start_offset;
    if dirty
        && let Some(path) = idx_path
        && let Some(encoded) = encode_pipeline_idx(bin_bytes, whole, &entries)
        && let Err(error) = write_idx_atomic(path, &encoded)
    {
        tracing::debug!(%error, path = %path.display(), "pipeline catalog: could not save created-pipelines.idx");
    }
    PipelineIndex { entries, whole, from_cache: !dirty }
}

/// Hash the saved containers in place in the mapped catalog. Only complete
/// records advance the append boundary, even when a length was torn.
#[cfg(test)]
fn shader_index(path: &Path) -> io::Result<(crate::host::FastSet<CompactKey8>, u64)> {
    let catalog = Catalog::open(path, shader_whole)?;
    let mut shaders = crate::host::FastSet::default();
    let whole = visit_shaders_with_offsets(catalog.bytes(), |h, _, _| {
        shaders.insert(CompactKey8::from_raw(h.as_bytes()[..8].try_into().unwrap()));
    });
    Ok((shaders, whole))
}

/// Visit only complete records, hashing each container once from its actual bytes.
#[cfg(test)]
fn visit_shaders<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, &'a [u8])) -> u64 {
    visit_shaders_with_offsets(bytes, |hash, _, container| visit(hash, container))
}

/// Visit only complete records, hashing each container once from its actual bytes
/// and also passing its exact byte offset inside `created-shaders.bin`.
#[cfg(test)]
fn visit_shaders_with_offsets<'a>(bytes: &'a [u8], mut visit: impl FnMut(blake3::Hash, u64, &'a [u8])) -> u64 {
    if !bytes.starts_with(SHADERS_TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        let offset = (whole + 4) as u64;
        whole += 4 + container.len();
        visit(blake3::hash(container), offset, container);
    }
    whole as u64
}

pub(crate) fn container_catalog() -> Catalog {
    // Only validate header quickly when sidecar index is checked; `Catalog::open`
    // maps the whole file and `open_shader_index` validates prefix hashes against it.
    super::blobs::dir()
        .and_then(|dir| Catalog::open(&dir.join(SHADERS_FILE), |b| b.len() as u64).ok())
        .unwrap_or_else(Catalog::empty)
}

pub(crate) fn pipeline_catalog() -> Catalog {
    super::blobs::dir()
        .and_then(|dir| Catalog::open(&dir.join(FILE), |b| b.len() as u64).ok())
        .unwrap_or_else(Catalog::empty)
}

pub(crate) fn open_shader_index(catalog: &Catalog) -> ShaderIndex {
    let idx_path = super::blobs::dir().map(|dir| dir.join(SHADERS_IDX_FILE));
    load_or_build_shader_index(catalog.bytes(), idx_path.as_deref())
}

pub(crate) fn open_pipeline_index(catalog: &Catalog) -> PipelineIndex {
    let idx_path = super::blobs::dir().map(|dir| dir.join(FILE_IDX));
    load_or_build_pipeline_index(catalog.bytes(), idx_path.as_deref())
}

pub(crate) fn shaders_file_path() -> Option<std::sync::Arc<Path>> {
    super::blobs::dir().map(|dir| std::sync::Arc::from(dir.join(SHADERS_FILE).into_boxed_path()))
}

pub(crate) fn pipelines_file_path() -> Option<std::sync::Arc<Path>> {
    super::blobs::dir().map(|dir| std::sync::Arc::from(dir.join(FILE).into_boxed_path()))
}

/// First 8 bytes of a BLAKE3 digest as big-endian `u64`, matching the 16
/// lowercase hex digits of `Shader::hash` without heap allocation.
#[inline]
fn short_hash(full: blake3::Hash) -> u64 {
    u64::from_be_bytes(full.as_bytes()[..8].try_into().unwrap())
}

/// The listed thread owns this index. Many recipes name the same shader: a
/// repeat should neither hash its bytes again nor contend with live creations.
pub(crate) struct ListedShaders<'a> {
    backing_path: Option<std::sync::Arc<Path>>,
    entries: HashMap<u64, (blake3::Hash, u64, &'a [u8], Option<Arc<Shader>>)>,
}

impl<'a> ListedShaders<'a> {
    #[cfg(test)]
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        let mut entries = HashMap::new();
        visit_shaders_with_offsets(bytes, |full, offset, container| {
            entries.insert(short_hash(full), (full, offset, container, None));
        });
        Self {
            backing_path: shaders_file_path(),
            entries,
        }
    }

    /// Populates the shader lookup table directly from `created-shaders.idx`
    /// without BLAKE3-hashing `created-shaders.bin`.
    pub(crate) fn indexed(bytes: &'a [u8], index: &ShaderIndex) -> Self {
        let mut entries = HashMap::with_capacity(index.entries.len());
        for e in &index.entries {
            let start = e.offset as usize;
            let Some(end) = start.checked_add(e.len as usize) else { continue };
            let Some(container) = bytes.get(start..end) else { continue };
            entries.insert(e.short_hash, (blake3::Hash::from_bytes(e.full_blake3), e.offset, container, None));
        }
        Self {
            backing_path: shaders_file_path(),
            entries,
        }
    }

    pub(crate) fn resolve_hash(&mut self, stage: &'static str, short: u64) -> Option<Arc<Shader>> {
        let (full, offset, bytes, held) = self.entries.get_mut(&short)?;
        let backing = self.backing_path.as_ref().map(|p| (std::sync::Arc::clone(p), *offset));
        Some(
            held.get_or_insert_with(|| super::shader_hashed_backed(stage, bytes, *full, backing))
                .clone(),
        )
    }

    #[cfg(test)]
    pub(crate) fn resolve(&mut self, stage: &'static str, short: &str) -> Option<Arc<Shader>> {
        if short.len() != 16 || !short.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return None;
        }
        let key = u64::from_str_radix(short, 16).ok()?;
        self.resolve_hash(stage, key)
    }
}

/// Per-environment and per-build digest guarding `created-rules.idx`.
/// Covers core translator sources, scoped digests, all `emit/by_hash/` +
/// `emit/sites/` table files, AMD policy source, `larp_shader::SWITCHES`, and
/// every extra env var read inside `by_hash.rs` / `tune_table.rs`.
/// Deliberately excludes `shader-replace/` files because `Shader::rules_hash()`
/// always folds in live `shader_replace::entry_identity()`.
fn tune_json_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn light_atlas_ptfx_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn low_light_history_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn probe_temporal_32f_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn haze_blur_invariant_disabled(raw: Option<&std::ffi::OsStr>) -> bool {
    raw.and_then(std::ffi::OsStr::to_str)
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn emit_rules_stamp_with_inputs(exe_dir: Option<&Path>, tune_env: Option<&std::ffi::OsStr>) -> Option<[u8; 32]> {
    let light_atlas_env = std::env::var_os("LARP_W3_LIGHT_ATLAS_PTFX");
    let low_light_env = std::env::var_os("LARP_LOW_LIGHT_HISTORY");
    let probe_temporal_env = std::env::var_os("LARP_PROBE_TEMPORAL_32F");
    let haze_blur_env = std::env::var_os("LARP_HAZE_BLUR_INVARIANT");
    emit_rules_stamp_with_env(
        exe_dir,
        tune_env,
        light_atlas_env.as_deref(),
        low_light_env.as_deref(),
        probe_temporal_env.as_deref(),
        haze_blur_env.as_deref(),
    )
}

fn emit_rules_stamp_with_env(
    exe_dir: Option<&Path>,
    tune_env: Option<&std::ffi::OsStr>,
    light_atlas_env: Option<&std::ffi::OsStr>,
    low_light_env: Option<&std::ffi::OsStr>,
    probe_temporal_env: Option<&std::ffi::OsStr>,
    haze_blur_env: Option<&std::ffi::OsStr>,
) -> Option<[u8; 32]> {
    let mut h = blake3::Hasher::new();
    h.update(&RULES_IDX_SCHEMA.to_le_bytes());
    h.update(crate::shader_cache::build_digest());
    for &(name, digest) in larp_shader::SCOPED_DIGESTS {
        h.update(name.as_bytes());
        h.update(&digest);
    }
    h.update(larp_shader::RULES_TABLES_DIGEST.as_bytes());
    let amd_src = larp_shader::emit::amd::source();
    h.update(&(amd_src.len() as u64).to_le_bytes());
    h.update(amd_src.as_bytes());
    h.update(b"host_ultra_gi_reflections=");
    h.update(&[u8::from(larp_shader::emit::host_ultra_gi_reflections())]);
    for name in [
        "LARP_GLASS_RAYS",
        "LARP_REFLECTION_QUALITY",
        "LARP_FOG_TILE_BOUNDS",
        "LARP_SUN_TILE_PACK",
        "LARP_SHADER_PROFILES",
        "LARP_GONE_ALL",
        "LARP_NO_VIGNETTE",
        "LARP_LOCAL_WAVE_BODY",
        "LARP_CASCADE_TILES_U32",
        "LARP_RECOMPILE",
        "LARP_WAVE_WHOLE",
        "LARP_VIEW_BASES",
        "LARP_DECAL_WHOLE",
        "LARP_HDR",
        "LARP_BIG5_RULE_FIX",
        "LARP_W3_FOLIAGE_HIST",
        "LARP_SAMPLER_SECONDARY_BIAS",
        "LARP_MIP_BIAS",
    ] {
        h.update(name.as_bytes());
        h.update(b"=");
        if let Some(v) = std::env::var_os(name) {
            h.update(v.as_encoded_bytes());
        }
        h.update(&[0]);
    }
    if light_atlas_ptfx_disabled(light_atlas_env) {
        h.update(b"LARP_W3_LIGHT_ATLAS_PTFX=0\0");
    }
    if low_light_history_disabled(low_light_env) {
        h.update(b"LARP_LOW_LIGHT_HISTORY=0\0");
    }
    if probe_temporal_32f_disabled(probe_temporal_env) {
        h.update(b"LARP_PROBE_TEMPORAL_32F=0\0");
    }
    if haze_blur_invariant_disabled(haze_blur_env) {
        h.update(b"LARP_HAZE_BLUR_INVARIANT=0\0");
    }
    if tune_json_disabled(tune_env) {
        h.update(b"LARP_SHADER_TUNE_JSON=off\0");
    } else {
        let explicit_tune = tune_env.and_then(|raw| match raw.to_str().map(str::trim) {
            Some("") => None,
            Some(trimmed) => Some(std::path::PathBuf::from(trimmed)),
            None => Some(std::path::PathBuf::from(raw)),
        });
        if let Some(tune_path) = explicit_tune {
            let bytes = std::fs::read(&tune_path).ok()?;
            h.update(b"LARP_SHADER_TUNE_JSON=");
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(blake3::hash(&bytes).as_bytes());
        } else if let Some(dir) = exe_dir {
            let adj = dir.join("shader_tune_table.json");
            if adj.is_file() {
                let bytes = std::fs::read(&adj).ok()?;
                h.update(b"shader_tune_table.json=");
                h.update(&(bytes.len() as u64).to_le_bytes());
                h.update(blake3::hash(&bytes).as_bytes());
            }
        }
    }
    if let Some(dir) = exe_dir
        && let Ok(entries) = std::fs::read_dir(dir.join("shader_overrides"))
    {
        let mut files: Vec<(String, std::path::PathBuf)> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("json")))
            .filter_map(|p| {
                let name = p.file_name()?.to_string_lossy().into_owned();
                Some((name, p))
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in files {
            let bytes = std::fs::read(&path).ok()?;
            h.update(b"shader_overrides/");
            h.update(&(name.len() as u64).to_le_bytes());
            h.update(name.as_bytes());
            h.update(&(bytes.len() as u64).to_le_bytes());
            h.update(blake3::hash(&bytes).as_bytes());
        }
    }
    Some(*h.finalize().as_bytes())
}

#[cfg_attr(not(test), allow(dead_code))]
fn emit_rules_stamp_with_exe_dir(exe_dir: Option<&Path>) -> Option<[u8; 32]> {
    let tune_env = std::env::var_os("LARP_SHADER_TUNE_JSON");
    emit_rules_stamp_with_inputs(exe_dir, tune_env.as_deref())
}

fn emit_rules_stamp() -> Option<[u8; 32]> {
    let exe = std::env::current_exe().ok();
    emit_rules_stamp_with_exe_dir(exe.as_deref().and_then(Path::parent))
}

fn decode_rules_idx(idx_bytes: &[u8], expected_stamp: [u8; 32]) -> Option<crate::host::FastMap<[u8; 32], [u8; 32]>> {
    if idx_bytes.len() < RULES_IDX_HDR + IDX_TRAILER || &idx_bytes[..8] != RULES_IDX_MAGIC {
        return None;
    }
    let body_len = idx_bytes.len() - IDX_TRAILER;
    if blake3::hash(&idx_bytes[..body_len]).as_bytes()[..IDX_TRAILER] != idx_bytes[body_len..] {
        return None;
    }
    let schema = u32::from_le_bytes(idx_bytes[8..12].try_into().ok()?);
    if schema != RULES_IDX_SCHEMA {
        return None;
    }
    let stamp: [u8; 32] = idx_bytes[16..48].try_into().ok()?;
    if stamp != expected_stamp {
        return None;
    }
    let count = u32::from_le_bytes(idx_bytes[48..52].try_into().ok()?) as usize;
    let expected_len = RULES_IDX_HDR.checked_add(count.checked_mul(RULES_IDX_REC)?)?;
    if expected_len != body_len {
        return None;
    }
    let mut map = crate::host::FastMap::with_capacity_and_hasher(count, Default::default());
    let mut cur = &idx_bytes[RULES_IDX_HDR..body_len];
    while !cur.is_empty() {
        let full_blake3: [u8; 32] = cur[0..32].try_into().ok()?;
        let emit_rules: [u8; 32] = cur[32..64].try_into().ok()?;
        map.insert(full_blake3, emit_rules);
        cur = &cur[RULES_IDX_REC..];
    }
    Some(map)
}

fn encode_rules_idx(stamp: [u8; 32], map: &crate::host::FastMap<[u8; 32], [u8; 32]>) -> Option<Vec<u8>> {
    let count = u32::try_from(map.len()).ok()?;
    let mut out = Vec::with_capacity(RULES_IDX_HDR + map.len() * RULES_IDX_REC + IDX_TRAILER);
    out.extend_from_slice(RULES_IDX_MAGIC);
    out.extend_from_slice(&RULES_IDX_SCHEMA.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&stamp);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for (k, v) in map {
        out.extend_from_slice(k);
        out.extend_from_slice(v);
    }
    let digest = blake3::hash(&out);
    out.extend_from_slice(&digest.as_bytes()[..IDX_TRAILER]);
    Some(out)
}

fn load_rules_idx(path: &Path, stamp: [u8; 32]) -> crate::host::FastMap<[u8; 32], [u8; 32]> {
    std::fs::read(path)
        .ok()
        .and_then(|raw| decode_rules_idx(&raw, stamp))
        .unwrap_or_default()
}

/// Statistics returned by [`resolve_shader_idx_parallel`] for boot telemetry.
pub(crate) struct ResolvedShaders {
    pub(crate) map: crate::host::FastMap<(&'static str, u64), Arc<Shader>>,
    pub(crate) rules_hits: u64,
    pub(crate) rules_misses: u64,
}

/// Resolves a deduplicated set of `(stage, short_hash)` shader references in
/// ascending `created-shaders.bin` file-offset order across parallel worker
/// chunks, converting random mmap page faults into sequential streaming reads,
/// reusing `SHADER_FLAG_CULL_PIXEL` for pixel shaders, and seeding
/// `Shader::rules_hash()` from `created-rules.idx` when its stamp matches.
pub(crate) fn resolve_shader_idx_parallel(
    index: &ShaderIndex,
    bytes: &[u8],
    requested: &crate::host::FastSet<(&'static str, u64)>,
) -> ResolvedShaders {
    let rules_path = super::blobs::dir().map(|dir| dir.join(RULES_IDX_FILE));
    let stamp = rules_path.as_ref().and_then(|_| emit_rules_stamp());
    resolve_shader_idx_parallel_with_rules(
        index,
        bytes,
        requested,
        shaders_file_path(),
        rules_path.as_deref(),
        stamp,
    )
}

fn resolve_shader_idx_parallel_with_rules(
    index: &ShaderIndex,
    bytes: &[u8],
    requested: &crate::host::FastSet<(&'static str, u64)>,
    backing_path: Option<Arc<Path>>,
    rules_path: Option<&Path>,
    stamp: Option<[u8; 32]>,
) -> ResolvedShaders {
    let mut resolved = crate::host::FastMap::default();
    if requested.is_empty() || index.entries.is_empty() || bytes.is_empty() {
        return ResolvedShaders { map: resolved, rules_hits: 0, rules_misses: 0 };
    }
    let mut by_short: crate::host::FastMap<u64, &ShaderIdxEntry> =
        crate::host::FastMap::with_capacity_and_hasher(index.entries.len(), Default::default());
    for entry in &index.entries {
        by_short.insert(entry.short_hash, entry);
    }
    let mut jobs: Vec<(&'static str, &ShaderIdxEntry)> = Vec::with_capacity(requested.len());
    for &(stage, short) in requested {
        if let Some(&entry) = by_short.get(&short) {
            let start = entry.offset as usize;
            if start.checked_add(entry.len as usize).is_some_and(|end| end <= bytes.len()) {
                jobs.push((stage, entry));
            }
        }
    }
    if jobs.is_empty() {
        return ResolvedShaders { map: resolved, rules_hits: 0, rules_misses: 0 };
    }
    let mut cached_rules = match (rules_path, stamp) {
        (Some(p), Some(s)) => load_rules_idx(p, s),
        _ => crate::host::FastMap::default(),
    };
    jobs.sort_unstable_by_key(|&(_, entry)| entry.offset);
    let max_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let n_threads = if jobs.len() < 256 { 1 } else { max_threads.min(jobs.len() / 128).max(1) };
    resolved.reserve(jobs.len());
    let mut rules_hits = 0u64;
    let mut rules_misses = 0u64;
    let mut new_rules: Vec<([u8; 32], [u8; 32])> = Vec::new();
    if n_threads == 1 {
        for (stage, entry) in jobs {
            let start = entry.offset as usize;
            let end = start + entry.len as usize;
            let container = &bytes[start..end];
            let backing = backing_path.as_ref().map(|p| (Arc::clone(p), entry.offset));
            let known_cull = (stage == "pixel").then_some(entry.is_cull_pixel());
            let shader = super::shader_hashed_backed_with_cull(
                stage,
                container,
                blake3::Hash::from_bytes(entry.full_blake3),
                backing,
                known_cull,
            );
            if let Some(&emit_rules) = cached_rules.get(&entry.full_blake3) {
                let _ = shader.seed_emit_rules_hash(emit_rules);
                rules_hits += 1;
            } else {
                let emit_rules = shader.compute_and_seed_emit_rules_hash();
                new_rules.push((entry.full_blake3, emit_rules));
                rules_misses += 1;
            }
            resolved.insert((stage, entry.short_hash), shader);
        }
    } else {
        let chunk_size = jobs.len().div_ceil(n_threads);
        let cached_ref = &cached_rules;
        let parts = spawn_shader_resolve_scoped(
            &jobs,
            chunk_size,
            bytes,
            backing_path.as_deref(),
            cached_ref,
            |_| true,
        );
        if let Some(parts) = parts {
            for (batch, added, hits) in parts {
                rules_hits += hits;
                rules_misses += added.len() as u64;
                new_rules.extend(added);
                for (key, shader) in batch {
                    resolved.insert(key, shader);
                }
            }
        } else {
            // Fallible `Builder::spawn_scoped` (`W23A-9(b)`, ref `02-larpcity 89d31c823 #1493`):
            // if the OS refuses any worker thread, re-run sequentially instead of panicking.
            for (stage, entry) in jobs {
                let start = entry.offset as usize;
                let end = start + entry.len as usize;
                let container = &bytes[start..end];
                let backing = backing_path.as_ref().map(|p| (Arc::clone(p), entry.offset));
                let known_cull = (stage == "pixel").then_some(entry.is_cull_pixel());
                let shader = super::shader_hashed_backed_with_cull(
                    stage,
                    container,
                    blake3::Hash::from_bytes(entry.full_blake3),
                    backing,
                    known_cull,
                );
                if let Some(&emit_rules) = cached_rules.get(&entry.full_blake3) {
                    let _ = shader.seed_emit_rules_hash(emit_rules);
                    rules_hits += 1;
                } else {
                    let emit_rules = shader.compute_and_seed_emit_rules_hash();
                    new_rules.push((entry.full_blake3, emit_rules));
                    rules_misses += 1;
                }
                resolved.insert((stage, entry.short_hash), shader);
            }
        }
    }
    if !new_rules.is_empty()
        && let (Some(path), Some(s)) = (rules_path, stamp)
    {
        for (k, v) in new_rules {
            cached_rules.insert(k, v);
        }
        if let Some(encoded) = encode_rules_idx(s, &cached_rules)
            && let Err(error) = write_idx_atomic(path, &encoded)
        {
            tracing::debug!(%error, path = %path.display(), "pipeline catalog: could not save created-rules.idx");
        }
    }
    ResolvedShaders { map: resolved, rules_hits, rules_misses }
}

/// Built-in pure-hash pipeline seeds (`116-ryuki 57ab857`, zero game assets):
/// materialized on brand-new installs where `used-pipelines.txt`,
/// `quad-pipelines.txt`, or `dispatched-pipelines.txt` do not yet exist.
const SEED_USED: &str = include_str!("../../seed/used-pipelines.txt");
const SEED_QUADS: &str = include_str!("../../seed/quad-pipelines.txt");
const SEED_DISPATCHED: &str = include_str!("../../seed/dispatched-pipelines.txt");

/// Populates any missing `used-pipelines.txt`, `quad-pipelines.txt`, or
/// `dispatched-pipelines.txt` in `dir` from the embedded pure-hash seed lists.
/// Existing files (even empty or user-curated) are never overwritten.
pub(crate) fn seed_missing_lists(dir: &Path) -> usize {
    static SEED_LOCK: Mutex<()> = Mutex::new(());
    let _guard = SEED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seeded = 0usize;
    for (name, body) in [
        (USED_FILE, SEED_USED),
        (QUADS_FILE, SEED_QUADS),
        (DISPATCHED_FILE, SEED_DISPATCHED),
    ] {
        let path = dir.join(name);
        if path.exists() {
            continue;
        }
        let _ = std::fs::create_dir_all(dir);
        let tmp = path.with_file_name(format!("{name}.{}.seed.tmp", std::process::id()));
        if std::fs::write(&tmp, body.as_bytes())
            .and_then(|()| std::fs::rename(&tmp, &path))
            .is_ok()
        {
            seeded += 1;
        } else {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    if seeded > 0 {
        tracing::info!(
            seeded,
            used = SEED_USED.lines().count(),
            quad = SEED_QUADS.lines().count(),
            dispatched = SEED_DISPATCHED.lines().count(),
            "pipelines: seeded missing warm lists from built-in pure-hash seeds"
        );
    }
    seeded
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_lines(dir, QUADS_FILE))
}

/// The keys of graphics pipelines actually drawn in earlier runs, filtered by
/// the rolling `LARP_RECENT_RUNS` window (`122-pandik` `b4a573f`, default `8`,
/// `=0` disables) so startup preload RAM stays bounded across months of play.
pub(crate) fn used() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| {
        super::recent::keep(dir, read_lines(dir, USED_FILE))
    })
}

/// Unfiltered union of all graphics pipeline keys ever recorded in
/// `used-pipelines.txt` (used by cache GC/pinning and `WarmDriverBlobsMode::All`
/// so rolling preload caps never prune valid cached blobs).
pub(crate) fn used_all() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_lines(dir, USED_FILE))
}

fn read_lines(dir: &Path, name: &str) -> HashSet<String> {
    let listed = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
    parse_key_lines(&listed)
}

fn read_packed_lines(dir: &Path, name: &str) -> crate::host::FastSet<CompactKey16> {
    let Ok(listed) = std::fs::read_to_string(dir.join(name)) else {
        return crate::host::FastSet::default();
    };
    let listed = listed.strip_prefix('\u{feff}').unwrap_or(&listed);
    listed.lines().filter(|l| !l.is_empty()).map(CompactKey16::parse).collect()
}

/// Parses newline-delimited pipeline keys, accepting a UTF-8 BOM only at byte zero (`01-vodka 4a770ce`).
fn parse_key_lines(listed: &str) -> HashSet<String> {
    let listed = listed.strip_prefix('\u{feff}').unwrap_or(listed);
    listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect()
}

/// Requires 32 lowercase ASCII hex digits so keys round-trip losslessly through [`CompactKey16`].
fn is_valid_dispatched_key(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn write_dispatched_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = path.with_file_name(format!("dispatched-pipelines.{}.{seq}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

fn dispatched_index(bytes: &[u8]) -> crate::host::FastSet<CompactKey16> {
    let bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes);
    let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    bytes[..whole]
        .split(|&b| b == b'\n')
        .filter_map(|line| std::str::from_utf8(line).ok())
        .map(str::trim)
        .filter(|key| is_valid_dispatched_key(key))
        .map(CompactKey16::parse)
        .collect()
}

fn dispatched_in(dir: &Path) -> HashSet<String> {
    std::fs::read(dir.join(DISPATCHED_FILE))
        .map_or_else(|_| HashSet::new(), |bytes| dispatched_index(&bytes).into_iter().map(|k| k.to_string()).collect())
}

/// Compute pipeline keys dispatched in earlier runs (drops any torn trailing line).
pub(crate) fn dispatched() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| dispatched_in(dir))
}

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Vec<(&'static str, String)>,
    /// A stream's subobjects, type and data; `None` if it was no stream.
    #[cfg(test)]
    state: Option<Vec<(u32, Vec<u8>)>>,
}

fn read_subobject(graphics: &mut GraphicsState, kind: u32, data: &[u8]) {
    if kind == INPUT_LAYOUT {
        let Some((names, elements)) = input_layout(data) else { return };
        let layout =
            D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
        let mut subobject = [0u64; 3];
        subobject[0] = u64::from(kind);
        // SAFETY: the layout fits at +8 of the 24 bytes; the state
        // interns the semantic names (`names` and `elements` live until
        // after the call).
        unsafe {
            subobject.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
            graphics.read(kind, subobject.as_ptr().cast());
        }
        drop(names);
    } else {
        // The type, then the data as the title had it at +4; the
        // room of the largest subobject, so a short record reads
        // zeros.
        let mut subobject = [0u8; 4 + 336];
        subobject[..4].copy_from_slice(&kind.to_le_bytes());
        let len = data.len().min(336);
        subobject[4..4 + len].copy_from_slice(&data[..len]);
        // SAFETY: a whole subobject of any type the state reads.
        unsafe { graphics.read(kind, subobject.as_ptr()) };
    }
}

/// Zero-alloc view of one saved creation borrowing its raw subobject stream
/// directly from the mapped catalog (`created-pipelines.bin`).
pub(crate) struct PreparedListed<'a> {
    shaders: [(&'static str, u64); 8],
    shader_count: usize,
    state: Option<&'a [u8]>,
}

impl<'a> PreparedListed<'a> {
    #[inline]
    pub(crate) fn shaders_slice(&self) -> &[(&'static str, u64)] {
        &self.shaders[..self.shader_count]
    }

    fn graphics_uninterned(&self) -> Option<GraphicsState> {
        let mut at = Reader(self.state?);
        let mut graphics = GraphicsState::default();
        while !at.0.is_empty() {
            let kind = at.u32()?;
            let len = at.u32()? as usize;
            let data = at.bytes(len)?;
            read_subobject(&mut graphics, kind, data);
        }
        Some(graphics)
    }

    /// The interned graphics state parsed directly from the borrowed bytes.
    pub(crate) fn graphics(&self) -> Option<Arc<GraphicsState>> {
        self.graphics_uninterned().map(GraphicsState::intern)
    }
}

/// Decodes one indexed record body in O(1) directly from the mapped catalog.
pub(crate) fn prepare_at<'a>(bytes: &'a [u8], entry: &PipelineIdxEntry) -> Option<PreparedListed<'a>> {
    let start = usize::try_from(entry.offset).ok()?;
    let end = start.checked_add(usize::try_from(entry.len).ok()?)?;
    prepare_listed_body(bytes.get(start..end)?)
}

#[cfg(test)]
impl Listed {
    fn graphics_raw(&self) -> Option<GraphicsState> {
        let mut graphics = GraphicsState::default();
        for (kind, data) in self.state.as_ref()? {
            read_subobject(&mut graphics, *kind, data);
        }
        Some(graphics)
    }

    /// The interned graphics state the title's call made of these subobjects.
    pub(crate) fn graphics(&self) -> Option<Arc<GraphicsState>> {
        self.graphics_raw().map(GraphicsState::intern)
    }

    /// The raw 16-byte key the title pipeline has across runs (`make::key_bytes_of`).
    pub(crate) fn key_bytes(&self) -> [u8; 16] {
        super::make::key_bytes_of(
            self.shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())),
            self.graphics().as_deref(),
        )
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body.
fn listed(body: &[u8]) -> Option<Listed> {
    let mut at = Reader(body);
    let mut shaders = Vec::new();
    for _ in 0..at.u8()? {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    #[cfg(test)]
    let state = match at.u8()? {
        0 => None,
        _ => {
            let mut state = Vec::new();
            while !at.0.is_empty() {
                let kind = at.u32()?;
                let len = at.u32()? as usize;
                state.push((kind, at.bytes(len)?.to_vec()));
            }
            Some(state)
        }
    };
    #[cfg(not(test))]
    match at.u8()? {
        0 => {}
        _ => {
            while !at.0.is_empty() {
                let _kind = at.u32()?;
                let len = at.u32()? as usize;
                let _ = at.bytes(len)?;
            }
        }
    }
    Some(Listed {
        shaders,
        #[cfg(test)]
        state,
    })
}

/// Visits each valid recipe in file order, returning the append boundary.
/// Process one at a time so the decoded graphics state of every earlier
/// recipe does not accumulate while the pending pipelines are made.
fn visit_listed(bytes: &[u8], mut visit: impl FnMut(Listed)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        visit(record.1);
    }
    whole as u64
}

#[cfg(test)]
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    let mut records = Vec::new();
    let whole = visit_listed(bytes, |record| records.push(record));
    (records, whole)
}

/// Allocation-free prefix validator for `created-pipelines.bin` so [`Catalog`]
/// drops the Windows mapping before truncating a torn tail.
fn list_whole(bytes: &[u8]) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(len) = at.u32() {
        let Some(body) = at.bytes(len as usize) else { break };
        if !valid_listed(body) {
            break;
        }
        whole += 4 + len as usize;
    }
    whole as u64
}

fn valid_listed(body: &[u8]) -> bool {
    let mut at = Reader(body);
    let Some(count) = at.u8() else { return false };
    for _ in 0..count {
        let Some(stage) = at.u8() else { return false };
        if usize::from(stage) >= STAGES.len() || at.u64().is_none() {
            return false;
        }
    }
    match at.u8() {
        None => false,
        Some(0) => true,
        Some(_) => {
            while !at.0.is_empty() {
                if at.u32().is_none() {
                    return false;
                }
                let Some(len) = at.u32() else { return false };
                if at.bytes(len as usize).is_none() {
                    return false;
                }
            }
            true
        }
    }
}

/// Zero-alloc decoder for one record body (borrows subobject stream bytes).
pub(crate) fn prepare_listed_body(body: &[u8]) -> Option<PreparedListed<'_>> {
    let mut at = Reader(body);
    let count = usize::from(at.u8()?);
    if count > 8 {
        return None;
    }
    let mut shaders = [("", 0u64); 8];
    for slot in &mut shaders[..count] {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        *slot = (stage, at.u64()?);
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let raw = at.0;
            // Verify stream framing once before handing borrowed bytes to callers.
            let mut check = Reader(raw);
            while !check.0.is_empty() {
                check.u32()?;
                let len = check.u32()? as usize;
                check.bytes(len)?;
            }
            Some(raw)
        }
    };
    Some(PreparedListed { shaders, shader_count: count, state })
}

fn visit_prepared<'a>(bytes: &'a [u8], mut visit: impl FnMut(PreparedListed<'a>)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(len) = at.u32() {
        let Some(body) = at.bytes(len as usize) else { break };
        let Some(prepared) = prepare_listed_body(body) else { break };
        whole += 4 + len as usize;
        visit(prepared);
    }
    whole as u64
}

/// Visits every saved creation without per-recipe heap allocation (borrows
/// subobject stream bytes from the mapped catalog).
pub(crate) fn prepare_list(mut visit: impl FnMut(PreparedListed<'_>)) {
    if let Some(catalog) = super::blobs::dir().and_then(|dir| Catalog::open(&dir.join(FILE), list_whole).ok()) {
        visit_prepared(catalog.bytes(), &mut visit);
    }
}

/// Visits every saved creation, or nothing without a catalog file.
pub(crate) fn visit_list(visit: impl FnMut(Listed)) {
    if let Some(catalog) = super::blobs::dir().and_then(|dir| Catalog::open(&dir.join(FILE), list_whole).ok()) {
        visit_listed(catalog.bytes(), visit);
    }
}

#[cfg(test)]
#[path = "created/tests.rs"]
mod registration_tests;

#[cfg(test)]
#[path = "created/retry_tests.rs"]
mod retry_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_shaders_share_live_creations_and_ignore_a_torn_last_record() {
        let data = b"synthetic listed shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let whole = file.len();
        file.extend_from_slice(&12u32.to_le_bytes());
        file.push(9);
        let mut count = 0;
        assert_eq!(visit_shaders(&file, |_, _| count += 1), whole as u64);
        assert_eq!(count, 1);
        let live = super::super::shader("pixel", data);
        let mut stored = ListedShaders::new(&file);
        assert!(stored.resolve("pixel", "not in the file").is_none());
        for _ in 0..2 { assert!(Arc::ptr_eq(&live, &stored.resolve("pixel", &live.hash).unwrap())); }
        let raw_hash = u64::from_str_radix(&live.hash, 16).unwrap();
        assert!(Arc::ptr_eq(&live, &stored.resolve_hash("pixel", raw_hash).unwrap()));
        assert!(stored.resolve("pixel", "0123456789ABCDEF").is_none());
    }

    #[test]
    fn parallel_shader_idx_resolver_preserves_cull_flag_and_shares_live() {
        let normal = b"synthetic pixel non-cull";
        let cull = b"\0\x01pass:DepthPyramid_aabbccdd_Wrapped\0";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(cull.len() as u32).to_le_bytes());
        file.extend_from_slice(cull);
        file.extend_from_slice(&(normal.len() as u32).to_le_bytes());
        file.extend_from_slice(normal);
        let idx = load_or_build_shader_index(&file, None);
        assert_eq!(idx.entries.len(), 2);
        assert!(idx.entries[0].is_cull_pixel());
        assert!(!idx.entries[1].is_cull_pixel());
        let mut req = crate::host::FastSet::default();
        // Deliberately insert in reverse file order to exercise offset sorting.
        req.insert(("pixel", idx.entries[1].short_hash));
        req.insert(("pixel", idx.entries[0].short_hash));
        let resolved = resolve_shader_idx_parallel_with_rules(&idx, &file, &req, None, None, None).map;
        assert_eq!(resolved.len(), 2);
        assert!(resolved[&("pixel", idx.entries[0].short_hash)].cull);
        assert!(!resolved[&("pixel", idx.entries[1].short_hash)].cull);
        let live_normal = super::super::shader("pixel", normal);
        assert!(Arc::ptr_eq(&live_normal, &resolved[&("pixel", idx.entries[1].short_hash)]));
    }

    #[test]
    fn rules_idx_sidecar_roundtrip_invalidates_on_stamp_and_reuses_entries() {
        let dir = std::env::temp_dir().join(format!("larp_rules_idx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let rules_path = dir.join(RULES_IDX_FILE);
        let data = b"synthetic rules idx shader";
        let mut file = SHADERS_TAG.to_vec();
        file.extend_from_slice(&(data.len() as u32).to_le_bytes());
        file.extend_from_slice(data);
        let idx = load_or_build_shader_index(&file, None);
        let mut req = crate::host::FastSet::default();
        req.insert(("pixel", idx.entries[0].short_hash));
        let stamp_a = [0x11u8; 32];
        let stamp_b = [0x22u8; 32];

        // First pass: cold miss writes created-rules.idx.
        let r1 = resolve_shader_idx_parallel_with_rules(&idx, &file, &req, None, Some(&rules_path), Some(stamp_a));
        assert_eq!((r1.rules_hits, r1.rules_misses), (0, 1));
        assert!(rules_path.is_file());
        let expected_rules_hash = r1.map[&("pixel", idx.entries[0].short_hash)].rules_hash();

        // Second pass with same stamp: warm hit, identical combined rules_hash.
        let r2 = resolve_shader_idx_parallel_with_rules(&idx, &file, &req, None, Some(&rules_path), Some(stamp_a));
        assert_eq!((r2.rules_hits, r2.rules_misses), (1, 0));
        assert_eq!(r2.map[&("pixel", idx.entries[0].short_hash)].rules_hash(), expected_rules_hash);

        // Stamp change invalidates prior sidecar cleanly.
        assert!(decode_rules_idx(&std::fs::read(&rules_path).unwrap(), stamp_b).is_none());
        let r3 = resolve_shader_idx_parallel_with_rules(&idx, &file, &req, None, Some(&rules_path), Some(stamp_b));
        assert_eq!((r3.rules_hits, r3.rules_misses), (0, 1));

        // Corrupt trailer is rejected and healed cleanly.
        let mut corrupt = std::fs::read(&rules_path).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xff;
        assert!(decode_rules_idx(&corrupt, stamp_b).is_none());
        std::fs::write(&rules_path, &corrupt).unwrap();
        let r4 = resolve_shader_idx_parallel_with_rules(&idx, &file, &req, None, Some(&rules_path), Some(stamp_b));
        assert_eq!((r4.rules_hits, r4.rules_misses), (0, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn visit_prepared_matches_visit_listed_without_allocating_per_recipe() {
        let mut body = vec![2u8];
        body.push(0u8);
        body.extend_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        body.push(1u8);
        body.extend_from_slice(&0xfedc_ba98_7654_3210u64.to_le_bytes());
        body.push(1u8);
        body.extend_from_slice(&7u32.to_le_bytes());
        body.extend_from_slice(&4u32.to_le_bytes());
        body.extend_from_slice(&[1, 2, 3, 4]);
        let mut file = TAG.to_vec();
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(&body);
        let mut seen = Vec::new();
        assert_eq!(visit_prepared(&file, |p| seen.push((p.shaders_slice().to_vec(), p.state.map(<[u8]>::len)))), file.len() as u64);
        assert_eq!(
            seen,
            vec![(
                vec![("vertex", 0x0123_4567_89ab_cdef), ("pixel", 0xfedc_ba98_7654_3210)],
                Some(12),
            )]
        );
    }

    #[test]
    fn used_pipeline_keys_roundtrip_and_deduplicate() {
        let dir = std::env::temp_dir().join(format!("larp_used_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ka = format!("{:032x}", 0xaaa111u64);
        let kb = format!("{:032x}", 0xbbb222u64);
        let kc = format!("{:032x}", 0xccc333u64);
        let noted = Mutex::new(Some(Noted::default()));
        {
            let mut guard = noted.lock().unwrap();
            let n = guard.as_mut().unwrap();
            for key in [&ka, &kb, &ka] {
                let c = CompactKey16::parse(key);
                if n.used.insert(c) {
                    n.fresh_used.push(c);
                }
            }
        }
        let mut disk = None;
        assert!(save_to(&dir, &mut disk, &noted, append_shaders).unwrap().is_ok());
        let loaded = read_lines(&dir, USED_FILE);
        assert_eq!(loaded, HashSet::from([ka.clone(), kb.clone()]));
        // Second save of same key should not duplicate lines.
        {
            let mut guard = noted.lock().unwrap();
            guard.as_mut().unwrap().fresh_used.push(CompactKey16::parse(&ka));
            guard.as_mut().unwrap().fresh_used.push(CompactKey16::parse(&kc));
        }
        assert!(save_to(&dir, &mut disk, &noted, append_shaders).unwrap().is_ok());
        let raw = std::fs::read_to_string(dir.join(USED_FILE)).unwrap();
        assert_eq!(raw.lines().count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn compact_keys_are_inline_and_round_trip_hex() {
        assert_eq!(std::mem::size_of::<CompactKey16>(), 16);
        assert_eq!(std::mem::size_of::<CompactKey8>(), 8);
        let hex32 = "0123456789abcdef00112233445566ff";
        assert_eq!(CompactKey16::parse(hex32).to_string(), hex32);
        let made = super::super::make::key_of(std::iter::once(("vertex", "0123456789abcdef")), None);
        assert_eq!(CompactKey16::parse(&made).to_string(), made);
        for odd in ["", "short", "0123456789ABCDEF0123456789ABCDEF", "0123456789abcdef0123456789abcdeg"] {
            assert_eq!(CompactKey16::parse(odd), CompactKey16::parse(odd));
            assert_ne!(CompactKey16::parse(odd), CompactKey16::parse(hex32));
        }
        let h = blake3::hash(b"shader-bytes");
        assert_eq!(
            CompactKey8::from_raw(h.as_bytes()[..8].try_into().unwrap()),
            CompactKey8::parse(&h.to_hex()[..16])
        );
    }

    #[test]
    fn dispatched_keys_save_atomically_merge_torn_tail_and_create_missing_dir() {
        let dir = std::env::temp_dir().join(format!("larp_dispatched_w11_{}", std::process::id())).join("nested");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        let ka = "a".repeat(32);
        let kb = "b".repeat(32);
        let kc = "c".repeat(32);
        let kd = "d".repeat(32);

        let noted = Mutex::new(Some(Noted::default()));
        {
            let mut g = noted.lock().unwrap();
            let n = g.as_mut().unwrap();
            n.note_dispatched(&kb);
            n.note_dispatched(&ka);
            n.note_dispatched("short-invalid");
            n.note_dispatched(&"A".repeat(32));
        }
        let mut disk = None;
        // Also covers W11E-6f: `save_to` creates a missing nested directory.
        assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Ok((0, 0)))));
        let path = dir.join(DISPATCHED_FILE);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{ka}\n{kb}\n"));

        // Overwrite with an extra key and a torn last line (no newline); fresh save merges & drops tail.
        let raw_seed = [kc.as_bytes(), b"\r\nnot-hex\n\xff\xfe\n", kd.as_bytes()].concat();
        std::fs::write(&path, raw_seed).unwrap();
        assert_eq!(dispatched_in(&dir), HashSet::from([kc.clone()]));
        {
            let mut g = noted.lock().unwrap();
            g.as_mut().unwrap().note_dispatched(&kd);
        }
        assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Ok((0, 0)))));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{ka}\n{kb}\n{kc}\n{kd}\n"));

        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec![DISPATCHED_FILE]);

        // Failure restores `fresh_dispatched` for retry.
        let ke = "e".repeat(32);
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        noted.lock().unwrap().as_mut().unwrap().note_dispatched(&ke);
        assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Err(_))));
        assert_eq!(noted.lock().unwrap().as_ref().unwrap().fresh_dispatched, vec![CompactKey16::parse(&ke)]);
        std::fs::remove_dir(&path).unwrap();
        assert!(matches!(save_to(&dir, &mut disk, &noted, append_shaders), Some(Ok((0, 0)))));
        assert!(dispatched_in(&dir).contains(&ke));

        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    #[test]
    fn input_layout_subobject_guards_short_empty_and_null_semantic_names() {
        let mut rec = Record::new(true);
        let tiny = [0u8; 4];
        // SAFETY: `tiny` is valid for 4 bytes and rejected before reading +8.
        unsafe { rec.subobject(INPUT_LAYOUT, tiny.as_ptr(), tiny.len()) };
        assert!(rec.state.as_ref().unwrap().is_empty());

        let elem = D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR::null(),
            SemanticIndex: 0,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32_FLOAT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        };
        let mut empty_buf = vec![0u8; 8 + std::mem::size_of::<D3D12_INPUT_LAYOUT_DESC>()];
        let empty = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: &elem, NumElements: 0 };
        // SAFETY: aligned write into our Vec.
        unsafe { empty_buf.as_mut_ptr().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(empty) };
        unsafe { rec.subobject(INPUT_LAYOUT, empty_buf.as_ptr(), empty_buf.len()) };
        assert!(rec.state.as_ref().unwrap().is_empty());

        let one = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: &elem, NumElements: 1 };
        unsafe { empty_buf.as_mut_ptr().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(one) };
        unsafe { rec.subobject(INPUT_LAYOUT, empty_buf.as_ptr(), empty_buf.len()) };
        assert!(!rec.state.as_ref().unwrap().is_empty());
    }

    #[test]
    fn sidecar_shader_and_pipeline_indexes_roundtrip_append_and_heal() {
        let dir = std::env::temp_dir().join(format!("larp_sidecar_idx_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let s1 = b"synthetic-shader-container-one";
        let s2 = b"synthetic-shader-container-two";
        let mut shd_bin = SHADERS_TAG.to_vec();
        shd_bin.extend_from_slice(&(s1.len() as u32).to_le_bytes());
        shd_bin.extend_from_slice(s1);
        let shd_idx_path = dir.join(SHADERS_IDX_FILE);

        let idx1 = load_or_build_shader_index(&shd_bin, Some(&shd_idx_path));
        assert!(!idx1.from_cache);
        assert_eq!(idx1.entries.len(), 1);
        assert_eq!(idx1.entries[0].full_blake3, *blake3::hash(s1).as_bytes());
        let idx1_hit = load_or_build_shader_index(&shd_bin, Some(&shd_idx_path));
        assert!(idx1_hit.from_cache);
        assert_eq!(idx1_hit.entries, idx1.entries);

        // Incremental append keeps cache valid and indexes only appended record.
        shd_bin.extend_from_slice(&(s2.len() as u32).to_le_bytes());
        shd_bin.extend_from_slice(s2);
        let idx2 = load_or_build_shader_index(&shd_bin, Some(&shd_idx_path));
        assert!(!idx2.from_cache);
        assert_eq!(idx2.entries.len(), 2);
        assert_eq!(idx2.entries[1].full_blake3, *blake3::hash(s2).as_bytes());
        let idx2_hit = load_or_build_shader_index(&shd_bin, Some(&shd_idx_path));
        assert!(idx2_hit.from_cache);
        assert_eq!(idx2_hit.entries, idx2.entries);

        // Corrupt trailer rebuilds cleanly.
        let mut corrupt = std::fs::read(&shd_idx_path).unwrap();
        let last = corrupt.len() - 1;
        corrupt[last] ^= 0xFF;
        std::fs::write(&shd_idx_path, &corrupt).unwrap();
        let idx2_rebuilt = load_or_build_shader_index(&shd_bin, Some(&shd_idx_path));
        assert!(!idx2_rebuilt.from_cache);
        assert_eq!(idx2_rebuilt.entries, idx2.entries);

        // ListedShaders::indexed matches ListedShaders::new.
        let h1 = idx2.entries[0].short_hash;
        let mut by_idx = ListedShaders::indexed(&shd_bin, &idx2);
        let mut by_scan = ListedShaders::new(&shd_bin);
        assert!(Arc::ptr_eq(
            &by_idx.resolve_hash("compute", h1).unwrap(),
            &by_scan.resolve_hash("compute", h1).unwrap(),
        ));

        // Pipeline sidecar index: compute + graphics parity with `Listed::key_bytes()`.
        let mut body_c = vec![1u8, 5u8]; // compute
        body_c.extend_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        body_c.push(0u8); // no graphics state
        let mut body_g = vec![2u8, 0u8]; // vertex
        body_g.extend_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        body_g.push(1u8); // pixel
        body_g.extend_from_slice(&0xfedc_ba98_7654_3210u64.to_le_bytes());
        body_g.push(1u8); // has state
        body_g.extend_from_slice(&7u32.to_le_bytes());
        body_g.extend_from_slice(&4u32.to_le_bytes());
        body_g.extend_from_slice(&[1, 2, 3, 4]);

        let mut pipe_bin = TAG.to_vec();
        pipe_bin.extend_from_slice(&(body_c.len() as u32).to_le_bytes());
        pipe_bin.extend_from_slice(&body_c);
        let pipe_idx_path = dir.join(FILE_IDX);

        let p1 = load_or_build_pipeline_index(&pipe_bin, Some(&pipe_idx_path));
        assert!(!p1.from_cache);
        assert_eq!(p1.entries.len(), 1);
        assert!(p1.entries[0].is_compute());
        assert!(!p1.entries[0].has_state());

        // Append graphics record incrementally + verify key/sig parity + random-access decode.
        pipe_bin.extend_from_slice(&(body_g.len() as u32).to_le_bytes());
        pipe_bin.extend_from_slice(&body_g);
        let p2 = load_or_build_pipeline_index(&pipe_bin, Some(&pipe_idx_path));
        assert_eq!(p2.entries.len(), 2);
        assert!(!p2.entries[1].is_compute());
        assert!(p2.entries[1].has_state());

        let parsed = parse(&pipe_bin).0;
        assert_eq!(p2.entries[0].pipeline_key, parsed[0].key_bytes());
        assert_eq!(p2.entries[1].pipeline_key, parsed[1].key_bytes());
        assert_eq!(
            prepare_at(&pipe_bin, &p2.entries[1]).unwrap().shaders_slice(),
            [("vertex", 0x0123_4567_89ab_cdef), ("pixel", 0xfedc_ba98_7654_3210)],
        );

        let p2_hit = load_or_build_pipeline_index(&pipe_bin, Some(&pipe_idx_path));
        assert!(p2_hit.from_cache);
        assert_eq!(p2_hit.entries, p2.entries);

        // Truncated source file invalidates sidecar cleanly.
        pipe_bin.truncate(TAG.len() + 4 + body_c.len());
        let p_trunc = load_or_build_pipeline_index(&pipe_bin, Some(&pipe_idx_path));
        assert!(!p_trunc.from_cache);
        assert_eq!(p_trunc.entries.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "offline timing: LARP_LIST_BENCH_DIR is a private, populated pipeline cache"]
    fn compare_listed_shader_resolution() {
        use std::time::Instant;
        let Some(dir) = std::env::var_os("LARP_LIST_BENCH_DIR").map(std::path::PathBuf::from) else { return };
        let recipes = parse(&std::fs::read(dir.join(FILE)).unwrap()).0;
        let bytes = std::fs::read(dir.join(SHADERS_FILE)).unwrap();
        let mut expected = None;
        for fast in [false, true, true, false] {
            let began = Instant::now();
            let mut stored = ListedShaders::new(&bytes);
            let mut used = 0;
            let mut fingerprint = blake3::Hasher::new();
            for r in &recipes {
                for (stage, short) in &r.shaders {
                    let s = if fast { stored.resolve(stage, short).unwrap() }
                        else { super::super::shader(stage, stored.entries.get(&u64::from_str_radix(short, 16).unwrap()).unwrap().2) };
                    fingerprint.update(s.stage.as_bytes());
                    fingerprint.update(s.hash.as_bytes());
                    used += 1;
                }
            }
            let digest = fingerprint.finalize();
            assert_eq!(expected.get_or_insert(digest), &digest);
            println!("listed resolver cached={fast} records={} references={used} containers={} ms={:.2}", recipes.len(), stored.entries.len(), began.elapsed().as_secs_f64() * 1000.0);
        }
    }

    #[test]
    fn key_lines_accept_utf8_bom_only_at_byte_zero() {
        let a = "0123456789abcdef0123456789abcdef";
        let b = "fedcba9876543210fedcba9876543210";
        let bom_start = format!("\u{feff}{a}\r\n{b}\n");
        assert_eq!(parse_key_lines(&bom_start), HashSet::from([a.to_owned(), b.to_owned()]));
        assert_eq!(dispatched_index(bom_start.as_bytes()).len(), 2);
        let bom_mid = format!("{a}\n\u{feff}{b}\n");
        assert_eq!(dispatched_index(bom_mid.as_bytes()).len(), 1);
    }

    #[test]
    fn seed_missing_lists_writes_pure_hex_without_overwriting_existing() {
        let dir = std::env::temp_dir().join(format!(
            "larp-created-seed-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let existing = "0123456789abcdef0123456789abcdef\n";
        std::fs::write(dir.join(USED_FILE), existing).unwrap();

        assert_eq!(seed_missing_lists(&dir), 2);
        assert_eq!(std::fs::read_to_string(dir.join(USED_FILE)).unwrap(), existing);
        let quads = read_lines(&dir, QUADS_FILE);
        let dispatched = dispatched_in(&dir);
        assert!(!quads.is_empty() && quads.iter().all(|k| is_valid_dispatched_key(k)));
        assert!(!dispatched.is_empty() && dispatched.iter().all(|k| is_valid_dispatched_key(k)));
        assert_eq!(seed_missing_lists(&dir), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_shader_to_pipelines_indexes_and_dedups_keys() {
        let mut pipe_bytes = TAG.to_vec();
        let mut make_rec = |shader_hashes: &[(u8, u64)]| -> (u64, u32) {
            let mut body = vec![shader_hashes.len() as u8];
            for &(stage, hash) in shader_hashes {
                body.push(stage);
                body.extend_from_slice(&hash.to_le_bytes());
            }
            body.push(0); // non-stream (no subobjects)
            let offset = (pipe_bytes.len() + 4) as u64;
            pipe_bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
            pipe_bytes.extend_from_slice(&body);
            (offset, body.len() as u32)
        };
        let (off_a, len_a) = make_rec(&[(0, 0xAAAA_BBBB_CCCC_DDDD), (1, 0x1111_2222_3333_4444)]);
        let (off_b, len_b) = make_rec(&[(0, 0xAAAA_BBBB_CCCC_DDDD), (0, 0xAAAA_BBBB_CCCC_DDDD)]);
        let key_a = [0xAAu8; 16];
        let key_b = [0xBBu8; 16];
        let idx = PipelineIndex {
            entries: vec![
                PipelineIdxEntry {
                    pipeline_key: key_a,
                    shader_set_sig: [1; 16],
                    primary_hash: 0xAAAA_BBBB_CCCC_DDDD,
                    offset: off_a,
                    len: len_a,
                    flags: 0,
                },
                PipelineIdxEntry {
                    pipeline_key: key_b,
                    shader_set_sig: [2; 16],
                    primary_hash: 0xAAAA_BBBB_CCCC_DDDD,
                    offset: off_b,
                    len: len_b,
                    flags: 0,
                },
            ],
            whole: pipe_bytes.len() as u64,
            from_cache: true,
        };
        let rev = build_shader_to_pipelines(&pipe_bytes, &idx);
        assert_eq!(rev.get(&0xAAAA_BBBB_CCCC_DDDD).map(Vec::as_slice), Some(&[key_a, key_b][..]));
        assert_eq!(rev.get(&0x1111_2222_3333_4444).map(Vec::as_slice), Some(&[key_a][..]));
        assert!(!rev.contains_key(&0xDEAD_BEEF));
    }

    #[test]
    fn emit_rules_stamp_tracks_light_atlas_ptfx_kill_switch() {
        let base = emit_rules_stamp_with_env(None, None, None, None, None, None).unwrap();
        for on in ["", "1", "true", "on", "yes"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, Some(std::ffi::OsStr::new(on)), None, None, None).unwrap(),
                base,
                "enabled/unset value {on:?} must preserve baseline emit_rules_stamp"
            );
        }
        let off = emit_rules_stamp_with_env(None, None, Some(std::ffi::OsStr::new("0")), None, None, None).unwrap();
        assert_ne!(off, base, "LARP_W3_LIGHT_ATLAS_PTFX=0 must refresh created-rules.idx");
        for v in [" 0 ", "false", "OFF", "no"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, Some(std::ffi::OsStr::new(v)), None, None, None).unwrap(),
                off,
                "disabled value {v:?} must match LARP_W3_LIGHT_ATLAS_PTFX=0 stamp"
            );
        }
    }

    #[test]
    fn emit_rules_stamp_tracks_low_light_history_kill_switch() {
        let base = emit_rules_stamp_with_env(None, None, None, None, None, None).unwrap();
        for on in ["", "1", "true", "on", "yes"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, Some(std::ffi::OsStr::new(on)), None, None).unwrap(),
                base,
                "enabled/unset value {on:?} must preserve baseline emit_rules_stamp"
            );
        }
        let off = emit_rules_stamp_with_env(None, None, None, Some(std::ffi::OsStr::new("0")), None, None).unwrap();
        assert_ne!(off, base, "LARP_LOW_LIGHT_HISTORY=0 must refresh created-rules.idx");
        for v in [" 0 ", "false", "OFF", "no"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, Some(std::ffi::OsStr::new(v)), None, None).unwrap(),
                off,
                "disabled value {v:?} must match LARP_LOW_LIGHT_HISTORY=0 stamp"
            );
        }
    }

    #[test]
    fn emit_rules_stamp_tracks_probe_temporal_32f_and_haze_blur_kill_switches() {
        let base = emit_rules_stamp_with_env(None, None, None, None, None, None).unwrap();
        for on in ["", "1", "true", "on", "yes"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, None, Some(std::ffi::OsStr::new(on)), None).unwrap(),
                base,
                "enabled/unset LARP_PROBE_TEMPORAL_32F={on:?} must preserve baseline stamp"
            );
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, None, None, Some(std::ffi::OsStr::new(on))).unwrap(),
                base,
                "enabled/unset LARP_HAZE_BLUR_INVARIANT={on:?} must preserve baseline stamp"
            );
        }
        let probe_off =
            emit_rules_stamp_with_env(None, None, None, None, Some(std::ffi::OsStr::new("0")), None).unwrap();
        assert_ne!(probe_off, base, "LARP_PROBE_TEMPORAL_32F=0 must refresh created-rules.idx");
        let haze_off =
            emit_rules_stamp_with_env(None, None, None, None, None, Some(std::ffi::OsStr::new("0"))).unwrap();
        assert_ne!(haze_off, base, "LARP_HAZE_BLUR_INVARIANT=0 must refresh created-rules.idx");
        assert_ne!(probe_off, haze_off);
        for v in [" 0 ", "false", "OFF", "no"] {
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, None, Some(std::ffi::OsStr::new(v)), None).unwrap(),
                probe_off,
                "disabled LARP_PROBE_TEMPORAL_32F={v:?} must match =0 stamp"
            );
            assert_eq!(
                emit_rules_stamp_with_env(None, None, None, None, None, Some(std::ffi::OsStr::new(v))).unwrap(),
                haze_off,
                "disabled LARP_HAZE_BLUR_INVARIANT={v:?} must match =0 stamp"
            );
        }
    }

    #[test]
    fn emit_rules_stamp_tracks_ultra_gi_reflections_without_busting_global_profile() {
        let prev = larp_shader::emit::host_ultra_gi_reflections();
        larp_shader::emit::set_host_ultra_gi_reflections(false);
        let stamp_off = emit_rules_stamp();
        let prof_off = crate::shader_cache::host_profile_hash(false);
        larp_shader::emit::set_host_ultra_gi_reflections(true);
        let stamp_on = emit_rules_stamp();
        let prof_on = crate::shader_cache::host_profile_hash(false);
        larp_shader::emit::set_host_ultra_gi_reflections(prev);
        assert_ne!(stamp_off, stamp_on, "created-rules.idx must refresh on ultra_gi_reflections toggle");
        assert_eq!(prof_off, prof_on, "global host_profile_hash must not bust all 87k shaders for 2 reflection shaders");
    }

    #[test]
    fn emit_rules_stamp_tracks_tune_json_and_override_packs() {
        let scratch = registration_tests::TestDir::new();
        let baseline = emit_rules_stamp_with_inputs(None, None).unwrap();
        assert_eq!(emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap(), baseline);

        // Unrelated non-JSON files under shader_overrides/ must not churn the stamp.
        let ov_dir = scratch.0.join("shader_overrides");
        std::fs::create_dir_all(&ov_dir).unwrap();
        std::fs::write(ov_dir.join("notes.txt"), b"ignore me").unwrap();
        assert_eq!(emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap(), baseline);

        // Exe-adjacent shader_tune_table.json invalidates when added or edited.
        let tune_path = scratch.0.join("shader_tune_table.json");
        std::fs::write(&tune_path, b"{\"0000000000000001\":{}}").unwrap();
        let with_tune_a = emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap();
        assert_ne!(with_tune_a, baseline);
        std::fs::write(&tune_path, b"{\"0000000000000002\":{}}").unwrap();
        let with_tune_b = emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap();
        assert_ne!(with_tune_b, with_tune_a);
        // LARP_SHADER_TUNE_JSON=0 skips exe-adjacent tune table and produces its own stable stamp.
        let with_tune_off =
            emit_rules_stamp_with_inputs(Some(&scratch.0), Some(std::ffi::OsStr::new("0"))).unwrap();
        assert_ne!(with_tune_off, with_tune_b);
        std::fs::remove_file(&tune_path).unwrap();
        assert_eq!(emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap(), baseline);

        // Sorted shader_overrides/*.json invalidates when added or edited.
        let ov_foo = ov_dir.join("foo.json");
        std::fs::write(&ov_foo, b"{\"a\":1}").unwrap();
        let with_ov_a = emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap();
        assert_ne!(with_ov_a, baseline);
        std::fs::write(&ov_foo, b"{\"a\":2}").unwrap();
        let with_ov_b = emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap();
        assert_ne!(with_ov_b, with_ov_a);
        // Case-insensitive .JSON extension is tracked identically.
        std::fs::write(ov_dir.join("bar.JSON"), b"{}").unwrap();
        let with_ov_c = emit_rules_stamp_with_inputs(Some(&scratch.0), None).unwrap();
        assert_ne!(with_ov_c, with_ov_b);
    }

    #[test]
    fn append_lines_checked_blocks_concurrent_writer_and_preserves_clean_prefix() {
        let scratch = registration_tests::TestDir::new();
        let path = scratch.0.join("used-pipelines.txt");
        append_lines_checked(&path, "aaaa\n", true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "aaaa\n");

        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let _holder = OpenOptions::new()
                .write(true)
                .share_mode(1)
                .open(&path)
                .unwrap();
            assert!(
                append_lines_checked(&path, "bbbb\n", false).is_err(),
                "second writer must be refused while first holds FILE_SHARE_READ"
            );
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "aaaa\n");
        }

        append_lines_checked(&path, "cccc\n", false).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "aaaa\ncccc\n");
    }

    #[test]
    fn shader_catalog_spawn_scoped_failure_returns_none_for_sequential_fallback() {
        let entry = ShaderIdxEntry {
            short_hash: 1,
            full_blake3: [0u8; 32],
            offset: 0,
            len: 0,
            flags: 0,
        };
        let jobs = [("compute", &entry); 4];
        let rules = crate::host::FastMap::default();
        for fail_at in 0..4 {
            let mut attempts = 0usize;
            let res = spawn_shader_resolve_scoped(&jobs, 1, &[], None, &rules, |i| {
                assert_eq!(i, attempts);
                attempts += 1;
                i != fail_at
            });
            assert!(res.is_none(), "fail_at={fail_at} must return None cleanly");
            assert_eq!(attempts, fail_at + 1);
        }
    }

    #[test]
    fn index_pipelines_from_deduplicates_duplicate_keys_and_compacts_cached_idx() {
        let scratch = registration_tests::TestDir::new();
        let make_compute = |hash: u64| -> Vec<u8> {
            let mut body = vec![1u8, 5u8];
            body.extend_from_slice(&hash.to_le_bytes());
            body.push(0u8);
            body
        };
        let mut body_g = vec![2u8, 0u8];
        body_g.extend_from_slice(&0x0123_4567_89ab_cdefu64.to_le_bytes());
        body_g.push(1u8);
        body_g.extend_from_slice(&0xfedc_ba98_7654_3210u64.to_le_bytes());
        body_g.push(0u8);

        let body_c1 = make_compute(0x1111_2222_3333_4444);
        let body_c2 = make_compute(0x5555_6666_7777_8888);

        let mut pipe_bin = TAG.to_vec();
        for body in [&body_c1, &body_g, &body_c1, &body_c2] {
            pipe_bin.extend_from_slice(&(body.len() as u32).to_le_bytes());
            pipe_bin.extend_from_slice(body);
        }

        let mut entries = Vec::new();
        let whole = index_pipelines_from(&pipe_bin, 0, &mut entries);
        assert_eq!(whole, pipe_bin.len() as u64);
        assert_eq!(entries.len(), 3);
        let parsed = parse(&pipe_bin).0;
        assert_eq!(entries[0].pipeline_key, parsed[0].key_bytes());
        assert_eq!(entries[1].pipeline_key, parsed[1].key_bytes());
        assert_eq!(entries[2].pipeline_key, parsed[3].key_bytes());
        assert_eq!(entries[0].offset, (TAG.len() + 4) as u64);

        // Incremental scan also skips keys already present in `entries` while advancing `whole`.
        pipe_bin.extend_from_slice(&(body_g.len() as u32).to_le_bytes());
        pipe_bin.extend_from_slice(&body_g);
        let whole2 = index_pipelines_from(&pipe_bin, whole, &mut entries);
        assert_eq!(whole2, pipe_bin.len() as u64);
        assert_eq!(entries.len(), 3);

        // Legacy `.idx` containing duplicate rows is compacted on load and clean on the next hit.
        let idx_path = scratch.0.join(FILE_IDX);
        let dup_entries = vec![entries[0], entries[1], entries[0], entries[2]];
        let encoded = encode_pipeline_idx(&pipe_bin, whole2, &dup_entries).unwrap();
        write_idx_atomic(&idx_path, &encoded).unwrap();
        let compacted = load_or_build_pipeline_index(&pipe_bin, Some(&idx_path));
        assert!(!compacted.from_cache);
        assert_eq!(compacted.whole, whole2);
        assert_eq!(compacted.entries, entries);

        let hit = load_or_build_pipeline_index(&pipe_bin, Some(&idx_path));
        assert!(hit.from_cache);
        assert_eq!(hit.whole, whole2);
        assert_eq!(hit.entries, entries);
    }

    #[cfg(windows)]
    #[test]
    fn save_lock_serializes_and_times_out_cleanly() {
        let scratch = registration_tests::TestDir::new();
        let first = SaveLock::acquire(&scratch.0, SAVE_LOCK_TIMEOUT).unwrap();
        let err = SaveLock::acquire(&scratch.0, std::time::Duration::from_millis(60))
            .err()
            .expect("second SaveLock must fail while first is held");
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
        drop(first);
        let _second = SaveLock::acquire(&scratch.0, SAVE_LOCK_TIMEOUT).unwrap();
    }
}
