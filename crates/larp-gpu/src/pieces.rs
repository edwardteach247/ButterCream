//! Buffers of streamed memory on the card: pieces of the layer's own
//! buffers, named by addresses of the layer's.
//!
//! **What the title does.** A buffer object (`rage_gpu_buffer`) holds its
//! CPU memory at +0x18 and the address the GPU reads at +0x38 (for bind & 4
//! a constant-view record made from it). The title's `gbuf_create_resource`
//! is the one writer of both for the buffers it creates and those placed in
//! a streamed resource; on the console the two are the same bytes. The
//! streaming allocator's arena (`crate::pager`) holds the system copy of
//! every streamed buffer: the bytes the loader read, final from the place
//! to the release (`crate::streamed`), and a vertex copy's bytes, written
//! at each of its fills.
//!
//! **What is done with it.** The front end replaces `gbuf_create_resource`
//! (`apps/larp` `pieces.rs`): a buffer whose memory lies in the arena
//! gets a piece here ([`make`]), its +0x18 stays the system copy and its
//! +0x38 is the piece's address, and the title's readers of +0x38 as a GPU
//! address (the root view setters, the ray-tracing geometry, its views and
//! resource objects, made from it by the title's own callers) name the
//! piece. Its readers of +0x18 as one are rewritten to read +0x38.
//!
//! - **The address.** A range the front end reserves beside the arena at
//!   start-up, by the same call, and never backs with memory ([`open`]): a
//!   piece's address is a number under the title's 40 bits, held wherever
//!   the title and the layer hold a title address (views, records, the
//!   raw-view directory), told apart by a range test ([`holds`]), and a CPU
//!   access through one faults at once. Each [`LARGE`] bytes of the range
//!   is a slot: a large buffer's, or one of an own buffer's.
//! - **The buffers.** Large buffers: buffers on the card of [`LARGE`]
//!   bytes (one raw-view section, `crate::memory`), which shaders may write
//!   (the compute graph's constants are written by programs), made as they
//!   are needed; pieces take their first [`LARGE`] - [`TAIL`] bytes, so a
//!   read rounded up past a piece at the end (a constant view's size to
//!   256, the packed indices' estimate) stays inside the buffer. A piece
//!   over half of one gets a committed buffer of its own, of its size and
//!   the tail.
//! - **A large buffer's memory** is where its pieces lie. The buffer is a
//!   reserved one (`crate::sparse`, class `Geometry`), its memory mapped in
//!   chunks of [`CHUNK`]: a piece holds the chunks it lies on from its
//!   making until its space is free again, and a chunk no piece holds is
//!   unmapped after the reserved buffers' idle time. So the card holds the
//!   pieces' bytes on [`CHUNK`], not [`LARGE`] bytes a buffer: a drive as a
//!   Series S had 611 MB of pieces in four large buffers, 1,024 MB. Pieces
//!   are placed first fit, which keeps them low and the chunks few. Where
//!   the host cannot do it (`crate::sparse` has from which tier and why)
//!   the buffer is committed whole.
//! - **A piece** is a range of one: on 256 bytes (a constant view's
//!   alignment), its length the buffer's count times stride rounded up to
//!   256. Free space per large buffer: a first-fit list in 256-byte units.
//! - **Bytes up.** At the making the system copy's bytes are read into
//!   upload memory on the making thread (a placed buffer's are final then);
//!   a vertex copy's go up again at each fill ([`filled`]). The copies go
//!   to the copy queue ahead of the next host submission, which runs behind
//!   them (`Host::pieces_send`, [`take`]). Upload bytes waiting are bounded
//!   ([`MOST`]): a making past the bound waits for a submission to take
//!   them, at most a second. The table's lock protects the table: upload
//!   memory is made with no lock held and installed under the lock
//!   afterwards ([`upload`]).
//! - **A piece lives as long as its buffer object.** It is made where the
//!   title makes the object's resource (`gbuf_create_resource`) and
//!   released where the title ends it: `gbuf_release`, which every buffer
//!   class's destructor reaches while the object has memory or a resource,
//!   and which the title also calls on an object it will make again
//!   ([`ended`], told by the front end's detour). Some placed objects the
//!   title never ends: their headers are file data in a chunk, gone when
//!   the chunk is used again.
//!   Those are released
//!   with the system copy: every piece whose system range meets memory the
//!   streaming allocator takes back, a block or a small page's slots
//!   (`crate::pager`, [`released`]), whatever the memory was handed out
//!   for. A released piece's space, and an own buffer's slots, are free
//!   again once the host submissions started before the release have
//!   finished. The title releases memory and waits for no GPU work, and
//!   nothing of its ties a release to the lists that name the buffer:
//!   a list it recorded before a release and sends after the rest reads
//!   what the space holds by then, as the console's card reads memory the
//!   title has freed.
//! - **Several buffer objects over the same bytes.** The title makes more
//!   than one buffer object over one range, or over a part of another's (a
//!   geometry's vertex buffer and its meshlet descriptors' buffers; the
//!   instance lists of map data, each a part of the data another object
//!   holds). Each object has a piece of its own, with the bytes as they
//!   are at its making: nothing is concluded from two objects' addresses
//!   meeting, as nothing tells whether the earlier one is still the
//!   title's. The title's CPU code writes no placed buffer's bytes after
//!   the load, so the copies are equal; a program's write through one
//!   object is not seen through another (the compute graph's constants,
//!   the one place the title does that, name their source's piece:
//!   [`alias_source`]). The makings over bytes a live piece has are
//!   counted, with those bytes.
//! - **Found** by address (a bind; the layer's reads, [`system`]), by
//!   system range (the release, the fills) and by buffer object (the
//!   compute graph's constants, [`alias_source`]).
//!
//! **A bind.** Each large or own buffer has one host copy object
//! (`Shadow::pieces`), owned (the card's memory is the only holder) and
//! never refreshed; `crate::shadow` `found` answers an address in the range
//! with it ([`answer`]) before anything else, so every path that reaches
//! the card through a title address serves pieces with no change. Shader
//! writes declared into one mark the piece ([`gpu_written`]): it is the
//! GPU's from then on, and nothing is copied back.
//!
//! **Where the layer itself reads or writes memory at an address it was
//! given**, a piece's address is not memory. A read goes to the piece's
//! system copy ([`readable`]), counted when a program was declared to
//! write the piece; a write is refused and counted ([`refused`]); none is
//! expected. A copy to or from a piece is made on the card (`crate::list`
//! `copy_owned`).
//!
//! Diagnostics builds count it in the frame lines ([`report`]), with the
//! title's premises the design rests on.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::shadow::Shadow;

/// A large buffer's bytes, and a slot of the address range.
pub(crate) const LARGE: u64 = 256 << 20;
/// The bytes at the end of every buffer no piece takes.
const TAIL: u64 = 1 << 20;
/// A piece's alignment and unit.
const UNIT: u64 = 256;
/// The units of a large buffer pieces may take.
const UNITS: u32 = ((LARGE - TAIL) / UNIT) as u32;
/// A piece over this many bytes gets a buffer of its own.
const OWN: u64 = LARGE / 2;
/// Default sparse geometry chunk size: 4 MiB on >= 10 GiB GPUs (minimal
/// `UpdateTileMappings` traffic; 8 exact chunks per 32 MiB `CardGeometry` heap)
/// and 1 MiB on < 10 GiB GPUs (cuts wasted sparse geometry footprint on 8 GB cards).
/// Override with `LARP_GEOMETRY_CHUNK_MB` (`1`, `2`, `4`, or `8` MiB).
const SMALL_CARD_THRESHOLD: u64 = 10 << 30;

static HELD_FIT_HITS: AtomicU64 = AtomicU64::new(0);
static HELD_FIT_MISSES: AtomicU64 = AtomicU64::new(0);

fn decide_held_fit(env: Option<&str>, compact_chunks: bool) -> bool {
    match env.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => compact_chunks,
    }
}

/// Prefer already-mapped `1 MiB` sparse geometry chunks before allocating fresh
/// chunks (`LARP_PIECES_HELD_FIT=0|1`). Defaults OFF on `tight_dxr_vram` and
/// `ultra_low_vram` (where `compact::chunks()` runs `4 MiB / 16f` compaction
/// without `held_fit`); still enabled when `LARP_CHUNK_COMPACT=1` or
/// `LARP_PIECES_HELD_FIT=1` is passed explicitly.
fn held_fit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let compact = crate::compact::chunks_explicit_on();
    let env = std::env::var("LARP_PIECES_HELD_FIT").ok();
    let cached = crate::cardmem::cached_figures();
    let host_ready = crate::host::host_if_initialized().is_some();
    if !host_ready || cached.or_else(crate::cardmem::figures).is_none_or(|f| f.budget == 0) {
        return decide_held_fit(env.as_deref(), compact);
    }
    *ON.get_or_init(|| {
        let on = decide_held_fit(env.as_deref(), compact);
        if on || env.is_some() {
            tracing::info!(
                on,
                compact,
                "pieces: held_fit configured (LARP_PIECES_HELD_FIT=0|1 overrides)"
            );
        }
        on
    })
}

/// Free runs of a large buffer checked for room inside already-mapped sparse
/// chunks before falling back to best-fit (`ultra_low_vram` or explicit
/// `LARP_PIECES_HELD_FIT=1`). Bounded to 16 stack-allocated low-address probes
/// so `STATE.write()` never heap-allocates or fragments high-address runs.
const FIT_LOOK: usize = 16;

fn parse_chunk_bytes(raw: Option<&str>, vram_bytes: u64, compact_chunks: bool) -> u64 {
    if let Some(mb) = raw.and_then(|v| v.trim().parse::<u64>().ok())
        && matches!(mb, 1 | 2 | 4 | 8)
    {
        return mb << 20;
    }
    if compact_chunks || (vram_bytes > 0 && vram_bytes < SMALL_CARD_THRESHOLD) {
        1 << 20
    } else {
        4 << 20
    }
}

fn chunk_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    if let Some(&bytes) = BYTES.get() {
        return bytes;
    }
    // Do not latch (or create the device via `host()`) before the Host
    // exists: the small-card tier would pin to the 0-VRAM fallback.
    let Some(host) = crate::host::host_if_initialized() else {
        return parse_chunk_bytes(
            std::env::var("LARP_GEOMETRY_CHUNK_MB").ok().as_deref(),
            0,
            crate::compact::chunks_explicit_on(),
        );
    };
    let vram = host.adapter_memory();
    let compact = crate::compact::chunks_explicit_on();
    *BYTES.get_or_init(|| {
        let bytes = parse_chunk_bytes(std::env::var("LARP_GEOMETRY_CHUNK_MB").ok().as_deref(), vram, compact);
        tracing::info!(chunk_mb = bytes >> 20, vram_mb = vram >> 20, compact, "pieces: sparse geometry chunk size");
        bytes
    })
}
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const UPLOAD: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// The most upload bytes that wait for a submission before a making waits.
const MOST: u64 = 256 << 20;
/// The most bytes that wait for a submission however many waits ran out
/// (more only as one upload alone).
const LIMIT: u64 = 4 * MOST;
/// The arena's bytes one entry of the index by system copy stands for.
const REACH: usize = 1 << 16;

/// The reserved range: start and length (0 before [`open`]).
static RANGE: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The address range `[base, base + len)` was reserved for pieces (by the
/// front end, beside the arena, before the title runs).
pub fn open(base: usize, len: usize) {
    let slots = len as u64 / LARGE;
    RANGE[0].store(base as u64, Relaxed);
    RANGE[1].store(slots * LARGE, Relaxed);
    *SHADOWS.write().unwrap_or_else(|e| e.into_inner()) = vec![None; slots as usize];
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", slots * LARGE),
        slots,
        "pieces: buffers of streamed memory are named by addresses in this range"
    );
}

/// The address range could not be reserved: no buffer gets a piece (said).
pub fn not_reserved(len: usize) {
    tracing::warn!(
        len = format_args!("{len:#x}"),
        "pieces: their address range could not be reserved; streamed buffers are served from title memory"
    );
}

/// Whether `[at, at + len)` starts in the range of pieces' addresses.
#[inline(always)]
pub fn holds(at: u64, len: u64) -> bool {
    let _ = len;
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    at.wrapping_sub(base) < size
}

/// Whether the watch `[start, end)` touches the synthetic address
/// reservation (`#5071`). A watch can start below it, unlike an address passed to `answer`.
#[inline(always)]
pub(crate) fn meets_reservation(start: u64, end: u64) -> bool {
    let (base, size) = (RANGE[0].load(Relaxed), RANGE[1].load(Relaxed));
    start < end && size != 0 && end > base && (start < base || start - base < size)
}

/// The classes of buffer objects a piece is counted by: the vtables of a
/// buffer placed in a streamed resource (`gbuf_place_from_resource`) and of
/// a vertex buffer (`gbuf_vertex_buffer_create`; in the arena, a vertex
/// copy's). Set by the front end before the title runs.
static CLASSES: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

pub fn classes(placed: usize, vertex: usize) {
    CLASSES[0].store(placed, Relaxed);
    CLASSES[1].store(vertex, Relaxed);
}

/// A piece's kind, by its buffer object's class; for the report only.
/// The class of placed buffers is also that of the title's plain buffer
/// objects whose bind has no vertex, index or constant bit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Placed = 0,
    VertexCopy = 1,
    Other = 2,
}

#[cfg(feature = "diagnostics")]
const KINDS: [&str; 3] = ["placed", "vertex copy", "other"];

fn kind_of(vtable: usize) -> Kind {
    if vtable != 0 && vtable == CLASSES[0].load(Relaxed) {
        Kind::Placed
    } else if vtable != 0 && vtable == CLASSES[1].load(Relaxed) {
        Kind::VertexCopy
    } else {
        Kind::Other
    }
}

struct Piece {
    /// Which making this is (a copy queued for an older one is dropped).
    id: u64,
    /// A compute alias may name this piece only after its first upload
    /// is queued or written. The object index is needed earlier for retirement.
    ready: AtomicBool,
    /// The slot of its buffer, its offset there and its bytes (on 256).
    slot: u32,
    offset: u64,
    len: u64,
    /// The system copy: the buffer object's memory, and the bytes it uses
    /// (count x stride).
    system: usize,
    used: usize,
    object: usize,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    bind: u16,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    kind: Kind,
    /// A program was declared to write it.
    written: bool,
    /// How often the title has filled it again ([`filled`]): bytes read for
    /// a late fill before the last of them are old ([`fill_late`]).
    fills: u64,
    /// Interior 4 KiB CPU backing pages were soft-decommitted after GPU upload
    /// (Wave 4D-1 / V3-4.5); CPU readers must treat this piece as GPU-only.
    decommitted: bool,
    /// Owning buffer object (`by_object`) is still live; piece stays alive while
    /// `owner_alive || alias_refs > 0` (`FN2-MEM.2` interval dedup).
    owner_alive: bool,
    /// Count of live read-only `AliasView`s sharing this master piece's VRAM.
    alias_refs: u32,
    /// Pager block generation when registered as a dedup master (0 = ineligible).
    pager_block_gen: u64,
    /// Two-stage content-addressed VRAM dedup key (`NS3-2.3`): fast 64-bit
    /// sampled signature (`0` = not indexed) and lazily verified 256-bit BLAKE3
    /// digest cached once a second buffer hits the same `(used, quick_sig)` bucket.
    quick_sig: u64,
    content_hash: Option<[u8; 32]>,
    /// Thread currently performing the initial `go_up()` for a pre-registered
    /// pending-upload master (prevents self-deadlock on re-entrant `make`).
    uploader: Option<std::thread::ThreadId>,
    /// The chunks of its buffer it lies on, where the buffer is a reserved
    /// one: they keep their memory while this is held.
    span: Option<crate::sparse::Span>,
    /// A bind was answered from it (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound: bool,
}

pub(crate) use larp_vram::{DedupMiss, GeometrySlabIndex, SlabProbe, is_gpu_only_decommit_bind, is_gpu_writable_bind};
// Bucket 4 tombstone: old bind=9 decommit canary deleted (`970m-lead` proved 0 callers in VRAM
// interval-dedup; routed CPU-read `bind=9` `VB|SRV` pages to `MEM_DECOMMIT`, causing 256+ READ faults in 2-3 ms).

/// Read-only aliased buffer object sharing a live master piece's VRAM with
/// 0 upload bytes and 0 extra allocation (`FN2-MEM.2` / `NS3-2.3`).
#[derive(Clone, Copy)]
struct AliasView {
    master_address: u64,
    master_id: u64,
    view_address: u64,
    system: usize,
    used: usize,
    pager_block_gen: u64,
    bind: u16,
    kind: Kind,
    /// `true` when deduplicated across disjoint `pager` chunks by exact 256-bit
    /// BLAKE3 content equality; tracked in `alias_by_system` and eligible for
    /// live owner promotion if the original master's `pager` chunk is released.
    is_content_alias: bool,
}

/// Minimum byte length eligible for cross-chunk content-addressed VRAM dedup.
const CONTENT_DEDUP_MIN_BYTES: usize = 32;
/// Maximum distinct masters tracked per `(len, quick_sig)` bucket (O(1) worst case).
const CONTENT_BUCKET_CAP: usize = 16;

/// Entry stored inside `State::content_by_quick[(len, quick_sig)]`.
#[derive(Clone, Copy)]
struct ContentEntry {
    address: u64,
    id: u64,
}

/// Inline system-range entry for cross-chunk content aliases so `pieces::released`
/// detaches aliases cleanly when their own `pager` chunk is freed.
#[derive(Clone, Copy)]
struct AliasSystemEntry {
    object: usize,
    system: usize,
    end: usize,
}

impl AliasSystemEntry {
    #[inline]
    fn new(object: usize, system: usize, used: usize) -> Self {
        Self { object, system, end: system.saturating_add(used.max(1)) }
    }

    #[inline]
    fn meets(self, a: usize, b: usize) -> bool {
        self.system < b && a < self.end
    }
}

/// Stage-A sampled signature computed lock-free outside `STATE`.
#[derive(Clone, Copy)]
struct QuickSig {
    sig: u64,
    full_hash: Option<[u8; 32]>,
}

/// Strictly read-only buffer classes safe for cross-chunk content-addressed VRAM
/// deduplication (`NS3-2.3`).
///
/// Live `a8-cardtimes` diagnostics proved shaders declare UAV writes (`~55/f`,
/// `236 MB`) exclusively into `Kind::Placed && bind == 0x8` pieces (`0.00/f` for
/// `Kind::Other`, `bind == 0x9`, `bind == 0x4`, `bind == 0x1..=0x3`). Therefore
/// `Kind::Placed && bind == 0x8` is strictly excluded from content deduplication.
#[inline]
const fn is_content_dedup_eligible(kind: Kind, bind: u16, len: usize) -> bool {
    if len < CONTENT_DEDUP_MIN_BYTES || is_gpu_writable_bind(bind) {
        return false;
    }
    match kind {
        Kind::Placed => matches!(bind, 0x1 | 0x2 | 0x3 | 0x4 | 0x9),
        Kind::Other => matches!(bind, 0x1 | 0x2 | 0x3 | 0x4 | 0x8 | 0x9),
        Kind::VertexCopy => false,
    }
}

/// Fast (~20–60 ns) VEH-safe sampled content signature over `[system, system + len)`.
/// For `len <= 256`, hashes the entire buffer with BLAKE3 immediately so no
/// second pass is ever needed. Larger buffers sample 4×64 B windows (`0`,
/// `len/3`, `2*(len/3)`, `len-64`) to cut zero-padded vertex/CBV collisions.
/// Returns `None` if `safecopy::copy_known` fails or the range wraps.
fn quick_content_sig(system: usize, len: usize) -> Option<QuickSig> {
    if len < CONTENT_DEDUP_MIN_BYTES || system == 0 {
        return None;
    }
    system.checked_add(len)?;
    let mut sample = [0u8; 256];
    if len <= sample.len() {
        if !crate::safecopy::copy_known(system as *const u8, sample.as_mut_ptr(), len) {
            return None;
        }
        let hash = *blake3::hash(&sample[..len]).as_bytes();
        let sig = u64::from_le_bytes(hash[..8].try_into().unwrap()) | 1;
        return Some(QuickSig { sig, full_hash: Some(hash) });
    }
    let max_off = len - 64;
    let w1 = (len / 3).min(max_off);
    let w2 = ((len / 3) * 2).min(max_off);
    if !crate::safecopy::copy_known(system as *const u8, sample[0..64].as_mut_ptr(), 64)
        || !crate::safecopy::copy_known((system + w1) as *const u8, sample[64..128].as_mut_ptr(), 64)
        || !crate::safecopy::copy_known((system + w2) as *const u8, sample[128..192].as_mut_ptr(), 64)
        || !crate::safecopy::copy_known((system + max_off) as *const u8, sample[192..256].as_mut_ptr(), 64)
    {
        return None;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (len as u64);
    for chunk in sample.chunks_exact(8) {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    Some(QuickSig { sig: h | 1, full_hash: None })
}

/// Computes the exact 256-bit BLAKE3 digest over `[system, system + len)` via
/// VEH-safe `safecopy::copy_known` in 16 KiB stack chunks (zero heap alloc).
fn blake3_system(system: usize, len: usize) -> Option<[u8; 32]> {
    if system == 0 || len == 0 {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 16 * 1024];
    let mut off = 0usize;
    while off < len {
        let take = (len - off).min(buf.len());
        let Some(src) = system.checked_add(off) else {
            return None;
        };
        if !crate::safecopy::copy_known(src as *const u8, buf.as_mut_ptr(), take) {
            return None;
        }
        hasher.update(&buf[..take]);
        off += take;
    }
    Some(*hasher.finalize().as_bytes())
}

/// Aliases overlapping immutable read-only `Kind::Placed` / `Kind::Other`
/// buffer objects in the same `pager` block generation onto one VRAM master
/// piece (`0` CPU `MEM_DECOMMIT` involvement, `0` extra upload bytes).
/// Only non-empty read-only `Kind::Placed` / `Kind::Other` buffers (never
/// `VertexCopy`, never UAV `0x80`, never copy-destination `0x100` such as
/// `0x104`/`0x108`) may share or be a dedup master. Read-only CBVs (`0x04`)
/// are eligible because `apps/larp/src/pieces.rs` allocates an independent
/// descriptor record in each object's `+0x38` and `by_alias_object` tracks
/// aliases by object pointer (with 256-byte `UNIT` alignment enforced in
/// `try_alias_attempt` for CBV alias views).
#[inline]
const fn is_interval_dedup_eligible(kind: Kind, bind: u16, len: usize) -> bool {
    larp_vram::is_interval_dedup_eligible_flags(matches!(kind, Kind::Placed | Kind::Other), bind, len)
}

const BIND_HIST_SLOTS: usize = 16;
static PIECES_MADE_TOTAL: AtomicU64 = AtomicU64::new(0);
static KIND_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BIND_HIST_KEYS: [AtomicU32; BIND_HIST_SLOTS] = [const { AtomicU32::new(u32::MAX) }; BIND_HIST_SLOTS];
static BIND_HIST_VALS: [AtomicU64; BIND_HIST_SLOTS] = [const { AtomicU64::new(0) }; BIND_HIST_SLOTS];
static BIND_HIST_OVERFLOW: AtomicU64 = AtomicU64::new(0);
static DEDUP_HITS: AtomicU64 = AtomicU64::new(0);
static DEDUP_BYTES: AtomicU64 = AtomicU64::new(0);
static CONTENT_DEDUP_HITS: AtomicU64 = AtomicU64::new(0);
static CONTENT_DEDUP_BYTES: AtomicU64 = AtomicU64::new(0);
static DEDUP_WRITTEN_CANARY: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_NO_GEN: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_KIND: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_BIND: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_PARTIAL: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_REVERSE: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_NOT_UPLOADED: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_GEN_MISMATCH: AtomicU64 = AtomicU64::new(0);
static DEDUP_MISS_NO_MASTER: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_CALLS: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_SKIP_GAP: AtomicU64 = AtomicU64::new(0);
static GPU_ONLY_SKIP_BIND: AtomicU64 = AtomicU64::new(0);
static FIRST_DEDUP_HIT_LOGGED: AtomicBool = AtomicBool::new(false);
static LAST_SINGLETRUTH_LOG_STEP: AtomicU64 = AtomicU64::new(0);
static LAST_SINGLETRUTH_MISS_LOG: AtomicU64 = AtomicU64::new(0);
static MASTER_READY_LOCK: Mutex<u64> = Mutex::new(0);
static MASTER_READY_CV: Condvar = Condvar::new();

#[inline]
fn record_bind_hist(bind: u16) {
    let key = u32::from(bind);
    for i in 0..BIND_HIST_SLOTS {
        let cur = BIND_HIST_KEYS[i].load(Relaxed);
        if cur == key {
            BIND_HIST_VALS[i].fetch_add(1, Relaxed);
            return;
        }
        if cur == u32::MAX {
            match BIND_HIST_KEYS[i].compare_exchange(u32::MAX, key, Relaxed, Relaxed) {
                Ok(_) => {
                    BIND_HIST_VALS[i].fetch_add(1, Relaxed);
                    return;
                }
                Err(actual) if actual == key => {
                    BIND_HIST_VALS[i].fetch_add(1, Relaxed);
                    return;
                }
                Err(_) => continue,
            }
        }
    }
    BIND_HIST_OVERFLOW.fetch_add(1, Relaxed);
}

fn format_bind_hist() -> String {
    let mut entries: Vec<(u32, u64)> = Vec::with_capacity(BIND_HIST_SLOTS);
    for i in 0..BIND_HIST_SLOTS {
        let k = BIND_HIST_KEYS[i].load(Relaxed);
        if k == u32::MAX {
            continue;
        }
        let v = BIND_HIST_VALS[i].load(Relaxed);
        if v > 0 {
            entries.push((k, v));
        }
    }
    entries.sort_unstable();
    let mut out = String::new();
    for (k, v) in entries {
        if !out.is_empty() {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(&mut out, "{k:#x}:{v}");
    }
    let overflow = BIND_HIST_OVERFLOW.load(Relaxed);
    if overflow > 0 {
        if !out.is_empty() {
            out.push(',');
        }
        use std::fmt::Write;
        let _ = write!(&mut out, "other:{overflow}");
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

#[inline]
fn record_piece_made_stage0(kind: Kind, bind: u16) {
    KIND_COUNTS[kind as usize].fetch_add(1, Relaxed);
    record_bind_hist(bind);
    let total = PIECES_MADE_TOTAL.fetch_add(1, Relaxed) + 1;
    if matches!(total, 64 | 1024 | 16384) || total.is_multiple_of(65536) {
        emit_mem_singletruth();
    }
}

#[inline]
fn notify_master_ready() {
    let mut g = MASTER_READY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    *g = g.wrapping_add(1);
    drop(g);
    MASTER_READY_CV.notify_all();
}

thread_local! {
    /// Exact `(returned_address, object)` of the latest `pieces::make` on this
    /// thread so `unmade(address)` identifies the failing owner vs alias even when
    /// `delta == 0`.
    static LAST_MADE_OBJECT: std::cell::Cell<(u64, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Stage 0 `(pieces_dedup_hits, pieces_dedup_bytes)` cumulative totals (`FN2-MEM.2`).
pub(crate) fn dedup_stage0_stats() -> (u64, u64) {
    (DEDUP_HITS.load(Relaxed), DEDUP_BYTES.load(Relaxed))
}

/// Stage 0 `(pieces_content_dedup_hits, pieces_content_dedup_bytes, pieces_dedup_written_canary)` totals (`NS3-2.3`).
pub(crate) fn content_dedup_stage0_stats() -> (u64, u64, u64) {
    (
        CONTENT_DEDUP_HITS.load(Relaxed),
        CONTENT_DEDUP_BYTES.load(Relaxed),
        DEDUP_WRITTEN_CANARY.load(Relaxed),
    )
}

/// Stage 0 `(no_gen, kind, bind, partial, reverse, not_uploaded)` dedup miss totals (`FN2-MEM.2`).
pub(crate) fn dedup_miss_stage0_stats() -> (u64, u64, u64, u64, u64, u64) {
    (
        DEDUP_MISS_NO_GEN.load(Relaxed),
        DEDUP_MISS_KIND.load(Relaxed),
        DEDUP_MISS_BIND.load(Relaxed),
        DEDUP_MISS_PARTIAL.load(Relaxed),
        DEDUP_MISS_REVERSE.load(Relaxed),
        DEDUP_MISS_NOT_UPLOADED.load(Relaxed),
    )
}

#[inline]
fn record_dedup_miss(counter: &AtomicU64) {
    counter.fetch_add(1, Relaxed);
    let (m0, m1, m2, m3, m4, m5) = dedup_miss_stage0_stats();
    let total = m0 + m1 + m2 + m3 + m4 + m5;
    if matches!(total, 64 | 1024 | 16384) || (total > 0 && total.is_multiple_of(65536)) {
        let prev = LAST_SINGLETRUTH_MISS_LOG.load(Relaxed);
        if total > prev
            && LAST_SINGLETRUTH_MISS_LOG
                .compare_exchange(prev, total, Relaxed, Relaxed)
                .is_ok()
        {
            emit_mem_singletruth();
        }
    }
}

fn emit_mem_singletruth() {
    let hits = DEDUP_HITS.load(Relaxed);
    let dedup_bytes = DEDUP_BYTES.load(Relaxed);
    let content_hits = CONTENT_DEDUP_HITS.load(Relaxed);
    let content_bytes = CONTENT_DEDUP_BYTES.load(Relaxed);
    let written_canary = DEDUP_WRITTEN_CANARY.load(Relaxed);
    let (m_no_gen, m_kind, m_bind, m_partial, m_reverse, m_not_uploaded) = dedup_miss_stage0_stats();
    let m_gen_mismatch = DEDUP_MISS_GEN_MISMATCH.load(Relaxed);
    let m_no_master = DEDUP_MISS_NO_MASTER.load(Relaxed);
    let total = PIECES_MADE_TOTAL.load(Relaxed);
    let k0 = KIND_COUNTS[0].load(Relaxed);
    let k1 = KIND_COUNTS[1].load(Relaxed);
    let k2 = KIND_COUNTS[2].load(Relaxed);
    let binds = format_bind_hist();
    let (decommit_pages, decommit_mib) = crate::pager::decommit_stage0_stats();
    let pager_decommitted_mb = crate::pager::decommitted_mb_total();
    let pager_block_decommitted_mb = crate::pager::block_decommitted_mb_total();
    let (gpu_only_pages, gpu_only_mib) = crate::pager::gpu_only_decommit_stage0_stats();
    let (skip_not_gpu, skip_cpu_lock, skip_inflight) = crate::pager::gpu_only_skip_stats();
    let gpu_calls = GPU_ONLY_CALLS.load(Relaxed);
    let gpu_skip_gap = GPU_ONLY_SKIP_GAP.load(Relaxed);
    let gpu_skip_bind = GPU_ONLY_SKIP_BIND.load(Relaxed);
    let (fresh_discarded, fresh_calls, fresh_refused) = crate::pager::fresh_stage0_stats();
    let copy_waits = crate::mips::copy_stream_flying_waits();
    let kept_slots_swept = crate::descriptor::host::kept_slots_swept();
    tracing::info!(
        "mem_singletruth: pieces_dedup_hits={hits} pieces_dedup_bytes={dedup_bytes} \
         pieces_content_dedup_hits={content_hits} pieces_content_dedup_bytes={content_bytes} \
         pieces_dedup_written_canary={written_canary} \
         copy_stream_flying_waits={copy_waits} kept_slots_swept={kept_slots_swept} \
         dedup_miss_no_gen={m_no_gen} dedup_miss_kind={m_kind} dedup_miss_bind={m_bind} \
         dedup_miss_partial={m_partial} dedup_miss_reverse={m_reverse} dedup_miss_not_uploaded={m_not_uploaded} \
         dedup_miss_gen_mismatch={m_gen_mismatch} dedup_miss_no_master={m_no_master} \
         pager_decommit_pages={decommit_pages} pager_decommit_mib={decommit_mib} \
         pager_decommitted_mb={pager_decommitted_mb} \
         pager_block_decommitted_mb={pager_block_decommitted_mb} \
         gpu_only_pages={gpu_only_pages} gpu_only_mib={gpu_only_mib} \
         pieces_total={total} kinds=[{k0},{k1},{k2}] binds=[{binds}] \
         gpu_only_calls={gpu_calls} gpu_only_skip_not_gpu={skip_not_gpu} \
         gpu_only_skip_cpu_lock={skip_cpu_lock} gpu_only_skip_inflight={skip_inflight} \
         gpu_only_skip_gap={gpu_skip_gap} gpu_only_skip_bind={gpu_skip_bind} \
         fresh_pages_discarded={fresh_discarded} fresh_calls={fresh_calls} \
         fresh_pages_refused={fresh_refused}"
    );
}

/// Emits a throttled `info!` Stage 0 milestone log for `FN2-MEM.2` counters.
pub(crate) fn maybe_log_mem_singletruth() {
    let hits = DEDUP_HITS.load(Relaxed);
    let dedup_bytes = DEDUP_BYTES.load(Relaxed);
    let (_, decommit_mib) = crate::pager::decommit_stage0_stats();
    let pager_decommitted_mb = crate::pager::decommitted_mb_total();
    let (gpu_only_pages, gpu_only_mib) = crate::pager::gpu_only_decommit_stage0_stats();
    let step = (dedup_bytes >> 26)
        .saturating_add(pager_decommitted_mb >> 8)
        .saturating_add(gpu_only_mib >> 4)
        .max(u64::from(decommit_mib > 0 || pager_decommitted_mb > 0 || gpu_only_pages > 0));
    let prev = LAST_SINGLETRUTH_LOG_STEP.load(Relaxed);
    let first_hit = hits >= 1 && !FIRST_DEDUP_HIT_LOGGED.swap(true, Relaxed);
    let hit_milestone = matches!(hits, 16 | 256 | 4096);
    if first_hit || hit_milestone || step > prev {
        if first_hit
            || hit_milestone
            || LAST_SINGLETRUTH_LOG_STEP
                .compare_exchange(prev, step, Relaxed, Relaxed)
                .is_ok()
        {
            emit_mem_singletruth();
        }
    }
}

impl Piece {
    #[inline]
    fn queued(&self, refill: Option<u64>) {
        // A refill can start at zero while the first upload is still in flight.
        if refill.is_none() {
            self.ready.store(true, Ordering::Release);
        }
    }
}

/// Immutable system-range summary stored inline in `State::by_system` buckets
/// so [`State::meeting`] and [`State::has_meeting`] never traverse the `pieces`
/// `BTreeMap`.
#[derive(Clone, Copy)]
struct SystemEntry {
    address: u64,
    system: usize,
    end: usize,
}

impl SystemEntry {
    #[inline]
    fn new(address: u64, system: usize, used: usize) -> Self {
        Self { address, system, end: system.saturating_add(used.max(1)) }
    }

    #[inline]
    fn meets(self, a: usize, b: usize) -> bool {
        self.system < b && a < self.end
    }
}

/// Indexed free-run allocator for a large piece buffer: O(log N) best-fit
/// allocation via `by_size` + O(log N) neighbour coalescing via `by_offset`.
struct FreeRuns {
    by_offset: BTreeMap<u32, u32>,
    by_size: std::collections::BTreeSet<(u32, u32)>,
}

impl FreeRuns {
    fn new_full(units: u32) -> Self {
        let mut by_offset = BTreeMap::new();
        let mut by_size = std::collections::BTreeSet::new();
        if units > 0 {
            by_offset.insert(0, units);
            by_size.insert((units, 0));
        }
        Self { by_offset, by_size }
    }
}

/// `LARP_PIECE_MERGE` (default ON; `0`/`off`/`false`/`no` disables): coalesces
/// adjacent contiguous same-buffer piece `CopyUp` runs (`04-jaxe c3a9cd2d`).
#[inline(always)]
const fn piece_merge_enabled() -> bool {
    true
}

/// Direct ReBAR VRAM piece placement (`04-jaxe c3a9cd2d`, Wave 4D-1 / V3-4.5):
/// places non-sparse piece buffers in CPU-visible ReBAR VRAM (`card_mapped_buffer_as`)
/// so initial uploads (`!overwrite`) write directly without staging + DMA copies.
/// Auto-enabled on `>= 20 GiB` VRAM & `>= 20 GiB` RAM systems with ReBAR
/// `GPU_UPLOAD` support.
#[inline]
fn pieces_direct_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let vram_ok = crate::host::host()
            .is_some_and(|h| h.gpu_upload_supported() && h.adapter_memory() >= (20 << 30));
        let ram_ok = crate::host::total_physical_ram().is_some_and(|r| r >= (20 << 30));
        let on = vram_ok && ram_ok;
        if on {
            tracing::info!("pieces: direct CPU-visible ReBAR VRAM piece writes enabled");
        }
        on
    })
}

/// A buffer of pieces: a large one (its free units) or one of its own.
struct Buffer {
    resource: ID3D12Resource,
    /// Optional persistent CPU-visible VRAM mapping for direct ReBAR writes.
    mapped: Option<*mut u8>,
    /// The slots it takes.
    slots: u32,
    /// A large buffer's free units: first unit → units, apart, indexed by size.
    free: Option<FreeRuns>,
    /// A large buffer that is a reserved one: its memory follows its
    /// pieces' spans.
    sparse: Option<Arc<crate::sparse::Sparse>>,
}

/// What waits for the submissions started at a release to finish.
enum Rest {
    /// Units of a large buffer, with the chunks the piece held: a list
    /// started before the release may still read them.
    Units(u32, u32, u32, Option<crate::sparse::Span>),
    /// An own buffer's slots.
    Own(u32),
}

struct Upload {
    upload: Arc<crate::host::PooledUpload>,
    used: u64,
}
// SAFETY: `PooledUpload` is free-threaded; each cut range is written exclusively
// by the thread that allocated it.
unsafe impl Send for Upload {}

static UPLOAD_BUF: Mutex<Option<Upload>> = Mutex::new(None);
/// Persistent fence-tracked upload ring (`02-larpcity #6796`, `staging::PinnedStaging`)
/// avoiding 8 MiB pooled upload churn on steady piece streaming.
static UPLOAD_RING: Mutex<crate::staging::PinnedStaging> =
    Mutex::new(crate::staging::PinnedStaging::new(UPLOAD * 2, "the pieces' pinned upload ring"));

/// Compact RAII ownership of one or more `UPLOAD_RING` tickets held on a
/// `host::CopyUp` until the owning copy queue's fence (`copy_fence` or
/// `stream_copy_fence`) actually completes (or the copy is cancelled).
/// NEVER tied to graphics `host::finished()`, preventing async copy-queue
/// use-after-overwrite (`DXGI_ERROR_DEVICE_HUNG`).
pub(crate) struct RingHold {
    tickets: RingTickets,
}

enum RingTickets {
    Empty,
    One(u64),
    Range(u64, u64),
    Many(Vec<u64>),
}

impl RingHold {
    fn one(ticket: u64) -> Self {
        Self { tickets: RingTickets::One(ticket) }
    }

    fn merge(&mut self, other: &mut Self) {
        let rhs = std::mem::replace(&mut other.tickets, RingTickets::Empty);
        let lhs = std::mem::replace(&mut self.tickets, RingTickets::Empty);
        self.tickets = match (lhs, rhs) {
            (RingTickets::Empty, r) => r,
            (l, RingTickets::Empty) => l,
            (RingTickets::One(a), RingTickets::One(b)) if b == a + 1 => RingTickets::Range(a, b),
            (RingTickets::Range(a, b), RingTickets::One(c)) if c == b + 1 => RingTickets::Range(a, c),
            (RingTickets::One(a), RingTickets::Range(b, c)) if b == a + 1 => RingTickets::Range(a, c),
            (RingTickets::Range(a, b), RingTickets::Range(c, d)) if c == b + 1 => RingTickets::Range(a, d),
            (l, r) => {
                let mut v = match l {
                    RingTickets::Empty => Vec::new(),
                    RingTickets::One(x) => vec![x],
                    RingTickets::Range(a, b) => (a..=b).collect(),
                    RingTickets::Many(v) => v,
                };
                match r {
                    RingTickets::Empty => {}
                    RingTickets::One(x) => v.push(x),
                    RingTickets::Range(a, b) => v.extend(a..=b),
                    RingTickets::Many(v2) => v.extend(v2),
                }
                RingTickets::Many(v)
            }
        };
    }
}

impl Drop for RingHold {
    fn drop(&mut self) {
        match &self.tickets {
            RingTickets::Empty => {}
            &RingTickets::One(t) => {
                UPLOAD_RING.lock().unwrap_or_else(|e| e.into_inner()).release_ticket(t);
            }
            &RingTickets::Range(a, b) => {
                UPLOAD_RING.lock().unwrap_or_else(|e| e.into_inner()).release_range(a, b);
            }
            RingTickets::Many(v) => {
                UPLOAD_RING.lock().unwrap_or_else(|e| e.into_inner()).release_tickets(v);
            }
        }
    }
}

fn cut_upload(slot: &mut Option<Upload>, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
    if len > OWN_UPLOAD {
        return match made {
            Some(Made::Own(upload)) => {
                let data = upload.data();
                Ok(((upload, 0, data), None))
            }
            _ => Err(Want::Own(len)),
        };
    }
    let len16 = len.next_multiple_of(16);
    let spare = if slot.as_ref().is_none_or(|a| a.used + len16 > UPLOAD) {
        match made {
            Some(Made::Upload(a)) => slot.replace(a).map(Made::Upload),
            _ => return Err(Want::Upload),
        }
    } else {
        made
    };
    let a = slot.as_mut().ok_or(Want::Upload)?;
    let at = a.used;
    a.used += len16;
    // SAFETY: inside the upload buffer's mapping (`UPLOAD` bytes).
    Ok(((a.upload.clone(), at, unsafe { a.upload.data().add(at as usize) }), spare))
}

/// Result of reserving piece room under `PIECES` `STATE` lock: either ready
/// immediately (all sparse chunks already present or non-sparse), needing
/// slow-path `sparse.span()` allocation outside `STATE`, or needing a brand-new
/// D3D12 buffer (`Sparse::new` / `uav_buffer`) allocated outside `STATE`.
enum RoomReservation {
    Ready { slot: u32, offset: u64, span: Option<crate::sparse::Span> },
    NeedSparse { slot: u32, first: u32, n: u32, offset: u64, sparse: Arc<crate::sparse::Sparse> },
    NeedNewBuffer { slot: u32, slots: u32, size: u64, large: bool, n: u32 },
}

/// Objects removed from `State` during [`State::settle`] to be dropped
/// after releasing `STATE` (and offloaded to `larp-reaper` on the submit path).
#[allow(dead_code)]
enum SettledDrop {
    Span(crate::sparse::Span),
    Buffer(Buffer),
}
// SAFETY: `ID3D12Resource`, `Sparse`, and `Span` are free-threaded / Send.
unsafe impl Send for SettledDrop {}

/// A copy not yet taken by a submission, identified by the allocation
/// generation so release cannot cancel a later owner's upload.
struct PendingCopy {
    address: u64,
    id: u64,
    overwrite: bool,
    copy: crate::host::CopyUp,
}

#[derive(Default)]
struct State {
    /// By first slot.
    buffers: BTreeMap<u32, Buffer>,
    /// Slots taken, by any buffer.
    taken: Vec<bool>,
    /// By address.
    pieces: BTreeMap<u64, Piece>,
    /// By each [`REACH`] bytes of the arena its system copy meets (pieces'
    /// system ranges may meet each other's), with immutable `(address, system, end)`
    /// stored inline so range scans never touch `pieces`.
    by_system: crate::host::FastMap<usize, Vec<SystemEntry>>,
    /// By each [`REACH`] bytes of the arena a cross-chunk content alias's system
    /// range meets, so `pieces::released` detaches aliases when their own `pager`
    /// chunk is freed and promotes surviving aliases when a master's chunk frees.
    alias_by_system: crate::host::FastMap<usize, Vec<AliasSystemEntry>>,
    /// A buffer object's piece.
    by_object: crate::host::FastMap<usize, u64>,
    /// Per-`pager`-block interval index of immutable read-only `Kind::Placed` masters (`FN2-MEM.2`, `larp-vram`).
    masters_by_gen: GeometrySlabIndex,
    /// Two-stage content-addressed index `(used_len, quick_sig) -> live immutable masters`
    /// for cross-chunk VRAM deduplication (`NS3-2.3`, exact 256-bit BLAKE3 verified on hit).
    content_by_quick: crate::host::FastMap<(usize, u64), Vec<ContentEntry>>,
    /// Aliased read-only buffer objects mapped onto an existing master piece (`FN2-MEM.2`).
    by_alias_object: crate::host::FastMap<usize, AliasView>,
    /// Reverse index from `master_address` -> aliased objects for O(aliases) pager eviction.
    aliases_by_master: crate::host::FastMap<u64, Vec<usize>>,
    /// Phase 1: released pieces waiting for recorded-but-unsubmitted command lists
    /// (`host::LIVE_LISTS`) live at release before promotion to `resting` with a
    /// fresh submission fence (so recycled VA slots are never overwritten mid-list).
    /// Each entry stores `(live_stamp, rest, held_bytes)`.
    resting_lists: VecDeque<(u64, Rest, u64)>,
    resting_lists_bytes: u64,
    resting: VecDeque<(u64, Rest)>,
    next_id: u64,
    large_made: u64,
    own_made: u64,
    /// Fills that found no upload memory ([`fill_late`]).
    late: Vec<LateFill>,
}
// SAFETY: D3D12 objects are free-threaded; the upload mapping is written
// only by the thread that cut its range.
unsafe impl Send for State {}
unsafe impl Sync for State {}

/// Pending upload copies and byte accounting decoupled from `STATE` so
/// `larp-submit` (`take_split`) never blocks behind `pieces::released()`,
/// `read_unwritten_into()`, or `make()`. Lock order when both are taken:
/// always `STATE.read()` -> `COPY_QUEUE.lock()`.
struct CopyQueue {
    copies: Vec<PendingCopy>,
    bytes: u64,
    /// `bytes` as it was when a wait for room ran out, [`LIMIT`] less
    /// [`MOST`] at most, until a submission takes copies; 0 if none ran out
    /// since ([`Self::must_wait`]).
    waited_out: u64,
}

impl CopyQueue {
    /// Whether an upload of `len` bytes waits for a submission first: past the
    /// bound, with bytes there that one can take. Where a wait ran out, no
    /// submission may be coming for a while (a loading burst can fill the
    /// bound within one frame): another bound's worth goes by without a wait
    /// then, or each upload behind it would stand its own second.
    #[inline]
    fn must_wait(&self, len: u64) -> bool {
        self.bytes > 0 && self.bytes.saturating_add(len) > MOST + self.waited_out
    }
}

static STATE: RwLock<Option<State>> = RwLock::new(None);
static COPY_QUEUE: Mutex<CopyQueue> = Mutex::new(CopyQueue { copies: Vec::new(), bytes: 0, waited_out: 0 });
/// Generation bumped (Release) whenever `State::pieces` is inserted, removed,
/// or marked `written = true`, invalidating the per-thread MRU piece cache.
static PIECES_GEN: AtomicU64 = AtomicU64::new(1);
/// Monotonic generation bumped strictly when an existing piece's metadata or
/// backing memory is invalidated (remove, alias promote, decommit/recommit,
/// filled, gpu_written, or overwrite). Pure fresh inserts do NOT bump this,
/// preventing streaming churn from thrashing `PIECE_TLS` / `IB_PIECE_TLS` (`NS3-4.2`).
static PIECES_INVALIDATE_GEN: AtomicU64 = AtomicU64::new(1);
/// Monotonic generation bumped strictly when an existing piece's backing memory
/// or content can change in place while keeping the same `Piece::id` (`filled`,
/// alias promotion). Unrelated alloc/release/mark-written ops do NOT bump this,
/// keeping `bvh::PACKED_IB_TLS` warm across streaming churn (`NS3-4.2`).
static PIECES_CONTENT_GEN: AtomicU64 = AtomicU64::new(1);
/// Lock-free mirrors of `CopyQueue::copies` non-empty, whether any pending copy is
/// an in-place overwrite (`filled`), and the earliest `State::resting` submission
/// number so [`take_split`] skips locks when idle.
static HAS_COPIES: AtomicBool = AtomicBool::new(false);
static HAS_FILLED_COPIES: AtomicBool = AtomicBool::new(false);
/// Lock-free mirror of `State::late` non-empty.
static ANY_LATE: AtomicBool = AtomicBool::new(false);
static NEXT_REST: AtomicU64 = AtomicU64::new(u64::MAX);
/// Lock-free mirror of `(bytes, count)` held in `State::resting_lists` so
/// `host::bury_inner` includes blocked geometry pieces in `evict_stale_live_lists`
/// without taking `pieces::STATE` (`GH #78`).
static RESTING_LISTS_BYTES: AtomicU64 = AtomicU64::new(0);
static RESTING_LISTS_COUNT: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn resting_lists_held() -> (u64, u64) {
    (
        RESTING_LISTS_BYTES.load(Ordering::Relaxed),
        RESTING_LISTS_COUNT.load(Ordering::Relaxed),
    )
}
/// Signalled when a submission took what waited.
static DRAINED: Condvar = Condvar::new();

/// Lock-free 64 KiB-page occupancy bitmap over the streaming arena
/// (`crate::pager::arena_range()`). Bit `part - base / REACH` is `1` iff
/// `State::by_system` currently holds a non-empty bucket for `part`.
/// Both set and clear execute under `STATE.write()` (zero lost-update race);
/// lock-free queries (`released`, `filled`) test bits with `Acquire` loads
/// before taking any `STATE` lock.
static SYSTEM_PAGES: OnceLock<(usize, usize, Box<[AtomicU64]>)> = OnceLock::new();

#[cold]
#[inline(never)]
fn system_pages_init() -> Option<&'static (usize, usize, Box<[AtomicU64]>)> {
    let (base, len) = crate::pager::arena_range();
    if len == 0 {
        return None;
    }
    Some(SYSTEM_PAGES.get_or_init(|| {
        let base_part = base / REACH;
        let last_part = (base.saturating_add(len) - 1) / REACH;
        let pages = last_part - base_part + 1;
        let words = pages.div_ceil(64);
        let bits: Box<[AtomicU64]> = (0..words).map(|_| AtomicU64::new(0)).collect();
        (base, len, bits)
    }))
}

#[inline]
fn bitmap_set(base: usize, len: usize, bits: &[AtomicU64], part: usize) {
    if len == 0 {
        return;
    }
    let base_part = base / REACH;
    let last_part = (base.saturating_add(len) - 1) / REACH;
    if !(base_part..=last_part).contains(&part) {
        return;
    }
    let idx = part - base_part;
    let word = idx >> 6;
    if word < bits.len() {
        bits[word].fetch_or(1u64 << (idx & 63), Ordering::Release);
    }
}

#[inline]
fn bitmap_clear(base: usize, len: usize, bits: &[AtomicU64], part: usize) {
    if len == 0 {
        return;
    }
    let base_part = base / REACH;
    let last_part = (base.saturating_add(len) - 1) / REACH;
    if !(base_part..=last_part).contains(&part) {
        return;
    }
    let idx = part - base_part;
    let word = idx >> 6;
    if word < bits.len() {
        bits[word].fetch_and(!(1u64 << (idx & 63)), Ordering::Release);
    }
}

#[inline]
fn bitmap_empty(base: usize, len: usize, bits: &[AtomicU64], a: usize, b: usize) -> bool {
    if a >= b {
        return true;
    }
    let Some(arena_end) = base.checked_add(len) else {
        return false;
    };
    if a < base || b > arena_end {
        return false;
    }
    let base_part = base / REACH;
    let first = (a / REACH) - base_part;
    let last = ((b - 1) / REACH) - base_part;
    let w0 = first >> 6;
    let w1 = last >> 6;
    if w1 >= bits.len() {
        return false;
    }
    if w0 == w1 {
        let mask = (u64::MAX << (first & 63)) & (u64::MAX >> (63 - (last & 63)));
        return bits[w0].load(Ordering::Acquire) & mask == 0;
    }
    if bits[w0].load(Ordering::Acquire) & (u64::MAX << (first & 63)) != 0 {
        return false;
    }
    for w in (w0 + 1)..w1 {
        if bits[w].load(Ordering::Acquire) != 0 {
            return false;
        }
    }
    bits[w1].load(Ordering::Acquire) & (u64::MAX >> (63 - (last & 63))) == 0
}

#[inline]
fn system_pages_set(part: usize) {
    let Some((base, len, bits)) = SYSTEM_PAGES.get().or_else(system_pages_init) else {
        return;
    };
    bitmap_set(*base, *len, bits, part);
}

#[inline]
fn system_pages_clear(part: usize) {
    let Some((base, len, bits)) = SYSTEM_PAGES.get() else {
        return;
    };
    bitmap_clear(*base, *len, bits, part);
}

/// Returns `true` if `[a, b)` falls strictly within the initialized streaming
/// arena and every overlapping 64 KiB page bit in [`SYSTEM_PAGES`] is 0.
#[inline]
fn system_pages_empty(a: usize, b: usize) -> bool {
    let Some((base, len, bits)) = SYSTEM_PAGES.get() else {
        return false;
    };
    bitmap_empty(*base, *len, bits, a, b)
}

fn state_read() -> std::sync::RwLockReadGuard<'static, Option<State>> {
    STATE.read().unwrap_or_else(|e| e.into_inner())
}

fn state_write() -> std::sync::RwLockWriteGuard<'static, Option<State>> {
    STATE.write().unwrap_or_else(|e| e.into_inner())
}

fn copy_queue() -> std::sync::MutexGuard<'static, CopyQueue> {
    COPY_QUEUE.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
struct PieceTlsEntry {
    addr: u64,
    end: u64,
    used: u64,
    system: u64,
    id: u64,
    written: u8,
    decommitted: u8,
}

const PIECE_TLS_EMPTY: PieceTlsEntry =
    PieceTlsEntry { addr: 0, end: 0, used: 0, system: 0, id: 0, written: 0, decommitted: 0 };
const PIECE_TLS_SLOTS: usize = 16;

const IB_PIECE_TLS_LEN: usize = 1024;
const IB_PIECE_TLS_SHIFT: u32 = 64 - IB_PIECE_TLS_LEN.trailing_zeros();

#[derive(Clone, Copy)]
struct IbPieceTlsEntry {
    at: u64,
    epoch: u64,
    entry: PieceTlsEntry,
}

const IB_PIECE_TLS_EMPTY: IbPieceTlsEntry = IbPieceTlsEntry {
    at: 0,
    epoch: 0,
    entry: PIECE_TLS_EMPTY,
};

#[inline(always)]
fn ib_piece_tls_slot(at: u64) -> usize {
    let h = (at ^ (at >> 27)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> IB_PIECE_TLS_SHIFT) as usize) & (IB_PIECE_TLS_LEN - 1)
}

thread_local! {
    static IB_PIECE_TLS: std::cell::UnsafeCell<[IbPieceTlsEntry; IB_PIECE_TLS_LEN]> =
        const { std::cell::UnsafeCell::new([IB_PIECE_TLS_EMPTY; IB_PIECE_TLS_LEN]) };
}

struct PieceTlsCache {
    epoch: u64,
    len: u8,
    victim: u8,
    slots: [PieceTlsEntry; PIECE_TLS_SLOTS],
}

thread_local! {
    static PIECE_TLS: std::cell::UnsafeCell<PieceTlsCache> = const {
        std::cell::UnsafeCell::new(PieceTlsCache {
            epoch: 0,
            len: 0,
            victim: 1,
            slots: [PIECE_TLS_EMPTY; PIECE_TLS_SLOTS],
        })
    };
}

#[inline(always)]
fn tls_get_piece(at: u64, epoch: u64) -> Option<PieceTlsEntry> {
    PIECE_TLS.with(|cell| {
        // SAFETY: leaf TLS access, never re-entered.
        let c = unsafe { &mut *cell.get() };
        if c.epoch != epoch {
            c.epoch = epoch;
            c.len = 0;
            c.victim = 1;
            return None;
        }
        let n = c.len as usize;
        if n == 0 {
            return None;
        }
        let e0 = c.slots[0];
        if at >= e0.addr && at < e0.end {
            return Some(e0);
        }
        for i in 1..n {
            let e = c.slots[i];
            if at >= e.addr && at < e.end {
                c.slots.swap(0, i);
                return Some(e);
            }
        }
        None
    })
}

#[inline(always)]
fn tls_put_piece(found: PieceTlsEntry, epoch: u64) {
    PIECE_TLS.with(|cell| {
        // SAFETY: leaf TLS access, never re-entered.
        let c = unsafe { &mut *cell.get() };
        if c.epoch != epoch {
            c.epoch = epoch;
            c.len = 0;
            c.victim = 1;
        }
        let n = c.len as usize;
        if n < PIECE_TLS_SLOTS {
            c.slots[n] = found;
            c.len = (n + 1) as u8;
            if n > 0 {
                c.slots.swap(0, n);
            }
        } else {
            let v = (c.victim as usize).clamp(1, PIECE_TLS_SLOTS - 1);
            c.victim = if v + 1 < PIECE_TLS_SLOTS { (v + 1) as u8 } else { 1 };
            c.slots[v] = c.slots[0];
            c.slots[0] = found;
        }
    });
}

#[inline]
fn lookup_piece_cached_with_epoch(at: u64) -> Option<(PieceTlsEntry, u64)> {
    let epoch = PIECES_INVALIDATE_GEN.load(Ordering::Acquire);
    if let Some(hit) = tls_get_piece(at, epoch) {
        return Some((hit, epoch));
    }
    let found = {
        let g = state_read();
        let (a, p) = g.as_ref().and_then(|s| s.at(at))?;
        PieceTlsEntry {
            addr: *a,
            end: *a + p.len.max(UNIT),
            used: p.used as u64,
            system: p.system as u64,
            id: p.id,
            written: u8::from(p.written),
            decommitted: u8::from(p.decommitted),
        }
    };
    let cur = PIECES_INVALIDATE_GEN.load(Ordering::Acquire);
    if cur == epoch {
        tls_put_piece(found, epoch);
    }
    Some((found, cur))
}

#[inline]
fn lookup_piece_cached(at: u64) -> Option<PieceTlsEntry> {
    lookup_piece_cached_with_epoch(at).map(|(e, _)| e)
}

/// The host copy object of each slot (an own buffer's in each of its
/// slots), read at every bind without the state's lock.
static SHADOWS: RwLock<Vec<Option<Arc<Shadow>>>> = RwLock::new(Vec::new());

/// Lock-free permanent mirror of `SHADOWS` for `large` (256 MiB) piece buffers,
/// which are created once per slot and never removed for the run. Eliminates
/// cross-core `SHADOWS.read()` `SRWLOCK` bouncing and `Arc<Shadow>` refcount
/// traffic on ~8.8k piece lookups/frame.
const LARGE_SLOTS: usize = 128;
static LARGE_SHADOWS: [OnceLock<Arc<Shadow>>; LARGE_SLOTS] = [const { OnceLock::new() }; LARGE_SLOTS];

#[inline(always)]
fn slot_of(address: u64) -> u32 {
    ((address - RANGE[0].load(Relaxed)) / LARGE) as u32
}

#[inline(always)]
fn slot_address(slot: u32) -> u64 {
    RANGE[0].load(Relaxed) + u64::from(slot) * LARGE
}

/// Outcome of probing `masters_by_gen` for an exact or subrange match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasAttempt {
    Hit(u64),
    Pending { master_address: u64, master_id: u64, uploader: Option<std::thread::ThreadId> },
    Miss(Option<DedupMiss>),
}

impl State {
    /// The piece holding `address`.
    fn at(&self, address: u64) -> Option<(&u64, &Piece)> {
        self.pieces.range(..=address).next_back().filter(|(a, p)| address < **a + p.len.max(UNIT))
    }

    /// Live pieces whose system range meets `[a, b)`, by address.
    /// Scans inline [`SystemEntry`] ranges directly with zero `pieces` `BTreeMap`
    /// lookups and skips `sort_unstable`/`dedup` for single-page queries.
    fn meeting(&self, a: usize, b: usize) -> Vec<u64> {
        if a >= b {
            return Vec::new();
        }
        let first = a / REACH;
        let last = (b - 1) / REACH;
        let mut found = Vec::new();
        for part in first..=last {
            let Some(there) = self.by_system.get(&part) else { continue };
            for &entry in there {
                if entry.meets(a, b) {
                    found.push(entry.address);
                }
            }
        }
        if first != last && found.len() > 1 {
            found.sort_unstable();
            found.dedup();
        }
        found
    }

    /// Live piece at `address` if it is still generation `id`.
    fn current(&self, address: u64, id: u64) -> Option<&Piece> {
        self.pieces.get(&address).filter(|p| p.id == id)
    }

    fn alias(&self, object: usize) -> Option<(u64, &Piece)> {
        let &address = self.by_object.get(&object)?;
        let piece = self.pieces.get(&address)?;
        piece.ready.load(Ordering::Acquire).then_some((address, piece))
    }

    fn register_master(&mut self, address: u64, id: u64, pager_block_gen: u64, system: usize, len: usize) {
        if pager_block_gen == 0 || len == 0 {
            return;
        }
        let Some(p) = self.pieces.get(&address) else {
            return;
        };
        if p.id != id || p.written || !p.owner_alive || p.pager_block_gen != pager_block_gen {
            return;
        }
        if !is_interval_dedup_eligible(p.kind, p.bind, p.used) {
            return;
        }
        self.masters_by_gen.register(address, id, pager_block_gen, system, len);
    }

    fn unregister_master(&mut self, pager_block_gen: u64, address: u64, id: u64) {
        self.masters_by_gen.unregister(pager_block_gen, address, id);
    }

    fn invalidate_masters_overlapping(&mut self, a: usize, b: usize) {
        self.masters_by_gen.invalidate_overlapping(a, b);
    }

    fn register_content_master(&mut self, address: u64, id: u64, used: usize, quick_sig: u64) {
        if quick_sig == 0 || used < CONTENT_DEDUP_MIN_BYTES {
            return;
        }
        let Some(p) = self.pieces.get(&address) else {
            return;
        };
        if p.id != id
            || p.written
            || !p.owner_alive
            || p.used != used
            || p.quick_sig != quick_sig
            || !is_content_dedup_eligible(p.kind, p.bind, p.used)
        {
            return;
        }
        let bucket = self.content_by_quick.entry((used, quick_sig)).or_default();
        if bucket.len() >= CONTENT_BUCKET_CAP
            || bucket.iter().any(|e| e.address == address && e.id == id)
        {
            return;
        }
        bucket.push(ContentEntry { address, id });
    }

    fn unregister_content_master(&mut self, used: usize, quick_sig: u64, address: u64, id: u64) {
        if quick_sig == 0 {
            return;
        }
        if let Some(bucket) = self.content_by_quick.get_mut(&(used, quick_sig)) {
            bucket.retain(|e| !(e.address == address && e.id == id));
            if bucket.is_empty() {
                self.content_by_quick.remove(&(used, quick_sig));
            }
        }
    }

    fn index_alias_system(&mut self, object: usize, system: usize, used: usize) {
        let entry = AliasSystemEntry::new(object, system, used);
        let first = system / REACH;
        let last = (entry.end - 1) / REACH;
        for part in first..=last {
            let had_master = self.by_system.contains_key(&part);
            let bucket = self.alias_by_system.entry(part).or_default();
            let was_empty = bucket.is_empty();
            bucket.push(entry);
            if was_empty && !had_master {
                system_pages_set(part);
            }
        }
    }

    fn unindex_alias_system(&mut self, object: usize, system: usize, used: usize) {
        let end = system.saturating_add(used.max(1));
        let first = system / REACH;
        let last = (end - 1) / REACH;
        for part in first..=last {
            if let Some(there) = self.alias_by_system.get_mut(&part) {
                if let Some(pos) = there.iter().position(|e| e.object == object) {
                    there.swap_remove(pos);
                }
                if there.is_empty() {
                    self.alias_by_system.remove(&part);
                    if !self.by_system.contains_key(&part) {
                        system_pages_clear(part);
                    }
                }
            }
        }
    }

    /// Records a CPU fill over `[a, b)` inside `State`: invalidates overlapping
    /// interval/content dedup masters, detects content-alias divergence on both
    /// master ranges and alias backing ranges, and returns `(uploads, breaches)`.
    fn take_filled(
        &mut self,
        a: usize,
        b: usize,
    ) -> (
        Vec<(u64, u64, usize, usize, u64)>,
        Vec<(Kind, u16, u32, usize, usize, bool)>,
    ) {
        // Mutable vertex-copy fills must never remain eligible as immutable dedup masters.
        self.invalidate_masters_overlapping(a, b);
        let mut breaches = Vec::new();
        // Content aliases whose own backing chunk meets `[a, b)` diverge from their
        // master's VRAM; unregister the master from `content_by_quick` and trip the canary.
        for obj in self.alias_objects_meeting(a, b) {
            let Some((master_addr, master_id, from, n)) = self.by_alias_object.get(&obj).map(|v| {
                let from = a.max(v.system);
                let to = b.min(v.system + v.used);
                (v.master_address, v.master_id, from, to.saturating_sub(from))
            }) else {
                continue;
            };
            let info = self.pieces.get_mut(&master_addr).and_then(|p| {
                if p.id != master_id {
                    return None;
                }
                let prev_q = p.quick_sig;
                p.quick_sig = 0;
                p.content_hash = None;
                Some((p.used, prev_q, p.kind, p.bind, p.alias_refs))
            });
            if let Some((pused, pqsig, pkind, pbind, palias)) = info {
                if pqsig != 0 {
                    self.unregister_content_master(pused, pqsig, master_addr, master_id);
                }
                breaches.push((pkind, pbind, palias, from, n, true));
            }
        }
        let meeting = self.meeting(a, b);
        let found = meeting
            .into_iter()
            .filter_map(|address| {
                let has_content_alias = self.aliases_by_master.get(&address).is_some_and(|objs| {
                    objs.iter()
                        .any(|o| self.by_alias_object.get(o).is_some_and(|v| v.is_content_alias))
                });
                let (pid, pgen, pused, pqsig, pkind, pbind, palias) = {
                    let p = self.pieces.get_mut(&address)?;
                    let prev_gen = p.pager_block_gen;
                    p.pager_block_gen = 0;
                    let prev_q = p.quick_sig;
                    p.quick_sig = 0;
                    p.content_hash = None;
                    #[cfg(feature = "diagnostics")]
                    if p.bound {
                        add(FILLED_BOUND, 1);
                        p.bound = false;
                    }
                    (p.id, prev_gen, p.used, prev_q, p.kind, p.bind, p.alias_refs)
                };
                if pgen != 0 {
                    self.unregister_master(pgen, address, pid);
                }
                if pqsig != 0 {
                    self.unregister_content_master(pused, pqsig, address, pid);
                }
                let p = self.pieces.get_mut(&address)?;
                let from = a.max(p.system);
                let to = b.min(p.system + p.used);
                if to > from {
                    // Before the bytes are read: a late fill that read older
                    // ones is not queued behind these.
                    p.fills = p.fills.wrapping_add(1);
                    if palias > 0 && has_content_alias {
                        breaches.push((pkind, pbind, palias, from, to - from, false));
                    }
                    Some((address, p.id, from, to - from, (from - p.system) as u64))
                } else {
                    None
                }
            })
            .collect();
        (found, breaches)
    }

    fn has_alias_meeting(&self, a: usize, b: usize) -> bool {
        if a >= b || self.alias_by_system.is_empty() {
            return false;
        }
        let first = a / REACH;
        let last = (b - 1) / REACH;
        for part in first..=last {
            let Some(there) = self.alias_by_system.get(&part) else { continue };
            if there.iter().any(|&entry| entry.meets(a, b)) {
                return true;
            }
        }
        false
    }

    fn alias_objects_meeting(&self, a: usize, b: usize) -> Vec<usize> {
        if a >= b || self.alias_by_system.is_empty() {
            return Vec::new();
        }
        let first = a / REACH;
        let last = (b - 1) / REACH;
        let mut found = Vec::new();
        for part in first..=last {
            let Some(there) = self.alias_by_system.get(&part) else { continue };
            for &entry in there {
                if entry.meets(a, b) {
                    found.push(entry.object);
                }
            }
        }
        if first != last && found.len() > 1 {
            found.sort_unstable();
            found.dedup();
        }
        found
    }

    /// Probes `content_by_quick[(len, quick_sig)]` for an exact 256-bit BLAKE3
    /// match against a live, non-written, read-only immutable master piece.
    fn try_content_alias_with_hash(
        &mut self,
        object: usize,
        bind: u16,
        kind: Kind,
        pager_block_gen: u64,
        system: usize,
        len: usize,
        quick_sig: u64,
        incoming_hash: [u8; 32],
    ) -> AliasAttempt {
        if quick_sig == 0 || !is_content_dedup_eligible(kind, bind, len) {
            return AliasAttempt::Miss(None);
        }
        let Some(bucket) = self.content_by_quick.get(&(len, quick_sig)) else {
            return AliasAttempt::Miss(None);
        };
        let mut pending: Option<(u64, u64, Option<std::thread::ThreadId>)> = None;
        let mut ready_master: Option<(u64, u64)> = None;
        for &entry in bucket {
            let Some(p) = self.pieces.get(&entry.address) else { continue };
            if p.id != entry.id
                || !p.owner_alive
                || p.written
                || p.used != len
                || p.alias_refs >= u32::MAX
                || !is_content_dedup_eligible(p.kind, p.bind, p.used)
            {
                continue;
            }
            if p.content_hash != Some(incoming_hash) {
                continue;
            }
            if p.ready.load(Ordering::Acquire) {
                ready_master = Some((entry.address, entry.id));
                break;
            }
            pending.get_or_insert((entry.address, entry.id, p.uploader));
        }
        if let Some((master_address, master_id)) = ready_master {
            if let Some(p) = self.pieces.get_mut(&master_address) {
                p.alias_refs += 1;
                let view = AliasView {
                    master_address,
                    master_id,
                    view_address: master_address,
                    system,
                    used: len,
                    pager_block_gen,
                    bind,
                    kind,
                    is_content_alias: true,
                };
                self.by_alias_object.insert(object, view);
                self.aliases_by_master.entry(master_address).or_default().push(object);
                self.index_alias_system(object, system, len);
                return AliasAttempt::Hit(master_address);
            }
        }
        if let Some((master_address, master_id, uploader)) = pending {
            return AliasAttempt::Pending { master_address, master_id, uploader };
        }
        AliasAttempt::Miss(None)
    }

    /// Collects live eligible candidates in `content_by_quick[(len, quick_sig)]`
    /// that still need a lazy 256-bit BLAKE3 digest computed outside `STATE.write()`.
    fn collect_content_candidates(&self, len: usize, quick_sig: u64) -> Vec<(u64, u64, usize, usize, bool)> {
        let Some(bucket) = self.content_by_quick.get(&(len, quick_sig)) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(bucket.len());
        for &entry in bucket {
            let Some(p) = self.pieces.get(&entry.address) else { continue };
            if p.id != entry.id
                || !p.owner_alive
                || p.written
                || p.used != len
                || p.alias_refs >= u32::MAX
                || !is_content_dedup_eligible(p.kind, p.bind, p.used)
            {
                continue;
            }
            // Never read CPU backing pages of a soft-decommitted master without a cached digest.
            if p.content_hash.is_none() && p.decommitted {
                continue;
            }
            out.push((entry.address, entry.id, p.system, p.used, p.content_hash.is_some()));
        }
        out
    }

    /// Promotes a surviving cross-chunk content alias on `master_address` to be
    /// the piece's live `(object, system, used, pager_block_gen)` owner so
    /// releasing or ending the original master never leaves `p.system` dangling
    /// or frees VRAM still referenced by live aliases (`0` READ faults / `0` UAF).
    fn promote_content_alias(&mut self, master_address: u64) -> bool {
        let Some(victim_obj) = self.aliases_by_master.get(&master_address).and_then(|objs| {
            objs.iter()
                .copied()
                .find(|o| self.by_alias_object.get(o).is_some_and(|v| v.is_content_alias))
        }) else {
            return false;
        };
        let Some(view) = self.by_alias_object.remove(&victim_obj) else {
            return false;
        };
        if let Some(objs) = self.aliases_by_master.get_mut(&master_address) {
            if let Some(pos) = objs.iter().position(|&o| o == victim_obj) {
                objs.swap_remove(pos);
            }
            if objs.is_empty() {
                self.aliases_by_master.remove(&master_address);
            }
        }
        self.unindex_alias_system(victim_obj, view.system, view.used);
        let (old_object, old_system, old_used, old_gen, pid) = {
            let Some(p) = self.pieces.get_mut(&master_address) else {
                return false;
            };
            let prev = (p.object, p.system, p.used, p.pager_block_gen, p.id);
            p.object = victim_obj;
            p.system = view.system;
            p.used = view.used;
            p.pager_block_gen = view.pager_block_gen;
            p.bind = view.bind;
            p.kind = view.kind;
            p.owner_alive = true;
            p.decommitted = false;
            p.alias_refs = p.alias_refs.saturating_sub(1);
            prev
        };
        if self.by_object.get(&old_object) == Some(&master_address) {
            self.by_object.remove(&old_object);
        }
        self.by_object.insert(victim_obj, master_address);
        self.unregister_master(old_gen, master_address, pid);
        self.unindex_system(master_address, old_system, old_used);
        self.index_system(master_address, view.system, view.used);
        if view.pager_block_gen != 0 {
            self.register_master(master_address, pid, view.pager_block_gen, view.system, view.used);
        }
        PIECES_GEN.fetch_add(1, Ordering::Release);
        PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
        PIECES_CONTENT_GEN.fetch_add(1, Ordering::Release);
        true
    }

    /// Zero-allocation check for whether a live eligible master overlaps
    /// `[system, system + len)` under a different `pager_block_gen` (diagnostic
    /// counter only; never bypasses epoch matching).
    fn has_live_gen_mismatch(&self, pager_block_gen: u64, system: usize, len: usize) -> bool {
        if pager_block_gen == 0 || len == 0 {
            return false;
        }
        let Some(end) = system.checked_add(len) else {
            return false;
        };
        let first = system / REACH;
        let last = (end - 1) / REACH;
        for part in first..=last {
            let Some(there) = self.by_system.get(&part) else { continue };
            for &entry in there {
                if !entry.meets(system, end) {
                    continue;
                }
                if let Some(p) = self.pieces.get(&entry.address)
                    && p.pager_block_gen != 0
                    && p.pager_block_gen != pager_block_gen
                    && p.owner_alive
                    && !p.written
                    && is_interval_dedup_eligible(p.kind, p.bind, p.used)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Probes `masters_by_gen` via `larp_vram::GeometrySlabIndex` for a live
    /// immutable master piece covering `[system, system + len)`.
    fn try_alias_attempt(
        &mut self,
        object: usize,
        bind: u16,
        pager_block_gen: u64,
        system: usize,
        len: usize,
    ) -> AliasAttempt {
        let probe = self.masters_by_gen.probe(bind, pager_block_gen, system, len, |e| {
            let p = self.pieces.get(&e.address)?;
            if p.id != e.id
                || !p.owner_alive
                || p.pager_block_gen != pager_block_gen
                || p.written
                || p.alias_refs >= u32::MAX
                || !is_interval_dedup_eligible(p.kind, p.bind, p.used)
            {
                return None;
            }
            Some(p.ready.load(Ordering::Acquire))
        });
        match probe {
            SlabProbe::Ready { master, view_address } => {
                let Some(p) = self.pieces.get_mut(&master.address) else {
                    return AliasAttempt::Miss(None);
                };
                p.alias_refs += 1;
                let view = AliasView {
                    master_address: master.address,
                    master_id: master.id,
                    view_address,
                    system,
                    used: len,
                    pager_block_gen,
                    bind,
                    kind: p.kind,
                    is_content_alias: false,
                };
                self.by_alias_object.insert(object, view);
                self.aliases_by_master.entry(master.address).or_default().push(object);
                AliasAttempt::Hit(view_address)
            }
            SlabProbe::Pending { master } => {
                let uploader = self.pieces.get(&master.address).and_then(|p| p.uploader);
                AliasAttempt::Pending { master_address: master.address, master_id: master.id, uploader }
            }
            SlabProbe::Miss(miss) => AliasAttempt::Miss(miss),
        }
    }

    /// Finds a live ready immutable master piece in `pager_block_gen` wholly
    /// covering `[system, system + len)` and aliases `object` to `(master_addr + delta)`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn try_alias_from_master(
        &mut self,
        object: usize,
        bind: u16,
        pager_block_gen: u64,
        system: usize,
        len: usize,
    ) -> Option<u64> {
        match self.try_alias_attempt(object, bind, pager_block_gen, system, len) {
            AliasAttempt::Hit(addr) => Some(addr),
            AliasAttempt::Pending { .. } | AliasAttempt::Miss(_) => None,
        }
    }

    /// Detaches an owning or aliased buffer object; releases the underlying master
    /// piece only when both `owner_alive == false` and `alias_refs == 0`.
    fn detach_object(&mut self, object: usize) -> Option<(u64, u64, u64)> {
        if let Some(view) = self.by_alias_object.remove(&object) {
            if view.is_content_alias {
                self.unindex_alias_system(object, view.system, view.used);
            }
            if let Some(objs) = self.aliases_by_master.get_mut(&view.master_address) {
                if let Some(pos) = objs.iter().position(|&o| o == object) {
                    objs.swap_remove(pos);
                }
                if objs.is_empty() {
                    self.aliases_by_master.remove(&view.master_address);
                }
            }
            let release_master = if let Some(p) = self.pieces.get_mut(&view.master_address)
                && p.id == view.master_id
            {
                p.alias_refs = p.alias_refs.saturating_sub(1);
                !p.owner_alive && p.alias_refs == 0
            } else {
                false
            };
            return release_master.then(|| self.release(view.master_address)).flatten();
        }
        let address = self.by_object.remove(&object)?;
        let (alias_refs, pgen, pid, used, quick_sig) = if let Some(p) = self.pieces.get_mut(&address) {
            p.owner_alive = false;
            (p.alias_refs, p.pager_block_gen, p.id, p.used, p.quick_sig)
        } else {
            return None;
        };
        self.unregister_master(pgen, address, pid);
        if alias_refs == 0 {
            return self.release(address);
        }
        // If a cross-chunk content alias survives on this master, promote it now
        // so `p.system` immediately migrates to a live owner's backing chunk.
        // Otherwise detach from `content_by_quick` so no future content probe
        // can ever hash or alias onto a detached owner's `p.system`.
        if !self.promote_content_alias(address) && quick_sig != 0 {
            self.unregister_content_master(used, quick_sig, address, pid);
            if let Some(p) = self.pieces.get_mut(&address) {
                p.quick_sig = 0;
            }
        }
        None
    }

    /// Releases a single alias or owner when `unmade(address)` has no thread-local
    /// `object` match (never tears down a master that still has live aliases).
    fn unmake_by_address(&mut self, address: u64) -> Option<(u64, u64, u64)> {
        let master_addr = self.at(address).map(|(&a, _)| a)?;
        let (alias_refs, owner_alive) = {
            let p = self.pieces.get(&master_addr)?;
            (p.alias_refs, p.owner_alive)
        };
        if alias_refs > 0 && (address != master_addr || !owner_alive) {
            let victim = self.aliases_by_master.get(&master_addr).and_then(|objs| {
                objs.iter()
                    .copied()
                    .find(|o| self.by_alias_object.get(o).is_some_and(|v| v.view_address == address))
                    .or_else(|| objs.last().copied())
            });
            if let Some(obj) = victim {
                return self.detach_object(obj);
            }
        }
        if address == master_addr && alias_refs > 0 {
            if let Some(obj) = self.pieces.get(&master_addr).map(|p| p.object) {
                return self.detach_object(obj);
            }
        }
        if alias_refs == 0 {
            return self.release(master_addr);
        }
        None
    }

    /// Whether any live piece's system range meets `[a, b)` (zero `Vec` allocation
    /// and zero `pieces` `BTreeMap` lookups).
    fn has_meeting(&self, a: usize, b: usize) -> bool {
        if a >= b {
            return false;
        }
        let first = a / REACH;
        let last = (b - 1) / REACH;
        for part in first..=last {
            let Some(there) = self.by_system.get(&part) else { continue };
            if there.iter().any(|&entry| entry.meets(a, b)) {
                return true;
            }
        }
        false
    }

    /// Indexes a live piece's immutable system range into `by_system` and sets
    /// any newly occupied 64 KiB page bits in [`SYSTEM_PAGES`]. Must hold `STATE.write()`.
    fn index_system(&mut self, address: u64, system: usize, used: usize) {
        let entry = SystemEntry::new(address, system, used);
        let first = system / REACH;
        let last = (entry.end - 1) / REACH;
        for part in first..=last {
            let bucket = self.by_system.entry(part).or_default();
            let was_empty = bucket.is_empty();
            bucket.push(entry);
            if was_empty {
                system_pages_set(part);
            }
        }
    }

    /// Removes a released piece's system range from `by_system` and clears a page's
    /// bit in [`SYSTEM_PAGES`] only when both `by_system` and `alias_by_system`
    /// buckets are empty. Must hold `STATE.write()`.
    fn unindex_system(&mut self, address: u64, system: usize, used: usize) {
        let end = system.saturating_add(used.max(1));
        let first = system / REACH;
        let last = (end - 1) / REACH;
        for part in first..=last {
            if let Some(there) = self.by_system.get_mut(&part) {
                if let Some(pos) = there.iter().position(|e| e.address == address) {
                    there.swap_remove(pos);
                }
                if there.is_empty() {
                    self.by_system.remove(&part);
                    if !self.alias_by_system.contains_key(&part) {
                        system_pages_clear(part);
                    }
                }
            }
        }
    }

    /// What waited for submissions that have now finished is free again.
    /// Phase 1 promotes entries whose live-at-release command lists have all ended,
    /// re-stamping them with a fresh submission fence (`SUBMIT_PRE_START` +
    /// `pending_submit_runs`) so a just-submitted list finishes on GPU first.
    /// Returns detached buffers/spans so the caller drops them outside `STATE`.
    fn settle(&mut self) -> Vec<SettledDrop> {
        if let Some(&(front_stamp, _, _)) = self.resting_lists.front() {
            if !crate::host::live_lists_cleared_since(front_stamp) {
                crate::host::evict_stale_live_lists_for_pieces(
                    self.resting_lists_bytes,
                    self.resting_lists.len() as u64,
                );
            }
            if crate::host::live_lists_cleared_since(front_stamp) {
                let (raw_fence, _) = crate::host::piece_release_fence();
                let fence = raw_fence.max(self.resting.back().map_or(0, |r| r.0));
                while self
                    .resting_lists
                    .front()
                    .is_some_and(|&(stamp, _, _)| crate::host::live_lists_cleared_since(stamp))
                {
                    if let Some((_, rest, bytes)) = self.resting_lists.pop_front() {
                        self.resting_lists_bytes = self.resting_lists_bytes.saturating_sub(bytes);
                        self.resting.push_back((fence, rest));
                    }
                }
                RESTING_LISTS_BYTES.store(self.resting_lists_bytes, Ordering::Relaxed);
                RESTING_LISTS_COUNT.store(self.resting_lists.len() as u64, Ordering::Relaxed);
            }
        }
        let finished = crate::host::submissions().1;
        let mut dropped = Vec::new();
        while self.resting.front().is_some_and(|r| r.0 <= finished) {
            let Some((_, rest)) = self.resting.pop_front() else { break };
            add(SETTLED, 1);
            match rest {
                Rest::Units(slot, first, n, span) => {
                    if let Some(free) = self.buffers.get_mut(&slot).and_then(|b| b.free.as_mut()) {
                        give(free, first, n);
                    }
                    if let Some(span) = span {
                        dropped.push(SettledDrop::Span(span));
                    }
                }
                Rest::Own(slot) => {
                    if let Some(b) = self.buffers.remove(&slot) {
                        let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
                        for s in slot..slot + b.slots {
                            self.taken[s as usize] = false;
                            if let Some(e) = shadows.get_mut(s as usize) {
                                *e = None;
                            }
                        }
                        // Views staged there answer no more.
                        let start = slot_address(slot);
                        crate::descriptor::stage::changed(start, start + u64::from(b.slots) * LARGE);
                        // Lists not yet run that still hold the host copy
                        // keep the buffer; drop outside `STATE`.
                        dropped.push(SettledDrop::Buffer(b));
                    }
                }
            }
        }
        NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.0), Ordering::Release);
        dropped
    }

    /// The first run of `n` free slots.
    fn free_slots(&self, n: u32) -> Option<u32> {
        let mut run = 0;
        for (i, &t) in self.taken.iter().enumerate() {
            run = if t { 0 } else { run + 1 };
            if run == n {
                return Some(i as u32 + 1 - n);
            }
        }
        None
    }

    /// Reserves `slots` contiguous slots in `self.taken` so the D3D12 resource
    /// (`Sparse::new` / `uav_buffer`) can be created OUTSIDE `PIECES` `STATE` lock.
    fn reserve_new_buffer_slots(&mut self, slots: u32) -> Option<u32> {
        if self.taken.is_empty() {
            self.taken = vec![false; (RANGE[1].load(Relaxed) / LARGE) as usize];
        }
        let Some(slot) = self.free_slots(slots) else {
            add(NO_SLOT, 1);
            said_once(&SAID_SLOTS, "pieces: their address range is full; buffers made from now on are served from title memory (said once; counted)");
            return None;
        };
        for s in slot..slot + slots {
            self.taken[s as usize] = true;
        }
        Some(slot)
    }

    /// Result of reserving piece room: ready immediately, needing sparse chunks
    /// outside `STATE`, or needing a brand-new buffer created outside `STATE`.
    fn reserve_room(&mut self, len: u64) -> Option<RoomReservation> {
        if len > OWN {
            let size = (len + TAIL).next_multiple_of(1 << 16);
            let slots = size.div_ceil(LARGE) as u32;
            let slot = self.reserve_new_buffer_slots(slots)?;
            return Some(RoomReservation::NeedNewBuffer { slot, slots, size, large: false, n: 0 });
        }
        let n = (len / UNIT) as u32;
        let mut found = if held_fit_enabled() { self.held_fit(n) } else { None };
        if found.is_none() {
            for (&slot, b) in &mut self.buffers {
                let Some(free) = b.free.as_mut() else { continue };
                if let Some(first) = take_units(free, n) {
                    found = Some((slot, first));
                    break;
                }
            }
        }
        let (slot, first) = match found {
            Some(found) => found,
            None => {
                let slot = self.reserve_new_buffer_slots(1)?;
                return Some(RoomReservation::NeedNewBuffer { slot, slots: 1, size: LARGE, large: true, n });
            }
        };
        let offset = u64::from(first) * UNIT;
        let b = self.buffers.get_mut(&slot)?;
        match &b.sparse {
            Some(sparse) => match sparse.try_span_present(offset, len) {
                Some(span) => Some(RoomReservation::Ready { slot, offset, span: Some(span) }),
                None => Some(RoomReservation::NeedSparse { slot, first, n, offset, sparse: sparse.clone() }),
            },
            None => Some(RoomReservation::Ready { slot, offset, span: None }),
        }
    }

    /// Prefers room for `n` units inside sparse chunks that already have backing
    /// tiles mapped (`ultra_low_vram` or explicit `LARP_PIECES_HELD_FIT=1`),
    /// probing low-address starts of up to [`FIT_LOOK`] candidate free runs per
    /// large buffer using stack storage (`0` heap allocations under `STATE.write()`).
    fn held_fit(&mut self, n: u32) -> Option<(u32, u32)> {
        let len = u64::from(n) * UNIT;
        let mut tries = [(0u32, 0u32); FIT_LOOK];
        let mut ranges = [(0u64, 0u64); FIT_LOOK];
        for (&slot, b) in &mut self.buffers {
            let (Some(free), Some(sparse)) = (b.free.as_mut(), b.sparse.as_ref()) else { continue };
            let count = fit_tries_into(free, n, &mut tries);
            if count == 0 {
                continue;
            }
            for i in 0..count {
                ranges[i] = (u64::from(tries[i].1) * UNIT, len);
            }
            if let Some(i) = sparse.first_held(&ranges[..count]) {
                let (run, at) = tries[i];
                take_at(free, run, at, n);
                let hits = HELD_FIT_HITS.fetch_add(1, Ordering::Relaxed) + 1;
                if hits == 1 || hits.is_power_of_two() && hits >= 64 {
                    tracing::info!(
                        hits,
                        misses = HELD_FIT_MISSES.load(Ordering::Relaxed),
                        "pieces: held_fit reused already-mapped sparse chunk"
                    );
                }
                return Some((slot, at));
            }
        }
        HELD_FIT_MISSES.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Detaches the piece at `address` from `State` under `STATE.write()`,
    /// returning `(address, end, id)` so the caller completes `stage::left`
    /// and `COPY_QUEUE` stale-upload cancellation completely OUTSIDE `STATE`.
    fn release(&mut self, address: u64) -> Option<(u64, u64, u64)> {
        let p = self.pieces.remove(&address)?;
        self.unregister_master(p.pager_block_gen, address, p.id);
        self.unregister_content_master(p.used, p.quick_sig, address, p.id);
        if let Some(objs) = self.aliases_by_master.remove(&address) {
            for obj in objs {
                if let Some(view) = self.by_alias_object.remove(&obj)
                    && view.is_content_alias
                {
                    self.unindex_alias_system(obj, view.system, view.used);
                }
            }
        }
        PIECES_GEN.fetch_add(1, Ordering::Release);
        PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
        self.unindex_system(address, p.system, p.used);
        if self.by_object.get(&p.object) == Some(&address) {
            self.by_object.remove(&p.object);
        }
        let (fence, live_stamp) = crate::host::piece_release_fence();
        let own = self.buffers.get(&p.slot).is_some_and(|b| b.free.is_none());
        let rest = if own { Rest::Own(p.slot) } else { Rest::Units(p.slot, (p.offset / UNIT) as u32, (p.len / UNIT) as u32, p.span) };
        if live_stamp != 0 {
            let held_bytes = match &rest {
                Rest::Units(_, _, n, _) => u64::from(*n) * UNIT,
                Rest::Own(slot) => self.buffers.get(slot).map_or(LARGE, |b| u64::from(b.slots) * LARGE),
            };
            self.resting_lists_bytes = self.resting_lists_bytes.saturating_add(held_bytes);
            self.resting_lists.push_back((live_stamp, rest, held_bytes));
            RESTING_LISTS_BYTES.store(self.resting_lists_bytes, Ordering::Relaxed);
            RESTING_LISTS_COUNT.store(self.resting_lists.len() as u64, Ordering::Relaxed);
        } else {
            let monotone = fence.max(self.resting.back().map_or(0, |r| r.0));
            self.resting.push_back((monotone, rest));
            NEXT_REST.store(self.resting.front().map_or(u64::MAX, |r| r.0), Ordering::Release);
        }
        Some((address, address + p.len.max(1), p.id))
    }
}

/// Post-release cleanup executed OUTSIDE `STATE.write()`: ends staged views
/// (`descriptor::stage::left`) and cancels unsent copies in `COPY_QUEUE`
/// (Bad3r's stale-upload fix) in one pass.
fn finish_released(items: &[(u64, u64, u64)]) {
    if items.is_empty() {
        return;
    }
    crate::descriptor::stage::left_batch(items);
    if !HAS_COPIES.load(Ordering::Acquire) {
        return;
    }
    let mut cancelled = 0u64;
    let mut dropped_holds: Vec<Arc<RingHold>> = Vec::new();
    let notify = {
        let mut q = copy_queue();
        if !q.copies.is_empty() {
            if items.len() <= 4 {
                q.copies.retain_mut(|pending| {
                    let drop_it = items.iter().any(|&(a, _, id)| pending.address == a && pending.id == id);
                    if drop_it {
                        cancelled += pending.copy.len;
                        if let Some(h) = pending.copy.ring_hold.take() {
                            dropped_holds.push(h);
                        }
                    }
                    !drop_it
                });
            } else {
                let mut set = crate::host::FastSet::with_capacity_and_hasher(items.len(), Default::default());
                for &(a, _, id) in items {
                    set.insert((a, id));
                }
                q.copies.retain_mut(|pending| {
                    let drop_it = set.contains(&(pending.address, pending.id));
                    if drop_it {
                        cancelled += pending.copy.len;
                        if let Some(h) = pending.copy.ring_hold.take() {
                            dropped_holds.push(h);
                        }
                    }
                    !drop_it
                });
            }
            if cancelled != 0 {
                q.bytes = q.bytes.saturating_sub(cancelled);
                HAS_COPIES.store(!q.copies.is_empty(), Ordering::Release);
                if q.copies.is_empty() {
                    HAS_FILLED_COPIES.store(false, Ordering::Release);
                }
            }
        }
        cancelled != 0
    };
    drop(dropped_holds);
    if notify {
        DRAINED.notify_all();
    }
}

/// Upload memory a cut lacks ([`State::cut`]): a buffer of its own of that
/// many bytes, or a new upload buffer.
enum Want {
    Own(u64),
    Upload,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
enum Made {
    Own(Arc<crate::host::PooledUpload>),
    Upload(Upload),
}

/// A cut of upload memory: the pooled upload handle, the offset in it, where the CPU
/// writes the bytes.
type Cut = (Arc<crate::host::PooledUpload>, u64, *mut u8);

/// The upload memory `want` asks for, recycled through `UPLOAD_POOL` (`Atlas C60`)
/// via `Arc<PooledUpload>`. Called with no lock held: a creation is a driver call.
fn make_upload(want: Want) -> Option<Made> {
    #[cfg(test)]
    if crate::staging::NONE_LEFT.load(Relaxed) {
        return None;
    }
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let upload = crate::host::take_pooled_upload_arc(host, crate::hostmem::Pool::Upload, len, "")?;
            Made::Own(upload)
        }
        Want::Upload => {
            let upload = crate::host::take_pooled_upload_arc(
                host,
                crate::hostmem::Pool::Upload,
                UPLOAD,
                "the pieces' upload memory",
            )?;
            Made::Upload(Upload { upload, used: 0 })
        }
    })
}

/// `len` bytes of upload memory: the buffer, the offset in it, where the
/// CPU writes them. `STATE` protects the table only: memory to be made (a
/// new upload buffer, or a buffer of its own over [`OWN_UPLOAD`]) is made
/// with the lock let go ([`make_upload`]), so that a submission's [`take`]
/// is not held up by a creation; then the lock is taken again and the cut
/// made with the new memory, which replaces the current buffer only if that
/// still lacks room (another cut may have made one meanwhile; the spare is
/// let go after the lock).
fn upload(len: u64) -> Option<Cut> {
    let want = {
        let mut g = UPLOAD_BUF.lock().unwrap_or_else(|e| e.into_inner());
        match cut_upload(&mut g, len, None) {
            Ok((cut, _)) => return Some(cut),
            Err(want) => want,
        }
    };
    let made = make_upload(want)?;
    let mut g = UPLOAD_BUF.lock().unwrap_or_else(|e| e.into_inner());
    let (cut, spare) = cut_upload(&mut g, len, Some(made)).ok()?;
    drop(g);
    drop(spare);
    Some(cut)
}

/// `n` units from the smallest free run that has them (O(log N) best-fit).
fn take_units(free: &mut FreeRuns, n: u32) -> Option<u32> {
    let &(len, first) = free.by_size.range((n, 0)..).next()?;
    free.by_size.remove(&(len, first));
    free.by_offset.remove(&first);
    if len > n {
        let rem_first = first + n;
        let rem_len = len - n;
        free.by_offset.insert(rem_first, rem_len);
        free.by_size.insert((rem_len, rem_first));
    }
    Some(first)
}

/// Writes up to `out.len()` low-address candidate `(run_start, take_at)`
/// placements into `out` with zero heap allocation (probing only the low end
/// so high-address sparse chunks stay free to unmap cleanly).
fn fit_tries_into(free: &FreeRuns, n: u32, out: &mut [(u32, u32)]) -> usize {
    let mut count = 0usize;
    for &(_len, run) in free.by_size.range((n, 0)..).take(out.len()) {
        out[count] = (run, run);
        count += 1;
    }
    count
}

/// Candidate `(run_start, take_at)` placements from the first `most` free runs
/// large enough for `n` units.
#[cfg(test)]
fn fit_tries(free: &FreeRuns, n: u32, most: usize) -> Vec<(u32, u32)> {
    let mut out = vec![(0u32, 0u32); most];
    let count = fit_tries_into(free, n, &mut out);
    out.truncate(count);
    out
}

/// Cuts `[at, at + n)` out of the free run starting at `run`, keeping any
/// prefix/suffix free in both `by_offset` and `by_size` indices.
fn take_at(free: &mut FreeRuns, run: u32, at: u32, n: u32) {
    let Some(len) = free.by_offset.remove(&run) else { return };
    free.by_size.remove(&(len, run));
    debug_assert!(run <= at && at + n <= run + len);
    if at > run {
        let left = at - run;
        free.by_offset.insert(run, left);
        free.by_size.insert((left, run));
    }
    if run + len > at + n {
        let right_at = at + n;
        let right_len = run + len - right_at;
        free.by_offset.insert(right_at, right_len);
        free.by_size.insert((right_len, right_at));
    }
}

/// Units `[first, first + n)` free again, joined with their neighbours.
fn give(free: &mut FreeRuns, mut first: u32, mut n: u32) {
    if let Some((&a, &len)) = free.by_offset.range(..first).next_back()
        && a + len == first
    {
        free.by_offset.remove(&a);
        free.by_size.remove(&(len, a));
        first = a;
        n += len;
    }
    if let Some(&len) = free.by_offset.get(&(first + n)) {
        free.by_offset.remove(&(first + n));
        free.by_size.remove(&(len, first + n));
        n += len;
    }
    free.by_offset.insert(first, n);
    free.by_size.insert((n, first));
}

static SAID_SLOTS: std::sync::Once = std::sync::Once::new();
static SAID_BUFFER: std::sync::Once = std::sync::Once::new();
static SAID_UPLOAD: std::sync::Once = std::sync::Once::new();
static SAID_LATE: std::sync::Once = std::sync::Once::new();

fn said_once(once: &'static std::sync::Once, text: &'static str) {
    once.call_once(|| tracing::warn!("{text}"));
}

/// The title creates buffer object `object` (its vtable `vtable`, bind
/// `bind`) over `len` bytes of memory at `system` (`gbuf_create_resource`,
/// replaced by the front end). Memory in the arena gets a piece: its
/// address, which the object's +0x38 holds from now on, its bytes as they
/// are now on their way up. None for memory outside the arena, and
/// (counted) when the card or the range has no room: the buffer is then
/// served from title memory as any other.
pub fn make(object: usize, vtable: usize, system: usize, len: usize, bind: u16) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    if !crate::pager::in_arena(system, len.max(1)) {
        // The object was made before, over memory in the arena, and not
        // ended since: that piece is not its any more.
        let rel = {
            let mut g = state_write();
            g.as_mut().and_then(|s| {
                let r = s.detach_object(object);
                if r.is_some() {
                    add(REMADE, 1);
                }
                r
            })
        };
        if let Some(r) = rel {
            finish_released(&[r]);
        }
        return None;
    }
    let _zone = larp_tracy::zone!("pieces: made");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let kind = kind_of(vtable);
    record_piece_made_stage0(kind, bind);
    // Query pager generation strictly BEFORE acquiring `STATE.write()` (zero lock inversion).
    let pager_block_gen = if !matches!(kind, Kind::Placed | Kind::Other) {
        record_dedup_miss(&DEDUP_MISS_KIND);
        0
    } else if len == 0 || is_gpu_writable_bind(bind) {
        record_dedup_miss(&DEDUP_MISS_BIND);
        0
    } else {
        match crate::pager::block_gen_at(system, len) {
            Some(g) if g != 0 => g,
            _ => {
                record_dedup_miss(&DEDUP_MISS_NO_GEN);
                0
            }
        }
    };
    // Stage A (`NS3-2.3`): compute fast sampled content signature outside `STATE`
    // (~15–50 ns; zero full-buffer read on unique buffers; excludes `Placed && bind==0x8`).
    let quick = if pager_block_gen != 0 && is_content_dedup_eligible(kind, bind, len) {
        quick_content_sig(system, len)
    } else {
        None
    };
    let quick_sig = quick.map_or(0, |q| q.sig);
    let mut incoming_content_hash = quick.and_then(|q| q.full_hash);
    let this_tid = std::thread::current().id();
    let plen = (len as u64).max(1).next_multiple_of(UNIT);
    let settled_drop;
    let mut remade_rel = None;
    let reservation = {
        let mut g = state_write();
        let s = g.get_or_insert_with(State::default);
        settled_drop = s.settle();
        if s.by_object.contains_key(&object) || s.by_alias_object.contains_key(&object) {
            remade_rel = s.detach_object(object);
            add(REMADE, 1);
        }
        // `FN2-MEM.2` / `NS3-2.3` Part A:
        // 1) Try same-`pager`-block interval dedup (`masters_by_gen`) first.
        // 2) On `Miss(None)`, try two-stage content-addressed `MasterPiece` dedup
        //    (`content_by_quick` + exact 256-bit BLAKE3 verification) across disjoint
        //    `pager` chunks for strictly read-only immutable buffers (`0` READ faults).
        if pager_block_gen != 0 {
            let mut attempt = s.try_alias_attempt(object, bind, pager_block_gen, system, len);
            if let AliasAttempt::Pending { master_address, master_id, uploader } = attempt {
                if uploader != Some(this_tid) {
                    drop(g);
                    wait_for_pending_master(master_address, master_id);
                    g = state_write();
                    let s = g.get_or_insert_with(State::default);
                    attempt = s.try_alias_attempt(object, bind, pager_block_gen, system, len);
                    if matches!(attempt, AliasAttempt::Pending { .. }) {
                        record_dedup_miss(&DEDUP_MISS_NOT_UPLOADED);
                    }
                } else {
                    record_dedup_miss(&DEDUP_MISS_NOT_UPLOADED);
                }
            }
            match attempt {
                AliasAttempt::Hit(alias_addr) => {
                    drop(g);
                    if let Some(r) = remade_rel {
                        finish_released(&[r]);
                    }
                    if !settled_drop.is_empty() {
                        crate::host::reap_now(0, settled_drop);
                    }
                    DEDUP_HITS.fetch_add(1, Relaxed);
                    DEDUP_BYTES.fetch_add(len as u64, Relaxed);
                    LAST_MADE_OBJECT.with(|c| c.set((alias_addr, object)));
                    maybe_log_mem_singletruth();
                    #[cfg(feature = "diagnostics")]
                    add(MADE_US, began.elapsed().as_micros() as u64);
                    return Some(alias_addr);
                }
                AliasAttempt::Miss(Some(DedupMiss::Reverse)) => {
                    record_dedup_miss(&DEDUP_MISS_REVERSE);
                }
                AliasAttempt::Miss(Some(DedupMiss::Partial)) => {
                    record_dedup_miss(&DEDUP_MISS_PARTIAL);
                }
                AliasAttempt::Miss(None) => {
                    let mut content_hit: Option<u64> = None;
                    if quick_sig != 0 {
                        let s = g.get_or_insert_with(State::default);
                        let candidates = s.collect_content_candidates(len, quick_sig);
                        if !candidates.is_empty() {
                            // Fast path: if `incoming_content_hash` is already known (len <= 192)
                            // and all candidates already have cached digests, match without dropping `g`.
                            let all_hashed = candidates.iter().all(|c| c.4);
                            let mut c_attempt = if let Some(h) = incoming_content_hash
                                && all_hashed
                            {
                                s.try_content_alias_with_hash(
                                    object,
                                    bind,
                                    kind,
                                    pager_block_gen,
                                    system,
                                    len,
                                    quick_sig,
                                    h,
                                )
                            } else {
                                drop(g);
                                let inc = match incoming_content_hash {
                                    Some(h) => Some(h),
                                    None => {
                                        let h = blake3_system(system, len);
                                        incoming_content_hash = h;
                                        h
                                    }
                                };
                                let mut computed: Vec<(u64, u64, [u8; 32])> = Vec::new();
                                if inc.is_some() && candidates.iter().any(|c| !c.4) {
                                    // Hold `STATE.read()` while hashing uncached candidate
                                    // masters so `pieces::released` cannot unmap them mid-read.
                                    let rg = state_read();
                                    if let Some(rs) = rg.as_ref() {
                                        for &(c_addr, c_id, _, _, has_hash) in &candidates {
                                            if has_hash {
                                                continue;
                                            }
                                            if let Some(p) = rs.current(c_addr, c_id)
                                                && !p.written
                                                && !p.decommitted
                                                && p.content_hash.is_none()
                                                && p.used == len
                                                && let Some(ch) = blake3_system(p.system, p.used)
                                            {
                                                computed.push((c_addr, c_id, ch));
                                            }
                                        }
                                    }
                                }
                                g = state_write();
                                let s = g.get_or_insert_with(State::default);
                                for (c_addr, c_id, ch) in computed {
                                    if let Some(p) = s.pieces.get_mut(&c_addr)
                                        && p.id == c_id
                                        && !p.written
                                        && p.content_hash.is_none()
                                    {
                                        p.content_hash = Some(ch);
                                    }
                                }
                                if let Some(h) = inc {
                                    s.try_content_alias_with_hash(
                                        object,
                                        bind,
                                        kind,
                                        pager_block_gen,
                                        system,
                                        len,
                                        quick_sig,
                                        h,
                                    )
                                } else {
                                    AliasAttempt::Miss(None)
                                }
                            };
                            if let AliasAttempt::Pending { master_address, master_id, uploader } = c_attempt
                                && let Some(h) = incoming_content_hash
                            {
                                if uploader != Some(this_tid) {
                                    drop(g);
                                    wait_for_pending_master(master_address, master_id);
                                    g = state_write();
                                    let s = g.get_or_insert_with(State::default);
                                    c_attempt = s.try_content_alias_with_hash(
                                        object,
                                        bind,
                                        kind,
                                        pager_block_gen,
                                        system,
                                        len,
                                        quick_sig,
                                        h,
                                    );
                                }
                            }
                            if let AliasAttempt::Hit(alias_addr) = c_attempt {
                                content_hit = Some(alias_addr);
                            }
                        }
                    }
                    if let Some(alias_addr) = content_hit {
                        drop(g);
                        if let Some(r) = remade_rel {
                            finish_released(&[r]);
                        }
                        if !settled_drop.is_empty() {
                            crate::host::reap_now(0, settled_drop);
                        }
                        DEDUP_HITS.fetch_add(1, Relaxed);
                        DEDUP_BYTES.fetch_add(len as u64, Relaxed);
                        CONTENT_DEDUP_HITS.fetch_add(1, Relaxed);
                        CONTENT_DEDUP_BYTES.fetch_add(len as u64, Relaxed);
                        LAST_MADE_OBJECT.with(|c| c.set((alias_addr, object)));
                        maybe_log_mem_singletruth();
                        #[cfg(feature = "diagnostics")]
                        add(MADE_US, began.elapsed().as_micros() as u64);
                        return Some(alias_addr);
                    }
                    let s = g.get_or_insert_with(State::default);
                    if s.has_live_gen_mismatch(pager_block_gen, system, len) {
                        DEDUP_MISS_GEN_MISMATCH.fetch_add(1, Relaxed);
                    } else {
                        DEDUP_MISS_NO_MASTER.fetch_add(1, Relaxed);
                    }
                }
                AliasAttempt::Pending { .. } => {}
            }
        }
        let s = g.get_or_insert_with(State::default);
        let Some(res) = s.reserve_room(plen) else {
            add(REFUSED, 1);
            drop(g);
            if let Some(r) = remade_rel {
                finish_released(&[r]);
            }
            if !settled_drop.is_empty() {
                crate::host::reap_now(0, settled_drop);
            }
            return None;
        };
        match res {
            RoomReservation::Ready { slot, offset, span } => {
                // Fast path (99.5%): chunks already mapped; install in the same lock.
                #[cfg(feature = "diagnostics")]
                {
                    let meeting = s.meeting(system, system + len.max(1));
                    if !meeting.is_empty() {
                        add(OVER_LIVE, 1);
                        let twice: usize = meeting
                            .iter()
                            .filter_map(|a| s.pieces.get(a))
                            .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                            .max()
                            .unwrap_or(0);
                        add(OVER_BYTES, twice as u64);
                        for old in &meeting {
                            if let Some(p) = s.pieces.get(old) {
                                made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                            }
                        }
                    }
                }
                let address = slot_address(slot) + offset;
                s.next_id += 1;
                let id = s.next_id;
                let prev_piece = s.pieces.insert(
                    address,
                    Piece {
                        id,
                        ready: AtomicBool::new(len == 0),
                        slot,
                        offset,
                        len: plen,
                        system,
                        used: len,
                        object,
                        bind,
                        kind,
                        written: false,
                        fills: 0,
                        decommitted: false,
                        owner_alive: true,
                        alias_refs: 0,
                        pager_block_gen,
                        quick_sig,
                        content_hash: incoming_content_hash,
                        uploader: (pager_block_gen != 0).then_some(this_tid),
                        span,
                        #[cfg(feature = "diagnostics")]
                        bound: false,
                    },
                );
                if prev_piece.is_some() {
                    PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
                }
                s.index_system(address, system, len);
                s.by_object.insert(object, address);
                if pager_block_gen != 0 {
                    s.register_master(address, id, pager_block_gen, system, len);
                }
                if quick_sig != 0 {
                    s.register_content_master(address, id, len, quick_sig);
                }
                PIECES_GEN.fetch_add(1, Ordering::Release);
                Ok((address, id))
            }
            RoomReservation::NeedSparse { slot, first, n, offset, sparse } => {
                Err(RoomReservation::NeedSparse { slot, first, n, offset, sparse })
            }
            RoomReservation::NeedNewBuffer { slot, slots, size, large, n } => {
                Err(RoomReservation::NeedNewBuffer { slot, slots, size, large, n })
            }
        }
    };
    let (address, id) = match reservation {
        Ok(pair) => pair,
        Err(RoomReservation::NeedNewBuffer { slot, slots, size, large, n }) => {
            // Allocate D3D12 buffer (`Sparse::new` / `uav_buffer`) + initial sparse span
            // completely OUTSIDE `PIECES` `STATE` lock so `pieces::take` never stalls.
            let made_res = (|| {
                let host = crate::host::host()?;
                let sparse = if large {
                    let sparse = crate::sparse::Sparse::new(
                        size,
                        chunk_bytes(),
                        windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON,
                        crate::sparse::Class::Geometry,
                    );
                    if sparse.is_none() {
                        crate::sparse::whole(crate::sparse::Class::Geometry);
                    }
                    sparse
                } else {
                    None
                };
                let (resource, mapped) = match &sparse {
                    Some(sp) => {
                        crate::host::note_buffer("streamed geometry's pieces, reserved", sp.resource(), size);
                        (Some(sp.resource().clone()), None)
                    }
                    None if pieces_direct_enabled() => match host.card_mapped_buffer_as(crate::hostmem::Pool::Geometry, size, true) {
                        Some((r, ptr)) => (Some(r), Some(ptr)),
                        None => (host.uav_buffer(crate::hostmem::Pool::Geometry, size), None),
                    },
                    None => (host.uav_buffer(crate::hostmem::Pool::Geometry, size), None),
                };
                let Some(resource) = resource else {
                    add(NO_BUFFER, 1);
                    said_once(&SAID_BUFFER, "pieces: no buffer on the card for more pieces; buffers made from now on are served from title memory (said once; counted)");
                    return None;
                };
                let span = if let Some(sp) = &sparse {
                    let Some(span) = sp.span(0, plen) else {
                        add(NO_BUFFER, 1);
                        return None;
                    };
                    Some(span)
                } else {
                    None
                };
                let start = slot_address(slot);
                crate::host::name(&resource, || {
                    format!("pieces {start:#x}+{size:#x}, {}", if large { "large" } else { "a piece's own" })
                });
                let shadow = Arc::new(Shadow::pieces(resource.clone(), start, size));
                Some((resource, mapped, sparse, span, shadow, start))
            })();
            let mut g = state_write();
            let s = g.get_or_insert_with(State::default);
            let Some((resource, mapped, sparse, span, shadow, start)) = made_res else {
                for idx in slot..slot + slots {
                    if let Some(t) = s.taken.get_mut(idx as usize) {
                        *t = false;
                    }
                }
                add(REFUSED, 1);
                drop(g);
                if let Some(r) = remade_rel {
                    finish_released(&[r]);
                }
                if !settled_drop.is_empty() {
                    crate::host::reap_now(0, settled_drop);
                }
                return None;
            };
            {
                let mut shadows = SHADOWS.write().unwrap_or_else(|e| e.into_inner());
                for idx in slot..slot + slots {
                    if let Some(e) = shadows.get_mut(idx as usize) {
                        *e = Some(shadow.clone());
                    }
                }
                if large && slots == 1 && (slot as usize) < LARGE_SLOTS {
                    let _ = LARGE_SHADOWS[slot as usize].set(shadow.clone());
                }
                crate::descriptor::stage::changed(start, start + u64::from(slots) * LARGE);
            }
            let free = if large {
                let mut f = FreeRuns::new_full(UNITS);
                let _ = take_units(&mut f, n);
                Some(f)
            } else {
                None
            };
            s.buffers.insert(slot, Buffer { resource, mapped, slots, free, sparse });
            if large {
                s.large_made += 1;
                add(LARGE_MADE, 1);
            } else {
                s.own_made += 1;
                add(OWN_MADE, 1);
            }
            if s.by_object.contains_key(&object) || s.by_alias_object.contains_key(&object) {
                if let Some(r) = s.detach_object(object) {
                    if let Some(prev) = remade_rel.replace(r) {
                        finish_released(&[prev]);
                    }
                }
                add(REMADE, 1);
            }
            #[cfg(feature = "diagnostics")]
            {
                let meeting = s.meeting(system, system + len.max(1));
                if !meeting.is_empty() {
                    add(OVER_LIVE, 1);
                    let twice: usize = meeting
                        .iter()
                        .filter_map(|a| s.pieces.get(a))
                        .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                        .max()
                        .unwrap_or(0);
                    add(OVER_BYTES, twice as u64);
                    for old in &meeting {
                        if let Some(p) = s.pieces.get(old) {
                            made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                        }
                    }
                }
            }
            let address = start;
            s.next_id += 1;
            let id = s.next_id;
            let prev_piece = s.pieces.insert(
                address,
                Piece {
                    id,
                    ready: AtomicBool::new(len == 0),
                    slot,
                    offset: 0,
                    len: plen,
                    system,
                    used: len,
                    object,
                    bind,
                    kind,
                    written: false,
                    fills: 0,
                    decommitted: false,
                    owner_alive: true,
                    alias_refs: 0,
                    pager_block_gen,
                    quick_sig,
                    content_hash: incoming_content_hash,
                    uploader: (pager_block_gen != 0).then_some(this_tid),
                    span,
                    #[cfg(feature = "diagnostics")]
                    bound: false,
                },
            );
            if prev_piece.is_some() {
                PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
            }
            s.index_system(address, system, len);
            s.by_object.insert(object, address);
            if pager_block_gen != 0 {
                s.register_master(address, id, pager_block_gen, system, len);
            }
            if quick_sig != 0 {
                s.register_content_master(address, id, len, quick_sig);
            }
            PIECES_GEN.fetch_add(1, Ordering::Release);
            (address, id)
        }
        Err(RoomReservation::NeedSparse { slot, first, n, offset, sparse }) => {
            // Slow path (0.5%): allocate new 4 MiB sparse chunk(s) OUTSIDE `PIECES` `STATE` lock
            // so `heaps::tiles` / `CreateHeap` never stalls `pieces::take` on the submit thread.
            let span = sparse.span(offset, plen);
            let mut g = state_write();
            let s = g.get_or_insert_with(State::default);
            let Some(span) = span else {
                if let Some(b) = s.buffers.get_mut(&slot)
                    && let Some(free) = b.free.as_mut()
                {
                    give(free, first, n);
                }
                add(NO_BUFFER, 1);
                add(REFUSED, 1);
                drop(g);
                if let Some(r) = remade_rel {
                    finish_released(&[r]);
                }
                if !settled_drop.is_empty() {
                    crate::host::reap_now(0, settled_drop);
                }
                return None;
            };
            if s.by_object.contains_key(&object) || s.by_alias_object.contains_key(&object) {
                if let Some(r) = s.detach_object(object) {
                    if let Some(prev) = remade_rel.replace(r) {
                        finish_released(&[prev]);
                    }
                }
                add(REMADE, 1);
            }
            #[cfg(feature = "diagnostics")]
            {
                let meeting = s.meeting(system, system + len.max(1));
                if !meeting.is_empty() {
                    add(OVER_LIVE, 1);
                    let twice: usize = meeting
                        .iter()
                        .filter_map(|a| s.pieces.get(a))
                        .map(|p| (system + len).min(p.system + p.used).saturating_sub(system.max(p.system)))
                        .max()
                        .unwrap_or(0);
                    add(OVER_BYTES, twice as u64);
                    for old in &meeting {
                        if let Some(p) = s.pieces.get(old) {
                            made_over(*old, p, s.next_id, object, vtable, system, len, bind);
                        }
                    }
                }
            }
            let address = slot_address(slot) + offset;
            s.next_id += 1;
            let id = s.next_id;
            let prev_piece = s.pieces.insert(
                address,
                Piece {
                    id,
                    ready: AtomicBool::new(len == 0),
                    slot,
                    offset,
                    len: plen,
                    system,
                    used: len,
                    object,
                    bind,
                    kind,
                    written: false,
                    fills: 0,
                    decommitted: false,
                    owner_alive: true,
                    alias_refs: 0,
                    pager_block_gen,
                    quick_sig,
                    content_hash: incoming_content_hash,
                    uploader: (pager_block_gen != 0).then_some(this_tid),
                    span: Some(span),
                    #[cfg(feature = "diagnostics")]
                    bound: false,
                },
            );
            if prev_piece.is_some() {
                PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
            }
            s.index_system(address, system, len);
            s.by_object.insert(object, address);
            if pager_block_gen != 0 {
                s.register_master(address, id, pager_block_gen, system, len);
            }
            if quick_sig != 0 {
                s.register_content_master(address, id, len, quick_sig);
            }
            PIECES_GEN.fetch_add(1, Ordering::Release);
            (address, id)
        }
        Err(RoomReservation::Ready { .. }) => unreachable!(),
    };
    if let Some(r) = remade_rel {
        finish_released(&[r]);
    }
    if !settled_drop.is_empty() {
        crate::host::reap_now(0, settled_drop);
    }
    let uploaded = go_up(address, id, system, len, None, false);
    let initial = initial_address(&STATE, address, id, uploaded);
    if pager_block_gen != 0 {
        notify_master_ready();
    }
    let Some(address) = initial else {
        #[cfg(feature = "diagnostics")]
        add(MADE_US, began.elapsed().as_micros() as u64);
        return None;
    };
    LAST_MADE_OBJECT.with(|c| c.set((address, object)));
    add(MADE + kind as usize, 1);
    #[cfg(feature = "diagnostics")]
    made_bind(bind, kind, vtable);
    // Opt-in `LARP_DECOMMIT_GEOMETRY=1` (default OFF: RAGE reads `bind=9` `VB|SRV`
    // placed buffers on CPU; excluded via `bind & 8`).
    if uploaded
        && kind == Kind::Placed
        && len >= 16 * 1024
        && (bind & (2 | 4 | 8 | 0x80)) == 0
        && crate::pager::decommit_geometry_enabled()
    {
        let p_start = system.next_multiple_of(4096);
        let p_end = (system + len) & !4095;
        if p_end > p_start {
            let flipped = {
                let mut g = state_write();
                if let Some(s) = g.as_mut() {
                    let sole_owner = s
                        .pieces
                        .get(&address)
                        .is_some_and(|p| p.id == id && !p.written)
                        && !s.has_alias_meeting(p_start, p_end)
                        && {
                            let meeting = s.meeting(p_start, p_end);
                            meeting.len() == 1 && meeting[0] == address
                        };
                    if sole_owner {
                        if let Some(p) = s.pieces.get_mut(&address) {
                            let was_decommitted = p.decommitted;
                            p.decommitted = true;
                            if !was_decommitted {
                                PIECES_GEN.fetch_add(1, Ordering::Release);
                                PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
                            }
                            Some(!was_decommitted)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };
            if let Some(flipped_from_false) = flipped {
                let queued = crate::pager::enqueue_soft_decommit(p_start, p_end - p_start);
                if queued == 0 && flipped_from_false {
                    unmark_gpu_only_pieces(&[(address, id)]);
                }
            }
        }
    }
    // `FN2-MEM.2` Part B (default ON; `LARP_PAGER_DECOMMIT_GPU_ONLY=0` disables):
    // attempt safe full-64 KiB pure-GPU block reclaim (`bind=1` pure VB without
    // bit-8, `bind=2` IB, `bind=3` VB|IB) after upload finishes — including
    // multi-piece 64 KiB pages packed with pieces `< 64 KiB` and mixed
    // texture+piece pages where every uncovered 4 KiB sub-page is pure-GPU.
    if uploaded
        && kind == Kind::Placed
        && len > 0
        && is_gpu_only_decommit_bind(bind)
        && crate::pager::decommit_gpu_only_enabled()
    {
        GPU_ONLY_CALLS.fetch_add(1, Relaxed);
        let p_start = system & !(crate::pager::PAGE - 1);
        if let Some(raw_end) = system.checked_add(len) {
            let p_end = raw_end.next_multiple_of(crate::pager::PAGE);
            if p_end > p_start {
                if len >= crate::pager::PAGE {
                    crate::pager::try_decommit_gpu_only_pages(p_start, p_end - p_start);
                } else {
                    let mut p_addr = p_start;
                    while p_addr < p_end {
                        let has_soft = crate::pager::page_has_any_soft_decommit(p_addr);
                        if page_may_complete_gpu_only(p_addr, crate::pager::PAGE, has_soft) {
                            crate::pager::try_decommit_gpu_only_pages(p_addr, crate::pager::PAGE);
                        }
                        p_addr += crate::pager::PAGE;
                    }
                }
            }
        }
    }
    add(MADE_BYTES, len as u64);
    #[cfg(feature = "diagnostics")]
    add(MADE_US, began.elapsed().as_micros() as u64);
    Some(address)
}

/// Waits outside `STATE` for a pre-registered pending-upload master to finish
/// `go_up()` (setting `ready = true`) or be removed on upload failure.
fn wait_for_pending_master(master_address: u64, master_id: u64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
    loop {
        let seq = *MASTER_READY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let done = {
            let g = state_read();
            match g.as_ref().and_then(|s| s.current(master_address, master_id)) {
                None => true,
                Some(p) => p.written || p.ready.load(Ordering::Acquire),
            }
        };
        if done {
            return;
        }
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return;
        }
        let guard = MASTER_READY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == seq {
            let _ = MASTER_READY_CV.wait_timeout(guard, left).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Plan returned by [`try_mark_gpu_only_page_decommitted`]: exact 4 KiB-aligned
/// sub-ranges covered by pure-GPU pieces (never touching already-decommitted
/// `already_soft_mask` sub-pages) plus the `(address, id)` pieces flipped
/// `decommitted: false -> true` so enqueue failure rolls back cleanly.
pub(crate) struct GpuOnlyPagePlan {
    pub(crate) ranges: Vec<(usize, usize)>,
    pub(crate) newly_marked: Vec<(u64, u64)>,
}

/// Fast read-only pre-check used for multi-piece `< 64 KiB` uploads so
/// `pieces::make` skips `pager::STATE` while a page is still partial or holds
/// ineligible pieces.
fn page_may_complete_gpu_only(page_addr: usize, page_len: usize, has_soft_decommit: bool) -> bool {
    let Some(page_end) = page_addr.checked_add(page_len) else {
        return false;
    };
    let g = state_read();
    let Some(s) = g.as_ref() else {
        return false;
    };
    if s.has_alias_meeting(page_addr, page_end) {
        return false;
    }
    let meeting = s.meeting(page_addr, page_end);
    if meeting.is_empty() {
        return false;
    }
    let mut sum = 0usize;
    let mut any_unmarked = false;
    for &addr in &meeting {
        let Some(p) = s.pieces.get(&addr) else {
            return false;
        };
        if p.kind != Kind::Placed
            || !is_gpu_only_decommit_bind(p.bind)
            || p.written
            || !p.ready.load(Ordering::Acquire)
        {
            return false;
        }
        any_unmarked |= !p.decommitted;
        let s0 = p.system.max(page_addr);
        let s1 = p.system.saturating_add(p.used).min(page_end);
        sum = sum.saturating_add(s1.saturating_sub(s0));
    }
    if !any_unmarked {
        return false;
    }
    sum >= page_len || (has_soft_decommit && sum >= 4096)
}

/// Checks whether `[page_addr, page_addr + page_len)` is 100% covered by live,
/// already-uploaded, non-`written`, pure-GPU (`is_gpu_only_decommit_bind`)
/// `Kind::Placed` pieces (or, for a 64 KiB page with `already_soft_mask != 0`,
/// every byte not already soft-decommitted by uploaded textures is covered by
/// such pieces with no gap and no ineligible piece anywhere on the page).
/// Atomically marks pieces overlapping the reclaimed range(s) `decommitted = true`
/// before `pager` enqueues `MEM_DECOMMIT`.
pub(crate) fn try_mark_gpu_only_page_decommitted(
    page_addr: usize,
    page_len: usize,
    already_soft_mask: u16,
) -> Option<GpuOnlyPagePlan> {
    plan_gpu_only_page_in(&STATE, page_addr, page_len, already_soft_mask)
}

fn plan_gpu_only_page_in(
    table: &RwLock<Option<State>>,
    page_addr: usize,
    page_len: usize,
    already_soft_mask: u16,
) -> Option<GpuOnlyPagePlan> {
    const SUB: usize = 4096;
    let page_end = page_addr.checked_add(page_len)?;
    if page_len == 0 {
        return None;
    }
    let mut g = table.write().unwrap_or_else(|e| e.into_inner());
    let s = g.as_mut()?;
    if s.has_alias_meeting(page_addr, page_end) {
        GPU_ONLY_SKIP_BIND.fetch_add(1, Relaxed);
        return None;
    }
    let meeting = s.meeting(page_addr, page_end);
    if meeting.is_empty() {
        GPU_ONLY_SKIP_GAP.fetch_add(1, Relaxed);
        return None;
    }
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(meeting.len());
    for &addr in &meeting {
        let p = s.pieces.get(&addr)?;
        if p.kind != Kind::Placed
            || !is_gpu_only_decommit_bind(p.bind)
            || p.written
            || !p.ready.load(Ordering::Acquire)
        {
            GPU_ONLY_SKIP_BIND.fetch_add(1, Relaxed);
            return None;
        }
        let end = p.system.saturating_add(p.used);
        let a = p.system.max(page_addr);
        let b = end.min(page_end);
        if b > a {
            spans.push((a, b));
        }
    }
    if spans.is_empty() {
        GPU_ONLY_SKIP_GAP.fetch_add(1, Relaxed);
        return None;
    }
    spans.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    // Fast full-page path: pieces wholly cover `[page_addr, page_end)`.
    let ranges = if merged.len() == 1 && merged[0] == (page_addr, page_end) {
        vec![(page_addr, page_end)]
    } else if already_soft_mask != 0 && page_len == crate::pager::PAGE && (page_addr & (SUB - 1)) == 0 {
        // Mixed texture + pure-GPU 64 KiB page: verify every byte in `[0, 64K)` is
        // covered by either `merged` OR an already-soft-decommitted 4 KiB sub-page,
        // and ONLY emit 4 KiB sub-pages wholly covered by pure-GPU pieces that are
        // not already in `already_soft_mask` (never re-decommitting texture slots!).
        let mut all_spans = merged.clone();
        let mut piece_full_mask = 0u16;
        for k in 0..16usize {
            let sub_a = page_addr + k * SUB;
            let sub_b = sub_a + SUB;
            if (already_soft_mask & (1u16 << k)) != 0 {
                all_spans.push((sub_a, sub_b));
            }
            if merged.iter().any(|&(a, b)| a <= sub_a && sub_b <= b) {
                piece_full_mask |= 1u16 << k;
            }
        }
        all_spans.sort_unstable();
        let mut covered = page_addr;
        for (a, b) in all_spans {
            if a > covered {
                GPU_ONLY_SKIP_GAP.fetch_add(1, Relaxed);
                return None;
            }
            covered = covered.max(b);
            if covered >= page_end {
                break;
            }
        }
        if covered < page_end {
            GPU_ONLY_SKIP_GAP.fetch_add(1, Relaxed);
            return None;
        }
        let reclaim_mask = piece_full_mask & !already_soft_mask;
        if reclaim_mask == 0 {
            return None;
        }
        let mut out = Vec::new();
        let mut rem = reclaim_mask;
        while rem != 0 {
            let start_sub = rem.trailing_zeros();
            let shifted = rem >> start_sub;
            let run = (!shifted).trailing_zeros().min(16 - start_sub);
            let run_mask = (((1u32 << run) - 1) << start_sub) as u16;
            rem &= !run_mask;
            out.push((
                page_addr + (start_sub as usize) * SUB,
                page_addr + ((start_sub + run) as usize) * SUB,
            ));
        }
        out
    } else {
        GPU_ONLY_SKIP_GAP.fetch_add(1, Relaxed);
        return None;
    };
    let mut newly_marked = Vec::new();
    for addr in meeting {
        if let Some(p) = s.pieces.get_mut(&addr)
            && !p.decommitted
        {
            let p_end = p.system.saturating_add(p.used);
            if ranges.iter().any(|&(ra, rb)| p.system < rb && ra < p_end) {
                p.decommitted = true;
                newly_marked.push((addr, p.id));
            }
        }
    }
    if !newly_marked.is_empty() {
        PIECES_GEN.fetch_add(1, Ordering::Release);
        PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
    }
    Some(GpuOnlyPagePlan { ranges, newly_marked })
}

/// Reverts `decommitted = false` for `(address, id)` pieces whose decommit
/// enqueue failed/returned `0` (race-safe: matches exact piece generation `id`).
pub(crate) fn unmark_gpu_only_pieces(targets: &[(u64, u64)]) {
    unmark_gpu_only_pieces_in(&STATE, targets);
}

fn unmark_gpu_only_pieces_in(table: &RwLock<Option<State>>, targets: &[(u64, u64)]) {
    if targets.is_empty() {
        return;
    }
    let mut g = table.write().unwrap_or_else(|e| e.into_inner());
    let Some(s) = g.as_mut() else {
        return;
    };
    let mut changed = false;
    for &(addr, id) in targets {
        if let Some(p) = s.pieces.get_mut(&addr)
            && p.id == id
            && p.decommitted
        {
            p.decommitted = false;
            changed = true;
        }
    }
    if changed {
        PIECES_GEN.fetch_add(1, Ordering::Release);
        PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Race-free mark-then-enqueue helper: verifies pure-GPU coverage and flips
/// `decommitted = true` before invoking `enqueue`, reverting every newly flipped
/// piece if `enqueue` returns `0`.
#[cfg_attr(not(test), allow(dead_code))]
fn apply_gpu_only_decommit_with(
    table: &RwLock<Option<State>>,
    page_addr: usize,
    page_len: usize,
    already_soft_mask: u16,
    mut enqueue: impl FnMut(usize, usize) -> u64,
) -> u64 {
    let Some(plan) = plan_gpu_only_page_in(table, page_addr, page_len, already_soft_mask) else {
        return 0;
    };
    let mut queued = 0u64;
    for (a, b) in plan.ranges {
        queued += enqueue(a, b - a);
    }
    if queued == 0 && !plan.newly_marked.is_empty() {
        unmark_gpu_only_pieces_in(table, &plan.newly_marked);
    }
    queued
}

/// Diagnostic lookup for `pager.rs` VEH read-fault canary: finds any live piece
/// whose CPU system backing contains `at` (uses `try_read` so VEH never deadlocks!).
pub(crate) fn debug_owner_at_system(at: usize) -> Option<(u16, usize, u8, bool)> {
    let g = STATE.try_read().ok()?;
    let s = g.as_ref()?;
    let m = s.meeting(at, at.saturating_add(1));
    let addr = m.first()?;
    let p = s.pieces.get(addr)?;
    Some((p.bind, p.used, p.kind as u8, p.decommitted))
}

/// A failed first upload must not expose old buffer contents. Preparation
/// ran without the table lock, so the address may already have a new owner.
fn initial_address(
    table: &RwLock<Option<State>>,
    address: u64,
    id: u64,
    uploaded: bool,
) -> Option<u64> {
    if uploaded {
        return Some(address);
    }
    add(REFUSED, 1);
    let rel = {
        let mut g = table.write().unwrap_or_else(|e| e.into_inner());
        g.as_mut().and_then(|s| s.current(address, id).is_some().then(|| s.release(address)).flatten())
    };
    if let Some(r) = rel {
        finish_released(&[r]);
    }
    None
}

/// The piece made at `address` was not used after all (the title's
/// creation failed after it): released at once.
pub fn unmade(address: u64) {
    let last_obj = LAST_MADE_OBJECT.with(|c| {
        let (a, obj) = c.get();
        if a == address && obj != 0 {
            c.set((0, 0));
            Some(obj)
        } else {
            None
        }
    });
    let rel = state_write().as_mut().and_then(|s| match last_obj {
        Some(obj) => s.detach_object(obj),
        None => s.unmake_by_address(address),
    });
    if let Some(r) = rel {
        finish_released(&[r]);
    }
}

/// The title ends buffer object `object`, whose memory is at `system`
/// (`gbuf_release`, before it runs): its piece is released. An object in
/// the arena with no piece is counted (one refused a piece, or one over a
/// piece's address: the compute graph's).
pub fn ended(object: usize, system: usize) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let rel = {
        let mut g = state_write();
        let Some(s) = g.as_mut() else { return };
        if s.by_object.contains_key(&object) || s.by_alias_object.contains_key(&object) {
            let r = s.detach_object(object);
            add(ENDED, 1);
            r
        } else if crate::pager::in_arena(system, 1) {
            add(ENDED_NO_PIECE, 1);
            None
        } else {
            None
        }
    };
    if let Some(r) = rel {
        finish_released(&[r]);
    }
}

/// Send `len` bytes at `system` to piece `id` at `address`. Only a refill
/// has an offset (possibly zero). Publish only if the piece is still live
/// after preparing the upload. Returns `true` iff the bytes were read and
/// staged (or written directly to ReBAR VRAM) cleanly.
fn go_up(address: u64, id: u64, system: usize, len: usize, refill: Option<u64>, overwrite: bool) -> bool {
    go_up_result(address, id, system, len, refill, overwrite) == Raised::Queued
}

/// What became of the bytes [`raise`] was to queue.
#[derive(Debug, PartialEq, Eq)]
enum Raised {
    Queued,
    /// Bytes could not be fully read; zeros were queued so no retry is needed.
    Unreadable,
    /// The piece is released, or for a late fill the card's: dropped.
    Gone,
    /// The piece holds what it held (no upload memory or room limit reached).
    NoMemory,
    /// For a late fill: the title filled the piece again after the bytes were
    /// asked for. They may be older than what that fill queued: retry later.
    Overtaken,
}

/// `len` bytes `at` bytes into piece `id` at `address`, which the title has
/// filled and which are not on the card yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LateFill {
    address: u64,
    id: u64,
    at: u64,
    len: usize,
}

impl LateFill {
    /// Whether the two write some of the same bytes of a piece.
    fn meets(&self, other: &Self) -> bool {
        (self.address, self.id) == (other.address, other.id)
            && self.at < other.at.saturating_add(other.len as u64)
            && other.at < self.at.saturating_add(self.len as u64)
    }
}

fn late(fills: impl IntoIterator<Item = LateFill>) {
    let mut g = state_write();
    let late = &mut g.get_or_insert_with(State::default).late;
    for fill in fills {
        if !late.contains(&fill) {
            late.push(fill);
        }
        ANY_LATE.store(true, Ordering::Release);
    }
}

fn go_up_result(address: u64, id: u64, system: usize, len: usize, refill: Option<u64>, overwrite: bool) -> Raised {
    if len == 0 {
        return Raised::Queued;
    }
    let at = refill.unwrap_or(0);
    // Direct write into CPU-visible ReBAR VRAM backing.
    if !overwrite && pieces_direct_enabled() {
        let g = state_read();
        if let Some(dst_ptr) = g.as_ref().and_then(|s| {
            let p = s.pieces.get(&address).filter(|p| p.id == id)?;
            let base = s.buffers.get(&p.slot)?.mapped?;
            // SAFETY: `[p.offset + at, p.offset + at + len)` lies inside the buffer mapping.
            Some(unsafe { base.add((p.offset + at) as usize) })
        }) {
            drop(g);
            let mut read_ok = true;
            if !crate::safecopy::copy_known(system as *const u8, dst_ptr, len) {
                // SAFETY: writable CPU-visible VRAM slice of `len` bytes.
                let into = unsafe { std::slice::from_raw_parts_mut(dst_ptr, len) };
                if !crate::host::read_title(system as *const u8, into) {
                    // A failed read can leave part or none of `into` written: upload zeros,
                    // never stale WC/VRAM bytes (`18-larpcity-neo 801666a`, GPL-3.0-or-later).
                    into.fill(0);
                    add(UNREADABLE, 1);
                    read_ok = false;
                }
            }
            #[cfg(target_arch = "x86_64")]
            // SAFETY: flush write-combining buffers before GPU visibility.
            unsafe {
                std::arch::x86_64::_mm_sfence();
            }
            if read_ok {
                let g = state_read();
                if let Some(p) = g.as_ref().and_then(|s| s.current(address, id)) {
                    p.queued(refill);
                    return Raised::Queued;
                }
                return Raised::Gone;
            }
            return Raised::Unreadable;
        }
    }
    if !wait_for_room(len as u64) {
        add(NO_UPLOAD, 1);
        return Raised::NoMemory;
    }
    raise(address, id, system, len, at, refill, overwrite, None)
}

/// [`go_up`] for bytes whose room is already reserved in `COPY_QUEUE`.
/// A late fill gives the piece's [`Piece::fills`] from before the bytes are
/// read (`late`): whether they may still go is asked under `STATE.read()`
/// right before queuing into `COPY_QUEUE`, as the card's writes and newer
/// fills are stated at any time until then. The title's own fill, at its
/// own time, goes up whatever wrote the piece before.
#[allow(clippy::too_many_arguments)]
fn raise(
    address: u64,
    id: u64,
    system: usize,
    len: usize,
    at: u64,
    refill: Option<u64>,
    overwrite: bool,
    late: Option<u64>,
) -> Raised {
    let align = if len >= 64 { 64 } else { 16 };
    let ring_cut = if (len as u64) <= OWN_UPLOAD {
        // Align `>= 64 B` WC upload-ring cuts to 64 B so `larp_read_in_place_avx2_wide_start`
        // takes its straight-line aligned WC store burst path without head alignment splits.
        UPLOAD_RING.lock().unwrap_or_else(|e| e.into_inner()).try_cut_raii(len as u64, align)
    } else {
        None
    };
    let (from_res, offset, data, upload_guard, ring_hold) = match ring_cut {
        Some((res, off, ptr, ticket)) => (res, off, ptr, None, Some(Arc::new(RingHold::one(ticket)))),
        None => {
            let Some((buffer, offset, data)) = upload(len as u64) else {
                add(NO_UPLOAD, 1);
                said_once(&SAID_UPLOAD, "pieces: no upload memory; a piece's bytes did not go up (said once; counted)");
                release_room(len as u64);
                return Raised::NoMemory;
            };
            let res = buffer.resource().clone();
            (res, offset, data, Some(buffer), None)
        }
    };
    // SAFETY: the upload memory cut for these `len` bytes.
    // `system` lies inside the pager arena (verified in `made`), so try the
    // leaf AVX2 VEH-protected copy directly before falling back to `read_title`.
    let mut read_ok = true;
    if !crate::safecopy::copy_known(system as *const u8, data, len) {
        let into = unsafe { std::slice::from_raw_parts_mut(data, len) };
        if !crate::host::read_title(system as *const u8, into) {
            // A failed read can leave part or none of `into` written: upload zeros,
            // never stale upload-ring bytes (`18-larpcity-neo 801666a`, GPL-3.0-or-later).
            into.fill(0);
            add(UNREADABLE, 1);
            read_ok = false;
        }
    }
    // Lock order: `STATE.read()` -> `COPY_QUEUE.lock()`. Holding `STATE.read()`
    // across the push guarantees `release()` (which takes `STATE.write()` before
    // cancelling in `COPY_QUEUE`) cannot miss an in-flight `raise()`.
    let g = state_read();
    let to = match g.as_ref().and_then(|s| s.current(address, id).map(|p| (s, p))) {
        Some((_, p)) if late.is_some() && p.written => Err(Raised::Gone),
        Some((_, p)) if late.is_some_and(|fills| fills != p.fills) => Err(Raised::Overtaken),
        Some((s, p)) => s
            .buffers
            .get(&p.slot)
            .map(|b| (p, b.resource.clone(), p.offset))
            .ok_or(Raised::Gone),
        None => Err(Raised::Gone),
    };
    let (piece, to, offset_in) = match to {
        Ok(to) => to,
        Err(why) => {
            drop(g);
            drop(ring_hold);
            drop(upload_guard);
            release_room(len as u64);
            return why;
        }
    };
    let mut q = copy_queue();
    q.copies.push(PendingCopy {
        address,
        id,
        overwrite,
        copy: crate::host::CopyUp {
            class: crate::host::CopyClass::Pieces,
            to,
            from: from_res,
            offset,
            at: offset_in + at,
            len: len as u64,
            upload_guard,
            ring_hold,
        },
    });
    if overwrite {
        HAS_FILLED_COPIES.store(true, Ordering::Release);
    }
    HAS_COPIES.store(true, Ordering::Release);
    if read_ok {
        piece.queued(refill);
        Raised::Queued
    } else {
        Raised::Unreadable
    }
}

/// Waits up to a second for room, then reserves `len` through preparation
/// and queueing until the copy is taken or cancelled. A wait that ran out
/// ends the others that wait beside it too ([`CopyQueue::must_wait`]). False,
/// with nothing reserved, if a wait ran out and `len` would go past [`LIMIT`].
#[must_use]
fn wait_for_room(len: u64) -> bool {
    let mut q = copy_queue();
    let mut until = None;
    loop {
        if !q.must_wait(len) {
            q.bytes = q.bytes.saturating_add(len);
            return true;
        }
        let fits = q.bytes.saturating_add(len) <= LIMIT;
        if q.waited_out != 0 && !fits {
            return false;
        }
        let now = std::time::Instant::now();
        let until = *until.get_or_insert_with(|| {
            add(WAITS, 1);
            now + std::time::Duration::from_secs(1)
        });
        let left = until.saturating_duration_since(now);
        if left.is_zero() {
            add(WAIT_TIMEOUTS, 1);
            q.waited_out = q.bytes.min(LIMIT - MOST);
            if fits {
                q.bytes = q.bytes.saturating_add(len);
            }
            drop(q);
            DRAINED.notify_all();
            return fits;
        }
        q = DRAINED.wait_timeout(q, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

fn release_room(len: u64) {
    let mut q = copy_queue();
    q.bytes = q.bytes.saturating_sub(len);
    drop(q);
    DRAINED.notify_all();
}

/// True when at least one in-place piece overwrite (`filled()`) is queued.
#[inline]
pub(crate) fn has_filled_copies() -> bool {
    HAS_FILLED_COPIES.load(Ordering::Acquire)
}

/// Coalesces adjacent contiguous same-buffer piece `CopyUp` runs in place
/// (`04-jaxe c3a9cd2d`), preserving exact order on any gap or overlap.
fn merge_copy_runs(copies: &mut Vec<crate::host::CopyUp>) {
    use windows::core::Interface;
    if copies.len() < 2 {
        return;
    }
    let mut write = 0usize;
    for read in 1..copies.len() {
        let can_merge = {
            let prev = &copies[write];
            let cur = &copies[read];
            let same_guard = match (&prev.upload_guard, &cur.upload_guard) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            let mergeable_ring = match (&prev.ring_hold, &cur.ring_hold) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::strong_count(a) == 1 && Arc::strong_count(b) == 1,
                _ => false,
            };
            same_guard
                && mergeable_ring
                && prev.to.as_raw() == cur.to.as_raw()
                && prev.from.as_raw() == cur.from.as_raw()
                && prev.offset.checked_add(prev.len) == Some(cur.offset)
                && prev.at.checked_add(prev.len) == Some(cur.at)
        };
        if can_merge {
            copies[write].len += copies[read].len;
            if let Some(mut rhs_arc) = copies[read].ring_hold.take()
                && let Some(lhs_arc) = copies[write].ring_hold.as_mut()
                && let (Some(lhs), Some(rhs)) = (Arc::get_mut(lhs_arc), Arc::get_mut(&mut rhs_arc))
            {
                lhs.merge(rhs);
            }
        } else {
            write += 1;
            if write != read {
                copies.swap(write, read);
            }
        }
    }
    copies.truncate(write + 1);
}

/// Returns `(fresh_copies, overwrite_copies)` waiting for submission,
/// coalescing contiguous same-buffer runs while keeping RAII `RingHold` guards
/// attached directly to each `CopyUp` so copy-queue fences gate reclamation.
pub(crate) fn take_split() -> (Vec<crate::host::CopyUp>, Vec<crate::host::CopyUp>) {
    if !HAS_COPIES.load(Ordering::Acquire) {
        return (Vec::new(), Vec::new());
    }
    let (copies, taken_bytes, has_overwrite) = {
        let mut q = copy_queue();
        let copies = std::mem::take(&mut q.copies);
        if !copies.is_empty() {
            q.waited_out = 0;
        }
        HAS_COPIES.store(false, Ordering::Release);
        HAS_FILLED_COPIES.store(false, Ordering::Release);
        let mut taken_bytes = 0u64;
        let mut has_overwrite = false;
        for p in &copies {
            taken_bytes += p.copy.len;
            has_overwrite |= p.overwrite;
        }
        q.bytes = q.bytes.saturating_sub(taken_bytes);
        (copies, taken_bytes, has_overwrite)
    };
    if taken_bytes != 0 {
        DRAINED.notify_all();
    }
    let (mut fresh, mut overwrites) = if !has_overwrite {
        let out = copies.into_iter().map(|p| p.copy).collect();
        (out, Vec::new())
    } else {
        let mut fresh = Vec::with_capacity(copies.len());
        let mut overwrites = Vec::new();
        for p in copies {
            if p.overwrite {
                overwrites.push(p.copy);
            } else {
                fresh.push(p.copy);
            }
        }
        (fresh, overwrites)
    };
    if piece_merge_enabled() {
        merge_copy_runs(&mut fresh);
        merge_copy_runs(&mut overwrites);
    }
    (fresh, overwrites)
}

/// The copies waiting for the submission about to start, plus whether any copy
/// is an in-place overwrite (`filled()`). Never touches `STATE`.
pub(crate) fn take_with_overwrite() -> (Vec<crate::host::CopyUp>, bool) {
    let (mut fresh, overwrites) = take_split();
    let has_overwrite = !overwrites.is_empty();
    fresh.extend(overwrites);
    (fresh, has_overwrite)
}

/// The title finished writing a vertex copy whose vertex buffer uses `len`
/// bytes at `system` (`crate::streamed::filled`): those bytes of its pieces
/// go up again.
pub(crate) fn filled(system: usize, len: usize) {
    if RANGE[1].load(Relaxed) == 0 || len == 0 {
        return;
    }
    let (a, b) = (system, system.saturating_add(len));
    if system_pages_empty(a, b) {
        add(FILLS_NO_PIECE, 1);
        return;
    }
    let (found, breaches) = {
        let mut g = state_write();
        let Some(s) = g.as_mut() else { return };
        s.take_filled(a, b)
    };
    for (pkind, pbind, palias, from, n_bytes, via_alias_system) in breaches {
        let n = DEDUP_WRITTEN_CANARY.fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                n,
                kind = ?pkind,
                bind = format_args!("{pbind:#x}"),
                alias_refs = palias,
                from = format_args!("{from:#x}"),
                bytes = n_bytes,
                via_alias_system,
                "pieces: CPU fill hit content-aliased piece (DEDUP_WRITTEN_CANARY)"
            );
        }
    }
    if found.is_empty() {
        add(FILLS_NO_PIECE, 1);
    } else {
        PIECES_GEN.fetch_add(1, Ordering::Release);
        PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
        PIECES_CONTENT_GEN.fetch_add(1, Ordering::Release);
    }
    for (address, id, from, n, at) in found {
        match go_up_result(address, id, from, n, Some(at), true) {
            Raised::NoMemory => {
                said_once(
                    &SAID_LATE,
                    "pieces: no upload memory; a vertex copy's bytes go up at a later frame (said once; counted)",
                );
                late([LateFill { address, id, at, len: n }]);
            }
            Raised::Queued | Raised::Unreadable => {
                add(FILLS, 1);
                add(FILL_BYTES, n as u64);
            }
            Raised::Gone | Raised::Overtaken => {}
        }
    }
}

/// Retries fills that found no upload memory using the bytes their system
/// copies hold now, until [`crate::heapfeed::FAILS_A_FLIP`] of them find
/// none again (or no room without waiting). Untried fills stay at the front
/// for the next call so one failing fill does not head-of-line block others;
/// only a fill overlapping one put off stays behind it to preserve order.
/// Never writes into a released piece or one marked `written` (GPU-owned).
/// A fill overtaken by a newer CPU fill retries on the next call.
pub(crate) fn fill_late() {
    if !ANY_LATE.load(Ordering::Acquire) || !ANY_LATE.swap(false, Ordering::AcqRel) {
        return;
    }
    let fills = state_write().as_mut().map(|s| std::mem::take(&mut s.late)).unwrap_or_default();
    if fills.is_empty() {
        return;
    }
    let (mut next, mut put_off) = (Vec::new(), Vec::new());
    let mut fails = 0usize;
    for fill in fills {
        if put_off.iter().any(|before: &LateFill| before.meets(&fill)) {
            put_off.push(fill);
            continue;
        }
        if fails == crate::heapfeed::FAILS_A_FLIP {
            next.push(fill);
            continue;
        }
        // Lock order: `STATE.read()` -> `COPY_QUEUE.lock()`.
        let found = {
            let g = state_read();
            g.as_ref().and_then(|s| {
                let p = s.pieces.get(&fill.address).filter(|p| p.id == fill.id && !p.written)?;
                let system = p.system.checked_add(fill.at as usize)?;
                let so_far = p.fills;
                let mut q = copy_queue();
                let room = !q.must_wait(fill.len as u64);
                if room {
                    q.bytes = q.bytes.saturating_add(fill.len as u64);
                }
                Some((system, so_far, room))
            })
        };
        let Some((system, so_far, room)) = found else { continue };
        let raised = if room {
            raise(fill.address, fill.id, system, fill.len, fill.at, Some(fill.at), true, Some(so_far))
        } else {
            Raised::NoMemory
        };
        match raised {
            Raised::Queued | Raised::Unreadable => {
                add(FILLS, 1);
                add(FILL_BYTES, fill.len as u64);
            }
            Raised::Gone => {}
            Raised::Overtaken => put_off.push(fill),
            Raised::NoMemory => {
                fails += 1;
                put_off.push(fill);
            }
        }
    }
    next.append(&mut put_off);
    if next.is_empty() {
        return;
    }
    // Keep retried/deferred fills ahead of any new ones that arrived meanwhile.
    let mut g = state_write();
    let late = &mut g.get_or_insert_with(State::default).late;
    for newer in late.drain(..) {
        if !next.contains(&newer) {
            next.push(newer);
        }
    }
    *late = next;
    ANY_LATE.store(true, Ordering::Release);
}

/// The streaming allocator takes the memory `[system, system + len)` back
/// (`crate::pager`): the pieces whose system copies meet it are released (or,
/// if a cross-chunk content alias survives outside `[system, system + len)`,
/// promoted cleanly so VRAM stays live and `p.system` stays valid with 0 UAF).
pub(crate) fn released(system: usize, len: usize) -> bool {
    if RANGE[1].load(Relaxed) == 0 {
        return false;
    }
    let (a, b) = (system, system.saturating_add(len.max(1)));
    if system_pages_empty(a, b) {
        return false;
    }
    {
        let g = state_read();
        let Some(s) = g.as_ref() else { return false };
        if !s.has_meeting(a, b) && !s.has_alias_meeting(a, b) {
            return false;
        }
    }
    let (any_touched, detached): (bool, Vec<(u64, u64, u64)>) = {
        let mut g = state_write();
        let Some(s) = g.as_mut() else { return false };
        let mut out = Vec::new();
        let mut touched = false;
        // Step 1: detach every cross-chunk content alias whose own backing chunk
        // meets `[a, b)` first, so any remaining content alias on a master is
        // guaranteed to live strictly outside `[a, b)`.
        let alias_objs = s.alias_objects_meeting(a, b);
        if !alias_objs.is_empty() {
            touched = true;
            for obj in alias_objs {
                if let Some(r) = s.detach_object(obj) {
                    add(RELEASED, 1);
                    out.push(r);
                }
            }
        }
        // Step 2: release masters meeting `[a, b)` or promote a surviving live
        // cross-chunk content alias to own the VRAM allocation & backing pointer.
        let meeting = s.meeting(a, b);
        if !meeting.is_empty() {
            touched = true;
            out.reserve(meeting.len());
            for address in meeting {
                if s.promote_content_alias(address) {
                    continue;
                }
                if let Some(r) = s.release(address) {
                    add(RELEASED, 1);
                    out.push(r);
                }
            }
        }
        (touched, out)
    };
    if !detached.is_empty() {
        finish_released(&detached);
    }
    any_touched
}

/// Records diagnostic attribution when a piece address is answered.
#[cfg(feature = "diagnostics")]
#[inline]
fn note_answered(address: u64, caller: &'static std::panic::Location<'static>) {
    ANSWERED.note(caller, 1);
    if let Some(s) = state_write().as_mut()
        && let Some(address) = s.at(address).map(|(a, _)| *a)
        && let Some(p) = s.pieces.get_mut(&address)
    {
        p.bound = true;
    }
}

/// Lock-free borrowed host copy for permanent `large` (256 MiB) piece buffers,
/// avoiding both `SHADOWS.read()` and `Arc<Shadow>` refcount contention.
/// Returns `None` outside the piece range or for rare removable `Own` buffers.
#[inline]
#[track_caller]
pub(crate) fn answer_static(address: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(address, 1) {
        return None;
    }
    let shadow = LARGE_SHADOWS.get(slot_of(address) as usize)?.get()?;
    #[cfg(feature = "diagnostics")]
    note_answered(address, std::panic::Location::caller());
    Some(shadow)
}

/// The host copy object of the buffer that holds `address`, a piece's
/// address (`crate::shadow` `found`, before anything else); None outside the
/// range or in a slot with no buffer.
#[track_caller]
pub(crate) fn answer(address: u64) -> Option<Arc<Shadow>> {
    if !holds(address, 1) {
        return None;
    }
    let slot = slot_of(address) as usize;
    let shadow = if let Some(s) = LARGE_SHADOWS.get(slot).and_then(|c| c.get()) {
        Some(Arc::clone(s))
    } else {
        SHADOWS.read().unwrap_or_else(|e| e.into_inner()).get(slot)?.clone()
    };
    #[cfg(feature = "diagnostics")]
    note_answered(address, std::panic::Location::caller());
    shadow
}

/// Diagnostics: an address of the arena reached the card with no piece
/// behind it (`crate::shadow` `found`): answered as any title memory, and
/// counted with its asker.
#[cfg(feature = "diagnostics")]
pub(crate) fn arena_asked(address: u64, at: &'static std::panic::Location<'static>) {
    ARENA_ASKERS.note(at, 1);
    let mut first = FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner());
    if first.len() < 8 && !first.contains(&(address >> 16)) {
        first.push(address >> 16);
    }
}

/// The system copy of piece address `address`: where the CPU finds the
/// bytes the piece was made from. None for an address with no live piece.
pub fn system(address: u64) -> Option<u64> {
    if !holds(address, 1) {
        return None;
    }
    let e = lookup_piece_cached(address)?;
    Some(e.system + (address - e.addr))
}

#[inline(always)]
fn system_va_from(at: u64, entry: Option<PieceTlsEntry>) -> u64 {
    entry.map_or(at, |e| e.system + (at - e.addr))
}

/// Pure, side-effect-free canonical backing system VA for `at` when `at` lies in
/// a live synthetic piece (`holds(at, 1)`), or `at` unchanged otherwise.
/// Does NOT call `pager::mark_page_cpu_read` or bump `READS` diagnostics.
#[inline]
pub(crate) fn system_va(at: u64) -> u64 {
    if !holds(at, 1) {
        return at;
    }
    system_va_from(at, lookup_piece_cached(at))
}

/// Who reads at an address it was given ([`readable`]).
#[derive(Clone, Copy)]
pub(crate) enum Reader {
    /// A fill of constants or of a list's scratch memory (`HostList::defer_fill`).
    Fill = 0,
    /// A table's constant view off 256 bytes inside a piece (`crate::draw`).
    Constants = 1,
    /// Rectangle expansion (`crate::draw`).
    Rects = 2,
    /// The ray-tracing input's vertex header (`crate::rt`).
    Header = 3,
    /// The packed indices of format 53 (`crate::bvh`).
    PackedIndices = 4,
    /// A `Map` of a resource object at a piece (`crate::resource`).
    Map = 5,
}

#[cfg(feature = "diagnostics")]
const READERS: [&str; 6] = ["fills", "constant views", "rectangles", "vertex headers", "packed indices", "maps"];

/// Identity of a live piece recorded for deferred rectangle vertex reads (`#6285`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct PieceRead {
    base: u64,
    id: u64,
}

impl PieceRead {
    /// Holds the `STATE` read lock from verifying piece identity and system bounds
    /// through the CPU vertex copy so concurrent `pieces::released()` (which takes
    /// `STATE.write()`) cannot free or reuse the backing pages mid-read.
    pub(crate) fn with_source<T>(self, from: usize, len: usize, copy: impl FnOnce() -> Option<T>) -> Option<T> {
        let g = STATE.read().unwrap_or_else(|e| e.into_inner());
        let p = g.as_ref()?.pieces.get(&self.base)?;
        if p.id != self.id || from.checked_sub(p.system)?.checked_add(len)? > p.used {
            return None;
        }
        let result = copy();
        drop(g);
        result
    }
}

/// Like [`readable`], also recording the piece identity in the same lookup (`#6285`).
pub(crate) fn readable_piece(at: u64, len: u64, reader: Reader) -> (u64, Option<PieceRead>) {
    if !holds(at, len) {
        return (at, None);
    }
    let Some(e) = lookup_piece_cached(at) else {
        add(READ_NO_PIECE, 1);
        return (at, None);
    };
    add(READS + reader as usize, 1);
    if e.written != 0 {
        add(READS_WRITTEN + reader as usize, 1);
    }
    let sys = e.system + (at - e.addr);
    crate::pager::mark_page_cpu_read(sys as usize, len.max(1) as usize);
    (sys, Some(PieceRead { base: e.addr, id: e.id }))
}

/// Where the layer reads `[at, at + len)` (an address it was given): a
/// piece's system copy for a piece's address (counted by reader, and apart
/// where a program was declared to write the piece: its bytes on the card
/// are not the system copy's), else `at`.
pub(crate) fn readable(at: u64, len: u64, reader: Reader) -> u64 {
    if !holds(at, len) {
        return at;
    }
    let Some(e) = lookup_piece_cached(at) else {
        add(READ_NO_PIECE, 1);
        return at;
    };
    add(READS + reader as usize, 1);
    if e.written != 0 {
        add(READS_WRITTEN + reader as usize, 1);
    }
    let sys = e.system + (at - e.addr);
    crate::pager::mark_page_cpu_read(sys as usize, len.max(1) as usize);
    sys
}

/// Result of a single-lookup quantised RT vertex header probe (`NS3-4.2`),
/// combining soft-decommitted bounds validation and live system-copy translation
/// so `rt::geometry_from_words_core` never performs two piece lookups per VB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeaderProbe {
    ValidDecommitted,
    OutOfBounds,
    ReadAt(u64),
}

/// Resolves an RT quantised vertex header `[at, at + len)` in a single `pieces` lookup.
#[inline]
pub(crate) fn resolve_header(at: u64, len: u64) -> HeaderProbe {
    if !holds(at, len) {
        return HeaderProbe::ReadAt(at);
    }
    let Some(e) = lookup_piece_cached(at) else {
        add(READ_NO_PIECE, 1);
        return HeaderProbe::ReadAt(at);
    };
    add(READS + Reader::Header as usize, 1);
    if e.decommitted != 0 {
        return if (at - e.addr).saturating_add(len) <= e.used {
            HeaderProbe::ValidDecommitted
        } else {
            HeaderProbe::OutOfBounds
        };
    }
    if e.written != 0 {
        add(READS_WRITTEN + Reader::Header as usize, 1);
    }
    let sys = e.system + (at - e.addr);
    crate::pager::mark_page_cpu_read(sys as usize, len.max(1) as usize);
    HeaderProbe::ReadAt(sys)
}

/// Resolves a packed index buffer address for `bvh::inspect_packed_indices`, returning
/// `(readable_addr, immutable_piece_key)` where `Some((piece_id, content_gen))` is
/// returned strictly for live, unwritten, non-decommitted `pieces` entries. Unlike
/// `PIECES_GEN`, `content_gen` is NOT bumped by unrelated piece alloc/release/write
/// traffic (`NS3-4.2`).
#[inline]
pub(crate) fn readable_packed_indices(at: u64, len: u64) -> (u64, Option<(u64, u64)>) {
    if !holds(at, len) {
        return (at, None);
    }
    let epoch = PIECES_INVALIDATE_GEN.load(Ordering::Acquire);
    let slot = ib_piece_tls_slot(at);
    let fast_hit = IB_PIECE_TLS.with(|cell| {
        // SAFETY: leaf TLS access, never re-entered.
        let e = unsafe { (&*cell.get())[slot] };
        (e.epoch == epoch && e.at == at).then_some(e.entry)
    });
    let e = match fast_hit {
        Some(e) => e,
        None => {
            let Some((e, cur_epoch)) = lookup_piece_cached_with_epoch(at) else {
                add(READ_NO_PIECE, 1);
                return (at, None);
            };
            if cur_epoch == epoch {
                IB_PIECE_TLS.with(|cell| {
                    // SAFETY: leaf TLS access, never re-entered.
                    unsafe {
                        (&mut *cell.get())[slot] = IbPieceTlsEntry { at, epoch, entry: e };
                    }
                });
            }
            e
        }
    };
    add(READS + Reader::PackedIndices as usize, 1);
    if e.written != 0 {
        add(READS_WRITTEN + Reader::PackedIndices as usize, 1);
    }
    let sys = e.system + (at - e.addr);
    crate::pager::mark_page_cpu_read(sys as usize, len.max(1) as usize);
    let cache_key = (e.written == 0 && e.decommitted == 0)
        .then(|| (e.id, PIECES_CONTENT_GEN.load(Ordering::Acquire)));
    (sys, cache_key)
}

/// [`readable`] for a piece no program was declared to write: None for
/// the address of one that was (its bytes on the card are not the system
/// copy's), or whose CPU backing pages were soft-decommitted after GPU upload.
pub(crate) fn readable_unwritten(at: u64, len: u64, reader: Reader) -> Option<u64> {
    if !holds(at, len) {
        return Some(at);
    }
    let Some(e) = lookup_piece_cached(at) else {
        add(READ_NO_PIECE, 1);
        return Some(at);
    };
    if e.written != 0 || e.decommitted != 0 {
        return None;
    }
    add(READS + reader as usize, 1);
    Some(e.system + (at - e.addr))
}

/// Outcome of reading an unwritten CPU-accessible range (ordinary memory or an
/// unwritten `pieces` system copy, guarded under `STATE` against concurrent release).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnwrittenRead {
    Ok,
    Owned,
    Unreadable,
}

/// Fast pre-check that `[at, at + len)` is readable either from ordinary memory
/// (not GPU-owned) or from an unwritten `pieces` system copy.
pub(crate) fn check_unwritten_range(at: u64, len: u64) -> UnwrittenRead {
    if len == 0 {
        return UnwrittenRead::Ok;
    }
    if !holds(at, len) {
        return if crate::regions::owned(at as usize, len as usize) {
            UnwrittenRead::Owned
        } else {
            UnwrittenRead::Ok
        };
    }
    let Some(e) = lookup_piece_cached(at) else {
        return UnwrittenRead::Unreadable;
    };
    if e.written != 0 || e.decommitted != 0 {
        return UnwrittenRead::Owned;
    }
    if (at - e.addr).saturating_add(len) > e.used {
        return UnwrittenRead::Unreadable;
    }
    UnwrittenRead::Ok
}

/// Reads `[at + from, at + from + dst.len())` into `dst`, transparently resolving
/// unwritten `pieces` addresses to their CPU system copy while holding `STATE` so
/// the system copy cannot be unmapped concurrently.
pub(crate) fn read_unwritten_into(at: u64, from: u64, dst: &mut [u8]) -> UnwrittenRead {
    if dst.is_empty() {
        return UnwrittenRead::Ok;
    }
    let len = dst.len() as u64;
    let addr = at.wrapping_add(from);
    if !holds(at, from.saturating_add(len)) {
        if crate::regions::owned(addr as usize, dst.len()) {
            return UnwrittenRead::Owned;
        }
        return if crate::host::read_into(addr as *const u8, dst) {
            UnwrittenRead::Ok
        } else {
            UnwrittenRead::Unreadable
        };
    }
    let g = state_read();
    let epoch = PIECES_GEN.load(Ordering::Acquire);
    let e = match tls_get_piece(at, epoch) {
        Some(hit) => hit,
        None => {
            let Some((a, p)) = g.as_ref().and_then(|s| s.at(at)) else {
                return UnwrittenRead::Unreadable;
            };
            let entry = PieceTlsEntry {
                addr: *a,
                end: *a + p.len.max(UNIT),
                used: p.used as u64,
                system: p.system as u64,
                id: p.id,
                written: u8::from(p.written),
                decommitted: u8::from(p.decommitted),
            };
            tls_put_piece(entry, epoch);
            entry
        }
    };
    if e.written != 0 || e.decommitted != 0 {
        return UnwrittenRead::Owned;
    }
    let rel = (at - e.addr).saturating_add(from);
    if rel.saturating_add(len) > e.used {
        return UnwrittenRead::Unreadable;
    }
    let src = e.system.wrapping_add(rel);
    if crate::host::read_into(src as *const u8, dst) {
        UnwrittenRead::Ok
    } else {
        UnwrittenRead::Unreadable
    }
}

/// Shaders were declared to write `[address, address + len)`, piece
/// addresses (`Shadow::gpu_writes`): the piece is the GPU's from now on.
/// Counted by asker, kind and bind.
#[track_caller]
pub(crate) fn gpu_written(address: u64, len: u64) {
    let mut g = state_write();
    let Some(s) = g.as_mut() else { return };
    let Some(a) = s.at(address).map(|(a, _)| *a) else {
        add(WRITES_NO_PIECE, 1);
        return;
    };
    let (pid, pgen, pkind, pbind, pused, pqsig, palias) = {
        let Some(p) = s.pieces.get_mut(&a) else { return };
        if !p.written {
            p.written = true;
            PIECES_GEN.fetch_add(1, Ordering::Release);
            PIECES_INVALIDATE_GEN.fetch_add(1, Ordering::Release);
        }
        let prev_q = p.quick_sig;
        p.quick_sig = 0;
        p.content_hash = None;
        (p.id, p.pager_block_gen, p.kind, p.bind, p.used, prev_q, p.alias_refs)
    };
    s.unregister_master(pgen, a, pid);
    if pqsig != 0 {
        s.unregister_content_master(pused, pqsig, a, pid);
    }
    if palias > 0 {
        let n = DEDUP_WRITTEN_CANARY.fetch_add(1, Relaxed) + 1;
        if n == 1 || n.is_power_of_two() {
            tracing::warn!(
                n,
                kind = ?pkind,
                bind = format_args!("{pbind:#x}"),
                alias_refs = palias,
                "pieces: shader write declared into aliased master piece (DEDUP_WRITTEN_CANARY)"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        WRITERS.note(std::panic::Location::caller(), 1);
        add(WRITES + pkind as usize, 1);
        add(WRITE_BYTES, len);
        drop(g);
        let mut binds = WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner());
        *binds.entry(pbind).or_default() += 1;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = (len, pkind, pbind);
}

/// A write the layer would make itself at a piece's address.
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    /// The ray-tracing post-build size (`crate::rt`).
    PostBuild = 0,
    /// A list's write of a value (`crate::list` `defer_write_on`).
    ListWrite = 1,
    /// A title copy made in memory, to or from a piece (`crate::host`
    /// `copy_mapped`).
    TitleCopy = 2,
}

const REFUSALS: [&str; 3] = ["post-build sizes", "list writes", "title copies in memory"];

/// A write at a piece's address is refused: counted, the first of each
/// kind said.
pub(crate) fn refused(what: Refused, at: u64, len: u64) {
    add(REFUSED_WRITES + what as usize, 1);
    static SAID: [std::sync::Once; 3] = [const { std::sync::Once::new() }; 3];
    SAID[what as usize].call_once(|| {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "pieces: a write of the layer's own at a piece's address is refused ({}; said once per kind, counted)",
            REFUSALS[what as usize]
        )
    });
}

/// A write of ours into title memory the layer makes for the card's work.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(crate) enum Ours {
    /// A list's bottom-of-pipe write (`crate::queue`).
    BottomOfPipe = 0,
    /// A title copy carried out in memory (`crate::host` `copy_mapped`).
    TitleCopy = 1,
}

/// Diagnostics: a write of ours into `[at, at + len)` that meets a live
/// piece's system copy is counted (none expected: the piece does not see
/// it).
#[cfg(feature = "diagnostics")]
pub(crate) fn ours(at: usize, len: usize, kind: Ours) {
    if RANGE[1].load(Relaxed) == 0 || !crate::pager::in_arena(at, len.max(1)) {
        return;
    }
    let end = at.saturating_add(len.max(1));
    if system_pages_empty(at, end) {
        return;
    }
    let meets = state_read().as_ref().is_some_and(|s| s.has_meeting(at, end));
    if meets {
        add(OURS + kind as usize, 1);
    }
}

/// The compute graph's source object `object` (`gbuf_uav_alias_slot_create_q`,
/// replaced by the front end) asks for `size` bytes over its buffer: its
/// piece's address, the memory the title's new buffer is made at. None
/// (counted) for a source with no piece; a size past the piece's end is
/// counted and the piece's address given.
pub fn alias_source(object: usize, size: u64) -> Option<u64> {
    if RANGE[1].load(Relaxed) == 0 {
        return None;
    }
    let g = state_read();
    let s = g.as_ref()?;
    let Some((address, piece)) = s.alias(object) else {
        add(ALIAS_NO_PIECE, 1);
        return None;
    };
    if size > piece.len {
        add(ALIAS_PAST_END, 1);
    }
    Some(address)
}

/// Diagnostics: the ray-tracing input reads the 32 bytes before the vertex
/// buffer at `vb` from `header` (`crate::rt`): counted when `vb` is a
/// piece's and the header lies outside that piece (the format's header is
/// shorter than the input reads).
#[cfg(feature = "diagnostics")]
pub(crate) fn header(header: u64, vb: u64) {
    if !holds(vb, 1) {
        return;
    }
    let g = state_read();
    let Some(s) = g.as_ref() else { return };
    let same = match (s.at(header), s.at(vb)) {
        (Some((a, _)), Some((b, _))) => a == b,
        _ => false,
    };
    if !same {
        add(HEADER_OUTSIDE, 1);
    }
}

// ---- counts (diagnostics) ----

mod at {
    pub(super) const MADE: usize = 0; // by kind, 3
    pub(super) const MADE_BYTES: usize = 3;
    #[cfg(feature = "diagnostics")]
    pub(super) const MADE_US: usize = 4;
    #[cfg(feature = "diagnostics")]
    pub(super) const OVER_LIVE: usize = 5;
    pub(super) const REFUSED: usize = 6;
    pub(super) const NO_SLOT: usize = 7;
    pub(super) const NO_BUFFER: usize = 8;
    pub(super) const LARGE_MADE: usize = 9;
    pub(super) const OWN_MADE: usize = 10;
    pub(super) const RELEASED: usize = 11;
    pub(super) const SETTLED: usize = 12;
    pub(super) const FILLS: usize = 13;
    pub(super) const FILL_BYTES: usize = 14;
    pub(super) const FILLS_NO_PIECE: usize = 15;
    #[cfg(feature = "diagnostics")]
    pub(super) const FILLED_BOUND: usize = 16;
    pub(super) const NO_UPLOAD: usize = 17;
    pub(super) const UNREADABLE: usize = 18;
    pub(super) const WAITS: usize = 19;
    pub(super) const WAIT_TIMEOUTS: usize = 20;
    pub(super) const READS: usize = 21; // by reader, 6
    pub(super) const READS_WRITTEN: usize = 27; // by reader, 6
    pub(super) const READ_NO_PIECE: usize = 33;
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITES: usize = 34; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const WRITE_BYTES: usize = 37;
    pub(super) const WRITES_NO_PIECE: usize = 38;
    pub(super) const REFUSED_WRITES: usize = 39; // by kind, 3
    #[cfg(feature = "diagnostics")]
    pub(super) const OURS: usize = 42; // by kind, 2
    pub(super) const ALIAS_NO_PIECE: usize = 44;
    pub(super) const ALIAS_PAST_END: usize = 45;
    #[cfg(feature = "diagnostics")]
    pub(super) const HEADER_OUTSIDE: usize = 46;
    #[cfg(feature = "diagnostics")]
    pub(super) const VERTEX_CONSTANT: usize = 47;
    pub(super) const UPLOADED: usize = 48;
    pub(super) const UPLOADED_BYTES: usize = 49;
    pub(super) const REMADE: usize = 50;
    #[cfg(feature = "diagnostics")]
    pub(super) const OVER_BYTES: usize = 51;
    pub(super) const ENDED: usize = 52;
    pub(super) const ENDED_NO_PIECE: usize = 53;
    pub(super) const COPY_WAITS: usize = 54;
    pub(super) const RECTS_GONE: usize = 55;
    pub(super) const COUNTS: usize = 56;
}
use at::*;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The copy queue was told to wait for tile mappings of the pieces'
/// buffers before a submission's copies (`Host::copies_behind_tiles`).
pub(crate) fn copies_waited() {
    add(COPY_WAITS, 1);
}

/// The rectangle expansion found a piece's system copy gone at submission
/// (`crate::draw`): its vertices were zeroed.
pub(crate) fn rects_gone() {
    add(RECTS_GONE, 1);
}

/// The copies a submission sent up (`Host::pieces_send`).
pub(crate) fn sent(copies: &[crate::host::CopyUp]) {
    add(UPLOADED, copies.len() as u64);
    add(UPLOADED_BYTES, copies.iter().map(|c| c.len).sum());
}

/// Counts by where in our code they were asked: the place (a `&'static
/// Location` as an address, 0 while free) and its count. No lock.
#[cfg(feature = "diagnostics")]
struct Askers([(AtomicUsize, AtomicU64); 32]);

#[cfg(feature = "diagnostics")]
impl Askers {
    const fn new() -> Askers {
        Askers([const { (AtomicUsize::new(0), AtomicU64::new(0)) }; 32])
    }

    fn note(&self, at: &'static std::panic::Location<'static>, n: u64) {
        let key = std::ptr::from_ref(at) as usize;
        for slot in &self.0 {
            let held = slot.0.load(Relaxed);
            let ours = held == key
                || (held == 0 && slot.0.compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|now| now == key, |_| true));
            if ours {
                slot.1.fetch_add(n, Relaxed);
                return;
            }
        }
    }

    /// The counts since the last take, largest first, as "where n".
    fn take(&self, frames: f64) -> (f64, String) {
        let mut v: Vec<(String, u64)> = self
            .0
            .iter()
            .filter_map(|slot| {
                let (key, n) = (slot.0.load(Relaxed), slot.1.swap(0, Relaxed));
                // SAFETY: a key is the address of the `&'static Location` it was stored from.
                (key != 0 && n > 0).then(|| (unsafe { &*(key as *const std::panic::Location<'static>) }.to_string(), n))
            })
            .collect();
        v.sort_by(|x, y| y.1.cmp(&x.1));
        let all = v.iter().map(|a| a.1).sum::<u64>() as f64 / frames;
        let named = v.iter().take(8).map(|(at, n)| format!("{at} {:.1}", *n as f64 / frames)).collect::<Vec<_>>().join(", ");
        (all, named)
    }
}

#[cfg(feature = "diagnostics")]
static ANSWERED: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static ARENA_ASKERS: Askers = Askers::new();
#[cfg(feature = "diagnostics")]
static WRITERS: Askers = Askers::new();
/// The first 64 KiB blocks of the arena asked for with no piece since the
/// last line.
#[cfg(feature = "diagnostics")]
static FIRST_ARENA: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces made by bind bit, since the last line.
#[cfg(feature = "diagnostics")]
static BIND_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Shader writes declared by the piece's bind, since the last line.
#[cfg(feature = "diagnostics")]
static WRITE_BINDS: Mutex<BTreeMap<u16, u64>> = Mutex::new(BTreeMap::new());
/// The classes of the pieces of kind "other" seen, each named once.
#[cfg(feature = "diagnostics")]
static OTHER_CLASSES: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Diagnostics, since the start: buffer objects made over bytes of a live
/// piece, by whether the bytes are the first object's exactly or only meet
/// them, and by whether the first object's header is still as it was made.
#[cfg(feature = "diagnostics")]
static OVER: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// The first of them, named.
#[cfg(feature = "diagnostics")]
static OVER_NAMED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Diagnostics: buffer object `object` is made over bytes of the live
/// piece `old` at `address`: counted by what the two are, the first 24
/// named with the title's chain at the second making. A live piece's
/// object was not ended by the title (`ended`); whether it is still there
/// is read from its header: its memory (+0x18) the piece's system copy
/// and, unless it is a constant buffer (whose +0x38 is a view record), its
/// +0x38 the piece's address. A header that changed is a placed object
/// whose chunk was used again with no end.
#[cfg(feature = "diagnostics")]
#[allow(clippy::too_many_arguments)]
fn made_over(address: u64, old: &Piece, made: u64, object: usize, vtable: usize, system: usize, len: usize, bind: u16) {
    let word = |at: usize| {
        let mut held = [0u8; 8];
        crate::host::read_title((old.object + at) as *const u8, &mut held).then(|| u64::from_le_bytes(held))
    };
    let as_made = word(0x18) == Some(old.system as u64) && (old.bind & 4 != 0 || word(0x38) == Some(address));
    let same_bytes = old.system == system && old.used == len;
    let case = usize::from(!same_bytes) * 2 + usize::from(!as_made);
    OVER[case].fetch_add(1, Relaxed);
    static NAMED: AtomicU64 = AtomicU64::new(0);
    if NAMED.fetch_add(1, Relaxed) < 24 {
        OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner()).push(format!(
            "first: object {:#x} {:?} bind {:#x} memory {:#x}+{:#x} made {} makings ago, its header {}; second: \
             object {object:#x} {:?} bind {bind:#x} memory {system:#x}+{len:#x}; by {}",
            old.object,
            old.kind,
            old.bind,
            old.system,
            old.used,
            made.saturating_sub(old.id),
            if as_made { "as it was made" } else { "changed" },
            kind_of(vtable),
            crate::writers::chain_text(&crate::writers::title_chain()),
        ));
    }
}

/// Diagnostics: a piece made with bind `bind`: counted by bit; one with a
/// vertex or index bit and the constant-buffer bit (its +0x38 a record,
/// which the rewritten loads would bind as an address) is named once; a
/// class of kind "other" is named once.
#[cfg(feature = "diagnostics")]
fn made_bind(bind: u16, kind: Kind, vtable: usize) {
    for (bit, n) in BIND_BITS.iter().enumerate() {
        if bind >> bit & 1 != 0 {
            n.fetch_add(1, Relaxed);
        }
    }
    if bind & 3 != 0 && bind & 4 != 0 {
        add(VERTEX_CONSTANT, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                bind = format_args!("{bind:#x}"),
                vtable = format_args!("{vtable:#x}"),
                "pieces: a buffer with a vertex or index bind and the constant-buffer bit has a piece; its +0x38 is a \
                 view record, which the root view loads take for an address (said once; counted)"
            )
        });
    }
    if kind == Kind::Other {
        let mut seen = OTHER_CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&vtable) {
            seen.push(vtable);
            tracing::debug!(
                vtable = format_args!("{vtable:#x}"),
                bind = format_args!("{bind:#x}"),
                "pieces: a piece of a buffer object of another class than placed buffers and vertex buffers (said once \
                 per class)"
            );
        }
    }
}

/// The frame lines (diagnostics), with the range open.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if RANGE[1].load(Relaxed) == 0 {
        return;
    }
    let c: [u64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let mb = |i: usize| c[i] as f64 / 1e6 / frames;
    let waiting = copy_queue().bytes;
    let (live, live_bytes, large, own, resting) = state_read().as_ref().map_or((0, 0, 0, 0, 0), |s| {
        (
            s.pieces.len(),
            s.pieces.values().map(|p| p.len).sum::<u64>(),
            s.buffers.values().filter(|b| b.free.is_some()).count(),
            s.buffers.values().filter(|b| b.free.is_none()).count(),
            s.resting.len() + s.resting_lists.len(),
        )
    });
    tracing::debug!(
        "  pieces per frame: made {:.2} placed, {:.2} vertex copies, {:.2} other ({:.2} MB, {:.2} ms on the making \
         threads); vertex copies' fills {:.2} ({:.3} MB), fills with no piece {:.2}; copies sent up {:.2} ({:.2} MB); \
         released by the allocator {:.2}, at their object's end {:.2} (ends of objects in the arena with no piece \
         {:.2}), at their object's making again {:.2}; spaces free again once the submissions started at their \
         release finished {:.2}; buffer objects made over bytes a live piece has {:.2} ({:.3} MB of such bytes); large \
         buffers made {:.3}, own buffers made {:.3}; now \
         {live} pieces ({} MB), {large} large buffers, {own} own buffers, {resting} spaces waiting, {:.1} MB up \
         waiting; refused (served from title memory) {}: no slot {}, no buffer {}; upload memory refused {}, reads \
         not all there {}, waits for upload memory {:.2} ({:.2} gave up after 1 s)",
        per(MADE),
        per(MADE + 1),
        per(MADE + 2),
        mb(MADE_BYTES),
        c[MADE_US] as f64 / 1e3 / frames,
        per(FILLS),
        mb(FILL_BYTES),
        per(FILLS_NO_PIECE),
        per(UPLOADED),
        mb(UPLOADED_BYTES),
        per(RELEASED),
        per(ENDED),
        per(ENDED_NO_PIECE),
        per(REMADE),
        per(SETTLED),
        per(OVER_LIVE),
        mb(OVER_BYTES),
        per(LARGE_MADE),
        per(OWN_MADE),
        live_bytes >> 20,
        waiting as f64 / 1e6,
        c[REFUSED],
        c[NO_SLOT],
        c[NO_BUFFER],
        c[NO_UPLOAD],
        c[UNREADABLE],
        per(WAITS),
        per(WAIT_TIMEOUTS),
    );
    let n = crate::sparse::counts(crate::sparse::Class::Geometry);
    let mib = |b: u64| b as f64 / (1 << 20) as f64;
    // What the live pieces would hold with memory in steps of each size:
    // the steps any piece lies on (the pieces are in address order).
    const STEPS: [u64; 4] = [64 << 10, 256 << 10, 1 << 20, 4 << 20];
    let on_steps: [u64; 4] = state_read().as_ref().map_or([0; 4], |s| {
        let mut held = [0u64; 4];
        let mut next = [0u64; 4];
        for (&address, p) in &s.pieces {
            for (i, step) in STEPS.iter().enumerate() {
                let first = (address / step).max(next[i]);
                let end = (address + p.len).div_ceil(*step);
                if end > first {
                    held[i] += (end - first) * step;
                    next[i] = end;
                }
            }
        }
        held
    });
    tracing::debug!(
        "  pieces, the large buffers as reserved buffers with memory where pieces lie (tiled resources tier {}; from \
         tier 2): {} alive ({:.0} MB reserved, {:.1} MB with memory in {} chunks mapped); per frame: chunks mapped \
         {:.2}, unmapped {:.2}, the copy queue told to wait for mappings {:.2}; since the start: pieces refused for \
         want of a chunk's memory {} (expected 0), large buffers made whole instead {}; the live pieces lie on {:.0} \
         MB in steps of 64 KiB, {:.0} of 256 KiB, {:.0} of 1 MiB, {:.0} of 4 MiB (own buffers with them)",
        n.tier,
        n.buffers,
        mib(n.reserved),
        mib(n.held),
        n.mapped,
        n.maps as f64 / frames,
        n.unmaps as f64 / frames,
        per(COPY_WAITS),
        n.refused,
        n.whole,
        mib(on_steps[0]),
        mib(on_steps[1]),
        mib(on_steps[2]),
        mib(on_steps[3]),
    );
    let (answered, answerers) = ANSWERED.take(frames);
    let (arena, arena_askers) = ARENA_ASKERS.take(frames);
    let first: Vec<u64> = std::mem::take(&mut *FIRST_ARENA.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, lookups answered from pieces {answered:.0} ({answerers}; a bind kept by a draw's memo or \
         a staged view asks once); arena addresses with no piece \
         answered as title memory {arena:.1} ({arena_askers}; the first blocks: {})",
        first.iter().map(|b| format!("{:#x}", b << 16)).collect::<Vec<_>>().join(", "),
    );
    let (writes, writers) = WRITERS.take(frames);
    let binds: BTreeMap<u16, u64> = std::mem::take(&mut *WRITE_BINDS.lock().unwrap_or_else(|e| e.into_inner()));
    tracing::debug!(
        "  pieces per frame, shader writes declared into pieces {writes:.2} ({writers}; {:.2} MB), by kind {}, by bind \
         {}; into the range with no piece {:.2}",
        mb(WRITE_BYTES),
        KINDS.iter().enumerate().map(|(i, k)| format!("{k} {:.2}", per(WRITES + i))).collect::<Vec<_>>().join(", "),
        binds.iter().map(|(b, n)| format!("{b:#x} {:.2}", *n as f64 / frames)).collect::<Vec<_>>().join(", "),
        per(WRITES_NO_PIECE),
    );
    tracing::debug!(
        "  pieces per frame, the layer's reads at a piece's address, from its system copy: {}; of pieces a program was \
         declared to write (the card's bytes differ): {}; at an address of the range with no piece {:.2}; rectangles \
         whose system copy was gone at submission (not drawn) {:.2}; writes of ours refused (expected 0): {}; \
         writes of ours into a live piece's system copy (expected 0): bottom-of-pipe \
         {:.2}, title copies {:.2}",
        READERS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(READS + i))).collect::<Vec<_>>().join(", "),
        READERS
            .iter()
            .enumerate()
            .map(|(i, r)| format!("{r} {:.2}", per(READS_WRITTEN + i)))
            .collect::<Vec<_>>()
            .join(", "),
        per(READ_NO_PIECE),
        per(RECTS_GONE),
        REFUSALS.iter().enumerate().map(|(i, r)| format!("{r} {:.2}", per(REFUSED_WRITES + i))).collect::<Vec<_>>().join(", "),
        per(OURS),
        per(OURS + 1),
    );
    let bits: Vec<String> = BIND_BITS
        .iter()
        .enumerate()
        .filter_map(|(bit, n)| {
            let n = n.swap(0, Relaxed);
            (n > 0).then(|| format!("{:#x} {:.2}", 1u32 << bit, n as f64 / frames))
        })
        .collect();
    tracing::debug!(
        "  pieces per frame, the title's premises: pieces made by bind bit {}; with a vertex or index bit and the \
         constant-buffer bit {:.2} (expected 0); vertex copies filled again after a lookup answered from them {:.2} (expected 0); \
         ray-tracing vertex headers outside the vertex buffer's piece {:.2}; compute graph sources with no piece \
         {:.2}, asking past their piece's end {:.2}",
        if bits.is_empty() { "none".to_owned() } else { bits.join(", ") },
        per(VERTEX_CONSTANT),
        per(FILLED_BOUND),
        per(HEADER_OUTSIDE),
        per(ALIAS_NO_PIECE),
        per(ALIAS_PAST_END),
    );
    tracing::debug!(
        "mem_singletruth: pieces_dedup_hits={} pieces_dedup_bytes={} pager_decommit_pages={} pager_decommit_mib={}",
        DEDUP_HITS.load(Relaxed),
        DEDUP_BYTES.load(Relaxed),
        crate::pager::decommit_stage0_stats().0,
        crate::pager::decommit_stage0_stats().1,
    );
    let over: Vec<u64> = OVER.iter().map(|n| n.load(Relaxed)).collect();
    if over.iter().any(|&n| n > 0) {
        tracing::debug!(
            "  pieces, buffer objects made over bytes of a live piece since the start: over the same bytes, the first \
             object's header as it was made {}, changed {}; over other bytes that meet them, as it was made {}, \
             changed {}",
            over[0],
            over[1],
            over[2],
            over[3],
        );
        for line in std::mem::take(&mut *OVER_NAMED.lock().unwrap_or_else(|e| e.into_inner())).iter() {
            tracing::debug!("  pieces, a buffer object made over bytes of a live piece: {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_chunk_scales_by_vram_and_honors_override() {
        assert_eq!(parse_chunk_bytes(None, 8 << 30, false), 1 << 20);
        assert_eq!(parse_chunk_bytes(None, 12 << 30, false), 4 << 20);
        assert_eq!(parse_chunk_bytes(None, 12 << 30, true), 1 << 20);
        assert_eq!(parse_chunk_bytes(None, 0, false), 4 << 20);
        assert_eq!(parse_chunk_bytes(Some("1"), 12 << 30, false), 1 << 20);
        assert_eq!(parse_chunk_bytes(Some("2"), 8 << 30, false), 2 << 20);
        assert_eq!(parse_chunk_bytes(Some("4"), 8 << 30, true), 4 << 20);
        assert_eq!(parse_chunk_bytes(Some("8"), 12 << 30, false), 8 << 20);
        assert_eq!(parse_chunk_bytes(Some("3"), 8 << 30, false), 1 << 20);
        assert!(!decide_held_fit(None, false));
        assert!(decide_held_fit(None, true));
        assert!(!decide_held_fit(Some("0"), true));
        assert!(decide_held_fit(Some("1"), false));
    }

    #[test]
    fn held_fit_tries_low_ends_and_take_at_preserves_free_runs_invariants() {
        let mut free = FreeRuns {
            by_offset: BTreeMap::new(),
            by_size: std::collections::BTreeSet::new(),
        };
        give(&mut free, 0, 4);
        give(&mut free, 10, 20);
        give(&mut free, 40, 2);
        let tries = fit_tries(&free, 3, 8);
        assert_eq!(tries, vec![(0, 0), (10, 10)]);
        take_at(&mut free, 10, 27, 3);
        assert_eq!(free.by_offset.get(&10), Some(&17));
        take_at(&mut free, 10, 12, 3);
        assert_eq!(free.by_offset.get(&10), Some(&2));
        assert_eq!(free.by_offset.get(&15), Some(&12));
        give(&mut free, 12, 3);
        give(&mut free, 27, 3);
        assert_eq!(free.by_offset.get(&10), Some(&20));
        assert_eq!(take_units(&mut free, 5), Some(10));
    }

    #[test]
    fn system_entry_meeting_and_has_meeting_across_single_multi_and_overlapping_pages() {
        let mut st = State::default();
        // Page 0x10: two disjoint pieces (A, B) plus piece C overlapping A.
        let p10 = 0x10 * REACH;
        let a_sys = p10 + 0x1000;
        let a_used = 0x2000;
        let b_sys = p10 + 0x8000;
        let b_used = 0x1000;
        let c_sys = p10 + 0x2000;
        let c_used = 0x3000;
        // Multi-page piece D spanning pages 0x11, 0x12, 0x13.
        let p11 = 0x11 * REACH;
        let d_sys = p11 + 0x8000;
        let d_used = 2 * REACH; // [0x11_8000, 0x13_8000)
        // Zero-length piece E on page 0x15 (clamped to used.max(1) == 1 byte).
        let p15 = 0x15 * REACH;
        let e_sys = p15 + 0x0400;

        st.index_system(0x1000, a_sys, a_used);
        st.index_system(0x2000, b_sys, b_used);
        st.index_system(0x3000, c_sys, c_used);
        st.index_system(0x4000, d_sys, d_used);
        st.index_system(0x5000, e_sys, 0);

        assert_eq!(st.by_system.get(&0x10).map(Vec::len), Some(3));
        assert_eq!(st.by_system.get(&0x11).map(Vec::len), Some(1));
        assert_eq!(st.by_system.get(&0x12).map(Vec::len), Some(1));
        assert_eq!(st.by_system.get(&0x13).map(Vec::len), Some(1));
        assert_eq!(st.by_system.get(&0x15).map(Vec::len), Some(1));

        // Single-page queries (first == last): no sort/dedup needed, exact inline matches.
        assert!(st.has_meeting(a_sys, a_sys + 0x1000));
        assert_eq!(st.meeting(a_sys, a_sys + 0x1000), vec![0x1000]);

        let mut ac = st.meeting(p10 + 0x2000, p10 + 0x3000);
        ac.sort_unstable();
        assert_eq!(ac, vec![0x1000, 0x3000]);
        assert!(st.has_meeting(p10 + 0x2000, p10 + 0x3000));

        assert_eq!(st.meeting(b_sys, b_sys + b_used), vec![0x2000]);
        assert!(st.has_meeting(b_sys, b_sys + b_used));

        // Non-overlapping gap inside occupied page 0x10.
        assert!(!st.has_meeting(p10 + 0x5000, p10 + 0x8000));
        assert!(st.meeting(p10 + 0x5000, p10 + 0x8000).is_empty());
        assert!(!st.has_meeting(p10, a_sys));
        assert!(!st.has_meeting(b_sys + b_used, p10 + REACH));

        // Multi-page queries: deduplicated across buckets.
        assert!(st.has_meeting(p11, p11 + 3 * REACH));
        assert_eq!(st.meeting(p11, p11 + 3 * REACH), vec![0x4000]);
        assert_eq!(st.meeting(0x12 * REACH, 0x12 * REACH + 0x1000), vec![0x4000]);
        assert!(!st.has_meeting(p11, d_sys));
        assert!(!st.has_meeting(d_sys + d_used, 0x14 * REACH));

        // Cross-page query spanning page 0x10 (B) and page 0x11 (D).
        assert!(st.has_meeting(b_sys, p11 + REACH));
        assert_eq!(st.meeting(b_sys, p11 + REACH), vec![0x2000, 0x4000]);

        // Zero-length piece E meets [e_sys, e_sys + 1) only.
        assert!(st.has_meeting(e_sys, e_sys + 1));
        assert_eq!(st.meeting(e_sys, e_sys + 1), vec![0x5000]);
        assert!(!st.has_meeting(e_sys + 1, e_sys + 0x100));

        // Empty/inverted range and unoccupied page.
        assert!(!st.has_meeting(a_sys, a_sys));
        assert!(st.meeting(a_sys, a_sys).is_empty());
        assert!(!st.has_meeting(0x20 * REACH, 0x21 * REACH));
        assert!(st.meeting(0x20 * REACH, 0x21 * REACH).is_empty());

        // Partial removal on page 0x10 keeps bucket alive for remaining pieces.
        st.unindex_system(0x1000, a_sys, a_used);
        assert_eq!(st.by_system.get(&0x10).map(Vec::len), Some(2));
        assert!(!st.has_meeting(a_sys, a_sys + 0x1000));
        assert_eq!(st.meeting(p10 + 0x2000, p10 + 0x3000), vec![0x3000]);

        // Removing remaining pieces on page 0x10 removes the bucket completely.
        st.unindex_system(0x2000, b_sys, b_used);
        st.unindex_system(0x3000, c_sys, c_used);
        assert!(!st.by_system.contains_key(&0x10));
        assert!(!st.has_meeting(p10, p10 + REACH));

        // Removing multi-page piece D clears all three page buckets.
        st.unindex_system(0x4000, d_sys, d_used);
        assert!(!st.by_system.contains_key(&0x11));
        assert!(!st.by_system.contains_key(&0x12));
        assert!(!st.by_system.contains_key(&0x13));
        assert!(!st.has_meeting(p11, p11 + 3 * REACH));

        // Removing E leaves `by_system` completely empty.
        st.unindex_system(0x5000, e_sys, 0);
        assert!(st.by_system.is_empty());
    }

    #[test]
    fn system_pages_bitmap_tracks_occupancy_across_word_boundaries() {
        let base = 0x2_0000_0000usize;
        let pages = 200usize;
        let len = pages * REACH;
        let words = pages.div_ceil(64);
        let bits: Box<[AtomicU64]> = (0..words).map(|_| AtomicU64::new(0)).collect();
        let base_part = base / REACH;
        let page_addr = |p: usize| base + p * REACH;

        // Initially empty across the entire arena, conservative `false` outside bounds.
        assert!(bitmap_empty(base, len, &bits, base, base + len));
        assert!(!bitmap_empty(base, len, &bits, base - REACH, base + REACH));
        assert!(!bitmap_empty(base, len, &bits, base, base + len + REACH));
        assert!(bitmap_empty(base, len, &bits, base, base));

        // Set bits across multiple u64 word boundaries (0, 63, 64, 127, 199).
        for p in [0usize, 63, 64, 127, 199] {
            bitmap_set(base, len, &bits, base_part + p);
        }
        assert!(!bitmap_empty(base, len, &bits, page_addr(0), page_addr(1)));
        assert!(bitmap_empty(base, len, &bits, page_addr(1), page_addr(63)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(63), page_addr(64)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(64), page_addr(65)));
        assert!(bitmap_empty(base, len, &bits, page_addr(65), page_addr(127)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(10), page_addr(120)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(127), page_addr(128)));
        assert!(bitmap_empty(base, len, &bits, page_addr(128), page_addr(199)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(199), page_addr(200)));

        // Clearing bits 63 and 64 makes [1..127) empty across the word 0/1 boundary.
        bitmap_clear(base, len, &bits, base_part + 63);
        bitmap_clear(base, len, &bits, base_part + 64);
        assert!(bitmap_empty(base, len, &bits, page_addr(1), page_addr(127)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(0), page_addr(127)));
        assert!(!bitmap_empty(base, len, &bits, page_addr(1), page_addr(128)));

        for p in [0usize, 127, 199] {
            bitmap_clear(base, len, &bits, base_part + p);
        }
        assert!(bitmap_empty(base, len, &bits, base, base + len));
    }

    fn insert_test_piece(s: &mut State, address: u64, system: usize, used: usize) {
        s.pieces.insert(
            address,
            Piece {
                id: address,
                ready: AtomicBool::new(true),
                slot: 0,
                offset: address,
                len: (used as u64).max(1).next_multiple_of(UNIT),
                system,
                used,
                object: address as usize,
                bind: 0,
                kind: Kind::Other,
                written: false,
                fills: 0,
                decommitted: false,
                owner_alive: true,
                alias_refs: 0,
                pager_block_gen: 0,
                quick_sig: 0,
                content_hash: None,
                uploader: None,
                span: None,
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        s.index_system(address, system, used);
        s.by_object.insert(address as usize, address);
    }

    #[test]
    fn pending_piece_can_be_retired_but_not_aliased() {
        let mut s = State::default();
        insert_test_piece(&mut s, UNIT, REACH, 32);
        s.pieces.get(&UNIT).unwrap().ready.store(false, Ordering::Release);
        assert!(s.alias(UNIT as usize).is_none());
        assert_eq!(s.by_object.get(&(UNIT as usize)), Some(&UNIT));
        s.pieces.get(&UNIT).unwrap().queued(Some(0));
        assert!(s.alias(UNIT as usize).is_none());
        s.pieces.get(&UNIT).unwrap().queued(None);
        assert_eq!(s.alias(UNIT as usize).unwrap().0, UNIT);
        s.pieces.get(&UNIT).unwrap().queued(Some(16));
        assert_eq!(s.alias(UNIT as usize).unwrap().0, UNIT);
    }

    #[test]
    fn failed_initial_upload_retires_only_the_piece_that_failed() {
        let mut s = State::default();
        insert_test_piece(&mut s, UNIT, REACH - 1, 2);
        let p = s.pieces.get(&UNIT).unwrap();
        p.ready.store(false, Ordering::Release);
        p.queued(Some(0));
        assert!(s.alias(UNIT as usize).is_none());
        let started = crate::host::submissions().0;
        let table = RwLock::new(Some(s));
        assert_eq!(initial_address(&table, UNIT, UNIT, false), None);
        {
            let mut g = table.write().unwrap();
            let s = g.as_mut().unwrap();
            assert!(s.pieces.is_empty() && s.by_object.is_empty() && s.by_system.is_empty());
            assert_eq!(s.resting.len() + s.resting_lists.len(), 1);
            let rest = if let Some((until, rest)) = s.resting.front() {
                assert!(*until >= started);
                rest
            } else {
                &s.resting_lists.front().unwrap().1
            };
            assert!(matches!(rest, Rest::Units(0, 1, 1, None)));
            insert_test_piece(s, UNIT, REACH, 32);
            s.pieces.get_mut(&UNIT).unwrap().id = UNIT + 1;
        }
        // An older completion must not release a replacement at the same address.
        assert_eq!(initial_address(&table, UNIT, UNIT, false), None);
        assert_eq!(initial_address(&table, UNIT, UNIT + 1, true), Some(UNIT));
        let g = table.read().unwrap();
        let s = g.as_ref().unwrap();
        assert!(s.current(UNIT, UNIT + 1).is_some());
        assert_eq!(s.by_object.get(&(UNIT as usize)), Some(&UNIT));
        assert_eq!(s.meeting(REACH, REACH + 32), [UNIT]);
        assert_eq!(s.resting.len(), 1);
    }

    #[test]
    fn release_waits_for_live_list_then_promotes_with_fresh_fence() {
        let mut s = State::default();
        insert_test_piece(&mut s, UNIT, REACH, 16);
        let live = crate::host::test_live_list_begin();
        assert!(s.release(UNIT).is_some());
        // Held in `resting_lists` while any command list recorded before release is still live.
        assert_eq!(s.resting_lists.len(), 1);
        assert!(s.resting.is_empty());
        let _ = s.settle();
        assert_eq!(s.resting_lists.len(), 1);
        assert!(s.resting.is_empty());
        // Once the live list ends, `settle` promotes the entry into `resting` with a fresh fence.
        crate::host::test_live_list_end(live);
        let _ = s.settle();
        assert!(s.resting_lists.is_empty());
        assert_eq!(s.resting_lists_bytes, 0);
        // With no active GPU submissions in unit tests (`finished == started == 0`), the promoted
        // entry immediately satisfies `fence <= finished` and settles cleanly.
        assert!(s.resting.is_empty());
    }

    #[test]
    fn settle_evicts_abandoned_live_list_when_resting_lists_exceeds_budget() {
        let mut s = State::default();
        // Create an abandoned live-list pin older than `STALE_LIVE_LIST_MIN_FRAMES` (240)
        // and `STALE_LIVE_LIST_MIN_SECS` (6 s).
        crate::frame::ensure_min_for_test(500);
        let stale_live = crate::host::test_live_list_begin_aged(300, 10);
        // Insert a 140 MiB piece (> STALE_LIVE_LIST_MIN_HELD_BYTES = 128 MiB) and release it.
        let big_len = 140u64 << 20;
        insert_test_piece(&mut s, UNIT, REACH, 64);
        s.pieces.get_mut(&UNIT).unwrap().len = big_len;
        assert!(s.release(UNIT).is_some());
        assert_eq!(s.resting_lists.len(), 1);
        assert_eq!(s.resting_lists_bytes, big_len);

        // `settle()` must feed `resting_lists_bytes` into `evict_stale_live_lists`,
        // evicting `stale_live` and draining `resting_lists` immediately.
        let _ = s.settle();
        assert!(s.resting_lists.is_empty());
        assert_eq!(s.resting_lists_bytes, 0);
        assert!(crate::host::live_lists_cleared_since(stale_live));
        crate::host::test_live_list_end(stale_live);
    }

    fn insert_placed_master(
        s: &mut State,
        address: u64,
        id: u64,
        object: usize,
        system: usize,
        used: usize,
        bind: u16,
        kind: Kind,
        pager_block_gen: u64,
    ) {
        s.pieces.insert(
            address,
            Piece {
                id,
                ready: AtomicBool::new(true),
                slot: 0,
                offset: address,
                len: (used as u64).max(1).next_multiple_of(UNIT),
                system,
                used,
                object,
                bind,
                kind,
                written: false,
                fills: 0,
                decommitted: false,
                owner_alive: true,
                alias_refs: 0,
                pager_block_gen,
                quick_sig: 0,
                content_hash: None,
                uploader: None,
                span: None,
                #[cfg(feature = "diagnostics")]
                bound: false,
            },
        );
        s.index_system(address, system, used);
        s.by_object.insert(object, address);
        if is_interval_dedup_eligible(kind, bind, used) {
            s.register_master(address, id, pager_block_gen, system, used);
        }
    }

    #[test]
    fn interval_dedup_exact_subrange_multiple_views_and_epoch_invalidation() {
        let mut s = State::default();
        let origin = 0x10_0000usize;
        insert_placed_master(&mut s, 0x1000, 1, 0xA001, origin, 0x4000, 0x1 | 0x8, Kind::Placed, 7);

        // Exact match aliases directly with 0 offset.
        assert_eq!(s.try_alias_from_master(0xA002, 0x1 | 0x8, 7, origin, 0x4000), Some(0x1000));
        // Strict sub-range aliases with exact relative offset.
        assert_eq!(s.try_alias_from_master(0xA003, 0x1 | 0x8, 7, origin + 0x500, 0x1000), Some(0x1500));
        // Multiple overlapping views share the same master piece.
        assert_eq!(s.try_alias_from_master(0xA004, 0x1 | 0x8, 7, origin + 0x1000, 0x2000), Some(0x2000));
        assert_eq!(s.pieces.get(&0x1000).unwrap().alias_refs, 3);
        // Range extending past master does not alias.
        assert_eq!(s.try_alias_from_master(0xA005, 0x1 | 0x8, 7, origin + 0x3000, 0x2000), None);
        // Epoch bump invalidates stale spans cleanly.
        assert_eq!(s.try_alias_from_master(0xA006, 0x1 | 0x8, 8, origin, 0x1000), None);
        assert_eq!(s.pieces.get(&0x1000).unwrap().alias_refs, 3);
    }

    #[test]
    fn interval_dedup_allows_readonly_cbv_and_excludes_gpu_writable_and_vertex_copy() {
        assert!(is_interval_dedup_eligible(Kind::Placed, 0x1, 256)); // VB
        assert!(is_interval_dedup_eligible(Kind::Placed, 0x2, 256)); // IB
        assert!(is_interval_dedup_eligible(Kind::Placed, 0x4, 256)); // read-only CBV
        assert!(is_interval_dedup_eligible(Kind::Placed, 0x1 | 0x8, 256)); // VB | SRV
        assert!(!is_interval_dedup_eligible(Kind::Placed, 0x80, 256)); // UAV
        assert!(!is_interval_dedup_eligible(Kind::Placed, 0x104, 256)); // CBV | COPY_DST
        assert!(!is_interval_dedup_eligible(Kind::Placed, 0x108, 256)); // SRV | COPY_DST
        assert!(!is_interval_dedup_eligible(Kind::Placed, 0x100, 256)); // COPY_DST
        assert!(!is_interval_dedup_eligible(Kind::VertexCopy, 0x1, 256)); // mutable filled()
        assert!(is_interval_dedup_eligible(Kind::Other, 0x1, 256)); // immutable Other
        assert!(is_interval_dedup_eligible(Kind::Other, 0x4, 256)); // read-only CBV Other
        assert!(!is_interval_dedup_eligible(Kind::Other, 0x80, 256)); // UAV
        assert!(!is_interval_dedup_eligible(Kind::Other, 0x104, 256)); // CBV | COPY_DST
        assert!(!is_interval_dedup_eligible(Kind::Other, 0x108, 256)); // SRV | COPY_DST
        assert!(!is_interval_dedup_eligible(Kind::Placed, 0x1, 0));

        // Read-only `bind=0x4` CBVs dedup on exact and 256-byte-aligned sub-ranges,
        // and reject misaligned (`delta % 256 != 0`) CBV sub-range aliases.
        let mut sc = State::default();
        insert_placed_master(&mut sc, 0x1000, 1, 0xB101, 0x20_0000, 0x1000, 0x4, Kind::Placed, 5);
        assert_eq!(sc.try_alias_from_master(0xB102, 0x4, 5, 0x20_0000, 0x200), Some(0x1000));
        assert_eq!(sc.try_alias_from_master(0xB103, 0x4, 5, 0x20_0100, 0x200), Some(0x1100));
        assert_eq!(sc.try_alias_attempt(0xB104, 0x4, 5, 0x20_0080, 0x100), AliasAttempt::Miss(Some(DedupMiss::Partial)));
        assert_eq!(sc.pieces.get(&0x1000).unwrap().alias_refs, 2);

        // Alias view must never be returned by `alias_source` (`State::alias`).
        let mut s = State::default();
        insert_placed_master(&mut s, 0x2000, 10, 0xB001, 0x20_0000, 0x1000, 0x1, Kind::Placed, 9);
        assert_eq!(s.try_alias_from_master(0xB002, 0x1, 9, 0x20_0100, 0x400), Some(0x2100));
        assert!(s.alias(0xB002).is_none());
        // `filled()` invalidates overlapping master so mutable bytes never alias.
        s.invalidate_masters_overlapping(0x20_0200, 0x20_0300);
        assert_eq!(s.try_alias_from_master(0xB003, 0x1, 9, 0x20_0000, 0x400), None);
    }

    #[test]
    fn interval_dedup_refcount_release_ordering_and_unmade_safety() {
        let mut s = State::default();
        insert_placed_master(&mut s, 0x3000, 20, 0xC001, 0x30_0000, 0x2000, 0x1, Kind::Placed, 11);
        assert_eq!(s.try_alias_from_master(0xC002, 0x1, 11, 0x30_0000, 0x2000), Some(0x3000)); // delta == 0
        assert_eq!(s.try_alias_from_master(0xC003, 0x1, 11, 0x30_0400, 0x800), Some(0x3400));

        // Ending the master owner while 2 aliases live keeps the piece resident.
        assert!(s.detach_object(0xC001).is_none());
        assert!(s.pieces.contains_key(&0x3000));
        assert!(!s.pieces.get(&0x3000).unwrap().owner_alive);
        assert_eq!(s.pieces.get(&0x3000).unwrap().alias_refs, 2);

        // unmake_by_address on alias keeps remaining alias & master alive.
        assert!(s.unmake_by_address(0x3400).is_none());
        assert!(s.pieces.contains_key(&0x3000));
        assert_eq!(s.pieces.get(&0x3000).unwrap().alias_refs, 1);

        // Detaching the final alias releases the master piece cleanly.
        let released = s.detach_object(0xC002);
        assert_eq!(released.map(|(a, _, id)| (a, id)), Some((0x3000, 20)));
        assert!(s.pieces.is_empty());
        assert!(s.by_alias_object.is_empty());
        assert!(s.aliases_by_master.is_empty());
        assert!(s.masters_by_gen.is_empty());
    }

    #[test]
    fn interval_dedup_other_subrange_pending_master_and_miss_classification() {
        let mut s = State::default();
        let origin = 0x40_0000usize;
        insert_placed_master(&mut s, 0x4000, 30, 0xD001, origin, 0x4000, 0x1 | 0x8, Kind::Other, 12);
        // Subrange match against immutable `Kind::Other` master succeeds.
        assert_eq!(s.try_alias_attempt(0xD002, 0x1 | 0x8, 12, origin + 0x200, 0x1000), AliasAttempt::Hit(0x4200));
        // Reverse-order superrange (new buffer contains master) classifies as `Reverse`.
        assert_eq!(
            s.try_alias_attempt(0xD003, 0x1 | 0x8, 12, origin - 0x200, 0x5000),
            AliasAttempt::Miss(Some(DedupMiss::Reverse))
        );
        // Partial overlap classifies as `Partial`.
        assert_eq!(
            s.try_alias_attempt(0xD004, 0x1 | 0x8, 12, origin + 0x3000, 0x2000),
            AliasAttempt::Miss(Some(DedupMiss::Partial))
        );
        // Pre-registered pending-upload master (`ready == false`) matches as `Pending`
        // for both exact and subrange lookups, then aliases once `ready` flips `true`.
        let pbase = 0x50_0000usize;
        insert_placed_master(&mut s, 0x8000, 31, 0xD010, pbase, 0x2000, 0x2, Kind::Placed, 13);
        s.pieces.get(&0x8000).unwrap().ready.store(false, Ordering::Release);
        assert!(matches!(
            s.try_alias_attempt(0xD011, 0x2, 13, pbase + 0x100, 0x400),
            AliasAttempt::Pending { master_address: 0x8000, master_id: 31, .. }
        ));
        assert_eq!(s.pieces.get(&0x8000).unwrap().alias_refs, 0);
        // `alias_source` remains strictly owner-only (never returns alias views).
        assert!(s.alias(0xD002).is_none());
        assert_eq!(s.alias(0xD001).map(|(a, _)| a), Some(0x4000));
        // Once upload finishes, the pending master aliases directly.
        s.pieces.get(&0x8000).unwrap().ready.store(true, Ordering::Release);
        assert_eq!(s.try_alias_attempt(0xD011, 0x2, 13, pbase + 0x100, 0x400), AliasAttempt::Hit(0x8100));
        assert_eq!(s.pieces.get(&0x8000).unwrap().alias_refs, 1);
    }

    #[test]
    fn gpu_only_decommit_bind_policy_and_rollback_on_zero_enqueue() {
        assert!(is_gpu_only_decommit_bind(1)); // pure VB without bit-8
        assert!(is_gpu_only_decommit_bind(2)); // pure IB
        assert!(is_gpu_only_decommit_bind(3)); // VB | IB without bit-8
        assert!(!is_gpu_only_decommit_bind(0)); // unknown plain buffer
        assert!(!is_gpu_only_decommit_bind(4)); // CBV
        assert!(!is_gpu_only_decommit_bind(8)); // SRV
        assert!(!is_gpu_only_decommit_bind(9)); // VB | SRV (CPU-read!)
        assert!(!is_gpu_only_decommit_bind(10)); // IB | SRV
        assert!(!is_gpu_only_decommit_bind(0x80)); // UAV
        assert!(!is_gpu_only_decommit_bind(0x104)); // CBV | COPY_DST
        assert!(!is_gpu_only_decommit_bind(0x108)); // SRV | COPY_DST

        let page = 0x80_0000usize;
        let len = crate::pager::PAGE;

        // `bind=9` (VB|SRV) must stay excluded by default.
        let mut s9 = State::default();
        insert_placed_master(&mut s9, 0x10000, 40, 0xE001, page, len, 9, Kind::Placed, 20);
        let t9 = RwLock::new(Some(s9));
        let mut called = false;
        assert_eq!(
            apply_gpu_only_decommit_with(&t9, page, len, 0, |_, _| {
                called = true;
                len as u64
            }),
            0
        );
        assert!(!called);
        assert!(!t9.read().unwrap().as_ref().unwrap().pieces.get(&0x10000).unwrap().decommitted);

        // `bind=2` (IB) is eligible; if `enqueue_soft_decommit` returns 0, `decommitted` MUST stay false!
        let mut s2 = State::default();
        insert_placed_master(&mut s2, 0x20000, 41, 0xE002, page, len, 2, Kind::Placed, 21);
        let t2 = RwLock::new(Some(s2));
        assert_eq!(apply_gpu_only_decommit_with(&t2, page, len, 0, |_, _| 0), 0);
        assert!(
            !t2.read().unwrap().as_ref().unwrap().pieces.get(&0x20000).unwrap().decommitted,
            "p.decommitted must not stay true when enqueue returns 0"
        );
        // When `enqueue` returns > 0, `decommitted` flips true.
        assert_eq!(apply_gpu_only_decommit_with(&t2, page, len, 0, |_, n| n as u64), len as u64);
        assert!(t2.read().unwrap().as_ref().unwrap().pieces.get(&0x20000).unwrap().decommitted);
    }

    #[test]
    fn gpu_only_decommit_multi_piece_full_and_mixed_texture_page_safety() {
        let page = 0x90_0000usize;
        let len = crate::pager::PAGE;

        // 1) Four 16 KiB pure-GPU pieces packed into one 64 KiB page succeed together.
        let mut s_full = State::default();
        for i in 0..4usize {
            insert_placed_master(
                &mut s_full,
                0x30000 + (i as u64) * 0x4000,
                50 + i as u64,
                0xF000 + i,
                page + i * 0x4000,
                0x4000,
                if i % 2 == 0 { 1 } else { 2 },
                Kind::Placed,
                30,
            );
        }
        let t_full = RwLock::new(Some(s_full));
        let mut seen = Vec::new();
        let q = apply_gpu_only_decommit_with(&t_full, page, len, 0, |a, n| {
            seen.push((a, n));
            n as u64
        });
        assert_eq!(q, len as u64);
        assert_eq!(seen, vec![(page, len)]);
        for i in 0..4usize {
            assert!(
                t_full
                    .read()
                    .unwrap()
                    .as_ref()
                    .unwrap()
                    .pieces
                    .get(&(0x30000 + (i as u64) * 0x4000))
                    .unwrap()
                    .decommitted
            );
        }

        // 2) Partial page (only 32 KiB VB + 32 KiB unknown metadata) MUST be rejected.
        let mut s_part = State::default();
        insert_placed_master(&mut s_part, 0x40000, 60, 0xF100, page, 0x8000, 1, Kind::Placed, 31);
        let t_part = RwLock::new(Some(s_part));
        assert_eq!(apply_gpu_only_decommit_with(&t_part, page, len, 0, |_, n| n as u64), 0);
        assert!(!t_part.read().unwrap().as_ref().unwrap().pieces.get(&0x40000).unwrap().decommitted);

        // 3) Same 32 KiB VB where the OTHER 32 KiB is ALREADY soft-decommitted texture
        //    (`already_soft_mask = 0xFF00`) reclaims ONLY `[page, page + 32 KiB)`.
        let mut mixed_seen = Vec::new();
        let qm = apply_gpu_only_decommit_with(&t_part, page, len, 0xFF00, |a, n| {
            mixed_seen.push((a, n));
            n as u64
        });
        assert_eq!(qm, 0x8000);
        assert_eq!(mixed_seen, vec![(page, 0x8000)]);
        assert!(t_part.read().unwrap().as_ref().unwrap().pieces.get(&0x40000).unwrap().decommitted);

        // 4) Even if the upper 32 KiB is already soft-decommitted, a single `bind=9`
        //    piece on the page MUST still block reclamation completely.
        let mut s_mix_bad = State::default();
        insert_placed_master(&mut s_mix_bad, 0x50000, 70, 0xF200, page, 0x4000, 1, Kind::Placed, 32);
        insert_placed_master(&mut s_mix_bad, 0x54000, 71, 0xF201, page + 0x4000, 0x4000, 9, Kind::Placed, 32);
        let t_mix_bad = RwLock::new(Some(s_mix_bad));
        assert_eq!(apply_gpu_only_decommit_with(&t_mix_bad, page, len, 0xFF00, |_, n| n as u64), 0);
        assert!(!t_mix_bad.read().unwrap().as_ref().unwrap().pieces.get(&0x50000).unwrap().decommitted);

        // 5) Partial 4 KiB tail (`0x5000` = 20 KiB, with upper 32 KiB decommitted and
        //    `[20K, 32K)` uncovered) MUST be rejected.
        let mut s_gap = State::default();
        insert_placed_master(&mut s_gap, 0x60000, 80, 0xF300, page, 0x5000, 1, Kind::Placed, 33);
        let t_gap = RwLock::new(Some(s_gap));
        assert_eq!(apply_gpu_only_decommit_with(&t_gap, page, len, 0xFF00, |_, n| n as u64), 0);
        assert!(!t_gap.read().unwrap().as_ref().unwrap().pieces.get(&0x60000).unwrap().decommitted);
    }

    #[test]
    fn vram_dedup_kill_switch_and_writable_or_gen_mismatch_rejection() {
        let base = 0x50_0000usize;
        let mut s = State::default();
        insert_placed_master(&mut s, 0x88000, 100, 0xC100, base, 0x8000, 0x1 | 0x8, Kind::Placed, 42);
        // Overlapping non-writable sub-range hits cleanly with exact offset (0 CPU MEM_DECOMMIT).
        assert_eq!(s.try_alias_from_master(0xC101, 0x9, 42, base + 0x400, 0x2000), Some(0x88400));
        assert_eq!(s.pieces.get(&0x88000).unwrap().alias_refs, 1);
        // Mismatched gen is detected by diagnostic probe and rejected by alias lookup.
        assert!(s.has_live_gen_mismatch(43, base + 0x400, 0x2000));
        assert_eq!(s.try_alias_from_master(0xC102, 0x9, 43, base + 0x400, 0x2000), None);
        // Marking piece written rejects further aliasing and drops mismatch signal.
        s.pieces.get_mut(&0x88000).unwrap().written = true;
        s.unregister_master(42, 0x88000, 100);
        assert!(!s.has_live_gen_mismatch(43, base + 0x400, 0x2000));
        assert_eq!(s.try_alias_from_master(0xC103, 0x9, 42, base + 0x400, 0x2000), None);
        // `bind=9` is NEVER eligible for CPU pager MEM_DECOMMIT.
        assert!(!is_gpu_only_decommit_bind(9));
    }

    #[test]
    fn content_dedup_eligibility_blake3_verification_and_cross_chunk_promotion() {
        // Strict read-only eligibility: excludes `Placed && bind=0x8` (shader UAV target),
        // `VertexCopy`, writable binds, and tiny `<32 B` headers; allows `Placed` `bind=0x9/0x4/1/2/3`
        // and `Other` `bind=0x8/0x9/0x4/1/2/3`.
        assert!(is_content_dedup_eligible(Kind::Placed, 0x9, 4096));
        assert!(is_content_dedup_eligible(Kind::Placed, 0x4, 64));
        assert!(is_content_dedup_eligible(Kind::Placed, 0x1, 256));
        assert!(!is_content_dedup_eligible(Kind::Placed, 0x8, 4096));
        assert!(is_content_dedup_eligible(Kind::Other, 0x8, 4096));
        assert!(is_content_dedup_eligible(Kind::Other, 0x9, 4096));
        assert!(!is_content_dedup_eligible(Kind::VertexCopy, 0x9, 4096));
        assert!(!is_content_dedup_eligible(Kind::Placed, 0x80, 4096));
        assert!(!is_content_dedup_eligible(Kind::Other, 0x108, 4096));
        assert!(!is_content_dedup_eligible(Kind::Placed, 0x9, 16));

        // Real in-memory buffers: two disjoint identical 4 KiB buffers + one differing only
        // in an interior byte outside the 4×64 B windows (same `quick_sig`, different BLAKE3).
        let mut buf_a = vec![0x5Au8; 4096];
        for (i, b) in buf_a.iter_mut().enumerate() {
            *b = ((i * 31) ^ (i >> 3)) as u8;
        }
        let buf_b = buf_a.clone();
        let mut buf_c = buf_a.clone();
        buf_c[1024] ^= 0x01; // interior byte outside [0..64), [1365..1429), [2730..2794), [4032..4096)

        let qa = quick_content_sig(buf_a.as_ptr() as usize, buf_a.len()).expect("quick sig a");
        let qb = quick_content_sig(buf_b.as_ptr() as usize, buf_b.len()).expect("quick sig b");
        let qc = quick_content_sig(buf_c.as_ptr() as usize, buf_c.len()).expect("quick sig c");
        assert_eq!(qa.sig, qb.sig);
        assert_eq!(qa.sig, qc.sig, "interior flip must collide quick_sig to exercise Stage-B BLAKE3");
        assert!(qa.full_hash.is_none());

        // Flipping inside the 1/3 or 2/3 windows must differentiate `quick_sig` immediately.
        let mut buf_w1 = buf_a.clone();
        buf_w1[buf_a.len() / 3 + 7] ^= 0x80;
        let qw1 = quick_content_sig(buf_w1.as_ptr() as usize, buf_w1.len()).expect("quick sig w1");
        assert_ne!(qa.sig, qw1.sig);
        let mut buf_w2 = buf_a.clone();
        buf_w2[(buf_a.len() / 3) * 2 + 7] ^= 0x80;
        let qw2 = quick_content_sig(buf_w2.as_ptr() as usize, buf_w2.len()).expect("quick sig w2");
        assert_ne!(qa.sig, qw2.sig);

        let ha = blake3_system(buf_a.as_ptr() as usize, buf_a.len()).expect("blake3 a");
        let hb = blake3_system(buf_b.as_ptr() as usize, buf_b.len()).expect("blake3 b");
        let hc = blake3_system(buf_c.as_ptr() as usize, buf_c.len()).expect("blake3 c");
        assert_eq!(ha, hb);
        assert_ne!(ha, hc, "BLAKE3 must reject interior-byte collision");

        // Small <= 256 B buffers compute full BLAKE3 immediately in Stage A.
        let small = vec![0xA5u8; 256];
        let qs = quick_content_sig(small.as_ptr() as usize, small.len()).expect("quick small");
        assert_eq!(qs.full_hash, blake3_system(small.as_ptr() as usize, small.len()));

        // Cross-chunk dedup & live owner promotion when original master's chunk ends/releases.
        let sys_a = buf_a.as_ptr() as usize;
        let sys_b = buf_b.as_ptr() as usize;
        let sys_c = buf_c.as_ptr() as usize;
        let mut s = State::default();
        insert_placed_master(&mut s, 0x90000, 200, 0xE100, sys_a, buf_a.len(), 0x9, Kind::Placed, 50);
        {
            let p = s.pieces.get_mut(&0x90000).unwrap();
            p.quick_sig = qa.sig;
            p.content_hash = Some(ha);
        }
        s.register_content_master(0x90000, 200, buf_a.len(), qa.sig);

        // Interior-byte mismatch (buf_c) MUST miss despite identical quick_sig.
        assert_eq!(
            s.try_content_alias_with_hash(0xE102, 0x9, Kind::Placed, 52, sys_c, buf_c.len(), qc.sig, hc),
            AliasAttempt::Miss(None)
        );
        // Exact-content disjoint buffer (buf_b) MUST hit and return master VRAM address.
        assert_eq!(
            s.try_content_alias_with_hash(0xE101, 0x9, Kind::Placed, 51, sys_b, buf_b.len(), qb.sig, hb),
            AliasAttempt::Hit(0x90000)
        );
        assert_eq!(s.pieces.get(&0x90000).unwrap().alias_refs, 1);
        assert!(s.has_alias_meeting(sys_b, sys_b + buf_b.len()));

        // Ending original owner (0xE100) promotes content alias (0xE101, sys_b) to live owner!
        assert!(s.detach_object(0xE100).is_none());
        let promoted = s.pieces.get(&0x90000).expect("master VRAM stays live");
        assert!(promoted.owner_alive);
        assert_eq!(promoted.object, 0xE101);
        assert_eq!(promoted.system, sys_b);
        assert_eq!(promoted.pager_block_gen, 51);
        assert_eq!(promoted.alias_refs, 0);
        assert!(!s.has_meeting(sys_a, sys_a + buf_a.len()));
        assert!(s.has_meeting(sys_b, sys_b + buf_b.len()));
        assert!(!s.has_alias_meeting(sys_b, sys_b + buf_b.len()));

        // Detaching the promoted sole owner now releases the VRAM piece cleanly with zero leak.
        assert_eq!(s.detach_object(0xE101).map(|(a, _, id)| (a, id)), Some((0x90000, 200)));
        assert!(s.pieces.is_empty());
        assert!(s.content_by_quick.is_empty());
        assert!(s.alias_by_system.is_empty());
    }

    #[test]
    fn detached_owner_with_surviving_interval_alias_unregisters_content_master() {
        let buf = vec![0x3Cu8; 4096];
        let sys = buf.as_ptr() as usize;
        let q = quick_content_sig(sys, buf.len()).expect("quick sig");
        let h = blake3_system(sys, buf.len()).expect("blake3");

        let mut s = State::default();
        insert_placed_master(&mut s, 0xA0000, 300, 0xF100, sys, buf.len(), 0x9, Kind::Placed, 60);
        {
            let p = s.pieces.get_mut(&0xA0000).unwrap();
            p.quick_sig = q.sig;
            p.content_hash = Some(h);
        }
        s.register_content_master(0xA0000, 300, buf.len(), q.sig);
        // Attach a sub-range interval alias (not a content alias).
        assert_eq!(s.try_alias_from_master(0xF101, 0x9, 60, sys + 0x200, 0x800), Some(0xA0200));
        assert_eq!(s.collect_content_candidates(buf.len(), q.sig).len(), 1);

        // Detaching the owner keeps VRAM alive for interval alias 0xF101, but MUST
        // immediately remove the detached master from `content_by_quick` so no
        // future content probe can hash/alias onto a detached owner's `p.system`.
        assert!(s.detach_object(0xF100).is_none());
        let p = s.pieces.get(&0xA0000).expect("master stays alive for interval alias");
        assert!(!p.owner_alive);
        assert_eq!(p.quick_sig, 0);
        assert!(s.content_by_quick.is_empty());
        assert!(s.collect_content_candidates(buf.len(), q.sig).is_empty());
        assert_eq!(
            s.try_content_alias_with_hash(0xF102, 0x9, Kind::Placed, 61, sys, buf.len(), q.sig, h),
            AliasAttempt::Miss(None)
        );

        // Releasing the last interval alias frees the master cleanly.
        assert_eq!(s.detach_object(0xF101).map(|(a, _, id)| (a, id)), Some((0xA0000, 300)));
        assert!(s.pieces.is_empty());
    }

    #[test]
    fn take_filled_unregisters_masters_and_flags_content_alias_breaches() {
        let buf_a = vec![0x5Au8; 4096];
        let buf_b = vec![0x5Au8; 4096];
        let sys_a = buf_a.as_ptr() as usize;
        let sys_b = buf_b.as_ptr() as usize;
        let qa = quick_content_sig(sys_a, buf_a.len()).expect("quick a");
        let ha = blake3_system(sys_a, buf_a.len()).expect("blake3 a");
        let qb = quick_content_sig(sys_b, buf_b.len()).expect("quick b");
        let hb = blake3_system(sys_b, buf_b.len()).expect("blake3 b");

        // Case 1: fill hits a content alias's own backing range `[sys_b, sys_b + len)`.
        let mut s = State::default();
        insert_placed_master(&mut s, 0xB0000, 400, 0x1100, sys_a, buf_a.len(), 0x9, Kind::Placed, 70);
        {
            let p = s.pieces.get_mut(&0xB0000).unwrap();
            p.quick_sig = qa.sig;
            p.content_hash = Some(ha);
        }
        s.register_content_master(0xB0000, 400, buf_a.len(), qa.sig);
        assert_eq!(
            s.try_content_alias_with_hash(0x1101, 0x9, Kind::Placed, 71, sys_b, buf_b.len(), qb.sig, hb),
            AliasAttempt::Hit(0xB0000)
        );
        assert!(s.has_alias_meeting(sys_b, sys_b + buf_b.len()));
        let (found_b, breaches_b) = s.take_filled(sys_b, sys_b + 64);
        assert!(found_b.is_empty());
        assert_eq!(breaches_b.len(), 1);
        assert!(breaches_b[0].5, "expected via_alias_system=true");
        assert_eq!(s.pieces.get(&0xB0000).unwrap().quick_sig, 0);
        assert!(s.content_by_quick.is_empty());

        // Case 2: fill hits a master that still has a live content alias.
        {
            let p = s.pieces.get_mut(&0xB0000).unwrap();
            p.quick_sig = qa.sig;
            p.content_hash = Some(ha);
        }
        s.register_content_master(0xB0000, 400, buf_a.len(), qa.sig);
        let (found_a, breaches_a) = s.take_filled(sys_a, sys_a + 128);
        assert_eq!(found_a.len(), 1);
        assert_eq!(breaches_a.len(), 1);
        assert!(!breaches_a[0].5, "expected via_alias_system=false");
        let p = s.pieces.get(&0xB0000).unwrap();
        assert_eq!(p.pager_block_gen, 0);
        assert_eq!(p.quick_sig, 0);
        assert!(s.content_by_quick.is_empty());
        assert!(s.masters_by_gen.is_empty());

        // Case 3: fill hits a master with only a same-buffer interval alias -> no breach.
        let mut s2 = State::default();
        insert_placed_master(&mut s2, 0xC0000, 401, 0x1200, sys_a, buf_a.len(), 0x9, Kind::Placed, 80);
        assert_eq!(s2.try_alias_from_master(0x1201, 0x9, 80, sys_a + 256, 512), Some(0xC0100));
        assert!(!s2.has_alias_meeting(sys_a, sys_a + buf_a.len()));
        let (found_i, breaches_i) = s2.take_filled(sys_a, sys_a + 512);
        assert_eq!(found_i.len(), 1);
        assert!(breaches_i.is_empty());
        assert_eq!(s2.pieces.get(&0xC0000).unwrap().pager_block_gen, 0);
        assert!(s2.masters_by_gen.is_empty());
    }

    #[test]
    fn system_va_maps_distinct_pieces_to_identical_backing_without_side_effects() {
        let mut s = State::default();
        let backing = 0x5000_0000usize;
        let piece_a = 0x1000_0000u64;
        let piece_b = 0x2000_0000u64;
        insert_test_piece(&mut s, piece_a, backing, 0x2000);
        insert_test_piece(&mut s, piece_b, backing, 0x2000);

        let to_entry = |(a, p): (&u64, &Piece)| PieceTlsEntry {
            addr: *a,
            end: *a + p.len.max(UNIT),
            used: p.used as u64,
            system: p.system as u64,
            id: p.id,
            written: u8::from(p.written),
            decommitted: u8::from(p.decommitted),
        };

        let offset = 0x20u64;
        let ea = s.at(piece_a + offset).map(to_entry);
        let eb = s.at(piece_b + offset).map(to_entry);
        assert_eq!(system_va_from(piece_a + offset, ea), backing as u64 + offset);
        assert_eq!(system_va_from(piece_b + offset, eb), backing as u64 + offset);
        assert_eq!(system_va_from(piece_a + offset, ea), system_va_from(piece_b + offset, eb));

        // Non-piece / missing entry returns input VA unchanged.
        let unmapped = 0x3000_0040u64;
        assert!(s.at(unmapped).is_none());
        assert_eq!(system_va_from(unmapped, None), unmapped);
        assert_eq!(system_va(unmapped), unmapped);
    }

    static TEST_QUEUE_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn after_a_wait_ran_out_none_waits_until_copies_are_taken_or_as_many_more_came() {
        let mut q = CopyQueue { copies: Vec::new(), bytes: 0, waited_out: 0 };
        assert!(!q.must_wait(MOST + 1), "nothing there that a submission could take");
        q.bytes = MOST;
        assert!(q.must_wait(1));
        q.waited_out = q.bytes;
        q.bytes += 1;
        assert!(!q.must_wait(MOST - 1));
        assert!(q.must_wait(MOST), "as much again came, and no submission");
        // Past LIMIT, wait_for_room returns false once waited_out != 0.
        q.bytes = LIMIT;
        q.waited_out = LIMIT - MOST;
        assert!(q.must_wait(1));
        assert!(q.bytes.saturating_add(1) > LIMIT);
    }

    #[test]
    fn one_wait_that_ran_out_is_not_waited_again_by_the_uploads_behind_it() {
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut q = copy_queue();
            q.bytes = 0;
            q.waited_out = 0;
        }
        assert!(wait_for_room(MOST));
        let second = std::time::Duration::from_secs(1);
        let began = std::time::Instant::now();
        assert!(wait_for_room(1));
        assert!(began.elapsed() >= second, "the first waits for a submission");
        let began = std::time::Instant::now();
        assert!((0..4).all(|_| wait_for_room(1)));
        assert!(
            began.elapsed() < second,
            "each upload behind it waited too: {:?}",
            began.elapsed()
        );
        {
            let mut q = copy_queue();
            q.bytes = 0;
            q.waited_out = 0;
        }
    }

    #[test]
    fn waits_that_run_out_do_not_let_more_than_the_limit_wait() {
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut q = copy_queue();
            q.bytes = 0;
            q.waited_out = 0;
        }
        assert!(wait_for_room(LIMIT - 1), "one upload alone may be of any size");
        assert!(wait_for_room(1), "up to the limit once its wait ran out");
        let began = std::time::Instant::now();
        assert!((0..4).all(|_| !wait_for_room(1)), "past the limit");
        assert!(
            began.elapsed() < std::time::Duration::from_secs(1),
            "waited for a submission again: {:?}",
            began.elapsed()
        );
        {
            let mut q = copy_queue();
            assert_eq!((q.bytes, q.waited_out), (LIMIT, LIMIT - MOST));
            q.bytes = 0;
            q.waited_out = 0;
        }
        assert!(wait_for_room(1));
        {
            let mut q = copy_queue();
            q.bytes = 0;
            q.waited_out = 0;
        }
    }

    #[test]
    fn late_fill_meets_checks_piece_and_byte_overlap() {
        let a = LateFill { address: 0x1000, id: 7, at: 100, len: 50 };
        let overlap = LateFill { address: 0x1000, id: 7, at: 149, len: 10 };
        let adjacent = LateFill { address: 0x1000, id: 7, at: 150, len: 10 };
        let diff_id = LateFill { address: 0x1000, id: 8, at: 100, len: 50 };
        let diff_addr = LateFill { address: 0x2000, id: 7, at: 100, len: 50 };
        let high = LateFill { address: 0x1000, id: 7, at: u64::MAX - 4, len: 8 };
        assert!(a.meets(&overlap) && overlap.meets(&a));
        assert!(!a.meets(&adjacent) && !adjacent.meets(&a));
        assert!(!a.meets(&diff_id));
        assert!(!a.meets(&diff_addr));
        assert!(!a.meets(&high) && high.meets(&high));
    }

    #[test]
    fn fill_late_skips_written_and_gone_and_rotates_non_hol() {
        let _guard = TEST_QUEUE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_state = state_write().take();
        let (saved_bytes, saved_waited_out) = {
            let mut q = copy_queue();
            let prev = (q.bytes, q.waited_out);
            q.bytes = LIMIT;
            q.waited_out = LIMIT - MOST;
            prev
        };
        let saved_any_late = ANY_LATE.swap(false, Ordering::AcqRel);

        let mut s = State::default();
        insert_test_piece(&mut s, 0x10000, 0x5000_0000, 0x1000);
        s.pieces.get_mut(&0x10000).unwrap().written = true;
        insert_test_piece(&mut s, 0x20000, 0x5001_0000, 0x1000);
        insert_test_piece(&mut s, 0x30000, 0x5002_0000, 0x1000);
        insert_test_piece(&mut s, 0x40000, 0x5003_0000, 0x1000);

        let gone = LateFill { address: 0x90000, id: 1, at: 0, len: 64 };
        let stale_id = LateFill { address: 0x20000, id: 0x20000 + 1, at: 0, len: 64 };
        let gpu_written = LateFill { address: 0x10000, id: 0x10000, at: 0, len: 64 };
        let fail_a = LateFill { address: 0x20000, id: 0x20000, at: 0, len: 64 };
        let overlap_a = LateFill { address: 0x20000, id: 0x20000, at: 32, len: 64 };
        let fail_b = LateFill { address: 0x30000, id: 0x30000, at: 0, len: 64 };
        let untried_c = LateFill { address: 0x40000, id: 0x40000, at: 0, len: 64 };

        *state_write() = Some(s);
        late([gone, stale_id, gpu_written, fail_a, overlap_a, fail_b, untried_c]);
        let began = std::time::Instant::now();
        fill_late();
        assert!(
            began.elapsed() < std::time::Duration::from_secs(1),
            "fill_late must never block waiting for room"
        );
        assert!(ANY_LATE.load(Ordering::Acquire));
        let left = state_read().as_ref().unwrap().late.clone();
        // Gone, stale-id, and GPU-written fills are dropped without counting as failures.
        // `fail_a` and `fail_b` hit FAILS_A_FLIP (2); `overlap_a` stays behind `fail_a`;
        // `untried_c` moves to the front for the next flip (non-head-of-line!).
        assert_eq!(left, vec![untried_c, fail_a, overlap_a, fail_b]);

        // Restore global state cleanly.
        *state_write() = saved_state;
        {
            let mut q = copy_queue();
            q.bytes = saved_bytes;
            q.waited_out = saved_waited_out;
        }
        ANY_LATE.store(saved_any_late, Ordering::Release);
    }
}
