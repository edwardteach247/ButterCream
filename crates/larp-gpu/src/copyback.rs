//! Textures the GPU writes and the title's CPU reads.
//!
//! **Readback buffers** ([`buffers`]): one per texture the card writes and
//! the title's CPU reads, a readback buffer of the layer's that the title's
//! readers read directly, filled by a copy behind each submission that
//! wrote the texture ([`behind`]; an item's block, by its copy in the
//! title's list). The host keeps what it writes into a texture on the
//! host, so the texture's title memory holds what it held before; nothing
//! is landed there. The title reaches a buffer two ways:
//! - by address: the water's targets and the readback items over a texture
//!   the card writes, where the title took the texture's own memory (the
//!   front end replaces those functions);
//! - by a read Map ([`mapped`]): the textures the title Maps with a read
//!   lock (the exposure value targets, the trail map's byte grids, the 1k
//!   block), whose Map is answered with the buffer's address in place of
//!   the texture's memory.
//!
//! A read never waits for a copy. The title reads the Mapped targets a
//! frame after recording their write, with no fence (the exposure targets
//! and the byte grids alternate between two targets, so what it reads on
//! the console is the previous write of the same target), and a wait at
//! the Map would hold the recording thread until the card finished the
//! frame before.
//!
//! In diagnostics builds the title's read points
//! judge the buffer they read: a read Map, the water's samplers and the
//! query step, whether a copy into it had run, or one two frames old or
//! more is still in the air ([`check`], `buffers::judge_read`).
//!
//! **Readback objects** ([`Readback`]):
//! the buffers the title creates with the readback mark and a
//! GPU-write bind, in either heap (the readback rings of
//! `gbuf_readback_create`). Each is taken as the GPU's at its creation
//! (`crate::wcheap::registering`): one card buffer, never refreshed, asked
//! about, snapshotted or compared. The ranges a list declares written in
//! it (shader writes, copies into it: `crate::shadow::Shadow::gpu_writes`)
//! are copied behind the submission, in the same list as the textures', and
//! land at the title's address once it has run. The title's read lock
//! (`gbuf_readback_try_lock`, 2 to 3 frames after the mark, no fence) waits
//! for nothing: it finds the newest copy landed. A lock's close compares
//! title memory with what the layer last left there: a CPU write (the vfx
//! triangle collection's seed) goes up whole to the card.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(feature = "diagnostics")]
use std::sync::Mutex;

use crate::host::{Host, HostList, SubmissionTail};
use crate::resource::HostTexture;

pub mod buffers;
pub(crate) mod exposure;
pub(crate) mod readbacks;
pub(crate) mod shelf;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// Whether host state `state` writes the texture: render target,
/// unordered access, depth write, copy or resolve destination.
pub(crate) fn writes(state: u32) -> bool {
    const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;
    state & WRITE_STATES != 0
}

/// A copy into a texture's readback buffer. Both the readback buffer and source
/// texture live until [`ran`]. Frame and exposure write sequence are set after
/// recording; `Option<Arc<shelf::Room>>` retains a compute-queue staging slice
/// alongside the async `COPY` drain queue so `Room::drop` never frees the slot
/// before the drain fence retires.
pub(crate) struct Back(
    Arc<buffers::Kept>,
    Arc<HostTexture>,
    u64,
    u64,
    Option<Arc<shelf::Room>>,
);

// Placeholder only: frame zero is valid too. `buffers::sent` overwrites it before deferral.
pub(super) const UNSENT: u64 = 0;

// ----- Counts -----

/// Texture Maps seen ([`mapped`]): of a read lock of a texture the host
/// writes or wrote; of a read lock of one the title fills that the host
/// never wrote (left alone); of a lock that may write; whose out pointer is
/// not a lock of `tex_lock`'s for this resource (mode not known, left
/// alone).
const MAP_READ: usize = 0;
const MAP_READ_TITLE: usize = 1;
const MAP_WRITE: usize = 2;
const MAP_NO_LOCK: usize = 3;
/// Read Maps of a texture the host writes or wrote: answered with its
/// readback buffer; with title memory, as the buffer was refused, or as the
/// lock's offset of the subresource is not 0 (a premise).
const MAP_BUFFER: usize = 4;
const MAP_REFUSED: usize = 5;
const MAP_OFFSET: usize = 6;
/// The water samplers' calls the check saw (diagnostics), by set; of set
/// B's, those of a slot whose written flag is not set (the title reads
/// zeros by its own rule).
#[cfg(feature = "diagnostics")]
const WATER_READS: usize = 7; // + set
#[cfg(feature = "diagnostics")]
const WATER_UNWRITTEN: usize = 9;
const N: usize = 10;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- Read Maps -----

/// The mode of the title's lock this Map of texture `resource` serves, if
/// `out` is that lock. `tex_lock` (RVA 0x0512_1690 / `rvadb::gpu::TEX_LOCK_RVA`) maps a texture with Map
/// (sub 0, the subresource's range, out = the lock itself: `r9 = rsi =
/// lock` at RVA 0x0512_1863 / `rvadb::gpu::TEX_LOCK_MAP_CALLSITE_RVA`), so `out` is a `rage_tex_lock` whose +0x30 is the
/// title's texture, whose +0x20 is this resource, and whose +0x3C is the
/// mode the caller set (1 read, 2 write, 3 read-write, 4 discard, 5
/// no-overwrite) [V]. Anything else has no mode here (`None`).
fn lock_mode(resource: crate::object::This, out: *mut *mut u8) -> Option<u8> {
    let mut lock = [0u8; 64];
    if out.is_null() || !crate::host::read_title(out.cast_const().cast(), &mut lock) {
        return None;
    }
    let object = usize::from_le_bytes(lock[0x30..0x38].try_into().ok()?);
    if object == 0 {
        return None;
    }
    let mut d3d = [0u8; 8];
    if !crate::host::read_title(object.wrapping_add(0x20) as *const u8, &mut d3d)
        || usize::from_le_bytes(d3d) != resource as usize
    {
        return None;
    }
    Some(lock[0x3C])
}

/// A Map of texture `resource` with read range `read` and out pointer
/// `out` (`crate::resource` `map`): the address to hand the title in place
/// of the texture's memory, if any.
///
/// A read lock (mode 1) of a texture the host writes or wrote is the
/// title's statement that its CPU reads what the GPU wrote there: the
/// exposure value targets, the trail map's byte grids, the 1k block.
/// It is answered with the
/// texture's readback buffer (`buffers`, [`buffers::Case::ReadMap`]), made
/// at the first such Map and filled behind each submission that writes the
/// texture, once behind the next for a write sent before. `tex_lock` adds
/// the subresource's offset in its layout to the answer, the read range's
/// start (0 for these: one level, one slice); a buffer holds subresource 0
/// at its start, so a Map with another offset keeps title memory (counted,
/// said once). A texture `buffers` refuses keeps title memory too, with no
/// copies (counted, said once with the reason). Any other Map is answered
/// with the texture's memory.
pub(crate) fn mapped(
    resource: crate::object::This,
    read: *const std::ffi::c_void,
    out: *mut *mut u8,
) -> Option<*mut u8> {
    const READ: u8 = 1;
    match lock_mode(resource, out) {
        None => {
            add(MAP_NO_LOCK, 1);
            return None;
        }
        Some(READ) => {}
        Some(_) => {
            add(MAP_WRITE, 1);
            return None;
        }
    }
    if crate::resource::title_fills(resource) && !crate::resource::host_wrote(resource) {
        add(MAP_READ_TITLE, 1);
        return None;
    }
    add(MAP_READ, 1);
    // The read range's start (`D3D12_RANGE::Begin`): the offset the title
    // adds to the answer.
    let mut begin = [0u8; 8];
    let offset = if read.is_null() || !crate::host::read_title(read.cast(), &mut begin) {
        0
    } else {
        usize::from_le_bytes(begin)
    };
    if offset != 0 {
        add(MAP_OFFSET, 1);
        once!(
            resource = resource as usize,
            offset,
            "a read Map of a texture the card writes adds an offset to its answer: answered with title memory, \
             which holds no copy of the card's"
        );
        return None;
    }
    match buffers::read_map(resource as usize) {
        Ok((buffer_addr, answer)) => {
            add(MAP_BUFFER, 1);
            #[cfg(feature = "diagnostics")]
            buffers::judge_read(buffer_addr);
            let _ = buffer_addr;
            Some(answer as *mut u8)
        }
        Err(why) => {
            add(MAP_REFUSED, 1);
            once!(
                resource = resource as usize,
                why,
                "a read Map of a texture the card writes has no readback buffer: answered with title memory, which \
                 holds no copy of the card's"
            );
            None
        }
    }
}

// ----- The copies -----

/// Pre-read per-buffer `ALL_SHADING|COPY -> COPY` enhanced barriers emitted
/// ahead of `readbacks::record_raw` (`NS3-2.4` bonus from `970m-lead`: eliminates
/// `D3D12_BARRIER_TYPE_GLOBAL` full GPU drains + L2 flushes `~11.7x/f`).
static PRE_READ_BARRIERS: AtomicU64 = AtomicU64::new(0);
static PRE_READ_RESOURCES: AtomicU64 = AtomicU64::new(0);

/// Returns `(batches, deduplicated_sources)` emitted by `record_copy_barriers`.
#[allow(dead_code)]
pub(crate) fn pre_read_barrier_totals() -> (u64, u64) {
    (
        PRE_READ_BARRIERS.load(Relaxed),
        PRE_READ_RESOURCES.load(Relaxed),
    )
}

/// Builds a whole-buffer pre-read `ALL_SHADING|COPY -> COPY` Enhanced Barrier
/// scoped strictly to one readback source buffer (`offset == 0, size == u64::MAX`).
fn pre_read_buffer_barrier(resource: *mut core::ffi::c_void) -> RawBufferBarrier {
    RawBufferBarrier {
        sync_before: crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY,
        sync_after: crate::barriers::SYNC_COPY,
        access_before: crate::barriers::ACCESS_UNORDERED_ACCESS | crate::barriers::ACCESS_COPY_DEST,
        access_after: crate::barriers::ACCESS_COPY_SOURCE,
        resource,
        offset: 0,
        size: u64::MAX,
    }
}

/// Emits a single fused `ID3D12GraphicsCommandList7::Barrier` call for
/// [`behind`]: per-buffer `ALL_SHADING|COPY -> COPY` barriers on the
/// deduplicated non-L0 `copies` source buffers (zero `D3D12_BARRIER_TYPE_GLOBAL`
/// full-GPU drain!) combined with the `to` texture barriers.
/// Requires `ID3D12GraphicsCommandList7` explicitly when `!to.is_empty()`, and
/// falls back to legacy `UAV(NULL)` only on the buffer-only path (`to.is_empty()`).
/// Ported from `L3-vibox f2b639ac`/`3d3c53aa` (GPL-3.0-or-later) and refined for
/// per-buffer Enhanced Barriers (`NS3-2.4`).
fn record_copy_barriers(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    copies: &[readbacks::Copy],
    to: &[crate::barriers::Texture],
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER,
        D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_TEXTURE_BARRIER,
        ID3D12GraphicsCommandList7,
    };
    use windows::core::Interface;

    const _: () = assert!(
        std::mem::size_of::<RawBufferBarrier>() == std::mem::size_of::<D3D12_BUFFER_BARRIER>()
    );
    const _: () = assert!(
        std::mem::align_of::<RawBufferBarrier>() == std::mem::align_of::<D3D12_BUFFER_BARRIER>()
    );
    const _: () = assert!(std::mem::size_of::<crate::barriers::Texture>() == std::mem::size_of::<D3D12_TEXTURE_BARRIER>());
    const _: () = assert!(std::mem::align_of::<crate::barriers::Texture>() == std::mem::align_of::<D3D12_TEXTURE_BARRIER>());

    let sources = readbacks::dedup_source_ptrs(copies);
    if sources.is_empty() && to.is_empty() {
        return;
    }
    const INLINE_BUF_BARRIERS: usize = 8;
    let mut inline = [RawBufferBarrier {
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
        resource: std::ptr::null_mut(),
        offset: 0,
        size: 0,
    }; INLINE_BUF_BARRIERS];
    let mut inline_len = 0usize;
    let mut overflow: Vec<RawBufferBarrier> = Vec::new();
    for ptr in sources {
        let b = pre_read_buffer_barrier(ptr);
        if overflow.is_empty() && inline_len < INLINE_BUF_BARRIERS {
            inline[inline_len] = b;
            inline_len += 1;
        } else {
            if overflow.is_empty() {
                overflow.reserve(inline_len + 4);
                overflow.extend_from_slice(&inline[..inline_len]);
            }
            overflow.push(b);
        }
    }
    let buf_slice: &[RawBufferBarrier] = if overflow.is_empty() {
        &inline[..inline_len]
    } else {
        &overflow
    };
    if buf_slice.is_empty() {
        if !to.is_empty() {
            crate::barriers::record_textures(list, to);
        }
        return;
    }
    let list7 = match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => list7,
        Err(_) if to.is_empty() => {
            // Buffer-only non-Agility fallback routed through the centralized helper in `barriers.rs`.
            crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_ALL_SHADING);
            return;
        }
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    };
    // SAFETY: `RawBufferBarrier` and `barriers::Texture` are `#[repr(C)]` with
    // size/align asserted against D3D12 barrier structs above.
    let mut groups = [D3D12_BARRIER_GROUP::default(); 2];
    groups[0] = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: buf_slice.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: buf_slice.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
        },
    };
    let mut n_groups = 1usize;
    if !to.is_empty() {
        groups[1] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: to.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: to.as_ptr().cast::<D3D12_TEXTURE_BARRIER>(),
            },
        };
        n_groups = 2;
    }
    // SAFETY: `list7` is open; `copies` keeps every source `Arc<Shadow>` alive
    // and local barrier arrays/`to` slice outlive the call.
    unsafe { list7.Barrier(&groups[..n_groups]) };
    let n_bufs = buf_slice.len() as u64;
    let calls = PRE_READ_BARRIERS.fetch_add(1, Relaxed) + 1;
    let total_res = PRE_READ_RESOURCES.fetch_add(n_bufs, Relaxed) + n_bufs;
    if calls == 1 {
        tracing::info!(
            sources = n_bufs,
            total_res,
            "copyback: pre-read per-buffer enhanced barrier active (0 global drain, first emit)"
        );
    }
}

/// Post-read `BufferCopyAfter` enhanced barriers emitted behind `readbacks::record_raw`
/// (Stage 0 counter: batches and deduplicated source buffer barriers).
static POST_READ_BARRIERS: AtomicU64 = AtomicU64::new(0);
static POST_READ_RESOURCES: AtomicU64 = AtomicU64::new(0);

/// Returns `(batches, deduplicated_sources)` emitted by `record_post_read_barriers`
/// (`FN2-P0.4` Enhanced Barrier preserved behind explicit `ReadbackRing` copies).
pub(crate) fn post_read_barrier_totals() -> (u64, u64) {
    (
        POST_READ_BARRIERS.load(Relaxed),
        POST_READ_RESOURCES.load(Relaxed),
    )
}

/// Layout-compatible mirror of `D3D12_BUFFER_BARRIER` (matches `barriers::Buffer`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RawBufferBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

/// Builds a whole-buffer post-read `BufferCopyAfter` Enhanced Barrier mirroring
/// `barriers::Wait::BufferCopyAfter` (`scoped_buffer_copy_sync_access`, stripping
/// RTAS-illegal bits `SYNC_COPY_RTAS`, `ACCESS_RTAS_READ`, `ACCESS_RTAS_WRITE`).
/// Native Windows Enhanced Barriers require `offset == 0` and `size == u64::MAX`.
fn post_read_buffer_barrier(resource: *mut core::ffi::c_void, raytracing: bool) -> RawBufferBarrier {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_CONSTANT_BUFFER, D3D12_BARRIER_ACCESS_INDEX_BUFFER,
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_SYNC_RAYTRACING,
    };
    let mut sync_after = crate::barriers::SYNC_ALL_SHADING
        | crate::barriers::SYNC_COMPUTE_SHADING
        | crate::barriers::SYNC_COPY
        | D3D12_BARRIER_SYNC_INDEX_INPUT.0 as u32
        | crate::barriers::SYNC_EXECUTE_INDIRECT
        | crate::barriers::SYNC_CLEAR_UAV;
    if raytracing {
        sync_after |= D3D12_BARRIER_SYNC_RAYTRACING.0 as u32
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
    }
    let access_after = D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0 as u32
        | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32
        | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0 as u32
        | crate::barriers::ACCESS_UNORDERED_ACCESS
        | crate::barriers::ACCESS_SHADER_RESOURCE
        | crate::barriers::ACCESS_INDIRECT_ARGUMENT
        | crate::barriers::ACCESS_COPY_DEST
        | crate::barriers::ACCESS_COPY_SOURCE;
    RawBufferBarrier {
        sync_before: crate::barriers::SYNC_COPY,
        sync_after,
        access_before: crate::barriers::ACCESS_COPY_SOURCE,
        access_after,
        resource,
        offset: 0,
        size: u64::MAX,
    }
}

/// Records post-read `BufferCopyAfter` Enhanced Barriers on deduplicated
/// `c.shadow.buffer` source resources right after `readbacks::record_raw`, fused
/// with `from` texture barriers in a single `ID3D12GraphicsCommandList7::Barrier`
/// call (`01-vodka` `c73e2333`, `GPL-3.0-or-later`).
fn record_post_read_barriers(
    list: &windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList,
    copies: &[readbacks::Copy],
    from: &[crate::barriers::Texture],
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_TYPE_BUFFER,
        D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER, D3D12_TEXTURE_BARRIER,
        ID3D12GraphicsCommandList7,
    };
    use windows::core::Interface;

    const _: () = assert!(
        std::mem::size_of::<RawBufferBarrier>() == std::mem::size_of::<D3D12_BUFFER_BARRIER>()
    );
    const _: () = assert!(
        std::mem::align_of::<RawBufferBarrier>() == std::mem::align_of::<D3D12_BUFFER_BARRIER>()
    );
    const _: () = assert!(
        std::mem::size_of::<crate::barriers::Texture>() == std::mem::size_of::<D3D12_TEXTURE_BARRIER>()
    );
    const _: () = assert!(
        std::mem::align_of::<crate::barriers::Texture>() == std::mem::align_of::<D3D12_TEXTURE_BARRIER>()
    );

    let sources = readbacks::dedup_source_ptrs(copies);
    if sources.is_empty() {
        crate::barriers::record_textures(list, from);
        return;
    }
    let list7 = match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => list7,
        Err(_) if from.is_empty() => {
            crate::barriers::uav_enhanced(list, None, crate::barriers::SYNC_ALL_SHADING);
            return;
        }
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    };
    let rt = crate::rt::active();
    const INLINE_BUF_BARRIERS: usize = 8;
    let mut inline = [RawBufferBarrier {
        sync_before: 0,
        sync_after: 0,
        access_before: 0,
        access_after: 0,
        resource: std::ptr::null_mut(),
        offset: 0,
        size: 0,
    }; INLINE_BUF_BARRIERS];
    let mut inline_len = 0usize;
    let mut overflow: Vec<RawBufferBarrier> = Vec::new();
    for ptr in sources {
        let b = post_read_buffer_barrier(ptr, rt);
        if overflow.is_empty() && inline_len < INLINE_BUF_BARRIERS {
            inline[inline_len] = b;
            inline_len += 1;
        } else {
            if overflow.is_empty() {
                overflow.reserve(inline_len + 4);
                overflow.extend_from_slice(&inline[..inline_len]);
            }
            overflow.push(b);
        }
    }
    let buf_slice: &[RawBufferBarrier] = if overflow.is_empty() {
        &inline[..inline_len]
    } else {
        &overflow
    };
    if buf_slice.is_empty() {
        crate::barriers::record_textures(list, from);
        return;
    }
    // SAFETY: `barriers::Texture` is `#[repr(C)]` with size/align asserted against
    // `D3D12_TEXTURE_BARRIER` above, so casting the slice pointer directly is zero-alloc.
    let mut groups = [D3D12_BARRIER_GROUP::default(); 2];
    groups[0] = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: buf_slice.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pBufferBarriers: buf_slice.as_ptr().cast::<D3D12_BUFFER_BARRIER>(),
        },
    };
    let mut n_groups = 1usize;
    if !from.is_empty() {
        groups[1] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: from.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pTextureBarriers: from.as_ptr().cast::<D3D12_TEXTURE_BARRIER>(),
            },
        };
        n_groups = 2;
    }
    // SAFETY: `list7` is open; `copies` keeps every source `Arc<Shadow>` alive
    // and local barrier arrays/`from` slice outlive the call.
    unsafe { list7.Barrier(&groups[..n_groups]) };
    let n_bufs = buf_slice.len() as u64;
    let calls = POST_READ_BARRIERS.fetch_add(1, Relaxed) + 1;
    let total_res = POST_READ_RESOURCES.fetch_add(n_bufs, Relaxed) + n_bufs;
    if calls == 1 {
        tracing::info!(
            sources = n_bufs,
            total_res,
            "copyback: post-read BufferCopyAfter enhanced barrier active (first emit)"
        );
    }
}

/// The list behind submission `number` of `runs` that copies each texture
/// read through a readback buffer that their lists wrote (and each asked
/// for since the last submission) into its buffer (`buffers`), and the
/// readback objects' ranges they wrote (`readbacks`), leaving each texture
/// in the layouts it has. Called once the runs' layouts are applied
/// (`crate::host` `HostList::layouts_submitted`), so each host texture's
/// layouts are those the runs leave it in. The textures it takes to the
/// copy layout and back go into `moved` (by host copy), for the order
/// between the host queues.
pub(crate) fn behind<'a>(
    host: &Host,
    runs: &[&'a HostList],
    vb_meta: &[(usize, &crate::barriers::ResolvedPendingBarriers)],
    number: u64,
    moved: &mut Vec<usize>,
    tail: &mut Option<SubmissionTail<'a>>,
) {
    let Some(&last) = runs.last() else { return };
    // The textures read through a buffer that the runs' lists wrote.
    let mut kept = buffers::written(runs, vb_meta);
    // The readback objects the runs' lists wrote, and the check's compares.
    let buffer_copies = readbacks::copies(host, runs, number);
    if kept.is_empty() && buffer_copies.is_empty() {
        return;
    }
    if tail.is_none() {
        *tail = last.open_behind();
    }
    let Some(tail) = tail else {
        buffers::not_recorded(&kept);
        readbacks::not_recorded(&buffer_copies);
        return;
    };
    let frame = crate::frame::current();
    // Every host texture copied, once.
    let mut sources: Vec<&Arc<HostTexture>> = Vec::new();
    for Back(_, copy, _, _, _) in &kept {
        if !sources.iter().any(|s| Arc::ptr_eq(s, copy)) {
            sources.push(copy);
        }
    }
    // Behind the runs' lists each is in the layouts they leave it in
    // (`crate::host` applied them as it took the lists): taken to where a
    // copy reads it, where those do not hold that, and back.
    let mut to = Vec::new();
    let mut from = Vec::new();
    for copy in &sources {
        let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_COPY_SOURCE);
        if !there.is_empty() {
            moved.push(Arc::as_ptr(copy) as usize);
        }
        to.extend(there);
        from.extend(back);
    }
    tail.ensure_open();
    tail.mark("layer: copies back behind the lists");
    let list = tail.list();
    // The textures are live (the runs and the work hold them).
    record_copy_barriers(list, &buffer_copies, &to);
    let compute_shelf = last.is_compute_list();
    let shelf_drains = buffers::record(host, list, &mut kept, number, compute_shelf, frame);
    readbacks::record_raw(list, &buffer_copies);
    record_post_read_barriers(list, &buffer_copies, &from);
    tail.finish_mark();
    if !shelf_drains.is_empty() {
        last.after_signal(move |qf| {
            if let Some(h) = crate::host::host()
                && let Some(cmp_fence) = h.queue_fence(qf.queue)
            {
                shelf::submit_drains(&h.device, cmp_fence, qf.value, shelf_drains);
            }
        });
    }
    readbacks::recorded(last, buffer_copies, frame);
    textures_recorded(last, kept, frame);
}

fn textures_recorded(last: &HostList, mut kept: Vec<Back>, frame: u64) {
    if !kept.is_empty() {
        buffers::sent(&mut kept, frame);
        last.defer_texture_backs(kept);
    }
}

/// Submission `number` was signalled on host queue `queue` with `fence`.
pub(crate) fn signalled(number: u64, queue: usize, fence: u64) {
    buffers::signalled(number, queue, fence);
}

/// After the submission completes, reap finished shelf drains, count each copy,
/// and drop its references to the source texture, readback buffer, and shelf room.
pub(crate) fn ran(backs: Vec<Back>) {
    shelf::reap_completed();
    for Back(k, _source, sent, seq, _room) in backs {
        buffers::ran(&k, sent, seq);
    }
}

// ----- The check -----

#[cfg(feature = "diagnostics")]
pub mod check {
    use super::{WATER_READS, WATER_UNWRITTEN, add, buffers};

    /// The title reads the readback buffer at `address` (`buffers`): the
    /// water query step's read of its target.
    pub fn read_buffer(address: usize) {
        buffers::judge_read(address);
    }

    /// `tex_water_region_map_sample_q(query, ..)` begins: the views' count
    /// is at query+12, their addresses at +24 and +120, 32 bytes apart;
    /// each a region map's readback buffer (`buffers`).
    pub fn read_views(query: usize) {
        if query == 0 {
            return;
        }
        // SAFETY: the title's query object, which the sampler reads.
        unsafe {
            let count = (query as *const u8).add(12).cast::<u32>().read_unaligned().min(3) as usize;
            for k in 0..count {
                for at in [24 + 32 * k, 120 + 32 * k] {
                    buffers::judge_read((query as *const u8).add(at).cast::<usize>().read_unaligned());
                }
            }
        }
    }

    /// Which water set a sampler reads.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum WaterSet {
        /// The shallow-water composite (`tex_water_query_sample_set_a_q`).
        A = 0,
        /// The compressed height fields' ring (`tex_water_set_b_sample_cpu`).
        B = 1,
    }

    /// A water sampler of the title's CPU reads the targets at `cpus` (one
    /// slot's: set B's ring slot it reads, set A's current and previous
    /// slots), each a readback buffer (`buffers`); `written` is set B's slot
    /// flag (record+0x30 == 1; `None` for set A). Each call is counted;
    /// each target judged (`buffers::judge_read`), unless the title reads
    /// zeros by its own rule.
    pub fn read_water(set: WaterSet, cpus: &[usize], written: Option<bool>) {
        add(WATER_READS + set as usize, 1);
        if written == Some(false) {
            add(WATER_UNWRITTEN, 1);
            return;
        }
        for &cpu in cpus {
            buffers::judge_read(cpu);
        }
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    tracing::debug!(
        "  texture Maps per frame: of a read lock of a texture the host writes or wrote {:.2}: answered with its \
         readback buffer {:.2}, with title memory as the buffer was refused {:.2}, as the lock's offset is not 0 \
         {:.2}; of a read lock of one the title fills and the host never wrote, left alone {:.2}; of a lock that may \
         write {:.2}; not through a lock of tex_lock's, mode not known {:.2}; since the start answered with the \
         buffer {}, refused {}, an offset {}; the Map waits for no copy (0 ms)",
        per(MAP_READ),
        per(MAP_BUFFER),
        per(MAP_REFUSED),
        per(MAP_OFFSET),
        per(MAP_READ_TITLE),
        per(MAP_WRITE),
        per(MAP_NO_LOCK),
        ever[MAP_BUFFER],
        ever[MAP_REFUSED],
        ever[MAP_OFFSET],
    );
    buffers::report(frames);
    readbacks::report(frames);
    tracing::debug!(
        "  copies back checked, the CPU water query's samplers per frame: set B (the height fields' ring) {:.1}, \
         of them of a slot whose written flag is not set {:.2} (zeros by the title's rule); set A (the composite) \
         {:.1}; since the start {} / {}",
        per(WATER_READS + 1),
        per(WATER_UNWRITTEN),
        per(WATER_READS),
        ever[WATER_READS + 1],
        ever[WATER_READS],
    );
    tracing::debug!(
        "  copyback enhanced barriers: pre-read calls {} ({} bufs, 0 global), post-read calls {} ({} bufs); {}",
        PRE_READ_BARRIERS.load(Relaxed),
        PRE_READ_RESOURCES.load(Relaxed),
        POST_READ_BARRIERS.load(Relaxed),
        POST_READ_RESOURCES.load(Relaxed),
        shelf::shelf().format_line(),
    );
}

#[cfg(test)]
mod post_read_barrier_tests {
    use super::{RawBufferBarrier, post_read_buffer_barrier, pre_read_buffer_barrier};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_SYNC_RAYTRACING, D3D12_BUFFER_BARRIER,
    };

    #[test]
    fn post_read_buffer_barrier_matches_buffer_copy_after_without_rtas_illegal_bits() {
        assert_eq!(
            std::mem::size_of::<RawBufferBarrier>(),
            std::mem::size_of::<D3D12_BUFFER_BARRIER>()
        );
        assert_eq!(
            std::mem::align_of::<RawBufferBarrier>(),
            std::mem::align_of::<D3D12_BUFFER_BARRIER>()
        );
        let ptr = 0x4000usize as *mut core::ffi::c_void;
        let off = post_read_buffer_barrier(ptr, false);
        assert_eq!(off.sync_before, crate::barriers::SYNC_COPY);
        assert_eq!(off.access_before, crate::barriers::ACCESS_COPY_SOURCE);
        assert_eq!(off.resource, ptr);
        assert_eq!(off.offset, 0);
        assert_eq!(off.size, u64::MAX);
        assert_eq!(off.sync_after & D3D12_BARRIER_SYNC_RAYTRACING.0 as u32, 0);
        assert_eq!(
            off.sync_after & D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            0
        );
        assert_eq!(
            off.access_after & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32,
            0
        );
        assert_eq!(
            off.access_after & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32,
            0
        );

        let on = post_read_buffer_barrier(ptr, true);
        assert_ne!(on.sync_after & D3D12_BARRIER_SYNC_RAYTRACING.0 as u32, 0);
        assert_ne!(
            on.sync_after & D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            0
        );
        assert_eq!(
            on.sync_after & D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32,
            0
        );
        assert_eq!(
            on.access_after & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32,
            0
        );
        assert_eq!(
            on.access_after & D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32,
            0
        );
    }

    #[test]
    fn pre_read_buffer_barrier_scopes_sync_access_to_source_buffer() {
        let ptr = 0x8000usize as *mut core::ffi::c_void;
        let b = pre_read_buffer_barrier(ptr);
        assert_eq!(
            b.sync_before,
            crate::barriers::SYNC_ALL_SHADING | crate::barriers::SYNC_COPY
        );
        assert_eq!(b.sync_after, crate::barriers::SYNC_COPY);
        assert_eq!(
            b.access_before,
            crate::barriers::ACCESS_UNORDERED_ACCESS | crate::barriers::ACCESS_COPY_DEST
        );
        assert_eq!(b.access_after, crate::barriers::ACCESS_COPY_SOURCE);
        assert_eq!(b.resource, ptr);
        assert_eq!(b.offset, 0);
        assert_eq!(b.size, u64::MAX);
    }
}
