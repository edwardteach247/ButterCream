//! The console's ray-tracing structure builder (`XboxBvhBuilder.dll`) at its API boundary:
//! the title's calls into it, hooked at the title's imports (`apps/larp` places them), and
//! the two title functions every block of structure memory comes from and goes back through
//! (`xmem_alloc_wc_256_or_break`, `xmem_free_bvh`), detoured beside them. The DLL's prebuild,
//! build, rehydrate and copy are not called while the host has ray tracing: the prebuild is
//! answered with the host device's sizes, so every size the title holds for a structure and
//! its scratch is the host's, and the other three with host structures alone (`crate::rt`).
//! The title's structure memory is then the layer's buffers on the card: each block the title
//! asks for is a host buffer and its card address ([`structure_block`]), and a free of one
//! releases it ([`structure_freed`]); the title's own allocator over its arena's block runs
//! unchanged, over a card address. Of the DLL only its constructor, its destructor and
//! `Set64BitMortonCodes` run. Without host ray tracing the prebuild is the DLL's own and the two
//! memory functions run as they were: the title then sizes, allocates and calls as on the
//! console, and the calls make nothing. The imports and the two detours are placed together
//! or not at all (`apps/larp` `bvh_builder`); without them nothing builds the title's
//! structures, and the builder's own programs never run (`crate::pipeline`, `of_builder`).

#[cfg(feature = "diagnostics")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Set once the four are in place (see [`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The DLL's `GetRaytracingAccelerationStructurePrebuildInfo`, as the title's import was bound.
static CONSOLE_PREBUILD: AtomicUsize = AtomicUsize::new(0);

/// Whether the calls are hooked: only then are host structures built.
pub(crate) fn hooked() -> bool {
    HOOKED.load(Ordering::Relaxed)
}

/// Reads a `T` of title memory at `at` (any title address); None if it is
/// not readable. Uses VEH-protected `read_title_known` (zero kernel syscalls
/// for committed stack/heap/image/piece memory, automatic `ReadProcessMemory`
/// fallback on fault).
#[inline]
fn read_known<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title_known(at as *const u8, bytes).then_some(v)
}

#[cfg(feature = "diagnostics")]
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    read_known(at)
}

/// Outcome of inspecting a console packed index buffer (DXGI format 53) header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackedIndices {
    /// Readable header with at least one block record; holds the conservative
    /// byte extent covering the header, block records, triangle words, and
    /// referenced 16-bit indices.
    Bytes(u64),
    /// Readable header whose block-record count is zero (`d0 & 0x1FFFF == 0`)
    /// with a plausible triangle count, e.g. a meshlet sub-geometry whose index
    /// buffer the title cleared during an equipment swap.
    Cleared,
    /// Header address is null or unreadable (unmapped/unbound page).
    Unreadable,
    /// Readable header with an implausible triangle count (`d1 > 0x1FFF_FFFF`).
    Invalid,
}

const PACKED_IB_CACHE_LEN: usize = 4096;
const PACKED_IB_CACHE_SHIFT: u32 = 64 - PACKED_IB_CACHE_LEN.trailing_zeros();

#[derive(Clone, Copy)]
struct PackedIbTlsEntry {
    ib: u64,
    piece_id: u64,
    content_gen: u64,
    d0: u32,
    d1: u32,
    bytes: u64,
}

impl PackedIbTlsEntry {
    const EMPTY: Self = Self {
        ib: 0,
        piece_id: 0,
        content_gen: 0,
        d0: 0,
        d1: 0,
        bytes: 0,
    };
}

#[inline(always)]
fn packed_ib_cache_slot(ib: u64) -> usize {
    let h = (ib ^ (ib >> 27)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h >> PACKED_IB_CACHE_SHIFT) as usize) & (PACKED_IB_CACHE_LEN - 1)
}

thread_local! {
    static PACKED_IB_TLS: std::cell::UnsafeCell<[PackedIbTlsEntry; PACKED_IB_CACHE_LEN]> =
        const { std::cell::UnsafeCell::new([PackedIbTlsEntry::EMPTY; PACKED_IB_CACHE_LEN]) };
    static PACKED_IB_RECORDS: std::cell::RefCell<Vec<u8>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(always)]
fn scan_packed_block_records(slice: &[u8]) -> u64 {
    let mut furthest = 0u64;
    for r in slice.chunks_exact(16) {
        let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
        let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
        furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xFFFF)));
    }
    furthest
}

/// Core packed-index inspector with optional immutable-piece TLS caching (`NS3-4.2`).
/// Always verifies the live 8-byte header `[d0, d1]` so a cleared/mutated header never
/// returns a stale byte extent, and uses a zero-alloc stack buffer for `blocks <= 32`.
fn inspect_packed_indices_with_key(ib: u64, sys: u64, piece_key: Option<(u64, u64)>) -> PackedIndices {
    let prof = crate::rt::p78_prof_enabled();
    let t_hdr = prof.then(std::time::Instant::now);
    let hdr = read_known::<[u32; 2]>(sys);
    if let Some(t) = t_hdr {
        crate::rt::p78_record_insp_ns(1, t.elapsed().as_nanos() as u64);
    }
    let Some([d0, d1]) = hdr else {
        return PackedIndices::Unreadable;
    };
    if d1 > 0x1FFF_FFFF {
        return PackedIndices::Invalid;
    }
    let blocks = u64::from(d0 & 0x1FFFF);
    if blocks == 0 {
        return PackedIndices::Cleared;
    }
    if let Some((piece_id, content_gen)) = piece_key {
        let slot = packed_ib_cache_slot(ib);
        let hit = PACKED_IB_TLS.with(|cell| {
            // SAFETY: leaf TLS access, never re-entered.
            let e = unsafe { (&*cell.get())[slot] };
            (e.ib == ib
                && e.piece_id == piece_id
                && e.content_gen == content_gen
                && e.d0 == d0
                && e.d1 == d1
                && e.bytes != 0)
                .then_some(e.bytes)
        });
        if let Some(bytes) = hit {
            if prof {
                crate::rt::p78_record_insp(0);
            }
            return PackedIndices::Bytes(bytes);
        }
        if prof {
            crate::rt::p78_record_insp(1);
        }
    } else if prof {
        crate::rt::p78_record_insp(2);
    }
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    let rec_len = (blocks * 16) as usize;
    let t_scan = prof.then(std::time::Instant::now);
    let (read_ok, furthest) = if rec_len <= 512 {
        let mut stack_buf = [0u8; 512];
        let slice = &mut stack_buf[..rec_len];
        if crate::host::read_title_known((sys + 12) as *const u8, slice) {
            (true, scan_packed_block_records(slice))
        } else {
            (false, 0x1FFFF)
        }
    } else {
        PACKED_IB_RECORDS.with_borrow_mut(|records| {
            if records.len() < rec_len {
                records.resize(rec_len, 0);
            }
            let slice = &mut records[..rec_len];
            if crate::host::read_title_known((sys + 12) as *const u8, slice) {
                (true, scan_packed_block_records(slice))
            } else {
                (false, 0x1FFFF)
            }
        })
    };
    let bytes = indices + 2 * furthest + 256 + 4;
    if let Some(t) = t_scan {
        crate::rt::p78_record_insp_ns(2, t.elapsed().as_nanos() as u64);
    }
    if read_ok && let Some((piece_id, content_gen)) = piece_key {
        let slot = packed_ib_cache_slot(ib);
        PACKED_IB_TLS.with(|cell| {
            // SAFETY: leaf TLS access, never re-entered.
            unsafe {
                (&mut *cell.get())[slot] = PackedIbTlsEntry {
                    ib,
                    piece_id,
                    content_gen,
                    d0,
                    d1,
                    bytes,
                };
            }
        });
    }
    PackedIndices::Bytes(bytes)
}

/// Inspects a console packed index buffer (DXGI format 53) at `ib`,
/// distinguishing a cleared (`blocks == 0`) or unreadable header from a valid
/// byte extent or an implausible triangle count.
pub(crate) fn inspect_packed_indices(ib: u64) -> PackedIndices {
    // A piece's address is not memory: its system copy is read (`crate::pieces`).
    let t_pc = crate::rt::p78_prof_enabled().then(std::time::Instant::now);
    let (sys, piece_key) = crate::pieces::readable_packed_indices(ib, 12);
    if let Some(t) = t_pc {
        crate::rt::p78_record_insp_ns(0, t.elapsed().as_nanos() as u64);
    }
    inspect_packed_indices_with_key(ib, sys, piece_key)
}

/// The bytes of an index buffer in the console's packed format (DXGI
/// format 53 in a geometry description), at `ib`, as the builder's
/// triangle loaders read it (`ReloadTriangles.ll`, `LoadTriangles.ll`): a
/// 12-byte header whose first dword's low 17 bits count 16-byte block
/// records after it, then a dword per triangle (the second header dword
/// counts them), then 16-bit indices, which a block record places at up
/// to 2 × 0x1FFFF bytes and a triangle's dword up to 254 bytes further.
/// The end is taken from all block records (falling back to 0x1FFFF if
/// reading fails); 0 if the header cannot be read or is cleared/invalid.
/// The bytes are read from the system copy of a piece's address.
#[cfg(test)]
pub(crate) fn packed_indices(ib: u64) -> u64 {
    match inspect_packed_indices(ib) {
        PackedIndices::Bytes(len) => len,
        PackedIndices::Cleared | PackedIndices::Unreadable | PackedIndices::Invalid => 0,
    }
}

/// The address a view of a ray-tracing structure names, for a shader that takes it as
/// numbers (`draw.rs` `host_word`) or for the host structure mapped there (`crate::rt`): a
/// shader resource view of dimension
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (11), no resource, its `Location`
/// in the description's dwords 4 and 5. Only with the builder's calls hooked: without them no
/// structure is built, and a program is given 0.
pub(crate) fn structure_view(view: &crate::descriptor::View) -> Option<u64> {
    if !hooked() {
        return None;
    }
    let crate::descriptor::View::Shader(_, Some(d)) = view else {
        return None;
    };
    if d[1] != 11 {
        return None;
    }
    let at = u64::from(d[4]) | u64::from(d[5]) << 32;
    (at != 0).then_some(at)
}

/// Writes the 24-byte prebuild answer to the title's `info` out-parameter
/// when it gave one; a null `info` writes nothing (`#4927`).
fn write_info(info: *mut u8, sizes: [u64; 3]) {
    if !info.is_null() {
        // SAFETY: the title's out-parameter, 24 bytes it gave for the answer.
        unsafe { info.cast::<[u64; 3]>().write_unaligned(sizes) };
    }
}

/// In place of `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs,
/// stream, info)`: `info` (result, scratch and update scratch sizes, 24 bytes) is the host's
/// answer for the D3D12 inputs at `inputs` (`crate::rt`), or without host ray tracing the
/// DLL's own.
pub extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    let _zone = larp_tracy::zone!("ray tracing: the title asks a structure's sizes");
    match crate::rt::prebuild(inputs as u64, stream as u64) {
        Some(sizes) => write_info(info, sizes),
        None => {
            let addr = CONSOLE_PREBUILD.load(Ordering::Acquire);
            if addr == 0 {
                write_info(info, [0; 3]);
                return;
            }
            // SAFETY: `addr` is the bound import address `now_hooked` stored.
            let console: extern "system" fn(usize, *const u8, *const u8, *mut u8) =
                unsafe { std::mem::transmute(addr) };
            console(this, inputs, stream, info);
        }
    }
}

/// In place of `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(
/// list, count, descs)`: the host structures alone.
pub extern "system" fn build(_this: usize, list: usize, count: u32, descs: *const u8) {
    let _zone = larp_tracy::zone!("ray tracing: the title builds structures");
    crate::rt::built(list, count, descs);
}

/// In place of `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(
/// list, count, descs, cpu addresses of the sources)`: the host structures alone. The DLL's
/// call is an HRESULT (E_INVALIDARG for a source that is not dehydrated); the host
/// build does not read the source, and answers S_OK.
pub extern "system" fn rehydrate(_this: usize, list: usize, count: u32, descs: *const u8, cpu: *const u64) -> i32 {
    let _zone = larp_tracy::zone!("ray tracing: the title rehydrates structures");
    crate::rt::rehydrated(list, count, descs, cpu);
    0
}

/// In place of `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, destination,
/// source, mode)` (the title compacts with it): the host structures alone (a compaction
/// compacts the host's).
pub extern "system" fn copy(_this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    let _zone = larp_tracy::zone!("ray tracing: the title copies a structure");
    crate::rt::copied(list, dest, source, mode);
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a block of structure memory of `size`
/// bytes, a host buffer's card address (`crate::rt::block`); the title's own function (`title`)
/// makes it without host ray tracing, or where no buffer could be made.
pub fn structure_block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    crate::rt::block(size, title)
}

/// In place of `xmem_free_bvh(memory)`: the title gives back the structure memory at `at`
/// (`crate::rt::freed`). True: the title's own function is to run as well (a range its arena
/// handed out goes back to the arena; memory the layer did not make goes where the title sends
/// it).
pub fn structure_freed(at: u64) -> bool {
    crate::rt::freed(at)
}

/// The hooks are in place (`apps/larp` detoured the two memory functions, then wrote the
/// title's imports); `console_prebuild` is what the prebuild's import was bound to, called when
/// the host has no ray tracing. Before this, the detoured memory functions run as they were.
pub fn now_hooked(console_prebuild: usize) {
    CONSOLE_PREBUILD.store(console_prebuild, Ordering::Release);
    HOOKED.store(true, Ordering::Release);
    tracing::info!(
        "ray-tracing structure builder: the title's calls into it are hooked (prebuild, build, rehydrate, copy), \
         and its structure memory's two functions (a block, a free); the host answers them while it has ray tracing"
    );
}

/// The title's global that holds its ray-tracing structure arena (`g_mem_bvh_arena_q`, an
/// allocator object or null), in the image (0: not known for this build).
static ARENA: AtomicUsize = AtomicUsize::new(0);

/// The title's allocation-failure counts of structure memory (`g_mem_bvh_alloc_fail_count_q`,
/// two qwords), in the image (0: not known for this build).
static FAILURES: AtomicUsize = AtomicUsize::new(0);

/// The addresses of the title's `g_mem_bvh_arena_q` and `g_mem_bvh_alloc_fail_count_q`.
pub fn arena_at(global: usize, failures: Option<usize>) {
    ARENA.store(global, Ordering::Release);
    FAILURES.store(failures.unwrap_or(0), Ordering::Release);
}

/// Cached vtable entries (`+0x48` size, `+0xC0` owns) for the title's BVH arena
/// object so `handed_out` / `in_arena` avoid repeated pointer-chasing reads once
/// the arena singleton is initialized (invalidates automatically if the pointer changes).
static ARENA_CACHE_OBJ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ARENA_CACHE_SIZE_FN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ARENA_CACHE_OWNS_FN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Vtable byte offsets of the title's structure arena allocator (`02-larpcity c68ecc2f`):
/// size entry (`+0x48`, `(this, address) -> u64`) and owns entry (`+0xC0`, `(this, address) -> u8`).
const VTABLE_SIZE_SLOT: u64 = 0x48;
const VTABLE_OWNS_SLOT: u64 = 0xC0;
const VTABLE_SPAN_BYTES: usize = (VTABLE_OWNS_SLOT - VTABLE_SIZE_SLOT) as usize + size_of::<u64>();
const _: () = assert!(VTABLE_SPAN_BYTES == 0x80);

/// Contiguous slice of the arena allocator's vtable from `+0x48` through `+0xC8`,
/// read in one call on cache miss to obtain both `size` and `owns` entries together.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawArenaVtable {
    size_fn: u64,
    _between: [u64; 14],
    owns_fn: u64,
}

const _: () = assert!(size_of::<RawArenaVtable>() == VTABLE_SPAN_BYTES);
const _: () = assert!(std::mem::offset_of!(RawArenaVtable, size_fn) == 0);
const _: () = assert!(
    std::mem::offset_of!(RawArenaVtable, owns_fn) == (VTABLE_OWNS_SLOT - VTABLE_SIZE_SLOT) as usize
);

/// Reads the arena object and both vtable entries (`+0x48` size, `+0xC0` owns) from the
/// title global at `global`, consulting the singleton cache when `use_cache` is true
/// and falling back to per-slot reads if the contiguous 128-byte vtable read fails.
#[inline]
fn arena_vtable_at(global: u64, use_cache: bool) -> Option<(u64, u64, u64)> {
    let arena = read_known::<u64>(global).filter(|&a| a != 0)?;
    if use_cache && ARENA_CACHE_OBJ.load(Ordering::Acquire) == arena {
        let size_fn = ARENA_CACHE_SIZE_FN.load(Ordering::Relaxed);
        let owns_fn = ARENA_CACHE_OWNS_FN.load(Ordering::Relaxed);
        if size_fn != 0 && owns_fn != 0 {
            return Some((arena, size_fn, owns_fn));
        }
    }
    let vtable = read_known::<u64>(arena).filter(|&v| v != 0)?;
    let (size_fn, owns_fn) = match vtable.checked_add(VTABLE_SIZE_SLOT).and_then(read_known::<RawArenaVtable>) {
        Some(raw) => (raw.size_fn, raw.owns_fn),
        None => (
            vtable.checked_add(VTABLE_SIZE_SLOT).and_then(read_known::<u64>).unwrap_or(0),
            vtable.checked_add(VTABLE_OWNS_SLOT).and_then(read_known::<u64>).unwrap_or(0),
        ),
    };
    if use_cache && size_fn != 0 && owns_fn != 0 {
        ARENA_CACHE_SIZE_FN.store(size_fn, Ordering::Relaxed);
        ARENA_CACHE_OWNS_FN.store(owns_fn, Ordering::Relaxed);
        ARENA_CACHE_OBJ.store(arena, Ordering::Release);
    }
    Some((arena, size_fn, owns_fn))
}

#[inline]
fn arena_place_at(global: u64, at: u64, use_cache: bool) -> Option<u64> {
    let (arena, size_fn, owns_fn) = arena_vtable_at(global, use_cache)?;
    if owns_fn == 0 {
        return None;
    }
    // SAFETY: the title's allocator's owns entry (+0xC0), called as `xmem_free_bvh` calls it.
    let owns: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(owns_fn as usize) };
    if owns(arena, at) == 0 {
        return None;
    }
    if size_fn == 0 {
        return Some(0);
    }
    // SAFETY: the title's allocator's size entry (+0x48), called as the title calls it.
    let size: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(size_fn as usize) };
    Some(size(arena, at))
}

/// Whether `at` lies in the title's structure arena's block, and if so the size of the range
/// the arena handed out at `at` (0 for an address in the block not handed out); `None` when
/// `at` is outside the arena or without an arena. Combines [`in_arena`] and [`handed_out`]
/// into a single arena/vtable lookup (`02-larpcity c68ecc2f`).
pub(crate) fn arena_place(at: u64) -> Option<u64> {
    arena_place_at(ARENA.load(Ordering::Acquire) as u64, at, true)
}

/// The size of the range the title's structure arena handed out at `at` (on its 256 bytes), 0
/// for an address it did not hand out or without an arena. By the allocator's own size entry
/// (its vtable's +0x48, (this, address)), which takes a lock of the title's: call it with no
/// lock of the layer held.
#[allow(dead_code)]
pub(crate) fn handed_out(at: u64) -> u64 {
    let Some((arena, size_fn, _)) = arena_vtable_at(ARENA.load(Ordering::Acquire) as u64, true) else {
        return 0;
    };
    if size_fn == 0 {
        return 0;
    }
    // SAFETY: the title's allocator's size entry, called as the title calls it.
    let size: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(size_fn as usize) };
    size(arena, at)
}

/// Whether `at` lies in the title's structure arena's block (its vtable's +0xC0, (this,
/// address), what `xmem_free_bvh` asks); false without an arena. A title lock, as
/// [`handed_out`].
#[allow(dead_code)]
pub(crate) fn in_arena(at: u64) -> bool {
    let Some((arena, _, owns_fn)) = arena_vtable_at(ARENA.load(Ordering::Acquire) as u64, true) else {
        return false;
    };
    if owns_fn == 0 {
        return false;
    }
    // SAFETY: the title's allocator's owns entry, called as `xmem_free_bvh` calls it.
    let owns: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(owns_fn as usize) };
    owns(arena, at) != 0
}

#[cfg(any(feature = "diagnostics", test))]
fn decode_alloc_failures(bytes: &[u8]) -> Option<u64> {
    let b: &[u8; 16] = bytes.get(..16)?.try_into().ok()?;
    let a = u64::from_le_bytes(b[0..8].try_into().ok()?);
    let c = u64::from_le_bytes(b[8..16].try_into().ok()?);
    Some(a.max(c))
}

/// The title's count of failed allocations of structure memory since its start (the larger of
/// its two qwords: `rt_scene_render_update` copies the one into the other at each update and
/// the allocators add to one); `None` where not known for this build.
#[cfg(feature = "diagnostics")]
pub(crate) fn alloc_failures() -> Option<u64> {
    let at = FAILURES.load(Ordering::Acquire) as u64;
    if at == 0 {
        return None;
    }
    decode_alloc_failures(&read::<[u8; 16]>(at)?)
}

/// Binds since the last report of each program that walks structures ([`walker_bound`]).
#[cfg(feature = "diagnostics")]
static WALKS: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

/// A compute program that reads title memory by address, or traces a host structure, is bound for a dispatch (diagnostics): one of the title's programs with a node
/// test, the only ones that do either (64 of them; [`WALKERS`] names the 13 read so far).
/// Counted by program for the report.
#[cfg(feature = "diagnostics")]
pub(crate) fn walker_bound(hash: &str) {
    let mut w = WALKS.lock().unwrap_or_else(|e| e.into_inner());
    match w.iter_mut().find(|e| e.0 == hash) {
        Some(e) => e.1 += 1,
        None => w.push((hash.to_owned(), 1)),
    }
}

/// The frame line (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let mut walks = std::mem::take(&mut *WALKS.lock().unwrap_or_else(|e| e.into_inner()));
    if !walks.is_empty() {
        walks.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let text: Vec<String> = walks
            .iter()
            .map(|(hash, n)| {
                let name = WALKERS.iter().find(|w| w.0 == hash).map_or("", |w| w.1);
                format!("{hash} {name} {:.2}", *n as f64 / frames)
            })
            .collect();
        tracing::debug!(
            "  programs that walk structures, binds for a dispatch per frame ({} programs): {}",
            walks.len(),
            text.join(", ")
        );
    }
    crate::memory::report(frames);
}

/// The title's programs that walk structures (`image_bvh*`): larp hash,
/// name.
#[cfg(feature = "diagnostics")]
const WALKERS: [(&str, &str); 13] = [
    ("0873f80dd84a3c5c", "RaytraceShadows_Mixed"),
    ("17829ac71aab4e8d", "RTDistantShadowTraceTemporalUpsample4X32_Tiled"),
    ("32ed072b9f845048", "LaserLightShadowRaytracing"),
    ("3592426e3e9142d8", "Primary_GatherVBuffer_WithFar"),
    ("36f04a4ed0ad1d9b", "GatherAlphaVBuffer_WithFar"),
    ("559d9f0184e15fe3", "TraceShadowRays_Checkerboard"),
    ("6d7fe7745ab9c6d8", "RaytraceVBuffer_RayBinning_ShaderBinning_Mixed_WithFar"),
    ("a1b20bc47e3c9597", "RTDistantShadowTrace32_Tiled"),
    ("afeea48bbb9913ad", "RTDistantShadowTraceLeakPlugTemporalUpsample4X32_Tiled"),
    ("b58eb3ca6ee46427", "IrradianceCache_GatherVBuffer_WithFar"),
    ("e8c962358d862e3f", "RTDistantShadowTraceLeakPlug32_Tiled"),
    ("f22a76fcb967ee59", "ScreenProbes_TraceRays_RayBinning_BVH_Mixed_ShaderBinning_WithFar"),
    ("f607780aa8e502d0", "IrradianceCache_ShadowTrace_WithFar"),
];

/// In the timing run (`LARP_GPU_TIMING`): the card's time of each program that walks
/// structures (diagnostics). `by`: the commands' time by what they ran (`copystat.rs`): count,
/// microseconds, the longest.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_line(by: &[(String, (u64, u64, u64))], frames: f64) {
    let hash_of = |what: &str| -> Option<String> {
        let at = what.find("[compute ")? + "[compute ".len();
        Some(what[at..].chars().take(16).collect())
    };
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let mut walks: Vec<(&'static str, u64, u64, u64)> = Vec::new();
    for (what, (n, us, longest)) in by {
        let Some(hash) = hash_of(what) else { continue };
        if let Some((_, name)) = WALKERS.iter().find(|(h, _)| *h == hash) {
            match walks.iter_mut().find(|w| w.0 == *name) {
                Some(w) => (w.1, w.2, w.3) = (w.1 + n, w.2 + us, w.3.max(*longest)),
                None => walks.push((name, *n, *us, *longest)),
            }
        }
    }
    walks.sort_by_key(|w| std::cmp::Reverse(w.2));
    let walk_text: Vec<String> = walks
        .iter()
        .map(|(name, n, us, longest)| {
            format!("{name} {:.2} ms in {:.1} (longest {:.2} ms)", ms(*us), *n as f64 / frames, *longest as f64 / 1e3)
        })
        .collect();
    tracing::debug!(
        "  the card's time (timing run), ray tracing: the programs that walk structures {:.1} ms a frame: {}",
        ms(walks.iter().map(|w| w.2).sum()),
        if walk_text.is_empty() { "none".to_owned() } else { walk_text.join(", ") },
    );
}

#[cfg(test)]
mod tests {
    use super::write_info;

    #[test]
    fn prebuild_with_nothing_bound_zeroes_info_and_tolerates_null() {
        let mut buf = [0xAAu8; 24];
        super::prebuild(0, std::ptr::null(), std::ptr::null(), buf.as_mut_ptr());
        assert_eq!(buf, [0u8; 24]);
        super::prebuild(0, std::ptr::null(), std::ptr::null(), std::ptr::null_mut());
        write_info(buf.as_mut_ptr(), [7, 8, 9]);
        // SAFETY: `buf` is a live 24-byte array.
        let words = unsafe { buf.as_ptr().cast::<[u64; 3]>().read_unaligned() };
        assert_eq!(words, [7, 8, 9]);
    }

    #[test]
    fn inspect_packed_indices_distinguishes_cleared_unreadable_invalid_and_valid() {
        use super::{PackedIndices, inspect_packed_indices, packed_indices};
        assert_eq!(inspect_packed_indices(0), PackedIndices::Unreadable);
        assert_eq!(packed_indices(0), 0);

        let cleared_zero = [0u32; 4];
        assert_eq!(inspect_packed_indices(cleared_zero.as_ptr() as u64), PackedIndices::Cleared);
        assert_eq!(packed_indices(cleared_zero.as_ptr() as u64), 0);

        // High bits outside the 17-bit block count may be non-zero while `blocks == 0`.
        let cleared_high_bits = [0x0002_0000u32, 12, 0, 0];
        assert_eq!(inspect_packed_indices(cleared_high_bits.as_ptr() as u64), PackedIndices::Cleared);

        let invalid = [0u32, 0x2000_0000, 0, 0];
        assert_eq!(inspect_packed_indices(invalid.as_ptr() as u64), PackedIndices::Invalid);
        assert_eq!(packed_indices(invalid.as_ptr() as u64), 0);

        // 1 block record (16 zero bytes) + 2 triangles -> 12 + 16 + 8 + 0 + 256 + 4 = 296 bytes.
        let valid = [1u32, 2, 0, 0, 0, 0, 0, 0];
        assert_eq!(inspect_packed_indices(valid.as_ptr() as u64), PackedIndices::Bytes(296));
        assert_eq!(packed_indices(valid.as_ptr() as u64), 296);

        // Multi-block (>32 blocks = heap path) vs <=32 blocks (stack fast path), plus epoch & header invalidation.
        let mut big = vec![0u32; 3 + 40 * 4]; // 12B header + 40 * 16B block records
        big[0] = 40;
        big[1] = 10;
        // Set block 39: x has bit 14 set (`(x << 2) & 0x1_0000 = 0x1_0000`), y has 0x0010 -> furthest = 0x1_0010.
        big[3 + 39 * 4] = 1 << 14;
        big[3 + 39 * 4 + 1] = 0x0010;
        let expected_big = 12 + 16 * 40 + 4 * 10 + 2 * 0x1_0010 + 256 + 4;
        let fake_ib = 0xCAFE_0000_0000_1234u64;
        let sys = big.as_ptr() as u64;
        assert_eq!(
            super::inspect_packed_indices_with_key(fake_ib, sys, Some((42, 7))),
            PackedIndices::Bytes(expected_big)
        );
        // Same `(ib, piece_id, content_gen, d0, d1)` hits TLS cache even if block record were mutated in place.
        big[3 + 39 * 4 + 1] = 0x0020;
        assert_eq!(
            super::inspect_packed_indices_with_key(fake_ib, sys, Some((42, 7))),
            PackedIndices::Bytes(expected_big)
        );
        // Bumping `content_gen` invalidates the TLS cache and observes the new extent.
        assert_eq!(
            super::inspect_packed_indices_with_key(fake_ib, sys, Some((42, 8))),
            PackedIndices::Bytes(expected_big + 2 * 0x10)
        );
        // Different `piece_id` at same `content_gen` also invalidates.
        big[3 + 39 * 4 + 1] = 0x0010;
        assert_eq!(
            super::inspect_packed_indices_with_key(fake_ib, sys, Some((43, 8))),
            PackedIndices::Bytes(expected_big)
        );
        // Clearing `d0` to 0 immediately returns `Cleared` even at the same key.
        big[0] = 0;
        assert_eq!(
            super::inspect_packed_indices_with_key(fake_ib, sys, Some((43, 8))),
            PackedIndices::Cleared
        );
    }

    #[test]
    fn arena_place_at_and_alloc_failures_batch_reads() {
        use super::{VTABLE_OWNS_SLOT, VTABLE_SIZE_SLOT, arena_place_at, decode_alloc_failures};

        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&42u64.to_le_bytes());
        raw[8..16].copy_from_slice(&99u64.to_le_bytes());
        assert_eq!(decode_alloc_failures(&raw), Some(99));
        assert_eq!(decode_alloc_failures(&raw[..15]), None);

        #[repr(C)]
        struct FakeArena {
            vtable: *const [u64; 32],
            size_calls: std::sync::atomic::AtomicU32,
        }
        extern "system" fn fake_owns(_this: u64, at: u64) -> u8 {
            u8::from((0x1000..0x2000).contains(&at))
        }
        extern "system" fn fake_size(this: u64, _at: u64) -> u64 {
            // SAFETY: test-owned `FakeArena`.
            let a = unsafe { &*(this as *const FakeArena) };
            a.size_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            4096
        }
        let mut vt = [0u64; 32];
        vt[(VTABLE_SIZE_SLOT / 8) as usize] = fake_size as *const () as usize as u64;
        vt[(VTABLE_OWNS_SLOT / 8) as usize] = fake_owns as *const () as usize as u64;
        let arena = FakeArena { vtable: &raw const vt, size_calls: std::sync::atomic::AtomicU32::new(0) };
        let g = &raw const arena as usize as u64;
        let g_addr = &raw const g as usize as u64;
        assert_eq!(arena_place_at(g_addr, 0x3000, false), None);
        assert_eq!(arena.size_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(arena_place_at(g_addr, 0x1100, false), Some(4096));
        assert_eq!(arena.size_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(arena_place_at(0, 0x1100, false), None);
    }
}
