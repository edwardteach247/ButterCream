//! Buffers whose card memory follows their use: ray tracing's structure memory and positions'
//! pool (`crate::rt`) and the buffers of streamed geometry's pieces (`crate::pieces`), named by
//! addresses that must not change but used in a part of their size.
//!
//! A [`Sparse`] is a D3D12 reserved buffer (`CreateReservedResource`): its address range is its
//! whole size, and card memory is mapped into it chunk by chunk, a chunk a whole number of
//! 64 KiB tiles (`ID3D12CommandQueue::UpdateTileMappings`, whose ranges count "in tiles (not
//! bytes)"; a reserved resource may "have tiles from multiple heaps"). The memory of a chunk is
//! a piece of a heap of `crate::heaps` (kind `Card`, [`crate::heaps::Tiles`]), counted in the
//! memory account (`crate::hostmem`, the pool of the buffer's [`Class`]) while the chunk holds
//! it and back in the heaps when it does not. A buffer's layout is row-major, reserved or not, so its bytes
//! are where a whole buffer's are.
//!
//! Reserved resources need tiled resources tier 1 (`D3D12_FEATURE_D3D12_OPTIONS`); below it
//! they "cannot be used, not even for buffers". There, or where the creation fails,
//! [`Sparse::new`] makes nothing and the caller makes the buffer whole.
//!
//! "Mappings start off all NULL when a resource is initially created", and on tier 1 "GPU
//! reads or writes to NULL mappings are undefined": nothing may touch a chunk that is not
//! mapped. So what uses bytes of a buffer holds a [`Span`] of them ([`Sparse::span`]): each
//! chunk it touches counts one more user, and a chunk with no memory takes its piece then, at
//! the call, so that a want of heap memory is known where the work can still be refused. The
//! span's drop counts the users down. A chunk is unmapped (no memory), taken (its piece, the
//! mapping not yet on a queue) or mapped. A taken chunk whose users go to none gives its piece
//! back at once: nothing on a queue maps it. A mapped chunk with no user for [`IDLE_US`] is
//! unmapped: a structure freed and another built in its place a frame later costs no queue
//! operation.
//!
//! Acceleration structures (the ray-tracing specification, "Acceleration structure memory
//! restrictions"): "if a tile is ever mapped into an ASB and a non-ASB simultaneously ... this
//! is an error", so a piece is in one buffer at a time: it goes back to the heaps only after
//! its mapping to NULL has run ([`send`]), and a buffer that ends maps its chunks to NULL
//! before its pieces go. "Mapping a tile into or out of an acceleration structure invalidates
//! that tile's contents": a chunk is mapped before the first build into it, and unmapped only
//! with no user, so with no structure that lies in it.
//!
//! The queue operations ([`send`], from `Host::submit` beside the layer's other sends, ahead of
//! the submission's lists and under the submission lock): every taken chunk is mapped, on the
//! graphics queue, the send marked so that every compute submission from here on goes behind
//! it; every chunk to be unmapped is mapped to NULL there, behind every compute flight in the
//! air, and its piece goes back once the submission has finished (`crate::host::retire`). All
//! of a buffer's mappings go to the one queue, so they run in the order they were decided. A
//! span taken while a list is recorded has its chunks mapped at the start of the next
//! submission, whichever it is, ahead of that submission's lists; the list is submitted then or
//! later, behind the mapping in the graphics queue's order or by the compute queue's wait for
//! the sends.
//!
//! The pieces' buffers ([`Class::Geometry`]) are written from the copy queue (a piece's bytes
//! going up, `Host::pieces_send`), which nothing above orders against the graphics queue. So
//! every send that maps a chunk of theirs is followed by a signal of a fence of its own on the
//! graphics queue (`Host::geometry_tiles_sent`), and the copy queue waits for it before the
//! copies of that submission or any later one (`Host::copies_behind_tiles`): a copy into a
//! piece runs with the piece's chunks mapped. An unmapping needs no such wait: a chunk is
//! unmapped only when no piece holds it, and one a piece takes after that is mapped anew, behind
//! the unmapping on the same queue. A copy queued for a piece released since
//! may run with its chunk unmapped, and is dropped there: such a buffer is reserved only from
//! tier 2, where "writes to NULL mappings are discarded" and reads of them give zeros (a read
//! rounded up past a piece's end may reach a chunk with no memory).
//!
//! Lock order: [`SPARSE`] is taken under any of `crate::rt`'s locks (a span dropped with a
//! structure's record, a range of the positions' pool, what a top level holds or what a heap
//! slot shows, under the lock of what held it) and under `crate::pieces`' state (a piece's
//! span taken and dropped), never before one; under it only the heaps'
//! lock is taken (a chunk's piece taken or given back), and under that the list of what was
//! made (`crate::made`, a new heap). The submission lock is held around
//! [`send`] and never taken under [`SPARSE`]; nothing is retired under it.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

/// D3D12's tile.
const TILE: u64 = D3D12_TILED_RESOURCE_TILE_SIZE_IN_BYTES as u64;

/// How long a mapped chunk stands with no user before it is unmapped, in microseconds.
const IDLE_US: u64 = 2_000_000;
/// Sub-7 GiB discrete cards (`< 7 GiB` dedicated): trim idle chunks after 1 s instead of
/// 500 ms so 8 GB cards with >=128 MiB headroom don't churn tile mappings (`12-funk-larp 485522a7`).
const IDLE_TINY_CARD_US: u64 = 1_000_000;
const IDLE_PRESSURE_US: u64 = 500_000;
/// Critical VRAM pressure (>=95% or <128 MiB room under target): unmap idle chunks after 250 ms.
const IDLE_CRITICAL_US: u64 = 250_000;
const TIGHT_MARGIN: u64 = 128 << 20;
const TINY_CARD: u64 = 7 << 30;

static CRITICAL_PRESSURE: AtomicBool = AtomicBool::new(false);

fn idle_us_for(
    pct: Option<u64>,
    over_target: bool,
    room_under_target: Option<u64>,
    dedicated: u64,
    was_critical: bool,
) -> (u64, bool) {
    let critical = match pct {
        Some(p) if p >= 95 => true,
        Some(p) if p < 90 => false,
        Some(_) => was_critical,
        None => false,
    };
    let tight = room_under_target.is_some_and(|r| r < TIGHT_MARGIN);
    let tiny = dedicated != 0 && dedicated < TINY_CARD;
    let us = if critical || tight {
        IDLE_CRITICAL_US
    } else if over_target || pct.is_some_and(|p| p >= 90) {
        IDLE_PRESSURE_US
    } else if tiny {
        IDLE_TINY_CARD_US
    } else {
        IDLE_US
    };
    (us, critical)
}

fn current_idle_us() -> u64 {
    let was = CRITICAL_PRESSURE.load(Ordering::Relaxed);
    let dedicated = crate::host::host_if_initialized().map_or(0, |h| h.adapter_memory());
    let (us, critical) = idle_us_for(
        crate::cardmem::used_target_percent().map(u64::from),
        crate::cardmem::over_target(),
        crate::cardmem::room().1,
        dedicated,
        was,
    );
    if critical != was {
        CRITICAL_PRESSURE.store(critical, Ordering::Relaxed);
    }
    us
}

/// What a buffer is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 3;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
        }
    }

    /// The least tiled resources tier a buffer of it is reserved at: where nothing touches a
    /// chunk that is not mapped, the first; where a read or a late write may (module comment,
    /// the pieces' buffers), the second.
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
        }
    }
}

/// A reserved buffer, mapped where it is used. Its memory is let go when the last holder drops
/// it: the owner and every [`Span`] of it.
pub(crate) struct Sparse {
    id: u64,
    resource: ID3D12Resource,
    width: u64,
    /// A chunk's bytes: whole tiles.
    chunk: u64,
    class: Class,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Sparse {}
// SAFETY: as above.
unsafe impl Sync for Sparse {}

/// Chunks `first` to `last` of a [`Sparse`] in use: mapped from the next submission on, and not
/// unmapped while the span is held.
pub(crate) struct Span {
    sparse: Arc<Sparse>,
    first: u32,
    last: u32,
}

/// A chunk with memory: its users, its piece, whether its mapping was sent, and since when it
/// has had no user (the time its last user went, in [`crate::host::now_us`]'s microseconds).
struct Chunk {
    users: u32,
    tiles: crate::heaps::Tiles,
    mapped: bool,
    idle_at: Option<u64>,
}

/// A buffer alive, by its id: its chunks with memory, by index. `dead`: its owner and spans are
/// gone; its mapped chunks are mapped to NULL at the next [`send`], then it goes.
struct Entry {
    resource: ID3D12Resource,
    chunk: u64,
    width: u64,
    class: Class,
    chunks: BTreeMap<u32, Chunk>,
    dead: bool,
}

/// The buffers alive and the work for the next [`send`]: chunks taken (to be mapped), chunks
/// whose last user went (by that time, oldest first; one used again since is passed over), and
/// buffers ended with chunks mapped.
struct Registry {
    buffers: BTreeMap<u64, Entry>,
    next: u64,
    to_map: BTreeSet<(u64, u32)>,
    idle: VecDeque<(u64, u64, u32)>,
    dead: Vec<u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Registry {}

static SPARSE: Mutex<Registry> =
    Mutex::new(Registry { buffers: BTreeMap::new(), next: 0, to_map: BTreeSet::new(), idle: VecDeque::new(), dead: Vec::new() });

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    SPARSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`send`] has immediate map/dead work: set under [`SPARSE`]'s lock, read without it.
static PENDING: AtomicBool = AtomicBool::new(false);

/// Lock-free check for whether RT reserved buffers (`Class::Positions` / `Class::Structures`)
/// are enabled (`TIER >= TIER_1` and neither `LARP_WINE_NO_SPARSE` nor `LARP_RT_WHOLE` active).
#[inline]
pub(crate) fn rt_enabled() -> bool {
    TIER.load(Ordering::Relaxed) >= D3D12_TILED_RESOURCES_TIER_1.0
}

/// Lock-free check for whether [`send`] currently has pending tile map/dead work.
#[inline]
pub(crate) fn has_pending() -> bool {
    PENDING.load(Ordering::Acquire)
}
/// Earliest `now_us()` timestamp at which the front of `idle` expires (`u64::MAX` when empty);
/// lets `send()` return immediately without locking `SPARSE` during the 2-second idle window.
static NEXT_IDLE_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// The device's tiled resources tier, asked once (-1: not yet).
static TIER: AtomicI32 = AtomicI32::new(-1);

/// Per [`Class`]: reserved buffers alive, their bytes, bytes of chunks with memory, chunks
/// mapped; buffers made whole in place of reserved ones and spans refused for want of heap
/// memory, since the start; chunks mapped and unmapped since the last report.
static BUFFERS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static RESERVED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static HELD: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPPED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WHOLE: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static REFUSED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static MAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static UNMAPS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// The device's tiled resources tier (0 where it is not known).
fn tier(device: &ID3D12Device) -> i32 {
    let known = TIER.load(Ordering::Relaxed);
    if known >= 0 {
        return known;
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    let mut tier = if asked.is_ok() { options.TiledResourcesTier.0 } else { 0 };
    // `LARP_RT_WHOLE`: the buffers are made whole whatever the device has, for a frame
    // capture: a replay builds the structures again in buffers it maps itself, and one of a
    // capture with reserved buffers stopped the card in a structure build (NVIDIA Nsight
    // Graphics 2026.4 under Proton; whether the mappings are why is not shown).
    // `LARP_WINE_NO_SPARSE` (on by default under Wine; `=0` turns it off): no reserved
    // buffers. A session on an RTX 5070 Ti (driver 620.73, Proton + vkd3d) ended with the
    // whole PC down, the kernel saying `intermapRegisterDmaMapping: Failed to insert new
    // mapping node` and `gpu_vaspace.c:1846/4155` asserts: the GPU virtual address space
    // map/unmap paths that vkd3d's sparse binding (UpdateTileMappings -> vkQueueBindSparse)
    // drives at every chunk map/unmap. Whole buffers take no such path.
    let no_sparse = match std::env::var("LARP_WINE_NO_SPARSE") {
        Ok(v) => v != "0",
        Err(_) => crate::host::on_wine(),
    };
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && no_sparse {
        tracing::warn!(
            tier,
            "LARP_WINE_NO_SPARSE: no reserved buffers (NVIDIA GPU VA mapping crash under Wine); ray tracing's \
             structure memory, positions' pool and streamed geometry's buffers are made whole (LARP_WINE_NO_SPARSE=0 to undo)"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    if tier >= D3D12_TILED_RESOURCES_TIER_1.0 && std::env::var_os("LARP_RT_WHOLE").is_some() {
        tracing::info!(
            tier,
            "LARP_RT_WHOLE: ray tracing's structure memory and positions' pool are made whole although the host \
             device has tiled resources"
        );
        tier = 0;
        TIER.store(tier, Ordering::Relaxed);
        return tier;
    }
    TIER.store(tier, Ordering::Relaxed);
    if tier < D3D12_TILED_RESOURCES_TIER_1.0 {
        tracing::warn!(
            tier,
            "no tiled resources on the host device: ray tracing's structure memory and positions' pool and the buffers of \
             streamed geometry are made whole"
        );
    } else {
        tracing::info!(
            tier,
            "tiled resources on the host device: ray tracing's structure memory and positions' pool are reserved buffers, \
             mapped where they are used; the buffers of streamed geometry too from tier 2"
        );
    }
    tier
}

/// A buffer of `class` was made whole where a reserved one was asked for (counted).
pub(crate) fn whole(class: Class) {
    WHOLE[class as usize].fetch_add(1, Ordering::Relaxed);
}

/// Minimum dedicated VRAM (bytes) to commit streamed geometry buffers whole
/// instead of using 4 MiB sparse reserved resources (LarpCity `#5499`).
/// 16 GB cards typically report ~15.7–15.95 GiB after OS reserve, whereas
/// 12 GB cards report <=12 GiB and stay safely on sparse tiled geometry.
const GEOMETRY_WHOLE_VRAM: u64 = 14 << 30;
/// Minimum physical RAM (bytes) required alongside `>=14 GiB` VRAM to commit
/// streamed geometry buffers whole (`02-larpcity #6792`). Systems with 16 GB
/// RAM keep tile-mapped sparse geometry so DXGI backing commit doesn't spike.
const GEOMETRY_WHOLE_RAM: u64 = 20 << 30;
/// Minimum combined UMA pool (`dedicated + physical RAM`) to allow whole
/// geometry on AMD APU UMA Auto Mode (`38-neon-tequila 1fcbf04`).
const GEOMETRY_WHOLE_UMA_TOTAL: u64 = 28 << 30;

fn geometry_whole_fits(vram: u64, physical_ram: u64, is_uma: bool, uma_auto: bool) -> bool {
    if vram >= GEOMETRY_WHOLE_VRAM && physical_ram >= GEOMETRY_WHOLE_RAM {
        return true;
    }
    is_uma && uma_auto && vram.saturating_add(physical_ram) >= GEOMETRY_WHOLE_UMA_TOTAL
}

fn geometry_whole(vram: u64, physical_ram: u64, is_uma: bool, uma_auto: bool) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_GEOMETRY_WHOLE")
            .ok()
            .and_then(|v| match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => Some(true),
                "0" | "false" | "no" | "off" => Some(false),
                _ => None,
            })
    });
    ov.unwrap_or_else(|| geometry_whole_fits(vram, physical_ram, is_uma, uma_auto))
}

/// Pure policy for `W12A-5b` (`46-ravana 19f6a17e`, GPL-3.0-or-later):
/// On native Windows AMD with `>= 20 GiB` physical RAM (or unknown RAM = `0`),
/// streamed geometry buffers (`Class::Geometry`) default to non-reserved (whole)
/// to avoid RDNA 4 copy-queue `UpdateTileMappings(NULL)` vs host graphics-read
/// races (`0x887A0006`). Below `20 GiB` RAM (e.g. 16 GB PCs like GH `#37`),
/// default to sparse tile-mapped geometry (`02-larpcity #6792`) because each
/// whole `LARGE = 256 MiB` `DEFAULT` buffer counts against Windows commit under
/// WDDM. Override explicitly with `LARP_AMD_WHOLE_ALLOTMENTS=0|1` (or
/// `RAVANA_AMD_WHOLE_ALLOTMENTS=0|1`).
#[inline]
fn amd_whole_allotments_for(is_amd: bool, on_wine: bool, physical_ram: u64, env: Option<&str>) -> bool {
    if !is_amd || on_wine {
        return false;
    }
    if let Some(v) = env.map(|s| s.trim().to_ascii_lowercase()) {
        if matches!(v.as_str(), "0" | "false" | "no" | "off") {
            return false;
        }
        if matches!(v.as_str(), "1" | "true" | "yes" | "on") {
            return true;
        }
    }
    physical_ram == 0 || physical_ram >= GEOMETRY_WHOLE_RAM
}

fn amd_whole_allotments(host: &crate::host::Host, physical_ram: u64) -> bool {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let env = ENV.get_or_init(|| {
        std::env::var("LARP_AMD_WHOLE_ALLOTMENTS")
            .ok()
            .or_else(|| std::env::var("RAVANA_AMD_WHOLE_ALLOTMENTS").ok())
    });
    amd_whole_allotments_for(host.is_amd(), crate::host::on_wine(), physical_ram, env.as_deref())
}

/// Matches `crate::rt::enhanced_barriers` (`LARP_RT_ENHANCED_BARRIERS`, on by default).
#[inline]
fn parse_rt_enhanced_barriers(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn rt_enhanced_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_rt_enhanced_barriers(std::env::var("LARP_RT_ENHANCED_BARRIERS").ok().as_deref()))
}

/// Returns `(use_enhanced_create, resource_flags)` for a reserved buffer (`V4-A14b`).
/// Under enhanced barriers, RTAS reserved buffers created via `ID3D12Device10::CreateReservedResource2`
/// (`D3D12_BARRIER_LAYOUT_UNDEFINED`) carry `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE |
/// D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` so enhanced RTAS barriers satisfy D3D12 debug layer
/// validation (`id=1332`).
#[inline]
fn rtas_reserved_flags(state: D3D12_RESOURCE_STATES, enhanced: bool) -> (bool, D3D12_RESOURCE_FLAGS) {
    if enhanced && state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE {
        (
            true,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
        )
    } else {
        (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    }
}

impl Sparse {
    /// A reserved buffer of `size` bytes (on `chunk`, whole tiles) starting in `state`, with
    /// unordered access, nothing mapped. `None` below the tiled resources tier its class needs
    /// ([`Class::tier`]) or where it cannot be made (said once): the caller makes the buffer
    /// whole.
    pub(crate) fn new(size: u64, chunk: u64, state: D3D12_RESOURCE_STATES, class: Class) -> Option<Arc<Sparse>> {
        let host = crate::host::host()?;
        let raw_vram = host.adapter_memory();
        let vram = crate::cardmem::asked_budget().map_or(raw_vram, |b| raw_vram.min(b));
        let physical_ram = crate::host::total_physical_ram().unwrap_or(0);
        let is_uma = crate::host::is_uma_if_ready() || crate::host::uma_opt();
        let uma_auto = crate::cardmem::uma_mode() && !crate::cardmem::has_explicit_budget();
        if class == Class::Geometry && host.is_amd() && !crate::host::on_wine() {
            if amd_whole_allotments(host, physical_ram) {
                static AMD_WHOLE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !AMD_WHOLE_LOGGED.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        ram_mib = physical_ram >> 20,
                        "sparse: native Windows AMD defaulting streamed geometry buffers whole to avoid copy-queue \
                         UpdateTileMappings(NULL) vs graphics-read races (LARP_AMD_WHOLE_ALLOTMENTS=0 forces sparse)"
                    );
                }
                return None;
            } else {
                static AMD_SPARSE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !AMD_SPARSE_LOGGED.swap(true, Ordering::Relaxed) && physical_ram > 0 && physical_ram < GEOMETRY_WHOLE_RAM {
                    tracing::info!(
                        ram_mib = physical_ram >> 20,
                        "sparse: keeping streamed geometry sparse on native Windows AMD below 20 GiB RAM to prevent \
                         WDDM commit exhaustion (GH #37; LARP_AMD_WHOLE_ALLOTMENTS=1 forces whole)"
                    );
                }
            }
        }
        if class == Class::Geometry && geometry_whole(vram, physical_ram, is_uma, uma_auto) {
            static WHOLE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WHOLE_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    vram_mib = vram >> 20,
                    ram_mib = physical_ram >> 20,
                    uma_auto,
                    "sparse: committing streamed geometry whole (LARP_GEOMETRY_WHOLE=0 forces sparse)"
                );
            }
            return None;
        }
        if tier(&host.device) < class.tier() || chunk == 0 || !chunk.is_multiple_of(TILE) {
            return None;
        }
        let width = checked_reserved_width(size, chunk)?;
        let (use_enhanced_rtas, rtas_flags) = rtas_reserved_flags(state, rt_enhanced_barriers());
        let mut enhanced_made: Option<ID3D12Resource> = None;
        if use_enhanced_rtas
            && let Some(device10) = host.device10()
        {
            let enhanced_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: rtas_flags,
                ..Default::default()
            };
            let mut candidate: Option<ID3D12Resource> = None;
            // SAFETY: plain enhanced-barrier RTAS reserved buffer creation; fails closed to legacy below.
            let r = unsafe {
                device10.CreateReservedResource2(
                    &enhanced_desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut candidate,
                )
            };
            enhanced_made = r.ok().and(candidate);
        }
        let resource = if let Some(resource) = enhanced_made {
            resource
        } else {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a buffer.
            let r = unsafe { host.device.CreateReservedResource(&desc, state, None, &mut made) };
            let Some(resource) = r.as_ref().ok().and(made) else {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(error = ?r.err(), size, "a reserved buffer could not be made: made whole instead (said once)");
                });
                return None;
            };
            resource
        };
        if class == Class::Geometry
            && vram >= GEOMETRY_WHOLE_VRAM
            && !geometry_whole_fits(vram, physical_ram, is_uma, uma_auto)
        {
            static RAM_GATE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !RAM_GATE_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    vram_mib = vram >> 20,
                    ram_mib = physical_ram >> 20,
                    "sparse: keeping streamed geometry tile-mapped (<20 GiB physical RAM; LARP_GEOMETRY_WHOLE=1 forces whole)"
                );
            }
        }
        let id = {
            let mut r = registry();
            let id = r.next;
            r.next += 1;
            r.buffers.insert(
                id,
                Entry { resource: resource.clone(), chunk, width, class, chunks: BTreeMap::new(), dead: false },
            );
            id
        };
        BUFFERS[class as usize].fetch_add(1, Ordering::Relaxed);
        RESERVED[class as usize].fetch_add(width, Ordering::Relaxed);
        Some(Arc::new(Sparse { id, resource, width, chunk, class }))
    }

    /// The buffer (its width the size asked for, on its chunk).
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    /// The first of `ranges` `(at, len)` whose every chunk already has memory
    /// allocated in the registry (zero new heap tiles needed; `#5692`).
    pub(crate) fn first_held(&self, ranges: &[(u64, u64)]) -> Option<usize> {
        let r = registry();
        let entry = r.buffers.get(&self.id)?;
        ranges.iter().position(|&(at, len)| {
            span_chunks(self.width, self.chunk, at, len)
                .is_some_and(|(first, last)| (first..=last).all(|c| entry.chunks.contains_key(&c)))
        })
    }

    /// Fast path for [`Self::span`]: succeeds only when every chunk touched by
    /// `[at, at + len)` is already allocated in the registry (zero `heaps::tiles`
    /// / `CreateHeap` calls), allowing callers like `pieces::made` to stay under
    /// a single lock on the 99.5% hit path and drop locks before calling [`Self::span`]
    /// on the 0.5% new-chunk path.
    pub(crate) fn try_span_present(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        if at >= self.width {
            return None;
        }
        let end = at.saturating_add(len.max(1)).min(self.width);
        if end <= at {
            return None;
        }
        let (first, last) = ((at / self.chunk) as u32, ((end - 1) / self.chunk) as u32);
        let mut r = registry();
        let entry = r.buffers.get_mut(&self.id)?;
        for c in first..=last {
            if !entry.chunks.contains_key(&c) {
                return None;
            }
        }
        for c in first..=last {
            if let Some(k) = entry.chunks.get_mut(&c) {
                k.users += 1;
                k.idle_at = None;
            }
        }
        Some(Span { sparse: self.clone(), first, last })
    }

    /// A span of the `len` bytes at `at` (from its start): every chunk they touch counts a user
    /// more, and one with no memory takes a piece of a heap now (allocated outside `REGISTRY`
    /// so `heaps::tiles` / `CreateHeap` never blocks `sparse::send` or other streaming threads).
    /// `None` (counted, said once) where a piece cannot be had: nothing is taken.
    pub(crate) fn span(self: &Arc<Self>, at: u64, len: u64) -> Option<Span> {
        if at >= self.width {
            return None;
        }
        let end = at.saturating_add(len.max(1)).min(self.width);
        if end <= at {
            return None;
        }
        let (first, last) = ((at / self.chunk) as u32, ((end - 1) / self.chunk) as u32);
        let host = crate::host::host()?;
        let heap_kind = match self.class {
            Class::Geometry => crate::heaps::Kind::CardGeometry,
            Class::Positions | Class::Structures => crate::heaps::rt_tile_kind(),
        };
        let mut stash: Vec<(u32, crate::heaps::Tiles)> = Vec::new();
        loop {
            let missing: Vec<u32> = {
                let mut r = registry();
                let Registry { buffers, to_map, .. } = &mut *r;
                let Some(entry) = buffers.get_mut(&self.id) else {
                    drop(r);
                    drop(stash);
                    return None;
                };
                let mut need = Vec::new();
                for c in first..=last {
                    if !entry.chunks.contains_key(&c) && !stash.iter().any(|&(sc, _)| sc == c) {
                        need.push(c);
                    }
                }
                if need.is_empty() {
                    let mut extra: Vec<crate::heaps::Tiles> = Vec::new();
                    for c in first..=last {
                        if let Some(k) = entry.chunks.get_mut(&c) {
                            k.users += 1;
                            k.idle_at = None;
                        } else if let Some(pos) = stash.iter().position(|&(sc, _)| sc == c) {
                            let (_, tiles) = stash.swap_remove(pos);
                            entry.chunks.insert(c, Chunk { users: 1, tiles, mapped: false, idle_at: None });
                            to_map.insert((self.id, c));
                            HELD[self.class as usize].fetch_add(self.chunk, Ordering::Relaxed);
                        }
                    }
                    extra.extend(stash.into_iter().map(|(_, t)| t));
                    if !r.to_map.is_empty() {
                        PENDING.store(true, Ordering::Release);
                    }
                    drop(r);
                    drop(extra);
                    return Some(Span { sparse: self.clone(), first, last });
                }
                need
            };
            // Allocate missing chunks completely outside `SPARSE` `REGISTRY` lock.
            for c in missing {
                match crate::heaps::tiles(&host.device, heap_kind, self.class.pool(), self.chunk) {
                    Some(tiles) => stash.push((c, tiles)),
                    None => {
                        drop(stash);
                        REFUSED[self.class as usize].fetch_add(1, Ordering::Relaxed);
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| {
                            tracing::warn!(
                                bytes = self.chunk,
                                "no heap memory for a chunk of a reserved buffer: what would use it is refused (said once, \
                                 counted)"
                            );
                        });
                        return None;
                    }
                }
            }
        }
    }
}

impl Drop for Sparse {
    /// Its chunks that are not mapped give their pieces back now; those mapped are mapped to
    /// NULL at the next [`send`], and the buffer goes then. (No span of it is left: each holds
    /// it.)
    fn drop(&mut self) {
        let ended = {
            let mut r = registry();
            let Some(entry) = r.buffers.get_mut(&self.id) else { return };
            let before = entry.chunks.len() as u64;
            entry.chunks.retain(|_, k| k.mapped);
            let freed = before - entry.chunks.len() as u64;
            HELD[self.class as usize].fetch_sub(freed * self.chunk, Ordering::Relaxed);
            if entry.chunks.is_empty() {
                RESERVED[self.class as usize].fetch_sub(self.width, Ordering::Relaxed);
                BUFFERS[self.class as usize].fetch_sub(1, Ordering::Relaxed);
                r.buffers.remove(&self.id).map(|e| e.resource)
            } else {
                entry.dead = true;
                r.dead.push(self.id);
                PENDING.store(true, Ordering::Release);
                None
            }
        };
        // (a submission running now may have used it)
        if let Some(resource) = ended {
            crate::host::retire_release(0, resource);
        }
    }
}

impl Span {
    /// Its chunks: the buffer's id, the first and the last.
    pub(crate) fn chunks(&self) -> (u64, u32, u32) {
        (self.sparse.id, self.first, self.last)
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        release(&mut registry(), self.sparse.id, self.first, self.last);
    }
}

/// Chunks `first` to `last` of buffer `id` count a user less (under [`SPARSE`]'s lock). One
/// left with none gives its piece back if it is not mapped (nothing on a queue maps it), else
/// stands idle from now.
fn release(r: &mut Registry, id: u64, first: u32, last: u32) {
    let Registry { buffers, to_map, idle, .. } = r;
    let Some(entry) = buffers.get_mut(&id) else { return };
    let now = crate::host::now_us();
    for c in first..=last {
        let Some(k) = entry.chunks.get_mut(&c) else { continue };
        k.users = k.users.saturating_sub(1);
        if k.users > 0 {
            continue;
        }
        if k.mapped {
            k.idle_at = Some(now);
            if idle.is_empty() {
                NEXT_IDLE_US.store(now.saturating_add(current_idle_us()), Ordering::Release);
            }
            idle.push_back((now, id, c));
        } else {
            entry.chunks.remove(&c);
            to_map.remove(&(id, c));
            HELD[entry.class as usize].fetch_sub(entry.chunk, Ordering::Relaxed);
        }
    }
}

/// A mapping to send: tiles of `resource` from `tile`, `tiles` of them, to a heap's tiles from
/// the second of `heap`, or to NULL.
pub(crate) struct Op {
    resource: ID3D12Resource,
    tile: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

// SAFETY: D3D12 resources and heaps are free-threaded.
unsafe impl Send for Op {}

/// The buffers' queue operations, ahead of the lists of the submission being prepared
/// (`Host::submit`, under the submission lock): every taken chunk mapped; every chunk idle for
/// [`IDLE_US`], and every mapped chunk of a buffer that ended, mapped to NULL, its piece going
/// back once this submission has finished (and an ended buffer with it).
pub(crate) fn send(host: &crate::host::Host) {
    let pending = PENDING.load(Ordering::Acquire);
    let next_idle = NEXT_IDLE_US.load(Ordering::Acquire);
    if !pending && next_idle == u64::MAX {
        return;
    }
    let now = crate::host::now_us();
    if !pending && now < next_idle {
        return;
    }
    let t0 = crate::hitch::enabled().then(std::time::Instant::now);
    let (mut rt_maps, mut legacy_geo_maps, mut geo_maps, mut unmaps) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // Whether a chunk of the pieces' or RT buffers is among those mapped/unmapped on GRAPHICS.
    let mut geometry = false;
    let mut geo_unmaps = false;
    let mut rt_unmaps = false;
    let stream_q = crate::host::stream_copy_queue_on();
    let mut back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut ended: Vec<ID3D12Resource> = Vec::new();
    {
        let mut r = registry();
        let Registry { buffers, to_map, idle, dead, .. } = &mut *r;
        for (id, c) in std::mem::take(to_map) {
            let Some(e) = buffers.get_mut(&id) else { continue };
            let Some(k) = e.chunks.get_mut(&c) else { continue };
            if k.mapped {
                continue;
            }
            k.mapped = true;
            let tiles = (e.chunk / TILE) as u32;
            let op = Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((k.tiles.heap().clone(), (k.tiles.at() / TILE) as u32)),
            };
            if e.class == Class::Geometry {
                if stream_q {
                    geo_maps.push(op);
                } else {
                    geometry = true;
                    legacy_geo_maps.push(op);
                }
            } else {
                rt_maps.push(op);
            }
            MAPPED[e.class as usize].fetch_add(1, Ordering::Relaxed);
            MAPS[e.class as usize].fetch_add(1, Ordering::Relaxed);
        }
        let idle_us = current_idle_us();
        // Pace idle tile unmaps to at most once per frame (<= 8 chunks/frame under
        // healthy VRAM) so mid-frame `larp-submit` never hits a 50-chunk WDDM
        // `UpdateTileMappings` stall burst.
        static LAST_UNMAP_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let cur_frame = crate::frame::current();
        let tight_vram = crate::cardmem::figures().is_some_and(|f| f.budget.saturating_sub(f.used) < (1u64 << 30));
        let allow_unmaps = tight_vram || cur_frame != LAST_UNMAP_FRAME.load(Ordering::Relaxed);
        let max_idle_unmaps = if tight_vram { usize::MAX } else { 8 };
        if allow_unmaps && (!idle.is_empty() || !dead.is_empty()) {
            let mut idle_unmapped = 0usize;
            while idle_unmapped < max_idle_unmaps
                && let Some(&(at, id, c)) = idle.front()
            {
                if at + idle_us > now {
                    break;
                }
                idle.pop_front();
                let Some(e) = buffers.get_mut(&id).filter(|e| !e.dead) else { continue };
                if !e.chunks.get(&c).is_some_and(|k| k.mapped && k.users == 0 && k.idle_at == Some(at)) {
                    continue;
                }
                let Some(k) = e.chunks.remove(&c) else { continue };
                let tiles = (e.chunk / TILE) as u32;
                if e.class == Class::Geometry {
                    geo_unmaps = true;
                } else {
                    rt_unmaps = true;
                }
                unmaps.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
                back.push(k.tiles);
                let class = e.class as usize;
                MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
                idle_unmapped += 1;
            }
            for id in std::mem::take(dead) {
                let Some(e) = buffers.remove(&id) else { continue };
                let (tiles, class) = ((e.chunk / TILE) as u32, e.class as usize);
                if e.class == Class::Geometry {
                    geo_unmaps = true;
                } else {
                    rt_unmaps = true;
                }
                for (c, k) in e.chunks {
                    unmaps.push(Op { resource: e.resource.clone(), tile: c * tiles, tiles, heap: None });
                    back.push(k.tiles);
                    MAPPED[class].fetch_sub(1, Ordering::Relaxed);
                    UNMAPS[class].fetch_add(1, Ordering::Relaxed);
                    HELD[class].fetch_sub(e.chunk, Ordering::Relaxed);
                }
                RESERVED[class].fetch_sub(e.width, Ordering::Relaxed);
                BUFFERS[class].fetch_sub(1, Ordering::Relaxed);
                ended.push(e.resource);
            }
            if !unmaps.is_empty() {
                LAST_UNMAP_FRAME.store(cur_frame, Ordering::Relaxed);
            }
        }
        PENDING.store(!to_map.is_empty() || !dead.is_empty(), Ordering::Release);
        NEXT_IDLE_US.store(
            idle.front().map_or(u64::MAX, |&(at, _, _)| at.saturating_add(idle_us)),
            Ordering::Release,
        );
    }
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, &mut unmaps));
        if rt_unmaps {
            host.note_rt_graphics_tiles();
        }
        if (stream_q && geo_unmaps) || (crate::host::rt_tiles_copy_queue_on() && rt_unmaps) {
            host.geometry_tiles_sent();
        }
    }
    let rt_maps_len = rt_maps.len();
    if !rt_maps.is_empty() {
        host.rt_tiles_send_ops(rt_maps);
    }
    if !legacy_geo_maps.is_empty() {
        host.tiles_send(false, |queue| update(queue, &mut legacy_geo_maps));
    }
    let geo_maps_len = geo_maps.len();
    if !geo_maps.is_empty() {
        host.stream_tiles_send_ops(geo_maps);
    }
    if geometry {
        host.geometry_tiles_sent();
    }
    // The buffers before their pieces: no buffer left maps a piece given back.
    if !back.is_empty() || !ended.is_empty() {
        crate::host::retire_release(0, (ended, back));
    }
    if let Some(t0) = t0 {
        crate::hitch::record_extra(
            crate::hitch::Extra::SparseSend,
            t0.elapsed().as_micros() as u64,
            (rt_maps_len + legacy_geo_maps.len() + geo_maps_len + unmaps.len()) as u64,
        );
    }
}

/// Applies `ops` on `queue` via coalesced `UpdateTileMappings` calls (used by
/// `larp-copy-submit` for sole-queue ownership of `stream_copy_queue`).
pub(crate) fn update_ops(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    update(queue, ops);
}

fn span_chunks(width: u64, chunk: u64, at: u64, len: u64) -> Option<(u32, u32)> {
    if chunk == 0 || at >= width {
        return None;
    }
    let end = at.saturating_add(len.max(1)).min(width);
    if end <= at {
        return None;
    }
    Some(((at / chunk) as u32, ((end - 1) / chunk) as u32))
}

/// Opt-in sparse geometry chunk heap compaction (`LARP_CHUNK_COMPACT=1`, `#5692`).
const MOVE_MOST: u64 = 16 << 20;
const MOVE_SLACK: u64 = 48 << 20;
const MOVE_SPARSE_MILLI: u64 = 750;
const MOVE_EVERY: u64 = 2;
const MOVE_MOST_REFUSED: usize = 16;
const MOVE_REST_US: u64 = 5_000_000;

static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn moved() -> [u64; 2] {
    [MOVED[0].load(Ordering::Relaxed), MOVED[1].load(Ordering::Relaxed)]
}

fn move_from(heaps: &[(usize, u64, u64)], card_over: bool) -> Option<Vec<(usize, u64)>> {
    let (free, size) = heaps
        .iter()
        .fold((0u64, 0u64), |(f, s), &(_, free, size)| (f + free, s + size));
    if free < MOVE_SLACK || (!card_over && free * 4 < size) {
        return None;
    }
    let from: Vec<(usize, u64)> = heaps
        .iter()
        .filter(|&&(_, free, size)| free < size && (size - free) * 1000 <= size * MOVE_SPARSE_MILLI)
        .map(|&(i, free, _)| (i, free))
        .collect();
    (!from.is_empty()).then_some(from)
}

struct Scratch(Option<ID3D12Resource>);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Scratch {}
// SAFETY: as above.
unsafe impl Sync for Scratch {}

fn scratch() -> Option<ID3D12Resource> {
    static SCRATCH: std::sync::OnceLock<Scratch> = std::sync::OnceLock::new();
    SCRATCH
        .get_or_init(|| {
            let made = (|| {
                let host = crate::host::host()?;
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: MOVE_MOST,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                let mut made: Option<ID3D12Resource> = None;
                // SAFETY: plain creation of a reserved scratch buffer.
                unsafe {
                    host.device
                        .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made)
                }
                .ok()?;
                made
            })();
            Scratch(made)
        })
        .0
        .clone()
}

pub(crate) struct Moves {
    moves: Vec<Op>,
    pub(crate) old: Vec<crate::heaps::Tiles>,
    scratch: ID3D12Resource,
}

impl Moves {
    /// Records `CopyBufferRegion` + global aliasing barrier for all moves onto `list`.
    ///
    /// # Safety
    /// `list` is open; all move resources are live.
    pub(crate) unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let mut at = 0u64;
        for m in &self.moves {
            let bytes = u64::from(m.tiles) * TILE;
            // SAFETY: caller contract; both ranges lie within their buffers.
            unsafe {
                list.CopyBufferRegion(&self.scratch, at, &m.resource, u64::from(m.tile) * TILE, bytes);
            }
            at += bytes;
        }
        crate::barriers::aliasing_enhanced(list);
    }

    /// Maps `scratch` to new tiles, executes copy `list`, remaps geometry chunks
    /// to the new tiles, then unmaps `scratch`.
    pub(crate) fn send(&self, queue: &ID3D12CommandQueue, list: &ID3D12CommandList) {
        let mut scratch_maps = Vec::with_capacity(self.moves.len());
        let mut at = 0u32;
        for m in &self.moves {
            scratch_maps.push(Op {
                resource: self.scratch.clone(),
                tile: at,
                tiles: m.tiles,
                heap: m.heap.clone(),
            });
            at += m.tiles;
        }
        update(queue, &mut scratch_maps);
        // SAFETY: closed copy command list of ours.
        unsafe { queue.ExecuteCommandLists(&[Some(list.clone())]) };
        let mut chunks: Vec<Op> = self
            .moves
            .iter()
            .map(|m| Op {
                resource: m.resource.clone(),
                tile: m.tile,
                tiles: m.tiles,
                heap: m.heap.clone(),
            })
            .collect();
        update(queue, &mut chunks);
        update(
            queue,
            &mut [Op {
                resource: self.scratch.clone(),
                tile: 0,
                tiles: at,
                heap: None,
            }],
        );
    }
}

/// Picks up to [`MOVE_MOST`] of mapped `Class::Geometry` chunks from fragmented
/// heaps into strictly fuller existing `Kind::CardGeometry` heaps (`#5692`).
pub(crate) fn moves() -> Option<Moves> {
    if !crate::compact::chunks() {
        return None;
    }
    static LOOKS: AtomicU64 = AtomicU64::new(0);
    if !LOOKS.fetch_add(1, Ordering::Relaxed).is_multiple_of(MOVE_EVERY) {
        return None;
    }
    let card_over = crate::cardmem::cached_figures()
        .is_some_and(|f| f.used.saturating_add(f.reserve() / 2) > f.target());
    static RESUME_US: AtomicU64 = AtomicU64::new(0);
    if crate::host::now_us() < RESUME_US.load(Ordering::Relaxed) {
        return None;
    }
    let started = std::time::Instant::now();
    let from = move_from(&crate::heaps::tile_heaps(), card_over);
    let picked = from.and_then(pick);
    crate::compact::CHUNKS.looked(started, picked.is_some());
    if matches!(picked, Some(None)) {
        RESUME_US.store(crate::host::now_us().saturating_add(MOVE_REST_US), Ordering::Relaxed);
    }
    picked.flatten()
}

fn pick(from: Vec<(usize, u64)>) -> Option<Option<Moves>> {
    let scratch = scratch()?;
    let mut r = registry();
    let (mut moves, mut old, mut bytes) = (Vec::new(), Vec::new(), 0u64);
    let mut refused: Vec<usize> = Vec::new();
    'buffers: for e in r.buffers.values_mut().filter(|e| e.class == Class::Geometry && !e.dead) {
        let tiles = (e.chunk / TILE) as u32;
        for (&c, k) in &mut e.chunks {
            if bytes + e.chunk > MOVE_MOST {
                break 'buffers;
            }
            if !k.mapped || k.users == 0 {
                continue;
            }
            let number = k.tiles.number();
            let Some(&(_, free)) = from.iter().find(|&&(i, _)| i == number) else { continue };
            if refused.contains(&number) {
                continue;
            }
            let Some(new) = crate::heaps::tiles_fuller(e.class.pool(), e.chunk, (number, free)) else {
                refused.push(number);
                if refused.len() >= MOVE_MOST_REFUSED {
                    break 'buffers;
                }
                continue;
            };
            moves.push(Op {
                resource: e.resource.clone(),
                tile: c * tiles,
                tiles,
                heap: Some((new.heap().clone(), (new.at() / TILE) as u32)),
            });
            old.push(std::mem::replace(&mut k.tiles, new));
            bytes += e.chunk;
        }
    }
    drop(r);
    if moves.is_empty() {
        return Some(None);
    }
    MOVED[0].fetch_add(moves.len() as u64, Ordering::Relaxed);
    MOVED[1].fetch_add(bytes, Ordering::Relaxed);
    Some(Some(Moves { moves, old, scratch }))
}

/// `ops` on `queue`: one `UpdateTileMappings` a buffer and heap (to NULL: a buffer),
/// coalescing adjacent resource/heap tile runs to cut driver call overhead.
fn update(queue: &ID3D12CommandQueue, ops: &mut [Op]) {
    let key = |o: &Op| (o.resource.as_raw() as usize, o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize));
    ops.sort_by_key(|o| (key(o), o.tile));
    for group in ops.chunk_by(|a, b| key(a) == key(b)) {
        let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::with_capacity(group.len());
        let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::with_capacity(group.len());
        let mut flags: Vec<D3D12_TILE_RANGE_FLAGS> = Vec::with_capacity(group.len());
        let mut offsets: Vec<u32> = Vec::with_capacity(group.len());
        let mut counts: Vec<u32> = Vec::with_capacity(group.len());
        for o in group {
            let heap_off = o.heap.as_ref().map_or(0, |h| h.1);
            let merge = if let (Some(last_coord), Some(last_size), Some(&last_off)) =
                (coords.last(), sizes.last(), offsets.last())
            {
                let res_contig = last_coord.X.checked_add(last_size.NumTiles) == Some(o.tile);
                let heap_contig = o.heap.is_none() || last_off.checked_add(last_size.NumTiles) == Some(heap_off);
                res_contig && heap_contig
            } else {
                false
            };
            if merge {
                sizes.last_mut().unwrap().NumTiles += o.tiles;
                *counts.last_mut().unwrap() += o.tiles;
            } else {
                coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: o.tile, Y: 0, Z: 0, Subresource: 0 });
                sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: o.tiles, UseBox: false.into(), ..Default::default() });
                flags.push(if o.heap.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL });
                offsets.push(heap_off);
                counts.push(o.tiles);
            }
        }
        let n = coords.len() as u32;
        // SAFETY: our queue, a live reserved buffer and heap; arrays of `n` each; the regions lie
        // in the buffer and the heap ranges in the heap (pieces of it).
        unsafe {
            queue.UpdateTileMappings(
                &group[0].resource,
                n,
                Some(coords.as_ptr()),
                Some(sizes.as_ptr()),
                group[0].heap.as_ref().map(|h| &h.0),
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// A class's counts for the ray-tracing report.
#[cfg(feature = "diagnostics")]
pub(crate) struct Counts {
    /// The device's tiled resources tier (0: none, or not asked yet).
    pub(crate) tier: i32,
    /// Reserved buffers alive, their bytes, bytes with memory (chunks taken or mapped), chunks
    /// mapped.
    pub(crate) buffers: u64,
    pub(crate) reserved: u64,
    pub(crate) held: u64,
    pub(crate) mapped: u64,
    /// Since the start: buffers made whole in place of reserved ones, spans refused for want
    /// of heap memory.
    pub(crate) whole: u64,
    pub(crate) refused: u64,
    /// Since the last report: chunks mapped, unmapped.
    pub(crate) maps: u64,
    pub(crate) unmaps: u64,
}

/// [`Counts`] of `class` (the report takes those since the last).
#[cfg(feature = "diagnostics")]
pub(crate) fn counts(class: Class) -> Counts {
    let i = class as usize;
    let get = |a: &[AtomicU64; CLASSES]| a[i].load(Ordering::Relaxed);
    Counts {
        tier: TIER.load(Ordering::Relaxed).max(0),
        buffers: get(&BUFFERS),
        reserved: get(&RESERVED),
        held: get(&HELD),
        mapped: get(&MAPPED),
        whole: get(&WHOLE),
        refused: get(&REFUSED),
        maps: MAPS[i].swap(0, Ordering::Relaxed),
        unmaps: UNMAPS[i].swap(0, Ordering::Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_whole_threshold_includes_16gb_cards_with_os_reserve_and_excludes_12gb() {
        let ram32 = 32 << 30;
        let ram16 = 16 << 30;
        assert!(!geometry_whole_fits(0, ram32, false, false));
        assert!(!geometry_whole_fits(8 << 30, ram32, false, false));
        assert!(!geometry_whole_fits(12 << 30, ram32, false, false));
        assert!(!geometry_whole_fits(GEOMETRY_WHOLE_VRAM - 1, ram32, false, false));
        // `#6792`: 16 GB VRAM on a 16 GB RAM host stays sparse tile-mapped.
        assert!(!geometry_whole_fits(16 << 30, ram16, false, false));
        assert!(geometry_whole_fits(GEOMETRY_WHOLE_VRAM, GEOMETRY_WHOLE_RAM, false, false));
        assert!(geometry_whole_fits(16_064 << 20, ram32, false, false));
        assert!(geometry_whole_fits(16_338 << 20, ram32, false, false));
        assert!(geometry_whole_fits(24 << 30, ram32, false, false));
        // `38-neon-tequila`: 32 GB UMA Auto Mode commits geometry whole; 16 GB UMA stays sparse.
        assert!(geometry_whole_fits(4 << 30, 28 << 30, true, true));
        assert!(!geometry_whole_fits(4 << 30, 28 << 30, true, false));
        assert!(!geometry_whole_fits(4 << 30, 12 << 30, true, true));
    }

    #[test]
    fn critical_vram_pressure_uses_250ms_with_95_90_hysteresis() {
        let gpu12 = 12 << 30;
        let gpu8 = 8 << 30;
        let gpu6 = 6 << 30;
        let ample = Some(512 << 20);
        assert_eq!(idle_us_for(Some(80), false, ample, gpu12, false), (IDLE_US, false));
        // 8 GB card with >=128 MiB room stays at 2 s (no 500 ms churn).
        assert_eq!(idle_us_for(Some(80), false, ample, gpu8, false), (IDLE_US, false));
        // Sub-7 GiB tiny card uses 1 s idle window.
        assert_eq!(idle_us_for(Some(80), false, ample, gpu6, false), (IDLE_TINY_CARD_US, false));
        // Tight room (<128 MiB under target) drops straight to 250 ms.
        assert_eq!(idle_us_for(Some(80), false, Some(64 << 20), gpu8, false), (IDLE_CRITICAL_US, false));
        assert_eq!(idle_us_for(Some(92), false, ample, gpu12, false), (IDLE_PRESSURE_US, false));
        assert_eq!(idle_us_for(Some(95), false, ample, gpu12, false), (IDLE_CRITICAL_US, true));
        // Stays critical inside the 90..95% hysteresis band.
        assert_eq!(idle_us_for(Some(92), false, ample, gpu12, true), (IDLE_CRITICAL_US, true));
        assert_eq!(idle_us_for(Some(90), false, ample, gpu12, true), (IDLE_CRITICAL_US, true));
        // Exits critical below 90%.
        assert_eq!(idle_us_for(Some(89), false, ample, gpu12, true), (IDLE_US, false));
    }

    #[test]
    fn chunks_move_only_out_of_emptier_heaps_while_the_chunk_heaps_hold_much_free() {
        const M: u64 = 1 << 20;
        assert_eq!(move_from(&[(0, 8 * M, 16 * M), (1, 2 * M, 16 * M)], false), None);
        let heaps = [
            (0, 14 * M, 16 * M),
            (1, 2 * M, 16 * M),
            (2, 16 * M, 16 * M),
            (3, 8 * M, 16 * M),
            (4, 12 * M, 16 * M),
        ];
        assert_eq!(move_from(&heaps, false), Some(vec![(0, 14 * M), (3, 8 * M), (4, 12 * M)]));
        let full: Vec<_> = (0..40).map(|i| (i, M, 16 * M)).chain([(40, 12 * M, 16 * M)]).collect();
        assert_eq!(move_from(&full, false), None);
        let near: Vec<_> = (0..32)
            .map(|i| (i, if i < 8 { 9 * M } else { M + M / 32 }, 16 * M))
            .collect();
        assert_eq!(move_from(&near, false), None);
        assert_eq!(move_from(&near, true).map(|from| from.len()), Some(8));
    }

    #[test]
    fn rtas_reserved_flags_and_env_parsing() {
        assert_eq!(
            rtas_reserved_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true),
            (
                true,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            )
        );
        assert_eq!(
            rtas_reserved_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, false),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert_eq!(
            rtas_reserved_flags(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert_eq!(
            rtas_reserved_flags(D3D12_RESOURCE_STATE_COMMON, true),
            (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
        );
        assert!(parse_rt_enhanced_barriers(None));
        assert!(parse_rt_enhanced_barriers(Some("1")));
        assert!(parse_rt_enhanced_barriers(Some("on")));
        assert!(!parse_rt_enhanced_barriers(Some("0")));
        assert!(!parse_rt_enhanced_barriers(Some(" false ")));
        assert!(!parse_rt_enhanced_barriers(Some("OFF")));
        assert!(!parse_rt_enhanced_barriers(Some("no")));
    }

    #[test]
    fn amd_whole_allotments_defaults_on_for_native_windows_amd_only() {
        let ram_32g = 32u64 << 30;
        let ram_20g = 20u64 << 30;
        let ram_16g = 16u64 << 30;
        assert!(amd_whole_allotments_for(true, false, ram_32g, None));
        assert!(amd_whole_allotments_for(true, false, ram_20g, None));
        assert!(amd_whole_allotments_for(true, false, 0, None));
        // GH #37: below 20 GiB RAM defaults sparse so 256 MiB whole buffers do not exhaust WDDM commit.
        assert!(!amd_whole_allotments_for(true, false, ram_16g, None));
        assert!(amd_whole_allotments_for(true, false, ram_16g, Some("1")));
        assert!(amd_whole_allotments_for(true, false, ram_16g, Some("on")));
        assert!(!amd_whole_allotments_for(true, false, ram_32g, Some("0")));
        assert!(!amd_whole_allotments_for(true, false, ram_32g, Some(" off ")));
        assert!(!amd_whole_allotments_for(true, false, ram_32g, Some("false")));
        assert!(!amd_whole_allotments_for(true, true, ram_32g, None));
        assert!(!amd_whole_allotments_for(false, false, ram_32g, None));
        assert!(!amd_whole_allotments_for(false, false, ram_32g, Some("1")));
    }

    #[test]
    fn round_up_to_chunk_rejects_overflow_and_zero_chunk() {
        assert_eq!(round_up_to_chunk(0, TILE), Some(TILE));
        assert_eq!(round_up_to_chunk(1, TILE), Some(TILE));
        assert_eq!(round_up_to_chunk(TILE, TILE), Some(TILE));
        assert_eq!(round_up_to_chunk(TILE + 1, TILE), Some(2 * TILE));
        assert_eq!(round_up_to_chunk(1, 0), None);
        assert_eq!(round_up_to_chunk(u64::MAX, TILE), None);
        assert_eq!(round_up_to_chunk(u64::MAX - TILE + 2, TILE), None);
        assert_eq!(checked_reserved_width(u64::MAX, TILE), None);
        assert_eq!(checked_reserved_width(TILE, TILE), Some(TILE));
        assert_eq!(checked_reserved_width(TILE * (u64::from(u32::MAX) + 1), TILE), None);
    }
}

/// Rounds `size.max(1)` up to a multiple of `chunk` without wrapping on
/// `u64::MAX` (`01-vodka 7c5a5b3`, `#4762`).
fn round_up_to_chunk(size: u64, chunk: u64) -> Option<u64> {
    if chunk == 0 {
        return None;
    }
    size.max(1).checked_next_multiple_of(chunk)
}

/// Checks if a sparse reserved resource can be created for `size` bytes.
fn checked_reserved_width(size: u64, chunk: u64) -> Option<u64> {
    let width = round_up_to_chunk(size, chunk)?;
    (width / chunk <= u64::from(u32::MAX)).then_some(width)
}
