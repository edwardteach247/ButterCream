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

/// What a buffer or virtual texture is for, for the counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// The positions' pool.
    Positions = 0,
    /// The title's structure memory.
    Structures = 1,
    /// The buffers of streamed geometry's pieces.
    Geometry = 2,
    /// Persistent `CreateReservedResource` virtual streamed mip textures (`FN2-MEM.1`).
    StreamedMips = 3,
}

/// How many [`Class`]es there are.
const CLASSES: usize = 4;

impl Class {
    /// The pool of the memory account its chunks' memory is counted in.
    fn pool(self) -> crate::hostmem::Pool {
        match self {
            Class::Positions | Class::Structures => crate::hostmem::Pool::RayTracing,
            Class::Geometry => crate::hostmem::Pool::Geometry,
            Class::StreamedMips => crate::hostmem::Pool::Streamed,
        }
    }

    /// The least tiled resources tier a buffer or texture of it is reserved at:
    /// where nothing touches a chunk that is not mapped, the first; where a read
    /// or a late write may (the pieces' buffers), the second; virtual 2D/Array
    /// streamed mip textures require tier 3 (`FN2-MEM.1`).
    fn tier(self) -> i32 {
        match self {
            Class::Positions | Class::Structures => D3D12_TILED_RESOURCES_TIER_1.0,
            Class::Geometry => D3D12_TILED_RESOURCES_TIER_2.0,
            Class::StreamedMips => D3D12_TILED_RESOURCES_TIER_3.0,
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

/// Pure policy for `W12A-5b` (`46-ravana 19f6a17e`, GPL-3.0-or-later) + `GH #78`:
/// On native Windows AMD with `>= 14 GiB` VRAM (or unknown VRAM = `0`, matching
/// `GEOMETRY_WHOLE_VRAM` for 16–24 GB cards) AND `>= 20 GiB` physical RAM (or
/// unknown RAM = `0`), streamed geometry buffers (`Class::Geometry`) default to
/// non-reserved (whole) to avoid RDNA 4 copy-queue `UpdateTileMappings(NULL)` vs
/// host graphics-read races (`0x887A0006`). Below `14 GiB` VRAM (e.g. 8–12 GB
/// RX 6700 XT / Safe Mode `8 GiB` budget) or below `20 GiB` RAM (GH `#37`),
/// default to sparse tile-mapped geometry (`02-larpcity #6792`) now that
/// `c0e0b3a3` + `f639e02e` gate tile unmaps behind `unmap_tiles_fence`, preventing
/// permanent 256 MiB whole-buffer VRAM traps. Override explicitly with
/// `LARP_AMD_WHOLE_ALLOTMENTS=0|1`.
#[inline]
fn amd_whole_allotments_for(is_amd: bool, on_wine: bool, vram: u64, physical_ram: u64, env: Option<&str>) -> bool {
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
    (vram == 0 || vram >= GEOMETRY_WHOLE_VRAM) && (physical_ram == 0 || physical_ram >= GEOMETRY_WHOLE_RAM)
}

/// Suppresses `geometry_whole_fits()` when `LARP_AMD_WHOLE_ALLOTMENTS=0` is
/// explicitly set on native Windows AMD unless `LARP_GEOMETRY_WHOLE=1` also
/// forces whole allotments (`BNT-091` dual-gate fix).
#[inline]
fn amd_override_suppresses_geometry_whole(
    is_amd: bool,
    on_wine: bool,
    amd_env: Option<&str>,
    geom_env: Option<&str>,
) -> bool {
    if !is_amd || on_wine {
        return false;
    }
    let amd_off = amd_env
        .map(|s| s.trim().to_ascii_lowercase())
        .is_some_and(|s| matches!(s.as_str(), "0" | "false" | "no" | "off"));
    let geom_on = geom_env
        .map(|s| s.trim().to_ascii_lowercase())
        .is_some_and(|s| matches!(s.as_str(), "1" | "true" | "yes" | "on"));
    amd_off && !geom_on
}

fn amd_whole_env_raw() -> Option<&'static str> {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("LARP_AMD_WHOLE_ALLOTMENTS").ok()).as_deref()
}

fn geometry_whole_env_raw() -> Option<&'static str> {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("LARP_GEOMETRY_WHOLE").ok()).as_deref()
}

fn amd_whole_allotments(host: &crate::host::Host, vram: u64, physical_ram: u64) -> bool {
    amd_whole_allotments_for(host.is_amd(), crate::host::on_wine(), vram, physical_ram, amd_whole_env_raw())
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

/// Returns `(use_enhanced_create, resource_flags)` for a reserved buffer (`V4-A14b`, `BNT-051`).
/// RTAS reserved buffers always carry `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE |
/// D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` even when `LARP_RT_ENHANCED_BARRIERS=0`, because
/// `rt.rs` still emits enhanced `ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_*` barriers and omitting
/// the flag triggers D3D12 debug layer `id=1332` errors.
#[inline]
fn rtas_reserved_flags(state: D3D12_RESOURCE_STATES, _enhanced: bool) -> (bool, D3D12_RESOURCE_FLAGS) {
    if state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE {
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
            if amd_whole_allotments(host, vram, physical_ram) {
                static AMD_WHOLE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !AMD_WHOLE_LOGGED.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        vram_mib = vram >> 20,
                        ram_mib = physical_ram >> 20,
                        "sparse: native Windows AMD (>=14 GiB VRAM & >=20 GiB RAM) defaulting streamed geometry \
                         buffers whole (LARP_AMD_WHOLE_ALLOTMENTS=0 forces sparse)"
                    );
                }
                return None;
            } else {
                static AMD_SPARSE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !AMD_SPARSE_LOGGED.swap(true, Ordering::Relaxed)
                    && ((vram > 0 && vram < GEOMETRY_WHOLE_VRAM)
                        || (physical_ram > 0 && physical_ram < GEOMETRY_WHOLE_RAM))
                {
                    tracing::info!(
                        vram_mib = vram >> 20,
                        ram_mib = physical_ram >> 20,
                        "sparse: keeping streamed geometry sparse on native Windows AMD (<14 GiB VRAM or <20 GiB RAM) \
                         to prevent permanent 256 MiB whole-buffer VRAM/WDDM commit exhaustion (GH #37/#78; \
                         LARP_AMD_WHOLE_ALLOTMENTS=1 forces whole)"
                    );
                }
            }
        }
        if class == Class::Geometry
            && !amd_override_suppresses_geometry_whole(
                host.is_amd(),
                crate::host::on_wine(),
                amd_whole_env_raw(),
                geometry_whole_env_raw(),
            )
            && geometry_whole(vram, physical_ram, is_uma, uma_auto)
        {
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
                Flags: rtas_flags,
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
            Class::StreamedMips => crate::heaps::Kind::CardTexTilesBase,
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
    crate::host::drain_retired_tiles(host);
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
    // Use cached_figures() outside `SPARSE` lock: calling `cardmem::figures()`
    // under `SPARSE` can run `trim::tick()` -> `rt::trim_pools()` ->
    // `wait_async_record_all()`, deadlocking against `larp-rt-record` in `Sparse::span`.
    let tight_vram = crate::cardmem::cached_figures()
        .is_some_and(|f| f.budget.saturating_sub(f.used) < (1u64 << 30));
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
    let mut unmaps_tiles_target = 0u64;
    let mut unmaps_use_private_fence = false;
    if !unmaps.is_empty() {
        host.tiles_send(true, |queue| update(queue, &mut unmaps));
        if rt_unmaps {
            host.note_rt_graphics_tiles();
        }
        // Only bump cross-queue `tiles_fence` when copy/stream/RT queues actually need to
        // wait behind these unmaps; otherwise signal the CPU-polled `unmap_tiles_fence`
        // so `retire_release_behind_tiles` stays sound with zero cross-queue stalls.
        if should_signal_geometry_tiles_on_unmap(
            stream_q,
            geo_unmaps,
            crate::host::rt_tiles_copy_queue_on(),
            rt_unmaps,
        ) || crate::rt::buildq::should_signal_tiles_fence_for_rt_unmap(
            rt_unmaps,
            crate::rt::buildq::mode(),
        ) {
            host.geometry_tiles_sent();
            unmaps_tiles_target = host.tiles_sent_value();
        } else {
            unmaps_tiles_target = host.unmap_tiles_sent();
            unmaps_use_private_fence = true;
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
    // Wait for `tiles_fence` when unmaps ran so physical tiles are never recycled
    // while `UpdateTileMappings(NULL)` is still executing on `GRAPHICS`.
    if !back.is_empty() || !ended.is_empty() {
        if unmaps_tiles_target != 0 {
            crate::host::retire_release_behind_tiles(
                unmaps_tiles_target,
                unmaps_use_private_fence,
                (ended, back),
            );
        } else {
            crate::host::retire_release(0, (ended, back));
        }
    }
    if let Some(t0) = t0 {
        crate::hitch::record_extra(
            crate::hitch::Extra::SparseSend,
            t0.elapsed().as_micros() as u64,
            (rt_maps_len + legacy_geo_maps.len() + geo_maps_len + unmaps.len()) as u64,
        );
    }
    flush_texture_tile_ops(host);
}

// ---------------------------------------------------------------------------
// FN2-MEM.1: Persistent D3D12 `CreateReservedResource` virtual streamed mips.
//
// Lock order: `TEX_REGISTRY` is strictly a leaf lock taken under `crate::mips`
// / `crate::texevents` (never before either), and never held across `heaps::tiles`
// or `UpdateTileMappings`.
// ---------------------------------------------------------------------------

pub(crate) use larp_vram::{
    DualTileArenaStats, TexTileArena, VirtualMipsMode, VirtualMipsPolicy,
    classify_tex_tile_arena, parse_virtual_mips_mode, resolve_virtual_mips_policy,
    virtual_mips_headroom_step,
};

fn virtual_mips_mode() -> VirtualMipsMode {
    static MODE: std::sync::OnceLock<VirtualMipsMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_virtual_mips_mode(std::env::var("LARP_VIRTUAL_MIPS").ok().as_deref()))
}

/// Resolves `VirtualMipsPolicy` with the AMD `Auto` vendor gate applied so AMD
/// `< 14 GiB` GPUs stay safely auto-OFF until verified on `pc-6700xt`, while
/// explicit `LARP_VIRTUAL_MIPS=1` / `=mid` opts in and `=0` kills on all GPUs.
#[inline]
fn resolve_virtual_mips_policy_for_vendor(
    mode: VirtualMipsMode,
    dedicated_vram_bytes: u64,
    tiled_tier_ok: bool,
    is_amd: bool,
) -> (VirtualMipsPolicy, bool) {
    let auto_vendor_gated = mode == VirtualMipsMode::Auto && is_amd;
    let policy = resolve_virtual_mips_policy(
        mode,
        dedicated_vram_bytes,
        tiled_tier_ok && !auto_vendor_gated,
    );
    (policy, auto_vendor_gated)
}

/// Hardware-tier policy for `LARP_VIRTUAL_MIPS` (`auto` default; `0`/`mid`/`1` overrides).
/// Does not latch a pre-host fallback before `Host` finishes initializing.
pub(crate) fn virtual_mips_policy() -> VirtualMipsPolicy {
    static POLICY: std::sync::OnceLock<VirtualMipsPolicy> = std::sync::OnceLock::new();
    if let Some(&p) = POLICY.get() {
        return p;
    }
    let mode = virtual_mips_mode();
    let Some(host) = crate::host::host_if_initialized() else {
        return resolve_virtual_mips_policy(mode, 0, false);
    };
    let vram = host.adapter_memory();
    let tiled_ok = virtual_mips_tier_ok(tier(&host.device));
    // Fleet `6700xt-lead` (12 GB AMD RDNA2) caught 241k tile thrash + 361 ms submit stalls
    // under virtual mips before immortal-shell verification on RDNA2. Keep AMD auto-OFF
    // until verified on pc-6700xt (`LARP_VIRTUAL_MIPS=1` / `=mid` explicitly opts in).
    *POLICY.get_or_init(|| {
        let (p, auto_vendor_gated) =
            resolve_virtual_mips_policy_for_vendor(mode, vram, tiled_ok, host.is_amd());
        tracing::info!(
            mode = ?mode,
            virtual_mips_tier = p.tier.as_str(),
            enabled = p.enabled,
            min_tiles = p.min_tiles,
            min_bytes = p.min_bytes,
            headroom_hysteresis = p.headroom_hysteresis,
            vram_mb = vram >> 20,
            tiled_tier_ok = tiled_ok,
            auto_vendor_gated,
            "sparse: virtual streamed mip pool v2 (LARP_VIRTUAL_MIPS)"
        );
        p
    })
}

/// Whether persistent virtual streamed mip textures are enabled for this GPU/override.
pub(crate) fn virtual_mips_enabled() -> bool {
    virtual_mips_policy().enabled
}

/// Active hardware tier label (`"low"` | `"mid"` | `"high"`) for Stage 0 telemetry.
pub(crate) fn virtual_mips_tier_str() -> &'static str {
    virtual_mips_policy().tier.as_str()
}

static MID_ADMIT_BLOCKED: AtomicBool = AtomicBool::new(false);

fn mid_admit_allowed_now() -> bool {
    let used_pct = crate::cardmem::cached_figures().and_then(|f| {
        (f.budget > 0).then(|| (f.used.saturating_mul(100) / f.budget).min(1000) as u32)
    });
    let (next_blocked, allowed) =
        virtual_mips_headroom_step(MID_ADMIT_BLOCKED.load(Ordering::Relaxed), used_pct);
    MID_ADMIT_BLOCKED.store(next_blocked, Ordering::Relaxed);
    allowed
}

/// True when the adapter's tiled resources tier meets `Class::StreamedMips` (`TIER_3+`).
#[inline]
pub(crate) fn virtual_mips_tier_ok(tier: i32) -> bool {
    tier >= D3D12_TILED_RESOURCES_TIER_3.0
}

/// Minimum standard 64 KiB tile count required for a multi-mip texture to enter
/// `VirtualTex` (`FN2-MEM.1`). Smaller textures stay on 4 KiB-packed `texheap` +
/// `mips::Store` to eliminate 64 KiB internal tile fragmentation and `UpdateTileMappings` churn.
#[cfg(test)]
pub(crate) const VIRTUAL_MIPS_MIN_TILES: u32 = 4;
/// Minimum full mip-chain byte footprint (`256 KiB` = 4 × 64 KiB tiles) for `VirtualTex`.
#[cfg(test)]
pub(crate) const VIRTUAL_MIPS_MIN_BYTES: u64 = VIRTUAL_MIPS_MIN_TILES as u64 * TILE;

/// Returns `(block_dim_px, bytes_per_block)` for formats supported by
/// `D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE` virtual streamed non-RT/DS 2D/Array
/// textures (`BC1`–`BC7`, common RGBA/RG/R/HDR formats and their typeless variants;
/// rejects depth/stencil, multi-plane/YUV, and unknown).
#[inline]
pub(crate) fn virtual_mip_format_layout(
    fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    match fmt {
        DXGI_FORMAT_BC1_TYPELESS
        | DXGI_FORMAT_BC1_UNORM
        | DXGI_FORMAT_BC1_UNORM_SRGB
        | DXGI_FORMAT_BC4_TYPELESS
        | DXGI_FORMAT_BC4_UNORM
        | DXGI_FORMAT_BC4_SNORM => Some((4, 8)),
        DXGI_FORMAT_BC2_TYPELESS
        | DXGI_FORMAT_BC2_UNORM
        | DXGI_FORMAT_BC2_UNORM_SRGB
        | DXGI_FORMAT_BC3_TYPELESS
        | DXGI_FORMAT_BC3_UNORM
        | DXGI_FORMAT_BC3_UNORM_SRGB
        | DXGI_FORMAT_BC5_TYPELESS
        | DXGI_FORMAT_BC5_UNORM
        | DXGI_FORMAT_BC5_SNORM
        | DXGI_FORMAT_BC6H_TYPELESS
        | DXGI_FORMAT_BC6H_UF16
        | DXGI_FORMAT_BC6H_SF16
        | DXGI_FORMAT_BC7_TYPELESS
        | DXGI_FORMAT_BC7_UNORM
        | DXGI_FORMAT_BC7_UNORM_SRGB => Some((4, 16)),
        DXGI_FORMAT_R32G32B32A32_TYPELESS
        | DXGI_FORMAT_R32G32B32A32_FLOAT
        | DXGI_FORMAT_R32G32B32A32_UINT
        | DXGI_FORMAT_R32G32B32A32_SINT => Some((1, 16)),
        DXGI_FORMAT_R16G16B16A16_TYPELESS
        | DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16B16A16_UINT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16B16A16_SINT
        | DXGI_FORMAT_R32G32_TYPELESS
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R32G32_UINT
        | DXGI_FORMAT_R32G32_SINT => Some((1, 8)),
        DXGI_FORMAT_R8G8B8A8_TYPELESS
        | DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_UINT
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8B8A8_SINT
        | DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
        | DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM
        | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
        | DXGI_FORMAT_R10G10B10A2_TYPELESS
        | DXGI_FORMAT_R10G10B10A2_UNORM
        | DXGI_FORMAT_R10G10B10A2_UINT
        | DXGI_FORMAT_R11G11B10_FLOAT
        | DXGI_FORMAT_R16G16_TYPELESS
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16_UNORM
        | DXGI_FORMAT_R16G16_UINT
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16_SINT
        | DXGI_FORMAT_R32_TYPELESS
        | DXGI_FORMAT_R32_FLOAT
        | DXGI_FORMAT_R32_UINT
        | DXGI_FORMAT_R32_SINT => Some((1, 4)),
        DXGI_FORMAT_R8G8_TYPELESS
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8_UINT
        | DXGI_FORMAT_R8G8_SNORM
        | DXGI_FORMAT_R8G8_SINT
        | DXGI_FORMAT_R16_TYPELESS
        | DXGI_FORMAT_R16_FLOAT
        | DXGI_FORMAT_R16_UNORM
        | DXGI_FORMAT_R16_UINT
        | DXGI_FORMAT_R16_SNORM
        | DXGI_FORMAT_R16_SINT => Some((1, 2)),
        DXGI_FORMAT_R8_TYPELESS
        | DXGI_FORMAT_R8_UNORM
        | DXGI_FORMAT_R8_UINT
        | DXGI_FORMAT_R8_SNORM
        | DXGI_FORMAT_R8_SINT => Some((1, 1)),
        _ => None,
    }
}

/// Formats supported for `D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE` virtual
/// streamed non-RT/DS 2D/Array textures.
#[inline]
#[cfg(test)]
pub(crate) fn is_virtual_mip_format_supported(
    fmt: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> bool {
    virtual_mip_format_layout(fmt).is_some()
}

/// Estimates the full mip-chain byte footprint for a supported 2D/Array texture
/// without creating a D3D12 resource.
pub(crate) fn virtual_mip_chain_bytes(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let (block_px, block_bytes) = virtual_mip_format_layout(desc.Format)?;
    if desc.Width == 0 || desc.Height == 0 || desc.MipLevels == 0 || desc.DepthOrArraySize == 0 {
        return None;
    }
    let mut per_slice = 0u64;
    for mip in 0..u32::from(desc.MipLevels) {
        let w = desc.Width.checked_shr(mip).unwrap_or(0).max(1);
        let h = u64::from(desc.Height).checked_shr(mip).unwrap_or(0).max(1);
        let bw = w.div_ceil(block_px);
        let bh = h.div_ceil(block_px);
        let level_bytes = bw.checked_mul(bh)?.checked_mul(block_bytes)?;
        per_slice = per_slice.saturating_add(level_bytes);
    }
    Some(per_slice.saturating_mul(u64::from(desc.DepthOrArraySize)))
}

/// Verifies a queried `TexTilePlan` has at least one standard mip and `min_tiles`
/// standard 64 KiB tiles across the texture (preventing tiny/packed-only textures
/// from entering `VirtualTex`).
#[inline]
pub(crate) fn virtual_mip_plan_large_enough(plan: &TexTilePlan, min_tiles: u32) -> bool {
    plan.num_standard_mips >= 1 && plan.standard_tiles_from(0) >= min_tiles
}

/// Classification of a `Kind::InPlace` candidate for `VirtualTex` placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VirtualCandidate {
    Eligible,
    /// Single-mip or `< 256 KiB` / `< 4` tile texture kept on 4 KiB-packed `texheap`.
    SkippedSmall,
    /// Disabled, Tier < 3, unsupported format/dim/flags, `cpu_read`, `shifted`, or non-zero base.
    Ineligible,
}

/// Pure classifier distinguishing small/single-mip textures (`SkippedSmall`) from
/// structural/tier/flag exclusions (`Ineligible`) with a configurable byte floor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn classify_virtual_mip_candidate_with_floor(
    desc: &D3D12_RESOURCE_DESC,
    is_in_place: bool,
    cpu_read: bool,
    shifted: bool,
    base_zero: bool,
    tier: i32,
    enabled: bool,
    min_bytes: u64,
) -> VirtualCandidate {
    if !enabled
        || !virtual_mips_tier_ok(tier)
        || !is_in_place
        || cpu_read
        || shifted
        || !base_zero
        || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || desc.Width == 0
        || desc.Height == 0
        || desc.DepthOrArraySize < 1
        || desc.SampleDesc.Count != 1
        || desc.Flags != D3D12_RESOURCE_FLAG_NONE
        || virtual_mip_format_layout(desc.Format).is_none()
    {
        return VirtualCandidate::Ineligible;
    }
    if desc.MipLevels < 2
        || virtual_mip_chain_bytes(desc).is_none_or(|bytes| bytes < min_bytes)
    {
        return VirtualCandidate::SkippedSmall;
    }
    VirtualCandidate::Eligible
}

/// Pure classifier using the High-tier `256 KiB` floor.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn classify_virtual_mip_candidate(
    desc: &D3D12_RESOURCE_DESC,
    is_in_place: bool,
    cpu_read: bool,
    shifted: bool,
    base_zero: bool,
    tier: i32,
    enabled: bool,
) -> VirtualCandidate {
    classify_virtual_mip_candidate_with_floor(
        desc,
        is_in_place,
        cpu_read,
        shifted,
        base_zero,
        tier,
        enabled,
        VIRTUAL_MIPS_MIN_BYTES,
    )
}

/// Pure eligibility gate for persistent virtual streamed mip textures.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn is_virtual_mip_eligible(
    desc: &D3D12_RESOURCE_DESC,
    is_in_place: bool,
    cpu_read: bool,
    shifted: bool,
    base_zero: bool,
    tier: i32,
    enabled: bool,
) -> bool {
    classify_virtual_mip_candidate(desc, is_in_place, cpu_read, shifted, base_zero, tier, enabled)
        == VirtualCandidate::Eligible
}

pub(crate) use larp_vram::{
    StandardMipTiling, TexTilePlan, split_tile_chunks, standard_mip_keys, validate_tex_tile_plan,
};

/// Computes the raster-order D3D12 start coordinate inside `subresource` for linear
/// tile offset `tile_offset` (delegating geometry math to `larp_vram`).
#[inline]
pub(crate) fn tile_start_coord(
    subresource: u32,
    width_in_tiles: u32,
    tile_offset: u32,
) -> D3D12_TILED_RESOURCE_COORDINATE {
    let c = larp_vram::tile_start_coord_xyz(subresource, width_in_tiles, tile_offset);
    D3D12_TILED_RESOURCE_COORDINATE {
        X: c.x,
        Y: c.y,
        Z: c.z,
        Subresource: c.subresource,
    }
}

/// Converts `desc` into the reserved-resource 64 KiB undefined-swizzle description.
pub(crate) fn virtual_tex_desc(desc: &D3D12_RESOURCE_DESC) -> D3D12_RESOURCE_DESC {
    let mut out = *desc;
    out.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    out.Flags = D3D12_RESOURCE_FLAG_NONE;
    out
}

/// One texture-tile range mapping (or unmapping when `heap` is `None`).
pub(crate) struct TexOp {
    resource: ID3D12Resource,
    subresource: u32,
    x: u32,
    y: u32,
    tiles: u32,
    heap: Option<(ID3D12Heap, u32)>,
}

// SAFETY: D3D12 resources and heaps are free-threaded.
unsafe impl Send for TexOp {}

struct TileRun {
    offset_tiles: u32,
    tile_count: u32,
    tiles: crate::heaps::Tiles,
}

struct SubTileState {
    width_in_tiles: u32,
    runs: Vec<TileRun>,
    mapped: bool,
    unmap_after_finished: Option<u64>,
    /// Minimum `upload_fence` value (`host::upload_queued()`, `0` = none) that must
    /// complete before a live `mip_out` unmap releases these tiles (`BNT-145`).
    unmap_after_upload: u64,
}

struct TexEntry {
    resource: ID3D12Resource,
    plan: TexTilePlan,
    /// Packed mip tails (one entry per array slice), pinned for the handle's lifetime.
    packed: Vec<(u32, Vec<TileRun>)>,
    packed_mapped: bool,
    /// Standard (non-packed) subresources keyed by `(mip, slice)`.
    standard: BTreeMap<(u32, u32), SubTileState>,
    /// Lock-free mirror of tile bytes owned by this entry for `mips::Store` accounting.
    held_bytes: Arc<AtomicU64>,
    dead: bool,
}

struct TexRegistry {
    entries: BTreeMap<u64, TexEntry>,
    next: u64,
    /// `(id, mip, slice)` where `mip == u32::MAX` denotes the pinned packed tail.
    to_map: BTreeSet<(u64, u32, u32)>,
    /// `(id, retire_after_finished, retire_after_upload)` retired without
    /// `UpdateTileMappings(NULL)` once both `GRAPHICS`/`COMPUTE` and `upload_fence` complete.
    dead: Vec<(u64, u64, u64)>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for TexRegistry {}

static TEX_REGISTRY: Mutex<TexRegistry> = Mutex::new(TexRegistry {
    entries: BTreeMap::new(),
    next: 1,
    to_map: BTreeSet::new(),
    dead: Vec::new(),
});

static TEX_PENDING: AtomicBool = AtomicBool::new(false);
static TEX_UNMAP_PENDING: AtomicBool = AtomicBool::new(false);
static HAS_LIVE_UNMAP: AtomicBool = AtomicBool::new(false);
static TEX_FALLBACK_INELIGIBLE: AtomicU64 = AtomicU64::new(0);
static TEX_SKIPPED_SMALL: AtomicU64 = AtomicU64::new(0);
static TEX_CREATE_RESERVED_FAIL: AtomicU64 = AtomicU64::new(0);
static TILE_MAP_CALLS: AtomicU64 = AtomicU64::new(0);
static TILE_MAP_BATCHES: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_BATCHES: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_DEFERRED: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_CRITICAL: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_TIGHT: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_TILES_BATCHED: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_DEAD_RECLAIMED: AtomicU64 = AtomicU64::new(0);
static LIVE_UNMAP_FIGURES_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Kill-switch for bounded 8 GB / 3 GB virtual-mip live-unmap micro-batching
/// (`LARP_SPARSE_UNMAP_BATCH=0` restores immediate-every-frame drain when `< 1.5 GiB` free).
#[inline]
fn sparse_unmap_batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_SPARSE_UNMAP_BATCH")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase()),
            Some(ref s) if matches!(s.as_str(), "0" | "off" | "false" | "no")
        );
        tracing::info!(
            on,
            "sparse: bounded virtual-mip live-unmap batching (LARP_SPARSE_UNMAP_BATCH=0 disables)"
        );
        on
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnmapTier {
    OverBudget,
    Critical,
    Tight,
    Healthy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LiveUnmapPolicy {
    tier: UnmapTier,
    allow: bool,
    max_ops: usize,
}

const LIVE_UNMAP_HEALTHY_FREE_BYTES: u64 = 1536u64 << 20;
const LIVE_UNMAP_CRITICAL_FREE_BYTES: u64 = 256u64 << 20;
const LIVE_UNMAP_CADENCE_HEALTHY: u64 = 30;
const LIVE_UNMAP_CADENCE_TIGHT: u64 = 8;
const LIVE_UNMAP_CADENCE_CRITICAL: u64 = 4;
const LIVE_UNMAP_CADENCE_OVER_BUDGET: u64 = 4;
const LIVE_UNMAP_MAX_OPS_OVER_BUDGET: usize = 512;

/// Computes whether live `mip_out` tile unmaps should execute `host.tiles_send(true, ...)`
/// this frame and how many subresources to coalesce.
///
/// Keeps fence-retired unmaps batched even under `OverBudget` (`used >= budget`,
/// `4`-frame cadence, `512`-op cap) so `Host::submit` never spams synchronous per-texture
/// `UpdateTileMappings(NULL)` calls (`NS3-2.2`).
fn live_unmap_policy(
    batch_on: bool,
    cur_frame: u64,
    last_frame: u64,
    budget_and_used: Option<(u64, u64)>,
) -> LiveUnmapPolicy {
    let elapsed = cur_frame.saturating_sub(last_frame);
    if !batch_on {
        // Even with batching disabled, keep a finite per-frame cap in Release so
        // `larp-submit` cannot stall for seconds flushing unbounded unmaps (`NS3-2.2`).
        let tight = budget_and_used
            .is_some_and(|(budget, used)| budget.saturating_sub(used) < LIVE_UNMAP_HEALTHY_FREE_BYTES);
        if tight {
            return LiveUnmapPolicy {
                tier: UnmapTier::Tight,
                allow: true,
                max_ops: if cfg!(feature = "diagnostics") {
                    usize::MAX
                } else {
                    LIVE_UNMAP_MAX_OPS_OVER_BUDGET
                },
            };
        }
        return LiveUnmapPolicy {
            tier: UnmapTier::Healthy,
            allow: elapsed >= LIVE_UNMAP_CADENCE_HEALTHY,
            max_ops: 64,
        };
    }
    let Some((budget, used)) = budget_and_used else {
        return LiveUnmapPolicy {
            tier: UnmapTier::Tight,
            allow: elapsed >= LIVE_UNMAP_CADENCE_TIGHT,
            max_ops: 128,
        };
    };
    if budget == 0 {
        return LiveUnmapPolicy {
            tier: UnmapTier::Tight,
            allow: elapsed >= LIVE_UNMAP_CADENCE_TIGHT,
            max_ops: 128,
        };
    }
    if used >= budget {
        return LiveUnmapPolicy {
            tier: UnmapTier::OverBudget,
            allow: elapsed >= LIVE_UNMAP_CADENCE_OVER_BUDGET,
            max_ops: LIVE_UNMAP_MAX_OPS_OVER_BUDGET,
        };
    }
    let free = budget.saturating_sub(used);
    if free < LIVE_UNMAP_CRITICAL_FREE_BYTES {
        LiveUnmapPolicy {
            tier: UnmapTier::Critical,
            allow: elapsed >= LIVE_UNMAP_CADENCE_CRITICAL,
            max_ops: 256,
        }
    } else if free < LIVE_UNMAP_HEALTHY_FREE_BYTES {
        LiveUnmapPolicy {
            tier: UnmapTier::Tight,
            allow: elapsed >= LIVE_UNMAP_CADENCE_TIGHT,
            max_ops: 128,
        }
    } else {
        LiveUnmapPolicy {
            tier: UnmapTier::Healthy,
            allow: elapsed >= LIVE_UNMAP_CADENCE_HEALTHY,
            max_ops: 64,
        }
    }
}

/// Applies `CardTexTilesFine` defrag backpressure onto [`live_unmap_policy`] without
/// ever collapsing `Healthy` into per-texture synchronous unmaps (`NS3-2.2`).
fn live_unmap_policy_with_defrag(
    batch_on: bool,
    cur_frame: u64,
    last_frame: u64,
    budget_and_used: Option<(u64, u64)>,
    fine_defrag: bool,
) -> LiveUnmapPolicy {
    let mut p = live_unmap_policy(batch_on, cur_frame, last_frame, budget_and_used);
    if fine_defrag && p.tier == UnmapTier::Healthy {
        p.tier = UnmapTier::Tight;
        p.allow = cur_frame.saturating_sub(last_frame) >= LIVE_UNMAP_CADENCE_TIGHT;
        p.max_ops = 128;
    }
    p
}

fn maybe_log_sparse_unmap_stats() {
    static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let prev = LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < 5_000 {
        return;
    }
    if LAST_LOG_MS
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let fine_arenas = crate::heaps::tile_arena_stats(crate::heaps::Kind::CardTexTilesFine);
    let fine_defrag_pressure =
        larp_vram::fine_tile_defrag_pressure(fine_arenas.live_tiles, fine_arenas.free_tiles);
    tracing::info!(
        batch_on = sparse_unmap_batch_enabled(),
        virtual_mips_tier = virtual_mips_tier_str(),
        tile_map_calls = TILE_MAP_CALLS.load(Ordering::Relaxed),
        tile_map_batches = TILE_MAP_BATCHES.load(Ordering::Relaxed),
        live_unmap_batches = LIVE_UNMAP_BATCHES.load(Ordering::Relaxed),
        live_unmap_tiles_batched = LIVE_UNMAP_TILES_BATCHED.load(Ordering::Relaxed),
        fine_tile_heaps_reclaimed = fine_arenas.empty_heaps_reclaimed,
        fine_tiles_live = fine_arenas.live_tiles,
        fine_tiles_free = fine_arenas.free_tiles,
        fine_defrag_pressure,
        deferred = LIVE_UNMAP_DEFERRED.load(Ordering::Relaxed),
        over_budget = LIVE_UNMAP_OVER_BUDGET.load(Ordering::Relaxed),
        critical = LIVE_UNMAP_CRITICAL.load(Ordering::Relaxed),
        tight = LIVE_UNMAP_TIGHT.load(Ordering::Relaxed),
        dead_reclaimed = LIVE_UNMAP_DEAD_RECLAIMED.load(Ordering::Relaxed),
        figures_skipped = LIVE_UNMAP_FIGURES_SKIPPED.load(Ordering::Relaxed),
        create_reserved_fail = TEX_CREATE_RESERVED_FAIL.load(Ordering::Relaxed),
        "sparse_unmap_batch: virtual mip live-unmap batching counters"
    );
}

fn tex_registry() -> std::sync::MutexGuard<'static, TexRegistry> {
    TEX_REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fast lock-free check for whether `flush_texture_tile_ops` has map or unmap work.
#[inline]
pub(crate) fn virtual_ops_pending() -> bool {
    TEX_PENDING.load(Ordering::Acquire) || TEX_UNMAP_PENDING.load(Ordering::Acquire)
}

/// Records one ineligible `Kind::InPlace` handle that fell back to placed-texture swap.
#[inline]
pub(crate) fn note_virtual_fallback_ineligible() {
    TEX_FALLBACK_INELIGIBLE.fetch_add(1, Ordering::Relaxed);
}

/// Stage 0 counters for virtual streamed mip textures (`NS3-2.2`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct VirtualTexCounters {
    pub(crate) active_handles: u64,
    pub(crate) tiles_mapped: u64,
    pub(crate) tiles_unmapped: u64,
    pub(crate) fallback_ineligible: u64,
    /// Single-mip or below-floor textures kept on 4 KiB-packed `texheap`.
    pub(crate) skipped_small: u64,
    /// Total `ID3D12CommandQueue::UpdateTileMappings` calls issued by `update_tex_ops`.
    pub(crate) tile_map_calls: u64,
    /// Total coalesced queue submission batches dispatched by `flush_texture_tile_ops`.
    pub(crate) tile_map_batches: u64,
    /// Empty `CardTexTilesFine` heaps reclaimed back to DXGI.
    pub(crate) fine_tile_heaps_reclaimed: u64,
    pub(crate) base_tiles_live: u64,
    pub(crate) base_tiles_free: u64,
    pub(crate) fine_tiles_live: u64,
    pub(crate) fine_tiles_free: u64,
    pub(crate) virtual_mips_tier: &'static str,
}

/// Snapshot of Stage 0 counters for virtual streamed mip textures.
pub(crate) fn virtual_tex_counters() -> VirtualTexCounters {
    let i = Class::StreamedMips as usize;
    let arenas = DualTileArenaStats::from_snapshots(
        crate::heaps::tile_arena_stats(crate::heaps::Kind::CardTexTilesBase),
        crate::heaps::tile_arena_stats(crate::heaps::Kind::CardTexTilesFine),
    );
    VirtualTexCounters {
        active_handles: BUFFERS[i].load(Ordering::Relaxed),
        tiles_mapped: MAPS[i].load(Ordering::Relaxed),
        tiles_unmapped: UNMAPS[i].load(Ordering::Relaxed),
        fallback_ineligible: TEX_FALLBACK_INELIGIBLE.load(Ordering::Relaxed),
        skipped_small: TEX_SKIPPED_SMALL.load(Ordering::Relaxed),
        tile_map_calls: TILE_MAP_CALLS.load(Ordering::Relaxed),
        tile_map_batches: TILE_MAP_BATCHES.load(Ordering::Relaxed),
        fine_tile_heaps_reclaimed: arenas.fine.empty_heaps_reclaimed,
        base_tiles_live: arenas.base.live_tiles,
        base_tiles_free: arenas.base.free_tiles,
        fine_tiles_live: arenas.fine.live_tiles,
        fine_tiles_free: arenas.fine.free_tiles,
        virtual_mips_tier: virtual_mips_tier_str(),
    }
}

/// Outcome of attempting to allocate a `VirtualTex` for a `Kind::InPlace` handle.
pub(crate) enum VirtualCreate {
    Created(Arc<VirtualTex>),
    /// Rejected due to below-floor size, `< min_tiles` standard 64 KiB tiles, or single-mip chain.
    SkippedSmall,
    /// Disabled, Tier < 3, hysteresis paused, unsupported format/flags, creation failure, or tile OOM.
    Fallback,
}

#[inline]
const fn tex_tile_heap_kind(arena: TexTileArena) -> crate::heaps::Kind {
    match arena {
        TexTileArena::Base => crate::heaps::Kind::CardTexTilesBase,
        TexTileArena::Fine => crate::heaps::Kind::CardTexTilesFine,
    }
}

/// Allocates `total_tiles` worth of `heaps::Tiles` from the lifetime-segregated
/// `CardTexTilesBase` (packed tails / `mip >= 3`) or `CardTexTilesFine` (`mip 0..=2`)
/// arena outside `TEX_REGISTRY`, splitting across `max_chunk_tiles` if needed (`NS3-2.2`).
fn alloc_tex_tile_runs(
    device: &ID3D12Device,
    total_tiles: u32,
    arena: TexTileArena,
) -> Option<Vec<TileRun>> {
    let heap_kind = tex_tile_heap_kind(arena);
    let max_bytes = crate::heaps::max_tile_chunk_bytes(heap_kind);
    let max_chunk_tiles = (max_bytes / TILE) as u32;
    let chunks = split_tile_chunks(total_tiles, max_chunk_tiles);
    if chunks.is_empty() {
        return None;
    }
    let mut runs = Vec::with_capacity(chunks.len());
    let mut offset_tiles = 0u32;
    for tile_count in chunks {
        let bytes = u64::from(tile_count) * TILE;
        let Some(tiles) = crate::heaps::tiles(
            device,
            heap_kind,
            Class::StreamedMips.pool(),
            bytes,
        ) else {
            REFUSED[Class::StreamedMips as usize].fetch_add(1, Ordering::Relaxed);
            return None;
        };
        runs.push(TileRun { offset_tiles, tile_count, tiles });
        offset_tiles += tile_count;
    }
    Some(runs)
}

fn query_tex_tile_plan(device: &ID3D12Device, resource: &ID3D12Resource, desc: &D3D12_RESOURCE_DESC) -> Option<TexTilePlan> {
    let mip_levels = u32::from(desc.MipLevels);
    let array_size = u32::from(desc.DepthOrArraySize);
    let mut total_tiles = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut num_tilings = 0u32;
    // SAFETY: queries tiling counts for a live reserved 2D/Array texture.
    unsafe {
        device.GetResourceTiling(
            resource,
            Some(&mut total_tiles),
            Some(&mut packed),
            Some(&mut shape),
            Some(&mut num_tilings),
            0,
            std::ptr::null_mut(),
        );
    }
    let num_tilings = num_tilings.max(mip_levels);
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); num_tilings as usize];
    let mut actual_tilings = num_tilings;
    // SAFETY: `tilings` has capacity `actual_tilings` for `GetResourceTiling`.
    unsafe {
        device.GetResourceTiling(
            resource,
            Some(&mut total_tiles),
            Some(&mut packed),
            Some(&mut shape),
            Some(&mut actual_tilings),
            0,
            tilings.as_mut_ptr(),
        );
    }
    let num_standard_mips = u32::from(packed.NumStandardMips);
    let num_packed_mips = u32::from(packed.NumPackedMips);
    let mut standard = Vec::with_capacity(num_standard_mips as usize);
    for mip in 0..num_standard_mips {
        let t = tilings.get(mip as usize)?;
        let height_in_tiles = u32::from(t.HeightInTiles);
        let depth_in_tiles = u32::from(t.DepthInTiles.max(1));
        let tile_count = t.WidthInTiles.checked_mul(height_in_tiles)?.checked_mul(depth_in_tiles)?;
        standard.push(StandardMipTiling {
            width_in_tiles: t.WidthInTiles,
            height_in_tiles,
            tile_count,
        });
    }
    let plan = TexTilePlan {
        mip_levels,
        array_size,
        num_standard_mips,
        num_packed_mips,
        num_tiles_for_packed: packed.NumTilesForPackedMips,
        standard,
    };
    validate_tex_tile_plan(&plan).then_some(plan)
}

/// Persistent `CreateReservedResource` virtual 2D/Array texture backing one `Kind::InPlace` handle.
pub(crate) struct VirtualTex {
    id: u64,
    resource: ID3D12Resource,
    desc: D3D12_RESOURCE_DESC,
    num_standard_mips: u32,
    array_size: u32,
    has_packed: bool,
    /// Lock-free mirror of tile bytes currently owned in `TEX_REGISTRY`.
    held_bytes: Arc<AtomicU64>,
    /// Count of queued `mips::pending_virtual_ops` targeting this shell (`BNT-145`).
    pending_ops: std::sync::atomic::AtomicU32,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for VirtualTex {}
// SAFETY: as above.
unsafe impl Sync for VirtualTex {}

impl VirtualTex {
    /// Creates a reserved 64 KiB-tiled 2D/Array texture (`D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE`)
    /// with its packed mip tail pinned and initial standard mips `[initial_first, num_standard_mips)`
    /// allocated and queued for mapping on `GRAPHICS`. Returns [`VirtualCreate::SkippedSmall`] for
    /// single-mip, `< 256 KiB`, or `< 4` standard-tile textures so they stay on 4 KiB-packed `texheap`.
    pub(crate) fn try_new(desc: &D3D12_RESOURCE_DESC, initial_first: u32) -> VirtualCreate {
        let policy = virtual_mips_policy();
        if !policy.enabled {
            return VirtualCreate::Fallback;
        }
        if policy.headroom_hysteresis && !mid_admit_allowed_now() {
            return VirtualCreate::Fallback;
        }
        let Some(host) = crate::host::host() else {
            return VirtualCreate::Fallback;
        };
        let t = tier(&host.device);
        match classify_virtual_mip_candidate_with_floor(
            desc,
            true,
            false,
            false,
            true,
            t,
            true,
            policy.min_bytes,
        ) {
            VirtualCandidate::Eligible => {}
            VirtualCandidate::SkippedSmall => {
                TEX_SKIPPED_SMALL.fetch_add(1, Ordering::Relaxed);
                return VirtualCreate::SkippedSmall;
            }
            VirtualCandidate::Ineligible => return VirtualCreate::Fallback,
        }
        let vdesc = virtual_tex_desc(desc);
        let copy_eligible = crate::resource::copy_queue_eligible(&vdesc);
        let initial_state = if copy_eligible {
            D3D12_RESOURCE_STATE_COMMON
        } else {
            D3D12_RESOURCE_STATE_COPY_DEST
        };
        let initial_layout = if copy_eligible {
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COMMON
        } else {
            windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_LAYOUT_COPY_DEST
        };
        let mut made: Option<ID3D12Resource> = None;
        // Prefer Enhanced-Barrier-native `CreateReservedResource2` so `VirtualTex` never
        // triggers legacy/enhanced interop `id=1350`; fall back to legacy `CreateReservedResource`.
        // SAFETY: valid reserved 2D/Array texture desc in `COMMON` (when copy-queue eligible) or `COPY_DEST`.
        let hr = if let Some(device10) = host.device10() {
            unsafe {
                device10.CreateReservedResource2(&vdesc, initial_layout, None, None, None, &mut made)
            }
        } else {
            unsafe {
                host.device
                    .CreateReservedResource(&vdesc, initial_state, None, &mut made)
            }
        };
        let Some(resource) = hr.as_ref().ok().and(made) else {
            TEX_CREATE_RESERVED_FAIL.fetch_add(1, Ordering::Relaxed);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    error = ?hr.err(),
                    width = vdesc.Width,
                    height = vdesc.Height,
                    mips = vdesc.MipLevels,
                    format = vdesc.Format.0,
                    array = vdesc.DepthOrArraySize,
                    flags = vdesc.Flags.0,
                    layout = vdesc.Layout.0,
                    "sparse: CreateReservedResource for virtual mip texture failed; falling back to placed swaps (said once)"
                );
            });
            return VirtualCreate::Fallback;
        };
        let Some(plan) = query_tex_tile_plan(&host.device, &resource, &vdesc) else {
            return VirtualCreate::Fallback;
        };
        if !virtual_mip_plan_large_enough(&plan, policy.min_tiles) {
            TEX_SKIPPED_SMALL.fetch_add(1, Ordering::Relaxed);
            return VirtualCreate::SkippedSmall;
        }
        // Allocate packed mip tails (`CardTexTilesBase`) + initial standard mips
        // (`CardTexTilesFine` for `mip 0..2`, `CardTexTilesBase` for `mip >= 3`) outside `TEX_REGISTRY`.
        let mut packed_allocs = Vec::new();
        let mut held_bytes = 0u64;
        if plan.num_packed_mips > 0 {
            let tail_arena = classify_tex_tile_arena(true, plan.num_standard_mips);
            packed_allocs.reserve(plan.array_size as usize);
            for slice in 0..plan.array_size {
                let Some(runs) = alloc_tex_tile_runs(&host.device, plan.num_tiles_for_packed, tail_arena) else {
                    return VirtualCreate::Fallback;
                };
                held_bytes += u64::from(plan.num_tiles_for_packed) * TILE;
                packed_allocs.push((slice, runs));
            }
        }
        let mut standard_allocs = BTreeMap::new();
        for (mip, slice) in standard_mip_keys(initial_first, plan.num_standard_mips, plan.array_size) {
            let st = plan.standard[mip as usize];
            let arena = classify_tex_tile_arena(false, mip);
            let Some(runs) = alloc_tex_tile_runs(&host.device, st.tile_count, arena) else {
                return VirtualCreate::Fallback;
            };
            held_bytes += u64::from(st.tile_count) * TILE;
            standard_allocs.insert(
                (mip, slice),
                SubTileState {
                    width_in_tiles: st.width_in_tiles,
                    runs,
                    mapped: false,
                    unmap_after_finished: None,
                    unmap_after_upload: 0,
                },
            );
        }
        let has_packed = plan.num_packed_mips > 0;
        let num_standard_mips = plan.num_standard_mips;
        let array_size = plan.array_size;
        let held_counter = Arc::new(AtomicU64::new(held_bytes));
        let id = {
            let mut r = tex_registry();
            let id = r.next;
            r.next = r.next.wrapping_add(1).max(1);
            if has_packed {
                r.to_map.insert((id, u32::MAX, 0));
            }
            for &(mip, slice) in standard_allocs.keys() {
                r.to_map.insert((id, mip, slice));
            }
            r.entries.insert(
                id,
                TexEntry {
                    resource: resource.clone(),
                    plan,
                    packed: packed_allocs,
                    packed_mapped: !has_packed,
                    standard: standard_allocs,
                    held_bytes: held_counter.clone(),
                    dead: false,
                },
            );
            if !r.to_map.is_empty() {
                TEX_PENDING.store(true, Ordering::Release);
            }
            id
        };
        let cls = Class::StreamedMips as usize;
        BUFFERS[cls].fetch_add(1, Ordering::Relaxed);
        HELD[cls].fetch_add(held_bytes, Ordering::Relaxed);
        VirtualCreate::Created(Arc::new(VirtualTex {
            id,
            resource,
            desc: vdesc,
            num_standard_mips,
            array_size,
            has_packed,
            held_bytes: held_counter,
            pending_ops: std::sync::atomic::AtomicU32::new(0),
        }))
    }

    #[inline]
    pub(crate) fn begin_pending_op(&self) {
        self.pending_ops.fetch_add(1, Ordering::AcqRel);
    }

    #[inline]
    pub(crate) fn end_pending_op(&self) {
        let prev = self.pending_ops.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "VirtualTex pending_ops underflow");
    }

    #[inline]
    pub(crate) fn has_pending_op(&self) -> bool {
        self.pending_ops.load(Ordering::Acquire) > 0
    }

    /// Lock-free tile byte count currently owned by this virtual texture for `mips::Store`.
    #[inline]
    pub(crate) fn held_bytes(&self) -> u64 {
        self.held_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn resource(&self) -> &ID3D12Resource {
        &self.resource
    }

    #[inline]
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    #[inline]
    pub(crate) fn num_standard_mips(&self) -> u32 {
        self.num_standard_mips
    }

    /// Ensures standard mips `[first, num_standard_mips)` across all slices have
    /// tile backing allocated and queued for mapping; cancels any pending unmaps on them.
    pub(crate) fn ensure_resident(&self, first: u32) -> bool {
        let Some(host) = crate::host::host() else { return false };
        let wanted = standard_mip_keys(first, self.num_standard_mips, self.array_size);
        if wanted.is_empty() {
            return true;
        }
        let mut stash: Vec<((u32, u32), u32, u32, Vec<TileRun>)> = Vec::new();
        loop {
            let missing: Vec<(u32, u32, u32, u32)> = {
                let mut r = tex_registry();
                let TexRegistry { entries, to_map, .. } = &mut *r;
                let Some(entry) = entries.get_mut(&self.id) else {
                    drop(r);
                    drop(stash);
                    return false;
                };
                // First cancel pending unmaps on any already-held wanted subresources.
                let mut need = Vec::new();
                for &(mip, slice) in &wanted {
                    if let Some(sub) = entry.standard.get_mut(&(mip, slice)) {
                        sub.unmap_after_finished = None;
                        sub.unmap_after_upload = 0;
                    } else if !stash.iter().any(|&(k, ..)| k == (mip, slice)) {
                        let st = entry.plan.standard[mip as usize];
                        need.push((mip, slice, st.width_in_tiles, st.tile_count));
                    }
                }
                if need.is_empty() {
                    let mut added_bytes = 0u64;
                    let mut added_map = false;
                    for (key, width_in_tiles, tile_count, runs) in stash {
                        if !entry.standard.contains_key(&key) {
                            entry.standard.insert(
                                key,
                                SubTileState {
                                    width_in_tiles,
                                    runs,
                                    mapped: false,
                                    unmap_after_finished: None,
                                    unmap_after_upload: 0,
                                },
                            );
                            to_map.insert((self.id, key.0, key.1));
                            added_bytes += u64::from(tile_count) * TILE;
                            added_map = true;
                        }
                    }
                    if added_map {
                        TEX_PENDING.store(true, Ordering::Release);
                    }
                    if added_bytes > 0 {
                        entry.held_bytes.fetch_add(added_bytes, Ordering::Relaxed);
                        HELD[Class::StreamedMips as usize].fetch_add(added_bytes, Ordering::Relaxed);
                    }
                    return true;
                }
                need
            };
            // Allocate missing tile runs strictly outside `TEX_REGISTRY`, routed by mip lifetime.
            for (mip, slice, width_in_tiles, tile_count) in missing {
                let arena = classify_tex_tile_arena(false, mip);
                let Some(runs) = alloc_tex_tile_runs(&host.device, tile_count, arena) else {
                    drop(stash);
                    return false;
                };
                stash.push(((mip, slice), width_in_tiles, tile_count, runs));
            }
        }
    }

    /// Schedules standard mips `< keep_from` for unmapping after `after_finished`
    /// (`u64::MAX` keeps them held until [`Self::arm_unmap_after`] stamps the GPU retirement fence).
    pub(crate) fn schedule_unmap_before(&self, keep_from: u32, after_finished: u64) {
        let after_up = if after_finished != u64::MAX {
            crate::host::host().map_or(0, |h| h.upload_queued())
        } else {
            0
        };
        let mut freed_bytes = 0u64;
        let mut dropped_runs = Vec::new();
        let mut pending_unmap = false;
        {
            let mut r = tex_registry();
            let TexRegistry { entries, to_map, .. } = &mut *r;
            let Some(entry) = entries.get_mut(&self.id) else { return };
            let limit = keep_from.min(entry.plan.num_standard_mips);
            let mut remove_unmapped = Vec::new();
            for (&(mip, slice), sub) in &mut entry.standard {
                if mip >= limit {
                    continue;
                }
                if sub.mapped {
                    sub.unmap_after_finished = Some(match sub.unmap_after_finished {
                        Some(prev) if prev != u64::MAX && after_finished != u64::MAX => {
                            prev.max(after_finished)
                        }
                        _ => after_finished,
                    });
                    if after_finished != u64::MAX {
                        sub.unmap_after_upload = sub.unmap_after_upload.max(after_up);
                        pending_unmap = true;
                    }
                } else {
                    remove_unmapped.push((mip, slice));
                }
            }
            for key in remove_unmapped {
                if let Some(sub) = entry.standard.remove(&key) {
                    to_map.remove(&(self.id, key.0, key.1));
                    let tiles: u32 = sub.runs.iter().map(|run| run.tile_count).sum();
                    freed_bytes += u64::from(tiles) * TILE;
                    dropped_runs.push(sub.runs);
                }
            }
            if freed_bytes > 0 {
                entry.held_bytes.fetch_sub(freed_bytes, Ordering::Relaxed);
            }
            if pending_unmap {
                HAS_LIVE_UNMAP.store(true, Ordering::Release);
                TEX_UNMAP_PENDING.store(true, Ordering::Release);
            }
        }
        if freed_bytes > 0 {
            HELD[Class::StreamedMips as usize].fetch_sub(freed_bytes, Ordering::Relaxed);
        }
        drop(dropped_runs);
    }

    /// Arms previously deferred (`u64::MAX`) unmaps on standard mips `< keep_from`
    /// so they execute strictly once `host::finished() >= after_finished`.
    pub(crate) fn arm_unmap_after(&self, keep_from: u32, after_finished: u64) {
        let after_up = crate::host::host().map_or(0, |h| h.upload_queued());
        let mut armed = false;
        {
            let mut r = tex_registry();
            let Some(entry) = r.entries.get_mut(&self.id) else { return };
            let limit = keep_from.min(entry.plan.num_standard_mips);
            for (&(mip, _), sub) in &mut entry.standard {
                if mip < limit && sub.mapped && sub.unmap_after_finished == Some(u64::MAX) {
                    sub.unmap_after_finished = Some(after_finished);
                    sub.unmap_after_upload = sub.unmap_after_upload.max(after_up);
                    armed = true;
                }
            }
            if armed {
                HAS_LIVE_UNMAP.store(true, Ordering::Release);
                TEX_UNMAP_PENDING.store(true, Ordering::Release);
            }
        }
    }

    /// Returns `true` iff the pinned packed tail (if any) and every standard mip in
    /// `[first, num_standard_mips)` across all slices are currently mapped on the GPU queue.
    pub(crate) fn range_mapped(&self, first: u32) -> bool {
        let r = tex_registry();
        let Some(entry) = r.entries.get(&self.id) else { return false };
        if self.has_packed && !entry.packed_mapped {
            return false;
        }
        for mip in first..self.num_standard_mips {
            for slice in 0..self.array_size {
                if !entry.standard.get(&(mip, slice)).is_some_and(|s| s.mapped) {
                    return false;
                }
            }
        }
        true
    }

    /// Returns `true` iff this entry is alive, its packed tail (if any) is mapped, and
    /// every standard mip in `[first, num_standard_mips)` across all slices is mapped
    /// with no unmap scheduled (safe for zero-read `mips::Store` checkout).
    pub(crate) fn all_standard_held(&self, first: u32) -> bool {
        let r = tex_registry();
        let Some(entry) = r.entries.get(&self.id) else { return false };
        if entry.dead || (self.has_packed && !entry.packed_mapped) {
            return false;
        }
        for mip in first..self.num_standard_mips {
            for slice in 0..self.array_size {
                if !entry
                    .standard
                    .get(&(mip, slice))
                    .is_some_and(|s| s.mapped && s.unmap_after_finished.is_none())
                {
                    return false;
                }
            }
        }
        true
    }
}

impl Drop for VirtualTex {
    fn drop(&mut self) {
        let mut freed_bytes = 0u64;
        let mut dropped_runs = Vec::new();
        let ended = {
            let mut r = tex_registry();
            let TexRegistry { entries, to_map, dead, .. } = &mut *r;
            let Some(entry) = entries.get_mut(&self.id) else { return };
            // Drop unmapped standard mips immediately; defer mapped ones + packed tail.
            let unmapped: Vec<(u32, u32)> = entry
                .standard
                .iter()
                .filter(|(_, s)| !s.mapped)
                .map(|(&k, _)| k)
                .collect();
            for k in unmapped {
                to_map.remove(&(self.id, k.0, k.1));
                if let Some(sub) = entry.standard.remove(&k) {
                    let tiles: u32 = sub.runs.iter().map(|run| run.tile_count).sum();
                    freed_bytes += u64::from(tiles) * TILE;
                    dropped_runs.push(sub.runs);
                }
            }
            if !entry.packed_mapped {
                to_map.remove(&(self.id, u32::MAX, 0));
                for (_, runs) in std::mem::take(&mut entry.packed) {
                    let tiles: u32 = runs.iter().map(|run| run.tile_count).sum();
                    freed_bytes += u64::from(tiles) * TILE;
                    dropped_runs.push(runs);
                }
                entry.packed_mapped = true;
            }
            if freed_bytes > 0 {
                entry.held_bytes.fetch_sub(freed_bytes, Ordering::Relaxed);
            }
            if entry.standard.is_empty() && entry.packed.is_empty() {
                BUFFERS[Class::StreamedMips as usize].fetch_sub(1, Ordering::Relaxed);
                entries.remove(&self.id).map(|e| e.resource)
            } else {
                let after_fin = crate::host::started().saturating_add(1);
                let after_up = crate::host::host().map_or(0, |h| h.upload_queued());
                entry.dead = true;
                dead.push((self.id, after_fin, after_up));
                TEX_UNMAP_PENDING.store(true, Ordering::Release);
                None
            }
        };
        if freed_bytes > 0 {
            HELD[Class::StreamedMips as usize].fetch_sub(freed_bytes, Ordering::Relaxed);
        }
        drop(dropped_runs);
        if let Some(resource) = ended {
            crate::host::retire_release(0, resource);
        }
    }
}

/// Coalesced single-lock flush for pending virtual-texture tile maps and fence-retired
/// live `mip_out` unmaps (`NS3-2.2`):
/// - Reclaims dead `VirtualTex` entries off-thread without `UpdateTileMappings(NULL)`.
/// - Batches live unmaps even under `OverBudget` (`4`-frame cadence, `512`-op cap) so
///   `Host::submit` never spams synchronous per-texture unmaps.
/// - Dispatches unmaps first (signaling `tiles_fence`), then maps via `send_virtual_tex_maps`
///   (waiting on `tiles_fence` on `stream_copy_queue`), counting each queue dispatch in
///   `TILE_MAP_BATCHES`.
pub(crate) fn flush_texture_tile_ops(host: &crate::host::Host) {
    flush_texture_tile_ops_inner(host, true);
}

/// Drains virtual texture tile maps and defers live `mip_out` unmaps to
/// end-of-frame ([`flush_texture_tile_ops`]) so mid-frame submissions never
/// stall on `host.tiles_send(true, ...)` (`NS3-2.2`).
#[inline]
pub(crate) fn flush_texture_tile_maps_only(host: &crate::host::Host) {
    flush_texture_tile_ops_inner(host, false);
}

fn flush_texture_tile_ops_inner(host: &crate::host::Host, allow_eof_unmaps: bool) {
    let want_maps = TEX_PENDING.load(Ordering::Acquire);
    let want_unmaps = TEX_UNMAP_PENDING.load(Ordering::Acquire);
    if !want_maps && !want_unmaps {
        return;
    }
    static LAST_TEX_UNMAP_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let batch_on = sparse_unmap_batch_enabled();
    let cur_frame = crate::frame::current();
    let last_frame = LAST_TEX_UNMAP_FRAME.load(Ordering::Relaxed);
    let has_live = allow_eof_unmaps && want_unmaps && HAS_LIVE_UNMAP.load(Ordering::Acquire);
    let policy = if has_live {
        let fine_stats = crate::heaps::tile_arena_stats(crate::heaps::Kind::CardTexTilesFine);
        let fine_defrag =
            larp_vram::fine_tile_defrag_pressure(fine_stats.live_tiles, fine_stats.free_tiles);
        let fig = crate::cardmem::cached_figures().map(|f| (f.budget, f.used));
        if fig.is_none() {
            LIVE_UNMAP_FIGURES_SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        live_unmap_policy_with_defrag(batch_on, cur_frame, last_frame, fig, fine_defrag)
    } else {
        LiveUnmapPolicy {
            tier: UnmapTier::Healthy,
            allow: false,
            max_ops: 0,
        }
    };
    if has_live && !policy.allow {
        LIVE_UNMAP_DEFERRED.fetch_add(1, Ordering::Relaxed);
    }
    let allow_live_unmap = has_live && policy.allow;
    let max_live_unmaps = policy.max_ops;
    let finished = crate::host::finished();
    let mut maps = Vec::new();
    let mut mapped_tiles = 0u64;
    let mut unmaps = Vec::new();
    let mut live_back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut dead_resources: Vec<ID3D12Resource> = Vec::new();
    let mut dead_back: Vec<crate::heaps::Tiles> = Vec::new();
    let mut unmapped_tiles = 0u64;
    let mut dead_reclaimed_tiles = 0u64;
    let mut freed_bytes = 0u64;
    let mut ops_budget_used = 0usize;
    {
        let mut r = tex_registry();
        let TexRegistry { entries, to_map, dead, .. } = &mut *r;

        // 1. Collect all queued tile maps under the same lock acquisition.
        if want_maps {
            for (id, mip, slice) in std::mem::take(to_map) {
                let Some(e) = entries.get_mut(&id) else { continue };
                if e.dead {
                    continue;
                }
                if mip == u32::MAX {
                    if e.packed_mapped {
                        continue;
                    }
                    e.packed_mapped = true;
                    for &(s, ref runs) in &e.packed {
                        let sub = e.plan.subresource(e.plan.num_standard_mips, s);
                        for run in runs {
                            maps.push(TexOp {
                                resource: e.resource.clone(),
                                subresource: sub,
                                x: run.offset_tiles,
                                y: 0,
                                tiles: run.tile_count,
                                heap: Some((run.tiles.heap().clone(), (run.tiles.at() / TILE) as u32)),
                            });
                            mapped_tiles += u64::from(run.tile_count);
                        }
                    }
                } else {
                    let Some(sub_state) = e.standard.get_mut(&(mip, slice)) else { continue };
                    if sub_state.mapped {
                        continue;
                    }
                    sub_state.mapped = true;
                    let sub = e.plan.subresource(mip, slice);
                    let width = sub_state.width_in_tiles;
                    for run in &sub_state.runs {
                        let coord = tile_start_coord(sub, width, run.offset_tiles);
                        maps.push(TexOp {
                            resource: e.resource.clone(),
                            subresource: sub,
                            x: coord.X,
                            y: coord.Y,
                            tiles: run.tile_count,
                            heap: Some((run.tiles.heap().clone(), (run.tiles.at() / TILE) as u32)),
                        });
                        mapped_tiles += u64::from(run.tile_count);
                    }
                }
            }
            TEX_PENDING.store(!to_map.is_empty(), Ordering::Release);
        }

        // 2. Reclaim retired dead entries & drain coalesced live `mip_out` unmaps.
        if want_unmaps {
            let mut still_live = false;
            let mut keep_dead = Vec::new();
            for (id, after_fin, after_up) in std::mem::take(dead) {
                let ready = finished >= after_fin
                    && (after_up == 0 || crate::host::upload_fence_completed(after_up));
                if !ready {
                    keep_dead.push((id, after_fin, after_up));
                    continue;
                }
                let Some(entry) = entries.remove(&id) else { continue };
                let mut entry_freed = 0u64;
                for (_, runs) in entry.packed {
                    for run in runs {
                        dead_reclaimed_tiles += u64::from(run.tile_count);
                        entry_freed += u64::from(run.tile_count) * TILE;
                        dead_back.push(run.tiles);
                    }
                }
                for (_, sub_state) in entry.standard {
                    for run in sub_state.runs {
                        dead_reclaimed_tiles += u64::from(run.tile_count);
                        entry_freed += u64::from(run.tile_count) * TILE;
                        dead_back.push(run.tiles);
                    }
                }
                if entry_freed > 0 {
                    entry.held_bytes.fetch_sub(entry_freed, Ordering::Relaxed);
                    freed_bytes += entry_freed;
                }
                BUFFERS[Class::StreamedMips as usize].fetch_sub(1, Ordering::Relaxed);
                dead_resources.push(entry.resource);
            }
            *dead = keep_dead;

            if allow_live_unmap {
                for entry in entries.values_mut().filter(|e| !e.dead) {
                    let mut ready_keys = Vec::new();
                    for (&k, sub) in &entry.standard {
                        if let Some(after) = sub.unmap_after_finished {
                            if live_unmap_ready(
                                finished,
                                after,
                                sub.unmap_after_upload,
                                crate::host::upload_fence_completed,
                            ) {
                                if ops_budget_used < max_live_unmaps {
                                    ready_keys.push(k);
                                    ops_budget_used += 1;
                                } else {
                                    still_live = true;
                                }
                            } else {
                                still_live = true;
                            }
                        }
                    }
                    let mut entry_freed = 0u64;
                    for (mip, slice) in ready_keys {
                        if let Some(sub_state) = entry.standard.remove(&(mip, slice)) {
                            let sub = entry.plan.subresource(mip, slice);
                            let width = sub_state.width_in_tiles;
                            for run in sub_state.runs {
                                let coord = tile_start_coord(sub, width, run.offset_tiles);
                                unmaps.push(TexOp {
                                    resource: entry.resource.clone(),
                                    subresource: sub,
                                    x: coord.X,
                                    y: coord.Y,
                                    tiles: run.tile_count,
                                    heap: None,
                                });
                                unmapped_tiles += u64::from(run.tile_count);
                                entry_freed += u64::from(run.tile_count) * TILE;
                                live_back.push(run.tiles);
                            }
                        }
                    }
                    if entry_freed > 0 {
                        entry.held_bytes.fetch_sub(entry_freed, Ordering::Relaxed);
                        freed_bytes += entry_freed;
                    }
                }
            } else if has_live {
                still_live = true;
            }
            HAS_LIVE_UNMAP.store(still_live, Ordering::Release);
            TEX_UNMAP_PENDING.store(still_live || !dead.is_empty(), Ordering::Release);
        }
    }
    if freed_bytes > 0 {
        HELD[Class::StreamedMips as usize].fetch_sub(freed_bytes, Ordering::Relaxed);
    }
    if !dead_resources.is_empty() || !dead_back.is_empty() {
        struct DeadVirtualBatch {
            _resources: Vec<ID3D12Resource>,
            _tiles: Vec<crate::heaps::Tiles>,
        }
        crate::host::retire_release(
            0,
            DeadVirtualBatch {
                _resources: dead_resources,
                _tiles: dead_back,
            },
        );
    }
    if dead_reclaimed_tiles > 0 {
        LIVE_UNMAP_DEAD_RECLAIMED.fetch_add(dead_reclaimed_tiles, Ordering::Relaxed);
        UNMAPS[Class::StreamedMips as usize].fetch_add(dead_reclaimed_tiles, Ordering::Relaxed);
    }
    // Dispatch batched unmaps BEFORE maps so `send_virtual_tex_maps` on `stream_copy_queue`
    // waits on the fresh `tiles_fence` value from `geometry_tiles_sent()`.
    let mut unmaps_tiles_target = 0u64;
    if !unmaps.is_empty() {
        LAST_TEX_UNMAP_FRAME.store(cur_frame, Ordering::Relaxed);
        LIVE_UNMAP_BATCHES.fetch_add(1, Ordering::Relaxed);
        TILE_MAP_BATCHES.fetch_add(1, Ordering::Relaxed);
        LIVE_UNMAP_TILES_BATCHED.fetch_add(unmapped_tiles, Ordering::Relaxed);
        match policy.tier {
            UnmapTier::OverBudget => LIVE_UNMAP_OVER_BUDGET.fetch_add(1, Ordering::Relaxed),
            UnmapTier::Critical => LIVE_UNMAP_CRITICAL.fetch_add(1, Ordering::Relaxed),
            UnmapTier::Tight => LIVE_UNMAP_TIGHT.fetch_add(1, Ordering::Relaxed),
            UnmapTier::Healthy => 0,
        };
        host.tiles_send_after_uploads(true, |queue| update_tex_ops(queue, &mut unmaps));
        host.geometry_tiles_sent();
        unmaps_tiles_target = host.tiles_sent_value();
        UNMAPS[Class::StreamedMips as usize].fetch_add(unmapped_tiles, Ordering::Relaxed);
    }
    if !maps.is_empty() {
        TILE_MAP_BATCHES.fetch_add(1, Ordering::Relaxed);
        host.send_virtual_tex_maps(maps);
        MAPS[Class::StreamedMips as usize].fetch_add(mapped_tiles, Ordering::Relaxed);
    }
    if !live_back.is_empty() {
        if unmaps_tiles_target != 0 {
            crate::host::retire_release_behind_tiles(unmaps_tiles_target, false, live_back);
        } else {
            crate::host::retire_release(0, live_back);
        }
    }
    if want_unmaps {
        maybe_log_sparse_unmap_stats();
    }
}

/// Pure coalescing step for contiguous tile ranges within one `(resource, heap)`
/// `UpdateTileMappings` group (`NS3-2.2`), unit-testable without D3D12 COM objects.
#[inline]
fn can_merge_tex_range(
    last_subresource: u32,
    last_y: u32,
    last_x: u32,
    last_num_tiles: u32,
    last_heap_off: u32,
    subresource: u32,
    y: u32,
    x: u32,
    is_map: bool,
    heap_off: u32,
) -> bool {
    let res_contig =
        last_subresource == subresource && last_y == y && last_x.checked_add(last_num_tiles) == Some(x);
    let heap_contig = !is_map || last_heap_off.checked_add(last_num_tiles) == Some(heap_off);
    res_contig && heap_contig
}

/// Issues coalesced `ID3D12CommandQueue::UpdateTileMappings` for virtual texture ops.
pub(crate) fn update_tex_ops(queue: &ID3D12CommandQueue, ops: &mut [TexOp]) {
    let key = |o: &TexOp| {
        (
            o.resource.as_raw() as usize,
            o.heap.as_ref().map_or(0, |h| h.0.as_raw() as usize),
        )
    };
    ops.sort_by_key(|o| (key(o), o.subresource, o.y, o.x));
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
                can_merge_tex_range(
                    last_coord.Subresource,
                    last_coord.Y,
                    last_coord.X,
                    last_size.NumTiles,
                    last_off,
                    o.subresource,
                    o.y,
                    o.x,
                    o.heap.is_some(),
                    heap_off,
                )
            } else {
                false
            };
            if merge {
                sizes.last_mut().unwrap().NumTiles += o.tiles;
                *counts.last_mut().unwrap() += o.tiles;
            } else {
                coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                    X: o.x,
                    Y: o.y,
                    Z: 0,
                    Subresource: o.subresource,
                });
                sizes.push(D3D12_TILE_REGION_SIZE {
                    NumTiles: o.tiles,
                    UseBox: false.into(),
                    ..Default::default()
                });
                flags.push(if o.heap.is_some() {
                    D3D12_TILE_RANGE_FLAG_NONE
                } else {
                    D3D12_TILE_RANGE_FLAG_NULL
                });
                offsets.push(heap_off);
                counts.push(o.tiles);
            }
        }
        let n = coords.len() as u32;
        TILE_MAP_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: live queue, reserved texture, heap (when mapping), and matching slices of length `n`.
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
const MOVE_MOST: u64 = 4 << 20;
const MOVE_SLACK: u64 = 48 << 20;
const MOVE_SLACK_ULTRA_LOW: u64 = 16 << 20;
const MOVE_SPARSE_MILLI: u64 = 750;
/// On tight `<= 8.5 GiB` DXR GPUs over target (`4K PortWatch` `8 MiB` geom heaps
/// with `1 MiB` chunks averaging `78.2%` full), drain up to `7/8` (`87.5%`) full
/// heaps every 2 frames so ~150-200 MiB of fragmented slack packs promptly.
const MOVE_SPARSE_MILLI_TIGHT_OVER: u64 = 875;
const MOVE_EVERY: u64 = 16;
const MOVE_EVERY_ULTRA_LOW: u64 = 4;
const MOVE_EVERY_TIGHT_OVER: u64 = 2;
const MOVE_MOST_REFUSED: usize = 16;
const MOVE_REST_US: u64 = 5_000_000;

static MOVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn moved() -> [u64; 2] {
    [MOVED[0].load(Ordering::Relaxed), MOVED[1].load(Ordering::Relaxed)]
}

#[cfg(test)]
fn move_from(heaps: &[(usize, u64, u64)], card_over: bool, ultra_low: bool) -> Option<Vec<(usize, u64)>> {
    move_from_ex(heaps, card_over, ultra_low, false)
}

fn move_from_ex(
    heaps: &[(usize, u64, u64)],
    card_over: bool,
    ultra_low: bool,
    tight_dxr: bool,
) -> Option<Vec<(usize, u64)>> {
    let (free, size) = heaps
        .iter()
        .fold((0u64, 0u64), |(f, s), &(_, free, size)| (f + free, s + size));
    let tight_over = card_over && tight_dxr;
    let slack = if card_over && (ultra_low || tight_dxr) {
        MOVE_SLACK_ULTRA_LOW
    } else {
        MOVE_SLACK
    };
    let sparse_milli = if tight_over {
        MOVE_SPARSE_MILLI_TIGHT_OVER
    } else {
        MOVE_SPARSE_MILLI
    };
    if free < slack || (!card_over && free * 4 < size) {
        return None;
    }
    let from: Vec<(usize, u64)> = heaps
        .iter()
        .filter(|&&(_, free, size)| free < size && (size - free) * 1000 <= size * sparse_milli)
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
        // `self.scratch` was just mapped onto reused `CREATE_NOT_ZEROED`
        // `Kind::CardGeometry` tiles from `heaps::tiles_fuller`. Issue an
        // aliasing/full barrier BEFORE writing `self.scratch` (and again after
        // so writes flush before `UpdateTileMappings` remaps `m.resource`).
        crate::barriers::aliasing_enhanced(list);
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

fn compaction_due_ex(
    enabled: bool,
    fg_active: bool,
    cur_frame: u64,
    last_frame: u64,
    now_us: u64,
    resume_us: u64,
    card_over: bool,
    ultra_low: bool,
    tight_dxr: bool,
) -> bool {
    if !enabled || (fg_active && !card_over) || now_us < resume_us {
        return false;
    }
    let every = if card_over && tight_dxr {
        MOVE_EVERY_TIGHT_OVER
    } else if ultra_low && card_over {
        MOVE_EVERY_ULTRA_LOW
    } else {
        MOVE_EVERY
    };
    last_frame == u64::MAX || cur_frame.saturating_sub(last_frame) >= every
}

#[cfg(test)]
fn compaction_due(
    enabled: bool,
    fg_active: bool,
    cur_frame: u64,
    last_frame: u64,
    now_us: u64,
    resume_us: u64,
    card_over: bool,
    ultra_low: bool,
) -> bool {
    compaction_due_ex(
        enabled,
        fg_active,
        cur_frame,
        last_frame,
        now_us,
        resume_us,
        card_over,
        ultra_low,
        false,
    )
}

/// Picks up to [`MOVE_MOST`] of mapped `Class::Geometry` chunks from fragmented
/// heaps into strictly fuller existing `Kind::CardGeometry` heaps (`#5692`).
/// Throttled to once every [`MOVE_EVERY`] frames ([`MOVE_EVERY_ULTRA_LOW`] with
/// [`MOVE_SLACK_ULTRA_LOW`] when `ultra_low_vram` exceeds `target`) and paused
/// while frame generation is active unless VRAM usage exceeds `target`.
pub(crate) fn moves() -> Option<Moves> {
    if !crate::compact::chunks() {
        return None;
    }
    let (card_over, ultra_low) = crate::cardmem::cached_figures()
        .map_or((false, false), |f| {
            (
                f.used > f.target(),
                crate::texheap::is_ultra_low_vram_budget(f.budget),
            )
        });
    let tight_vram = crate::heaps::is_tight_vram();
    let fg_active = crate::dlssfg::any_fg_active();
    let cur_frame = crate::frame::current();
    let now_us = crate::host::now_us();
    static LAST_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static RESUME_US: AtomicU64 = AtomicU64::new(0);
    static ULTRA_LOW_FAST_LOGGED: AtomicBool = AtomicBool::new(false);
    static TIGHT_FAST_LOGGED: AtomicBool = AtomicBool::new(false);
    let last_frame = LAST_FRAME.load(Ordering::Relaxed);
    if !compaction_due_ex(
        true,
        fg_active,
        cur_frame,
        last_frame,
        now_us,
        RESUME_US.load(Ordering::Relaxed),
        card_over,
        ultra_low,
        tight_vram,
    ) {
        return None;
    }
    if LAST_FRAME
        .compare_exchange(last_frame, cur_frame, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return None;
    }
    if tight_vram && card_over && !TIGHT_FAST_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            move_every = MOVE_EVERY_TIGHT_OVER,
            move_slack_mb = MOVE_SLACK_ULTRA_LOW >> 20,
            sparse_milli = MOVE_SPARSE_MILLI_TIGHT_OVER,
            "sparse: tight-VRAM over-target chunk compaction fast cadence active"
        );
    } else if ultra_low && card_over && !ULTRA_LOW_FAST_LOGGED.swap(true, Ordering::Relaxed) {
        tracing::info!(
            move_every = MOVE_EVERY_ULTRA_LOW,
            move_slack_mb = MOVE_SLACK_ULTRA_LOW >> 20,
            "sparse: ultra-low-VRAM over-target chunk compaction fast cadence active"
        );
    }
    let started = std::time::Instant::now();
    let from = move_from_ex(&crate::heaps::tile_heaps(), card_over, ultra_low, tight_vram);
    let picked = from.and_then(pick);
    crate::compact::CHUNKS.looked(started, picked.is_some());
    if matches!(picked, Some(None)) {
        RESUME_US.store(now_us.saturating_add(MOVE_REST_US), Ordering::Relaxed);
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

/// Gate for live virtual-texture `mip_out` unmaps (`BNT-145`): mirrors `Drop::VirtualTex`
/// by requiring both `GRAPHICS`/`COMPUTE` (`finished >= after_finished`) AND any queued
/// `upload_fence` (`CopyJob::VirtualTexMaps` / `TextureCopyList`) to complete before
/// returning recycled `CardTexTilesFine` tiles.
#[inline]
fn live_unmap_ready(
    finished: u64,
    after_finished: u64,
    after_upload: u64,
    upload_done: impl FnOnce(u64) -> bool,
) -> bool {
    finished >= after_finished && (after_upload == 0 || upload_done(after_upload))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_unmap_ready_requires_both_gfx_and_upload_fences() {
        assert!(!live_unmap_ready(9, 10, 0, |_| true));
        assert!(live_unmap_ready(10, 10, 0, |_| false));
        assert!(!live_unmap_ready(10, 10, 7, |v| v < 7));
        assert!(live_unmap_ready(10, 10, 7, |v| v == 7));
        assert!(!live_unmap_ready(9, 10, 7, |_| true));
        assert!(!live_unmap_ready(100, u64::MAX, 0, |_| true));
        assert!(live_unmap_ready(12, 10, 0, |_| unreachable!()));
    }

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
        assert_eq!(move_from(&[(0, 8 * M, 16 * M), (1, 2 * M, 16 * M)], false, false), None);
        let heaps = [
            (0, 14 * M, 16 * M),
            (1, 2 * M, 16 * M),
            (2, 16 * M, 16 * M),
            (3, 8 * M, 16 * M),
            (4, 12 * M, 16 * M),
        ];
        assert_eq!(move_from(&heaps, false, false), Some(vec![(0, 14 * M), (3, 8 * M), (4, 12 * M)]));
        let full: Vec<_> = (0..40).map(|i| (i, M, 16 * M)).chain([(40, 12 * M, 16 * M)]).collect();
        assert_eq!(move_from(&full, false, false), None);
        let near: Vec<_> = (0..32)
            .map(|i| (i, if i < 8 { 9 * M } else { M + M / 32 }, 16 * M))
            .collect();
        assert_eq!(move_from(&near, false, false), None);
        assert_eq!(move_from(&near, true, false).map(|from| from.len()), Some(8));
        // Ultra-low-VRAM over-target lowers slack from 48 MiB to 16 MiB (8 GB+ and !card_over unchanged).
        let slack_20 = [(0, 10 * M, 16 * M), (1, 10 * M, 16 * M)];
        assert_eq!(move_from(&slack_20, true, false), None);
        assert_eq!(move_from(&slack_20, false, true), None);
        assert_eq!(move_from(&slack_20, true, true), Some(vec![(0, 10 * M), (1, 10 * M)]));
        let slack_15 = [(0, 10 * M, 16 * M), (1, 5 * M, 16 * M)];
        assert_eq!(move_from(&slack_15, true, true), None);
        // Tight-DXR over-target lowers slack to 16 MiB and drains 7/8 (87.5%) full 8 MiB heaps.
        let eight_7_of_8: Vec<_> = (0..18).map(|i| (i, M, 8 * M)).collect();
        assert_eq!(move_from_ex(&eight_7_of_8, true, false, false), None);
        assert_eq!(move_from_ex(&eight_7_of_8, false, false, true), None);
        assert_eq!(move_from_ex(&eight_7_of_8, true, false, true).map(|f| f.len()), Some(18));
        assert!(!compaction_due_ex(true, false, 11, 10, 1, 0, true, false, true));
        assert!(compaction_due_ex(true, false, 12, 10, 1, 0, true, false, true));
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
            (
                true,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            )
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
    fn rtas_reserved_flags_sets_rtas_flag_regardless_of_enhanced_barriers() {
        let expected_rtas =
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE;
        for enhanced in [false, true] {
            let (use_enhanced, flags) =
                rtas_reserved_flags(D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, enhanced);
            assert!(use_enhanced);
            assert_eq!(flags, expected_rtas);
            assert_eq!(
                rtas_reserved_flags(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, enhanced),
                (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            );
            assert_eq!(
                rtas_reserved_flags(D3D12_RESOURCE_STATE_COMMON, enhanced),
                (false, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            );
        }
    }

    #[test]
    fn amd_whole_allotments_defaults_on_for_native_windows_amd_only() {
        let vram_16g = 16u64 << 30;
        let vram_12g = 12u64 << 30;
        let vram_8g = 8u64 << 30;
        let ram_32g = 32u64 << 30;
        let ram_20g = 20u64 << 30;
        let ram_16g = 16u64 << 30;
        assert!(amd_whole_allotments_for(true, false, vram_16g, ram_32g, None));
        assert!(amd_whole_allotments_for(true, false, vram_16g, ram_20g, None));
        assert!(amd_whole_allotments_for(true, false, 0, 0, None));
        // GH #78: 8-12 GB AMD GPUs (e.g. RX 6700 XT 12 GB, Safe Mode 8 GB budget) stay sparse.
        assert!(!amd_whole_allotments_for(true, false, vram_12g, ram_32g, None));
        assert!(!amd_whole_allotments_for(true, false, vram_8g, ram_32g, None));
        assert!(amd_whole_allotments_for(true, false, vram_12g, ram_32g, Some("1")));
        // GH #37: below 20 GiB RAM defaults sparse so 256 MiB whole buffers do not exhaust WDDM commit.
        assert!(!amd_whole_allotments_for(true, false, vram_16g, ram_16g, None));
        assert!(amd_whole_allotments_for(true, false, vram_16g, ram_16g, Some("1")));
        assert!(amd_whole_allotments_for(true, false, vram_16g, ram_16g, Some("on")));
        assert!(!amd_whole_allotments_for(true, false, vram_16g, ram_32g, Some("0")));
        assert!(!amd_whole_allotments_for(true, false, vram_16g, ram_32g, Some(" off ")));
        assert!(!amd_whole_allotments_for(true, false, vram_16g, ram_32g, Some("false")));
        assert!(!amd_whole_allotments_for(true, true, vram_16g, ram_32g, None));
        assert!(!amd_whole_allotments_for(false, false, vram_16g, ram_32g, None));
        assert!(!amd_whole_allotments_for(false, false, vram_16g, ram_32g, Some("1")));
    }

    #[test]
    fn amd_whole_override_zero_suppresses_geometry_whole_fallback() {
        assert!(amd_override_suppresses_geometry_whole(true, false, Some("0"), None));
        assert!(amd_override_suppresses_geometry_whole(true, false, Some(" off "), Some("0")));
        assert!(!amd_override_suppresses_geometry_whole(true, false, Some("0"), Some("1")));
        assert!(!amd_override_suppresses_geometry_whole(true, false, None, None));
        assert!(!amd_override_suppresses_geometry_whole(true, false, Some("1"), None));
        assert!(!amd_override_suppresses_geometry_whole(true, true, Some("0"), None));
        assert!(!amd_override_suppresses_geometry_whole(false, false, Some("0"), None));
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

    #[test]
    fn virtual_mips_auto_high_vendor_gate_keeps_amd_off() {
        const GIB: u64 = 1 << 30;
        let (nv_auto, nv_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::Auto, 12 * GIB, true, false);
        assert_eq!(nv_auto.tier, larp_vram::VirtualMipsTier::High);
        assert!(nv_auto.enabled);
        assert!(!nv_gated);

        let (amd_auto, amd_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::Auto, 12 * GIB, true, true);
        assert_eq!(amd_auto.tier, larp_vram::VirtualMipsTier::High);
        assert!(!amd_auto.enabled);
        assert!(amd_gated);

        let (no_t3, no_t3_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::Auto, 12 * GIB, false, false);
        assert!(!no_t3.enabled);
        assert!(!no_t3_gated);

        let (amd_on, amd_on_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::On, 12 * GIB, true, true);
        assert!(amd_on.enabled);
        assert!(!amd_on_gated);

        let (nv_off, nv_off_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::Off, 12 * GIB, true, false);
        assert!(!nv_off.enabled);
        assert!(!nv_off_gated);

        let (nv_mid, nv_mid_gated) =
            resolve_virtual_mips_policy_for_vendor(VirtualMipsMode::Auto, 8 * GIB, true, false);
        assert_eq!(nv_mid.tier, larp_vram::VirtualMipsTier::Mid);
        assert!(!nv_mid.enabled);
        assert!(!nv_mid_gated);
    }

    #[test]
    fn virtual_mips_kill_switch_and_eligibility_filter() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        assert_eq!(parse_virtual_mips_mode(None), VirtualMipsMode::Auto);
        assert_eq!(parse_virtual_mips_mode(Some("1")), VirtualMipsMode::On);
        assert_eq!(parse_virtual_mips_mode(Some("mid")), VirtualMipsMode::Mid);
        assert_eq!(parse_virtual_mips_mode(Some("on")), VirtualMipsMode::On);
        assert_eq!(parse_virtual_mips_mode(Some(" TRUE ")), VirtualMipsMode::On);
        assert_eq!(parse_virtual_mips_mode(Some("yes")), VirtualMipsMode::On);
        assert_eq!(parse_virtual_mips_mode(Some("0")), VirtualMipsMode::Off);
        assert_eq!(parse_virtual_mips_mode(Some(" OFF ")), VirtualMipsMode::Off);
        assert_eq!(parse_virtual_mips_mode(Some("false")), VirtualMipsMode::Off);
        assert_eq!(parse_virtual_mips_mode(Some("no")), VirtualMipsMode::Off);
        assert_eq!(tex_tile_heap_kind(TexTileArena::Base), crate::heaps::Kind::CardTexTilesBase);
        assert_eq!(tex_tile_heap_kind(TexTileArena::Fine), crate::heaps::Kind::CardTexTilesFine);
        assert_eq!(classify_tex_tile_arena(true, 0), TexTileArena::Base);
        assert_eq!(classify_tex_tile_arena(false, 2), TexTileArena::Fine);
        assert_eq!(classify_tex_tile_arena(false, 3), TexTileArena::Base);

        assert!(!virtual_mips_tier_ok(D3D12_TILED_RESOURCES_TIER_1.0));
        assert!(!virtual_mips_tier_ok(D3D12_TILED_RESOURCES_TIER_2.0));
        assert!(virtual_mips_tier_ok(D3D12_TILED_RESOURCES_TIER_3.0));
        assert!(virtual_mips_tier_ok(D3D12_TILED_RESOURCES_TIER_4.0));

        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2048,
            Height: 2048,
            DepthOrArraySize: 1,
            MipLevels: 12,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let t3 = D3D12_TILED_RESOURCES_TIER_3.0;
        assert!(is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
        // BC1-BC7 + RGBA supported; depth/stencil/YUV/unknown rejected.
        for ok_fmt in [
            DXGI_FORMAT_BC1_UNORM,
            DXGI_FORMAT_BC3_UNORM_SRGB,
            DXGI_FORMAT_BC5_SNORM,
            DXGI_FORMAT_BC6H_UF16,
            DXGI_FORMAT_BC7_TYPELESS,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        ] {
            desc.Format = ok_fmt;
            assert!(is_virtual_mip_eligible(&desc, true, false, false, true, t3, true), "{ok_fmt:?}");
        }
        for bad_fmt in [
            DXGI_FORMAT_UNKNOWN,
            DXGI_FORMAT_D32_FLOAT,
            DXGI_FORMAT_R24G8_TYPELESS,
            DXGI_FORMAT_NV12,
        ] {
            desc.Format = bad_fmt;
            assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, true), "{bad_fmt:?}");
        }
        desc.Format = DXGI_FORMAT_BC7_UNORM;
        // Tier < 3, kill-switch off, non-InPlace, cpu_read, shifted, non-zero base all fail closed.
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, D3D12_TILED_RESOURCES_TIER_2.0, true));
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, false));
        assert!(!is_virtual_mip_eligible(&desc, false, false, false, true, t3, true));
        assert!(!is_virtual_mip_eligible(&desc, true, true, false, true, t3, true));
        assert!(!is_virtual_mip_eligible(&desc, true, false, true, true, t3, true));
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, false, t3, true));
        // Volumes, 1-mip, MSAA, RT/UAV flags rejected.
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        desc.MipLevels = 1;
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
        desc.MipLevels = 12;
        desc.SampleDesc.Count = 4;
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
        desc.SampleDesc.Count = 1;
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        assert!(!is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
        // 2D arrays are eligible on Tier 3+.
        desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        desc.DepthOrArraySize = 6;
        assert!(is_virtual_mip_eligible(&desc, true, false, false, true, t3, true));
    }

    #[test]
    fn virtual_mips_size_floor_skips_small_and_single_mip_textures() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let t3 = D3D12_TILED_RESOURCES_TIER_3.0;
        let mk = |w: u64, h: u32, mips: u16, array: u16, fmt| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: w,
            Height: h,
            DepthOrArraySize: array,
            MipLevels: mips,
            Format: fmt,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };

        assert_eq!(VIRTUAL_MIPS_MIN_TILES, 4);
        assert_eq!(VIRTUAL_MIPS_MIN_BYTES, 256 << 10);

        // Small textures (<256 KiB full mip chain) stay on 4 KiB-packed texheap (`SkippedSmall`).
        let bc7_256 = mk(256, 256, 9, 1, DXGI_FORMAT_BC7_UNORM);
        assert!(virtual_mip_chain_bytes(&bc7_256).unwrap() < VIRTUAL_MIPS_MIN_BYTES);
        assert_eq!(
            classify_virtual_mip_candidate(&bc7_256, true, false, false, true, t3, true),
            VirtualCandidate::SkippedSmall
        );
        let bc1_512 = mk(512, 512, 10, 1, DXGI_FORMAT_BC1_UNORM);
        assert!(virtual_mip_chain_bytes(&bc1_512).unwrap() < VIRTUAL_MIPS_MIN_BYTES);
        assert_eq!(
            classify_virtual_mip_candidate(&bc1_512, true, false, false, true, t3, true),
            VirtualCandidate::SkippedSmall
        );
        let rgba_128 = mk(128, 128, 8, 1, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(
            classify_virtual_mip_candidate(&rgba_128, true, false, false, true, t3, true),
            VirtualCandidate::SkippedSmall
        );
        // Single-mip texture (even 2048x2048) cannot stream mips -> `SkippedSmall`.
        let single_mip = mk(2048, 2048, 1, 1, DXGI_FORMAT_BC7_UNORM);
        assert_eq!(
            classify_virtual_mip_candidate(&single_mip, true, false, false, true, t3, true),
            VirtualCandidate::SkippedSmall
        );
        // Extreme MipLevels never panics on shift overflow.
        let extreme_mips = mk(1024, 1024, 100, 1, DXGI_FORMAT_BC7_UNORM);
        assert!(virtual_mip_chain_bytes(&extreme_mips).unwrap() >= VIRTUAL_MIPS_MIN_BYTES);

        // Multi-mip textures >= 256 KiB are eligible.
        for desc in [
            mk(512, 512, 10, 1, DXGI_FORMAT_BC7_UNORM),
            mk(1024, 1024, 11, 1, DXGI_FORMAT_BC1_UNORM),
            mk(256, 256, 9, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
            mk(2048, 2048, 12, 1, DXGI_FORMAT_BC7_UNORM),
        ] {
            assert!(virtual_mip_chain_bytes(&desc).unwrap() >= VIRTUAL_MIPS_MIN_BYTES);
            assert_eq!(
                classify_virtual_mip_candidate(&desc, true, false, false, true, t3, true),
                VirtualCandidate::Eligible
            );
        }

        // Post-`GetResourceTiling` floor rejects packed-only or <4-tile plans (e.g. tiny-slice arrays).
        let packed_only = TexTilePlan {
            mip_levels: 8,
            array_size: 20,
            num_standard_mips: 0,
            num_packed_mips: 8,
            num_tiles_for_packed: 1,
            standard: Vec::new(),
        };
        assert!(!virtual_mip_plan_large_enough(&packed_only, VIRTUAL_MIPS_MIN_TILES));
        let three_tiles = TexTilePlan {
            mip_levels: 8,
            array_size: 1,
            num_standard_mips: 2,
            num_packed_mips: 6,
            num_tiles_for_packed: 1,
            standard: vec![
                StandardMipTiling { width_in_tiles: 2, height_in_tiles: 1, tile_count: 2 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
            ],
        };
        assert!(!virtual_mip_plan_large_enough(&three_tiles, VIRTUAL_MIPS_MIN_TILES));
        let four_tiles = TexTilePlan {
            mip_levels: 8,
            array_size: 1,
            num_standard_mips: 1,
            num_packed_mips: 7,
            num_tiles_for_packed: 1,
            standard: vec![StandardMipTiling { width_in_tiles: 2, height_in_tiles: 2, tile_count: 4 }],
        };
        assert!(virtual_mip_plan_large_enough(&four_tiles, VIRTUAL_MIPS_MIN_TILES));
    }

    #[test]
    fn virtual_mip_tile_plan_packed_tail_and_chunk_splitting() {
        let plan = TexTilePlan {
            mip_levels: 11,
            array_size: 2,
            num_standard_mips: 5,
            num_packed_mips: 6,
            num_tiles_for_packed: 2,
            standard: vec![
                StandardMipTiling { width_in_tiles: 8, height_in_tiles: 8, tile_count: 64 },
                StandardMipTiling { width_in_tiles: 4, height_in_tiles: 4, tile_count: 16 },
                StandardMipTiling { width_in_tiles: 2, height_in_tiles: 2, tile_count: 4 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
                StandardMipTiling { width_in_tiles: 1, height_in_tiles: 1, tile_count: 1 },
            ],
        };
        assert!(validate_tex_tile_plan(&plan));
        // Mip 6 is inside packed tail -> zero standard mip keys returned (tail stays pinned).
        assert!(standard_mip_keys(6, plan.num_standard_mips, plan.array_size).is_empty());
        assert_eq!(standard_mip_keys(3, plan.num_standard_mips, plan.array_size), vec![(3, 0), (3, 1), (4, 0), (4, 1)]);
        // Subresource indices include array stride `mip_levels`.
        assert_eq!(plan.subresource(plan.num_standard_mips, 0), 5);
        assert_eq!(plan.subresource(plan.num_standard_mips, 1), 16);
        // Zero tiles for packed mips invalidates plan.
        let mut bad = plan.clone();
        bad.num_tiles_for_packed = 0;
        assert!(!validate_tex_tile_plan(&bad));
        // Multi-chunk splitting & raster coordinates for >32 MiB subresources.
        assert_eq!(split_tile_chunks(1200, 512), vec![512, 512, 176]);
        let coord = tile_start_coord(0, 16, 35);
        assert_eq!((coord.Subresource, coord.X, coord.Y, coord.Z), (0, 3, 2, 0));
    }

    #[test]
    fn live_unmap_policy_batches_tight_vram_and_protects_over_budget_oom() {
        let b8 = 7_291u64 << 20;
        let b3 = 2_600u64 << 20;

        // Over budget (3 GB Laptop-970M or 8 GB GTX 1080): STILL batched (4-frame cadence, cap 512)
        // so `Host::submit` never spams synchronous per-texture `UpdateTileMappings(NULL)` calls.
        assert_eq!(
            live_unmap_policy(true, 100, 100, Some((b3, b3))),
            LiveUnmapPolicy {
                tier: UnmapTier::OverBudget,
                allow: false,
                max_ops: LIVE_UNMAP_MAX_OPS_OVER_BUDGET,
            }
        );
        assert_eq!(
            live_unmap_policy(true, 103, 100, Some((b8, b8 + (64 << 20)))),
            LiveUnmapPolicy {
                tier: UnmapTier::OverBudget,
                allow: false,
                max_ops: LIVE_UNMAP_MAX_OPS_OVER_BUDGET,
            }
        );
        assert_eq!(
            live_unmap_policy(true, 104, 100, Some((b8, b8 + (64 << 20)))),
            LiveUnmapPolicy {
                tier: UnmapTier::OverBudget,
                allow: true,
                max_ops: LIVE_UNMAP_MAX_OPS_OVER_BUDGET,
            }
        );

        // Critical (<256 MiB free, e.g. GTX 1080 peak 101-200 MiB): 4-frame batch, cap 256.
        assert_eq!(
            live_unmap_policy(true, 103, 100, Some((b8, b8 - (101 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Critical, allow: false, max_ops: 256 }
        );
        assert_eq!(
            live_unmap_policy(true, 104, 100, Some((b8, b8 - (101 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Critical, allow: true, max_ops: 256 }
        );

        // Tight (256 MiB..1536 MiB free): 8-frame batch, cap 128.
        assert_eq!(
            live_unmap_policy(true, 107, 100, Some((b8, b8 - (512 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: false, max_ops: 128 }
        );
        assert_eq!(
            live_unmap_policy(true, 108, 100, Some((b8, b8 - (512 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: true, max_ops: 128 }
        );

        // Healthy (>=1536 MiB free): unchanged 30-frame batch, cap 64.
        assert_eq!(
            live_unmap_policy(true, 129, 100, Some((b8, b8 - (2048 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Healthy, allow: false, max_ops: 64 }
        );
        assert_eq!(
            live_unmap_policy(true, 130, 100, Some((b8, b8 - (2048 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Healthy, allow: true, max_ops: 64 }
        );

        // Kill-switch OFF restores legacy immediate unbounded tight drain.
        // When `batch_on == false`: Release still caps `max_ops` to avoid unbounded stalls.
        assert_eq!(
            live_unmap_policy(false, 101, 100, Some((b8, b8 - (512 << 20)))),
            LiveUnmapPolicy {
                tier: UnmapTier::Tight,
                allow: true,
                max_ops: if cfg!(feature = "diagnostics") {
                    usize::MAX
                } else {
                    LIVE_UNMAP_MAX_OPS_OVER_BUDGET
                },
            }
        );
        assert_eq!(
            live_unmap_policy(false, 101, 100, Some((b8, b8 - (2048 << 20)))),
            LiveUnmapPolicy { tier: UnmapTier::Healthy, allow: false, max_ops: 64 }
        );

        // Unknown / zero DXGI budget must stay bounded Tight (never false Critical!).
        assert_eq!(
            live_unmap_policy(true, 107, 100, None),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: false, max_ops: 128 }
        );
        assert_eq!(
            live_unmap_policy(true, 108, 100, Some((0, 512 << 20))),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: true, max_ops: 128 }
        );

        // Fine-tile defrag promotes Healthy to bounded Tight (8-frame cadence, cap 128),
        // without changing OverBudget / Critical caps.
        assert_eq!(
            live_unmap_policy_with_defrag(true, 107, 100, Some((b8, b8 - (2048 << 20))), true),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: false, max_ops: 128 }
        );
        assert_eq!(
            live_unmap_policy_with_defrag(true, 108, 100, Some((b8, b8 - (2048 << 20))), true),
            LiveUnmapPolicy { tier: UnmapTier::Tight, allow: true, max_ops: 128 }
        );
        assert_eq!(
            live_unmap_policy_with_defrag(true, 104, 100, Some((b8, b8 + (64 << 20))), true),
            LiveUnmapPolicy {
                tier: UnmapTier::OverBudget,
                allow: true,
                max_ops: LIVE_UNMAP_MAX_OPS_OVER_BUDGET,
            }
        );
    }

    #[test]
    fn can_merge_tex_range_coalesces_contiguous_unmaps_and_maps() {
        // Contiguous unmaps on same (subresource, y) merge regardless of heap_off.
        assert!(can_merge_tex_range(2, 1, 4, 3, 0, 2, 1, 7, false, 99));
        // Non-contiguous x, different y, or different subresource stay split.
        assert!(!can_merge_tex_range(2, 1, 4, 3, 0, 2, 1, 8, false, 0));
        assert!(!can_merge_tex_range(2, 1, 4, 3, 0, 2, 2, 7, false, 0));
        assert!(!can_merge_tex_range(2, 1, 4, 3, 0, 3, 1, 7, false, 0));
        // Maps require BOTH resource and heap offset contiguity.
        assert!(can_merge_tex_range(0, 0, 0, 4, 10, 0, 0, 4, true, 14));
        assert!(!can_merge_tex_range(0, 0, 0, 4, 10, 0, 0, 4, true, 15));
    }

    #[test]
    fn compaction_due_gates_by_frame_and_fg_pressure() {
        assert!(!compaction_due(false, false, 100, u64::MAX, 0, 0, false, false));
        assert!(compaction_due(true, false, 100, u64::MAX, 0, 0, false, false));
        assert!(!compaction_due(true, false, 115, 100, 0, 0, false, false));
        assert!(compaction_due(true, false, 116, 100, 0, 0, false, false));
        assert!(!compaction_due(true, false, 200, 100, 999, 1_000, false, false));
        assert!(compaction_due(true, false, 200, 100, 1_000, 1_000, false, false));
        assert!(!compaction_due(true, true, 200, 100, 0, 0, false, false));
        assert!(compaction_due(true, true, 200, 100, 0, 0, true, false));
        // Ultra-low-VRAM over-target tightens cadence from 16 to 4 frames (rest/!card_over/8 GB+ unchanged).
        assert!(!compaction_due(true, false, 103, 100, 0, 0, true, true));
        assert!(compaction_due(true, false, 104, 100, 0, 0, true, true));
        assert!(!compaction_due(true, false, 104, 100, 0, 0, false, true));
        assert!(!compaction_due(true, false, 104, 100, 0, 0, true, false));
        assert!(!compaction_due(true, false, 104, 100, 999, 1_000, true, true));
    }

    #[test]
    fn signal_geometry_tiles_on_unmap_gates_non_stream_and_non_rt() {
        use super::should_signal_geometry_tiles_on_unmap;
        assert!(!should_signal_geometry_tiles_on_unmap(false, true, false, false));
        assert!(!should_signal_geometry_tiles_on_unmap(false, true, true, false));
        assert!(!should_signal_geometry_tiles_on_unmap(true, false, false, true));
        assert!(!should_signal_geometry_tiles_on_unmap(false, false, false, false));
        assert!(should_signal_geometry_tiles_on_unmap(true, true, false, false));
        assert!(should_signal_geometry_tiles_on_unmap(false, false, true, true));
        assert!(should_signal_geometry_tiles_on_unmap(true, true, true, true));
    }
}

/// True iff unmaps executed on `GRAPHICS` require bumping cross-queue `tiles_fence`
/// (`stream_copy_queue` waiting on geometry unmaps, or `rt_tiles_copy_queue` waiting
/// on RT unmaps). Non-matching unmaps signal the CPU-polled `unmap_tiles_fence` instead.
#[inline]
const fn should_signal_geometry_tiles_on_unmap(
    stream_q: bool,
    geo_unmaps: bool,
    rt_copy_q: bool,
    rt_unmaps: bool,
) -> bool {
    (stream_q && geo_unmaps) || (rt_copy_q && rt_unmaps)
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
